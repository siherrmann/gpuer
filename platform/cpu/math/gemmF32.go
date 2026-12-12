package math

import "fmt"

// GEMM_COL_BLOCK is the number of output columns gemmF32's B-row path accumulates at once per worker: m*64 float64
// accumulators stay in cache while the rows of B stream past.
const GEMM_COL_BLOCK = 64

// gemmF32 computes C = alpha*op(A)*op(B) + beta*C for an m x n x k matmul,
// where op is a transpose if transA/transB is set. The layout of B picks the
// path, never m: a k-major B is walked row by row into float64 accumulators,
// an n-major B (transB) is reduced by dotF32 per output. Both sum in float64
// in an order that does not depend on m.
func gemmF32(transA, transB bool, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) error {
	if m <= 0 || n <= 0 {
		return nil
	}
	if err := checkMat("A", a, m, k, lda, transA); err != nil {
		return err
	}
	if err := checkMat("B", b, k, n, ldb, transB); err != nil {
		return err
	}
	if len(c) < (m-1)*ldc+n {
		return fmt.Errorf("gemm: C has %d floats, needs %d", len(c), (m-1)*ldc+n)
	}

	scaleC := func(row []float32) {
		switch beta {
		case 0:
			for j := range row {
				row[j] = 0
			}
		case 1:
		default:
			for j := range row {
				row[j] *= beta
			}
		}
	}

	if k == 0 {
		for i := 0; i < m; i++ {
			scaleC(c[i*ldc : i*ldc+n])
		}
		return nil
	}

	store := func(i, j int, sum float32) {
		if beta == 0 {
			c[i*ldc+j] = alpha * sum
		} else {
			c[i*ldc+j] = alpha*sum + beta*c[i*ldc+j]
		}
	}

	if !transB {
		// B is stored k-major: every output row walks the rows of B once, accumulating into float64 (see dotF32). The order
		// of the sum over p is the same for any m, so one row of A gets the same bits alone as in a batch; transposing B
		// for the dot path instead costs more than the product at small m.
		parallelMACs(n, m*k, func(lo, hi int) {
			for jb := lo; jb < hi; jb += GEMM_COL_BLOCK {
				je := min(jb+GEMM_COL_BLOCK, hi)
				w := je - jb
				accP := getF64(m * w)
				acc := *accP
				clear(acc)
				for p := 0; p < k; p++ {
					brow := b[p*ldb+jb : p*ldb+je]
					for i := 0; i < m; i++ {
						var av float32
						if transA {
							av = a[p*lda+i]
						} else {
							av = a[i*lda+p]
						}
						if av != 0 {
							axpyF32To64(av, brow, acc[i*w:(i+1)*w])
						}
					}
				}
				for i := 0; i < m; i++ {
					for j := jb; j < je; j++ {
						store(i, j, float32(acc[i*w+j-jb]))
					}
				}
				f64Pool.Put(accP)
			}
		})
		return nil
	}

	aRows, aStride := a, lda
	if transA {
		t := getF32(m * k)
		defer f32Pool.Put(t)
		parallelMACs(k, m, func(lo, hi int) {
			for p := lo; p < hi; p++ {
				for i := 0; i < m; i++ {
					(*t)[i*k+p] = a[p*lda+i]
				}
			}
		})
		aRows, aStride = *t, k
	}
	bRows, bStride := b, ldb

	if n >= m {
		parallelMACs(n, m*k, func(lo, hi int) {
			for j := lo; j < hi; j += ROW_TILE {
				je := j + ROW_TILE
				if je > hi {
					je = hi
				}
				for i := 0; i < m; i++ {
					ar := aRows[i*aStride : i*aStride+k]
					for jj := j; jj < je; jj++ {
						store(i, jj, dotF32(ar, bRows[jj*bStride:jj*bStride+k]))
					}
				}
			}
		})
		return nil
	}
	parallelMACs(m, n*k, func(lo, hi int) {
		for i := lo; i < hi; i += ROW_TILE {
			ie := i + ROW_TILE
			if ie > hi {
				ie = hi
			}
			for j := 0; j < n; j++ {
				br := bRows[j*bStride : j*bStride+k]
				for ii := i; ii < ie; ii++ {
					store(ii, j, dotF32(aRows[ii*aStride:ii*aStride+k], br))
				}
			}
		}
	})
	return nil
}

// checkMat reports an error if buf is too small to hold a rows x cols matrix
// (cols x rows if transposed) stored with row stride ld.
func checkMat(name string, buf []float32, rows, cols, ld int, transposed bool) error {
	r, c := rows, cols
	if transposed {
		r, c = cols, rows
	}
	if r <= 0 || c <= 0 {
		return nil
	}
	if need := (r-1)*ld + c; len(buf) < need {
		return fmt.Errorf("gemm: %s has %d floats, needs %d (ld=%d)", name, len(buf), need, ld)
	}
	return nil
}
