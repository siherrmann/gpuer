package math

import (
	"fmt"
	"math"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

const (
	ROW_TILE          = 4   // weight rows one task dequantises and reduces together
	Q_5_K_BLOCK_BYTES = 176 // bytes per 256-weight q5_K super-block
)

// QuantizedMatMul on the CPU never materializes the N*K weight matrix. Each
// weight row is decoded by a SIMD dequantizer into a per-task scratch row and
// reduced against the float32 activations with a float FMA dot product (the
// numerics of the GPU kernels). Non-block-aligned shapes dequantize the whole
// matrix once. Rows of the weight matrix are sharded across the worker pool.

// quantRowBytes returns the byte size of one weight row of k elements
// stored as quant type qt, and whether k is block-aligned for qt (always
// true for unblocked formats; false for a blocked format whose block size
// does not evenly divide k, forcing the slower whole-matrix dequant path).
func quantRowBytes(qt backend.QuantType, k int) (bytes int, aligned bool) {
	switch qt {
	case backend.QUANT_Q_4_0:
		return k / 32 * Q_4_0_BLOCK_BYTES, k%32 == 0
	case backend.QUANT_Q_4_1:
		return k / 32 * 20, k%32 == 0
	case backend.QUANT_Q_8_0:
		return k / 32 * Q_8_0_BLOCK_BYTES, k%32 == 0
	case backend.QUANT_Q_4_K:
		return k / 256 * 144, k%256 == 0
	case backend.QUANT_Q_6_K:
		return k / 256 * 210, k%256 == 0
	case backend.QUANT_Q_5_K:
		return k / 256 * 176, k%256 == 0
	case backend.QUANT_PQ_2_0:
		return k / 128 * PQ_2_0_BLOCK_BYTES, k%128 == 0
	case backend.QUANT_BF_16, backend.QUANT_FP_16:
		return k * 2, true
	case backend.QUANT_FP_8:
		return k, true
	default:
		return k * 4, true
	}
}

// dequantRow dequantizes k elements of quant type qt from row into out.
func dequantRow(qt backend.QuantType, row []byte, out []float32, k int) {
	switch qt {
	case backend.QUANT_Q_4_0:
		for b := 0; b < k/32; b++ {
			blk := row[b*Q_4_0_BLOCK_BYTES:]
			d := blockScaleHalf(blk, 0)
			o := out[b*32 : b*32+32]
			for i := 0; i < 16; i++ {
				o[i] = float32(int(blk[2+i]&0x0F)-8) * d
				o[i+16] = float32(int(blk[2+i]>>4)-8) * d
			}
		}
	case backend.QUANT_Q_4_1:
		dequantQ4_1(row, out, k)
	case backend.QUANT_Q_8_0:
		for b := 0; b < k/32; b++ {
			blk := row[b*Q_8_0_BLOCK_BYTES:]
			d := blockScaleHalf(blk, 0)
			o := out[b*32 : b*32+32]
			for i := 0; i < 32; i++ {
				o[i] = float32(intconv.Wrap[int8](blk[2+i])) * d
			}
		}
	case backend.QUANT_Q_4_K:
		dequantizeQ4_K(row, out, k)
	case backend.QUANT_Q_6_K:
		dequantizeQ6_K(row, out, k)
	case backend.QUANT_Q_5_K:
		dequantizeQ5_K(row, out, k)
	case backend.QUANT_PQ_2_0:
		dequantPQ2_0(row, out, k)
	case backend.QUANT_BF_16:
		for i := 0; i < k; i++ {
			out[i] = math.Float32frombits((uint32(row[2*i]) | uint32(row[2*i+1])<<8) << 16)
		}
	case backend.QUANT_FP_16:
		for i := 0; i < k; i++ {
			out[i] = fp16ToFloat32(uint16(row[2*i]) | uint16(row[2*i+1])<<8)
		}
	case backend.QUANT_FP_8:
		for i := 0; i < k; i++ {
			out[i] = float32(intconv.Wrap[int8](row[i])) / 127.0
		}
	default:
		for i := 0; i < k && i*4+4 <= len(row); i++ {
			out[i] = *(*float32)(ptrAt(row, i*4))
		}
	}
}

var (
	f32Pool = sync.Pool{New: func() any { s := make([]float32, 0, 8192); return &s }}
	f64Pool = sync.Pool{New: func() any { s := make([]float64, 0, 8192); return &s }}
)

// getF64 is getF32 for float64 scratch (the accumulators of gemmF32's B-row path); return it to f64Pool.
func getF64(n int) *[]float64 {
	p := f64Pool.Get().(*[]float64)
	if cap(*p) < n {
		*p = make([]float64, n)
	}
	*p = (*p)[:n]
	return p
}

func getF32(n int) *[]float32 {
	p := f32Pool.Get().(*[]float32)
	if cap(*p) < n {
		*p = make([]float32, n)
	}
	*p = (*p)[:n]
	return p
}

// quantMatMul computes C[M x N] = A[M x K] * W[N x K]^T where W is a
// row-major matrix of N quantized weight rows (quant type qt) that is
// never fully materialized: block-aligned shapes dequantize one (or a
// small tile of) row at a time via quantSmallMTile/dequantRowFast; a
// non-block-aligned K falls back to dequantizing the whole weight matrix
// once; an unquantized fp32 weight matrix with suitable alignment goes
// straight through gemmF32.
func quantMatMul(a []float32, w []byte, c []float32, m, n, k int, transposeA bool, qt backend.QuantType) error {
	if m <= 0 || n <= 0 || k <= 0 {
		return nil
	}
	rowBytes, aligned := quantRowBytes(qt, k)
	if len(a) < m*k {
		return fmt.Errorf("quantized matmul: activation has %d floats, need %d", len(a), m*k)
	}
	if len(c) < m*n {
		return fmt.Errorf("quantized matmul: output has %d floats, need %d", len(c), m*n)
	}
	if aligned && len(w) < n*rowBytes {
		return fmt.Errorf("quantized matmul: weights have %d bytes, need %d", len(w), n*rowBytes)
	}

	if transposeA {
		t := getF32(m * k)
		defer f32Pool.Put(t)
		for p := 0; p < k; p++ {
			for i := 0; i < m; i++ {
				(*t)[i*k+p] = a[p*m+i]
			}
		}
		a = *t
	}

	if !aligned {
		flat := dequantizeBytesToFloats(w, n*k, qt)
		parallelMACs(n, m*k, func(lo, hi int) {
			for j := lo; j < hi; j++ {
				for i := 0; i < m; i++ {
					c[i*n+j] = dotF32(a[i*k:(i+1)*k], flat[j*k:(j+1)*k])
				}
			}
		})
		return nil
	}

	if isFP32Weights(qt) && uintptr(unsafe.Pointer(&w[0]))%4 == 0 { // #nosec G103 -- only the address is read, for the alignment or overlap check
		wf := membytes.As[float32](w)[:n*k]
		return gemmF32(false, true, m, n, k, 1, a, k, wf, k, 0, c, n)
	}

	threads := 0
	if m <= 2 {
		threads = memThreads()
	}
	parallelMACsT(n, m*k, threads, func(lo, hi int) {
		quantSmallMTile(qt, a, w, c, m, n, k, rowBytes, lo, hi)
	})
	return nil
}

// quantSmallMTile computes output columns [lo, hi) for M >= 1 activation rows (a decode step, a speculative
// verification tile, or any batched decode of up to a few dozen rows): the gemv_* and gemv_batched_* contract.
// One row runs through the same kernel as a batch, so a sequence gets the same bits alone and batched.
// Each weight row is decoded once into L1 (SIMD dequantiser) and dotted with every
// activation row, two weight rows x four activation rows per register block (8 FMA accumulators,
// 6 loads per 8 FMAs), so the weight bytes stream from memory once however many rows share the
// pass. All rows, including the 1..3 left over after groups of four (copied once into a
// zero-padded 4-row scratch), and an odd last weight row (paired with itself) run through the
// same x2x4 kernel, so a column's value is bit-identical whatever M is and wherever the column
// falls in a worker's chunk.
func quantSmallMTile(qt backend.QuantType, a []float32, w []byte, c []float32, m, n, k, rowBytes, lo, hi int) {
	tail := m % 4
	full := m - tail
	extra := 0
	if tail > 0 {
		extra = 4 * k
	}
	bp := getF32(2*k + extra)
	defer f32Pool.Put(bp)
	buf0, buf1 := (*bp)[:k], (*bp)[k:2*k]
	var tailA []float32
	if tail > 0 {
		tailA = (*bp)[2*k : 2*k+extra]
		copy(tailA, a[full*k:m*k])
		clear(tailA[tail*k:])
	}
	var o2 [8]float32
	for j := lo; j < hi; j += 2 {
		pair := j+1 < hi
		dequantRowFast(qt, w[j*rowBytes:(j+1)*rowBytes], buf0, k)
		w1 := buf0
		if pair {
			dequantRowFast(qt, w[(j+1)*rowBytes:(j+2)*rowBytes], buf1, k)
			w1 = buf1
		}
		for i := 0; i < full; i += 4 {
			dotF32x2x4(buf0, w1, a[i*k:], k, 4, &o2)
			for r := 0; r < 4; r++ {
				c[(i+r)*n+j] = o2[r]
				if pair {
					c[(i+r)*n+j+1] = o2[4+r]
				}
			}
		}
		if tail > 0 {
			dotF32x2x4(buf0, w1, tailA, k, tail, &o2)
			for r := 0; r < tail; r++ {
				c[(full+r)*n+j] = o2[r]
				if pair {
					c[(full+r)*n+j+1] = o2[4+r] // #nosec G602 -- r < tail < 4 and o2 has 8 values
				}
			}
		}
	}
}

// isFP32Weights reports whether qt denotes plain (unquantized) fp32
// weights.
func isFP32Weights(qt backend.QuantType) bool {
	switch qt {
	case backend.QUANT_Q_4_0, backend.QUANT_Q_4_1, backend.QUANT_Q_8_0, backend.QUANT_Q_4_K, backend.QUANT_Q_5_K,
		backend.QUANT_Q_6_K, backend.QUANT_PQ_2_0, backend.QUANT_BF_16, backend.QUANT_FP_16, backend.QUANT_FP_8:
		return false
	}
	return true
}

// dequantizeQ5_K decodes numElements values of GGUF block_q5_k rows (5-bit
// codes: 4 low bits in qs plus a high bit from qh, K-quant per-subblock
// scale/min) from in into out.
func dequantizeQ5_K(in []byte, out []float32, numElements int) {
	nsb := (numElements + 255) / 256
	for sb := 0; sb < nsb; sb++ {
		if (sb+1)*Q_5_K_BLOCK_BYTES > len(in) {
			break
		}
		blk := in[sb*Q_5_K_BLOCK_BYTES : (sb+1)*Q_5_K_BLOCK_BYTES]
		d := blockScaleHalf(blk, 0)
		dmin := blockScaleHalf(blk, 2)
		scales, qh, qs := blk[4:16], blk[16:48], blk[48:176]
		base := sb * 256
		is := 0
		u1, u2 := byte(1), byte(2)
		for j := 0; j < 4; j++ {
			sc1, m1 := q4KScaleMin(scales, is)
			sc2, m2 := q4KScaleMin(scales, is+1)
			d1, mn1 := d*float32(sc1), dmin*float32(m1)
			d2, mn2 := d*float32(sc2), dmin*float32(m2)
			ql := qs[32*j : 32*j+32]
			for l := 0; l < 32; l++ {
				lo := float32(ql[l] & 0x0F)
				if qh[l]&u1 != 0 {
					lo += 16
				}
				hi := float32(ql[l] >> 4)
				if qh[l]&u2 != 0 {
					hi += 16
				}
				if p := base + 64*j + l; p < numElements {
					out[p] = d1*lo - mn1
				}
				if p := base + 64*j + 32 + l; p < numElements {
					out[p] = d2*hi - mn2
				}
			}
			is += 2
			u1 <<= 2
			u2 <<= 2
		}
	}
}

// dequantQ4_1 decodes k values of block_q4_1 rows (half d | half m | 16 nibble bytes; element j of a
// block is the low nibble of byte j for j<16 and the high nibble of byte j-16 above; w = d*q + m).
func dequantQ4_1(row []byte, out []float32, k int) {
	for b := 0; b < k/32; b++ {
		blk := row[b*20:]
		d := blockScaleHalf(blk, 0)
		m := blockScaleHalf(blk, 2)
		o := out[b*32 : b*32+32]
		for i := 0; i < 16; i++ {
			o[i] = float32(blk[4+i]&0x0F)*d + m
			o[i+16] = float32(blk[4+i]>>4)*d + m
		}
	}
}
