package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestGemmF32(t *testing.T) {
	t.Run("a row gets the same bits alone as in a batch", func(t *testing.T) {
		r := rand.New(rand.NewSource(22))
		const n, k = 70, 300
		for _, transB := range []bool{false, true} {
			ldb := n
			if transB {
				ldb = k
			}
			b := randFloats(r, k*n, 1)
			for _, m := range []int{4, 8, 33} {
				a := randFloats(r, m*k, 1)
				all := make([]float32, m*n)
				require.NoError(t, gemmF32(false, transB, m, n, k, 1, a, k, b, ldb, 0, all, n))
				for i := 0; i < m; i++ {
					one := make([]float32, n)
					require.NoError(t, gemmF32(false, transB, 1, n, k, 1, a[i*k:(i+1)*k], k, b, ldb, 0, one, n))
					assert.Equalf(t, all[i*n:(i+1)*n], one, "transB=%v m=%d row %d", transB, m, i)
				}
			}
		}
	})
	t.Run("partial sums that cancel keep the small remainder", func(t *testing.T) {
		const k = 1024
		a := make([]float32, k)
		var want float64
		for p := range a {
			a[p] = 0.1 + float32(1e4*float64(1-2*(p%4/2)))
			want += float64(a[p])
		}
		for _, transB := range []bool{false, true} {
			for _, m := range []int{1, 8} {
				am := make([]float32, m*k)
				for i := 0; i < m; i++ {
					copy(am[i*k:], a)
				}
				b := make([]float32, k)
				for i := range b {
					b[i] = 1
				}
				c := make([]float32, m)
				require.NoError(t, gemmF32(false, transB, m, 1, k, 1, am, k, b, 1+boolInt(transB)*(k-1), 0, c, 1))
				for i, v := range c {
					assert.InDeltaf(t, want, float64(v), 1e-4*math.Abs(want), "transB=%v m=%d row %d", transB, m, i)
				}
			}
		}
	})
	t.Run("matches a naive float64 reference for all transposes and shapes", func(t *testing.T) {
		r := rand.New(rand.NewSource(21))
		shapes := [][3]int{{1, 1, 1}, {1, 9, 5}, {1, 300, 130}, {4, 33, 17}, {7, 100, 64}, {8, 8, 8}, {16, 40, 100}, {70, 5, 33}, {130, 260, 65}}
		for _, s := range shapes {
			m, n, k := s[0], s[1], s[2]
			for _, transA := range []bool{false, true} {
				for _, transB := range []bool{false, true} {
					for _, ab := range [][2]float32{{1, 0}, {0.5, 1}, {2, -0.25}} {
						lda, ldb, ldc := k+3, n+2, n+5
						aRows, aCols := m, k
						if transA {
							aRows, aCols = k, m
							lda = m + 3
						}
						bRows, bCols := k, n
						if transB {
							bRows, bCols = n, k
							ldb = k + 2
						}
						_ = aCols
						_ = bCols
						a := randFloats(r, aRows*lda, 1)
						b := randFloats(r, bRows*ldb, 1)
						c0 := randFloats(r, m*ldc, 1)
						want := gemmNaive(transA, transB, m, n, k, ab[0], a, lda, b, ldb, ab[1], c0, ldc)
						got := append([]float32(nil), c0...)
						if ab[1] == 0 {
							for i := range got {
								got[i] = float32(math.NaN())
							}
						}
						require.NoError(t, gemmF32(transA, transB, m, n, k, ab[0], a, lda, b, ldb, ab[1], got, ldc))
						for i := 0; i < m; i++ {
							for j := 0; j < n; j++ {
								g, w := got[i*ldc+j], want[i*ldc+j]
								require.Truef(t, relClose(g, w, 1e-4, 1e-4), "m=%d n=%d k=%d tA=%v tB=%v a=%v b=%v (%d,%d): got %v want %v", m, n, k, transA, transB, ab[0], ab[1], i, j, g, w)
							}
						}
						if ab[1] != 0 {
							for i := 0; i < m; i++ {
								for j := n; j < ldc; j++ {
									require.Equalf(t, c0[i*ldc+j], got[i*ldc+j], "padding overwritten at (%d,%d)", i, j)
								}
							}
						}
					}
				}
			}
		}
	})
	t.Run("rejects short A buffer", func(t *testing.T) {
		a := make([]float32, 4)
		require.Error(t, gemmF32(false, false, 2, 2, 4, 1, a, 4, make([]float32, 8), 2, 0, make([]float32, 4), 2), "expected short A error")
	})
	t.Run("known product", func(t *testing.T) {
		c := make([]float32, 4)
		require.NoError(t, gemmF32(false, false, 2, 2, 2, 1, []float32{1, 2, 3, 4}, 2, []float32{5, 6, 7, 8}, 2, 0, c, 2))
		assert.Equal(t, []float32{19, 22, 43, 50}, c)
	})
	t.Run("beta one accumulates into C", func(t *testing.T) {
		c := []float32{1, 1, 1, 1}
		require.NoError(t, gemmF32(false, false, 2, 2, 2, 1, []float32{1, 0, 0, 1}, 2, []float32{5, 6, 7, 8}, 2, 1, c, 2))
		assert.Equal(t, []float32{6, 7, 8, 9}, c)
	})
	t.Run("beta zero ignores NaN already in C", func(t *testing.T) {
		c := []float32{float32(math.NaN()), float32(math.NaN())}
		require.NoError(t, gemmF32(false, false, 1, 2, 1, 1, []float32{2}, 1, []float32{3, 4}, 2, 0, c, 2))
		assert.Equal(t, []float32{6, 8}, c)
	})
	t.Run("empty output dimensions are a no-op", func(t *testing.T) {
		c := []float32{7}
		assert.NoError(t, gemmF32(false, false, 0, 1, 1, 1, nil, 1, nil, 1, 0, c, 1))
		assert.NoError(t, gemmF32(false, false, 1, 0, 1, 1, nil, 1, nil, 1, 0, c, 1))
		assert.Equal(t, []float32{7}, c)
	})
	t.Run("k zero only scales C by beta", func(t *testing.T) {
		c := []float32{1, 2, 3, 4}
		require.NoError(t, gemmF32(false, false, 2, 2, 0, 1, nil, 1, nil, 2, 2, c, 2))
		assert.Equal(t, []float32{2, 4, 6, 8}, c)
		require.NoError(t, gemmF32(false, false, 2, 2, 0, 1, nil, 1, nil, 2, 0, c, 2))
		assert.Equal(t, []float32{0, 0, 0, 0}, c)
	})
	t.Run("beta one with k zero leaves C", func(t *testing.T) {
		c := []float32{1, 2}
		require.NoError(t, gemmF32(false, false, 1, 2, 0, 1, nil, 1, nil, 2, 1, c, 2))
		assert.Equal(t, []float32{1, 2}, c)
	})
	t.Run("leading dimensions skip padding columns", func(t *testing.T) {
		a := []float32{1, 2, 99, 3, 4, 99}
		b := []float32{1, 0, 99, 0, 1, 99}
		c := []float32{0, 0, -1, 0, 0, -1}
		require.NoError(t, gemmF32(false, false, 2, 2, 2, 1, a, 3, b, 3, 0, c, 3))
		assert.Equal(t, []float32{1, 2, -1, 3, 4, -1}, c)
	})
	t.Run("short B errors", func(t *testing.T) {
		err := gemmF32(false, false, 2, 2, 2, 1, make([]float32, 4), 2, make([]float32, 1), 2, 0, make([]float32, 4), 2)
		assert.ErrorContains(t, err, "B has")
	})
	t.Run("short C errors", func(t *testing.T) {
		err := gemmF32(false, false, 2, 2, 2, 1, make([]float32, 4), 2, make([]float32, 4), 2, 0, make([]float32, 3), 2)
		assert.ErrorContains(t, err, "C has")
	})

}

func TestCheckMat(t *testing.T) {
	t.Run("exactly large enough", func(t *testing.T) {
		assert.NoError(t, checkMat("A", make([]float32, 2*3+2), 2, 2, 3, false))
	})
	t.Run("too short reports sizes", func(t *testing.T) {
		err := checkMat("A", make([]float32, 4), 2, 2, 3, false)
		require.Error(t, err)
		assert.ErrorContains(t, err, "A has 4")
		assert.ErrorContains(t, err, "needs 5")
		assert.ErrorContains(t, err, "ld=3")
	})
	t.Run("transposed swaps rows and cols", func(t *testing.T) {
		// rows=1, cols=4 transposed -> 4 rows of 1 column with ld=2: needs 3*2+1 = 7
		assert.Error(t, checkMat("B", make([]float32, 6), 1, 4, 2, true))
		assert.NoError(t, checkMat("B", make([]float32, 7), 1, 4, 2, true))
	})
	t.Run("empty matrices need no storage", func(t *testing.T) {
		assert.NoError(t, checkMat("A", nil, 0, 5, 5, false))
		assert.NoError(t, checkMat("A", nil, 5, 0, 5, true))
	})

}

func BenchmarkGemmF32(b *testing.B) {
	r := rand.New(rand.NewSource(3))
	const n, k = 2048, 2048
	for _, m := range []int{1, 4, 8, 64, 256} {
		for _, transB := range []bool{false, true} {
			a, w, c := randFloats(r, m*k, 1), randFloats(r, k*n, 1), make([]float32, m*n)
			ldb := n
			if transB {
				ldb = k
			}
			b.Run(fmt.Sprintf("m=%d/transB=%v", m, transB), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(4 * k * n))
				for i := 0; i < b.N; i++ {
					if err := gemmF32(false, transB, m, n, k, 1, a, k, w, ldb, 0, c, n); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// boolInt is 1 for true and 0 for false.
func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
