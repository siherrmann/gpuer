package math

import (
	stdmath "math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// hcRand returns n floats uniform in [lo, hi).
func hcRand(r *rand.Rand, n int, lo, hi float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = lo + (hi-lo)*r.Float32()
	}
	return out
}

// hcSig is the float64 logistic function of the references.
func hcSig(x float64) float64 { return 1 / (1 + stdmath.Exp(-x)) }

func TestSigmoid32(t *testing.T) {
	t.Run("is one half at zero and saturates", func(t *testing.T) {
		assert.Equal(t, float32(0.5), sigmoid32(0))
		assert.InDelta(t, 1, sigmoid32(40), 1e-7)
		assert.InDelta(t, 0, sigmoid32(-40), 1e-7)
	})
}

func TestKHCMix(t *testing.T) {
	t.Run("matches the float64 reference", func(t *testing.T) {
		const rows, streams, dim = 3, 4, 37
		r := rand.New(rand.NewSource(1))
		normed, mix := hcRand(r, rows*streams*dim, -2, 2), hcRand(r, rows*streams*dim, -4, 4)
		out := make([]float32, rows*dim)
		require.NoError(t, callKernel(t, "hc_mix_kernel", g1x1, g1x1, f32Ptr(normed), f32Ptr(mix), f32Ptr(out), rows, streams, dim))
		for row := 0; row < rows; row++ {
			for c := 0; c < dim; c++ {
				var want float64
				for s := 0; s < streams; s++ {
					j := (row*streams+s)*dim + c
					want += hcSig(float64(mix[j])) * float64(normed[j])
				}
				assert.InDelta(t, want/streams, out[row*dim+c], 1e-6, "row %d element %d", row, c)
			}
		}
	})
	t.Run("short buffers error", func(t *testing.T) {
		assert.Error(t, callKernel(t, "hc_mix_kernel", g1x1, g1x1, tinyBuf(1), tinyBuf(8), tinyBuf(2), 1, 4, 2))
	})
}

func TestKSigmoidGatedAdd(t *testing.T) {
	t.Run("adds the row into every stream under its own gate", func(t *testing.T) {
		const rows, streams, dim = 2, 4, 19
		r := rand.New(rand.NewSource(2))
		y, logit := hcRand(r, rows*dim, -2, 2), hcRand(r, rows*streams, -4, 4)
		acc := hcRand(r, rows*streams*dim, -1, 1)
		before := append([]float32(nil), acc...)
		require.NoError(t, callKernel(t, "sigmoid_gated_add_kernel", g1x1, g1x1, f32Ptr(y), f32Ptr(logit), f32Ptr(acc), rows, streams, dim, float32(2)))
		for row := 0; row < rows; row++ {
			for s := 0; s < streams; s++ {
				g := 2 * hcSig(float64(logit[row*streams+s]))
				for c := 0; c < dim; c++ {
					j := (row*streams+s)*dim + c
					assert.InDelta(t, float64(before[j])+float64(y[row*dim+c])*g, acc[j], 1e-6, "row %d stream %d element %d", row, s, c)
				}
			}
		}
	})
	t.Run("short buffers error", func(t *testing.T) {
		assert.Error(t, callKernel(t, "sigmoid_gated_add_kernel", g1x1, g1x1, tinyBuf(2), tinyBuf(1), tinyBuf(8), 1, 4, 2, float32(1)))
	})
}

func TestKPLENgramGate(t *testing.T) {
	ref := func(key, query, value []float32, rows, streams, dim int) []float64 {
		out := make([]float64, rows*streams*dim)
		for rs := 0; rs < rows*streams; rs++ {
			var d float64
			for c := 0; c < dim; c++ {
				d += float64(key[rs*dim+c]) * float64(query[rs*dim+c])
			}
			d /= stdmath.Sqrt(float64(dim))
			g := stdmath.Sqrt(stdmath.Max(stdmath.Abs(d), 1e-6))
			if d < 0 {
				g = -g
			} else if d == 0 {
				g = 0
			}
			for c := 0; c < dim; c++ {
				out[rs*dim+c] = hcSig(g) * float64(value[(rs/streams)*dim+c])
			}
		}
		return out
	}
	t.Run("matches the float64 reference", func(t *testing.T) {
		const rows, streams, dim = 3, 4, 64
		r := rand.New(rand.NewSource(3))
		key, query, value := hcRand(r, rows*streams*dim, -2, 2), hcRand(r, rows*streams*dim, -2, 2), hcRand(r, rows*dim, -1, 1)
		out := make([]float32, rows*streams*dim)
		require.NoError(t, callKernel(t, "ple_ngram_gate_kernel", [3]uint32{rows * streams, 1, 1}, g1x1,
			f32Ptr(key), f32Ptr(query), f32Ptr(value), f32Ptr(out), streams, dim))
		want := ref(key, query, value, rows, streams, dim)
		for i := range want {
			assert.InDelta(t, want[i], out[i], 1e-5, "element %d", i)
		}
	})
	t.Run("an orthogonal key gives the half gate", func(t *testing.T) {
		key, query, value := []float32{1, 0}, []float32{0, 1}, []float32{3, 5}
		out := make([]float32, 2)
		require.NoError(t, callKernel(t, "ple_ngram_gate_kernel", g1x1, g1x1, f32Ptr(key), f32Ptr(query), f32Ptr(value), f32Ptr(out), 1, 2))
		assert.Equal(t, []float32{1.5, 2.5}, out)
	})
}
