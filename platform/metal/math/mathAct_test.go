//go:build metal || darwin

package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_ActivationDType(t *testing.T) {
	t.Run("is fp16", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		assert.Equal(t, backend.DTYPE_F16, eng.ActivationDType())
	})
}

func TestMathEngine_actDispatch(t *testing.T) {
	t.Run("empty grid is a no-op", func(t *testing.T) {
		_, eng, ctx := newTestEngine(t)
		assert.NoError(t, eng.actDispatch(ctx, backend.KERNEL_CAST_F32_F16, [3]int{0, 1, 1}, [3]int{256, 1, 1}, nil, nil))
	})

	t.Run("unknown kernel names itself", func(t *testing.T) {
		_, eng, ctx := newTestEngine(t)
		err := eng.actDispatch(ctx, "no_such_act_kernel", [3]int{1, 1, 1}, [3]int{1, 1, 1}, nil, nil)
		assert.ErrorContains(t, err, "no_such_act_kernel not found")
	})
}

func TestMathEngine_CastToAct(t *testing.T) {
	t.Run("scales and rounds to half precision", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const n = 300
		in := ramp(n, 0.25)
		out, err := d.Alloc(2 * n)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(out) })
		require.NoError(t, eng.CastToAct(ctx, devF32(t, d, in), out, n, 2))
		want := make([]float32, n)
		for i := range want {
			want[i] = in[i] * 2
		}
		assertClose(t, want, readF16(t, d, out, n), 0)
	})

	t.Run("saturates at the largest half value", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		out, err := d.Alloc(4)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(out) })
		require.NoError(t, eng.CastToAct(ctx, devF32(t, d, []float32{1e9, -1e9}), out, 2, 1))
		assertClose(t, []float32{65504, -65504}, readF16(t, d, out, 2), 0)
	})

	t.Run("zero elements is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 1)
		assert.NoError(t, eng.CastToAct(ctx, p, p, 0, 1))
	})
}

func TestMathEngine_RMSNormToAct(t *testing.T) {
	t.Run("matches the float64 reference", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const rows, dim = 3, 64
		const eps = float32(1e-6)
		in, gamma := ramp(rows*dim, 0.5), ramp(dim, 0.25)
		out, err := d.Alloc(2 * rows * dim)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(out) })
		require.NoError(t, eng.RMSNormToAct(ctx, devF32(t, d, in), devF32(t, d, gamma), out, rows, dim, eps))
		want := make([]float32, rows*dim)
		for r := 0; r < rows; r++ {
			var ss float64
			for i := 0; i < dim; i++ {
				ss += float64(in[r*dim+i]) * float64(in[r*dim+i])
			}
			inv := 1 / math.Sqrt(ss/dim+float64(eps))
			for i := 0; i < dim; i++ {
				want[r*dim+i] = float32(float64(in[r*dim+i]) * inv * float64(gamma[i]))
			}
		}
		got := readF16(t, d, out, rows*dim)
		for i := range want {
			assert.InDelta(t, float64(want[i]), float64(got[i]), 2e-3*math.Max(1, math.Abs(float64(want[i]))), "index %d", i)
		}
	})
}

func TestMathEngine_RMSNormAddToAct(t *testing.T) {
	t.Run("zero rows is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.RMSNormAddToAct(ctx, p, p, p, nil, 0, 4, 1e-6, 1))
	})
}

func TestMathEngine_RoPEInvFreq(t *testing.T) {
	t.Run("matches theta to the minus two i over head dim", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const headDim = 16
		const theta = float32(10000)
		out := devZeros(t, d, headDim/2)
		require.NoError(t, eng.RoPEInvFreq(ctx, out, headDim, theta))
		want := make([]float32, headDim/2)
		for i := range want {
			want[i] = float32(math.Pow(float64(theta), -float64(2*i)/headDim))
		}
		got := readF32(t, d, out, headDim/2)
		for i := range want {
			assert.InDelta(t, float64(want[i]), float64(got[i]), 1e-5*math.Max(1, float64(want[i])), "index %d", i)
		}
	})

	t.Run("head dim beyond the single threadgroup limit errors", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		assert.ErrorContains(t, eng.RoPEInvFreq(ctx, devZeros(t, d, 1), 2050, 10000), "exceeds")
	})
}

func TestMathEngine_QKVPrep(t *testing.T) {
	t.Run("odd or oversized head dim errors", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		for _, headDim := range []int{7, 2050} {
			assert.ErrorContains(t, eng.QKVPrep(ctx, p, p, p, p, p, 1, 1, 1, headDim, 1e-6), "unsupported headDim", "headDim=%d", headDim)
		}
	})
}

func TestMathEngine_GeGLUConcatAct(t *testing.T) {
	t.Run("inter that is not a multiple of eight errors", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.ErrorContains(t, eng.GeGLUConcatAct(ctx, p, p, 1, 12), "multiple of 8")
	})
}

func TestMathEngine_GeGLUAct(t *testing.T) {
	t.Run("matches gelu tanh of a times b", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const n = 300
		a, b := ramp(n, 0.25), ramp(n, 0.125)
		out, err := d.Alloc(2 * n)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(out) })
		require.NoError(t, eng.GeGLUAct(ctx, devF16(t, d, a), devF16(t, d, b), out, n))
		got := readF16(t, d, out, n)
		for i := 0; i < n; i++ {
			want := geGLUTanhVal(float64(a[i])) * float64(b[i])
			assert.InDelta(t, want, float64(got[i]), 2e-3, "index %d", i)
		}
	})
}

func TestMathEngine_VarlenAttentionAct(t *testing.T) {
	t.Run("unsupported head dim errors", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		for _, headDim := range []int{48, 544} {
			assert.ErrorContains(t, eng.VarlenAttentionAct(ctx, p, p, p, p, p, p, 1, 1, 1, headDim, 0), "head dims", "headDim=%d", headDim)
		}
	})
}

func TestMathEngine_GemmAct(t *testing.T) {
	for _, c := range []struct {
		name    string
		m, n, k int
	}{
		{"simdgroup path", 32, 32, 16},
		{"portable path", 5, 7, 20},
	} {
		t.Run(c.name, func(t *testing.T) {
			d, eng, ctx := newTestEngine(t)
			a, w := ramp(c.m*c.k, 0.25), ramp(c.n*c.k, 0.125)
			out := devZeros(t, d, c.m*c.n)
			require.NoError(t, eng.GemmAct(ctx, devF16(t, d, a), devF16(t, d, w), out, c.m, c.n, c.k, true))
			want := make([]float32, c.m*c.n)
			for i := 0; i < c.m; i++ {
				for j := 0; j < c.n; j++ {
					for p := 0; p < c.k; p++ {
						want[i*c.n+j] += a[i*c.k+p] * w[j*c.k+p]
					}
				}
			}
			assertClose(t, want, readF32(t, d, out, c.m*c.n), 1e-4)
		})
	}

	t.Run("empty output is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.GemmAct(ctx, p, p, p, 0, 8, 8, true))
	})
}

func TestMathEngine_EmbeddingLookupScaled(t *testing.T) {
	t.Run("gathers and scales table rows", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const vocab, dim = 5, 6
		table := ramp(vocab*dim, 0.5)
		ids := []int32{3, 0, 3}
		const scale = float32(2)
		out := devZeros(t, d, len(ids)*dim)
		require.NoError(t, eng.EmbeddingLookupScaled(ctx, devI32(t, d, ids), devF32(t, d, table), out, len(ids), dim, scale))
		var want []float32
		for _, id := range ids {
			for j := 0; j < dim; j++ {
				want = append(want, table[int(id)*dim+j]*scale)
			}
		}
		assertClose(t, want, readF32(t, d, out, len(want)), 1e-6)
	})
}

func TestMathEngine_SegmentMeanPool(t *testing.T) {
	t.Run("averages the rows of each segment", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const dim = 4
		x := ramp(6*dim, 0.5)
		starts, lens := []int32{0, 2}, []int32{2, 4}
		out := devZeros(t, d, 2*dim)
		require.NoError(t, eng.SegmentMeanPool(ctx, devF32(t, d, x), devI32(t, d, starts), devI32(t, d, lens), out, 2, dim))
		want := make([]float32, 2*dim)
		for s := range starts {
			for j := 0; j < dim; j++ {
				for r := 0; r < int(lens[s]); r++ {
					want[s*dim+j] += x[(int(starts[s])+r)*dim+j]
				}
				want[s*dim+j] /= float32(lens[s])
			}
		}
		assertClose(t, want, readF32(t, d, out, len(want)), 1e-5)
	})
}

func TestMathEngine_SegmentMatMul(t *testing.T) {
	t.Run("projects non empty segments only", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const nSeq, n, k = 3, 5, 8
		a, w := ramp(nSeq*k, 0.25), ramp(n*k, 0.125)
		seqLen := []int32{2, 0, 1}
		out := devZeros(t, d, nSeq*n)
		require.NoError(t, eng.SegmentMatMul(ctx, devF32(t, d, a), devF32(t, d, w), out, devI32(t, d, seqLen), nSeq, n, k))
		want := make([]float32, nSeq*n)
		for s := 0; s < nSeq; s++ {
			if seqLen[s] == 0 {
				continue
			}
			for j := 0; j < n; j++ {
				for p := 0; p < k; p++ {
					want[s*n+j] += a[s*k+p] * w[j*k+p]
				}
			}
		}
		assertClose(t, want, readF32(t, d, out, len(want)), 1e-5)
	})

	t.Run("k beyond the staging buffer errors", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.ErrorContains(t, eng.SegmentMatMul(ctx, p, p, p, p, 1, 1, 4096), "exceeds")
	})
}

func TestMathEngine_L2NormRows(t *testing.T) {
	t.Run("normalizes each row in place", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const rows, dim = 3, 40
		x := ramp(rows*dim, 0.5)
		dX := devF32(t, d, x)
		require.NoError(t, eng.L2NormRows(ctx, dX, rows, dim))
		want := make([]float32, rows*dim)
		for r := 0; r < rows; r++ {
			var ss float64
			for i := 0; i < dim; i++ {
				ss += float64(x[r*dim+i]) * float64(x[r*dim+i])
			}
			for i := 0; i < dim; i++ {
				want[r*dim+i] = float32(float64(x[r*dim+i]) / math.Sqrt(ss))
			}
		}
		assertClose(t, want, readF32(t, d, dX, rows*dim), 1e-5)
	})
}
