package math

import (
	"errors"
	stdmath "math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_ActivationDType(t *testing.T) {
	t.Run("activations are fp32", func(t *testing.T) {
		assert.Equal(t, backend.DTYPE_F32, testEngine().ActivationDType())
	})
}

func TestActRun(t *testing.T) {
	t.Run("passes grid and arguments to the kernel", func(t *testing.T) {
		var grid [3]uint32
		var args []any
		err := actRun(func(a *kargs) error { grid, args = a.kc.Grid, a.kc.Args; return nil }, [3]uint32{3, 2, 1}, 1, "x")
		require.NoError(t, err)
		assert.Equal(t, [3]uint32{3, 2, 1}, grid)
		assert.Equal(t, []any{1, "x"}, args)
	})
	t.Run("kernel error is returned", func(t *testing.T) {
		want := errors.New("boom")
		assert.ErrorIs(t, actRun(func(a *kargs) error { return want }, [3]uint32{1, 1, 1}), want)
	})
}

func TestMathEngine_CastToAct(t *testing.T) {
	t.Run("copies and scales", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, testEngine().CastToAct(backend.DriverContext{}, devF([]float32{1, 2, 3}), devF(out), 3, 2))
		assert.Equal(t, []float32{2, 4, 6}, out)
	})
}

func TestMathEngine_RMSNormToAct(t *testing.T) {
	t.Run("matches the rms norm reference per row", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		const rows, dim = 2, 8
		in, gamma := egRand(r, rows*dim, 2), egRand(r, dim, 1)
		out := make([]float32, rows*dim)
		require.NoError(t, testEngine().RMSNormToAct(backend.DriverContext{}, devF(in), devF(gamma), devF(out), rows, dim, 1e-6))
		var want []float64
		for rw := 0; rw < rows; rw++ {
			want = append(want, egNormRef(in, gamma, rw, dim, 1e-6)...)
		}
		egNear(t, want, out, 1e-5, "out")
	})
}

func TestMathEngine_RMSNormAddToAct(t *testing.T) {
	t.Run("adds the normed input to the residual and scales both outputs", func(t *testing.T) {
		r := rand.New(rand.NewSource(2))
		const rows, dim = 2, 8
		in, gamma, resid := egRand(r, rows*dim, 2), egRand(r, dim, 1), egRand(r, rows*dim, 1)
		orig := append([]float32(nil), resid...)
		out := make([]float32, rows*dim)
		require.NoError(t, testEngine().RMSNormAddToAct(backend.DriverContext{}, devF(in), devF(gamma), devF(resid), devF(out), rows, dim, 1e-6, 0.5))
		var want []float64
		for rw := 0; rw < rows; rw++ {
			n := egNormRef(in, gamma, rw, dim, 1e-6)
			for d := 0; d < dim; d++ {
				want = append(want, (float64(orig[rw*dim+d])+n[d])*0.5)
			}
		}
		egNear(t, want, resid, 1e-5, "resid")
		egNear(t, want, out, 1e-5, "out")
	})
}

func TestMathEngine_RoPEInvFreq(t *testing.T) {
	t.Run("theta to the minus 2i over head dim", func(t *testing.T) {
		const hd = 8
		out := make([]float32, hd/2)
		require.NoError(t, testEngine().RoPEInvFreq(backend.DriverContext{}, devF(out), hd, 10000))
		for i := range out {
			assert.InDelta(t, stdmath.Pow(10000, -float64(2*i)/hd), float64(out[i]), 1e-6)
		}
	})
}

func TestMathEngine_QKVPrep(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	const rms = 3.5355339059327378 // sqrt((9+16)/2)
	x, y := 3/rms, 4/rms
	prep := func(pos int32, invFreq float32) []float32 {
		qkv := []float32{3, 4, 3, 4, 3, 4}
		require.NoError(t, e.QKVPrep(ctx, devF(qkv), devF([]float32{1, 2}), devF([]float32{3, 1}), devI([]int32{pos}), devF([]float32{invFreq}), 1, 1, 1, 2, 0))
		return qkv
	}
	t.Run("norm with q and k gammas, unit gamma for v", func(t *testing.T) {
		egNear(t, []float64{x, 2 * y, 3 * x, y, x, y}, prep(0, 1), 1e-5, "qkv")
	})
	t.Run("rope rotates q and k but not v", func(t *testing.T) {
		got := prep(1, float32(stdmath.Pi/2))
		egNear(t, []float64{-2 * y, x, -y, 3 * x, x, y}, got, 1e-5, "qkv")
	})
}

func TestMathEngine_GeGLUConcatAct(t *testing.T) {
	t.Run("gelu of the first half times the second half per row", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		const rows, inter = 2, 8
		in := egRand(r, rows*2*inter, 3)
		out := make([]float32, rows*inter)
		require.NoError(t, testEngine().GeGLUConcatAct(backend.DriverContext{}, devF(in), devF(out), rows, inter))
		var want []float64
		for rw := 0; rw < rows; rw++ {
			for i := 0; i < inter; i++ {
				want = append(want, egGeluRef(float64(in[rw*2*inter+i]))*float64(in[rw*2*inter+inter+i]))
			}
		}
		egNear(t, want, out, 1e-5, "geglu")
	})
}

func TestMathEngine_GeGLUAct(t *testing.T) {
	t.Run("gelu of a times b", func(t *testing.T) {
		r := rand.New(rand.NewSource(4))
		a, b := egRand(r, 5, 3), egRand(r, 5, 2)
		out := make([]float32, 5)
		require.NoError(t, testEngine().GeGLUAct(backend.DriverContext{}, devF(a), devF(b), devF(out), 5))
		want := make([]float64, 5)
		for i := range want {
			want[i] = egGeluRef(float64(a[i])) * float64(b[i])
		}
		egNear(t, want, out, 1e-5, "geglu")
	})
}

func TestMathEngine_VarlenAttentionAct(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	// two tokens, one head, one kv head, head dim 2; per token q|k|v
	qkv := []float32{1, 0, 1, 0, 5, 7, 0, 1, 0, 1, 11, 13}
	run := func() []float32 {
		out := make([]float32, 4)
		require.NoError(t, e.VarlenAttentionAct(ctx, devF(qkv), devF(out), devI([]int32{0}), devI([]int32{2}), devI([]int32{0}), devI([]int32{2}), 1, 1, 1, 2, 0))
		return out
	}
	t.Run("bidirectional softmax with scale 1", func(t *testing.T) {
		p0 := stdmath.E / (stdmath.E + 1)
		p1 := 1 / (stdmath.E + 1)
		// token 0: q=(1,0): s0=1, s1=0 -> weights (p0, p1); token 1: q=(0,1): s0=0, s1=1 -> weights (p1, p0)
		want := []float64{p0*5 + p1*11, p0*7 + p1*13, p1*5 + p0*11, p1*7 + p0*13}
		egNear(t, want, run(), 1e-4, "out")
	})
}

func TestMathEngine_GemmAct(t *testing.T) {
	e := testEngine()
	a := []float32{1, 2, 3, 4, 5, 6}
	w := []float32{1, 0, 1, 0, 1, 0}
	for _, out32 := range []bool{false, true} {
		name := "activation dtype output"
		if out32 {
			name = "fp32 output"
		}
		t.Run(name, func(t *testing.T) {
			out := make([]float32, 4)
			require.NoError(t, e.GemmAct(backend.DriverContext{}, devF(a), devF(w), devF(out), 2, 2, 3, out32))
			assert.Equal(t, []float32{4, 2, 10, 5}, out)
		})
	}
}

func TestMathEngine_EmbeddingLookupScaled(t *testing.T) {
	t.Run("gathers rows and scales them", func(t *testing.T) {
		table := []float32{0, 1, 10, 11, 20, 21}
		out := make([]float32, 4)
		require.NoError(t, testEngine().EmbeddingLookupScaled(backend.DriverContext{}, devI([]int32{2, 1}), devF(table), devF(out), 2, 2, 2))
		assert.Equal(t, []float32{40, 42, 20, 22}, out)
	})
}

func TestMathEngine_SegmentMeanPool(t *testing.T) {
	t.Run("averages each segment", func(t *testing.T) {
		x := []float32{1, 2, 3, 4, 10, 20, 30, 40}
		out := make([]float32, 4)
		require.NoError(t, testEngine().SegmentMeanPool(backend.DriverContext{}, devF(x), devI([]int32{0, 2}), devI([]int32{2, 2}), devF(out), 2, 2))
		assert.Equal(t, []float32{2, 3, 20, 30}, out)
	})
}

func TestMathEngine_SegmentMatMul(t *testing.T) {
	t.Run("one weight matrix per segment", func(t *testing.T) {
		a := []float32{1, 2, 3, 4}
		w := []float32{1, 0, 0, 1, 1, 1}
		out := make([]float32, 6)
		require.NoError(t, testEngine().SegmentMatMul(backend.DriverContext{}, devF(a), devF(w), devF(out), devI([]int32{1, 1}), 2, 3, 2))
		assert.Equal(t, []float32{1, 2, 3, 3, 4, 7}, out)
	})
}

func TestMathEngine_L2NormRows(t *testing.T) {
	t.Run("normalises each row in place, zero row stays zero", func(t *testing.T) {
		x := []float32{3, 4, 0, 0}
		require.NoError(t, testEngine().L2NormRows(backend.DriverContext{}, devF(x), 2, 2))
		assert.InDeltaSlice(t, []float32{0.6, 0.8, 0, 0}, x, 1e-6)
	})
}
