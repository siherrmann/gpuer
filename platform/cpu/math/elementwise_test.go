package math

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFastExp(t *testing.T) {
	t.Run("accuracy and saturation of exp erf tanh", func(t *testing.T) {
		var maxExp, maxErf, maxTanh float64
		for x := -80.0; x <= 80; x += 0.0137 {
			x = float64(float32(x))
			want := math.Exp(x)
			got := float64(fastExp(float32(x)))
			if want > 1e-37 {
				maxExp = math.Max(maxExp, math.Abs(got-want)/want)
			}
		}
		for x := -6.0; x <= 6; x += 0.0011 {
			x = float64(float32(x))
			maxErf = math.Max(maxErf, math.Abs(float64(fastErf(float32(x)))-math.Erf(x)))
			maxTanh = math.Max(maxTanh, math.Abs(float64(fastTanh(float32(x)))-math.Tanh(x)))
		}
		t.Logf("max rel err exp=%.2e, abs err erf=%.2e tanh=%.2e", maxExp, maxErf, maxTanh)
		assert.LessOrEqual(t, maxExp, 5e-7, "exp")
		assert.LessOrEqual(t, maxErf, 5e-7, "erf")
		assert.LessOrEqual(t, maxTanh, 5e-7, "tanh")
		assert.Equal(t, float32(0), fastExp(-200))
		assert.False(t, math.IsInf(float64(fastExp(200)), 0))
	})
	t.Run("known values", func(t *testing.T) {
		assert.InDelta(t, 1.0, float64(fastExp(0)), 1e-6)
		assert.InDelta(t, math.E, float64(fastExp(1)), 1e-5)
		assert.InDelta(t, math.Exp(-1), float64(fastExp(-1)), 1e-6)
	})
	t.Run("underflow returns zero", func(t *testing.T) {
		assert.Equal(t, float32(0), fastExp(-100))
	})
	t.Run("overflow is clamped to a finite value", func(t *testing.T) {
		assert.False(t, math.IsInf(float64(fastExp(1000)), 0))
	})

}

func TestMathEngine_GELU(t *testing.T) {
	t.Run("all activations match the reference implementation", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(31))
		type un func(ctx backend.DriverContext, in, out backend.DevicePtr, n int) error
		for _, n := range []int{1, 100, 5000, 300000} {
			x := randFloats(r, n, 6)
			for name, c := range map[string][2]un{
				"GELU":      {e.GELU, e.GELURef},
				"GELUTanh":  {e.GELUTanh, e.GELUTanhRef},
				"QuickGELU": {e.QuickGELU, e.QuickGELURef},
				"SiLU":      {e.SiLU, e.SiLURef},
				"Sigmoid":   {e.Sigmoid, e.SigmoidRef},
				"ReLU":      {e.ReLU, e.ReLURef},
			} {
				got, want := make([]float32, n), make([]float32, n)
				require.NoError(t, c[0](ctx, devF(x), devF(got), n))
				require.NoError(t, c[1](ctx, devF(x), devF(want), n))
				assertClose(t, name, got, want, 2e-6, 2e-6)
			}
			got, want := make([]float32, n), make([]float32, n)
			_ = e.SoftCap(ctx, devF(x), devF(got), 30, n)
			_ = e.SoftCapRef(ctx, devF(x), devF(want), 30, n)
			assertClose(t, "SoftCap", got, want, 2e-6, 3e-6)

			g, u := randFloats(r, n, 6), randFloats(r, n, 3)
			for name, c := range map[string][2]func(backend.DriverContext, backend.DevicePtr, backend.DevicePtr, backend.DevicePtr, int) error{
				"SwiGLU": {e.SwiGLU, e.SwiGLURef},
			} {
				got, want := make([]float32, n), make([]float32, n)
				_ = c[0](ctx, devF(g), devF(u), devF(got), n)
				_ = c[1](ctx, devF(g), devF(u), devF(want), n)
				assertClose(t, name, got, want, 2e-6, 3e-6)
			}
		}
	})
	e := testEngine()
	t.Run("known values", func(t *testing.T) {
		out := applyUnary(t, e.GELU, []float32{0, 1, -1, 6, -6})
		assert.Equal(t, float32(0), out[0])
		assert.InDelta(t, geluErfRef(1), float64(out[1]), 1e-6)
		assert.InDelta(t, geluErfRef(-1), float64(out[2]), 1e-6)
		assert.InDelta(t, 6.0, float64(out[3]), 1e-5)
		assert.InDelta(t, 0.0, float64(out[4]), 1e-5)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.GELU(backend.DriverContext{}, devF(make([]float32, 1)), devF(make([]float32, 4)), 4))
	})

}

func TestMathEngine_ElementwiseAdd(t *testing.T) {
	t.Run("elementwise ops match the reference implementation", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(32))
		for _, n := range []int{1, 1000, 200000} {
			a, b := randFloats(r, n, 3), randFloats(r, n, 3)
			b[n/2] = 0
			for name, c := range map[string][2]func(backend.DriverContext, backend.DevicePtr, backend.DevicePtr, backend.DevicePtr, int) error{
				"Add": {e.ElementwiseAdd, e.ElementwiseAddRef},
				"Mul": {e.ElementwiseMul, e.ElementwiseMulRef},
			} {
				got, want := make([]float32, n), make([]float32, n)
				_ = c[0](ctx, devF(a), devF(b), devF(got), n)
				_ = c[1](ctx, devF(a), devF(b), devF(want), n)
				assertClose(t, name, got, want, 0, 0)
			}
			acc1, acc2 := clone(a), clone(a)
			_ = e.ResidualAdd(ctx, devF(acc1), devF(b), n)
			_ = e.ResidualAddRef(ctx, devF(acc2), devF(b), n)
			assertClose(t, "ResidualAdd", acc1, acc2, 0, 0)

			s1, s2 := make([]float32, n), make([]float32, n)
			_ = e.Scale(ctx, devF(a), devF(s1), n, 0.37)
			_ = e.ScaleRef(ctx, devF(a), devF(s2), n, 0.37)
			assertClose(t, "Scale", s1, s2, 0, 0)

			as1, as2 := make([]float32, n), make([]float32, n)
			_ = e.AddAndScale(ctx, devF(a), devF(b), devF(as1), 0.5, n)
			_ = e.AddAndScaleRef(ctx, devF(a), devF(b), devF(as2), 0.5, n)
			assertClose(t, "AddAndScale", as1, as2, 0, 0)
		}
		rows, cols := 700, 300
		x, bias := randFloats(r, rows*cols, 2), randFloats(r, cols, 2)
		g, w := make([]float32, rows*cols), make([]float32, rows*cols)
		_ = e.BiasAdd(ctx, devF(x), devF(bias), devF(g), rows, cols)
		_ = e.BiasAddRef(ctx, devF(x), devF(bias), devF(w), rows, cols)
		assertClose(t, "BiasAdd", g, w, 0, 0)
	})
}

func TestMathEngine_RMSNorm(t *testing.T) {
	t.Run("norms and softmax match the reference implementation", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(33))
		for _, shape := range [][2]int{{1, 5120}, {1, 7}, {37, 130}, {512, 1024}} {
			rows, cols := shape[0], shape[1]
			x := randFloats(r, rows*cols, 4)
			w, b := randFloats(r, cols, 1), randFloats(r, cols, 1)
			for _, nt := range []backend.NormType{backend.NORM_TYPE_STANDARD, backend.NORM_TYPE_GEMMA} {
				g, want := make([]float32, rows*cols), make([]float32, rows*cols)
				require.NoError(t, e.RMSNorm(ctx, devF(x), devF(w), devF(g), rows, cols, 1e-6, nt))
				_ = e.RMSNormRef(ctx, devF(x), devF(w), devF(want), rows, cols, 1e-6, nt)
				assertClose(t, "RMSNorm", g, want, 1e-5, 1e-6)
			}
			g, want := make([]float32, rows*cols), make([]float32, rows*cols)
			_ = e.LayerNorm(ctx, devF(x), devF(w), devF(b), devF(g), rows, cols, 1e-5)
			_ = e.LayerNormRef(ctx, devF(x), devF(w), devF(b), devF(want), rows, cols, 1e-5)
			assertClose(t, "LayerNorm", g, want, 1e-5, 1e-5)

			for _, scale := range []float32{1, 0.125, -0.5} {
				g, want := make([]float32, rows*cols), make([]float32, rows*cols)
				_ = e.Softmax(ctx, devF(x), devF(g), rows, cols, scale)
				_ = e.SoftmaxRef(ctx, devF(x), devF(want), rows, cols, scale)
				assertClose(t, "Softmax", g, want, 1e-5, 1e-7)
			}
		}
		require.Error(t, e.RMSNorm(ctx, devF(make([]float32, 4)), devF(make([]float32, 8)), devF(make([]float32, 8)), 1, 8, 1e-6), "expected short-buffer error")
	})
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("standard norm of a known row", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.RMSNorm(ctx, devF([]float32{3, 4}), devF([]float32{1, 2}), devF(out), 1, 2, 0))
		inv := 1 / math.Sqrt(12.5)
		assert.InDelta(t, 3*inv, float64(out[0]), 1e-6)
		assert.InDelta(t, 4*inv*2, float64(out[1]), 1e-6)
	})
	t.Run("gemma norm scales by one plus weight", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.RMSNorm(ctx, devF([]float32{3, 4}), devF([]float32{0, 1}), devF(out), 1, 2, 0, backend.NORM_TYPE_GEMMA))
		inv := 1 / math.Sqrt(12.5)
		assert.InDelta(t, 3*inv, float64(out[0]), 1e-6)
		assert.InDelta(t, 4*inv*2, float64(out[1]), 1e-6)
	})
	t.Run("rows are normalized independently", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.RMSNorm(ctx, devF([]float32{1, 1, 10, 10}), devF([]float32{1, 1}), devF(out), 2, 2, 0))
		assert.InDelta(t, 1.0, float64(out[0]), 1e-6)
		assert.InDelta(t, 1.0, float64(out[2]), 1e-6)
	})
	t.Run("short input errors", func(t *testing.T) {
		err := e.RMSNorm(ctx, devF(make([]float32, 4)), devF(make([]float32, 8)), devF(make([]float32, 8)), 1, 8, 1e-6)
		assert.ErrorContains(t, err, "RMSNorm")
	})
	t.Run("short weight errors", func(t *testing.T) {
		err := e.RMSNorm(ctx, devF(make([]float32, 8)), devF(make([]float32, 2)), devF(make([]float32, 8)), 1, 8, 1e-6)
		assert.ErrorContains(t, err, "weight")
	})

}

func TestMathEngine_RoPE2D3D(t *testing.T) {
	t.Run("matches the reference implementation", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(34))
		for _, c := range []struct{ b, s, h, hd, dims int }{{1, 1, 4, 8, 1}, {2, 5, 3, 8, 2}, {1, 300, 8, 64, 1}, {2, 130, 4, 16, 2}} {
			n := c.b * c.s * c.h * c.hd
			q, k := randFloats(r, n, 1), randFloats(r, n, 1)
			q1, k1, q2, k2 := clone(q), clone(k), clone(q), clone(k)
			require.NoError(t, e.RoPE2D3D(ctx, devF(q1), devF(k1), c.b, c.s, c.h, c.hd, c.dims, 10000))
			_ = e.RoPE2D3DRef(ctx, devF(q2), devF(k2), c.b, c.s, c.h, c.hd, c.dims, 10000)
			assertClose(t, "RoPE q", q1, q2, 1e-6, 1e-6)
			assertClose(t, "RoPE k", k1, k2, 1e-6, 1e-6)
		}
	})
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("invalid head dim or dims errors", func(t *testing.T) {
		q := devF(make([]float32, 8))
		assert.ErrorContains(t, e.RoPE2D3D(ctx, q, nil, 1, 1, 1, 8, 0, 10000), "invalid")
		assert.ErrorContains(t, e.RoPE2D3D(ctx, q, nil, 1, 1, 1, 0, 1, 10000), "invalid")
	})
	t.Run("position zero is the identity", func(t *testing.T) {
		q := []float32{1, 2, 3, 4}
		k := []float32{5, 6, 7, 8}
		require.NoError(t, e.RoPE2D3D(ctx, devF(q), devF(k), 1, 1, 1, 4, 1, 10000))
		assert.Equal(t, []float32{1, 2, 3, 4}, q)
		assert.Equal(t, []float32{5, 6, 7, 8}, k)
	})
	t.Run("position one rotates the first pair by one radian", func(t *testing.T) {
		q := []float32{1, 0, 1, 0} // seq 0, seq 1 (headDim 2)
		require.NoError(t, e.RoPE2D3D(ctx, devF(q), nil, 1, 2, 1, 2, 1, 10000))
		assert.InDelta(t, 1.0, float64(q[0]), 1e-6)
		assert.InDelta(t, 0.0, float64(q[1]), 1e-6)
		assert.InDelta(t, math.Cos(1), float64(q[2]), 1e-6)
		assert.InDelta(t, math.Sin(1), float64(q[3]), 1e-6)
	})
	t.Run("preserves vector norm", func(t *testing.T) {
		r := rand.New(rand.NewSource(63))
		q := randFloats(r, 5*8, 1)
		before := clone(q)
		require.NoError(t, e.RoPE2D3D(ctx, devF(q), nil, 1, 5, 1, 8, 1, 10000))
		for s := 0; s < 5; s++ {
			var a, b float64
			for d := 0; d < 8; d++ {
				a += float64(before[s*8+d] * before[s*8+d])
				b += float64(q[s*8+d] * q[s*8+d])
			}
			assert.InDelta(t, a, b, 1e-5)
		}
	})

}

func TestMathEngine_GPUTopKBatch(t *testing.T) {
	t.Run("matches the reference implementation", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(36))
		for _, c := range []struct{ vocab, batch, k int }{{100, 2, 5}, {40000, 2, 40}, {250000, 3, 64}, {50, 1, 64}} {
			x := randFloats(r, c.vocab*c.batch, 5)
			for i := 0; i < c.vocab*c.batch; i += 97 {
				x[i] = 7
			}
			x[3] = float32(math.Inf(-1))
			x[5] = float32(math.NaN())
			x1, x2 := clone(x), clone(x)
			v1, v2 := make([]float32, c.batch*c.k), make([]float32, c.batch*c.k)
			i1, i2 := make([]int32, c.batch*c.k), make([]int32, c.batch*c.k)
			require.NoError(t, e.GPUTopKBatch(ctx, devF(x1), devF(v1), devI(i1), c.k, c.vocab, c.batch))
			_ = e.GPUTopKBatchRef(ctx, devF(x2), devF(v2), devI(i2), c.k, c.vocab, c.batch)
			assertClose(t, "topk vals", v1, v2, 0, 0)
			for i := range i1 {
				require.Equalf(t, i2[i], i1[i], "vocab=%d k=%d: idx[%d]", c.vocab, c.k, i)
			}
			assertClose(t, "topk masked logits", x1, x2, 0, 0)
		}
	})
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("selects the largest values in order", func(t *testing.T) {
		logits := []float32{1, 5, 3, 2}
		vals, idx := make([]float32, 2), make([]int32, 2)
		require.NoError(t, e.GPUTopKBatch(ctx, devF(logits), devF(vals), devI(idx), 2, 4, 1))
		assert.Equal(t, []float32{5, 3}, vals)
		assert.Equal(t, []int32{1, 2}, idx)
	})
	t.Run("selected logits are masked in the input", func(t *testing.T) {
		logits := []float32{1, 5, 3, 2}
		require.NoError(t, e.GPUTopKBatch(ctx, devF(logits), devF(make([]float32, 2)), devI(make([]int32, 2)), 2, 4, 1))
		assert.Equal(t, []float32{1, -1e30, -1e30, 2}, logits)
	})
	t.Run("k larger than vocab pads with sentinels", func(t *testing.T) {
		logits := []float32{2, 1}
		vals, idx := make([]float32, 3), make([]int32, 3)
		require.NoError(t, e.GPUTopKBatch(ctx, devF(logits), devF(vals), devI(idx), 3, 2, 1))
		assert.Equal(t, []float32{2, 1, -1e30}, vals)
		assert.Equal(t, []int32{0, 1, -1}, idx)
	})
	t.Run("non-positive k is a no-op", func(t *testing.T) {
		logits := []float32{2, 1}
		require.NoError(t, e.GPUTopKBatch(ctx, devF(logits), devF(make([]float32, 1)), devI(make([]int32, 1)), 0, 2, 1))
		assert.Equal(t, []float32{2, 1}, logits)
	})
	t.Run("batch rows are independent", func(t *testing.T) {
		logits := []float32{1, 9, 8, 2, 3, 4}
		vals, idx := make([]float32, 2), make([]int32, 2)
		require.NoError(t, e.GPUTopKBatch(ctx, devF(logits), devF(vals), devI(idx), 1, 3, 2))
		assert.Equal(t, []float32{9, 4}, vals)
		assert.Equal(t, []int32{1, 2}, idx)
	})

}

func TestMathEngine_EmbeddingLookup(t *testing.T) {
	t.Run("decodes every format", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(37))
		const rows, dim = 9, 256
		src := randFloats(r, rows*dim, 1)

		q4buf, q4ref := packRows(packQ4_0GGUF, src, rows, dim)
		q8buf, q8ref := packRows(packQ8_0GGUF, src, rows, dim)
		q6buf, q6ref := packRows(func(f []float32) ([]byte, []float32) { return packQ6_KGGUF(f, r) }, src, rows, dim)
		f16 := make([]byte, rows*dim*2)
		f16ref := make([]float32, rows*dim)
		bf := make([]byte, rows*dim*2)
		bfref := make([]float32, rows*dim)
		for i, v := range src {
			h := floatToHalfBits(v)
			f16[2*i], f16[2*i+1] = byte(h), byte(h>>8)
			f16ref[i] = fp16ToFloat32(h)
			bits := math.Float32bits(v) >> 16
			bf[2*i], bf[2*i+1] = byte(bits), byte(bits>>8)
			bfref[i] = math.Float32frombits(bits << 16)
		}
		for name, c := range map[string]struct {
			qt    backend.QuantType
			bytes []byte
			ref   []float32
		}{
			"q4_0": {backend.QUANT_Q_4_0, q4buf, q4ref},
			"q8_0": {backend.QUANT_Q_8_0, q8buf, q8ref},
			"q6_k": {backend.QUANT_Q_6_K, q6buf, q6ref},
			"fp16": {backend.QUANT_FP_16, f16, f16ref},
			"bf16": {backend.QUANT_BF_16, bf, bfref},
			"fp32": {backend.QUANT_FP_32, float32Bytes(src), src},
		} {
			table := cpu.WrapBytes(c.bytes)
			for _, tok := range []int{0, 4, rows - 1} {
				out := make([]float32, dim)
				require.NoError(t, e.EmbeddingLookup(ctx, table, devF(out), tok, dim, c.qt, 2))
				want := make([]float32, dim)
				for i := range want {
					want[i] = c.ref[tok*dim+i] * 2
				}
				assertClose(t, name+" EmbeddingLookup", out, want, 1e-5, 1e-6)
			}
			toks := []int32{3, 0, 8, 3}
			out := make([]float32, len(toks)*dim)
			require.NoError(t, e.BatchEmbeddingLookup(ctx, table, devF(out), devI(toks), len(toks), dim, c.qt, 0))
			for s, tok := range toks {
				assertClose(t, name+" BatchEmbeddingLookup", out[s*dim:(s+1)*dim], c.ref[int(tok)*dim:(int(tok)+1)*dim], 1e-5, 1e-6)
			}
			untouched := []float32{1, 2, 3}
			_ = e.EmbeddingLookup(ctx, table, devF(untouched), rows+5, dim, c.qt, 1)
			assert.Equalf(t, []float32{1, 2, 3}, untouched, "%s: out-of-range token wrote to the output", name)
		}
	})
	e := testEngine()
	ctx := backend.DriverContext{}
	table := cpu.WrapBytes(float32Bytes([]float32{1, 2, 3, 4, 5, 6}))
	t.Run("zero scale means one", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.EmbeddingLookup(ctx, table, devF(out), 1, 3, backend.QUANT_FP_32, 0))
		assert.Equal(t, []float32{4, 5, 6}, out)
	})
	t.Run("scale is applied", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.EmbeddingLookup(ctx, table, devF(out), 0, 3, backend.QUANT_FP_32, 10))
		assert.Equal(t, []float32{10, 20, 30}, out)
	})
	t.Run("out of range token leaves the output untouched", func(t *testing.T) {
		out := []float32{7, 7, 7}
		require.NoError(t, e.EmbeddingLookup(ctx, table, devF(out), 5, 3, backend.QUANT_FP_32, 1))
		assert.Equal(t, []float32{7, 7, 7}, out)
	})

}

func TestMathEngine_CrossAttentionCausal(t *testing.T) {
	t.Run("matches the reference implementation", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(38))
		for _, c := range []struct{ b, h, sq, skv, d int }{{1, 1, 1, 1, 8}, {2, 3, 7, 9, 16}, {1, 4, 64, 64, 32}, {2, 8, 130, 200, 64}} {
			q := randFloats(r, c.b*c.h*c.sq*c.d, 1)
			k := randFloats(r, c.b*c.h*c.skv*c.d, 1)
			v := randFloats(r, c.b*c.h*c.skv*c.d, 1)
			scale := float32(1 / math.Sqrt(float64(c.d)))
			for _, causal := range []bool{false, true} {
				got := make([]float32, len(q))
				want := make([]float32, len(q))
				require.NoError(t, e.CrossAttentionCausal(ctx, devF(q), devF(k), devF(v), devF(got), c.b, c.sq, c.skv, c.h, c.d, scale, causal))
				_ = e.CrossAttentionCausalRef(ctx, devF(q), devF(k), devF(v), devF(want), c.b, c.sq, c.skv, c.h, c.d, scale, causal)
				assertClose(t, "attention", got, want, 1e-4, 1e-5)
			}
		}
	})
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("single key returns its value", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CrossAttentionCausal(ctx, devF([]float32{1, 0}), devF([]float32{1, 0}), devF([]float32{3, 4}), devF(out), 1, 1, 1, 1, 2, 1, false))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 4.0, float64(out[1]), 1e-5)
	})
	t.Run("causal first query sees only the first key", func(t *testing.T) {
		q := []float32{1, 0, 1, 0}
		k := []float32{1, 0, 5, 0}
		v := []float32{1, 1, 9, 9}
		out := make([]float32, 4)
		require.NoError(t, e.CrossAttentionCausal(ctx, devF(q), devF(k), devF(v), devF(out), 1, 2, 2, 1, 2, 1, true))
		assert.InDelta(t, 1.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 1.0, float64(out[1]), 1e-5)
		assert.Greater(t, out[2], float32(1))
	})
	t.Run("non-causal attends everything", func(t *testing.T) {
		q := []float32{0, 0}
		k := []float32{0, 0, 0, 0}
		v := []float32{2, 2, 4, 4}
		out := make([]float32, 2)
		require.NoError(t, e.CrossAttentionCausal(ctx, devF(q), devF(k), devF(v), devF(out), 1, 1, 2, 1, 2, 1, false))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
	})
	t.Run("empty key sequence is a no-op", func(t *testing.T) {
		out := []float32{7, 7}
		require.NoError(t, e.CrossAttentionCausal(ctx, devF([]float32{1, 0}), devF(make([]float32, 2)), devF(make([]float32, 2)), devF(out), 1, 1, 0, 1, 2, 1, false))
		assert.Equal(t, []float32{7, 7}, out)
	})
	t.Run("short buffers error", func(t *testing.T) {
		ok := devF(make([]float32, 8))
		short := devF(make([]float32, 1))
		assert.ErrorContains(t, e.CrossAttentionCausal(ctx, short, ok, ok, ok, 1, 2, 2, 1, 4, 1, false), "q/out")
		assert.ErrorContains(t, e.CrossAttentionCausal(ctx, ok, short, ok, ok, 1, 2, 2, 1, 4, 1, false), "k/v")
	})

}

func TestMathEngine_GeGLU(t *testing.T) {
	t.Run("uses tanh GELU", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		r := rand.New(rand.NewSource(41))
		for _, n := range []int{7, 5000, 100000} {
			g, u := randFloats(r, n, 6), randFloats(r, n, 3)
			got := make([]float32, n)
			require.NoError(t, e.GeGLU(backend.DriverContext{}, devF(g), devF(u), devF(got), n))
			want := make([]float32, n)
			for i := range want {
				x := float64(g[i])
				gelu := 0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x)))
				want[i] = float32(gelu * float64(u[i]))
			}
			assertClose(t, "GeGLU", got, want, 3e-6, 3e-6)
		}
	})
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("zero gate gives zero", func(t *testing.T) {
		out := []float32{9}
		require.NoError(t, e.GeGLU(ctx, devF([]float32{0}), devF([]float32{4}), devF(out), 1))
		assert.Equal(t, float32(0), out[0])
	})
	t.Run("short operand errors", func(t *testing.T) {
		ok := make([]float32, 4)
		assert.ErrorContains(t, e.GeGLU(ctx, devF(make([]float32, 1)), devF(ok), devF(ok), 4), "GeGLU")
	})

}

func TestFastErf(t *testing.T) {
	cases := []struct {
		name string
		in   float32
		want float64
	}{
		{"zero", 0, 0},
		{"half", 0.5, math.Erf(0.5)},
		{"one", 1, math.Erf(1)},
		{"negative is odd", -1, math.Erf(-1)},
		{"saturates high", 8, 1},
		{"saturates low", -8, -1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.InDelta(t, c.want, float64(fastErf(c.in)), 1e-6)
		})
	}

}

func TestFastTanh(t *testing.T) {
	cases := []struct {
		name string
		in   float32
		want float64
	}{
		{"zero", 0, 0},
		{"one", 1, math.Tanh(1)},
		{"negative is odd", -2, math.Tanh(-2)},
		{"clamps above nine", 50, 1},
		{"clamps below minus nine", -50, -1},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.InDelta(t, c.want, float64(fastTanh(c.in)), 1e-6)
		})
	}

}

func TestCheckLen(t *testing.T) {
	t.Run("all long enough", func(t *testing.T) {
		assert.NoError(t, checkLen("op", 4, 4, 5, 100))
	})
	t.Run("no lengths", func(t *testing.T) {
		assert.NoError(t, checkLen("op", 4))
	})
	t.Run("short buffer names op and sizes", func(t *testing.T) {
		err := checkLen("Foo", 8, 8, 3)
		require.Error(t, err)
		assert.ErrorContains(t, err, "cpu Foo")
		assert.ErrorContains(t, err, "holds 3")
		assert.ErrorContains(t, err, "need 8")
	})

}

func TestGeluErf(t *testing.T) {
	t.Run("known values", func(t *testing.T) {
		assert.InDelta(t, 0.0, float64(geluErf(0)), 1e-7)
		assert.InDelta(t, geluErfRef(1), float64(geluErf(1)), 1e-6)
		assert.InDelta(t, geluErfRef(-1), float64(geluErf(-1)), 1e-6)
	})
	t.Run("asymptotes", func(t *testing.T) {
		assert.InDelta(t, 6.0, float64(geluErf(6)), 1e-5)
		assert.InDelta(t, 0.0, float64(geluErf(-6)), 1e-5)
	})

}

func TestUnary(t *testing.T) {
	t.Run("applies f to every element", func(t *testing.T) {
		in := []float32{1, 2, 3}
		out := make([]float32, 3)
		require.NoError(t, unary("dbl", devF(in), devF(out), 3, 1, func(x float32) float32 { return 2 * x }))
		assert.Equal(t, []float32{2, 4, 6}, out)
	})
	t.Run("large input is split across workers", func(t *testing.T) {
		n := 200000
		in := make([]float32, n)
		for i := range in {
			in[i] = float32(i)
		}
		out := make([]float32, n)
		require.NoError(t, unary("inc", devF(in), devF(out), n, 1024, func(x float32) float32 { return x + 1 }))
		for i := range out {
			if out[i] != in[i]+1 {
				require.Equal(t, in[i]+1, out[i], "index %d", i)
			}
		}
	})
	t.Run("short input errors", func(t *testing.T) {
		err := unary("op", devF(make([]float32, 2)), devF(make([]float32, 4)), 4, 1, func(x float32) float32 { return x })
		assert.ErrorContains(t, err, "cpu op")
	})
	t.Run("short output errors", func(t *testing.T) {
		err := unary("op", devF(make([]float32, 4)), devF(make([]float32, 2)), 4, 1, func(x float32) float32 { return x })
		assert.Error(t, err)
	})

}

func TestBinary(t *testing.T) {
	t.Run("applies f pairwise", func(t *testing.T) {
		a, b := []float32{1, 2, 3}, []float32{4, 5, 6}
		out := make([]float32, 3)
		require.NoError(t, binary("sub", devF(a), devF(b), devF(out), 3, func(x, y float32) float32 { return y - x }))
		assert.Equal(t, []float32{3, 3, 3}, out)
	})
	t.Run("any short operand errors", func(t *testing.T) {
		ok, short := make([]float32, 4), make([]float32, 2)
		f := func(x, y float32) float32 { return x }
		assert.Error(t, binary("op", devF(short), devF(ok), devF(ok), 4, f))
		assert.Error(t, binary("op", devF(ok), devF(short), devF(ok), 4, f))
		assert.Error(t, binary("op", devF(ok), devF(ok), devF(short), 4, f))
	})

}

func TestNewTopK(t *testing.T) {
	t.Run("seeded with sentinels", func(t *testing.T) {
		tk := newTopK(3)
		assert.Equal(t, []float32{-1e30, -1e30, -1e30}, tk.vals)
		assert.Equal(t, []int32{-1, -1, -1}, tk.idx)
	})
	t.Run("zero k is empty", func(t *testing.T) {
		tk := newTopK(0)
		assert.Empty(t, tk.vals)
		assert.Empty(t, tk.idx)
	})

}

func TestTopKList_offer(t *testing.T) {
	t.Run("keeps descending order", func(t *testing.T) {
		tk := newTopK(3)
		for i, v := range []float32{2, 9, 5, 7, 1} {
			tk.offer(v, int32(i))
		}
		assert.Equal(t, []float32{9, 7, 5}, tk.vals)
		assert.Equal(t, []int32{1, 3, 2}, tk.idx)
	})
	t.Run("value not above the minimum is ignored", func(t *testing.T) {
		tk := newTopK(2)
		tk.offer(5, 0)
		tk.offer(4, 1)
		tk.offer(4, 2)
		assert.Equal(t, []int32{0, 1}, tk.idx)
	})
	t.Run("NaN is rejected", func(t *testing.T) {
		tk := newTopK(2)
		tk.offer(float32(math.NaN()), 0)
		assert.Equal(t, []int32{-1, -1}, tk.idx)
	})

}

func TestEmbedRowBytes(t *testing.T) {
	t.Run("per format", func(t *testing.T) {
		cases := []struct {
			name string
			qt   backend.QuantType
			want int
		}{
			{"fp32", backend.QUANT_FP_32, 256 * 4},
			{"fp16", backend.QUANT_FP_16, 256 * 2},
			{"bf16", backend.QUANT_BF_16, 256 * 2},
			{"fp8", backend.QUANT_FP_8, 256},
		}
		for _, c := range cases {
			got, ok := embedRowBytes(c.qt, 256)
			assert.True(t, ok, c.name)
			assert.Equal(t, c.want, got, c.name)
		}
	})
	t.Run("quantized formats use the block layout", func(t *testing.T) {
		for _, qt := range []backend.QuantType{backend.QUANT_Q_4_0, backend.QUANT_Q_8_0, backend.QUANT_Q_4_K, backend.QUANT_Q_6_K} {
			want, wantOK := quantRowBytes(qt, 256)
			got, ok := embedRowBytes(qt, 256)
			assert.Equal(t, want, got)
			assert.Equal(t, wantOK, ok)
		}
	})
	t.Run("unaligned dimension pads the row to whole blocks", func(t *testing.T) {
		got, ok := embedRowBytes(backend.QUANT_Q_8_0, 33)
		assert.True(t, ok)
		assert.Equal(t, 2*Q_8_0_BLOCK_BYTES, got)
	})
	t.Run("Q5_K row size", func(t *testing.T) {
		got, ok := embedRowBytes(backend.QUANT_Q_5_K, 256)
		assert.True(t, ok)
		assert.Equal(t, 176, got)
	})

}

func TestEmbedRow(t *testing.T) {
	f32Table := float32Bytes([]float32{1, 2, 3, 4, 5, 6})
	t.Run("fp32 row with scale", func(t *testing.T) {
		dst := make([]float32, 3)
		require.True(t, embedRow(f32Table, 1, 3, backend.QUANT_FP_32, dst, 2))
		assert.Equal(t, []float32{8, 10, 12}, dst)
	})
	t.Run("invalid arguments return false", func(t *testing.T) {
		dst := make([]float32, 3)
		assert.True(t, embedRow(f32Table, -1, 3, backend.QUANT_FP_32, dst, 1), "negative token is clamped to row 0")
		assert.Equal(t, []float32{1, 2, 3}, dst)
		assert.False(t, embedRow(f32Table, 2, 3, backend.QUANT_FP_32, dst, 1), "token past table")
		assert.False(t, embedRow(f32Table, 0, 0, backend.QUANT_FP_32, dst, 1), "zero dim")
		assert.False(t, embedRow(f32Table, 0, 3, backend.QUANT_FP_32, nil, 1), "empty dst")
		assert.False(t, embedRow(f32Table, 0, 33, backend.QUANT_Q_8_0, make([]float32, 33), 1), "padded quant row past the table")
	})
	t.Run("dst shorter than dim copies a prefix", func(t *testing.T) {
		dst := make([]float32, 2)
		require.True(t, embedRow(f32Table, 0, 3, backend.QUANT_FP_32, dst, 1))
		assert.Equal(t, []float32{1, 2}, dst)
	})
	t.Run("dst longer than dim leaves the tail", func(t *testing.T) {
		dst := []float32{0, 0, 0, 99}
		require.True(t, embedRow(f32Table, 0, 3, backend.QUANT_FP_32, dst, 1))
		assert.Equal(t, []float32{1, 2, 3, 99}, dst)
	})
	t.Run("fp8 divides by 127", func(t *testing.T) {
		table := []byte{127, 0x81, 0}
		dst := make([]float32, 3)
		require.True(t, embedRow(table, 0, 3, backend.QUANT_FP_8, dst, 1))
		assert.InDelta(t, 1.0, float64(dst[0]), 1e-6)
		assert.InDelta(t, -127.0/127.0, float64(dst[1]), 1e-6)
		assert.Equal(t, float32(0), dst[2])
	})
	t.Run("bf16 widens by shifting", func(t *testing.T) {
		bits := math.Float32bits(1.5) >> 16
		table := []byte{byte(bits), byte(bits >> 8)}
		dst := make([]float32, 1)
		require.True(t, embedRow(table, 0, 1, backend.QUANT_BF_16, dst, 1))
		assert.Equal(t, float32(1.5), dst[0])
	})
	t.Run("quantized row with short dst", func(t *testing.T) {
		src := randFloats(rand.New(rand.NewSource(5)), 64, 1)
		buf, ref := packQ8_0GGUF(src)
		full := make([]float32, 64)
		short := make([]float32, 40)
		require.True(t, embedRow(buf, 0, 64, backend.QUANT_Q_8_0, full, 1))
		require.True(t, embedRow(buf, 0, 64, backend.QUANT_Q_8_0, short, 1))
		assertClose(t, "full", full, ref, 1e-5, 1e-6)
		assertClose(t, "short", short, ref[:40], 1e-5, 1e-6)
	})

	t.Run("q4_1 row with scale", func(t *testing.T) {
		table := make([]byte, 40)
		table[21], table[23], table[24] = 0x38, 0x3c, 0x21 // row 1: scale 0.5, minimum 1, weights 1 and 2 in the first byte
		want := make([]float32, 32)
		for i := range want {
			want[i] = 2
		}
		want[0], want[16] = 3, 4
		full, short := make([]float32, 32), make([]float32, 20)
		require.True(t, embedRow(table, 1, 32, backend.QUANT_Q_4_1, full, 2))
		require.True(t, embedRow(table, 1, 32, backend.QUANT_Q_4_1, short, 2))
		assert.Equal(t, want, full)
		assert.Equal(t, want[:20], short)
	})
}

func TestTableBytes(t *testing.T) {
	t.Run("nil interface", func(t *testing.T) {
		assert.Nil(t, tableBytes(nil))
	})
	t.Run("typed nil pointer", func(t *testing.T) {
		assert.Nil(t, tableBytes((*cpu.DevicePtr)(nil)))
	})
	t.Run("empty buffer", func(t *testing.T) {
		assert.Nil(t, tableBytes(cpu.WrapBytes(nil)))
	})
	t.Run("returns the wrapped bytes", func(t *testing.T) {
		b := []byte{1, 2, 3}
		assert.Equal(t, b, tableBytes(cpu.WrapBytes(b)))
	})

}

func TestMathEngine_LayerNorm(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	x := []float32{1, 2, 3, 4}
	t.Run("zero mean unit variance with gamma and beta", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.LayerNorm(ctx, devF(x), devF([]float32{1, 1, 1, 1}), devF([]float32{0, 0, 0, 0}), devF(out), 1, 4, 0))
		std := math.Sqrt(1.25)
		for i, v := range x {
			assert.InDelta(t, (float64(v)-2.5)/std, float64(out[i]), 1e-5)
		}
	})
	t.Run("gamma scales and beta shifts", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.LayerNorm(ctx, devF(x), devF([]float32{2, 2, 2, 2}), devF([]float32{10, 10, 10, 10}), devF(out), 1, 4, 0))
		std := math.Sqrt(1.25)
		assert.InDelta(t, 2*(1-2.5)/std+10, float64(out[0]), 1e-5)
	})
	t.Run("nil gamma and beta are skipped", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.LayerNorm(ctx, devF(x), nil, nil, devF(out), 1, 4, 0))
		assert.InDelta(t, (1-2.5)/math.Sqrt(1.25), float64(out[0]), 1e-5)
	})
	t.Run("constant row stays finite thanks to eps", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.LayerNorm(ctx, devF([]float32{5, 5, 5, 5}), nil, nil, devF(out), 1, 4, 1e-5))
		for _, v := range out {
			assert.Equal(t, float32(0), v)
		}
	})
	t.Run("short output errors", func(t *testing.T) {
		err := e.LayerNorm(ctx, devF(x), nil, nil, devF(make([]float32, 2)), 1, 4, 1e-5)
		assert.ErrorContains(t, err, "LayerNorm")
	})
	t.Run("matches the reference implementation", func(t *testing.T) {
		r := rand.New(rand.NewSource(61))
		rows, cols := 9, 33
		in, g, b := randFloats(r, rows*cols, 3), randFloats(r, cols, 1), randFloats(r, cols, 1)
		got, want := make([]float32, rows*cols), make([]float32, rows*cols)
		require.NoError(t, e.LayerNorm(ctx, devF(in), devF(g), devF(b), devF(got), rows, cols, 1e-5))
		require.NoError(t, e.LayerNormRef(ctx, devF(in), devF(g), devF(b), devF(want), rows, cols, 1e-5))
		assertClose(t, "LayerNorm", got, want, 1e-5, 1e-5)
	})

}

func TestMathEngine_Softmax(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("rows sum to one", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, e.Softmax(ctx, devF([]float32{1, 2, 3, -1, 0, 1}), devF(out), 2, 3, 1))
		for r := 0; r < 2; r++ {
			assert.InDelta(t, 1.0, float64(out[r*3]+out[r*3+1]+out[r*3+2]), 1e-5)
		}
		assert.Greater(t, out[2], out[1])
	})
	t.Run("uniform input gives uniform output", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.Softmax(ctx, devF([]float32{7, 7, 7, 7}), devF(out), 1, 4, 1))
		for _, v := range out {
			assert.InDelta(t, 0.25, float64(v), 1e-6)
		}
	})
	t.Run("large logits do not overflow", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.Softmax(ctx, devF([]float32{1000, 1000}), devF(out), 1, 2, 1))
		assert.InDelta(t, 0.5, float64(out[0]), 1e-6)
	})
	t.Run("scale of zero flattens the distribution", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Softmax(ctx, devF([]float32{1, 5, 9}), devF(out), 1, 3, 0))
		assert.InDelta(t, 1.0/3.0, float64(out[0]), 1e-6)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.Softmax(ctx, devF(make([]float32, 2)), devF(make([]float32, 4)), 2, 2, 1))
	})
	t.Run("matches the reference implementation", func(t *testing.T) {
		r := rand.New(rand.NewSource(62))
		x := randFloats(r, 40*70, 4)
		got, want := make([]float32, len(x)), make([]float32, len(x))
		require.NoError(t, e.Softmax(ctx, devF(x), devF(got), 40, 70, 0.3))
		require.NoError(t, e.SoftmaxRef(ctx, devF(x), devF(want), 40, 70, 0.3))
		assertClose(t, "Softmax", got, want, 1e-5, 1e-7)
	})

}

func TestMathEngine_SoftCap(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("bounds values by the cap", func(t *testing.T) {
		out := applyUnary(t, func(c backend.DriverContext, in, o backend.DevicePtr, n int) error {
			return e.SoftCap(c, in, o, 30, n)
		}, []float32{0, 1000, -1000})
		assert.Equal(t, float32(0), out[0])
		assert.InDelta(t, 30.0, float64(out[1]), 1e-4)
		assert.InDelta(t, -30.0, float64(out[2]), 1e-4)
	})
	t.Run("small inputs pass nearly unchanged", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.SoftCap(ctx, devF([]float32{0.1}), devF(out), 50, 1))
		assert.InDelta(t, 0.1, float64(out[0]), 1e-4)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.ErrorContains(t, e.SoftCap(ctx, devF(make([]float32, 1)), devF(make([]float32, 4)), 30, 4), "SoftCap")
	})

}

func TestMathEngine_SwiGLU(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("silu of gate times up", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.SwiGLU(ctx, devF([]float32{0, 1, -1}), devF([]float32{5, 2, 3}), devF(out), 3))
		assert.Equal(t, float32(0), out[0])
		assert.InDelta(t, siluRef(1)*2, float64(out[1]), 1e-5)
		assert.InDelta(t, siluRef(-1)*3, float64(out[2]), 1e-5)
	})
	t.Run("short operand errors", func(t *testing.T) {
		ok := make([]float32, 4)
		assert.Error(t, e.SwiGLU(ctx, devF(ok), devF(make([]float32, 1)), devF(ok), 4))
	})

}

func TestMathEngine_GELUTanh(t *testing.T) {
	e := testEngine()
	t.Run("known values", func(t *testing.T) {
		out := applyUnary(t, e.GELUTanh, []float32{0, 1, -1, 8})
		assert.Equal(t, float32(0), out[0])
		assert.InDelta(t, geluTanhRef(1), float64(out[1]), 1e-5)
		assert.InDelta(t, geluTanhRef(-1), float64(out[2]), 1e-5)
		assert.InDelta(t, 8.0, float64(out[3]), 1e-4)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.GELUTanh(backend.DriverContext{}, devF(make([]float32, 1)), devF(make([]float32, 4)), 4))
	})

}

func TestMathEngine_QuickGELU(t *testing.T) {
	e := testEngine()
	t.Run("known values", func(t *testing.T) {
		out := applyUnary(t, e.QuickGELU, []float32{0, 2, -2})
		assert.Equal(t, float32(0), out[0])
		assert.InDelta(t, 2/(1+math.Exp(-1.702*2)), float64(out[1]), 1e-5)
		assert.InDelta(t, -2/(1+math.Exp(1.702*2)), float64(out[2]), 1e-5)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.QuickGELU(backend.DriverContext{}, devF(make([]float32, 1)), devF(make([]float32, 4)), 4))
	})

}

func TestMathEngine_SiLU(t *testing.T) {
	e := testEngine()
	t.Run("known values", func(t *testing.T) {
		out := applyUnary(t, e.SiLU, []float32{0, 1, -1, 20})
		assert.Equal(t, float32(0), out[0])
		assert.InDelta(t, siluRef(1), float64(out[1]), 1e-6)
		assert.InDelta(t, siluRef(-1), float64(out[2]), 1e-6)
		assert.InDelta(t, 20.0, float64(out[3]), 1e-4)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.SiLU(backend.DriverContext{}, devF(make([]float32, 1)), devF(make([]float32, 4)), 4))
	})

}

func TestMathEngine_Sigmoid(t *testing.T) {
	e := testEngine()
	t.Run("known values", func(t *testing.T) {
		out := applyUnary(t, e.Sigmoid, []float32{0, 2, -2, 50, -50})
		assert.InDelta(t, 0.5, float64(out[0]), 1e-6)
		assert.InDelta(t, sigmoidRef(2), float64(out[1]), 1e-6)
		assert.InDelta(t, sigmoidRef(-2), float64(out[2]), 1e-6)
		assert.InDelta(t, 1.0, float64(out[3]), 1e-6)
		assert.InDelta(t, 0.0, float64(out[4]), 1e-6)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.Sigmoid(backend.DriverContext{}, devF(make([]float32, 1)), devF(make([]float32, 4)), 4))
	})

}

func TestMathEngine_ReLU(t *testing.T) {
	e := testEngine()
	t.Run("clamps negatives", func(t *testing.T) {
		out := applyUnary(t, e.ReLU, []float32{-3, -0.5, 0, 0.5, 3})
		assert.Equal(t, []float32{0, 0, 0, 0.5, 3}, out)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.ReLU(backend.DriverContext{}, devF(make([]float32, 1)), devF(make([]float32, 4)), 4))
	})

}

func TestMathEngine_Scale(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("multiplies by factor", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Scale(ctx, devF([]float32{1, -2, 4}), devF(out), 3, 0.5))
		assert.Equal(t, []float32{0.5, -1, 2}, out)
	})
	t.Run("in place", func(t *testing.T) {
		buf := []float32{1, 2}
		require.NoError(t, e.Scale(ctx, devF(buf), devF(buf), 2, 3))
		assert.Equal(t, []float32{3, 6}, buf)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.ErrorContains(t, e.Scale(ctx, devF(make([]float32, 1)), devF(make([]float32, 4)), 4, 2), "Scale")
	})

}

func TestMathEngine_ElementwiseMul(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("multiplies pairwise", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.ElementwiseMul(ctx, devF([]float32{1, 2, 3}), devF([]float32{4, 0, -1}), devF(out), 3))
		assert.Equal(t, []float32{4, 0, -3}, out)
	})
	t.Run("short operand errors", func(t *testing.T) {
		ok := make([]float32, 4)
		assert.ErrorContains(t, e.ElementwiseMul(ctx, devF(ok), devF(make([]float32, 1)), devF(ok), 4), "ElementwiseMul")
	})

}

func TestMathEngine_ResidualAdd(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("accumulates in place", func(t *testing.T) {
		acc := []float32{1, 2, 3}
		require.NoError(t, e.ResidualAdd(ctx, devF(acc), devF([]float32{10, 20, 30}), 3))
		assert.Equal(t, []float32{11, 22, 33}, acc)
	})
	t.Run("only size elements are touched", func(t *testing.T) {
		acc := []float32{1, 2, 3}
		require.NoError(t, e.ResidualAdd(ctx, devF(acc), devF([]float32{10, 20, 30}), 2))
		assert.Equal(t, []float32{11, 22, 3}, acc)
	})
	t.Run("short residual errors", func(t *testing.T) {
		assert.ErrorContains(t, e.ResidualAdd(ctx, devF(make([]float32, 4)), devF(make([]float32, 1)), 4), "ResidualAdd")
	})

}

func TestMathEngine_AddAndScale(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("adds then scales", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.AddAndScale(ctx, devF([]float32{1, 2}), devF([]float32{3, 4}), devF(out), 0.5, 2))
		assert.Equal(t, []float32{2, 3}, out)
	})
	t.Run("count is clamped to the shortest buffer", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.AddAndScale(ctx, devF([]float32{1, 2, 3}), devF([]float32{1, 1, 1}), devF(out), 1, 10))
		assert.Equal(t, []float32{2, 3, 4}, out)
	})

}

func TestMathEngine_BiasAdd(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("adds the bias to each row", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, e.BiasAdd(ctx, devF([]float32{1, 2, 3, 4, 5, 6}), devF([]float32{10, 20, 30}), devF(out), 2, 3))
		assert.Equal(t, []float32{11, 22, 33, 14, 25, 36}, out)
	})
	t.Run("short bias errors", func(t *testing.T) {
		err := e.BiasAdd(ctx, devF(make([]float32, 6)), devF(make([]float32, 2)), devF(make([]float32, 6)), 2, 3)
		assert.ErrorContains(t, err, "bias")
	})
	t.Run("short input errors", func(t *testing.T) {
		err := e.BiasAdd(ctx, devF(make([]float32, 2)), devF(make([]float32, 3)), devF(make([]float32, 6)), 2, 3)
		assert.Error(t, err)
	})

}

func TestMathEngine_BatchEmbeddingLookup(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	table := cpu.WrapBytes(float32Bytes([]float32{1, 2, 3, 4, 5, 6}))
	t.Run("looks up every token", func(t *testing.T) {
		out := make([]float32, 9)
		require.NoError(t, e.BatchEmbeddingLookup(ctx, table, devF(out), devI([]int32{1, 0, 1}), 3, 3, backend.QUANT_FP_32, 1))
		assert.Equal(t, []float32{4, 5, 6, 1, 2, 3, 4, 5, 6}, out)
	})
	t.Run("seqLen larger than token list is clamped", func(t *testing.T) {
		out := make([]float32, 9)
		require.NoError(t, e.BatchEmbeddingLookup(ctx, table, devF(out), devI([]int32{1}), 3, 3, backend.QUANT_FP_32, 1))
		assert.Equal(t, []float32{4, 5, 6, 0, 0, 0, 0, 0, 0}, out)
	})
	t.Run("output shorter than the sequence stops early", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.BatchEmbeddingLookup(ctx, table, devF(out), devI([]int32{0, 1}), 2, 3, backend.QUANT_FP_32, 2))
		assert.Equal(t, []float32{2, 4, 6}, out)
	})
	t.Run("negative id reads row 0, id past the table is skipped", func(t *testing.T) {
		out := make([]float32, 9)
		require.NoError(t, e.BatchEmbeddingLookup(ctx, table, devF(out), devI([]int32{-1, 1, 99}), 3, 3, backend.QUANT_FP_32, 1))
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6, 0, 0, 0}, out)
	})

}

// BenchmarkMathEngine_RMSNorm measures one normalisation at the hidden size of
// a decode step.
func BenchmarkMathEngine_RMSNorm(b *testing.B) {
	e, ctx := benchEngine()
	r := rand.New(rand.NewSource(1))
	x, w, o := randFloats(r, 5120, 1), randFloats(r, 5120, 1), make([]float32, 5120)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		_ = e.RMSNorm(ctx, devF(x), devF(w), devF(o), 1, 5120, 1e-6)
	}
}

// BenchmarkMathEngine_SwiGLU measures the tuned gate against the naive
// reference of the tests, at the MLP width of a decode step.
func BenchmarkMathEngine_SwiGLU(b *testing.B) {
	e, ctx := benchEngine()
	r := rand.New(rand.NewSource(1))
	g, u, o := randFloats(r, 17408, 4), randFloats(r, 17408, 4), make([]float32, 17408)
	b.Run("tuned", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = e.SwiGLU(ctx, devF(g), devF(u), devF(o), 17408)
		}
	})
	b.Run("reference", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = e.SwiGLURef(ctx, devF(g), devF(u), devF(o), 17408)
		}
	})
}

// BenchmarkMathEngine_GPUTopKBatch measures the top-k of a real vocabulary
// against the naive reference of the tests.
func BenchmarkMathEngine_GPUTopKBatch(b *testing.B) {
	e, ctx := benchEngine()
	src := randFloats(rand.New(rand.NewSource(1)), 248320, 5)
	x, v, idx := make([]float32, len(src)), make([]float32, 40), make([]int32, 40)
	b.Run("tuned", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			copy(x, src)
			_ = e.GPUTopKBatch(ctx, devF(x), devF(v), devI(idx), 40, 248320, 1)
		}
	})
	b.Run("reference", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			copy(x, src)
			_ = e.GPUTopKBatchRef(ctx, devF(x), devF(v), devI(idx), 40, 248320, 1)
		}
	})
}

// BenchmarkMathEngine_CrossAttentionCausal measures a decode step over a 4096
// key cache against the naive reference of the tests.
func BenchmarkMathEngine_CrossAttentionCausal(b *testing.B) {
	e, ctx := benchEngine()
	r := rand.New(rand.NewSource(1))
	const heads, skv, d = 40, 4096, 128
	q, k, v := randFloats(r, heads*d, 1), randFloats(r, heads*skv*d, 1), randFloats(r, heads*skv*d, 1)
	o := make([]float32, heads*d)
	b.Run("tuned", func(b *testing.B) {
		b.SetBytes(int64(2 * heads * skv * d * 4))
		for i := 0; i < b.N; i++ {
			_ = e.CrossAttentionCausal(ctx, devF(q), devF(k), devF(v), devF(o), 1, 1, skv, heads, d, 0.088, false)
		}
	})
	b.Run("reference", func(b *testing.B) {
		b.SetBytes(int64(2 * heads * skv * d * 4))
		for i := 0; i < b.N; i++ {
			_ = e.CrossAttentionCausalRef(ctx, devF(q), devF(k), devF(v), devF(o), 1, 1, skv, heads, d, 0.088, false)
		}
	})
}
