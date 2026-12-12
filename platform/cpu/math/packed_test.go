package math

import (
	stdmath "math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_GemmWeightType(t *testing.T) {
	t.Run("weights are fp32", func(t *testing.T) {
		assert.Equal(t, backend.QUANT_FP_32, testEngine().GemmWeightType())
	})
}

func TestMathEngine_ConvertF32ToF16(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("converts values", func(t *testing.T) {
		out, h := halfBuf(4)
		require.NoError(t, e.ConvertF32ToF16(ctx, devF([]float32{1, -2, 0.5, 65504}), out, 4))
		assert.Equal(t, []uint16{0x3C00, 0xC000, 0x3800, 0x7BFF}, h)
	})
	t.Run("converts only n elements", func(t *testing.T) {
		out, h := halfBuf(3)
		require.NoError(t, e.ConvertF32ToF16(ctx, devF([]float32{1, 1, 1}), out, 2))
		assert.Equal(t, []uint16{0x3C00, 0x3C00, 0}, h)
	})
	t.Run("output buffer too small", func(t *testing.T) {
		out, _ := halfBuf(1)
		assert.Error(t, e.ConvertF32ToF16(ctx, devF([]float32{1, 1}), out, 2))
	})
	t.Run("input shorter than n", func(t *testing.T) {
		out, _ := halfBuf(4)
		assert.Error(t, e.ConvertF32ToF16(ctx, devF([]float32{1}), out, 4))
	})
	t.Run("output is not a cpu buffer", func(t *testing.T) {
		assert.Error(t, e.ConvertF32ToF16(ctx, devF([]float32{1}), nil, 1))
	})
}

func TestFloat32ToFP16(t *testing.T) {
	cases := []struct {
		name string
		in   float32
		want uint16
	}{
		{"zero", 0, 0},
		{"negative zero", float32(stdmath.Copysign(0, -1)), 0x8000},
		{"one", 1, 0x3C00},
		{"minus two", -2, 0xC000},
		{"max half", 65504, 0x7BFF},
		{"overflow rounds to infinity", 65520, 0x7C00},
		{"large overflows to infinity", 1e10, 0x7C00},
		{"positive infinity", float32(stdmath.Inf(1)), 0x7C00},
		{"negative infinity", float32(stdmath.Inf(-1)), 0xFC00},
		{"nan", float32(stdmath.NaN()), 0x7E00},
		{"smallest subnormal", float32(stdmath.Ldexp(1, -24)), 0x0001},
		{"half of the smallest subnormal ties to even", float32(stdmath.Ldexp(1, -25)), 0},
		{"far below subnormal range", 1e-10, 0},
		{"tie rounds down to even", 1 + 1.0/2048, 0x3C00},
		{"tie rounds up to even", 1 + 3.0/2048, 0x3C02},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, float32ToFP16(c.in))
		})
	}
	t.Run("round trips through fp16ToFloat32", func(t *testing.T) {
		for _, v := range []float32{0.1, -3.75, 100.5, 0.0003} {
			assert.InDelta(t, v, fp16ToFloat32(float32ToFP16(v)), float64(stdmath.Abs(float64(v)))*1e-3)
		}
	})
}

func TestMathEngine_GemmBiasAct(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	a := []float32{1, 2, 3, -1, -2, -3} // m=2, k=3
	w := []float32{1, 0, 0, 0, 1, 1}    // n=2, k=3
	bias := []float32{0.5, -10}
	// rows of a . w^T: [1, 5], [-1, -5]
	run := func(bias backend.DevicePtr, act backend.ActKind) []float32 {
		c := make([]float32, 4)
		require.NoError(t, e.GemmBiasAct(ctx, devF(a), devF(w), bias, devF(c), 2, 3, 2, act, backend.QUANT_FP_32))
		return c
	}
	t.Run("plain product", func(t *testing.T) {
		assert.Equal(t, []float32{1, 5, -1, -5}, run(nil, backend.ACT_NONE))
	})
	t.Run("bias is added per column", func(t *testing.T) {
		assert.Equal(t, []float32{1.5, -5, -0.5, -15}, run(devF(bias), backend.ACT_NONE))
	})
	t.Run("relu", func(t *testing.T) {
		assert.Equal(t, []float32{1.5, 0, 0, 0}, run(devF(bias), backend.ACT_RELU))
	})
	t.Run("gelu without bias", func(t *testing.T) {
		got := run(nil, backend.ACT_GELU)
		for i, v := range []float64{1, 5, -1, -5} {
			assert.InDelta(t, geluErfRef(v), float64(got[i]), 1e-5)
		}
	})
	t.Run("fp16 weights", func(t *testing.T) {
		wb, h := halfBuf(len(w))
		for i, v := range w {
			h[i] = float32ToFP16(v)
		}
		c := make([]float32, 4)
		require.NoError(t, e.GemmBiasAct(ctx, devF(a), wb, nil, devF(c), 2, 3, 2, backend.ACT_NONE, backend.QUANT_FP_16))
		assert.Equal(t, []float32{1, 5, -1, -5}, c)
	})
	t.Run("fp16 weight buffer too small", func(t *testing.T) {
		wb, _ := halfBuf(2)
		assert.Error(t, e.GemmBiasAct(ctx, devF(a), wb, nil, devF(make([]float32, 4)), 2, 3, 2, backend.ACT_NONE, backend.QUANT_FP_16))
	})
	t.Run("unsupported weight type", func(t *testing.T) {
		assert.Error(t, e.GemmBiasAct(ctx, devF(a), devF(w), nil, devF(make([]float32, 4)), 2, 3, 2, backend.ACT_NONE, backend.QUANT_Q_4_0))
	})
	t.Run("empty problem is a no-op", func(t *testing.T) {
		assert.NoError(t, e.GemmBiasAct(ctx, nil, nil, nil, nil, 0, 3, 2, backend.ACT_NONE, backend.QUANT_FP_32))
		assert.NoError(t, e.GemmBiasAct(ctx, nil, nil, nil, nil, 2, 3, 0, backend.ACT_NONE, backend.QUANT_FP_32))
	})
}

func TestMathEngine_DisentangledAttentionPacked(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	r := rand.New(rand.NewSource(6))
	lens := []int{3, 2}
	const nHeads, headDim, posEbd, buckets, maxRel = 2, 4, 4, 256, 512
	const hidden = nHeads * headDim
	T := 5
	q, k, v := egRand(r, T*hidden, 1), egRand(r, T*hidden, 1), egRand(r, T*hidden, 1)
	pk, pq := egRand(r, 2*posEbd*hidden, 1), egRand(r, 2*posEbd*hidden, 1)
	lay := packedLayoutFor(lens)
	pos := func(li, j int) int { return min(max(li-j+posEbd, 0), 2*posEbd-1) }
	dot := func(a, b []float64) float64 {
		var s float64
		for i := range a {
			s += a[i] * b[i]
		}
		return s
	}
	run := func(c2p, p2c bool) []float32 {
		out := make([]float32, T*hidden)
		require.NoError(t, e.DisentangledAttentionPacked(ctx, devF(q), devF(k), devF(v), devF(pk), devF(pq), devF(out), lay,
			nHeads, headDim, posEbd, buckets, maxRel, 2, c2p, p2c))
		return out
	}
	t.Run("content only", func(t *testing.T) {
		want := packedAttnRef(lens, nHeads, headDim, q, k, v, func(h, li, j int, qi, kj []float64) float64 {
			return dot(qi, kj) / 2
		})
		egNear(t, want, run(false, false), 1e-5, "out")
	})
	t.Run("content to position and position to content", func(t *testing.T) {
		want := packedAttnRef(lens, nHeads, headDim, q, k, v, func(h, li, j int, qi, kj []float64) float64 {
			p := pos(li, j)
			s := dot(qi, kj)
			s += dot(qi, f64s32(pk[p*hidden+h*headDim:p*hidden+(h+1)*headDim]))
			s += dot(kj, f64s32(pq[p*hidden+h*headDim:p*hidden+(h+1)*headDim]))
			return s / 2
		})
		egNear(t, want, run(true, true), 1e-5, "out")
	})
	t.Run("only content to position", func(t *testing.T) {
		want := packedAttnRef(lens, nHeads, headDim, q, k, v, func(h, li, j int, qi, kj []float64) float64 {
			p := pos(li, j)
			return (dot(qi, kj) + dot(qi, f64s32(pk[p*hidden+h*headDim:p*hidden+(h+1)*headDim]))) / 2
		})
		egNear(t, want, run(true, false), 1e-5, "out")
	})
}

func TestMathEngine_BiLSTMPacked(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	const H, nSeq, totalWords = 4, 2, 5
	const H4 = 4 * H
	starts, lens := []int32{0, 3}, []int32{3, 2}
	r := rand.New(rand.NewSource(7))
	run := func(dirs int) ([]float32, []float32, []float32) {
		gx, hh := egRand(r, dirs*totalWords*H4, 1), egRand(r, dirs*H*H4, 0.5)
		out := make([]float32, totalWords*dirs*H)
		require.NoError(t, e.BiLSTMPacked(ctx, devF(gx), devF(hh), devF(out), devI(starts), devI(lens), nSeq, totalWords, H, dirs))
		return gx, hh, out
	}
	ref := func(gx, hh []float32, dirs int) []float64 {
		want := make([]float64, totalWords*dirs*H)
		for s := 0; s < nSeq; s++ {
			for dir := 0; dir < dirs; dir++ {
				h, c := make([]float64, H), make([]float64, H)
				n := int(lens[s])
				for step := 0; step < n; step++ {
					tt := step
					if dir == 1 {
						tt = n - 1 - step
					}
					row := int(starts[s]) + tt
					h, c = lstmCellRef(gx[dir*totalWords*H4+row*H4:], hh[dir*H*H4:(dir+1)*H*H4], h, c, H)
					copy(want[row*dirs*H+dir*H:], h)
				}
			}
		}
		return want
	}
	t.Run("forward only", func(t *testing.T) {
		gx, hh, out := run(1)
		egNear(t, ref(gx, hh, 1), out, 1e-5, "out")
	})
	t.Run("bidirectional", func(t *testing.T) {
		gx, hh, out := run(2)
		egNear(t, ref(gx, hh, 2), out, 1e-5, "out")
	})
	t.Run("directions other than 1 and 2", func(t *testing.T) {
		for _, d := range []int{0, 3} {
			assert.Error(t, e.BiLSTMPacked(ctx, nil, nil, nil, nil, nil, 0, 0, H, d), "dirs=%d", d)
		}
	})
}

func TestMathEngine_SpanHiddenPacked(t *testing.T) {
	t.Run("relu of start plus end plus bias per span", func(t *testing.T) {
		e := testEngine()
		const nWords, maxWidth, mid = 3, 2, 2
		a := []float32{1, 1, 2, 2, 3, 3}
		b := []float32{10, 10, 20, 20, -30, -30}
		bias := []float32{0, -15}
		out := make([]float32, nWords*maxWidth*mid)
		require.NoError(t, e.SpanHiddenPacked(backend.DriverContext{}, devF(a), devF(b), devF(bias), devF(out), devI([]int32{3, 3, 3}), nWords, maxWidth, mid))
		// span (w, width): relu(a[w] + b[w+width] + bias); a span reaching past wordEnd collapses to width 0
		assert.Equal(t, []float32{11, 0, 21, 6, 22, 7, 0, 0, 0, 0, 0, 0}, out)
	})
}

func TestMathEngine_RelBiasAttentionPacked(t *testing.T) {
	t.Run("matches the packed attention reference with clamped relative bias", func(t *testing.T) {
		e := testEngine()
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(8))
		lens := []int{4, 2}
		const nHeads, headDim, maxDist = 2, 4, 2
		const hidden = nHeads * headDim
		const T = 6
		q, k, v := egRand(r, T*hidden, 1), egRand(r, T*hidden, 1), egRand(r, T*hidden, 1)
		bias := egRand(r, (2*maxDist+1)*nHeads, 1)
		lay := packedLayoutFor(lens)
		const scale = 0.5
		out := make([]float32, T*hidden)
		require.NoError(t, e.RelBiasAttentionPacked(ctx, devF(q), devF(k), devF(v), devF(bias), devF(out), lay, nHeads, headDim, maxDist, scale))
		want := packedAttnRef(lens, nHeads, headDim, q, k, v, func(h, li, j int, qi, kj []float64) float64 {
			var s float64
			for d := range qi {
				s += qi[d] * kj[d]
			}
			rel := min(max(j-li, -maxDist), maxDist)
			return s*scale + float64(bias[(rel+maxDist)*nHeads+h])
		})
		egNear(t, want, out, 1e-5, "out")
	})
}

func TestMathEngine_SpanNMS(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	const MW, L, totalWords = 2, 2, 5
	probs := func(set map[[3]int]float32) []float32 {
		p := make([]float32, totalWords*MW*L)
		for key, v := range set {
			p[(key[0]*MW+key[1])*L+key[2]] = v
		}
		return p
	}
	run := func(p []float32, threshold float32) ([]int32, []float32) {
		sel, sc := make([]int32, 2*totalWords), make([]float32, totalWords)
		require.NoError(t, e.SpanNMS(ctx, devF(p), devI([]int32{0, 3}), devI([]int32{3, 2}), nil, devI(sel), devF(sc), 2, totalWords, MW, L, threshold))
		return sel, sc
	}
	t.Run("keeps the best non overlapping spans per sequence", func(t *testing.T) {
		sel, sc := run(probs(map[[3]int]float32{
			{0, 1, 1}: 0.9, // words 0..1 label 1
			{1, 0, 0}: 0.8, // overlaps the span above
			{2, 0, 0}: 0.7, // word 2 label 0
			{3, 0, 1}: 0.6, // second sequence, word 0 label 1
		}), 0.5)
		assert.Equal(t, []int32{1, 1, -1, 0, 0, 0, 1, 0, -1, 0}, sel)
		assert.Equal(t, []float32{0.9, 0, 0.7, 0.6, 0}, sc)
	})
	t.Run("scores at or below the threshold are dropped", func(t *testing.T) {
		sel, sc := run(probs(map[[3]int]float32{{0, 0, 0}: 0.5, {1, 0, 1}: 0.6}), 0.5)
		assert.Equal(t, int32(-1), sel[0])
		assert.Equal(t, int32(1), sel[2])
		assert.Equal(t, float32(0.6), sc[1])
	})
	t.Run("ties go to the earlier start width and label", func(t *testing.T) {
		sel, _ := run(probs(map[[3]int]float32{{0, 0, 1}: 0.6, {0, 0, 0}: 0.6}), 0.5)
		assert.Equal(t, int32(0), sel[0])
	})
	t.Run("nothing above the threshold", func(t *testing.T) {
		sel, sc := run(probs(nil), 0.5)
		for w := 0; w < totalWords; w++ {
			assert.Equal(t, int32(-1), sel[2*w])
			assert.Equal(t, float32(0), sc[w])
		}
	})
	t.Run("buffers too small", func(t *testing.T) {
		err := e.SpanNMS(ctx, devF(make([]float32, 2)), devI([]int32{0}), devI([]int32{1}), nil, devI(make([]int32, 2)), devF(make([]float32, 1)), 1, 5, MW, L, 0.5)
		assert.Error(t, err)
	})
}

func TestMathEngine_ThresholdCompact(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	vals := []float32{0.1, 0.9, 0.5, 0.7, 0.2}
	t.Run("keeps values above the threshold in order", func(t *testing.T) {
		idx, val, cnt := make([]int32, 5), make([]float32, 5), make([]int32, 1)
		require.NoError(t, e.ThresholdCompact(ctx, devF(vals), devI(idx), devF(val), devI(cnt), 5, 0.5))
		assert.Equal(t, int32(2), cnt[0])
		assert.Equal(t, []int32{1, 3}, idx[:2])
		assert.Equal(t, []float32{0.9, 0.7}, val[:2])
	})
	t.Run("nothing passes", func(t *testing.T) {
		cnt := []int32{9}
		require.NoError(t, e.ThresholdCompact(ctx, devF(vals), devI(make([]int32, 5)), devF(make([]float32, 5)), devI(cnt), 5, 1))
		assert.Equal(t, int32(0), cnt[0])
	})
	t.Run("only the first n elements are scanned", func(t *testing.T) {
		cnt := make([]int32, 1)
		require.NoError(t, e.ThresholdCompact(ctx, devF(vals), devI(make([]int32, 5)), devF(make([]float32, 5)), devI(cnt), 2, 0.05))
		assert.Equal(t, int32(2), cnt[0])
	})
	t.Run("buffers too small", func(t *testing.T) {
		assert.Error(t, e.ThresholdCompact(ctx, devF(vals), devI(make([]int32, 2)), devF(make([]float32, 5)), devI(make([]int32, 1)), 5, 0.5))
	})
}

func TestMathEngine_NativeQuantMatMul(t *testing.T) {
	e := testEngine()
	cases := []struct {
		name string
		qt   backend.QuantType
		k    int
		want bool
	}{
		{"q4_0 whole blocks", backend.QUANT_Q_4_0, 64, true},
		{"q4_1 whole blocks", backend.QUANT_Q_4_1, 32, true},
		{"q8_0 whole blocks", backend.QUANT_Q_8_0, 96, true},
		{"q4_K whole superblocks", backend.QUANT_Q_4_K, 512, true},
		{"q5_K whole superblocks", backend.QUANT_Q_5_K, 256, true},
		{"q6_K whole superblocks", backend.QUANT_Q_6_K, 256, true},
		{"pq2_0 whole blocks", backend.QUANT_PQ_2_0, 128, true},
		{"fp16 any width", backend.QUANT_FP_16, 7, true},
		{"bf16 any width", backend.QUANT_BF_16, 3, true},
		{"q8_0 partial block", backend.QUANT_Q_8_0, 48, false},
		{"q4_K partial superblock", backend.QUANT_Q_4_K, 128, false},
		{"pq2_0 partial block", backend.QUANT_PQ_2_0, 64, false},
		{"zero width", backend.QUANT_Q_4_0, 0, false},
		{"zero width fp16", backend.QUANT_FP_16, 0, false},
		{"fp32 is not a quant format", backend.QUANT_FP_32, 64, false},
		{"fp8 has no fused path", backend.QUANT_FP_8, 64, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, e.NativeQuantMatMul(tc.qt, tc.k))
		})
	}

	t.Run("reported formats compute the dense product", func(t *testing.T) {
		ctx := backend.DriverContext{}
		r := rand.New(rand.NewSource(91))
		const m, n, k = 2, 3, 64
		for _, f := range []struct {
			qt   backend.QuantType
			pack func([]float32) ([]byte, []float32)
		}{{backend.QUANT_Q_4_0, packQ4_0GGUF}, {backend.QUANT_Q_8_0, packQ8_0GGUF}} {
			require.True(t, e.NativeQuantMatMul(f.qt, k))
			a := randFloats(r, m*k, 1)
			buf, deq := packRows(f.pack, randFloats(r, n*k, 1), n, k)
			c := make([]float32, m*n)
			require.NoError(t, e.QuantizedMatMul(ctx, devF(a), keBytes(buf), devF(c), m, n, k, false, true, f.qt))
			want := denseRef(a, deq, m, n, k, false)
			for i := range c {
				assert.InDelta(t, want[i], float64(c[i]), 1e-3, "quant %v index %d", f.qt, i)
			}
		}
	})
}
