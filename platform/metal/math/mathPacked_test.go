//go:build metal || darwin

package math

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_packedKernel(t *testing.T) {
	t.Run("resolves a loaded kernel", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		ps, err := eng.packedKernel("cast_f32_f16_kernel")
		require.NoError(t, err)
		assert.NotZero(t, ps)
	})

	t.Run("unknown kernel names itself", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		ps, err := eng.packedKernel("no_such_packed_kernel")
		assert.Zero(t, ps)
		assert.ErrorContains(t, err, "no_such_packed_kernel not found")
	})
}

func TestMathEngine_GemmWeightType(t *testing.T) {
	t.Run("is fp16", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		assert.Equal(t, backend.QUANT_FP_16, eng.GemmWeightType())
	})
}

func TestMathEngine_ConvertF32ToF16(t *testing.T) {
	t.Run("rounds every element to half precision", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const n = 1000
		in := ramp(n, 0.25)
		out, err := d.Alloc(2 * n)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(out) })
		require.NoError(t, eng.ConvertF32ToF16(ctx, devF32(t, d, in), out, n))
		assertClose(t, in, readF16(t, d, out, n), 0)
	})
}

func TestMathEngine_GemmBiasAct(t *testing.T) {
	const m, k, n = 5, 20, 7
	a := ramp(m*k, 0.25)
	w := ramp(n*k, 0.125)
	bias := ramp(n, 0.5)
	want := func(act backend.ActKind, withBias bool) []float32 {
		out := make([]float32, m*n)
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var acc float32
				for p := 0; p < k; p++ {
					acc += a[i*k+p] * w[j*k+p]
				}
				if withBias {
					acc += bias[j]
				}
				if act == backend.ACT_RELU && acc < 0 {
					acc = 0
				}
				out[i*n+j] = acc
			}
		}
		return out
	}

	t.Run("applies bias and relu", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		c := devZeros(t, d, m*n)
		require.NoError(t, eng.GemmBiasAct(ctx, devF32(t, d, a), devF16(t, d, w), devF32(t, d, bias), c, m, k, n, backend.ACT_RELU, backend.QUANT_FP_16))
		assertClose(t, want(backend.ACT_RELU, true), readF32(t, d, c, m*n), 1e-4)
	})

	t.Run("nil bias and no activation", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		c := devZeros(t, d, m*n)
		require.NoError(t, eng.GemmBiasAct(ctx, devF32(t, d, a), devF16(t, d, w), nil, c, m, k, n, backend.ACT_NONE, backend.QUANT_FP_16))
		assertClose(t, want(backend.ACT_NONE, false), readF32(t, d, c, m*n), 1e-4)
	})

	t.Run("non fp16 weights are rejected", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.ErrorContains(t, eng.GemmBiasAct(ctx, p, p, p, p, 1, 1, 1, backend.ACT_NONE, backend.QUANT_Q_4_K), "fp16 weights")
	})

	t.Run("empty output is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.GemmBiasAct(ctx, p, p, p, p, 0, 1, 1, backend.ACT_NONE, backend.QUANT_FP_16))
		assert.NoError(t, eng.GemmBiasAct(ctx, p, p, p, p, 1, 1, 0, backend.ACT_NONE, backend.QUANT_FP_16))
	})
}

func TestMathEngine_DisentangledAttentionPacked(t *testing.T) {
	t.Run("unsupported head dim is rejected", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		lay := &backend.PackedLayout{T: 1, MaxLen: 1}
		// A head dim under 32 is served now (packed_deb_attn_wave_kernel masks its lane tail), so only an
		// out-of-range one is rejected. RelBiasAttentionPacked below still wants a multiple of 32.
		for _, headDim := range []int{0, 160} {
			assert.ErrorContains(t, eng.DisentangledAttentionPacked(ctx, p, p, p, p, p, p, lay, 1, headDim, 8, 8, 8, 1, true, true), "head dim", "headDim=%d", headDim)
		}
	})

	t.Run("sequence too long for threadgroup memory is rejected", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		lay := &backend.PackedLayout{T: 1, MaxLen: 10000}
		assert.ErrorContains(t, eng.DisentangledAttentionPacked(ctx, p, p, p, p, p, p, lay, 1, 32, 8, 8, 8, 1, true, true), "threadgroup memory")
	})
}

func TestMathEngine_BiLSTMPacked(t *testing.T) {
	t.Run("invalid direction count is rejected", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		for _, dirs := range []int{0, 3} {
			assert.ErrorContains(t, eng.BiLSTMPacked(ctx, p, p, p, p, p, 1, 1, 4, dirs), "dirs", "dirs=%d", dirs)
		}
	})
}

func TestMathEngine_SpanHiddenPacked(t *testing.T) {
	t.Run("matches relu of the summed projections", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const nWords, maxWidth, mid = 3, 3, 5
		a, b, bias := ramp(nWords*mid, 0.3), ramp(nWords*mid, 0.2), ramp(mid, 0.1)
		wordEnd := []int32{2, 3, 3}
		out := devZeros(t, d, nWords*maxWidth*mid)
		require.NoError(t, eng.SpanHiddenPacked(ctx, devF32(t, d, a), devF32(t, d, b), devF32(t, d, bias), out, devI32(t, d, wordEnd), nWords, maxWidth, mid))
		want := make([]float32, nWords*maxWidth*mid)
		for s := 0; s < nWords*maxWidth; s++ {
			w, width := s/maxWidth, s%maxWidth
			e := w + width
			if e >= int(wordEnd[w]) {
				e = w
			}
			for c := 0; c < mid; c++ {
				want[s*mid+c] = max(a[w*mid+c]+b[e*mid+c]+bias[c], 0)
			}
		}
		assertClose(t, want, readF32(t, d, out, len(want)), 1e-5)
	})
}

func TestMathEngine_RelBiasAttentionPacked(t *testing.T) {
	t.Run("unsupported head dim is rejected", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		lay := &backend.PackedLayout{T: 1, MaxLen: 1}
		for _, headDim := range []int{16, 160} {
			assert.ErrorContains(t, eng.RelBiasAttentionPacked(ctx, p, p, p, p, p, lay, 1, headDim, 8, 1), "head dim", "headDim=%d", headDim)
		}
	})

	t.Run("sequence too long for threadgroup memory is rejected", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		lay := &backend.PackedLayout{T: 1, MaxLen: 10000}
		assert.ErrorContains(t, eng.RelBiasAttentionPacked(ctx, p, p, p, p, p, lay, 1, 32, 8, 1), "threadgroup memory")
	})
}

func TestMathEngine_SpanNMS(t *testing.T) {
	t.Run("empty batch is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.SpanNMS(ctx, p, p, p, p, p, p, 0, 0, 4, 2, 0.5))
	})
}

func TestMathEngine_ThresholdCompact(t *testing.T) {
	t.Run("keeps values above the threshold in order", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const n = 2500
		const threshold = float32(1)
		vals := ramp(n, 0.25)
		outIdx, outVal, count := devI32(t, d, make([]int32, n)), devZeros(t, d, n), devI32(t, d, []int32{-1})
		require.NoError(t, eng.ThresholdCompact(ctx, devF32(t, d, vals), outIdx, outVal, count, n, threshold))
		var wantIdx []int32
		var wantVal []float32
		for i, v := range vals {
			if v > threshold {
				wantIdx, wantVal = append(wantIdx, int32(i)), append(wantVal, v)
			}
		}
		require.Equal(t, []int32{int32(len(wantIdx))}, readI32(t, d, count, 1))
		assert.Equal(t, wantIdx, readI32(t, d, outIdx, len(wantIdx)))
		assertClose(t, wantVal, readF32(t, d, outVal, len(wantVal)), 0)
	})
}

func TestMathEngine_NativeQuantMatMul(t *testing.T) {
	cases := []struct {
		name   string
		qt     backend.QuantType
		k      int
		kernel backend.KernelName
	}{
		{"q4_K whole superblocks", backend.QUANT_Q_4_K, 512, backend.KERNEL_GEMV_Q4_K},
		{"q5_K whole superblocks", backend.QUANT_Q_5_K, 256, backend.KERNEL_GEMV_Q5_K},
		{"q6_K whole superblocks", backend.QUANT_Q_6_K, 256, backend.KERNEL_GEMV_Q6_K},
		{"q8_0 whole blocks", backend.QUANT_Q_8_0, 64, backend.KERNEL_GEMV_Q8_0},
		{"q4_0 whole blocks", backend.QUANT_Q_4_0, 32, backend.KERNEL_GEMV_Q4_0},
		{"q4_1 whole blocks", backend.QUANT_Q_4_1, 96, backend.KERNEL_GEMV_Q4_1},
		{"pq2_0 whole blocks", backend.QUANT_PQ_2_0, 128, backend.KERNEL_GEMV_PQ2_0},
		{"fp16 any width", backend.QUANT_FP_16, 7, backend.KERNEL_GEMV_F16},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, eng, _ := newTestEngine(t)
			assert.Equal(t, eng.HasKernel(string(tc.kernel)), eng.NativeQuantMatMul(tc.qt, tc.k))
		})
	}

	rejected := []struct {
		name string
		qt   backend.QuantType
		k    int
	}{
		{"q4_K partial superblock", backend.QUANT_Q_4_K, 128},
		{"q8_0 partial block", backend.QUANT_Q_8_0, 48},
		{"zero width", backend.QUANT_Q_4_0, 0},
		{"bf16 has no fused kernel", backend.QUANT_BF_16, 64},
		{"fp32 is not a quant format", backend.QUANT_FP_32, 64},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			_, eng, _ := newTestEngine(t)
			assert.False(t, eng.NativeQuantMatMul(tc.qt, tc.k))
		})
	}
}
