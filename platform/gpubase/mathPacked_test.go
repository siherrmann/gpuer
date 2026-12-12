package gpubase

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngineBase_GemmWeightType(t *testing.T) {
	t.Run("weights are fp16", func(t *testing.T) {
		e := engineWith(t, newRecDriver(t))
		assert.Equal(t, backend.QUANT_FP_16, e.GemmWeightType())
	})
}

func TestMathEngineBase_ConvertF32ToF16(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "cast_f32_f16_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.ConvertF32ToF16(ctx, p[0], p[1], 1000)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
		extra: func(t *testing.T, l launch) {
			t.Run("is the cast with scale 1", func(t *testing.T) {
				assert.Equal(t, uint64(1000), l.args[2])
				assert.Equal(t, float32(1), l.args[3])
			})
		},
	})
}

func TestMathEngineBase_GemmBiasAct(t *testing.T) {
	run := func(e *MathEngineBase, d backend.GPUDriver, withBias bool, m, k, n int, wType backend.QuantType) (error, []backend.DevicePtr) {
		p := allocBufs(t, d, 4)
		var bias backend.DevicePtr
		if withBias {
			bias = p[2]
		}
		return e.GemmBiasAct(backend.DriverContext{Driver: d}, p[0], p[1], bias, p[3], m, k, n, backend.ACT_NONE, wType), p
	}

	t.Run("portable fp16 kernel launches with bias", func(t *testing.T) {
		d := newRecDriver(t)
		err, p := run(engineWith(t, d, "packed_gemm_f16_kernel"), d, true, 100, 64, 200, backend.QUANT_FP_16)
		require.NoError(t, err)
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "packed_gemm_f16_kernel", ls[0].name)
		assert.Equal(t, [3]int{4, 2, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		require.Len(t, ls[0].args, 9)
		assert.Equal(t, p[2], ls[0].args[2])
		assert.Equal(t, int32(1), ls[0].args[8])
	})

	t.Run("nil bias is replaced by the output and flagged absent", func(t *testing.T) {
		d := newRecDriver(t)
		err, p := run(engineWith(t, d, "packed_gemm_f16_kernel"), d, false, 100, 64, 200, backend.QUANT_FP_16)
		require.NoError(t, err)
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, p[3], ls[0].args[2])
		assert.Equal(t, int32(0), ls[0].args[8])
	})

	t.Run("matrix-unit kernel on drivers with 256 rows per block and k multiple of 32", func(t *testing.T) {
		d := &featureDriver{recDriver: newRecDriver(t), rows: 256}
		err, _ := run(engineWith(t, d, "packed_gemm_f16_wmma_kernel", "packed_gemm_f16_kernel"), d, true, 100, 64, 200, backend.QUANT_FP_16)
		require.NoError(t, err)
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "packed_gemm_f16_wmma_kernel", ls[0].name)
		assert.Equal(t, [3]int{2, 1, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
	})

	t.Run("matrix-unit kernel is skipped for other shapes, drivers or missing kernel", func(t *testing.T) {
		cases := []struct {
			name string
			rows int
			k    int
			wmma bool
		}{
			{"k not a multiple of 32", 256, 48, true},
			{"driver with fewer rows per block", 128, 64, true},
			{"kernel not loaded", 256, 64, false},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				d := &featureDriver{recDriver: newRecDriver(t), rows: c.rows}
				names := []string{"packed_gemm_f16_kernel"}
				if c.wmma {
					names = append(names, "packed_gemm_f16_wmma_kernel")
				}
				err, _ := run(engineWith(t, d, names...), d, true, 100, c.k, 200, backend.QUANT_FP_16)
				require.NoError(t, err)
				ls := d.recorded()
				require.Len(t, ls, 1)
				assert.Equal(t, "packed_gemm_f16_kernel", ls[0].name)
			})
		}
	})

	t.Run("non-fp16 weights are rejected", func(t *testing.T) {
		d := newRecDriver(t)
		err, _ := run(engineWith(t, d, "packed_gemm_f16_kernel"), d, true, 100, 64, 200, backend.QUANT_TURBO_4_BIT)
		assert.ErrorContains(t, err, "needs fp16 weights")
		assert.Empty(t, d.recorded())
	})

	t.Run("non-positive m or n is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		err, _ := run(e, d, true, 0, 64, 200, backend.QUANT_FP_16)
		assert.NoError(t, err)
		err, _ = run(e, d, true, 100, 64, 0, backend.QUANT_FP_16)
		assert.NoError(t, err)
		assert.Empty(t, d.recorded())
	})

	t.Run("missing kernel", func(t *testing.T) {
		d := newRecDriver(t)
		err, _ := run(engineWith(t, d), d, true, 100, 64, 200, backend.QUANT_FP_16)
		assert.ErrorContains(t, err, "packed_gemm_f16 kernel not loaded")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = assert.AnError
		err, _ := run(engineWith(t, d, "packed_gemm_f16_kernel"), d, true, 100, 64, 200, backend.QUANT_FP_16)
		assert.ErrorIs(t, err, assert.AnError)
	})
}

func TestB2i(t *testing.T) {
	t.Run("true is one", func(t *testing.T) { assert.Equal(t, int32(1), b2i(true)) })
	t.Run("false is zero", func(t *testing.T) { assert.Equal(t, int32(0), b2i(false)) })
}

func TestMathEngineBase_DisentangledAttentionPacked(t *testing.T) {
	const tiled = "packed_deb_attn_tiled_kernel"
	const wave = "packed_deb_attn_wave_kernel"
	run := func(e *MathEngineBase, d backend.GPUDriver, lay func(p []backend.DevicePtr) *backend.PackedLayout, headDim int) error {
		p := allocBufs(t, d, 8)
		return e.DisentangledAttentionPacked(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], p[5], lay(p),
			4, headDim, 64, 32, 128, 0.125, true, false)
	}
	tiledLay := func(maxLen int) func(p []backend.DevicePtr) *backend.PackedLayout {
		return func(p []backend.DevicePtr) *backend.PackedLayout { return packedLayout(p, 100, 7, maxLen, true) }
	}
	plainLay := func(maxLen int) func(p []backend.DevicePtr) *backend.PackedLayout {
		return func(p []backend.DevicePtr) *backend.PackedLayout { return packedLayout(p, 100, 7, maxLen, false) }
	}

	t.Run("tiled kernel when the layout has tiles and the head fits", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWith(t, d, tiled, wave), d, tiledLay(50), 64))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, tiled, ls[0].name)
		assert.Equal(t, [3]int{7, 4, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		assert.Equal(t, 41888, ls[0].shared)
		require.Len(t, ls[0].args, 18)
		assert.Equal(t, int32(1), ls[0].args[16])
		assert.Equal(t, int32(0), ls[0].args[17])
	})

	t.Run("wave kernel without tiles", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWith(t, d, tiled, wave), d, plainLay(50), 64))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, wave, ls[0].name)
		assert.Equal(t, [3]int{25, 4, 1}, ls[0].grid)
		assert.Equal(t, [3]int{128, 1, 1}, ls[0].block)
		assert.Equal(t, (4*64+4*50)*4, ls[0].shared)
		assert.Len(t, ls[0].args, 18)
	})

	t.Run("wave kernel when the tiled kernel exceeds the shared memory budget", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWith(t, d, tiled, wave), d, tiledLay(1000), 64))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, wave, ls[0].name)
	})

	t.Run("CUDA has a smaller shared memory budget", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWithLabel(t, d, "CUDA", tiled, wave), d, tiledLay(200), 64))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, wave, ls[0].name)
	})

	t.Run("wave kernel head dim limits", func(t *testing.T) {
		for _, hd := range []int{0, 160} {
			d := newRecDriver(t)
			assert.ErrorContains(t, run(engineWith(t, d, wave), d, plainLay(50), hd), "head dim")
			assert.Empty(t, d.recorded())
		}
	})

	t.Run("wave kernel serves a head dim that is not a multiple of 32", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWith(t, d, wave), d, plainLay(50), 30))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, wave, ls[0].name)
	})

	t.Run("sequence too long for shared memory", func(t *testing.T) {
		d := newRecDriver(t)
		assert.ErrorContains(t, run(engineWith(t, d, wave), d, plainLay(20000), 64), "shared memory")
		assert.Empty(t, d.recorded())
	})

	t.Run("missing kernels", func(t *testing.T) {
		d := newRecDriver(t)
		assert.ErrorContains(t, run(engineWith(t, d), d, tiledLay(50), 64), "not loaded")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = assert.AnError
		assert.ErrorIs(t, run(engineWith(t, d, wave), d, plainLay(50), 64), assert.AnError)
	})
}

func TestMathEngineBase_BiLSTMPacked(t *testing.T) {
	spec := func(hidden, dirs int) opSpec {
		return opSpec{
			kernel: "packed_bilstm_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.BiLSTMPacked(ctx, p[0], p[1], p[2], p[3], p[4], 10, 100, hidden, dirs)
			},
			grid: [3]int{2, 2, 1}, block: [3]int{512, 1, 1}, shared: 8 * 6 * 64 * 4, nargs: 10,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(10), l.args[5])
					assert.Equal(t, int32(64), l.args[6])
					assert.Equal(t, int32(128), l.args[7])
					assert.Equal(t, int32(8), l.args[8])
					assert.Equal(t, int32(100*4*64), l.args[9])
				})
			},
		}
	}
	runOpTests(t, spec(64, 2))

	t.Run("a single sequence per block for wide hidden dims", func(t *testing.T) {
		l := launchOnce(t, []string{"packed_bilstm_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.BiLSTMPacked(ctx, p[0], p[1], p[2], p[3], p[4], 10, 100, 4096, 1)
		})
		assert.Equal(t, [3]int{10, 1, 1}, l.grid)
		assert.Equal(t, int32(1), l.args[8])
	})

	t.Run("dirs must be one or two", func(t *testing.T) {
		for _, dirs := range []int{0, 3} {
			d := newRecDriver(t)
			e := engineWith(t, d, "packed_bilstm_kernel")
			p := allocBufs(t, d, 5)
			assert.ErrorContains(t, e.BiLSTMPacked(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], 10, 100, 64, dirs), "dirs")
			assert.Empty(t, d.recorded())
		}
	})
}

func TestMathEngineBase_SpanHiddenPacked(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "packed_span_hidden_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.SpanHiddenPacked(ctx, p[0], p[1], p[2], p[3], p[4], 10, 5, 32)
			},
			grid: [3]int{50, 1, 1}, block: [3]int{256, 1, 1}, nargs: 7,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(5), l.args[5])
					assert.Equal(t, int32(32), l.args[6])
				})
			},
		})
	})
}

func TestMathEngineBase_RelBiasAttentionPacked(t *testing.T) {
	const kernel = "packed_relbias_attn_wave_kernel"
	run := func(e *MathEngineBase, d backend.GPUDriver, headDim, maxLen int) error {
		p := allocBufs(t, d, 8)
		return e.RelBiasAttentionPacked(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4],
			packedLayout(p, 100, 7, maxLen, false), 4, headDim, 128, 0.125)
	}

	t.Run("launches the wave kernel", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWith(t, d, kernel), d, 64, 50))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, [3]int{25, 4, 1}, ls[0].grid)
		assert.Equal(t, [3]int{128, 1, 1}, ls[0].block)
		assert.Equal(t, 1824, ls[0].shared)
		require.Len(t, ls[0].args, 14)
		assert.Equal(t, int32(256), ls[0].args[8])
		assert.Equal(t, int32(128), ls[0].args[11])
	})

	t.Run("head dim limits", func(t *testing.T) {
		for _, hd := range []int{48, 160} {
			d := newRecDriver(t)
			assert.ErrorContains(t, run(engineWith(t, d, kernel), d, hd, 50), "head dim")
		}
	})

	t.Run("sequence too long for shared memory", func(t *testing.T) {
		d := newRecDriver(t)
		assert.ErrorContains(t, run(engineWith(t, d, kernel), d, 64, 20000), "shared memory")
		assert.Empty(t, d.recorded())
	})

	t.Run("CUDA has a smaller shared memory budget", func(t *testing.T) {
		d := newRecDriver(t)
		assert.ErrorContains(t, run(engineWithLabel(t, d, "CUDA", kernel), d, 64, 3300), "shared memory")
		assert.NoError(t, run(engineWith(t, d, kernel), d, 64, 3300))
	})

	t.Run("missing kernel", func(t *testing.T) {
		d := newRecDriver(t)
		assert.ErrorContains(t, run(engineWith(t, d), d, 64, 50), "not loaded")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = assert.AnError
		assert.ErrorIs(t, run(engineWith(t, d, kernel), d, 64, 50), assert.AnError)
	})
}

func TestMathEngineBase_SpanNMS(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "packed_span_nms_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.SpanNMS(ctx, p[0], p[1], p[2], p[3], p[4], p[5], 3, 30, 5, 2, 0.5)
		},
		grid: [3]int{3, 1, 1}, block: [3]int{256, 1, 1}, nargs: 10,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(5), l.args[6])
				assert.Equal(t, int32(2), l.args[7])
				assert.Equal(t, int32(150), l.args[8])
				assert.Equal(t, float32(0.5), l.args[9])
			})
		},
	})

	t.Run("empty batch is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "packed_span_nms_kernel")
		p := allocBufs(t, d, 6)
		assert.NoError(t, e.SpanNMS(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], p[5], 0, 30, 5, 2, 0.5))
		assert.NoError(t, e.SpanNMS(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], p[5], 3, 0, 5, 2, 0.5))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_ThresholdCompact(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "packed_threshold_compact_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.ThresholdCompact(ctx, p[0], p[1], p[2], p[3], 500, 0.25)
			},
			grid: [3]int{1, 1, 1}, block: [3]int{1024, 1, 1}, nargs: 6,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(500), l.args[4])
					assert.Equal(t, float32(0.25), l.args[5])
				})
			},
		})
	})
}

func TestMathEngineBase_NativeQuantMatMul(t *testing.T) {
	all := []string{"gemv_f16_kernel", "gemv_q4_K_kernel", "gemv_q5_K_kernel", "gemv_q6_K_kernel", "gemv_q8_0_kernel",
		"gemv_q4_0_kernel", "gemv_q4_1_kernel", "gemv_pq2_0_kernel"}
	cases := []struct {
		name    string
		kernels []string
		qt      backend.QuantType
		k       int
		want    bool
	}{
		{"q4_K whole superblocks", all, backend.QUANT_Q_4_K, 512, true},
		{"q5_K whole superblocks", all, backend.QUANT_Q_5_K, 256, true},
		{"q6_K whole superblocks", all, backend.QUANT_Q_6_K, 256, true},
		{"q8_0 whole blocks", all, backend.QUANT_Q_8_0, 64, true},
		{"q4_0 whole blocks", all, backend.QUANT_Q_4_0, 32, true},
		{"q4_1 whole blocks", all, backend.QUANT_Q_4_1, 96, true},
		{"pq2_0 whole blocks", all, backend.QUANT_PQ_2_0, 128, true},
		{"fp16 any width", all, backend.QUANT_FP_16, 7, true},
		{"q4_K partial superblock", all, backend.QUANT_Q_4_K, 128, false},
		{"q8_0 partial block", all, backend.QUANT_Q_8_0, 48, false},
		{"zero width", all, backend.QUANT_Q_4_0, 0, false},
		{"bf16 has no fused kernel", all, backend.QUANT_BF_16, 64, false},
		{"fp32 is not a quant format", all, backend.QUANT_FP_32, 64, false},
		{"q4_K kernel not loaded", []string{"gemv_q8_0_kernel"}, backend.QUANT_Q_4_K, 256, false},
		{"fp16 kernel not loaded", nil, backend.QUANT_FP_16, 64, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			e := engineWith(t, newRecDriver(t), tc.kernels...)
			assert.Equal(t, tc.want, e.NativeQuantMatMul(tc.qt, tc.k))
		})
	}
}
