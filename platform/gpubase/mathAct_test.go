package gpubase

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngineBase_ActivationDType(t *testing.T) {
	t.Run("activations are fp16", func(t *testing.T) {
		e := engineWith(t, newRecDriver(t))
		assert.Equal(t, backend.DTYPE_F16, e.ActivationDType())
	})
}

func TestMathEngineBase_actLaunch(t *testing.T) {
	t.Run("launches the named kernel with the given geometry", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "cast_f32_f16_kernel")
		st := &fakeStream{h: 9}
		require.NoError(t, e.actLaunch(backend.DriverContext{Driver: d, Stream: st}, backend.KERNEL_CAST_F32_F16, [3]int{2, 3, 4}, [3]int{5, 6, 7}, 1, "a"))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "cast_f32_f16_kernel", ls[0].name)
		assert.Equal(t, [3]int{2, 3, 4}, ls[0].grid)
		assert.Equal(t, [3]int{5, 6, 7}, ls[0].block)
		assert.Zero(t, ls[0].shared)
		assert.Equal(t, []any{1, "a"}, ls[0].args)
		assert.Same(t, st, ls[0].stream)
	})

	t.Run("missing kernel names itself", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		err := e.actLaunch(backend.DriverContext{Driver: d}, backend.KERNEL_CAST_F32_F16, [3]int{1, 1, 1}, [3]int{1, 1, 1})
		assert.ErrorContains(t, err, "cast_f32_f16_kernel not loaded")
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_CastToAct(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "cast_f32_f16_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.CastToAct(ctx, p[0], p[1], 1000, 0.5)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, uint64(1000), l.args[2])
				assert.Equal(t, float32(0.5), l.args[3])
			})
		},
	})

	t.Run("non-positive n is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 2)
		assert.NoError(t, e.CastToAct(backend.DriverContext{Driver: d}, p[0], p[1], 0, 1))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_RMSNormToAct(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "rmsnorm_f16_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RMSNormToAct(ctx, p[0], p[1], p[2], 3, 64, 1e-6)
		},
		grid: [3]int{3, 1, 1}, block: [3]int{256, 1, 1}, nargs: 5,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(64), l.args[3])
				assert.Equal(t, float32(1e-6), l.args[4])
			})
		},
	})

	t.Run("non-positive rows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.RMSNormToAct(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 64, 1e-6))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_RMSNormAddToAct(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "rmsnorm_add_f16_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RMSNormAddToAct(ctx, p[0], p[1], p[2], p[3], 3, 64, 1e-6, 0.5)
		},
		grid: [3]int{3, 1, 1}, block: [3]int{256, 1, 1}, nargs: 7,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(64), l.args[4])
				assert.Equal(t, float32(0.5), l.args[6])
			})
		},
	})

	t.Run("non-positive rows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 4)
		assert.NoError(t, e.RMSNormAddToAct(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], -1, 64, 1e-6, 1))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_RoPEInvFreq(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "rope_invfreq_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RoPEInvFreq(ctx, p[0], 64, 10000)
		},
		grid: [3]int{1, 1, 1}, block: [3]int{32, 1, 1}, nargs: 3,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(64), l.args[1])
				assert.Equal(t, float32(10000), l.args[2])
			})
		},
	})

	t.Run("zero head dim still launches one thread", func(t *testing.T) {
		l := launchOnce(t, []string{"rope_invfreq_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RoPEInvFreq(ctx, p[0], 0, 10000)
		})
		assert.Equal(t, [3]int{1, 1, 1}, l.block)
	})
}

func TestMathEngineBase_QKVPrep(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "qkv_prep_f16_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.QKVPrep(ctx, p[0], p[1], p[2], p[3], p[4], 2, 4, 2, 64, 1e-6)
		},
		grid: [3]int{16, 1, 1}, block: [3]int{32, 1, 1}, nargs: 9,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(4), l.args[5])
				assert.Equal(t, int32(2), l.args[6])
				assert.Equal(t, int32(64), l.args[7])
			})
		},
	})

	t.Run("non-positive tokens is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 5)
		assert.NoError(t, e.QKVPrep(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], 0, 4, 2, 64, 1e-6))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_GeGLUConcatAct(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "geglu_cat_f16_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.GeGLUConcatAct(ctx, p[0], p[1], 2, 64)
		},
		grid: [3]int{1, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(64), l.args[2])
				assert.Equal(t, int32(16), l.args[3])
			})
		},
	})

	t.Run("non-positive rows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 2)
		assert.NoError(t, e.GeGLUConcatAct(backend.DriverContext{Driver: d}, p[0], p[1], 0, 64))
		assert.Empty(t, d.recorded())
	})

	t.Run("inter that is not a multiple of 8 is rejected", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "geglu_cat_f16_kernel")
		p := allocBufs(t, d, 2)
		assert.ErrorContains(t, e.GeGLUConcatAct(backend.DriverContext{Driver: d}, p[0], p[1], 2, 60), "multiple of 8")
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_GeGLUAct(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "geglu_f16_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.GeGLUAct(ctx, p[0], p[1], p[2], 1000)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(1000), l.args[3]) })
		},
	})

	t.Run("non-positive n is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.GeGLUAct(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_VarlenAttentionAct(t *testing.T) {
	const wmma = backend.KERNEL_VARLEN_ATTENTION_WMMA_F16
	const portable = backend.KERNEL_VARLEN_ATTENTION_F16
	call := func(e *MathEngineBase, d backend.GPUDriver, tiles, headDim int) error {
		p := allocBufs(t, d, 6)
		return e.VarlenAttentionAct(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], p[5], tiles, 4, 2, headDim, 128)
	}

	t.Run("ROCm head dim 256 with the matrix-unit kernel", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, call(engineWith(t, d, wmma, portable), d, 3, 256))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, wmma, ls[0].name)
		assert.Equal(t, [3]int{3, 4, 1}, ls[0].grid)
		assert.Equal(t, [3]int{32, 1, 1}, ls[0].block)
		assert.Len(t, ls[0].args, 10)
	})

	t.Run("ROCm head dim 512 splits the head over two blocks", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, call(engineWith(t, d, wmma, portable), d, 3, 512))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, [3]int{3, 4, 2}, ls[0].grid)
	})

	t.Run("ROCm other head dims use the portable kernel", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, call(engineWith(t, d, wmma, portable), d, 3, 128))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, portable, ls[0].name)
		assert.Equal(t, [3]int{3, 4, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		assert.Len(t, ls[0].args, 10)
	})

	t.Run("ROCm without the matrix-unit kernel uses the portable kernel", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, call(engineWith(t, d, portable), d, 3, 256))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, portable, ls[0].name)
	})

	t.Run("ROCm head dim out of range", func(t *testing.T) {
		for _, hd := range []int{0, 513} {
			d := newRecDriver(t)
			assert.ErrorContains(t, call(engineWith(t, d, wmma, portable), d, 3, hd), "ROCm supports head dims up to 512")
			assert.Empty(t, d.recorded())
		}
	})

	t.Run("CUDA uses 128 threads per block", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, call(engineWithLabel(t, d, "CUDA", portable), d, 3, 128))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, portable, ls[0].name)
		assert.Equal(t, [3]int{3, 4, 1}, ls[0].grid)
		assert.Equal(t, [3]int{128, 1, 1}, ls[0].block)
	})

	t.Run("CUDA rejects head dims that are not a multiple of 32 or exceed 512", func(t *testing.T) {
		for _, hd := range []int{48, 544} {
			d := newRecDriver(t)
			assert.ErrorContains(t, call(engineWithLabel(t, d, "CUDA", portable), d, 3, hd), "multiples of 32")
			assert.Empty(t, d.recorded())
		}
	})

	t.Run("non-positive tiles is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		assert.NoError(t, call(engineWith(t, d), d, 0, 128))
		assert.Empty(t, d.recorded())
	})

	t.Run("missing kernel", func(t *testing.T) {
		d := newRecDriver(t)
		assert.ErrorContains(t, call(engineWith(t, d), d, 3, 128), "not loaded")
		d = newRecDriver(t)
		assert.ErrorContains(t, call(engineWithLabel(t, d, "CUDA"), d, 3, 128), "not loaded")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = assert.AnError
		assert.ErrorIs(t, call(engineWith(t, d, wmma), d, 3, 256), assert.AnError)
	})
}

func TestMathEngineBase_GemmAct(t *testing.T) {
	const wmma = "gemm_wmma_f16_kernel"
	const portable = "gemm_f16_kernel"
	run := func(e *MathEngineBase, d backend.GPUDriver, st backend.Stream, m, n, k int, out32 bool) error {
		p := allocBufs(t, d, 3)
		return e.GemmAct(backend.DriverContext{Driver: d, Stream: st}, p[0], p[1], p[2], m, n, k, out32)
	}

	t.Run("non-positive m or n is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		assert.NoError(t, run(e, d, nil, 0, 64, 64, false))
		assert.NoError(t, run(e, d, nil, 64, 0, 64, false))
		assert.Empty(t, d.recorded())
	})

	t.Run("matrix-unit kernel when k is a multiple of 16", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWith(t, d, wmma, portable), d, nil, 100, 200, 64, true))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, wmma, ls[0].name)
		assert.Equal(t, [3]int{4, 2, 1}, ls[0].grid)
		assert.Equal(t, [3]int{128, 1, 1}, ls[0].block)
		assert.Equal(t, int32(1), ls[0].args[6])
	})

	t.Run("portable kernel when k is not a multiple of 16", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWith(t, d, wmma, portable), d, nil, 100, 200, 60, false))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, portable, ls[0].name)
		assert.Equal(t, [3]int{4, 2, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		assert.Equal(t, int32(0), ls[0].args[6])
	})

	t.Run("CUDA without a vendor library uses the portable kernel", func(t *testing.T) {
		d := newRecDriver(t)
		require.NoError(t, run(engineWithLabel(t, d, "CUDA", portable), d, nil, 100, 200, 64, false))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, portable, ls[0].name)
	})

	t.Run("missing portable kernel", func(t *testing.T) {
		d := newRecDriver(t)
		assert.ErrorContains(t, run(engineWith(t, d), d, nil, 100, 200, 64, false), "gemm_f16_kernel not loaded")
	})

	t.Run("vendor GemmEx16 success launches nothing", func(t *testing.T) {
		d := newRecDriver(t)
		e, hv := engineWithHalfVendor(t, d, 0, 0, wmma, portable)
		require.NoError(t, run(e, d, &fakeStream{h: 5}, 100, 200, 64, true))
		assert.Equal(t, 1, hv.calls)
		assert.Equal(t, [3]int{100, 200, 64}, [3]int{hv.m, hv.n, hv.k})
		assert.True(t, hv.out32)
		assert.Empty(t, d.recorded())
	})

	t.Run("vendor failure status is reported", func(t *testing.T) {
		d := newRecDriver(t)
		e, _ := engineWithHalfVendor(t, d, 7, 0, wmma, portable)
		err := run(e, d, nil, 100, 200, 64, false)
		assert.ErrorContains(t, err, "GemmEx m=100 n=200 k=64 failed: status 7")
		assert.Empty(t, d.recorded())
	})

	t.Run("vendor reporting unavailable falls back to the kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e, hv := engineWithHalfVendor(t, d, -1, 0, wmma, portable)
		require.NoError(t, run(e, d, nil, 100, 200, 64, false))
		assert.Equal(t, 1, hv.calls)
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, wmma, ls[0].name)
	})

	t.Run("set stream failure is reported", func(t *testing.T) {
		d := newRecDriver(t)
		e, hv := engineWithHalfVendor(t, d, 0, 3, wmma, portable)
		assert.ErrorContains(t, run(e, d, nil, 100, 200, 64, false), "set stream failed: code 3")
		assert.Zero(t, hv.calls)
	})

	t.Run("driver EnsureCurrent is entered and released", func(t *testing.T) {
		d := &featureDriver{recDriver: newRecDriver(t)}
		e, _ := engineWithHalfVendor(t, d, 0, 0)
		require.NoError(t, run(e, d, nil, 100, 200, 64, false))
		assert.Equal(t, 1, d.current)
		assert.Equal(t, 1, d.released)
	})
}

func TestMathEngineBase_EmbeddingLookupScaled(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "embedding_lookup_scaled_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.EmbeddingLookupScaled(ctx, p[0], p[1], p[2], 3, 64, 2)
		},
		grid: [3]int{3, 1, 1}, block: [3]int{256, 1, 1}, nargs: 5,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(64), l.args[3])
				assert.Equal(t, float32(2), l.args[4])
			})
		},
	})

	t.Run("non-positive rows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.EmbeddingLookupScaled(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 64, 1))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_SegmentMeanPool(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "segment_mean_pool_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.SegmentMeanPool(ctx, p[0], p[1], p[2], p[3], 3, 64)
		},
		grid: [3]int{3, 1, 1}, block: [3]int{256, 1, 1}, nargs: 5,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(64), l.args[4]) })
		},
	})

	t.Run("non-positive nSeq is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 4)
		assert.NoError(t, e.SegmentMeanPool(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], 0, 64))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_SegmentMatMul(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "gemm_segment_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.SegmentMatMul(ctx, p[0], p[1], p[2], p[3], 3, 600, 64)
		},
		grid: [3]int{3, 3, 1}, block: [3]int{256, 1, 1}, nargs: 6,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(600), l.args[4])
				assert.Equal(t, int32(64), l.args[5])
			})
		},
	})

	t.Run("non-positive nSeq is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 4)
		assert.NoError(t, e.SegmentMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], 0, 600, 64))
		assert.Empty(t, d.recorded())
	})

	t.Run("k above 2048 is rejected", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_segment_kernel")
		p := allocBufs(t, d, 4)
		assert.ErrorContains(t, e.SegmentMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], 3, 600, 2049), "exceeds 2048")
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_L2NormRows(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "l2norm_rows_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.L2NormRows(ctx, p[0], 3, 64)
		},
		grid: [3]int{3, 1, 1}, block: [3]int{256, 1, 1}, nargs: 2,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(64), l.args[1]) })
		},
	})

	t.Run("non-positive rows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 1)
		assert.NoError(t, e.L2NormRows(backend.DriverContext{Driver: d}, p[0], 0, 64))
		assert.Empty(t, d.recorded())
	})
}
