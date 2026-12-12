package math

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/gpubase"
	"github.com/siherrmann/gpuer/platform/rocm"
)

func TestRocmBLAS_Label(t *testing.T) {
	t.Run("names the vendor library", func(t *testing.T) {
		assert.Equal(t, "ROCm", rocmBLAS{}.Label())
	})
}

func TestNewMathEngine(t *testing.T) {
	d, me := setupMockRocm(t)
	require.NotNil(t, me)
	defer me.Close()

	t.Run("returns engine with embedded base", func(t *testing.T) {
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		require.NotNil(t, eng)
		require.NotNil(t, eng.MathEngineBase)
		assert.Equal(t, uintptr(0x6000), eng.BlasHandle)
		assert.Equal(t, rocmBLAS{}, eng.Vendor)
	})

	// NewMathEngineBase never errors: BLAS or kernel load failures degrade, so the engine must stay usable.
	t.Run("hipBLAS create failure falls back without error", func(t *testing.T) {
		orig := rocm.HipblasCreate
		defer func() { rocm.HipblasCreate = orig }()
		rocm.HipblasCreate = func(handle *uintptr) int { return 5 }
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		require.NotNil(t, eng)
		assert.Equal(t, uintptr(0), eng.BlasHandle)
	})

	t.Run("kernel module load failure falls back without error", func(t *testing.T) {
		orig := rocm.HipModuleLoadData
		defer func() { rocm.HipModuleLoadData = orig }()
		rocm.HipModuleLoadData = func(mod *uintptr, image unsafe.Pointer) int { return 3 }
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		require.NotNil(t, eng)
	})

	ctx := backend.DriverContext{Driver: d}

	dA := rocm.NewRocmDevicePtr(0x100, 256)
	dB := rocm.NewRocmDevicePtr(0x200, 256)
	dC := rocm.NewRocmDevicePtr(0x300, 256)
	dD := rocm.NewRocmDevicePtr(0x400, 256)

	t.Run("Norms and MatMul", func(t *testing.T) {
		assert.NoError(t, me.RMSNorm(ctx, dA, dB, dC, 1, 4, 1e-5))
		assert.NoError(t, me.SoftCap(ctx, dA, dC, 30.0, 4))
		assert.NoError(t, me.MatMul(ctx, dA, dB, dC, 2, 2, 2, false, false))
		assert.NoError(t, me.MatMul(ctx, dA, dB, dC, 2, 2, 2, true, false))
		assert.NoError(t, me.MatMul(ctx, dA, dB, dC, 2, 2, 2, false, true))
		assert.NoError(t, me.MatMul(ctx, dA, dB, dC, 2, 2, 2, true, true))
		assert.NoError(t, me.Gemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, nil))
		assert.NoError(t, me.Gemm(true, true, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, nil))
	})

	t.Run("Activations and RoPE", func(t *testing.T) {
		assert.NoError(t, me.Softmax(ctx, dA, dC, 1, 4, 1.0))
		assert.NoError(t, me.SwiGLU(ctx, dA, dB, dC, 4))
		assert.NoError(t, me.GeGLU(ctx, dA, dB, dC, 4))
		assert.NoError(t, me.GELU(ctx, dA, dC, 4))
		assert.NoError(t, me.GELUTanh(ctx, dA, dC, 4))
		assert.NoError(t, me.QuickGELU(ctx, dA, dC, 4))
		assert.NoError(t, me.ResidualAdd(ctx, dC, dA, 4))
	})

	t.Run("Attention and KVCache", func(t *testing.T) {
		var gridX, gridY int
		launches := 0
		orig := rocm.HipModuleLaunchKernel
		defer func() { rocm.HipModuleLaunchKernel = orig }()
		rocm.HipModuleLaunchKernel = func(fn uintptr, gX, gY, gZ int, bX, bY, bZ int, sharedMem int, stream uintptr, args unsafe.Pointer, extra unsafe.Pointer) int {
			launches++
			gridX, gridY = gX, gY
			return 0
		}
		assert.NoError(t, me.CachedSelfAttention(ctx, dA, dB, dC, dD, 4, 8, 16, 5, 0, 1.0))
		assert.Equal(t, 1, launches)
		assert.Equal(t, 4, gridX)
		assert.NoError(t, me.CachedSelfAttentionBatched(ctx, dA, dB, dC, dD, 4, 8, 16, 0, 3, 3, 1.0))
		assert.Equal(t, 2, launches)
		assert.Equal(t, 4, gridX)
		assert.Equal(t, 3, gridY)
	})

	t.Run("MatMul routes through hipBLAS with mapped ops", func(t *testing.T) {
		type call struct{ ta, tb, m, n, k int }
		var calls []call
		orig := rocm.HipblasSgemm
		defer func() { rocm.HipblasSgemm = orig }()
		rocm.HipblasSgemm = func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
			calls = append(calls, call{transa, transb, m, n, k})
			return 0
		}
		require.NoError(t, me.MatMul(ctx, dA, dB, dC, 2, 3, 4, false, false))
		require.NoError(t, me.MatMul(ctx, dA, dB, dC, 2, 3, 4, true, false))
		require.Len(t, calls, 2)
		assert.Equal(t, 111, calls[0].ta)
		assert.Equal(t, 111, calls[0].tb)
		// Gemm swaps operands (row-major via column-major hipBLAS), so transA lands in the second op slot.
		assert.Equal(t, 111, calls[1].ta)
		assert.Equal(t, 112, calls[1].tb)
	})

	t.Run("RMSNorm launches exactly one kernel", func(t *testing.T) {
		launches := 0
		orig := rocm.HipModuleLaunchKernel
		defer func() { rocm.HipModuleLaunchKernel = orig }()
		rocm.HipModuleLaunchKernel = func(fn uintptr, gX, gY, gZ int, bX, bY, bZ int, sharedMem int, stream uintptr, args unsafe.Pointer, extra unsafe.Pointer) int {
			launches++
			return 0
		}
		assert.NoError(t, me.RMSNorm(ctx, dA, dB, dC, 1, 4, 1e-5))
		assert.Equal(t, 1, launches)
	})

	t.Run("launch failure is propagated", func(t *testing.T) {
		orig := rocm.HipModuleLaunchKernel
		defer func() { rocm.HipModuleLaunchKernel = orig }()
		rocm.HipModuleLaunchKernel = func(fn uintptr, gX, gY, gZ int, bX, bY, bZ int, sharedMem int, stream uintptr, args unsafe.Pointer, extra unsafe.Pointer) int {
			return 1
		}
		assert.Error(t, me.RMSNorm(ctx, dA, dB, dC, 1, 4, 1e-5))
	})

	t.Run("Dequant and QuantizedMatMul", func(t *testing.T) {
		assert.NoError(t, me.Dequantize(ctx, dA, dC, 16, backend.QUANT_Q_8_0))
		assert.NoError(t, me.Dequantize(ctx, dA, dC, 16, backend.QUANT_Q_4_0))
		assert.NoError(t, me.Dequantize(ctx, dA, dC, 16, backend.QUANT_FP_8))
		assert.NoError(t, me.Dequantize(ctx, dA, dC, 16, backend.QUANT_FP_16))
		assert.NoError(t, me.Dequantize(ctx, dA, dC, 16, backend.QUANT_BF_16))
		assert.NoError(t, me.Dequantize(ctx, dA, dC, 16, backend.QUANT_Q_4_K))
		assert.NoError(t, me.Dequantize(ctx, dA, dC, 16, backend.QUANT_Q_6_K))
		assert.NoError(t, me.QuantizedMatMul(ctx, dA, dB, dC, 2, 2, 2, false, false, backend.QUANT_FP_8))
		assert.NoError(t, me.QuantizedMatMul(ctx, dA, dB, dC, 2, 2, 2, true, true, backend.QUANT_Q_4_0))
	})

	t.Run("Vision and Sound Operators", func(t *testing.T) {
		assert.NoError(t, me.GroupNorm(ctx, dA, dB, dC, dD, 1, 2, 2, 2, 1, 1e-5))
		assert.NoError(t, me.Conv2D(ctx, dA, dB, dC, dD, 1, 1, 1, 3, 3, 2, 2, 1, 1, 0, 0))
		assert.NoError(t, me.ConvTranspose2D(ctx, dA, dB, dC, dD, 1, 1, 1, 2, 2, 2, 2, 1, 1, 0, 0))
		assert.NoError(t, me.TransposePermute(ctx, dA, dD, []int{2, 2}, []int{1, 0}))
		assert.NoError(t, me.STFT(ctx, dA, dD, 1, 8, 4, 2, 4))
	})

	t.Run("Elementwise and Generic", func(t *testing.T) {
		assert.NoError(t, me.ElementwiseMul(ctx, dA, dB, dC, 4))
		assert.NoError(t, me.ElementwiseAdd(ctx, dA, dB, dC, 4))
		assert.NoError(t, me.Scale(ctx, dA, dC, 4, 2.0))
		assert.NoError(t, me.BiasAdd(ctx, dA, dB, dC, 2, 2))
		assert.NoError(t, me.ReLU(ctx, dA, dC, 4))
		assert.NoError(t, me.SiLU(ctx, dA, dC, 4))
		assert.NoError(t, me.Sigmoid(ctx, dA, dC, 4))
		assert.NoError(t, me.LayerNorm(ctx, dA, dB, dC, dD, 1, 4, 1e-5))
		assert.NoError(t, me.RoPE2D3D(ctx, dA, dB, 1, 1, 1, 4, 2, 10000.0))
		assert.NoError(t, me.Sqrt(ctx, dA, dC, 4))
		assert.NoError(t, me.Exp(ctx, dA, dC, 4))
		assert.NoError(t, me.LogEpsilon(ctx, dA, dC, 4, 1e-3))
		assert.NoError(t, me.Clamp(ctx, dA, dC, 4, -1.0, 1.0))
		assert.NoError(t, me.NearestUpsample2D(ctx, dA, dC, 1, 1, 2, 2, 2))
	})

	t.Run("Sampling and Sparsity", func(t *testing.T) {
		assert.NoError(t, me.EmbeddingLookup(ctx, dA, dC, 2, 16, backend.QUANT_FP_32, 1.0))
	})

	t.Run("Diffusion and Multimodal Ops", func(t *testing.T) {
		assert.NoError(t, me.CFGGuidance(ctx, dA, dB, dC, 16, 7.5))
		assert.NoError(t, me.EulerStep(ctx, dA, dB, dC, 16, 0.5, 0.5, 0.1, 0.05))
		assert.NoError(t, me.ConcatDualEmb(ctx, dA, dB, dC, 4, 2, 2))
		assert.NoError(t, me.BiasAddNCHW(ctx, dA, dB, dC, 1, 2, 8))
		assert.NoError(t, me.Concat(ctx, dA, dB, dC, 1, 2, 2))
		assert.NoError(t, me.TensorConcat(ctx, []backend.DevicePtr{dA, dB}, dC, 0, [][]int{{4, 4}, {4, 4}}))
		assert.NoError(t, me.Slice(ctx, dA, dC, 1, 4, 0, 2))
		assert.NoError(t, me.CrossAttention(ctx, dA, dB, dC, dD, 1, 2, 2, 1, 2, 1.0))
		assert.NoError(t, me.CrossAttentionCausal(ctx, dA, dB, dC, dD, 1, 2, 2, 1, 2, 1.0, true))
		assert.NoError(t, me.Idefics3Merge(ctx, dA, dC, 4, 4, 2, 2))
		assert.NoError(t, me.AddAndScale(ctx, dA, dB, dC, 0.5, 16))
		assert.NoError(t, me.TransposePLE(ctx, dA, dC, 4, 2, 2))
		assert.NoError(t, me.DispatchKernel(ctx, "mega", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil))

		zb1 := me.GetZeroBias(16)
		zb2 := me.GetZeroBias(16)
		assert.Equal(t, zb1, zb2)

		bt1, err := me.GetBlockTableBuf(2048)
		assert.NoError(t, err)
		assert.NotNil(t, bt1)

		bt2, err := me.GetBlockTableBuf(1024)
		assert.NoError(t, err)
		assert.Equal(t, bt1, bt2)

		bt3, err := me.GetBlockTableBuf(8192)
		assert.NoError(t, err)
		assert.NotNil(t, bt3)

		me.SetKVCachePool(dA)

		assert.NoError(t, me.TensorConcat(ctx, nil, dA, 0, nil))
		assert.NoError(t, me.TensorConcat(ctx, []backend.DevicePtr{dA}, dA, 0, [][]int{{4}}))
		assert.NoError(t, me.TensorConcat(ctx, []backend.DevicePtr{dA, dB, dC}, dD, 0, [][]int{{2, 2}, {2, 2}, {2, 2}}))
		assert.Error(t, me.TensorConcat(ctx, []backend.DevicePtr{dA, dB}, dC, 0, [][]int{{4}}))
	})

	t.Run("Empty Kernels Error Handling", func(t *testing.T) {
		emptyMe := &MathEngine{MathEngineBase: &gpubase.MathEngineBase{Driver: d, Kernels: make(map[string]backend.Function)}}
		assert.Error(t, emptyMe.RMSNorm(ctx, dA, dB, dC, 1, 4, 1e-5))
		assert.Error(t, emptyMe.Softmax(ctx, dA, dC, 1, 4, 1.0))
		assert.Error(t, emptyMe.SwiGLU(ctx, dA, dB, dC, 4))
		assert.Error(t, emptyMe.GeGLU(ctx, dA, dB, dC, 4))
		assert.Error(t, emptyMe.ResidualAdd(ctx, dC, dA, 4))
		assert.Error(t, emptyMe.Dequantize(ctx, dA, dC, 16, backend.QUANT_Q_8_0))
		assert.Error(t, emptyMe.QuantizedMatMul(ctx, dA, dB, dC, 2, 2, 2, false, false, backend.QUANT_FP_8))
		assert.Error(t, emptyMe.GELU(ctx, dA, dC, 4))
		assert.Error(t, emptyMe.QuickGELU(ctx, dA, dC, 4))
		assert.Error(t, emptyMe.LayerNorm(ctx, dA, dB, dC, dD, 1, 4, 1e-5))
		assert.Error(t, emptyMe.RoPE2D3D(ctx, dA, dB, 1, 1, 1, 4, 2, 10000.0))
		assert.Error(t, emptyMe.Conv2D(ctx, dA, dB, dC, dD, 1, 1, 1, 3, 3, 2, 2, 1, 1, 0, 0))
		assert.Error(t, emptyMe.STFT(ctx, dA, dD, 1, 8, 4, 2, 4))
		assert.Error(t, emptyMe.Dequantize(ctx, dA, dC, 16, backend.QUANT_Q_4_K))
		assert.Error(t, emptyMe.ElementwiseMul(ctx, dA, dB, dC, 4))
		assert.Error(t, emptyMe.ElementwiseAdd(ctx, dA, dB, dC, 4))
		assert.Error(t, emptyMe.Scale(ctx, dA, dC, 4, 2.0))
		assert.Error(t, emptyMe.BiasAdd(ctx, dA, dB, dC, 2, 2))
		assert.Error(t, emptyMe.ReLU(ctx, dA, dC, 4))
		assert.Error(t, emptyMe.SiLU(ctx, dA, dC, 4))
		assert.Error(t, emptyMe.Sigmoid(ctx, dA, dC, 4))
	})
}

func TestRocmBLAS_Create(t *testing.T) {
	setupMockRocm(t)
	t.Run("delegates to hipblas", func(t *testing.T) {
		var h uintptr
		assert.Equal(t, 0, rocmBLAS{}.Create(&h))
		assert.Equal(t, uintptr(0x6000), h)
	})
	t.Run("propagates error code", func(t *testing.T) {
		rocm.HipblasCreate = func(handle *uintptr) int { return 7 }
		var h uintptr
		assert.Equal(t, 7, rocmBLAS{}.Create(&h))
		assert.Equal(t, uintptr(0), h)
	})
	t.Run("nil binding returns -1", func(t *testing.T) {
		rocm.HipblasCreate = nil
		var h uintptr
		assert.Equal(t, -1, rocmBLAS{}.Create(&h))
	})
}

func TestRocmBLAS_Destroy(t *testing.T) {
	setupMockRocm(t)
	t.Run("delegates handle", func(t *testing.T) {
		var got uintptr
		rocm.HipblasDestroy = func(handle uintptr) int { got = handle; return 0 }
		rocmBLAS{}.Destroy(0x1234)
		assert.Equal(t, uintptr(0x1234), got)
	})
	t.Run("nil binding does not panic", func(t *testing.T) {
		rocm.HipblasDestroy = nil
		assert.NotPanics(t, func() { rocmBLAS{}.Destroy(1) })
	})
}

func TestRocmBLAS_SetStream(t *testing.T) {
	setupMockRocm(t)
	t.Run("delegates handle and stream", func(t *testing.T) {
		var gh, gs uintptr
		rocm.HipblasSetStream = func(handle, stream uintptr) int { gh, gs = handle, stream; return 3 }
		assert.Equal(t, 3, rocmBLAS{}.SetStream(5, 6))
		assert.Equal(t, uintptr(5), gh)
		assert.Equal(t, uintptr(6), gs)
	})
	t.Run("nil binding returns -1", func(t *testing.T) {
		rocm.HipblasSetStream = nil
		assert.Equal(t, -1, rocmBLAS{}.SetStream(1, 2))
	})
}

func TestRocmBLAS_Sgemm(t *testing.T) {
	setupMockRocm(t)
	t.Run("maps ops and forwards args", func(t *testing.T) {
		var ta, tb, gm, gn, gk, glda, gldb, gldc int
		var ga, gb float32
		rocm.HipblasSgemm = func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
			ta, tb, gm, gn, gk, glda, gldb, gldc = transa, transb, m, n, k, lda, ldb, ldc
			ga, gb = *alpha, *beta
			return 0
		}
		alpha, beta := float32(2), float32(0.5)
		assert.Equal(t, 0, rocmBLAS{}.Sgemm(1, 0, 1, 2, 3, 4, &alpha, 10, 5, 20, 6, &beta, 30, 7))
		assert.Equal(t, 111, ta)
		assert.Equal(t, 112, tb)
		assert.Equal(t, []int{2, 3, 4, 5, 6, 7}, []int{gm, gn, gk, glda, gldb, gldc})
		assert.Equal(t, float32(2), ga)
		assert.Equal(t, float32(0.5), gb)
	})
	t.Run("propagates error code", func(t *testing.T) {
		rocm.HipblasSgemm = func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
			return 9
		}
		assert.Equal(t, 9, rocmBLAS{}.Sgemm(1, 0, 0, 1, 1, 1, nil, 0, 1, 0, 1, nil, 0, 1))
	})
	t.Run("nil binding returns -1", func(t *testing.T) {
		rocm.HipblasSgemm = nil
		assert.Equal(t, -1, rocmBLAS{}.Sgemm(1, 0, 0, 1, 1, 1, nil, 0, 1, 0, 1, nil, 0, 1))
	})
}

func TestHipblasOp(t *testing.T) {
	tests := []struct {
		name string
		in   int
		want int
	}{
		{"no transpose", 0, 111},
		{"transpose", 1, 112},
		{"any nonzero is transpose", 5, 112},
		{"negative is transpose", -1, 112},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, hipblasOp(tc.in))
		})
	}
}

func TestRocmBLAS_GemmEx16(t *testing.T) {
	t.Run("returns -1 without the hipblasGemmEx symbol", func(t *testing.T) {
		old := rocm.HipblasGemmExAddr
		rocm.HipblasGemmExAddr = 0
		t.Cleanup(func() { rocm.HipblasGemmExAddr = old })
		assert.Equal(t, -1, rocmBLAS{}.GemmEx16(1, 2, 3, 4, 1, 1, 1, false))
		assert.Equal(t, -1, rocmBLAS{}.GemmEx16(1, 2, 3, 4, 1, 1, 1, true))
	})
}
