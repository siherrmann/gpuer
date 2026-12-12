package math

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/platform/cuda"
)

func TestCudaBLAS_Create(t *testing.T) {
	installCudaMocks()
	t.Cleanup(func() { shouldFail = false })
	t.Run("success sets handle", func(t *testing.T) {
		shouldFail = false
		var h uintptr
		assert.Equal(t, 0, cudaBLAS{}.Create(&h))
		assert.Equal(t, uintptr(1), h)
	})
	t.Run("failure returns nonzero", func(t *testing.T) {
		shouldFail = true
		var h uintptr
		assert.NotEqual(t, 0, cudaBLAS{}.Create(&h))
		assert.Equal(t, uintptr(0), h)
	})
}

func TestCudaBLAS_Destroy(t *testing.T) {
	installCudaMocks()
	t.Cleanup(func() { shouldFail = false })
	t.Run("calls through package var", func(t *testing.T) {
		var got uintptr
		cuda.CublasDestroyV2 = func(handle uintptr) int { got = handle; return 0 }
		cudaBLAS{}.Destroy(42)
		assert.Equal(t, uintptr(42), got)
	})
}

func TestCudaBLAS_SetStream(t *testing.T) {
	installCudaMocks()
	t.Cleanup(func() { shouldFail = false })
	t.Run("success", func(t *testing.T) {
		shouldFail = false
		assert.Equal(t, 0, cudaBLAS{}.SetStream(1, 2))
	})
	t.Run("failure", func(t *testing.T) {
		shouldFail = true
		assert.NotEqual(t, 0, cudaBLAS{}.SetStream(1, 2))
	})
}

func TestCudaBLAS_Sgemm(t *testing.T) {
	installCudaMocks()
	t.Cleanup(func() { shouldFail = false })
	t.Run("forwards all arguments", func(t *testing.T) {
		var gotM, gotN, gotK, gotLda int
		var gotAlpha float32
		cuda.CublasSgemmV2 = func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
			gotM, gotN, gotK, gotLda, gotAlpha = m, n, k, lda, *alpha
			return 0
		}
		a, b := float32(2), float32(0)
		assert.Equal(t, 0, cudaBLAS{}.Sgemm(1, 0, 0, 3, 4, 5, &a, 10, 6, 20, 7, &b, 30, 8))
		assert.Equal(t, []int{3, 4, 5, 6}, []int{gotM, gotN, gotK, gotLda})
		assert.Equal(t, float32(2), gotAlpha)
	})
	t.Run("propagates error code", func(t *testing.T) {
		cuda.CublasSgemmV2 = func(uintptr, int, int, int, int, int, *float32, uintptr, int, uintptr, int, *float32, uintptr, int) int {
			return 7
		}
		a := float32(1)
		assert.Equal(t, 7, cudaBLAS{}.Sgemm(1, 0, 0, 1, 1, 1, &a, 0, 1, 0, 1, &a, 0, 1))
	})
}

func TestCudaBLAS_Label(t *testing.T) {
	t.Run("names the vendor library", func(t *testing.T) {
		assert.Equal(t, "CUDA", cudaBLAS{}.Label())
	})
}

func TestNewMathEngine(t *testing.T) {
	t.Cleanup(func() { shouldFail = false })

	t.Run("success wires cuBLAS and embedded kernels", func(t *testing.T) {
		d := newMockedDriver(t)
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		require.NotNil(t, eng)
		defer eng.Close()
		assert.Equal(t, uintptr(1), eng.BlasHandle)
		assert.IsType(t, cudaBLAS{}, eng.Vendor)
		assert.Equal(t, "CUDA", eng.Vendor.Label())
		assert.Equal(t, d, eng.Driver)
		assert.NotEmpty(t, kernelsPtx)
		assert.NotEmpty(t, eng.Kernels)
	})

	t.Run("blas and module failure degrades gracefully", func(t *testing.T) {
		d := newMockedDriver(t)
		shouldFail = true
		eng, err := NewMathEngine(d)
		shouldFail = false
		require.NoError(t, err)
		require.NotNil(t, eng)
		assert.Equal(t, uintptr(0), eng.BlasHandle)
		assert.Nil(t, eng.CustomMod)
		assert.Equal(t, "CUDA", eng.Vendor.Label())
		assert.Equal(t, d, eng.Driver)
		assert.NotNil(t, eng.Kernels)
		assert.Empty(t, eng.Kernels)
		assert.NotNil(t, eng.ZeroBiasCache)
		assert.Empty(t, eng.ZeroBiasCache)
	})

	t.Run("gemm uses cublas when handle is set", func(t *testing.T) {
		d := newMockedDriver(t)
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		defer eng.Close()

		var calls, gotM, gotN, gotK int
		var gotHandle uintptr
		cuda.CublasSgemmV2 = func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
			calls++
			gotHandle, gotM, gotN, gotK = handle, m, n, k
			return 0
		}
		launches := 0
		cuda.CuLaunchKernel = func(uintptr, uint32, uint32, uint32, uint32, uint32, uint32, uint32, uintptr, *unsafe.Pointer, *unsafe.Pointer) int {
			launches++
			return 0
		}
		a, _ := d.Alloc(64)
		b, _ := d.Alloc(64)
		c, _ := d.Alloc(64)
		require.NoError(t, eng.Gemm(false, false, 2, 3, 4, 1, a, 4, b, 3, 0, c, 3, nil))
		assert.Equal(t, 1, calls)
		assert.Equal(t, uintptr(1), gotHandle)
		// row-major to column-major swap: cuBLAS sees (n, m, k)
		assert.Equal(t, []int{3, 2, 4}, []int{gotM, gotN, gotK})
		assert.Equal(t, 0, launches)
	})

	t.Run("gemm falls back to kernel launch without blas", func(t *testing.T) {
		d := newMockedDriver(t)
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		defer eng.Close()
		eng.BlasHandle = 0

		calls := 0
		cuda.CublasSgemmV2 = func(uintptr, int, int, int, int, int, *float32, uintptr, int, uintptr, int, *float32, uintptr, int) int {
			calls++
			return 0
		}
		a, _ := d.Alloc(64)
		b, _ := d.Alloc(64)
		c, _ := d.Alloc(64)
		launchedKernels = nil
		require.NoError(t, eng.Gemm(false, false, 2, 2, 2, 1, a, 2, b, 2, 0, c, 2, nil))
		assert.Equal(t, 0, calls)
		assert.Equal(t, []string{"gemm_f32_kernel"}, launchedKernels)
	})

	t.Run("gemm error from cublas is reported", func(t *testing.T) {
		d := newMockedDriver(t)
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		defer eng.Close()
		cuda.CublasSgemmV2 = func(uintptr, int, int, int, int, int, *float32, uintptr, int, uintptr, int, *float32, uintptr, int) int {
			return 5
		}
		a, _ := d.Alloc(64)
		assert.Error(t, eng.Gemm(false, false, 2, 2, 2, 1, a, 2, a, 2, 0, a, 2, nil))
	})
}

func TestCudaBLAS_GemmEx16(t *testing.T) {
	t.Run("returns -1 without the cublasGemmEx symbol", func(t *testing.T) {
		old := cuda.CublasGemmExAddr
		cuda.CublasGemmExAddr = 0
		t.Cleanup(func() { cuda.CublasGemmExAddr = old })
		assert.Equal(t, -1, cudaBLAS{}.GemmEx16(1, 2, 3, 4, 1, 1, 1, false))
		assert.Equal(t, -1, cudaBLAS{}.GemmEx16(1, 2, 3, 4, 1, 1, 1, true))
	})
}
