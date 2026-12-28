package math

// kernels.ptx must be regenerated (nvcc) before the verify-pass kernel ple_proj_gemv_icb_kernel exists in it; until
// then the driver reports no PLEProjGEMV capability (see ../caps.go). The wmma kernels (tensor cores) need sm_80+, so
// the PTX target compute_80 is preferred. Untested on hardware.
//go:generate nvcc -ptx -O3 -arch=compute_80 -I.. kernels.cu -o kernels.ptx

import (
	"unsafe"

	_ "embed"

	"github.com/siherrmann/gpuer/platform/cuda"
	"github.com/siherrmann/gpuer/platform/gpubase"
)

//go:embed kernels.ptx
var kernelsPtx []byte

// cudaBLAS implements gpubase.BLASVendor as a thin wrapper around the
// package-level purego cuBLAS function-pointer bindings in loader.go. Kept
// as a wrapper (not passing the function values directly) so *_test.go's
// existing pattern of reassigning cuda.CublasCreateV2 etc. as mocks keeps
// working — cudaBLAS calls through the package var at call time, not at
// bind time.
type cudaBLAS struct{}

func (cudaBLAS) Create(handle *uintptr) int { return cuda.CublasCreateV2(handle) }
func (cudaBLAS) Destroy(handle uintptr)     { cuda.CublasDestroyV2(handle) }
func (cudaBLAS) SetStream(handle, stream uintptr) int {
	return cuda.CublasSetStreamV2(handle, stream)
}
func (cudaBLAS) Sgemm(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
	return cuda.CublasSgemmV2(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
}
func (cudaBLAS) Label() string { return "CUDA" }

// MathEngine implements backend.MathEngine for CUDA. All math-op dispatch,
// module/kernel loading, and BLAS-handle lifecycle live in gpubase.MathEngineBase
// (shared with ROCm — see that package's doc comment); this type supplies
// only the cuBLAS vendor binding and the compiled PTX blob.
type MathEngine struct {
	*gpubase.MathEngineBase
}

func NewMathEngine(driver *cuda.Driver) (*MathEngine, error) {
	driver.SetModuleKernels(kernelsPtx)
	base, err := gpubase.NewMathEngineBase(driver, cudaBLAS{}, kernelsPtx)
	if err != nil {
		return nil, err
	}
	return &MathEngine{MathEngineBase: base}, nil
}

var gemmOne, gemmZero float32 = 1, 0 // alpha/beta must live outside the Go stack

// GemmEx16 implements gpubase.HalfGemmVendor: cublasGemmEx on fp16 operands, fp32 accumulation. UNTESTED (no NVIDIA GPU).
func (cudaBLAS) GemmEx16(handle uintptr, a, w, c uintptr, m, n, k int, out32 bool) int {
	if cuda.CublasGemmExAddr == 0 {
		return -1
	}
	const r32f, r16f, opN, opT, compute32f = 0, 2, 0, 1, 68
	algoDefault := ^uintptr(0) // CUBLAS_GEMM_DEFAULT = -1
	ct := uintptr(r16f)
	if out32 {
		ct = r32f
	}
	return int(gpubase.CallC(cuda.CublasGemmExAddr, handle, opT, opN, uintptr(n), uintptr(m), uintptr(k),
		uintptr(unsafe.Pointer(&gemmOne)), w, r16f, uintptr(k), a, r16f, uintptr(k), // #nosec G103 -- the library reads the scalar through its address
		uintptr(unsafe.Pointer(&gemmZero)), c, ct, uintptr(n), compute32f, algoDefault)) // #nosec G103 -- the library reads the scalar through its address
}
