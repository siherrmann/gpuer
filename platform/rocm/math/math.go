package math

// Targets the RDNA2/RDNA3/RDNA4 consumer lineup (gfx1030/1031/1032, gfx1100-1102,
// gfx1200/1201) and the CDNA datacenter lineup (gfx900/906/908/90a/942) in one
// fat HSACO so the embedded blob below runs unmodified on whichever of these
// the end user has, with no per-user recompilation.
//go:generate hipcc --genco --offload-compress -I.. --offload-arch=gfx900,gfx906,gfx908,gfx90a,gfx942,gfx1030,gfx1031,gfx1032,gfx1100,gfx1101,gfx1102,gfx1200,gfx1201 kernels.hip -o kernels.hsaco

import (
	"unsafe"

	_ "embed"

	"github.com/siherrmann/gpuer/platform/gpubase"
	"github.com/siherrmann/gpuer/platform/rocm"
)

//go:embed kernels.hsaco
var kernelsHsaco []byte

// rocmBLAS implements gpubase.BLASVendor as a thin wrapper around the
// package-level purego hipBLAS function-pointer bindings in rocm's loader.go.
// Kept as a wrapper (not passing the function values directly) so *_test.go's
// existing pattern of reassigning HipblasCreate etc. as mocks keeps working —
// rocmBLAS calls through the package var at call time, not at bind time.
//
// hipblas.dll/libhipblas.so ships only with the full HIP SDK, not with a
// plain AMD GPU driver install (confirmed: a stock Adrenalin install carries
// amdhip64.dll + amd_comgr.dll but no hipblas.dll). So a shipped gpuer binary
// commonly finds LoadSymbols left every Hipblas* var nil — every method here
// must tolerate that instead of nil-deref panicking; -1 signals "unavailable"
// to gpubase.NewMathEngineBase, which falls back to the custom matmul_kernel.
type rocmBLAS struct{}

func (rocmBLAS) Create(handle *uintptr) int {
	if rocm.HipblasCreate == nil {
		return -1
	}
	return rocm.HipblasCreate(handle)
}
func (rocmBLAS) Destroy(handle uintptr) {
	if rocm.HipblasDestroy != nil {
		rocm.HipblasDestroy(handle)
	}
}
func (rocmBLAS) SetStream(handle, stream uintptr) int {
	if rocm.HipblasSetStream == nil {
		return -1
	}
	return rocm.HipblasSetStream(handle, stream)
}
func (rocmBLAS) Sgemm(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
	if rocm.HipblasSgemm == nil {
		return -1
	}
	return rocm.HipblasSgemm(handle, hipblasOp(transa), hipblasOp(transb), m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
}

// hipblasOp maps gpubase's 0/1 transpose flag to hipblasOperation_t
// (111=HIPBLAS_OP_N, 112=HIPBLAS_OP_T).
func hipblasOp(op int) int {
	if op == 0 {
		return 111
	}
	return 112
}
func (rocmBLAS) Label() string { return "ROCm" }

// MathEngine implements backend.MathEngine for ROCm. All math-op dispatch,
// module/kernel loading, and BLAS-handle lifecycle live in gpubase.MathEngineBase
// (shared with CUDA — see that package's doc comment); this type supplies
// only the hipBLAS vendor binding and the compiled HSACO blob.
type MathEngine struct {
	*gpubase.MathEngineBase
}

func NewMathEngine(driver *rocm.Driver) (*MathEngine, error) {
	base, err := gpubase.NewMathEngineBase(driver, rocmBLAS{}, kernelsHsaco)
	if err != nil {
		return nil, err
	}
	return &MathEngine{MathEngineBase: base}, nil
}

var gemmOne, gemmZero float32 = 1, 0 // alpha/beta must live outside the Go stack

// GemmEx16 implements gpubase.HalfGemmVendor: hipblasGemmEx on fp16 operands, fp32 accumulation.
func (rocmBLAS) GemmEx16(handle uintptr, a, w, c uintptr, m, n, k int, out32 bool) int {
	if rocm.HipblasGemmExAddr == 0 {
		return -1
	}
	const r32f, r16f, opN, opT, compute32f, algoDefault = 0, 2, 111, 112, 2, 160
	ct := uintptr(r16f)
	if out32 {
		ct = r32f
	}
	return int(gpubase.CallC(rocm.HipblasGemmExAddr, handle, opT, opN, uintptr(n), uintptr(m), uintptr(k),
		uintptr(unsafe.Pointer(&gemmOne)), w, r16f, uintptr(k), a, r16f, uintptr(k), // #nosec G103 -- the library reads the scalar through its address
		uintptr(unsafe.Pointer(&gemmZero)), c, ct, uintptr(n), compute32f, algoDefault)) // #nosec G103 -- the library reads the scalar through its address
}
