package cuda

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
	"github.com/siherrmann/gpuer/platform/gpubase"
)

var (
	libCuda   uintptr
	libCublas uintptr

	CudaLoaded   bool
	CublasLoaded bool
	LoadErr      error
	LoadOnce     sync.Once
)

// Driver API Symbols
var (
	CuInit                      func(flags uint32) int
	CuDeviceGet                 func(device *int32, ordinal int32) int
	CuCtxCreate                 func(context *uintptr, flags uint32, dev int32) int
	CuCtxSetCurrent             func(context uintptr) int
	CuCtxDestroy                func(context uintptr) int
	CuMemAlloc                  func(dptr *uintptr, bytesize uintptr) int
	CuMemFree                   func(dptr uintptr) int
	CuMemcpyH2D                 func(dptr uintptr, src unsafe.Pointer, bytesize uintptr) int
	CuMemcpyH2DAsync            func(dptr uintptr, src unsafe.Pointer, bytesize uintptr, stream uintptr) int
	CuMemcpyD2H                 func(dst unsafe.Pointer, src uintptr, bytesize uintptr) int
	CuMemcpyD2HAsync            func(dst unsafe.Pointer, src uintptr, bytesize uintptr, stream uintptr) int
	CuMemcpyDtoD                func(dptrDst uintptr, dptrSrc uintptr, bytesize uintptr) int
	CuMemcpyDtoDAsync           func(dptrDst uintptr, dptrSrc uintptr, bytesize uintptr, stream uintptr) int
	CuStreamCreate              func(stream *uintptr, flags uint32) int
	CuStreamCreateWithPriority  func(stream *uintptr, flags uint32, priority int32) int
	CuCtxGetStreamPriorityRange func(leastPriority *int32, greatestPriority *int32) int
	CuStreamDestroy             func(stream uintptr) int
	CuStreamSynchronize         func(stream uintptr) int
	CuCtxSynchronize            func() int
	CuModuleLoadData            func(mod *uintptr, image unsafe.Pointer) int
	CuModuleUnload              func(mod uintptr) int
	CuModuleGetFunction         func(fn *uintptr, mod uintptr, name *byte) int
	CuLaunchKernel              func(fn uintptr, gX, gY, gZ uint32, bX, bY, bZ uint32, smem uint32, stream uintptr, kparams *unsafe.Pointer, extra *unsafe.Pointer) int
)

// cuBLAS API Symbols
var (
	CublasCreateV2    func(handle *uintptr) int
	CublasDestroyV2   func(handle uintptr) int
	CublasSetStreamV2 func(handle uintptr, stream uintptr) int
	// CublasGemmExAddr is the address of cublasGemmEx (called through gpubase.CallC).
	CublasGemmExAddr uintptr
	CublasSgemmV2    func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int
)

func loadLibrary(names []string) (uintptr, error) {
	var lastErr error
	for _, name := range names {
		handle, err := gpubase.OpenLibrary(name)
		if err == nil {
			return handle, nil
		}
		lastErr = err
	}
	return 0, fmt.Errorf("failed to load library: %w", lastErr)
}

var mockGOOS = runtime.GOOS

// LoadSymbols loads libcuda/libcublas for the current OS and binds every
// Cu*/Cublas* function pointer above via purego; runs at most once (LoadOnce).
func LoadSymbols() error {
	LoadOnce.Do(func() {
		var cudaLibs, cublasLibs []string
		goos := mockGOOS
		switch goos {
		case "windows":
			cudaLibs = []string{"nvcuda.dll"}
			cublasLibs = []string{"cublas64_12.dll", "cublas64_11.dll", "cublas.dll"}
		case "linux":
			cudaLibs = []string{"libcuda.so.1", "libcuda.so"}
			cublasLibs = []string{"libcublas.so.12", "libcublas.so.11", "libcublas.so"}
		default:
			LoadErr = fmt.Errorf("unsupported OS: %s", goos)
			return
		}

		libCuda, LoadErr = loadLibrary(cudaLibs)
		if LoadErr != nil {
			return
		}
		CudaLoaded = true

		libCublas, LoadErr = loadLibrary(cublasLibs)
		if LoadErr != nil {
			return
		}
		CublasLoaded = true

		purego.RegisterLibFunc(&CuInit, libCuda, "cuInit")
		purego.RegisterLibFunc(&CuDeviceGet, libCuda, "cuDeviceGet")
		purego.RegisterLibFunc(&CuCtxCreate, libCuda, "cuCtxCreate_v2")
		purego.RegisterLibFunc(&CuCtxSetCurrent, libCuda, "cuCtxSetCurrent")
		purego.RegisterLibFunc(&CuCtxDestroy, libCuda, "cuCtxDestroy_v2")
		purego.RegisterLibFunc(&CuMemAlloc, libCuda, "cuMemAlloc_v2")
		purego.RegisterLibFunc(&CuMemFree, libCuda, "cuMemFree_v2")
		purego.RegisterLibFunc(&CuMemcpyH2D, libCuda, "cuMemcpyHtoD_v2")
		purego.RegisterLibFunc(&CuMemcpyH2DAsync, libCuda, "cuMemcpyHtoDAsync_v2")
		purego.RegisterLibFunc(&CuMemcpyD2H, libCuda, "cuMemcpyDtoH_v2")
		purego.RegisterLibFunc(&CuMemcpyD2HAsync, libCuda, "cuMemcpyDtoHAsync_v2")
		purego.RegisterLibFunc(&CuMemcpyDtoD, libCuda, "cuMemcpyDtoD_v2")
		purego.RegisterLibFunc(&CuMemcpyDtoDAsync, libCuda, "cuMemcpyDtoDAsync_v2")
		purego.RegisterLibFunc(&CuStreamCreate, libCuda, "cuStreamCreate")
		purego.RegisterLibFunc(&CuStreamCreateWithPriority, libCuda, "cuStreamCreateWithPriority")
		purego.RegisterLibFunc(&CuCtxGetStreamPriorityRange, libCuda, "cuCtxGetStreamPriorityRange")
		purego.RegisterLibFunc(&CuStreamDestroy, libCuda, "cuStreamDestroy")
		purego.RegisterLibFunc(&CuStreamSynchronize, libCuda, "cuStreamSynchronize")
		purego.RegisterLibFunc(&CuCtxSynchronize, libCuda, "cuCtxSynchronize")
		purego.RegisterLibFunc(&CuModuleLoadData, libCuda, "cuModuleLoadData")
		purego.RegisterLibFunc(&CuModuleUnload, libCuda, "cuModuleUnload")
		purego.RegisterLibFunc(&CuModuleGetFunction, libCuda, "cuModuleGetFunction")
		purego.RegisterLibFunc(&CuLaunchKernel, libCuda, "cuLaunchKernel")

		purego.RegisterLibFunc(&CublasCreateV2, libCublas, "cublasCreate_v2")
		purego.RegisterLibFunc(&CublasDestroyV2, libCublas, "cublasDestroy_v2")
		purego.RegisterLibFunc(&CublasSetStreamV2, libCublas, "cublasSetStream_v2")
		purego.RegisterLibFunc(&CublasSgemmV2, libCublas, "cublasSgemm_v2")
		CublasGemmExAddr, _ = gpubase.Symbol(libCublas, "cublasGemmEx")
	})

	return LoadErr
}
