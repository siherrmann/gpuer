package math

import (
	"sync"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/platform/cuda"
	"github.com/siherrmann/gpuer/platform/gpubase"
)

var shouldFail bool

// kernelNames maps fake function handles to kernel names; launchedKernels records the names passed to CuLaunchKernel.
var (
	kernelNames     map[uintptr]string
	launchedKernels []string
)

// installCudaMocks swaps the purego CUDA/cuBLAS bindings for an in-memory fake with a counting kernel launch.
func installCudaMocks() {
	cuda.LoadOnce = sync.Once{}
	cuda.LoadOnce.Do(func() {})
	cuda.LoadErr = nil
	cuda.CudaLoaded = true
	cuda.CublasLoaded = true

	mockHeap := make(map[uintptr][]byte)
	var nextHeapAddr uintptr = 1000

	shouldFail = false
	kernelNames = map[uintptr]string{}
	launchedKernels = nil

	cuda.CuInit = func(flags uint32) int {
		if shouldFail {
			return 1
		}
		return 0
	}
	cuda.CuDeviceGet = func(device *int32, ordinal int32) int {
		if shouldFail {
			return 1
		}
		*device = 0
		return 0
	}
	cuda.CuCtxCreate = func(context *uintptr, flags uint32, dev int32) int {
		if shouldFail {
			return 1
		}
		*context = 1
		return 0
	}
	cuda.CuCtxDestroy = func(context uintptr) int {
		if shouldFail {
			return 1
		}
		return 0
	}
	cuda.CuMemAlloc = func(dptr *uintptr, bytesize uintptr) int {
		if shouldFail {
			return 1
		}
		buf := make([]byte, bytesize)
		addr := nextHeapAddr
		nextHeapAddr += bytesize + 16
		mockHeap[addr] = buf
		*dptr = addr
		return 0
	}
	cuda.CuMemFree = func(dptr uintptr) int {
		if shouldFail {
			return 1
		}
		delete(mockHeap, dptr)
		return 0
	}
	cuda.CuMemcpyH2D = func(dptr uintptr, src unsafe.Pointer, bytesize uintptr) int {
		if shouldFail {
			return 1
		}
		buf, ok := mockHeap[dptr]
		if !ok {
			return 1
		}
		srcSlice := unsafe.Slice((*byte)(src), bytesize)
		copy(buf, srcSlice)
		return 0
	}
	cuda.CuMemcpyH2DAsync = func(dptr uintptr, src unsafe.Pointer, bytesize uintptr, stream uintptr) int {
		if shouldFail {
			return 1
		}
		return cuda.CuMemcpyH2D(dptr, src, bytesize)
	}
	cuda.CuMemcpyD2H = func(dst unsafe.Pointer, src uintptr, bytesize uintptr) int {
		if shouldFail {
			return 1
		}
		buf, ok := mockHeap[src]
		if !ok {
			return 1
		}
		dstSlice := unsafe.Slice((*byte)(dst), bytesize)
		copy(dstSlice, buf)
		return 0
	}
	cuda.CuMemcpyD2HAsync = func(dst unsafe.Pointer, src uintptr, bytesize uintptr, stream uintptr) int {
		if shouldFail {
			return 1
		}
		return cuda.CuMemcpyD2H(dst, src, bytesize)
	}
	cuda.CuMemcpyDtoD = func(dptrDst uintptr, dptrSrc uintptr, bytesize uintptr) int {
		if shouldFail {
			return 1
		}
		bufDst, ok1 := mockHeap[dptrDst]
		bufSrc, ok2 := mockHeap[dptrSrc]
		if !ok1 || !ok2 {
			return 1
		}
		copy(bufDst, bufSrc)
		return 0
	}
	cuda.CuMemcpyDtoDAsync = func(dptrDst uintptr, dptrSrc uintptr, bytesize uintptr, stream uintptr) int {
		if shouldFail {
			return 1
		}
		return cuda.CuMemcpyDtoD(dptrDst, dptrSrc, bytesize)
	}
	cuda.CuStreamCreate = func(stream *uintptr, flags uint32) int {
		if shouldFail {
			return 1
		}
		*stream = 1
		return 0
	}
	cuda.CuStreamDestroy = func(stream uintptr) int {
		if shouldFail {
			return 1
		}
		return 0
	}
	cuda.CuStreamSynchronize = func(stream uintptr) int {
		if shouldFail {
			return 1
		}
		return 0
	}
	cuda.CuCtxSynchronize = func() int {
		if shouldFail {
			return 1
		}
		return 0
	}
	cuda.CuModuleLoadData = func(mod *uintptr, image unsafe.Pointer) int {
		if shouldFail {
			return 1
		}
		*mod = 1
		return 0
	}
	cuda.CuModuleGetFunction = func(fn *uintptr, mod uintptr, name *byte) int {
		if shouldFail {
			return 1
		}
		var n []byte
		for i := 0; name != nil; i++ {
			c := *(*byte)(unsafe.Add(unsafe.Pointer(name), i))
			if c == 0 {
				break
			}
			n = append(n, c)
		}
		handle := uintptr(len(kernelNames) + 1)
		kernelNames[handle] = string(n)
		*fn = handle
		return 0
	}
	cuda.CublasCreateV2 = func(handle *uintptr) int {
		if shouldFail {
			return 1
		}
		*handle = 1
		return 0
	}
	cuda.CublasDestroyV2 = func(handle uintptr) int {
		if shouldFail {
			return 1
		}
		return 0
	}
	cuda.CublasSetStreamV2 = func(handle uintptr, stream uintptr) int {
		if shouldFail {
			return 1
		}
		return 0
	}
	cuda.CublasSgemmV2 = func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
		if shouldFail {
			return 1
		}
		buf, ok := mockHeap[C]
		if ok {
			floatSlice := unsafe.Slice((*float32)(unsafe.Pointer(&buf[0])), len(buf)/4)
			for i := range floatSlice {
				floatSlice[i] = 8.0
			}
		}
		return 0
	}

	cuda.CuLaunchKernel = func(fn uintptr, gX, gY, gZ uint32, bX, bY, bZ uint32, smem uint32, stream uintptr, kparams *unsafe.Pointer, extra *unsafe.Pointer) int {
		if shouldFail {
			return 1
		}
		launchedKernels = append(launchedKernels, kernelNames[fn])
		return 0
	}
}

func newMockedDriver(t *testing.T) *cuda.Driver {
	t.Helper()
	installCudaMocks()
	shouldFail = false
	d := cuda.NewDriver()
	require.NoError(t, d.Init())
	return d
}

var _ gpubase.BLASVendor = cudaBLAS{}
