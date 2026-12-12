package math

import (
	"encoding/binary"
	"math"
	"sync"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/platform/rocm"
)

func float32ToBytes(slice []float32) []byte {
	buf := make([]byte, len(slice)*4)
	for i, f := range slice {
		binary.LittleEndian.PutUint32(buf[i*4:(i+1)*4], math.Float32bits(f))
	}
	return buf
}

func setupMockRocm(t *testing.T) (*rocm.Driver, *MathEngine) {
	t.Helper()
	origLaunch, origCreate, origDestroy := rocm.HipModuleLaunchKernel, rocm.HipblasCreate, rocm.HipblasDestroy
	origSetStream, origSgemm := rocm.HipblasSetStream, rocm.HipblasSgemm
	t.Cleanup(func() {
		rocm.HipModuleLaunchKernel, rocm.HipblasCreate, rocm.HipblasDestroy = origLaunch, origCreate, origDestroy
		rocm.HipblasSetStream, rocm.HipblasSgemm = origSetStream, origSgemm
	})
	rocm.LoadOnce = sync.Once{}
	rocm.LoadOnce.Do(func() {})
	rocm.LoadErr = nil
	rocm.HipLoaded = true

	rocm.HipInit = func(flags uint32) int { return 0 }
	rocm.HipDeviceGet = func(device *int32, ordinal int32) int { *device = 0; return 0 }
	rocm.HipCtxCreate = func(ctx *uintptr, flags uint32, device int32) int { *ctx = 0x1000; return 0 }
	rocm.HipCtxDestroy = func(ctx uintptr) int { return 0 }
	rocm.HipMalloc = func(dptr *uintptr, size uintptr) int { *dptr = 0x2000; return 0 }
	rocm.HipFree = func(dptr uintptr) int { return 0 }
	rocm.HipMemcpyH2D = func(dst uintptr, src unsafe.Pointer, size uintptr) int { return 0 }
	rocm.HipMemcpyH2DAsync = func(dst uintptr, src unsafe.Pointer, size uintptr, stream uintptr) int { return 0 }
	rocm.HipMemcpyD2H = func(dst unsafe.Pointer, src uintptr, size uintptr) int { return 0 }
	rocm.HipMemcpyD2HAsync = func(dst unsafe.Pointer, src uintptr, size uintptr, stream uintptr) int { return 0 }
	rocm.HipMemcpyDtoD = func(dst uintptr, src uintptr, size uintptr) int { return 0 }
	rocm.HipMemcpyDtoDAsync = func(dst uintptr, src uintptr, size uintptr, stream uintptr) int { return 0 }
	rocm.HipStreamCreate = func(stream *uintptr) int { *stream = 0x3000; return 0 }
	rocm.HipStreamDestroy = func(stream uintptr) int { return 0 }
	rocm.HipStreamSynchronize = func(stream uintptr) int { return 0 }
	rocm.HipDeviceSynchronize = func() int { return 0 }
	rocm.HipModuleLoadData = func(mod *uintptr, image unsafe.Pointer) int { *mod = 0x4000; return 0 }
	rocm.HipModuleGetFunction = func(fn *uintptr, mod uintptr, name string) int { *fn = 0x5000; return 0 }
	rocm.HipModuleLaunchKernel = func(fn uintptr, gX, gY, gZ int, bX, bY, bZ int, sharedMem int, stream uintptr, args unsafe.Pointer, extra unsafe.Pointer) int {
		return 0
	}

	rocm.HipblasCreate = func(handle *uintptr) int { *handle = 0x6000; return 0 }
	rocm.HipblasDestroy = func(handle uintptr) int { return 0 }
	rocm.HipblasSetStream = func(handle uintptr, stream uintptr) int { return 0 }
	rocm.HipblasSgemm = func(handle uintptr, transa, transb int, m, n, k int, alpha *float32, A uintptr, lda int, B uintptr, ldb int, beta *float32, C uintptr, ldc int) int {
		return 0
	}

	d := rocm.NewDriver()
	_ = d.Init()

	me, err := NewMathEngine(d)
	require.NoError(t, err)
	me.CustomMod = rocm.NewRocmModule(0x4000)
	_ = me.LoadKernels(kernelsHsaco)
	me.Kernels["mega"] = rocm.NewRocmFunction("", 0x5000)
	return d, me
}
