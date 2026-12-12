package cuda

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// Optional driver-API entry points (events, pinned host memory, memory info, device attributes). They are bound
// lazily and one by one, so a driver lacking any of them only loses that feature (the matching Driver method then
// reports an error / "unsupported") and never breaks the core path. UNTESTED ON HARDWARE.
var (
	extraOnce sync.Once
	extraErr  error

	CuEventCreate             func(ev *uintptr, flags uint32) int
	CuEventDestroy            func(ev uintptr) int
	CuEventRecord             func(ev uintptr, stream uintptr) int
	CuEventSynchronize        func(ev uintptr) int
	CuEventElapsedTime        func(ms *float32, start, end uintptr) int
	CuStreamWaitEvent         func(stream uintptr, ev uintptr, flags uint32) int
	CuMemHostRegister         func(p unsafe.Pointer, bytesize uintptr, flags uint32) int
	CuMemHostUnregister       func(p unsafe.Pointer) int
	CuMemHostGetDevicePointer func(dptr *uintptr, p unsafe.Pointer, flags uint32) int
	CuMemHostAlloc            func(pp *unsafe.Pointer, bytesize uintptr, flags uint32) int
	CuMemFreeHost             func(p unsafe.Pointer) int
	CuMemGetInfo              func(free *uintptr, total *uintptr) int
	CuDeviceGetAttribute      func(value *int32, attrib int32, dev int32) int
)

// tryRegister binds one symbol, swallowing purego's panic for a missing export.
func tryRegister(fn any, name string) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("cuda: symbol %s missing: %v", name, r)
		}
	}()
	purego.RegisterLibFunc(fn, libCuda, name)
	return nil
}

// loadExtraSymbols binds the optional entry points once; the returned error lists the first missing one (the
// others are still bound).
func loadExtraSymbols() error {
	extraOnce.Do(func() {
		if !CudaLoaded || libCuda == 0 {
			extraErr = errors.New("cuda extras: the CUDA driver library is not loaded")
			return
		}
		set := func(fn any, name string) {
			if err := tryRegister(fn, name); err != nil && extraErr == nil {
				extraErr = err
			}
		}
		set(&CuEventCreate, "cuEventCreate")
		set(&CuEventDestroy, "cuEventDestroy_v2")
		set(&CuEventRecord, "cuEventRecord")
		set(&CuEventSynchronize, "cuEventSynchronize")
		set(&CuEventElapsedTime, "cuEventElapsedTime")
		set(&CuStreamWaitEvent, "cuStreamWaitEvent")
		set(&CuMemHostRegister, "cuMemHostRegister_v2")
		set(&CuMemHostUnregister, "cuMemHostUnregister")
		set(&CuMemHostGetDevicePointer, "cuMemHostGetDevicePointer_v2")
		set(&CuMemHostAlloc, "cuMemHostAlloc")
		set(&CuMemFreeHost, "cuMemFreeHost")
		set(&CuMemGetInfo, "cuMemGetInfo_v2")
		set(&CuDeviceGetAttribute, "cuDeviceGetAttribute")
	})
	return extraErr
}
