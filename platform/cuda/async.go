package cuda

import (
	"errors"
	"fmt"
	"sync/atomic"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Optional driver capabilities (backend.AsyncCopier, MemoryInfoer, PinnedAllocator), the CUDA counterpart of
// platform/rocm/asyncCopy.go. UNTESTED ON HARDWARE.

var (
	_ backend.AsyncCopier             = (*Driver)(nil)
	_ backend.MemoryInfoer            = (*Driver)(nil)
	_ backend.AllocatedMemoryReporter = (*Driver)(nil)
	_ backend.PinnedAllocator         = (*Driver)(nil)
)

var errNoExtra = errors.New("cuda: driver entry point unavailable")

func streamHandle(s backend.Stream) uintptr {
	if s == nil {
		return 0
	}
	return s.Handle()
}

// PinHost registers b for DMA (cuMemHostRegister, portable) and remembers its device-visible address.
func (d *Driver) PinHost(b []byte) error {
	const cuMemHostRegisterPortable, cuMemHostRegisterDeviceMap, cuMemHostRegisterReadOnly = 1, 2, 8
	if len(b) == 0 {
		return nil
	}
	if CuMemHostRegister == nil {
		return fmt.Errorf("cuMemHostRegister: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	p := unsafe.Pointer(&b[0]) // #nosec G103 -- the address of host memory for a call that takes one
	d.modMu.Lock()
	defer d.modMu.Unlock()
	if d.pinned == nil {
		d.pinned = map[unsafe.Pointer]uintptr{}
	}
	if _, ok := d.pinned[p]; ok {
		return nil
	}
	flags := uint32(cuMemHostRegisterPortable | cuMemHostRegisterDeviceMap)
	res := CuMemHostRegister(p, uintptr(len(b)), flags)
	if res != 0 {
		res = CuMemHostRegister(p, uintptr(len(b)), flags|cuMemHostRegisterReadOnly)
	}
	if res != 0 {
		return fmt.Errorf("cuMemHostRegister(%d MB) failed: code %d", len(b)>>20, res)
	}
	var va uintptr
	if CuMemHostGetDevicePointer != nil {
		CuMemHostGetDevicePointer(&va, p, 0)
	}
	d.pinned[p] = va
	return nil
}

func (d *Driver) unpinAll() {
	d.modMu.Lock()
	pinned := d.pinned
	d.pinned = nil
	d.modMu.Unlock()
	if CuMemHostUnregister == nil {
		return
	}
	for p := range pinned {
		CuMemHostUnregister(p)
	}
}

// HostDevicePtr returns the device-visible pointer of a host range previously registered with PinHost, so kernels
// can read it over PCIe without a copy (zero-copy expert weights). ok is false when b was never pinned or the
// driver reported no device address.
func (d *Driver) HostDevicePtr(b []byte) (backend.DevicePtr, bool) {
	if len(b) == 0 {
		return nil, false
	}
	d.modMu.Lock()
	defer d.modMu.Unlock()
	va, ok := d.pinned[unsafe.Pointer(&b[0])] // #nosec G103 -- the address only identifies the pinned buffer
	if !ok || va == 0 {
		return nil, false
	}
	return CudaDevicePtr{addr: va, size: int64(len(b))}, true
}

func (d *Driver) NewEvent() (uintptr, error) {
	if CuEventCreate == nil {
		return 0, fmt.Errorf("cuEventCreate: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	var ev uintptr
	const cuEventDefault = 0
	if res := CuEventCreate(&ev, cuEventDefault); res != 0 {
		return 0, fmt.Errorf("cuEventCreate failed: code %d", res)
	}
	return ev, nil
}

func (d *Driver) DestroyEvent(ev uintptr) {
	if ev != 0 && CuEventDestroy != nil {
		defer d.ensureCurrent()()
		CuEventDestroy(ev)
	}
}

func (d *Driver) RecordEvent(ev uintptr, s backend.Stream) error {
	if CuEventRecord == nil {
		return fmt.Errorf("cuEventRecord: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	if res := CuEventRecord(ev, streamHandle(s)); res != 0 {
		return fmt.Errorf("cuEventRecord failed: code %d", res)
	}
	return nil
}

func (d *Driver) StreamWaitEvent(s backend.Stream, ev uintptr) error {
	if CuStreamWaitEvent == nil {
		return fmt.Errorf("cuStreamWaitEvent: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	if res := CuStreamWaitEvent(streamHandle(s), ev, 0); res != 0 {
		return fmt.Errorf("cuStreamWaitEvent failed: code %d", res)
	}
	return nil
}

func (d *Driver) EventSynchronize(ev uintptr) error {
	if CuEventSynchronize == nil {
		return fmt.Errorf("cuEventSynchronize: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	if res := CuEventSynchronize(ev); res != 0 {
		return fmt.Errorf("cuEventSynchronize failed: code %d", res)
	}
	return nil
}

func (d *Driver) SynchronizeStream(s backend.Stream) error {
	if CuStreamSynchronize == nil {
		return fmt.Errorf("cuStreamSynchronize: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	if res := CuStreamSynchronize(streamHandle(s)); res != 0 {
		return fmt.Errorf("cuStreamSynchronize failed: code %d", res)
	}
	return nil
}

func (d *Driver) EventElapsedMs(start, stop uintptr) (float32, error) {
	if CuEventElapsedTime == nil {
		return 0, fmt.Errorf("cuEventElapsedTime: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	var ms float32
	if res := CuEventElapsedTime(&ms, start, stop); res != 0 {
		return 0, fmt.Errorf("cuEventElapsedTime failed: code %d", res)
	}
	return ms, nil
}

// FreeMemory reports the device's free and total memory in bytes (0, 0 when unavailable).
// On Windows the runtime does not count what other programs hold, so that is taken off, as measured by the first call.
func (d *Driver) FreeMemory() (free, total int64) {
	if CuMemGetInfo == nil {
		return 0, 0
	}
	defer d.ensureCurrent()()
	var f, t uintptr
	if res := CuMemGetInfo(&f, &t); res != 0 {
		return 0, 0
	}
	d.othersOnce.Do(func() { d.others = backend.VideoMemoryOfOthers(intconv.To[int64](t)) })
	return max(0, int64(f)-d.others), int64(t)
}

// AllocatedMemory reports the device memory in use, total minus free from cuMemGetInfo: device-wide, the runtime has no
// per-process figure (0 when unavailable).
func (d *Driver) AllocatedMemory() int64 {
	free, total := d.FreeMemory()
	return total - free
}

// hostPinned counts the bytes of all AllocPinned ranges of the process.
var hostPinned atomic.Int64

// PinnedBytes is how much AllocPinned memory the process holds.
func (d *Driver) PinnedBytes() int64 { return hostPinned.Load() }

// AllocPinned allocates pinned host memory with cuMemHostAlloc (portable|devicemap) and returns it together with the
// device-visible address. Memory is released by FreePinned or, at the latest, by Driver.Close.
func (d *Driver) AllocPinned(size int64) ([]byte, backend.DevicePtr, error) {
	const cuMemHostAllocPortable, cuMemHostAllocDeviceMap = 1, 2
	if size <= 0 {
		return nil, nil, fmt.Errorf("AllocPinned: size %d", size)
	}
	if CuMemHostAlloc == nil || CuMemFreeHost == nil {
		return nil, nil, fmt.Errorf("cuMemHostAlloc: %w", errNoExtra)
	}
	defer d.ensureCurrent()()
	var p unsafe.Pointer
	if res := CuMemHostAlloc(&p, uintptr(size), cuMemHostAllocPortable|cuMemHostAllocDeviceMap); res != 0 || p == nil {
		return nil, nil, fmt.Errorf("cuMemHostAlloc(%d MB) failed: code %d", size>>20, res)
	}
	var va uintptr
	if CuMemHostGetDevicePointer != nil {
		CuMemHostGetDevicePointer(&va, p, 0)
	}
	if va == 0 {
		va = uintptr(p)
	}
	d.modMu.Lock()
	if d.hostAllocs == nil {
		d.hostAllocs = map[unsafe.Pointer]uintptr{}
	}
	d.hostAllocs[p] = uintptr(size)
	d.modMu.Unlock()
	hostPinned.Add(size)
	return unsafe.Slice((*byte)(p), size), CudaDevicePtr{addr: va, size: size}, nil // #nosec G103 -- the driver allocated size bytes at p
}

// FreePinned releases a range from AllocPinned. Idempotent for a range already freed.
func (d *Driver) FreePinned(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	p := unsafe.Pointer(&b[0]) // #nosec G103 -- the address of host memory for a call that takes one
	d.modMu.Lock()
	size, ok := d.hostAllocs[p]
	delete(d.hostAllocs, p)
	d.modMu.Unlock()
	if !ok {
		return nil
	}
	defer d.ensureCurrent()()
	if res := CuMemFreeHost(p); res != 0 {
		return fmt.Errorf("cuMemFreeHost failed: code %d", res)
	}
	hostPinned.Add(-intconv.To[int64](size))
	return nil
}

func (d *Driver) freeAllPinnedAllocs() {
	d.modMu.Lock()
	m := d.hostAllocs
	d.hostAllocs = nil
	d.modMu.Unlock()
	if CuMemFreeHost == nil {
		return
	}
	for p, size := range m {
		if CuMemFreeHost(p) == 0 {
			hostPinned.Add(-intconv.To[int64](size))
		}
	}
}
