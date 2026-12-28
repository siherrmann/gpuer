package rocm

import (
	"fmt"
	"sync/atomic"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

var _ backend.AsyncCopier = (*Driver)(nil)

func (d *Driver) PinHost(b []byte) error {
	const hipHostRegisterPortable = 1
	const hipHostRegisterReadOnly = 8
	if len(b) == 0 {
		return nil
	}
	if HipHostRegister == nil {
		return fmt.Errorf("hipHostRegister unavailable")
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
	res := HipHostRegister(p, uintptr(len(b)), hipHostRegisterPortable)
	if res != 0 {
		res = HipHostRegister(p, uintptr(len(b)), hipHostRegisterPortable|hipHostRegisterReadOnly)
	}
	if res != 0 {
		return fmt.Errorf("hipHostRegister(%d MB) failed: code %d", len(b)>>20, res)
	}
	var va uintptr
	if HipHostGetDevicePointer != nil {
		HipHostGetDevicePointer(&va, p, 0)
	}
	d.pinned[p] = va
	return nil
}

// hipHostUnregisterVALimit: the Windows HIP runtime looks a registered range up by
// its GPU virtual address truncated to 32 bits when unregistering it, so any range
// mapped at or above 4 GiB aborts the process ("Memobj map does not have ptr").
// With enough streamed layers pinned (~4 GB) later registrations land there.

// leakedPins keeps the host memory of ranges that cannot be unregistered alive for
// the life of the process, so Go never reuses pages the driver still has locked.
var leakedPins []unsafe.Pointer

func (d *Driver) unpinAll() {
	const hipHostUnregisterVALimit = uintptr(1) << 32
	d.modMu.Lock()
	pinned := d.pinned
	d.pinned = nil
	d.modMu.Unlock()
	if HipHostUnregister == nil {
		return
	}
	for p, va := range pinned {
		if va >= hipHostUnregisterVALimit {
			leakedPins = append(leakedPins, p)
			continue
		}
		HipHostUnregister(p)
	}
}

func (d *Driver) NewEvent() (uintptr, error) {
	defer d.ensureCurrent()()
	var ev uintptr
	if res := HipEventCreate(&ev); res != 0 {
		return 0, fmt.Errorf("hipEventCreate failed: code %d", res)
	}
	return ev, nil
}

func (d *Driver) DestroyEvent(ev uintptr) {
	if ev != 0 {
		defer d.ensureCurrent()()
		HipEventDestroy(ev)
	}
}

func streamHandle(s backend.Stream) uintptr {
	if s == nil {
		return 0
	}
	return s.Handle()
}

func (d *Driver) RecordEvent(ev uintptr, s backend.Stream) error {
	defer d.ensureCurrent()()
	if res := HipEventRecord(ev, streamHandle(s)); res != 0 {
		return fmt.Errorf("hipEventRecord failed: code %d", res)
	}
	return nil
}

func (d *Driver) StreamWaitEvent(s backend.Stream, ev uintptr) error {
	defer d.ensureCurrent()()
	if res := HipStreamWaitEvent(streamHandle(s), ev, 0); res != 0 {
		return fmt.Errorf("hipStreamWaitEvent failed: code %d", res)
	}
	return nil
}

func (d *Driver) EventSynchronize(ev uintptr) error {
	defer d.ensureCurrent()()
	if res := HipEventSynchronize(ev); res != 0 {
		return fmt.Errorf("hipEventSynchronize failed: code %d", res)
	}
	return nil
}

func (d *Driver) SynchronizeStream(s backend.Stream) error {
	defer d.ensureCurrent()()
	if res := HipStreamSynchronize(streamHandle(s)); res != 0 {
		return fmt.Errorf("hipStreamSynchronize failed: code %d", res)
	}
	return nil
}

var (
	_ backend.MemoryInfoer            = (*Driver)(nil)
	_ backend.AllocatedMemoryReporter = (*Driver)(nil)
)

// FreeMemory returns the device's free and total memory in bytes via hipMemGetInfo, less what other processes hold (the
// runtime counts their memory as free on Windows; asked once), or (0, 0) if the symbol is unavailable or the call fails.
func (d *Driver) FreeMemory() (free, total int64) {
	if HipMemGetInfo == nil {
		return 0, 0
	}
	defer d.ensureCurrent()()
	var f, t uintptr
	if res := HipMemGetInfo(&f, &t); res != 0 {
		return 0, 0
	}
	d.othersOnce.Do(func() { d.others = backend.VideoMemoryOfOthers(intconv.To[int64](t)) })
	return max(0, int64(f)-d.others), int64(t)
}

// AllocatedMemory reports the device memory in use, total minus free from hipMemGetInfo: device-wide, the runtime has no
// per-process figure (0 when unavailable).
func (d *Driver) AllocatedMemory() int64 {
	free, total := d.FreeMemory()
	return total - free
}

func (d *Driver) EventElapsedMs(start, stop uintptr) (float32, error) {
	defer d.ensureCurrent()()
	var ms float32
	if res := HipEventElapsedTime(&ms, start, stop); res != 0 {
		return 0, fmt.Errorf("hipEventElapsedTime failed: code %d", res)
	}
	return ms, nil
}

// HostDevicePtr returns the device-visible pointer of a host range previously
// registered with PinHost (hipHostGetDevicePointer), so kernels can read it
// over PCIe without a copy (zero-copy expert weights). ok is false when b was
// never pinned or the runtime reported no device address.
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
	return RocmDevicePtr{addr: va, size: int64(len(b))}, true
}

var _ backend.HostMapper = (*Driver)(nil)

// MapHost registers host as mapped (hipHostRegister portable|mapped) and returns the device address kernels use to
// read and write it in place over the bus. The range stays registered until UnmapHost.
func (d *Driver) MapHost(host []byte) (backend.DevicePtr, error) {
	const hipHostRegisterPortable, hipHostRegisterMapped = 1, 2
	if len(host) == 0 {
		return nil, fmt.Errorf("MapHost: empty host range")
	}
	if HipHostRegister == nil || HipHostUnregister == nil || HipHostGetDevicePointer == nil {
		return nil, fmt.Errorf("MapHost: hipHostRegister unavailable")
	}
	defer d.ensureCurrent()()
	p := unsafe.Pointer(&host[0]) // #nosec G103 -- the address of host memory for a call that takes one
	if res := HipHostRegister(p, uintptr(len(host)), hipHostRegisterPortable|hipHostRegisterMapped); res != 0 {
		return nil, fmt.Errorf("MapHost: hipHostRegister(%d MB) failed: code %d", len(host)>>20, res)
	}
	var va uintptr
	if res := HipHostGetDevicePointer(&va, p, 0); res != 0 || va == 0 {
		HipHostUnregister(p)
		return nil, fmt.Errorf("MapHost: hipHostGetDevicePointer failed: code %d", res)
	}
	d.modMu.Lock()
	if d.mappedHost == nil {
		d.mappedHost = map[uintptr]unsafe.Pointer{}
	}
	d.mappedHost[va] = p
	d.modMu.Unlock()
	return RocmDevicePtr{addr: va, size: int64(len(host))}, nil
}

// UnmapHost unregisters a range from MapHost. Unknown pointers are an error, so a device allocation is never
// mistaken for a mapped host range.
func (d *Driver) UnmapHost(dev backend.DevicePtr) error {
	if dev == nil {
		return nil
	}
	d.modMu.Lock()
	p, ok := d.mappedHost[dev.Uintptr()]
	delete(d.mappedHost, dev.Uintptr())
	d.modMu.Unlock()
	if !ok {
		return fmt.Errorf("UnmapHost: %#x was not mapped by MapHost", dev.Uintptr())
	}
	defer d.ensureCurrent()()
	if res := HipHostUnregister(p); res != 0 {
		return fmt.Errorf("UnmapHost: hipHostUnregister failed: code %d", res)
	}
	return nil
}

var _ backend.PinnedAllocator = (*Driver)(nil)

// hostPinned counts the bytes of all AllocPinned ranges of the process.
var hostPinned atomic.Int64

// PinnedBytes is how much AllocPinned memory the process holds.
func (d *Driver) PinnedBytes() int64 { return hostPinned.Load() }

// AllocPinned allocates pinned host memory with hipHostMalloc (portable|mapped) and returns it together with the
// device-visible address. Memory is released by FreePinned or, at the latest, by Driver.Close.
func (d *Driver) AllocPinned(size int64) ([]byte, backend.DevicePtr, error) {
	const hipHostMallocPortable, hipHostMallocMapped = 1, 2
	if size <= 0 {
		return nil, nil, fmt.Errorf("AllocPinned: size %d", size)
	}
	if HipHostMalloc == nil || HipHostFree == nil {
		return nil, nil, fmt.Errorf("hipHostMalloc unavailable")
	}
	defer d.ensureCurrent()()
	var p unsafe.Pointer
	if res := HipHostMalloc(&p, uintptr(size), hipHostMallocPortable|hipHostMallocMapped); res != 0 || p == nil {
		return nil, nil, fmt.Errorf("hipHostMalloc(%d MB) failed: code %d", size>>20, res)
	}
	var va uintptr
	if HipHostGetDevicePointer != nil {
		HipHostGetDevicePointer(&va, p, 0)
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
	return unsafe.Slice((*byte)(p), size), RocmDevicePtr{addr: va, size: size}, nil // #nosec G103 -- the driver allocated size bytes at p
}

// FreePinned releases a range from AllocPinned.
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
	if res := HipHostFree(p); res != 0 {
		return fmt.Errorf("hipHostFree failed: code %d", res)
	}
	hostPinned.Add(-intconv.To[int64](size))
	return nil
}

func (d *Driver) freeAllPinnedAllocs() {
	d.modMu.Lock()
	m := d.hostAllocs
	d.hostAllocs = nil
	d.modMu.Unlock()
	for p, size := range m {
		if HipHostFree(p) == 0 {
			hostPinned.Add(-intconv.To[int64](size))
		}
	}
}

func (d *Driver) streamMade(h uintptr) {
	d.modMu.Lock()
	if d.streams == nil {
		d.streams = map[uintptr]struct{}{}
	}
	d.streams[h] = struct{}{}
	d.modMu.Unlock()
}

// streamKilled forgets h and reports whether it was a live stream created by this driver.
func (d *Driver) streamKilled(h uintptr) bool {
	d.modMu.Lock()
	_, ok := d.streams[h]
	delete(d.streams, h)
	d.modMu.Unlock()
	return ok
}

// destroyLiveStreams destroys every stream the owner forgot (a HIP stream owns a hardware queue, ~13 MB of VRAM/host
// memory on Windows, that is otherwise only returned at process exit).
func (d *Driver) destroyLiveStreams() {
	d.modMu.Lock()
	live := d.streams
	d.streams = nil
	d.modMu.Unlock()
	if HipStreamDestroy == nil {
		return
	}
	for h := range live {
		HipStreamDestroy(h)
	}
}
