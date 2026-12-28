package backend

// AsyncCopier is an optional driver capability for overlapping host-to-device
// weight streaming with compute on a discrete GPU: pinned host memory (real
// DMA instead of a staged pageable copy), events to order a copy stream against
// the compute stream, and a per-stream wait. Detected by type assertion; drivers
// with unified memory (Metal) never need it.
type AsyncCopier interface {
	// PinHost registers b for DMA. Idempotent; the memory must stay alive
	// until the driver is closed (which unregisters it).
	PinHost(b []byte) error
	NewEvent() (uintptr, error)
	DestroyEvent(ev uintptr)
	// RecordEvent captures the work queued so far on s.
	RecordEvent(ev uintptr, s Stream) error
	// StreamWaitEvent makes later work on s wait for ev (device-side; the host does not block).
	StreamWaitEvent(s Stream, ev uintptr) error
	// EventSynchronize blocks the host until ev has completed.
	EventSynchronize(ev uintptr) error
	// SynchronizeStream blocks the host until s has drained (not the whole device).
	SynchronizeStream(s Stream) error
	// EventElapsedMs returns the GPU time between two completed events.
	EventElapsedMs(start, stop uintptr) (float32, error)
}

// MemoryInfoer is an optional driver capability reporting device memory, so a
// model runner can size its weight residency to what is actually free instead of
// letting the OS silently page the overflow into system memory.
type MemoryInfoer interface {
	FreeMemory() (free, total int64)
}

// AllocatedMemoryReporter is an optional driver capability reporting the device memory in use, the quantity a leak
// check measures: memory a closed driver left behind stays in it. Metal reports what this process holds; the CUDA and
// ROCm runtimes have no per-process figure, so there it is the whole device's use (total minus free).
type AllocatedMemoryReporter interface {
	AllocatedMemory() int64
}

// PinnedAllocator is an optional driver capability: host memory that the driver itself allocated (hipHostMalloc), so
// it can be returned to the OS exactly (unlike a Go slice registered with PinHost, which the Windows HIP runtime may
// refuse to unregister). The returned device pointer is the address a GPU kernel uses to read the range in place.
type PinnedAllocator interface {
	// AllocPinned returns size bytes of pinned, GPU-visible host memory and its device address.
	AllocPinned(size int64) (host []byte, dev DevicePtr, err error)
	// FreePinned releases a range returned by AllocPinned. Idempotent for a range already freed.
	FreePinned(host []byte) error
	// PinnedBytes is how much AllocPinned memory the process holds, that of other drivers included: the runtime limits the process, not the driver.
	PinnedBytes() int64
}

// HostMapper is an optional driver capability: it makes a page-aligned range of host memory that the caller owns (a
// shared file mapping) addressable by kernels in place, so writes through the returned pointer land in that memory.
// Unlike PinHost the range is given back before the driver closes, so the caller can unmap the memory again.
type HostMapper interface {
	// MapHost returns the device address kernels use to read and write host in place.
	MapHost(host []byte) (DevicePtr, error)
	// UnmapHost releases a pointer returned by MapHost; the host memory stays the caller's.
	UnmapHost(dev DevicePtr) error
}

// AllocHostBuffer returns n bytes of host memory suitable as a DMA staging buffer, and a function that releases it.
// Drivers with a PinnedAllocator hand out driver-owned pinned memory (returned to the runtime by free); otherwise the
// buffer is a Go slice registered with PinHost when the driver is an AsyncCopier (kept alive until the driver is
// closed), or plain pageable memory. pinned reports whether the buffer is registered for DMA.
func AllocHostBuffer(d GPUDriver, n int64) (buf []byte, free func(), pinned bool) {
	if pa, ok := d.(PinnedAllocator); ok {
		if b, _, err := pa.AllocPinned(n); err == nil {
			return b, func() { _ = pa.FreePinned(b) }, true
		}
	}
	buf = make([]byte, n)
	if ac, ok := d.(AsyncCopier); ok && ac.PinHost(buf) == nil {
		pinned = true
	}
	return buf, func() {}, pinned
}
