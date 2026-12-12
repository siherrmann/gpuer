package kvcache

import (
	"errors"
	"sync"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// mb converts mebibytes to bytes.
func mb(n int64) int64 { return n << 20 }

// newCPUDriver returns an initialised CPU reference driver (no AllocNoCopy,
// like every discrete GPU driver).
func newCPUDriver(t *testing.T) *cpu.Driver {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	t.Cleanup(func() { _ = d.Close() })
	return d
}

// fakeDevicePtr is a minimal backend.DevicePtr for testing the mmap/file
// staging logic in isolation from any real GPU driver: it just remembers the
// host address AllocNoCopy was given.
type fakeDevicePtr struct {
	addr uintptr
	size int64
}

func (p *fakeDevicePtr) Uintptr() uintptr    { return p.addr }
func (p *fakeDevicePtr) Size() int64         { return p.size }
func (p *fakeDevicePtr) RawPointer() uintptr { return p.addr }
func (p *fakeDevicePtr) Offset(offset, size int64) backend.DevicePtr {
	return &fakeDevicePtr{addr: p.addr + uintptr(offset), size: size}
}

// noCopyMockDriver adds the AllocNoCopy capability to the CPU driver. Only the
// real Metal driver implements it in production, so the zero-copy paths of
// ColdStore are otherwise only reachable with Apple hardware. It records the host
// pointers it was given (by AllocNoCopy or MapHost) and the buffers that were
// freed or unmapped.
type noCopyMockDriver struct {
	*cpu.Driver
	mu     sync.Mutex
	allocs []unsafe.Pointer
	freed  []backend.DevicePtr
}

func (d *noCopyMockDriver) AllocNoCopy(host unsafe.Pointer, size int64) (backend.DevicePtr, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.allocs = append(d.allocs, host)
	return &fakeDevicePtr{addr: uintptr(host), size: size}, nil
}

func (d *noCopyMockDriver) Free(ptr backend.DevicePtr) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.freed = append(d.freed, ptr)
	return nil
}

// MapHost records the range like AllocNoCopy, so KVFileBacking is checked
// against the same bookkeeping.
func (d *noCopyMockDriver) MapHost(host []byte) (backend.DevicePtr, error) {
	return d.AllocNoCopy(unsafe.Pointer(&host[0]), int64(len(host)))
}

// UnmapHost records the pointer like Free.
func (d *noCopyMockDriver) UnmapHost(dev backend.DevicePtr) error { return d.Free(dev) }

func newNoCopyMockDriver(t *testing.T) *noCopyMockDriver {
	t.Helper()
	return &noCopyMockDriver{Driver: newCPUDriver(t)}
}

// noCopyFailDriver makes AllocNoCopy and MapHost always fail, so the
// cleanup on the wrap failure path (unmap, close, remove) gets exercised.
type noCopyFailDriver struct{ *noCopyMockDriver }

func (d *noCopyFailDriver) AllocNoCopy(host unsafe.Pointer, size int64) (backend.DevicePtr, error) {
	return nil, errors.New("alloc no copy failed")
}

func (d *noCopyFailDriver) MapHost(host []byte) (backend.DevicePtr, error) {
	return nil, errors.New("map host failed")
}
