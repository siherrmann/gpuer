package field

import (
	"context"
	"errors"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

var errBoom = errors.New("boom")

// fakePtr is a device pointer of fakeDevice: an id into its memory map.
type fakePtr struct {
	id   uintptr
	size int64
}

func (p fakePtr) Uintptr() uintptr { return p.id }
func (p fakePtr) Size() int64      { return p.size }
func (p fakePtr) Offset(offset, size int64) backend.DevicePtr {
	return fakePtr{p.id + uintptr(offset), size}
}
func (p fakePtr) RawPointer() uintptr { return p.id }

// fakeDevice keeps device memory as host bytes.
type fakeDevice struct {
	mem       map[uintptr][]byte
	next      uintptr
	allocs    int
	failAlloc int // the allocation (1-based) that fails; 0 never
	syncs     int
}

func newFakeDevice() *fakeDevice { return &fakeDevice{mem: map[uintptr][]byte{}, next: 1 << 20} }

func (d *fakeDevice) Name() string { return "rocm" }

func (d *fakeDevice) Alloc(size int64) (backend.DevicePtr, error) {
	d.allocs++
	if d.allocs == d.failAlloc {
		return nil, errBoom
	}
	p := fakePtr{d.next, size}
	d.mem[p.id] = make([]byte, size)
	d.next += uintptr(size) + 4096
	return p, nil
}

func (d *fakeDevice) Free(ptr backend.DevicePtr) error {
	if _, ok := d.mem[ptr.Uintptr()]; !ok {
		return errBoom
	}
	delete(d.mem, ptr.Uintptr())
	return nil
}

func (d *fakeDevice) MemcpyH2D(dst backend.DevicePtr, src []byte) error {
	m, ok := d.mem[dst.Uintptr()]
	if !ok || len(src) > len(m) {
		return errBoom
	}
	copy(m, src)
	return nil
}

func (d *fakeDevice) MemcpyD2H(dst []byte, src backend.DevicePtr) error {
	m, ok := d.mem[src.Uintptr()]
	if !ok || len(dst) > len(m) {
		return errBoom
	}
	copy(dst, m)
	return nil
}

func (d *fakeDevice) SynchronizeDevice() error {
	d.syncs++
	return nil
}

// floats reads n floats of p.
func (d *fakeDevice) floats(p backend.DevicePtr, n int) []float32 {
	out := make([]float32, n)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), n*4), d.mem[p.Uintptr()])
	return out
}

// setFloats writes v to the start of p.
func (d *fakeDevice) setFloats(p backend.DevicePtr, v []float32) {
	copy(d.mem[p.Uintptr()], unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
}

// fakeCall is one recorded dispatch.
type fakeCall struct {
	kernel string
	grid   [3]uint32
	block  [3]uint32
	bufs   []backend.DevicePtr
	args   []any
}

// fakeDispatcher records every dispatch and fails the one of kernel failOn.
type fakeDispatcher struct {
	calls  []fakeCall
	failOn string
}

func (d *fakeDispatcher) DispatchKernel(_ backend.DriverContext, kernelName string, grid, threadgroup [3]uint32, buffers []backend.DevicePtr, args []any, _ ...int) error {
	if kernelName == d.failOn {
		return errBoom
	}
	d.calls = append(d.calls, fakeCall{kernelName, grid, threadgroup, buffers, args})
	return nil
}

// kernels are the kernel names of the recorded calls.
func (d *fakeDispatcher) kernels() []string {
	out := make([]string, len(d.calls))
	for i, c := range d.calls {
		out[i] = c.kernel
	}
	return out
}

// only are the names of kernels that are in keep, in order.
func only(names []string, keep ...string) []string {
	set := map[string]bool{}
	for _, k := range keep {
		set[k] = true
	}
	var out []string
	for _, n := range names {
		if set[n] {
			out = append(out, n)
		}
	}
	return out
}

// testConfig is a tiny valid field.
func testConfig() Config {
	return Config{
		Levels: 2, Features: 4, Log2Table: 4, BaseRes: 2, MaxRes: 4, Hidden: 8,
		Rays: 3, Samples: 2, Steps: 8, LR: 1e-2, GridLR: 1e-2, AlphaWeight: 0.1,
		Box: Box{Lo: [3]float32{-1, -1, -1}, Size: 2}, Grid: 2, Occupancy: []float32{1, 1, 1, 1, 1, 1, 1, 1}, Seed: 7,
	}
}

// newTestField builds a field of testConfig on a fresh fake device and dispatcher, with the dispatches of New dropped.
func newTestField(t *testing.T) (*Field, *fakeDevice, *fakeDispatcher) {
	t.Helper()
	dev, disp := newFakeDevice(), &fakeDispatcher{}
	f, err := New(context.Background(), dev, disp, testConfig())
	require.NoError(t, err)
	disp.calls = nil
	return f, dev, disp
}

// testBatch is a batch of n rays with the given values everywhere.
func testBatch(n int) Batch {
	return Batch{RayO: make([]float32, n*3), RayD: make([]float32, n*3), Target: make([]float32, n*4), Bg: make([]float32, n*3)}
}
