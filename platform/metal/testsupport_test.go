//go:build metal || darwin

package metal

import (
	"runtime"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// requireDarwin skips the calling test unless Metal is available (macOS only).
func requireDarwin(t *testing.T) {
	t.Helper()
	if runtime.GOOS != "darwin" {
		t.Skip("Metal is only supported on macOS/darwin")
	}
}

// requireNonDarwin skips the calling test on macOS: it checks the path of a host without the Metal framework,
// which a darwin host does not have.
func requireNonDarwin(t *testing.T) {
	t.Helper()
	if runtime.GOOS == "darwin" {
		t.Skip("needs a host without the Metal framework (non-darwin)")
	}
}

// swapForTest sets *p to v for the rest of the test and restores the old value after it, so a case can check the
// behaviour before a package-level symbol or selector is resolved however far earlier tests resolved it.
func swapForTest[T any](t *testing.T, p *T, v T) {
	t.Helper()
	old := *p
	*p = v
	t.Cleanup(func() { *p = old })
}

// requireSymbols loads the Objective-C/Metal symbols or skips the test.
func requireSymbols(t *testing.T) {
	t.Helper()
	requireDarwin(t)
	if err := LoadMetalSymbols(); err != nil {
		t.Skipf("Metal symbols unavailable: %v", err)
	}
}

// newTestDriver returns an initialised Driver that is closed when the test ends.
func newTestDriver(t *testing.T) *Driver {
	t.Helper()
	requireDarwin(t)
	d := NewDriver()
	require.NoError(t, d.Init())
	t.Cleanup(func() { _ = d.Close() })
	return d
}

// newTestStream creates a stream that is destroyed when the test ends.
func newTestStream(t *testing.T, d *Driver) backend.Stream {
	t.Helper()
	s, err := d.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.DestroyStream(s) })
	return s
}

// icbFixture is a one-command ICB whose kernel writes 7 into the first int32 of Out.
type icbFixture struct {
	ICB backend.PlannedCommandBuffer
	Cmd backend.PlannedComputeCommand
	Out backend.DevicePtr
	PSO uintptr
}

const icbWriteSevenMSL = `
#include <metal_stdlib>
using namespace metal;
kernel void icb_write_seven(device int* out [[buffer(0)]]) { out[0] = 7; }
`

// icbDynamicScratchMSL sums the lane indices through a [[threadgroup(0)]] scratch the dispatch sizes, so it only
// reaches lanes*(lanes-1)/2 when the replayed command really carries that threadgroup memory.
const icbDynamicScratchMSL = `
#include <metal_stdlib>
using namespace metal;
kernel void icb_dynamic_scratch(device int* out [[buffer(0)]], threadgroup int* scratch [[threadgroup(0)]],
                                uint lid [[thread_position_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
    scratch[lid] = int(lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        int sum = 0;
        for (uint i = 0; i < n; i++) { sum += scratch[i]; }
        out[0] = sum;
    }
}
`

// newICBFixture compiles the kernel and records a single dispatch into an ICB.
func newICBFixture(t *testing.T, d *Driver) icbFixture {
	t.Helper()
	ml := NewMSLKernelLoader()
	require.NoError(t, ml.Init())
	lib, err := ml.CompileLibrary(d.device, icbWriteSevenMSL)
	require.NoError(t, err)
	pso, err := ml.CreatePipelineState(d.device, lib, "icb_write_seven")
	require.NoError(t, err)
	icb, err := d.NewPlannedCommandBuffer(1)
	if err != nil {
		t.Skipf("indirect command buffers unsupported: %v", err)
	}
	t.Cleanup(func() {
		if m, ok := icb.(MetalIndirectCommandBuffer); ok {
			m.Release()
		}
	})
	out, err := d.Alloc(16)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(out) })

	cmd := icb.CommandAtIndex(0)
	cmd.SetComputePipelineState(MetalFunction{handle: pso, maxThreads: 1})
	cmd.SetKernelBuffer(out, 0, 0)
	cmd.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1})
	return icbFixture{ICB: icb, Cmd: cmd, Out: out, PSO: pso}
}

// readInt32 reads the first int32 of a device buffer.
func readInt32(t *testing.T, d *Driver, p backend.DevicePtr) int32 {
	t.Helper()
	b := make([]byte, 4)
	require.NoError(t, d.MemcpyD2H(b, p))
	return int32(b[0]) | int32(b[1])<<8 | int32(b[2])<<16 | int32(b[3])<<24
}

// fakeDevicePtr is a DevicePtr that is not a MetalDevicePtr.
type fakeDevicePtr struct{ addr uintptr }

func (f fakeDevicePtr) Uintptr() uintptr { return f.addr }
func (f fakeDevicePtr) Size() int64      { return 4096 }
func (f fakeDevicePtr) Offset(offset int64, size int64) backend.DevicePtr {
	return f
}
func (f fakeDevicePtr) RawPointer() uintptr { return f.addr }

// fakeStream is a Stream that is not a registered MetalStream.
type fakeStream struct{ handle uintptr }

func (f fakeStream) Handle() uintptr { return f.handle }

// fakeModule is a Module that is not a MetalModule.
type fakeModule struct{}

func (fakeModule) Handle() uintptr { return 1 }

// fakeKernels is a kernelLookup returning a fixed handle.
type fakeKernels struct{ handle uintptr }

func (f fakeKernels) GetKernel(name string) uintptr { return f.handle }

// isolateStreams swaps in an empty global stream registry for the test.
func isolateStreams(t *testing.T) {
	t.Helper()
	activeStreamsMu.Lock()
	saved := activeStreams
	activeStreams = nil
	activeStreamsMu.Unlock()
	t.Cleanup(func() {
		activeStreamsMu.Lock()
		activeStreams = saved
		activeStreamsMu.Unlock()
	})
}

// hostPtr wraps host memory as a MetalDevicePtr whose CPU address is known, so Metal is never touched.
func hostPtr(b []byte) MetalDevicePtr {
	return MetalDevicePtr{buffer: 1, size: int64(len(b)), cpuAddr: unsafe.Pointer(&b[0])}
}

// commitAndWait commits a raw command buffer, waits for it and releases it.
func commitAndWait(buf uintptr) {
	send0(buf, selCommit)
	send0(buf, selWaitUntilCompleted)
	send0(buf, SelRelease)
}

// kernelSet is a kernelLookup that knows exactly the listed kernels.
type kernelSet map[string]bool

func (k kernelSet) GetKernel(name string) uintptr {
	if k[name] {
		return 1
	}
	return 0
}

func kernelsNamed(names ...string) kernelSet {
	k := kernelSet{}
	for _, n := range names {
		k[n] = true
	}
	return k
}

// isolateResident swaps in an empty resident-buffer registry for the test.
func isolateResident(t *testing.T) {
	t.Helper()
	residentMu.Lock()
	saved := residentSet
	residentSet = map[uintptr]struct{}{}
	residentMu.Unlock()
	t.Cleanup(func() {
		residentMu.Lock()
		residentSet = saved
		residentMu.Unlock()
	})
}
