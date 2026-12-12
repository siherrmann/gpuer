package rocm

import (
	"encoding/binary"
	"fmt"
	"sync"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// keep registers a cleanup that restores *p to its current value.
func keep[T any](t *testing.T, p *T) {
	t.Helper()
	old := *p
	t.Cleanup(func() { *p = old })
}

// saveGlobals snapshots every HIP binding and the loader/profile state and restores them on cleanup.
func saveGlobals(t *testing.T) {
	t.Helper()
	keep(t, &HipInit)
	keep(t, &HipGetDeviceCount)
	keep(t, &HipDeviceGet)
	keep(t, &HipSetDevice)
	keep(t, &HipCtxCreate)
	keep(t, &HipCtxDestroy)
	keep(t, &HipMalloc)
	keep(t, &HipFree)
	keep(t, &HipMemcpyH2D)
	keep(t, &HipMemcpyD2H)
	keep(t, &HipMemcpyDtoD)
	keep(t, &HipMemcpyH2DAsync)
	keep(t, &HipMemcpyD2HAsync)
	keep(t, &HipMemcpyDtoDAsync)
	keep(t, &HipStreamCreate)
	keep(t, &HipStreamCreateWithPriority)
	keep(t, &HipDeviceGetStreamPriorityRange)
	keep(t, &HipStreamDestroy)
	keep(t, &HipStreamSynchronize)
	keep(t, &HipEventCreate)
	keep(t, &HipEventRecord)
	keep(t, &HipEventElapsedTime)
	keep(t, &HipEventDestroy)
	keep(t, &HipEventSynchronize)
	keep(t, &HipMemGetInfo)
	keep(t, &HipStreamWaitEvent)
	keep(t, &HipHostRegister)
	keep(t, &HipHostUnregister)
	keep(t, &HipHostMalloc)
	keep(t, &HipHostFree)
	keep(t, &HipHostGetDevicePointer)
	keep(t, &HipDeviceSynchronize)
	keep(t, &HipModuleLoadData)
	keep(t, &HipModuleUnload)
	keep(t, &HipModuleLoad)
	keep(t, &HipDriverGetVersion)
	keep(t, &HipGetLastError)
	keep(t, &HipModuleGetFunction)
	keep(t, &HipModuleLaunchKernel)
	keep(t, &HipDeviceGetAttribute)
	keep(t, &HipStreamBeginCapture)
	keep(t, &HipStreamEndCapture)
	keep(t, &HipGraphInstantiate)
	keep(t, &HipGraphLaunch)
	keep(t, &HipGraphDestroy)
	keep(t, &HipGraphExecDestroy)
	keep(t, &HipStreamGetCaptureInfo)
	keep(t, &HipGraphGetNodes)
	keep(t, &HipblasCreate)
	keep(t, &HipblasDestroy)
	keep(t, &HipblasSetStream)
	keep(t, &HipblasSgemm)
	keep(t, &LoadErr)
	keep(t, &HipLoaded)
	keep(t, &libHip)
	keep(t, &mockGOOS)
	keep(t, &leakedPins)
	t.Cleanup(func() {
		LoadOnce = sync.Once{}
	})
}

// markLoaded makes LoadSymbols succeed without touching any library.
func markLoaded() {
	LoadOnce = sync.Once{}
	LoadOnce.Do(func() {})
	LoadErr = nil
	HipLoaded = true
}

// otherFunction is a backend.Function that is not a RocmFunction.
type otherFunction struct{}

func (otherFunction) Handle() uintptr { return 1 }

// launchRecord is one HipModuleLaunchKernel call seen by fakeHip.
type launchRecord struct {
	fn         uintptr
	grid       [3]int
	block      [3]int
	shared     int
	stream     uintptr
	args       []unsafe.Pointer
	argsIsNull bool
}

// fakeHip is an in-memory HIP runtime with a call log and per-function failure injection.
type fakeHip struct {
	mu       sync.Mutex
	calls    []string
	fail     map[string]int // function name -> non-zero result code
	failOnce map[string]int // like fail, but cleared after the first hit
	nextAddr uintptr
	mem      map[uintptr][]byte
	nextH    uintptr
	cus      []int32 // multiprocessor count per device ordinal
	major    int32
	argCount int
	launches []launchRecord
	devices  []int32 // HipSetDevice history
	eventMs  float32
	flags    []uint32 // HipHostRegister flag history
	hostVA   uintptr
	hostMem  [][]byte  // HipHostMalloc backing store
	execs    []uintptr // destroyed graph execs
	graphs   []uintptr // destroyed graphs
	launched []uintptr // HipGraphLaunch history
}

func newFakeHip() *fakeHip {
	return &fakeHip{
		fail:     map[string]int{},
		failOnce: map[string]int{},
		nextAddr: 0x10000,
		mem:      map[uintptr][]byte{},
		nextH:    0x100,
		cus:      []int32{32},
		major:    12,
		eventMs:  2.5,
	}
}

// rc records a call and returns the injected result code for it.
func (f *fakeHip) rc(name string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, name)
	if c, ok := f.failOnce[name]; ok {
		delete(f.failOnce, name)
		return c
	}
	return f.fail[name]
}

func (f *fakeHip) count(name string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	n := 0
	for _, c := range f.calls {
		if c == name {
			n++
		}
	}
	return n
}

func (f *fakeHip) handle() uintptr {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.nextH++
	return f.nextH
}

// region returns the n bytes of fake device memory at addr, or nil.
func (f *fakeHip) region(addr uintptr, n uintptr) []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	for base, b := range f.mem {
		if addr >= base && addr+n <= base+uintptr(len(b)) {
			return b[addr-base : addr-base+n]
		}
	}
	return nil
}

// install binds every HIP function variable to the fake and marks the loader done (it calls saveGlobals).
func (f *fakeHip) install(t *testing.T) {
	t.Helper()
	saveGlobals(t)
	markLoaded()
	HipInit = func(flags uint32) int { return f.rc("HipInit") }
	HipGetDeviceCount = func(n *int32) int {
		*n = int32(len(f.cus))
		return f.rc("HipGetDeviceCount")
	}
	HipDeviceGet = func(dev *int32, ord int32) int {
		*dev = ord
		return f.rc("HipDeviceGet")
	}
	HipSetDevice = func(id int32) int {
		f.mu.Lock()
		f.devices = append(f.devices, id)
		f.mu.Unlock()
		return f.rc("HipSetDevice")
	}
	HipCtxCreate = func(ctx *uintptr, flags uint32, dev int32) int {
		*ctx = f.handle()
		return f.rc("HipCtxCreate")
	}
	HipCtxDestroy = func(ctx uintptr) int { return f.rc("HipCtxDestroy") }
	HipMalloc = func(p *uintptr, size uintptr) int {
		if r := f.rc("HipMalloc"); r != 0 {
			return r
		}
		f.mu.Lock()
		*p = f.nextAddr
		f.mem[f.nextAddr] = make([]byte, size)
		f.nextAddr += (size + 0xFFFF) &^ 0xFFFF
		f.nextAddr += 0x10000
		f.mu.Unlock()
		return 0
	}
	HipFree = func(p uintptr) int { return f.rc("HipFree") }
	HipMemcpyH2D = func(dst uintptr, src unsafe.Pointer, n uintptr) int {
		if r := f.rc("HipMemcpyH2D"); r != 0 {
			return r
		}
		copy(f.region(dst, n), unsafe.Slice((*byte)(src), n))
		return 0
	}
	HipMemcpyD2H = func(dst unsafe.Pointer, src uintptr, n uintptr) int {
		if r := f.rc("HipMemcpyD2H"); r != 0 {
			return r
		}
		copy(unsafe.Slice((*byte)(dst), n), f.region(src, n))
		return 0
	}
	HipMemcpyDtoD = func(dst, src, n uintptr) int {
		if r := f.rc("HipMemcpyDtoD"); r != 0 {
			return r
		}
		copy(f.region(dst, n), f.region(src, n))
		return 0
	}
	HipMemcpyH2DAsync = func(dst uintptr, src unsafe.Pointer, n uintptr, s uintptr) int {
		if r := f.rc("HipMemcpyH2DAsync"); r != 0 {
			return r
		}
		copy(f.region(dst, n), unsafe.Slice((*byte)(src), n))
		return 0
	}
	HipMemcpyD2HAsync = func(dst unsafe.Pointer, src uintptr, n uintptr, s uintptr) int {
		if r := f.rc("HipMemcpyD2HAsync"); r != 0 {
			return r
		}
		copy(unsafe.Slice((*byte)(dst), n), f.region(src, n))
		return 0
	}
	HipMemcpyDtoDAsync = func(dst, src, n, s uintptr) int {
		if r := f.rc("HipMemcpyDtoDAsync"); r != 0 {
			return r
		}
		copy(f.region(dst, n), f.region(src, n))
		return 0
	}
	HipStreamCreate = func(s *uintptr) int {
		*s = f.handle()
		return f.rc("HipStreamCreate")
	}
	HipStreamCreateWithPriority = nil
	HipDeviceGetStreamPriorityRange = nil
	HipStreamDestroy = func(s uintptr) int { return f.rc("HipStreamDestroy") }
	HipStreamSynchronize = func(s uintptr) int { return f.rc("HipStreamSynchronize") }
	HipEventCreate = func(ev *uintptr) int {
		*ev = f.handle()
		return f.rc("HipEventCreate")
	}
	HipEventRecord = func(ev, s uintptr) int { return f.rc("HipEventRecord") }
	HipEventElapsedTime = func(ms *float32, a, b uintptr) int {
		*ms = f.eventMs
		return f.rc("HipEventElapsedTime")
	}
	HipEventDestroy = func(ev uintptr) int { return f.rc("HipEventDestroy") }
	HipEventSynchronize = func(ev uintptr) int { return f.rc("HipEventSynchronize") }
	HipMemGetInfo = func(free, total *uintptr) int {
		*free, *total = 1000, 4000
		return f.rc("HipMemGetInfo")
	}
	HipStreamWaitEvent = func(s, ev uintptr, fl uint32) int { return f.rc("HipStreamWaitEvent") }
	HipHostRegister = func(p unsafe.Pointer, n uintptr, fl uint32) int {
		f.mu.Lock()
		f.flags = append(f.flags, fl)
		f.mu.Unlock()
		return f.rc("HipHostRegister")
	}
	HipHostUnregister = func(p unsafe.Pointer) int { return f.rc("HipHostUnregister") }
	HipHostMalloc = func(p *unsafe.Pointer, n uintptr, fl uint32) int {
		if r := f.rc("HipHostMalloc"); r != 0 {
			return r
		}
		b := make([]byte, n)
		f.mu.Lock()
		f.hostMem = append(f.hostMem, b)
		f.mu.Unlock()
		*p = unsafe.Pointer(&b[0])
		return 0
	}
	HipHostFree = func(p unsafe.Pointer) int { return f.rc("HipHostFree") }
	HipHostGetDevicePointer = func(dev *uintptr, host unsafe.Pointer, fl uint32) int {
		*dev = f.hostVA
		return f.rc("HipHostGetDevicePointer")
	}
	HipDeviceSynchronize = func() int { return f.rc("HipDeviceSynchronize") }
	HipModuleLoadData = func(mod *uintptr, image unsafe.Pointer) int {
		*mod = f.handle()
		return f.rc("HipModuleLoadData")
	}
	HipModuleUnload = func(mod uintptr) int { return f.rc("HipModuleUnload") }
	HipGetLastError = func() int { return f.rc("HipGetLastError") }
	HipModuleGetFunction = func(fn *uintptr, mod uintptr, name string) int {
		*fn = f.handle()
		return f.rc("HipModuleGetFunction")
	}
	HipModuleLaunchKernel = func(fn uintptr, gX, gY, gZ, bX, bY, bZ, shared int, s uintptr, args, extra unsafe.Pointer) int {
		rec := launchRecord{fn: fn, grid: [3]int{gX, gY, gZ}, block: [3]int{bX, bY, bZ}, shared: shared, stream: s, argsIsNull: args == nil}
		if args != nil && f.argCount > 0 {
			rec.args = append(rec.args, unsafe.Slice((*unsafe.Pointer)(args), f.argCount)...)
		}
		f.mu.Lock()
		f.launches = append(f.launches, rec)
		f.mu.Unlock()
		return f.rc("HipModuleLaunchKernel")
	}
	HipDeviceGetAttribute = func(pi *int32, attr int32, dev int32) int {
		switch attr {
		case HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
			if int(dev) < len(f.cus) {
				*pi = f.cus[dev]
			}
		case 23:
			*pi = f.major
		}
		return f.rc("HipDeviceGetAttribute")
	}
	HipStreamBeginCapture = func(s uintptr, mode int32) int { return f.rc("HipStreamBeginCapture") }
	HipStreamEndCapture = func(s uintptr, g *uintptr) int {
		*g = 0xA0
		return f.rc("HipStreamEndCapture")
	}
	HipGraphInstantiate = func(ge *uintptr, g uintptr, en *uintptr, lb *byte, bs uintptr) int {
		*ge = 0xB0
		return f.rc("HipGraphInstantiate")
	}
	HipGraphLaunch = func(ge, s uintptr) int {
		f.mu.Lock()
		f.launched = append(f.launched, ge)
		f.mu.Unlock()
		return f.rc("HipGraphLaunch")
	}
	HipGraphDestroy = func(g uintptr) int {
		f.mu.Lock()
		f.graphs = append(f.graphs, g)
		f.mu.Unlock()
		return f.rc("HipGraphDestroy")
	}
	HipGraphExecDestroy = func(ge uintptr) int {
		f.mu.Lock()
		f.execs = append(f.execs, ge)
		f.mu.Unlock()
		return f.rc("HipGraphExecDestroy")
	}
	HipStreamGetCaptureInfo = func(s uintptr, st *int32, id *uint64, g *uintptr, deps *uintptr, n *uintptr) int {
		*g = 0xA0
		return f.rc("HipStreamGetCaptureInfo")
	}
	HipGraphGetNodes = func(g uintptr, nodes *uintptr, n *uintptr) int {
		*n = 0
		return f.rc("HipGraphGetNodes")
	}
}

// newInstalledDriver returns an initialised Driver on a fresh fakeHip.
func newInstalledDriver(t *testing.T) (*Driver, *fakeHip) {
	t.Helper()
	f := newFakeHip()
	f.install(t)
	d := NewDriver()
	require.NoError(t, d.Init())
	return d, f
}

// recordSimpleCommand records one command on pcb at idx.
func recordSimpleCommand(t *testing.T, pcb *RocmPlannedCommandBuffer, idx int, fnHandle uintptr, bufs []uintptr) {
	t.Helper()
	cmd := pcb.CommandAtIndex(idx)
	cmd.SetComputePipelineState(RocmFunction{handle: fnHandle})
	for i, addr := range bufs {
		cmd.SetKernelBuffer(NewRocmDevicePtr(addr, 4), 0, i)
	}
	cmd.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1})
}

// buildTestBundle encodes a clang offload bundle: an empty host entry followed by entries.
func buildTestBundle(t *testing.T, entries ...struct {
	id      string
	payload []byte
}) []byte {
	t.Helper()
	all := append([]struct {
		id      string
		payload []byte
	}{{id: "host-x86_64-unknown-linux-gnu", payload: nil}}, entries...)

	headerSize := len(OFFLOAD_BUNDLE_MAGIC) + 8
	for _, e := range all {
		headerSize += 24 + len(e.id)
	}
	body := make([]byte, headerSize)
	pos := 0
	copy(body[pos:], OFFLOAD_BUNDLE_MAGIC)
	pos += len(OFFLOAD_BUNDLE_MAGIC)
	binary.LittleEndian.PutUint64(body[pos:], uint64(len(all)))
	pos += 8

	dataOff := headerSize
	var payloadBytes []byte
	for _, e := range all {
		binary.LittleEndian.PutUint64(body[pos:], uint64(dataOff))
		binary.LittleEndian.PutUint64(body[pos+8:], uint64(len(e.payload)))
		binary.LittleEndian.PutUint64(body[pos+16:], uint64(len(e.id)))
		pos += 24
		copy(body[pos:], e.id)
		pos += len(e.id)
		payloadBytes = append(payloadBytes, e.payload...)
		dataOff += len(e.payload)
	}
	return append(body, payloadBytes...)
}

// wmmaCases drives the four WMMA capability queries (all GEMMRowsPerBlock == 256).
func wmmaCases(t *testing.T, query func(d *Driver) bool) {
	t.Run("enabled on RDNA4", func(t *testing.T) {
		f := newFakeHip()
		f.major = 12
		f.install(t)
		assert.True(t, query(NewDriver()))
	})
	t.Run("disabled elsewhere", func(t *testing.T) {
		f := newFakeHip()
		f.major = 10
		f.install(t)
		assert.False(t, query(NewDriver()))
	})
	t.Run("disabled without attribute support", func(t *testing.T) {
		newFakeHip().install(t)
		HipDeviceGetAttribute = nil
		assert.False(t, query(NewDriver()))
	})
}

func newMemManager(t *testing.T) (*ROCmMemoryManager, *Driver, *fakeHip) {
	t.Helper()
	d, f := newInstalledDriver(t)
	m, ok := NewMemoryManager(d).(*ROCmMemoryManager)
	require.True(t, ok)
	return m, d, f
}

type bundleEntry = struct {
	id      string
	payload []byte
}

// rawBundle encodes a bundle header with arbitrary (possibly lying) fields.
func rawBundle(count uint64, entries ...struct {
	off, size uint64
	id        string
}) []byte {
	b := []byte(OFFLOAD_BUNDLE_MAGIC)
	b = binary.LittleEndian.AppendUint64(b, count)
	for _, e := range entries {
		b = binary.LittleEndian.AppendUint64(b, e.off)
		b = binary.LittleEndian.AppendUint64(b, e.size)
		b = binary.LittleEndian.AppendUint64(b, uint64(len(e.id)))
		b = append(b, e.id...)
	}
	return b
}

func newPCB(t *testing.T, d *Driver, n int) *RocmPlannedCommandBuffer {
	t.Helper()
	icb, err := d.NewPlannedCommandBuffer(n)
	require.NoError(t, err)
	pcb, ok := icb.(*RocmPlannedCommandBuffer)
	require.True(t, ok)
	return pcb
}

// newNamedPCB returns a command buffer with n recorded commands named k0..kn.
func newNamedPCB(t *testing.T, n int) *RocmPlannedCommandBuffer {
	t.Helper()
	icb, err := NewDriver().NewPlannedCommandBuffer(n)
	require.NoError(t, err)
	pcb := icb.(*RocmPlannedCommandBuffer)
	for i := 0; i < n; i++ {
		cmd := pcb.CommandAtIndex(i)
		cmd.SetComputePipelineState(RocmFunction{name: fmt.Sprintf("k%d", i), handle: uintptr(0x10 + i)})
		cmd.SetKernelBuffer(RocmDevicePtr{addr: 0x40000000 + uintptr(i), size: 4}, 0, 0)
		cmd.SetKernelBuffer(RocmDevicePtr{addr: 0x80000000, size: 4}, 0, 1)
		cmd.ConcurrentDispatchThreadgroups([3]uint32{uint32(i + 1), 1, 1}, [3]uint32{64, 1, 1})
	}
	return pcb
}

// fake HIP graph bindings that record the call order
func fakeGraphAPI(t *testing.T, calls *[]string) {
	t.Helper()
	saveGlobals(t)
	keep(t, &HipStreamBeginCapture)
	keep(t, &HipStreamEndCapture)
	keep(t, &HipGraphInstantiate)
	keep(t, &HipGraphLaunch)
	keep(t, &HipGraphDestroy)
	keep(t, &HipGraphExecDestroy)
	keep(t, &HipStreamGetCaptureInfo)
	keep(t, &HipGraphGetNodes)
	HipSetDevice = nil
	HipStreamBeginCapture = func(s uintptr, mode int32) int { *calls = append(*calls, "begin"); return 0 }
	HipStreamEndCapture = func(s uintptr, g *uintptr) int { *calls = append(*calls, "end"); *g = 0x11; return 0 }
	HipGraphInstantiate = func(e *uintptr, g uintptr, n *uintptr, l *byte, sz uintptr) int {
		*calls = append(*calls, "instantiate")
		*e = 0x22
		return 0
	}
	HipGraphLaunch = func(e uintptr, s uintptr) int { *calls = append(*calls, "launch"); return 0 }
	HipGraphDestroy = func(g uintptr) int { *calls = append(*calls, "destroy"); return 0 }
	HipGraphExecDestroy = func(e uintptr) int { *calls = append(*calls, "execdestroy"); return 0 }
	HipStreamGetCaptureInfo = func(s uintptr, st *int32, id *uint64, g *uintptr, deps *uintptr, n *uintptr) int {
		*g = 0x11
		return 0
	}
	HipGraphGetNodes = func(g uintptr, nodes *uintptr, n *uintptr) int { *n = 0; return 0 }
}
