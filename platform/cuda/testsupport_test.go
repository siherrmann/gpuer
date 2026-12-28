package cuda

import (
	"runtime"
	"sync"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// fakeCuda stands in for the CUDA driver; a non-zero field makes the matching call fail with that code.
type fakeCuda struct {
	mu sync.Mutex

	initRes, deviceGetRes, ctxCreateRes, ctxDestroyRes int
	allocRes, freeRes                                  int
	h2dRes, h2dAsyncRes, d2hRes, d2hAsyncRes           int
	d2dRes, d2dAsyncRes                                int
	streamCreateRes, streamDestroyRes, syncRes         int
	prioRangeRes, prioCreateRes                        int
	moduleLoadRes, moduleGetFnRes, launchRes           int
	nextAddr                                           uintptr
	allocs, frees                                      []uintptr
	setCurrent                                         int
	unloaded                                           []uintptr
	destroyedCtx                                       uintptr
	lastPriority                                       int32
	prioCreateCalls, plainCreateCalls                  int
	lastH2D, lastD2D                                   [3]uintptr
	lastLaunchGrid, lastLaunchBlock                    [3]uint32
	lastLaunchSmem                                     uint32
	lastLaunchStream, lastLaunchFn                     uintptr
	lastLaunchArgs                                     []uint64
	lastLaunchNArgs                                    int
	lastAsyncStream                                    uintptr
	lastFnName                                         string
	nilPriority                                        bool
}

// installFakeCuda swaps every driver function and loader global for fakes and restores them on cleanup.
func installFakeCuda(t *testing.T) *fakeCuda {
	t.Helper()
	f := &fakeCuda{nextAddr: 0x2000}

	oInit, oDevGet, oCtxCreate, oSetCur, oCtxDestroy := CuInit, CuDeviceGet, CuCtxCreate, CuCtxSetCurrent, CuCtxDestroy
	oAlloc, oFree := CuMemAlloc, CuMemFree
	oH2D, oH2DA, oD2H, oD2HA, oD2D, oD2DA := CuMemcpyH2D, CuMemcpyH2DAsync, CuMemcpyD2H, CuMemcpyD2HAsync, CuMemcpyDtoD, CuMemcpyDtoDAsync
	oSC, oSCP, oPR, oSD, oSS, oCS := CuStreamCreate, CuStreamCreateWithPriority, CuCtxGetStreamPriorityRange, CuStreamDestroy, CuStreamSynchronize, CuCtxSynchronize
	oML, oMU, oMG, oLK := CuModuleLoadData, CuModuleUnload, CuModuleGetFunction, CuLaunchKernel
	oErr, oCL, oBL, oGOOS := LoadErr, CudaLoaded, CublasLoaded, mockGOOS

	t.Cleanup(func() {
		CuInit, CuDeviceGet, CuCtxCreate, CuCtxSetCurrent, CuCtxDestroy = oInit, oDevGet, oCtxCreate, oSetCur, oCtxDestroy
		CuMemAlloc, CuMemFree = oAlloc, oFree
		CuMemcpyH2D, CuMemcpyH2DAsync, CuMemcpyD2H, CuMemcpyD2HAsync, CuMemcpyDtoD, CuMemcpyDtoDAsync = oH2D, oH2DA, oD2H, oD2HA, oD2D, oD2DA
		CuStreamCreate, CuStreamCreateWithPriority, CuCtxGetStreamPriorityRange, CuStreamDestroy, CuStreamSynchronize, CuCtxSynchronize = oSC, oSCP, oPR, oSD, oSS, oCS
		CuModuleLoadData, CuModuleUnload, CuModuleGetFunction, CuLaunchKernel = oML, oMU, oMG, oLK
		LoadOnce = sync.Once{}
		LoadErr, CudaLoaded, CublasLoaded, mockGOOS = oErr, oCL, oBL, oGOOS
	})

	// Pretend the libraries are already loaded so Init never touches real DLLs.
	LoadOnce = sync.Once{}
	LoadOnce.Do(func() {})
	LoadErr = nil
	CudaLoaded = true
	CublasLoaded = true

	CuInit = func(flags uint32) int { return f.initRes }
	CuDeviceGet = func(device *int32, ordinal int32) int { return f.deviceGetRes }
	CuCtxCreate = func(c *uintptr, flags uint32, dev int32) int {
		if f.ctxCreateRes == 0 {
			*c = 0x1000
		}
		return f.ctxCreateRes
	}
	CuCtxSetCurrent = func(c uintptr) int { f.setCurrent++; return 0 }
	CuCtxDestroy = func(c uintptr) int { f.destroyedCtx = c; return f.ctxDestroyRes }
	CuMemAlloc = func(p *uintptr, n uintptr) int {
		if f.allocRes != 0 {
			return f.allocRes
		}
		*p = f.nextAddr
		f.allocs = append(f.allocs, f.nextAddr)
		f.nextAddr += 0x1000
		return 0
	}
	CuMemFree = func(p uintptr) int { f.frees = append(f.frees, p); return f.freeRes }
	CuMemcpyH2D = func(d uintptr, src unsafe.Pointer, n uintptr) int {
		f.lastH2D = [3]uintptr{d, uintptr(src), n}
		return f.h2dRes
	}
	CuMemcpyH2DAsync = func(d uintptr, src unsafe.Pointer, n uintptr, s uintptr) int {
		f.lastAsyncStream = s
		return f.h2dAsyncRes
	}
	CuMemcpyD2H = func(dst unsafe.Pointer, s uintptr, n uintptr) int {
		if f.d2hRes == 0 {
			b := unsafe.Slice((*byte)(dst), int(n))
			for i := range b {
				b[i] = byte(i + 1)
			}
		}
		return f.d2hRes
	}
	CuMemcpyD2HAsync = func(dst unsafe.Pointer, s uintptr, n uintptr, st uintptr) int {
		f.lastAsyncStream = st
		return f.d2hAsyncRes
	}
	CuMemcpyDtoD = func(d, s, n uintptr) int { f.lastD2D = [3]uintptr{d, s, n}; return f.d2dRes }
	CuMemcpyDtoDAsync = func(d, s, n, st uintptr) int {
		f.lastD2D = [3]uintptr{d, s, n}
		f.lastAsyncStream = st
		return f.d2dAsyncRes
	}
	CuStreamCreate = func(s *uintptr, flags uint32) int {
		f.plainCreateCalls++
		if f.streamCreateRes == 0 {
			*s = 0x3000
		}
		return f.streamCreateRes
	}
	CuCtxGetStreamPriorityRange = func(least, greatest *int32) int {
		*least, *greatest = 2, -5
		return f.prioRangeRes
	}
	CuStreamCreateWithPriority = func(s *uintptr, flags uint32, prio int32) int {
		f.prioCreateCalls++
		f.lastPriority = prio
		if f.prioCreateRes == 0 {
			*s = 0x3100
		}
		return f.prioCreateRes
	}
	CuStreamDestroy = func(s uintptr) int { return f.streamDestroyRes }
	CuStreamSynchronize = func(s uintptr) int { return 0 }
	CuCtxSynchronize = func() int { return f.syncRes }
	CuModuleLoadData = func(m *uintptr, img unsafe.Pointer) int {
		if f.moduleLoadRes == 0 {
			*m = 0x4000
		}
		return f.moduleLoadRes
	}
	CuModuleUnload = func(m uintptr) int { f.unloaded = append(f.unloaded, m); return 0 }
	CuModuleGetFunction = func(fn *uintptr, m uintptr, name *byte) int {
		n := 0
		for *(*byte)(unsafe.Add(unsafe.Pointer(name), n)) != 0 {
			n++
		}
		f.lastFnName = string(unsafe.Slice(name, n))
		if f.moduleGetFnRes == 0 {
			*fn = 0x5000
		}
		return f.moduleGetFnRes
	}
	CuLaunchKernel = func(fn uintptr, gX, gY, gZ uint32, bX, bY, bZ uint32, smem uint32, stream uintptr, kparams *unsafe.Pointer, extra *unsafe.Pointer) int {
		f.lastLaunchFn = fn
		f.lastLaunchGrid = [3]uint32{gX, gY, gZ}
		f.lastLaunchBlock = [3]uint32{bX, bY, bZ}
		f.lastLaunchSmem = smem
		f.lastLaunchStream = stream
		f.lastLaunchArgs = nil
		if kparams != nil {
			for i := 0; i < f.lastLaunchNArgs; i++ {
				p := unsafe.Slice(kparams, f.lastLaunchNArgs)[i]
				f.lastLaunchArgs = append(f.lastLaunchArgs, *(*uint64)(p))
			}
		}
		return f.launchRes
	}
	return f
}

// installFakeExtras replaces the optional driver entry points with fakes and restores them on cleanup.
func installFakeExtras(t *testing.T) (registered *[]unsafe.Pointer, events *[]string) {
	t.Helper()
	oEC, oED, oER, oES, oEE, oSW := CuEventCreate, CuEventDestroy, CuEventRecord, CuEventSynchronize, CuEventElapsedTime, CuStreamWaitEvent
	oHR, oHU, oHG, oHA, oHF, oMI := CuMemHostRegister, CuMemHostUnregister, CuMemHostGetDevicePointer, CuMemHostAlloc, CuMemFreeHost, CuMemGetInfo
	t.Cleanup(func() {
		CuEventCreate, CuEventDestroy, CuEventRecord, CuEventSynchronize, CuEventElapsedTime, CuStreamWaitEvent = oEC, oED, oER, oES, oEE, oSW
		CuMemHostRegister, CuMemHostUnregister, CuMemHostGetDevicePointer, CuMemHostAlloc, CuMemFreeHost, CuMemGetInfo = oHR, oHU, oHG, oHA, oHF, oMI
	})
	regs := []unsafe.Pointer{}
	evs := []string{}
	CuEventCreate = func(ev *uintptr, flags uint32) int { *ev = 0x8000; evs = append(evs, "create"); return 0 }
	CuEventDestroy = func(ev uintptr) int { evs = append(evs, "destroy"); return 0 }
	CuEventRecord = func(ev uintptr, s uintptr) int { evs = append(evs, "record"); return 0 }
	CuEventSynchronize = func(ev uintptr) int { evs = append(evs, "sync"); return 0 }
	CuEventElapsedTime = func(ms *float32, a, b uintptr) int { *ms = 1.5; return 0 }
	CuStreamWaitEvent = func(s, ev uintptr, flags uint32) int { evs = append(evs, "wait"); return 0 }
	CuMemHostRegister = func(p unsafe.Pointer, n uintptr, flags uint32) int { regs = append(regs, p); return 0 }
	CuMemHostUnregister = func(p unsafe.Pointer) int {
		for i, q := range regs {
			if q == p {
				regs = append(regs[:i], regs[i+1:]...)
				break
			}
		}
		return 0
	}
	CuMemHostGetDevicePointer = func(dp *uintptr, p unsafe.Pointer, flags uint32) int { *dp = uintptr(p) + 0x100; return 0 }
	CuMemHostAlloc = func(pp *unsafe.Pointer, n uintptr, flags uint32) int {
		buf := make([]byte, n)
		*pp = unsafe.Pointer(&buf[0])
		return 0
	}
	CuMemFreeHost = func(p unsafe.Pointer) int { return 0 }
	CuMemGetInfo = func(free, total *uintptr) int { *free, *total = 3<<30, 8<<30; return 0 }
	return &regs, &evs
}

const attnEntries = ".visible .entry flash_decode_partial_kernel(\n.visible .entry kv_tree_compact_kernel(\n"
const wmmaEntries = ".visible .entry flash_prefill_wmma_h128_icb_kernel(\n.visible .entry packed_gemm_f16_wmma_kernel(\n.visible .entry moe_up_wmma_bf16_icb_kernel(\n"

// keepAttribute restores CuDeviceGetAttribute when the test ends.
func keepAttribute(t *testing.T) {
	t.Helper()
	old := CuDeviceGetAttribute
	t.Cleanup(func() { CuDeviceGetAttribute = old })
}

// matrixUnitCases drives a capability query that follows the matrix-unit kernels of the loaded module.
func matrixUnitCases(t *testing.T, query func(d *Driver) bool) {
	t.Helper()
	t.Run("disabled for a module without the WMMA kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n"))
		assert.False(t, query(d))
	})
	t.Run("disabled for attention alone", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries))
		assert.False(t, query(d))
	})
	t.Run("enabled for an sm_80 module with the WMMA kernels", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = nil
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries + wmmaEntries))
		assert.True(t, query(d))
	})
	t.Run("disabled for a pre-sm_80 module", func(t *testing.T) {
		keepAttribute(t)
		CuDeviceGetAttribute = nil
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_75\n" + attnEntries + wmmaEntries))
		assert.False(t, query(d))
	})
}

// attentionCases drives a capability query that follows the attention kernels of the loaded module.
func attentionCases(t *testing.T, query func(d *Driver) bool) {
	t.Helper()
	t.Run("disabled for a module without the attention kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n"))
		assert.False(t, query(d))
	})
	t.Run("enabled with the attention kernels", func(t *testing.T) {
		d := NewDriver()
		d.SetModuleKernels([]byte(".target sm_80\n" + attnEntries))
		assert.True(t, query(d))
	})
}

// The CUDA driver implements the same optional capabilities as the ROCm driver (the engine finds them by type assertion).
var (
	_ backend.GPUDriver                             = (*Driver)(nil)
	_ backend.AsyncCopier                           = (*Driver)(nil)
	_ backend.MemoryInfoer                          = (*Driver)(nil)
	_ backend.PinnedAllocator                       = (*Driver)(nil)
	_ backend.StreamGraphCapturer                   = (*Driver)(nil)
	_ interface{ TreeAttention() bool }             = (*Driver)(nil)
	_ interface{ PadRowSkip() bool }                = (*Driver)(nil)
	_ interface{ WideBatchGrid() int }              = (*Driver)(nil)
	_ interface{ GEMMRowsPerBlock() int }           = (*Driver)(nil)
	_ interface{ FlashPrefillWMMA() bool }          = (*Driver)(nil)
	_ interface{ DenseAttentionWMMA() bool }        = (*Driver)(nil)
	_ interface{ PLEProjWMMA() bool }               = (*Driver)(nil)
	_ interface{ PLEProjGEMV() bool }               = (*Driver)(nil)
	_ interface{ MoEWMMA() bool }                   = (*Driver)(nil)
	_ backend.MoESupport                            = (*Driver)(nil)
	_ interface{ Conv2DWMMA() bool }                = (*Driver)(nil)
	_ interface{ StreamKernels() bool }             = (*Driver)(nil)
	_ interface{ NeedsPointerArgICBKernels() bool } = (*Driver)(nil)
	_ interface{ EnsureCurrent() func() }           = (*Driver)(nil)
)

// readyDriver returns a Driver with a (fake) live context.
func readyDriver(t *testing.T) (*Driver, *fakeCuda) {
	t.Helper()
	f := installFakeCuda(t)
	d := NewDriver()
	require.NoError(t, d.Init())
	return d, f
}

// systemLibrary returns a library that exists on every host of the given OS.
func systemLibrary() string {
	switch runtime.GOOS {
	case "windows":
		return "kernel32.dll"
	case "darwin":
		return "libSystem.B.dylib"
	default:
		return "libc.so.6"
	}
}

func newTestManager(t *testing.T) (backend.MemoryManager, *Driver, *fakeCuda) {
	t.Helper()
	d, f := readyDriver(t)
	return NewMemoryManager(d), d, f
}

// fakeGraph installs fake graph-capture entry points (and marks them loaded) and counts the calls.
type fakeGraph struct {
	begins, ends, inst, launches, execDestroys, graphDestroys int
	lastLaunchStream                                          uintptr
	nodes                                                     uintptr   // what cuGraphGetNodes reports
	infoStreams                                               []uintptr // streams cuStreamGetCaptureInfo was asked about
	beginRes, endRes, instRes, launchRes                      int32
}

func installFakeGraph(t *testing.T) *fakeGraph {
	t.Helper()
	g := &fakeGraph{}
	oB, oE, oI, oL, oXD, oGD, oInfo, oNodes, oErr := cuStreamBeginCapture, cuStreamEndCapture, cuGraphInstantiateWithFlags, cuGraphLaunch, cuGraphExecDestroy, cuGraphDestroy, cuStreamGetCaptureInfo, cuGraphGetNodes, capErr
	t.Cleanup(func() {
		cuStreamBeginCapture, cuStreamEndCapture, cuGraphInstantiateWithFlags, cuGraphLaunch, cuGraphExecDestroy, cuGraphDestroy, cuStreamGetCaptureInfo, cuGraphGetNodes, capErr = oB, oE, oI, oL, oXD, oGD, oInfo, oNodes, oErr
		capOnce = sync.Once{}
	})
	capOnce = sync.Once{}
	capOnce.Do(func() {})
	capErr = nil
	cuStreamBeginCapture = func(stream uintptr, mode int32) int32 { g.begins++; return g.beginRes }
	cuStreamEndCapture = func(stream uintptr, graph *uintptr) int32 { g.ends++; *graph = 0x7000; return g.endRes }
	cuGraphInstantiateWithFlags = func(exec *uintptr, graph uintptr, flags uint64) int32 { g.inst++; *exec = 0x7100; return g.instRes }
	cuGraphLaunch = func(exec uintptr, stream uintptr) int32 {
		g.launches++
		g.lastLaunchStream = stream
		return g.launchRes
	}
	cuGraphExecDestroy = func(exec uintptr) int32 { g.execDestroys++; return 0 }
	cuGraphDestroy = func(graph uintptr) int32 { g.graphDestroys++; return 0 }
	cuStreamGetCaptureInfo = func(stream uintptr, status *int32, id *uint64, graph *uintptr, deps *uintptr, n *uintptr) int32 {
		g.infoStreams = append(g.infoStreams, stream)
		*graph = 0x7000
		return 0
	}
	cuGraphGetNodes = func(graph uintptr, nodes *uintptr, n *uintptr) int32 { *n = g.nodes; return 0 }
	return g
}

// newPCB returns a command buffer with n empty command slots.
func newPCB(t *testing.T, d *Driver, n int) *CudaPlannedCommandBuffer {
	t.Helper()
	icb, err := d.NewPlannedCommandBuffer(n)
	require.NoError(t, err)
	pcb, ok := icb.(*CudaPlannedCommandBuffer)
	require.True(t, ok)
	return pcb
}

// recordLaunch records a 1x1x1 dispatch of the kernel with the given handle at idx.
func recordLaunch(pcb *CudaPlannedCommandBuffer, idx int, fnHandle uintptr) {
	c := pcb.CommandAtIndex(idx)
	c.SetComputePipelineState(CudaFunction{handle: fnHandle})
	c.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1})
}
