//go:build metal || darwin

package metal

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"

	"github.com/siherrmann/gpuer/backend"
)

// tgClampWarned dedupes the "threadgroup exceeds max; clamping" warning by
// (requested<<32 | limit) so a hot over-sized dispatch prints it once, not
// once per call.
var tgClampWarned sync.Map

type Handle uintptr

type MTLSize struct {
	Width  uintptr
	Height uintptr
	Depth  uintptr
}

type MSLKernelLoader struct {
	libobjc uintptr
	mu      sync.Mutex
	loaded  bool
	sels    map[string]uintptr
	classes map[string]uintptr

	objc_getClass    func(name *byte) uintptr
	sel_registerName func(name *byte) uintptr

	MsgSendNoArgs               func(self uintptr, sel uintptr) uintptr
	msgSend1r                   func(self uintptr, sel uintptr, a0 uintptr) uintptr
	msgSend2                    func(self uintptr, sel uintptr, a0 uintptr, a1 uintptr)
	msgSendNoArgsReturnPtr      func(self uintptr, sel uintptr) unsafe.Pointer
	msgSendRelease              func(self uintptr, sel uintptr)
	msgSendUTF8String           func(class uintptr, sel uintptr, cStr unsafe.Pointer) uintptr
	msgSendNewLibrary           func(device uintptr, sel uintptr, source uintptr, options uintptr, error unsafe.Pointer) uintptr
	msgSendNewFunction          func(library uintptr, sel uintptr, name uintptr) uintptr
	msgSendPipelineState        func(device uintptr, sel uintptr, function uintptr, error unsafe.Pointer) uintptr
	msgSendSetPipelineState     func(encoder uintptr, sel uintptr, pipelineState uintptr)
	msgSendSetBuffer            func(encoder uintptr, sel uintptr, buffer uintptr, offset uintptr, index uintptr)
	msgSendSetBytes             func(encoder uintptr, sel uintptr, bytes unsafe.Pointer, length uintptr, index uintptr)
	msgSendDispatchThreads      func(encoder uintptr, sel uintptr, gridThreads unsafe.Pointer, threadgroupThreads unsafe.Pointer)
	msgSendDispatchThreadgroups func(encoder uintptr, sel uintptr, threadgroupsPerGrid unsafe.Pointer, threadsPerThreadgroup unsafe.Pointer)

	selCommandBuffer                 uintptr
	selComputeCommandEncoder         uintptr
	selSetComputePipelineState       uintptr
	selSetBufferOffsetAtIndex        uintptr
	selSetBytesLengthAtIndex         uintptr
	selDispatchThreadgroups          uintptr
	selEndEncoding                   uintptr
	selCommit                        uintptr
	selWaitUntilCompleted            uintptr
	selMemoryBarrierWithScope        uintptr
	selMaxTotalThreadsPerThreadgroup uintptr
	selStaticThreadgroupMemoryLength uintptr
	selComputeEncoderWithDispatch    uintptr
	selSetThreadgroupMemoryLength    uintptr
}

func NewMSLKernelLoader() *MSLKernelLoader {
	return &MSLKernelLoader{
		sels:    make(map[string]uintptr),
		classes: make(map[string]uintptr),
	}
}

// Release sends the given release selector to obj via objc_msgSend; it is a no-op if the loader or obj is nil.
func (l *MSLKernelLoader) Release(obj uintptr, sel uintptr) {
	if l == nil || l.msgSendRelease == nil || obj == 0 {
		return
	}
	l.msgSendRelease(obj, sel)
}

func (l *MSLKernelLoader) GetClass(name string) uintptr {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.classes == nil {
		l.classes = make(map[string]uintptr)
	}
	if cls, ok := l.classes[name]; ok {
		return cls
	}
	cName := append([]byte(name), 0)
	cls := l.objc_getClass(&cName[0])
	l.classes[name] = cls
	return cls
}

func (l *MSLKernelLoader) GetSel(name string) uintptr {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.sels == nil {
		l.sels = make(map[string]uintptr)
	}
	if sel, ok := l.sels[name]; ok {
		return sel
	}
	cName := append([]byte(name), 0)
	sel := l.sel_registerName(&cName[0])
	l.sels[name] = sel
	return sel
}

func (l *MSLKernelLoader) Init() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.loaded {
		return nil
	}

	if runtime.GOOS != "darwin" {
		return errors.New("Metal MSL compilation is only supported on macOS/darwin")
	}

	lib, err := purego.Dlopen("/usr/lib/libobjc.A.dylib", purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return fmt.Errorf("failed to load libobjc: %w", err)
	}
	l.libobjc = lib

	purego.RegisterLibFunc(&l.objc_getClass, lib, "objc_getClass")
	purego.RegisterLibFunc(&l.sel_registerName, lib, "sel_registerName")

	purego.RegisterLibFunc(&l.MsgSendNoArgs, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSend1r, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSend2, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendNoArgsReturnPtr, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendRelease, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendUTF8String, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendNewLibrary, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendNewFunction, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendPipelineState, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendSetPipelineState, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendSetBuffer, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendSetBytes, lib, "objc_msgSend")
	purego.RegisterLibFunc(&msgSendSetFunction, lib, "objc_msgSend")
	purego.RegisterLibFunc(&msgSendSetBool, lib, "objc_msgSend")
	purego.RegisterLibFunc(&msgSendPipelineStateDesc, lib, "objc_msgSend")

	purego.RegisterLibFunc(&l.msgSendDispatchThreads, lib, "objc_msgSend")
	purego.RegisterLibFunc(&l.msgSendDispatchThreadgroups, lib, "objc_msgSend")

	cCmdBuf := []byte("commandBuffer\x00")
	l.selCommandBuffer = l.sel_registerName(&cCmdBuf[0])
	cEnc := []byte("computeCommandEncoder\x00")
	l.selComputeCommandEncoder = l.sel_registerName(&cEnc[0])
	cPso := []byte("setComputePipelineState:\x00")
	l.selSetComputePipelineState = l.sel_registerName(&cPso[0])
	cBuf := []byte("setBuffer:offset:atIndex:\x00")
	l.selSetBufferOffsetAtIndex = l.sel_registerName(&cBuf[0])
	cBytes := []byte("setBytes:length:atIndex:\x00")
	l.selSetBytesLengthAtIndex = l.sel_registerName(&cBytes[0])
	cDisp := []byte("dispatchThreadgroups:threadsPerThreadgroup:\x00")
	l.selDispatchThreadgroups = l.sel_registerName(&cDisp[0])
	cEnd := []byte("endEncoding\x00")
	l.selEndEncoding = l.sel_registerName(&cEnd[0])
	cCommit := []byte("commit\x00")
	l.selCommit = l.sel_registerName(&cCommit[0])
	cWait := []byte("waitUntilCompleted\x00")
	l.selWaitUntilCompleted = l.sel_registerName(&cWait[0])
	cBarrier := []byte("memoryBarrierWithScope:\x00")
	l.selMemoryBarrierWithScope = l.sel_registerName(&cBarrier[0])
	cMax := []byte("maxTotalThreadsPerThreadgroup\x00")
	l.selMaxTotalThreadsPerThreadgroup = l.sel_registerName(&cMax[0])
	cTgMem := []byte("staticThreadgroupMemoryLength\x00")
	l.selStaticThreadgroupMemoryLength = l.sel_registerName(&cTgMem[0])
	cEncDT := []byte("computeCommandEncoderWithDispatchType:\x00")
	l.selComputeEncoderWithDispatch = l.sel_registerName(&cEncDT[0])
	cSetTgMem := []byte("setThreadgroupMemoryLength:atIndex:\x00")
	l.selSetThreadgroupMemoryLength = l.sel_registerName(&cSetTgMem[0])

	l.loaded = true
	return nil
}

// CompileLibrary compiles mslSource into an MTLLibrary on device, returning its handle or a formatted error from the compiler's NSError.
func (l *MSLKernelLoader) CompileLibrary(device uintptr, mslSource string) (uintptr, error) {
	if err := l.Init(); err != nil {
		return 0, err
	}

	nsStringClass := l.GetClass("NSString")
	selUTF8 := l.GetSel("stringWithUTF8String:")
	cSrc := append([]byte(mslSource), 0)
	nsSource := l.msgSendUTF8String(nsStringClass, selUTF8, unsafe.Pointer(&cSrc[0]))

	selLib := l.GetSel("newLibraryWithSource:options:error:")
	var errPtr uintptr
	library := l.msgSendNewLibrary(device, selLib, nsSource, 0, unsafe.Pointer(&errPtr))

	if library == 0 {
		if errPtr != 0 {
			selDesc := l.GetSel("localizedDescription")
			nsDesc := l.MsgSendNoArgs(errPtr, selDesc)
			if nsDesc != 0 {
				selCString := l.GetSel("UTF8String")
				cStr := l.msgSendNoArgsReturnPtr(nsDesc, selCString)
				if cStr != nil {
					return 0, fmt.Errorf("MSL Compilation failed: %s", cStringToGoString(cStr))
				}
			}
			return 0, fmt.Errorf("MSL Compilation failed with errPtr=0x%x (nsDesc=0x%x)", errPtr, nsDesc)
		}
		return 0, errors.New("MSL Compilation failed with unknown error")
	}

	return library, nil
}

// CreatePipelineState looks up functionName in library and builds an MTLComputePipelineState for it on device, enabling indirect-command-buffer support.
func (l *MSLKernelLoader) CreatePipelineState(device uintptr, library uintptr, functionName string) (uintptr, error) {
	if err := l.Init(); err != nil {
		return 0, err
	}

	nsStringClass := l.GetClass("NSString")
	selUTF8 := l.GetSel("stringWithUTF8String:")
	cName := append([]byte(functionName), 0)
	nsName := l.msgSendUTF8String(nsStringClass, selUTF8, unsafe.Pointer(&cName[0]))

	selFunc := l.GetSel("newFunctionWithName:")
	function := l.msgSendNewFunction(library, selFunc, nsName)
	if function == 0 {
		return 0, fmt.Errorf("function %s not found in library", functionName)
	}
	defer l.msgSendRelease(function, l.GetSel("release"))

	descClass := l.GetClass("MTLComputePipelineDescriptor")
	desc := l.MsgSendNoArgs(descClass, l.GetSel("new"))
	defer l.msgSendRelease(desc, l.GetSel("release"))

	msgSendSetFunction(desc, l.GetSel("setComputeFunction:"), function)
	msgSendSetBool(desc, l.GetSel("setSupportIndirectCommandBuffers:"), 1)

	selState := l.GetSel("newComputePipelineStateWithDescriptor:options:reflection:error:")
	var errPtr uintptr
	state := msgSendPipelineStateDesc(device, selState, desc, 0, 0, uintptr(unsafe.Pointer(&errPtr)))
	if state == 0 {
		if errPtr != 0 {
			selDesc := l.GetSel("localizedDescription")
			nsDesc := l.MsgSendNoArgs(errPtr, selDesc)
			selCString := l.GetSel("UTF8String")
			cStr := l.msgSendNoArgsReturnPtr(nsDesc, selCString)
			if cStr != nil {
				return 0, fmt.Errorf("failed to create pipeline state: %s", cStringToGoString(cStr))
			}
		}
		return 0, errors.New("failed to create pipeline state with unknown error")
	}

	return state, nil
}

// EncoderMemoryBarrier issues a memory barrier on stream's active compute encoder, if one is open.
func (l *MSLKernelLoader) EncoderMemoryBarrier(stream backend.Stream) {
	ms := LookupMetalStream(stream)
	if ms == nil || l.selMemoryBarrierWithScope == 0 {
		return
	}
	ms.mu.Lock()
	defer ms.mu.Unlock()
	if ms.activeEncoder != 0 {
		l.msgSendSetPipelineState(ms.activeEncoder, l.selMemoryBarrierWithScope, uintptr(1))
	}
}

// DispatchCompute encodes and dispatches pipelineState over gridThreads/threadgroupThreads with the given buffers and scalar args on stream (or records it into an active ICB capture instead of encoding, if one is in progress); clamps an over-sized threadgroup to the pipeline's max and commits/waits when running outside a deferred stream.
func (l *MSLKernelLoader) DispatchCompute(
	pipelineState uintptr,
	gridThreads, threadgroupThreads [3]uint32,
	buffers []backend.DevicePtr,
	argsValues []any,
	stream backend.Stream,
	tgMemBytes ...int,
) error {
	if err := l.Init(); err != nil {
		return err
	}
	if pipelineState == 0 {
		return errors.New("pipelineState is nil / 0")
	}
	if sink := currentICBSink(); sink != nil { // program capture: record the dispatch instead of encoding it
		tgMem := 0
		if len(tgMemBytes) > 0 {
			tgMem = tgMemBytes[0]
		}
		sink.record(pipelineState, gridThreads, threadgroupThreads, buffers, argsValues, tgMem)
		return nil
	}

	var cmdBuf uintptr
	var encoder uintptr
	var isDeferred bool

	ms := LookupMetalStream(stream)
	if ms != nil {
		ms.mu.Lock()
		defer ms.mu.Unlock()
		reassertConfiguredQoS()
		isDeferred = true
		if ms.activeCmdBuf == 0 {
			ms.activeCmdBuf = newRetainedCommandBuffer(ms.queue)
			if ms.activeCmdBuf == 0 {
				return errors.New("failed to create command buffer")
			}
		}
		if ms.activeEncoder == 0 {
			if ms.encoderConcurrent && l.selComputeEncoderWithDispatch != 0 {
				ms.activeEncoder = send1(ms.activeCmdBuf, l.selComputeEncoderWithDispatch, 1)
			} else {
				ms.activeEncoder = send0(ms.activeCmdBuf, l.selComputeCommandEncoder)
			}
			if ms.activeEncoder == 0 {
				return errors.New("failed to create compute command encoder")
			}
			setEncoderLabel(ms.activeEncoder, "gpuer-mathengine")
			UseResidentBuffers(ms.activeEncoder)
		}
		cmdBuf = ms.activeCmdBuf
		encoder = ms.activeEncoder
	} else {
		queue := uintptr(0)
		if stream != nil {
			queue = stream.Handle()
		}
		if queue == 0 {
			return errors.New("invalid stream command queue")
		}
		cmdBuf = send0(queue, l.selCommandBuffer)
		if cmdBuf == 0 {
			return errors.New("failed to create command buffer")
		}
		encoder = send0(cmdBuf, l.selComputeCommandEncoder)
		if encoder == 0 {
			return errors.New("failed to create compute command encoder")
		}
		UseResidentBuffers(encoder)
	}

	send1(encoder, l.selSetComputePipelineState, pipelineState)
	if len(tgMemBytes) > 0 && tgMemBytes[0] > 0 && l.selSetThreadgroupMemoryLength != 0 {
		n := (tgMemBytes[0] + 15) &^ 15
		send2(encoder, l.selSetThreadgroupMemoryLength, uintptr(n), 0)
	}
	maxThreads := send0(pipelineState, l.selMaxTotalThreadsPerThreadgroup)
	if maxThreads > 0 && maxThreads < uintptr(threadgroupThreads[0]*threadgroupThreads[1]*threadgroupThreads[2]) {
		requested := threadgroupThreads[0] * threadgroupThreads[1] * threadgroupThreads[2]
		yz := threadgroupThreads[1] * threadgroupThreads[2]
		if yz == 0 {
			yz = 1
		}
		x := uint32(maxThreads) / yz
		if x == 0 {
			x = 1
		}
		key := uint64(requested)<<32 | uint64(uint32(maxThreads))
		if _, seen := tgClampWarned.LoadOrStore(key, struct{}{}); !seen {
			fmt.Printf("âš ï¸ [METAL WARNING] Requested threadgroup size (%d) exceeds maxTotalThreadsPerThreadgroup (%d); clamping X to %d (%d threads). (further identical warnings suppressed)\n",
				requested, maxThreads, x, x*yz)
		}
		threadgroupThreads[0] = x
	}

	for i, devicePtr := range buffers {
		var buf uintptr
		var offset uintptr
		if devicePtr != nil {
			buf = devicePtr.Uintptr()
			if mPtr, ok := devicePtr.(MetalDevicePtr); ok {
				offset = uintptr(mPtr.offset)
			} else if mPtr, ok := devicePtr.(*MetalDevicePtr); ok {
				offset = uintptr(mPtr.offset)
			}
		}
		send3(encoder, l.selSetBufferOffsetAtIndex, buf, offset, uintptr(i))
	}

	idxOffset := uintptr(len(buffers))
	for i, arg := range argsValues {
		var size uintptr
		var valPtr unsafe.Pointer
		switch val := arg.(type) {
		case float32:
			v := val
			valPtr = unsafe.Pointer(&v)
			size = 4
		case int32:
			v := val
			valPtr = unsafe.Pointer(&v)
			size = 4
		case uint32:
			v := val
			valPtr = unsafe.Pointer(&v)
			size = 4
		case uint64:
			v := val
			valPtr = unsafe.Pointer(&v)
			size = 8
		case int64:
			v := val
			valPtr = unsafe.Pointer(&v)
			size = 8
		case int:
			v := int32(val)
			valPtr = unsafe.Pointer(&v)
			size = 4
		case [4]int32:
			v := val
			valPtr = unsafe.Pointer(&v[0])
			size = 16
		case [4]float32:
			v := val
			valPtr = unsafe.Pointer(&v[0])
			size = 16
		case backend.DevicePtr:
			// A buffer the kernel declares AFTER its scalar arguments (inkling_row_clip_kernel's seqPos is
			// buffer 10, behind seven constants). The compiled path has always supported this as
			// trailingBufArgs and the CPU backend takes one flat argument list, so only eager Metal dispatch
			// could not express it -- which left such kernels untestable against their CPU counterpart.
			var b, off uintptr
			if val != nil {
				b = val.Uintptr()
				if mp, ok := val.(MetalDevicePtr); ok {
					off = uintptr(mp.offset)
				}
			}
			send3(encoder, l.selSetBufferOffsetAtIndex, b, off, idxOffset+uintptr(i))
			continue
		default:
			return fmt.Errorf("unsupported argument type for Metal bytes: %T", arg)
		}
		purego.SyscallN(objcMsgSendFn, encoder, l.selSetBytesLengthAtIndex, uintptr(valPtr), size, idxOffset+uintptr(i))
	}

	gSize := MTLSize{
		Width:  uintptr(gridThreads[0]),
		Height: uintptr(gridThreads[1]),
		Depth:  uintptr(gridThreads[2]),
	}
	tSize := MTLSize{
		Width:  uintptr(threadgroupThreads[0]),
		Height: uintptr(threadgroupThreads[1]),
		Depth:  uintptr(threadgroupThreads[2]),
	}

	purego.SyscallN(objcMsgSendFn, encoder, l.selDispatchThreadgroups,
		uintptr(unsafe.Pointer(&gSize)), uintptr(unsafe.Pointer(&tSize)))

	if isDeferred && ms != nil && ms.profile.enabled {
		send0(encoder, l.selEndEncoding)
		ms.activeEncoder = 0
		send0(cmdBuf, l.selCommit)
		send0(cmdBuf, l.selWaitUntilCompleted)
		ms.recordCmdBufTiming(cmdBuf)
		ms.trackCommitted(cmdBuf)
		ms.activeCmdBuf = 0
	} else if isDeferred {
		if l.selMemoryBarrierWithScope != 0 && (ms == nil || !ms.managedBarriers) {
			send1(encoder, l.selMemoryBarrierWithScope, uintptr(1))
		}
	} else {
		send0(encoder, l.selEndEncoding)

		send0(cmdBuf, l.selCommit)
		send0(cmdBuf, l.selWaitUntilCompleted)
	}

	return nil
}

// MaxTotalThreadsPerThreadgroup returns pipelineState's maxTotalThreadsPerThreadgroup, or 0 if unavailable.
func (l *MSLKernelLoader) MaxTotalThreadsPerThreadgroup(pipelineState uintptr) int {
	if l == nil || pipelineState == 0 || l.selMaxTotalThreadsPerThreadgroup == 0 {
		return 0
	}
	return int(l.MsgSendNoArgs(pipelineState, l.selMaxTotalThreadsPerThreadgroup))
}

// StaticThreadgroupMemoryLength returns pipelineState's staticThreadgroupMemoryLength, or 0 if unavailable.
func (l *MSLKernelLoader) StaticThreadgroupMemoryLength(pipelineState uintptr) int {
	if l == nil || pipelineState == 0 || l.selStaticThreadgroupMemoryLength == 0 {
		return 0
	}
	return int(l.MsgSendNoArgs(pipelineState, l.selStaticThreadgroupMemoryLength))
}

func cStringToGoString(cStr unsafe.Pointer) string {
	if cStr == nil {
		return ""
	}
	var n int
	for {
		if *(*byte)(unsafe.Add(cStr, n)) == 0 {
			break
		}
		n++
	}
	return string(unsafe.Slice((*byte)(cStr), n))
}
