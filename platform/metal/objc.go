//go:build metal || darwin

package metal

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

var (
	libobjc  uintptr
	libMetal uintptr
	libMPS   uintptr

	objcLoaded                    bool
	objcOnce                      sync.Once
	objcErr                       error
	libSystem                     uintptr
	pthread_set_qos_class_self_np func(qosClass uint32, relativePriority int32) int32

	// objcMsgSendFn is the raw objc_msgSend address; call it with purego.SyscallN
	// via the sendN helpers on hot per-dispatch paths to skip reflection marshalling.
	objcMsgSendFn uintptr
)

// send0 calls objc_msgSend with no arguments beyond recv/sel via purego.SyscallN.
func send0(recv, sel uintptr) uintptr { r, _, _ := purego.SyscallN(objcMsgSendFn, recv, sel); return r }
func send1(recv, sel, a uintptr) uintptr {
	r, _, _ := purego.SyscallN(objcMsgSendFn, recv, sel, a)
	return r
}
func send2(recv, sel, a, b uintptr) uintptr {
	r, _, _ := purego.SyscallN(objcMsgSendFn, recv, sel, a, b)
	return r
}
func send3(recv, sel, a, b, c uintptr) uintptr {
	r, _, _ := purego.SyscallN(objcMsgSendFn, recv, sel, a, b, c)
	return r
}

// Objective-C runtime base functions
var (
	objc_getClass            func(name *byte) uintptr
	sel_registerName         func(name *byte) uintptr
	objc_autoreleasePoolPush func() uintptr
	objc_autoreleasePoolPop  func(pool uintptr)
)

// Objective-C Message Sending signatures
var (
	MsgSendNoArgs                  func(self uintptr, sel uintptr) uintptr
	msgSendNoArgsReturnPtr         func(self uintptr, sel uintptr) unsafe.Pointer
	MsgSendAlloc                   func(class uintptr, sel uintptr) uintptr
	msgSendNewCommandQueue         func(device uintptr, sel uintptr) uintptr
	msgSendNewBuffer               func(device uintptr, sel uintptr, length uintptr, options uintptr) uintptr
	msgSendNewBufferNoCopy         func(device uintptr, sel uintptr, ptr unsafe.Pointer, length uintptr, options uintptr, deallocator uintptr) uintptr
	msgSendInitWithBuffer          func(self uintptr, sel uintptr, buffer uintptr, descriptor uintptr) uintptr
	MsgSendInitWithBufferAndOffset func(self uintptr, sel uintptr, buffer uintptr, offset uintptr, descriptor uintptr) uintptr
	MsgSendMatrixDescriptor        func(class uintptr, sel uintptr, rows uintptr, columns uintptr, rowBytes uintptr, dataType uintptr) uintptr
	MsgSendInitMatrixMultiply      func(self uintptr, sel uintptr, device uintptr, transposeLeft uintptr, transposeRight uintptr, resultRows uintptr, resultColumns uintptr, interiorColumns uintptr, alpha float64, beta float64) uintptr
	MsgSendEncodeMatrixMultiply    func(self uintptr, sel uintptr, commandBuffer uintptr, leftMatrix uintptr, rightMatrix uintptr, resultMatrix uintptr) uintptr
	msgSendCopyBuffer              func(self uintptr, sel uintptr, srcBuffer uintptr, srcOffset uintptr, dstBuffer uintptr, dstOffset uintptr, size uintptr) uintptr
	msgSendRowBytesForColumns      func(class uintptr, sel uintptr, columns uintptr, dataType uintptr) uintptr

	// ICB functions
	msgSendNewICBDescriptor              func(class uintptr, sel uintptr) uintptr
	msgSendSetCommandTypes               func(self uintptr, sel uintptr, types uintptr) uintptr
	msgSendSetInheritPipelineState       func(self uintptr, sel uintptr, inherit uintptr) uintptr
	msgSendSetInheritBuffers             func(self uintptr, sel uintptr, inherit uintptr) uintptr
	msgSendSetMaxVertexBufferBindCount   func(self uintptr, sel uintptr, count uintptr) uintptr
	msgSendSetMaxFragmentBufferBindCount func(self uintptr, sel uintptr, count uintptr) uintptr
	msgSendSetMaxKernelBufferBindCount   func(self uintptr, sel uintptr, count uintptr) uintptr

	msgSendNewICB            func(device uintptr, sel uintptr, descriptor uintptr, maxCount uintptr, options uintptr) uintptr
	msgSendICBCommandAtIndex func(icb uintptr, sel uintptr, index uintptr) uintptr

	msgSendSetComputePipelineState func(command uintptr, sel uintptr, pipelineState uintptr) uintptr
	msgSendSetKernelBuffer         func(command uintptr, sel uintptr, buffer uintptr, offset uintptr, index uintptr) uintptr
	msgSendConcurrentDispatch      func(command uintptr, sel uintptr, threadgroupsPerGrid *[3]uintptr, threadsPerThreadgroup *[3]uintptr) uintptr

	msgSendExecuteICB    func(encoder uintptr, sel uintptr, icb uintptr, rangeLoc uintptr, rangeLen uintptr) uintptr
	msgSendOptimizeICB   func(encoder uintptr, sel uintptr, icb uintptr, rangeLoc uintptr, rangeLen uintptr) uintptr
	msgSendUseResource   func(encoder uintptr, sel uintptr, resource uintptr, usage uintptr) uintptr
	msgSendMemoryBarrier func(encoder uintptr, sel uintptr, scope uintptr) uintptr

	// Direct dispatch helpers (used by SubmitPlan)
	msgSend1Arg func(self uintptr, sel uintptr, arg uintptr) uintptr
	// msgSendCStr sends a selector taking a C string (e.g.
	// +[NSString stringWithUTF8String:]), mirroring sel_registerName's *byte
	// convention so no unsafe.Pointer->uintptr cast is needed at the call site.
	msgSendCStr      func(self uintptr, sel uintptr, s *byte) uintptr                                                // generic 1-arg send (e.g. computeCommandEncoderWithDispatchType:)
	msgSendSetPS     func(encoder uintptr, sel uintptr, pipelineState uintptr) uintptr                               // setComputePipelineState: on encoder
	msgSendSetBuffer func(encoder uintptr, sel uintptr, buffer uintptr, offset uintptr, index uintptr) uintptr       // setBuffer:offset:atIndex: on encoder
	msgSendSetBytes  func(encoder uintptr, sel uintptr, bytes unsafe.Pointer, length uintptr, index uintptr) uintptr // setBytes:length:atIndex: on encoder
	msgSendSetTGMem  func(encoder uintptr, sel uintptr, length uintptr, index uintptr) uintptr                       // setThreadgroupMemoryLength:atIndex: on encoder

	// msgSendFloatRet reads a CFTimeInterval / double-returning 0-arg property
	// (MTLCommandBuffer.GPUStartTime / .GPUEndTime). On arm64 objc_msgSend
	// returns the double in d0; purego maps a float64 Go return to that.
	msgSendFloatRet func(self uintptr, sel uintptr) float64
)

// Metal Framework functions
var (
	mtlCreateSystemDefaultDevice func() uintptr
)

var (
	selNewCommandQueue    uintptr
	selNewBuffer          uintptr
	selNewBufferNoCopy    uintptr
	SelRelease            uintptr
	selRetain             uintptr
	SelContents           uintptr
	selCommandBuffer      uintptr
	selBlitCommandEncoder uintptr
	selCopyFromBuffer     uintptr
	selEndEncoding        uintptr
	selCommit             uintptr
	selWaitUntilCompleted uintptr
	selGpuAddress         uintptr
	selMaxBufferLength    uintptr
	selRecMaxWorkingSet   uintptr
	selCurrentAllocated   uintptr
	selGPUStartTime       uintptr
	selGPUEndTime         uintptr

	selNewICBDescriptor              uintptr
	selSetCommandTypes               uintptr
	selSetInheritPipelineState       uintptr
	selSetInheritBuffers             uintptr
	selSetMaxKernelBufferBindCount   uintptr
	selNewICB                        uintptr
	selIndirectComputeCommandAtIndex uintptr
	selSetComputePipelineState       uintptr
	selSetKernelBuffer               uintptr
	selConcurrentDispatch            uintptr
	selExecuteICB                    uintptr
	selOptimizeICB                   uintptr
	selMemoryBarrier                 uintptr
	selSetBarrier                    uintptr
	selSetICBThreadgroupMemory       uintptr
)

func LoadMetalSymbols() error {
	objcOnce.Do(func() {
		if runtime.GOOS != "darwin" {
			objcErr = fmt.Errorf("Metal/MPS is only supported on macOS/darwin, current OS is %s", runtime.GOOS)
			return
		}

		var err error
		libobjc, err = purego.Dlopen("/usr/lib/libobjc.A.dylib", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			objcErr = fmt.Errorf("failed to load libobjc: %w", err)
			return
		}
		objcMsgSendFn, _ = purego.Dlsym(libobjc, "objc_msgSend")

		libMetal, err = purego.Dlopen("/System/Library/Frameworks/Metal.framework/Metal", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			libMetal, err = purego.Dlopen("Metal", purego.RTLD_NOW|purego.RTLD_GLOBAL)
			if err != nil {
				objcErr = fmt.Errorf("failed to load Metal: %w", err)
				return
			}
		}

		libMPS, err = purego.Dlopen("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if err != nil {
			libMPS, _ = purego.Dlopen("MetalPerformanceShaders", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		}

		purego.RegisterLibFunc(&objc_getClass, libobjc, "objc_getClass")
		purego.RegisterLibFunc(&sel_registerName, libobjc, "sel_registerName")
		purego.RegisterLibFunc(&objc_autoreleasePoolPush, libobjc, "objc_autoreleasePoolPush")
		purego.RegisterLibFunc(&objc_autoreleasePoolPop, libobjc, "objc_autoreleasePoolPop")

		purego.RegisterLibFunc(&MsgSendNoArgs, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendNoArgsReturnPtr, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&MsgSendAlloc, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendNewCommandQueue, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendNewBuffer, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendInitWithBuffer, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&MsgSendInitWithBufferAndOffset, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&MsgSendMatrixDescriptor, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&MsgSendInitMatrixMultiply, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&MsgSendEncodeMatrixMultiply, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendCopyBuffer, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendRowBytesForColumns, libobjc, "objc_msgSend")

		purego.RegisterLibFunc(&msgSendNewICBDescriptor, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetCommandTypes, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetInheritPipelineState, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetInheritBuffers, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetMaxVertexBufferBindCount, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetMaxFragmentBufferBindCount, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetMaxKernelBufferBindCount, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendNewICB, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendICBCommandAtIndex, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetComputePipelineState, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetKernelBuffer, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendConcurrentDispatch, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendExecuteICB, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendOptimizeICB, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendUseResource, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendMemoryBarrier, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSend1Arg, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendCStr, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetPS, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetBuffer, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetBytes, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendSetTGMem, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendFloatRet, libobjc, "objc_msgSend")
		purego.RegisterLibFunc(&msgSendNewBufferNoCopy, libobjc, "objc_msgSend")

		purego.RegisterLibFunc(&mtlCreateSystemDefaultDevice, libMetal, "MTLCreateSystemDefaultDevice")

		libSystem, _ = purego.Dlopen("/usr/lib/libSystem.B.dylib", purego.RTLD_NOW|purego.RTLD_GLOBAL)
		if libSystem != 0 {
			purego.RegisterLibFunc(&pthread_set_qos_class_self_np, libSystem, "pthread_set_qos_class_self_np")
		}

		selNewCommandQueue = GetSel("newCommandQueue")
		selNewBuffer = GetSel("newBufferWithLength:options:")
		selNewBufferNoCopy = GetSel("newBufferWithBytesNoCopy:length:options:deallocator:")
		SelRelease = GetSel("release")
		selRetain = GetSel("retain")
		SelContents = GetSel("contents")
		selCommandBuffer = GetSel("commandBuffer")
		selBlitCommandEncoder = GetSel("blitCommandEncoder")
		selCopyFromBuffer = GetSel("copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:")
		selEndEncoding = GetSel("endEncoding")
		selCommit = GetSel("commit")
		selWaitUntilCompleted = GetSel("waitUntilCompleted")
		selGpuAddress = GetSel("gpuAddress")
		selMaxBufferLength = GetSel("maxBufferLength")
		selRecMaxWorkingSet = GetSel("recommendedMaxWorkingSetSize")
		selCurrentAllocated = GetSel("currentAllocatedSize")
		selGPUStartTime = GetSel("GPUStartTime")
		selGPUEndTime = GetSel("GPUEndTime")

		selNewICBDescriptor = GetSel("new")
		selSetCommandTypes = GetSel("setCommandTypes:")
		selSetInheritPipelineState = GetSel("setInheritPipelineState:")
		selSetInheritBuffers = GetSel("setInheritBuffers:")
		selSetMaxKernelBufferBindCount = GetSel("setMaxKernelBufferBindCount:")
		selNewICB = GetSel("newIndirectCommandBufferWithDescriptor:maxCommandCount:options:")
		selIndirectComputeCommandAtIndex = GetSel("indirectComputeCommandAtIndex:")
		selSetComputePipelineState = GetSel("setComputePipelineState:")
		selSetKernelBuffer = GetSel("setKernelBuffer:offset:atIndex:")
		selConcurrentDispatch = GetSel("concurrentDispatchThreadgroups:threadsPerThreadgroup:")
		selExecuteICB = GetSel("executeCommandsInBuffer:withRange:")
		selOptimizeICB = GetSel("optimizeIndirectCommandBuffer:withRange:")
		selMemoryBarrier = GetSel("memoryBarrierWithScope:")
		selSetBarrier = GetSel("setBarrier")
		selSetICBThreadgroupMemory = GetSel("setThreadgroupMemoryLength:atIndex:")

		objcLoaded = true
	})

	return objcErr
}

// AutoreleasePoolPush pushes a new Objective-C autorelease pool, returning its
// handle, or 0 if the runtime hasn't been loaded.
func AutoreleasePoolPush() uintptr {
	if objc_autoreleasePoolPush != nil {
		return objc_autoreleasePoolPush()
	}
	return 0
}

func AutoreleasePoolPop(pool uintptr) {
	if objc_autoreleasePoolPop != nil && pool != 0 {
		objc_autoreleasePoolPop(pool)
	}
}

var (
	selsMap      = make(map[string]uintptr)
	selsMapMu    sync.RWMutex
	classesMap   = make(map[string]uintptr)
	classesMapMu sync.RWMutex
)

// GetSel returns the cached selector for name, registering it with
// sel_registerName on first use.
func GetSel(name string) uintptr {
	selsMapMu.RLock()
	sel, ok := selsMap[name]
	selsMapMu.RUnlock()
	if ok {
		return sel
	}

	selsMapMu.Lock()
	defer selsMapMu.Unlock()
	if sel, ok = selsMap[name]; ok {
		return sel
	}
	cName := append([]byte(name), 0)
	sel = sel_registerName(&cName[0])
	selsMap[name] = sel
	return sel
}

// GetClass returns the cached Objective-C class for name, resolving it with
// objc_getClass on first use.
func GetClass(name string) uintptr {
	classesMapMu.RLock()
	cls, ok := classesMap[name]
	classesMapMu.RUnlock()
	if ok {
		return cls
	}

	classesMapMu.Lock()
	defer classesMapMu.Unlock()
	if cls, ok = classesMap[name]; ok {
		return cls
	}
	cName := append([]byte(name), 0)
	cls = objc_getClass(&cName[0])
	classesMap[name] = cls
	return cls
}

var msgSendSetFunction func(desc uintptr, sel uintptr, function uintptr) uintptr
var msgSendSetBool func(desc uintptr, sel uintptr, b uintptr) uintptr
var msgSendPipelineStateDesc func(device uintptr, sel uintptr, desc uintptr, options uintptr, reflection uintptr, errPtr uintptr) uintptr
