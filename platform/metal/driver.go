//go:build metal || darwin

package metal

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"

	"github.com/ebitengine/purego"
)

// configuredQoS remembers the most recently applied GPU QoS tier so code paths
// that run on an arbitrary OS thread without a *Driver handle (notably the
// kernel loader's dispatch fast-path) can re-assert the *configured* priority
// instead of hard-coding one that would silently override background mode.
// Zero value == backend.QO_S_BACKGROUND.
var configuredQoS atomic.Int32

var (
	MsgSendGetContents func(self uintptr, sel uintptr) unsafe.Pointer
	msgSendRelease     func(self uintptr, sel uintptr)
)

type MetalDevicePtr struct {
	buffer  uintptr
	offset  int64
	size    int64
	cpuAddr unsafe.Pointer // CPU virtual address of buffer base (fetched once at Alloc)
}

func (p MetalDevicePtr) Uintptr() uintptr {
	return p.buffer
}

func (p MetalDevicePtr) Size() int64 {
	return p.size
}

func (p MetalDevicePtr) Offset(offset int64, size int64) backend.DevicePtr {
	return MetalDevicePtr{
		buffer:  p.buffer,
		offset:  p.offset + offset,
		size:    size,
		cpuAddr: p.cpuAddr,
	}
}

func (p MetalDevicePtr) OffsetBytes() int64 {
	return p.offset
}

func (p MetalDevicePtr) RawPointer() uintptr {
	if p.buffer == 0 {
		return 0
	}
	return uintptr(MsgSendGetContents(p.buffer, SelContents)) + uintptr(p.offset)
}

// Bytes returns the host-visible slice of this pointer's own range. Metal allocations use the shared storage mode,
// so the bytes the GPU reads live in unified memory and the CPU addresses them directly; this is the Metal
// counterpart of the CPU driver's DevicePtr.Bytes, and it lets a host-side fill (the MoE expert store) write a
// driver allocation in place instead of staging it through a copy.
func (p MetalDevicePtr) Bytes() []byte {
	if p.buffer == 0 || p.size <= 0 {
		return nil
	}
	base := p.cpuAddr
	if base == nil {
		base = MsgSendGetContents(p.buffer, SelContents)
		if base == nil {
			return nil
		}
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(uintptr(base)+uintptr(p.offset))), p.size)
}

func (p MetalDevicePtr) GPUAddress() uintptr {
	if p.buffer == 0 {
		return 0
	}
	if selGpuAddress != 0 {
		addr := MsgSendNoArgs(p.buffer, selGpuAddress)
		if addr != 0 {
			return addr + uintptr(p.offset)
		}
	}
	return p.RawPointer()
}

type MetalStream struct {
	mu            sync.Mutex
	queue         uintptr
	activeCmdBuf  uintptr
	activeEncoder uintptr
	lastCmdBuf    uintptr
	// pending holds every command buffer committed since the last wait, in
	// submission order, each retained so it stays alive until its status has
	// been read. lastCmdBuf alone could not do this: CommitDeferred overwrote
	// it on every commit, so with more than one buffer in flight -- which is
	// the normal case for the prefill tile loop -- every buffer but the last
	// went unchecked, and a GPU fault in an earlier one was silently dropped.
	// The run then continued on corrupt data, and whatever error did surface
	// got attributed to whichever sync happened to observe the last buffer.
	// Each entry also carries the adaptive submission bound (icbSubmitBound.go)
	// that sized it and how many ICB commands it held, which is what lets the
	// wait feed the measured GPU window back to the right program.
	pending []pendingCmdBuf
	// submitted counts command buffers committed on this stream, so an error
	// can name WHICH submission failed rather than just the sync that saw it.
	submitted uint64
	isDefault bool
	// encoderConcurrent: create the deferred compute encoder with
	// MTLDispatchTypeConcurrent (independent dispatches overlap on the GPU).
	// managedBarriers: the caller emits memoryBarrier explicitly, so
	// DispatchCompute must NOT auto-emit one after every dispatch.
	// Both are toggled by ExecutePlan around a multi-stage plan; default off
	// keeps every other deferred caller's behaviour byte-identical.
	encoderConcurrent bool
	managedBarriers   bool

	// The ICB work encoded into activeCmdBuf but not yet committed, so that
	// whichever commit path finally submits it can attribute the GPU window to
	// the program's submission bound. activeBoundBuf pins the attribution to one
	// buffer handle: a path that drops activeCmdBuf without committing it (an MPS
	// buffer handed back, say) then cannot leave the next buffer wearing it.
	activeBound    *submitBound
	activeBoundBuf uintptr
	activeICBCmds  int

	// profile: per-dispatch GPU timing (see gpuprofile.go). When enabled the
	// deferred path commits + waits one command buffer per dispatch.
	profile gpuProfileState
}

func (s *MetalStream) Handle() uintptr {
	return s.queue
}

// MarkDefault flags this stream as the driver's default queue.
func (s *MetalStream) MarkDefault() {
	s.isDefault = true
}

// AcquireMPSCommandBuffer ends any active encoder and returns the stream's
// active command buffer for MPS matrix multiply, creating one if needed.
func (s *MetalStream) AcquireMPSCommandBuffer() (uintptr, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.activeEncoder != 0 {
		MsgSendNoArgs(s.activeEncoder, GetSel("endEncoding"))
		s.activeEncoder = 0
	}
	if s.activeCmdBuf == 0 {

		s.activeCmdBuf = newRetainedCommandBuffer(s.queue)
		if s.activeCmdBuf == 0 {
			return 0, fmt.Errorf("failed to create command buffer for MPS matrix multiply")
		}
	}
	return s.activeCmdBuf, nil
}

// ReleaseMPSCommandBuffer tracks cmdBuf as committed (if it's still the
// stream's active buffer) and clears the active command buffer/encoder.
func (s *MetalStream) ReleaseMPSCommandBuffer(cmdBuf uintptr) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.activeCmdBuf == cmdBuf {
		s.trackCommitted(cmdBuf)
	}
	s.activeCmdBuf = 0
	s.activeEncoder = 0
}

// SetManagedDispatch toggles concurrent dispatch encoding and caller-managed
// memory barriers for this stream, ending any active encoder when the mode changes.
func (s *MetalStream) SetManagedDispatch(on bool) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.encoderConcurrent == on && s.managedBarriers == on {
		return
	}
	if s.activeEncoder != 0 {
		MsgSendNoArgs(s.activeEncoder, selEndEncoding)
		s.activeEncoder = 0
	}
	s.encoderConcurrent = on
	s.managedBarriers = on
}

// kernelLookup is the one MathEngine capability Driver/MetalModule need --
// defined here (the consumer) rather than imported from wherever MathEngine
// lives (platform/metal/math), so that package can depend on this one
// (for Driver) without this one depending back on it.
type kernelLookup interface {
	GetKernel(name string) uintptr
}

type MetalModule struct {
	handle uintptr
	engine kernelLookup
}

func (m MetalModule) Handle() uintptr {
	return m.handle
}

// NewMetalModule wraps a loaded Metal library handle with the engine used to
// resolve its kernel functions by name.
func NewMetalModule(handle uintptr, engine kernelLookup) MetalModule {
	return MetalModule{handle: handle, engine: engine}
}

type MetalFunction struct {
	handle     uintptr
	maxThreads int
}

func (f MetalFunction) Handle() uintptr {
	return f.handle
}

func (f MetalFunction) MaxThreads() int {
	return f.maxThreads
}

type Driver struct {
	device       uintptr
	defaultQueue uintptr
	coreCount    int
	qos          backend.GPUQoS
	engine       kernelLookup // set by MathEngine.initLoader; used by SubmitPlan for kernel lookup
	caps         driverCaps   // lazily probed kernel-family capabilities (driverCaps.go)
	launchOnce   sync.Once
	launcher     *MSLKernelLoader // LaunchKernel's encoder (created on first direct launch)
}

func NewDriver() *Driver {
	return &Driver{qos: backend.QO_S_BACKGROUND}
}

func (d *Driver) Name() string {
	return "metal"
}

func (d *Driver) DeviceHandle() uintptr {
	return d.device
}

// SetEngine wires the MathEngine used for kernel-name lookups in SubmitPlan.
func (d *Driver) SetEngine(e kernelLookup) {
	d.engine = e
}

func (d *Driver) SetQoS(qos backend.GPUQoS) {
	d.qos = qos
	applyQoS(qos)
}

func applyQoS(qos backend.GPUQoS) {
	configuredQoS.Store(int32(qos))
	applyQoSClass(qos)
}

// applyQoSClass maps a GPUQoS tier to a Darwin QOS class and applies it to the
// calling thread via pthread_set_qos_class_self_np, if that symbol was resolved.
func applyQoSClass(qos backend.GPUQoS) {
	if pthread_set_qos_class_self_np != nil {
		var qosClass uint32
		switch qos {
		case backend.QO_S_BACKGROUND:
			qosClass = 0x09
		case backend.QO_S_DEFAULT:
			qosClass = 0x15
		case backend.QO_S_HIGH:
			qosClass = 0x21
		default:
			qosClass = 0x09
		}
		_ = pthread_set_qos_class_self_np(qosClass, 0)
	}
}

// reassertConfiguredQoS re-applies the last configured QoS class to the
// calling thread; used by code paths without a *Driver handle.
func reassertConfiguredQoS() {
	applyQoSClass(backend.GPUQoS(configuredQoS.Load()))
}

func (d *Driver) Init() error {
	if err := LoadMetalSymbols(); err != nil {
		return err
	}

	applyQoS(d.qos)

	purego.RegisterLibFunc(&MsgSendGetContents, libobjc, "objc_msgSend")
	purego.RegisterLibFunc(&msgSendRelease, libobjc, "objc_msgSend")

	d.device = mtlCreateSystemDefaultDevice()
	if d.device == 0 {
		return errors.New("failed to create default Metal device")
	}

	if d.defaultQueue == 0 {
		d.defaultQueue = msgSendNewCommandQueue(d.device, selNewCommandQueue)
		if d.defaultQueue == 0 {
			return errors.New("failed to create default command queue")
		}
		registerStream(&MetalStream{queue: d.defaultQueue, isDefault: true})
	}

	return nil
}

func (d *Driver) Alloc(size int64) (backend.DevicePtr, error) {
	buf := msgSendNewBuffer(d.device, selNewBuffer, uintptr(size), 0)
	if buf == 0 {
		return nil, fmt.Errorf("failed to allocate Metal buffer of size %d", size)
	}
	cPtr := MsgSendGetContents(buf, SelContents)
	if cPtr != nil && size > 0 {
		clear(unsafe.Slice((*byte)(cPtr), size))
	}
	return MetalDevicePtr{buffer: buf, offset: 0, size: size, cpuAddr: cPtr}, nil
}

// AllocNoCopy wraps an existing page-aligned host buffer as a Metal buffer
// without copying, so GPU writes land directly in host memory.
func (d *Driver) AllocNoCopy(host unsafe.Pointer, size int64) (backend.DevicePtr, error) {
	if host == nil || size <= 0 {
		return nil, fmt.Errorf("AllocNoCopy: nil host or non-positive size %d", size)
	}
	buf := msgSendNewBufferNoCopy(d.device, selNewBufferNoCopy, host, uintptr(size), 0, 0)
	if buf == 0 {
		return nil, fmt.Errorf("AllocNoCopy: newBufferWithBytesNoCopy returned nil (host %p not page-aligned or size %d not a page multiple?)", host, size)
	}
	return MetalDevicePtr{buffer: buf, offset: 0, size: size, cpuAddr: host}, nil
}

var _ backend.HostMapper = (*Driver)(nil)

// MapHost wraps a page-aligned host range as a Metal buffer without copying (AllocNoCopy): on unified memory the GPU
// reads and writes those very pages.
func (d *Driver) MapHost(host []byte) (backend.DevicePtr, error) {
	if len(host) == 0 {
		return nil, fmt.Errorf("MapHost: empty host range")
	}
	return d.AllocNoCopy(unsafe.Pointer(&host[0]), int64(len(host)))
}

// UnmapHost releases the Metal buffer of a MapHost range; the pages stay the caller's.
func (d *Driver) UnmapHost(dev backend.DevicePtr) error { return d.Free(dev) }

func (d *Driver) Free(ptr backend.DevicePtr) error {
	if ptr == nil || ptr.Uintptr() == 0 {
		return nil
	}
	msgSendRelease(ptr.Uintptr(), SelRelease)
	return nil
}

func (d *Driver) PrewarmMemory(ptr backend.DevicePtr) {
	if ptr == nil || ptr.Uintptr() == 0 || ptr.Size() < 1024*1024 {
		return
	}
	mPtr, ok := ptr.(MetalDevicePtr)
	if !ok {
		return
	}
	cPtr := MsgSendGetContents(mPtr.buffer, SelContents)
	if cPtr == nil {
		return
	}
	actualPtr := unsafe.Pointer(uintptr(cPtr) + uintptr(mPtr.offset))
	size := ptr.Size()
	numWorkers := runtime.GOMAXPROCS(0)
	if numWorkers < 4 {
		numWorkers = 4
	}
	chunk := size / int64(numWorkers)
	var wg sync.WaitGroup
	mem := unsafe.Slice((*byte)(actualPtr), size)
	for w := 0; w < numWorkers; w++ {
		wg.Add(1)
		go func(wIdx int) {
			defer wg.Done()
			start := int64(wIdx) * chunk
			end := start + chunk
			if wIdx == numWorkers-1 {
				end = size
			}
			for p := start; p < end; p += 16384 {
				_ = mem[p]
			}
		}(w)
	}
	wg.Wait()
}

func (d *Driver) MemcpyH2D(dst backend.DevicePtr, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	mDst, ok := dst.(MetalDevicePtr)
	if !ok {
		return errors.New("invalid destination pointer type")
	}

	var base unsafe.Pointer
	if mDst.cpuAddr != nil {
		base = mDst.cpuAddr
	} else {
		base = MsgSendGetContents(mDst.buffer, SelContents)
		if base == nil {
			return errors.New("failed to get Metal buffer contents pointer")
		}
	}
	actualPtr := unsafe.Pointer(uintptr(base) + uintptr(mDst.offset))
	copy(unsafe.Slice((*byte)(actualPtr), len(src)), src)
	runtime.KeepAlive(src)
	return nil
}

func (d *Driver) MemcpyH2DAsync(dst backend.DevicePtr, src []byte, stream backend.Stream) error {

	return d.MemcpyH2D(dst, src)
}

func (d *Driver) MemcpyD2H(dst []byte, src backend.DevicePtr) error {
	if len(dst) == 0 {
		return nil
	}
	_ = d.SynchronizeDevice()
	return d.MemcpyD2HDirect(dst, src)
}

func (d *Driver) MemcpyD2HDirect(dst []byte, src backend.DevicePtr) error {
	if len(dst) == 0 {
		return nil
	}
	mSrc, ok := src.(MetalDevicePtr)
	if !ok {
		return errors.New("invalid source pointer type")
	}

	var base unsafe.Pointer
	if mSrc.cpuAddr != nil {
		base = mSrc.cpuAddr
	} else {
		base = MsgSendGetContents(mSrc.buffer, SelContents)
		if base == nil {
			return errors.New("failed to get Metal buffer contents pointer")
		}
	}
	actualPtr := unsafe.Pointer(uintptr(base) + uintptr(mSrc.offset))
	copy(dst, unsafe.Slice((*byte)(actualPtr), len(dst)))
	runtime.KeepAlive(dst)
	return nil
}

func (d *Driver) MemcpyD2HAsync(dst []byte, src backend.DevicePtr, stream backend.Stream) error {
	return d.MemcpyD2H(dst, src)
}

// RawCPUPointer returns the host-visible address backing ptr, or nil if ptr
// isn't a Metal pointer with a known CPU address (e.g. an AllocNoCopy buffer).
func (d *Driver) RawCPUPointer(ptr backend.DevicePtr) unsafe.Pointer {
	if ptr == nil {
		return nil
	}
	if m, ok := ptr.(MetalDevicePtr); ok && m.cpuAddr != nil {

		return unsafe.Pointer(uintptr(m.cpuAddr) + uintptr(m.offset))
	}
	return nil
}

func (d *Driver) MemcpyD2D(dst backend.DevicePtr, dstOffset int64, src backend.DevicePtr, srcOffset int64, size int64) error {
	if size == 0 {
		return nil
	}
	queue := d.defaultQueue
	if queue == 0 {
		return errors.New("default command queue not initialized")
	}

	if err := d.SynchronizeDevice(); err != nil {
		return fmt.Errorf("MemcpyD2D: draining prior dispatches: %w", err)
	}

	mDst, ok := dst.(MetalDevicePtr)
	if !ok {
		return errors.New("invalid destination pointer type")
	}
	mSrc, ok := src.(MetalDevicePtr)
	if !ok {
		return errors.New("invalid source pointer type")
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := AutoreleasePoolPush()
	defer AutoreleasePoolPop(pool)

	cmdBuf := MsgSendNoArgs(queue, selCommandBuffer)
	if cmdBuf == 0 {
		return errors.New("failed to create command buffer for D2D copy")
	}
	blitEncoder := MsgSendNoArgs(cmdBuf, selBlitCommandEncoder)
	if blitEncoder == 0 {
		return errors.New("failed to create blit command encoder")
	}

	msgSendCopyBuffer(blitEncoder, selCopyFromBuffer, mSrc.buffer, uintptr(mSrc.offset+srcOffset), mDst.buffer, uintptr(mDst.offset+dstOffset), uintptr(size))

	MsgSendNoArgs(blitEncoder, selEndEncoding)
	MsgSendNoArgs(cmdBuf, selCommit)
	MsgSendNoArgs(cmdBuf, selWaitUntilCompleted)
	return nil
}

func (d *Driver) MemcpyD2DAsync(dst backend.DevicePtr, dstOffset int64, src backend.DevicePtr, srcOffset int64, size int64, stream backend.Stream) error {
	if size == 0 {
		return nil
	}
	if stream == nil {
		return errors.New("invalid nil stream for async copy")
	}
	queue := stream.Handle()
	if queue == 0 {
		return errors.New("invalid stream command queue handle")
	}

	mDst, ok := dst.(MetalDevicePtr)
	if !ok {
		return errors.New("invalid destination pointer type")
	}
	mSrc, ok := src.(MetalDevicePtr)
	if !ok {
		return errors.New("invalid source pointer type")
	}

	var cmdBuf uintptr
	var isDeferred bool
	var mStream *MetalStream

	if ms := LookupMetalStream(stream); ms != nil {
		mStream = ms
		mStream.mu.Lock()
		defer mStream.mu.Unlock()
		isDeferred = true

		if mStream.activeEncoder != 0 {
			MsgSendNoArgs(mStream.activeEncoder, selEndEncoding)
			mStream.activeEncoder = 0
		}
		if mStream.activeCmdBuf == 0 {
			mStream.activeCmdBuf = newRetainedCommandBuffer(mStream.queue)
			if mStream.activeCmdBuf == 0 {
				return errors.New("failed to create command buffer for D2D copy")
			}
		}
		cmdBuf = mStream.activeCmdBuf
	} else {

		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		pool := AutoreleasePoolPush()
		defer AutoreleasePoolPop(pool)
		cmdBuf = MsgSendNoArgs(queue, selCommandBuffer)
		if cmdBuf == 0 {
			return errors.New("failed to create command buffer for D2D copy")
		}
	}

	blitEncoder := MsgSendNoArgs(cmdBuf, selBlitCommandEncoder)
	if blitEncoder == 0 {
		return errors.New("failed to create blit command encoder")
	}

	msgSendCopyBuffer(blitEncoder, selCopyFromBuffer, mSrc.buffer, uintptr(mSrc.offset+srcOffset), mDst.buffer, uintptr(mDst.offset+dstOffset), uintptr(size))

	MsgSendNoArgs(blitEncoder, selEndEncoding)

	if !isDeferred {
		MsgSendNoArgs(cmdBuf, selCommit)
	}
	return nil
}

var (
	activeStreamsMu sync.Mutex
	activeStreams   []*MetalStream
)

func registerStream(s *MetalStream) {
	activeStreamsMu.Lock()
	defer activeStreamsMu.Unlock()
	activeStreams = append(activeStreams, s)
}

func unregisterStream(s *MetalStream) {
	activeStreamsMu.Lock()
	defer activeStreamsMu.Unlock()
	for i, stream := range activeStreams {
		if stream == s {
			activeStreams = append(activeStreams[:i], activeStreams[i+1:]...)
			break
		}
	}
}

// LookupMetalStream resolves a backend.Stream to its registered *MetalStream,
// falling back to the default stream when s is nil.
func LookupMetalStream(s backend.Stream) *MetalStream {
	activeStreamsMu.Lock()
	defer activeStreamsMu.Unlock()
	if s == nil {
		for _, stream := range activeStreams {
			if stream != nil && stream.isDefault {
				return stream
			}
		}
		return nil
	}
	if ms, ok := s.(*MetalStream); ok {
		return ms
	}
	handle := s.Handle()
	if handle == 0 {
		return nil
	}
	for _, stream := range activeStreams {
		if stream != nil && stream.queue == handle {
			return stream
		}
	}
	return nil
}

func (d *Driver) CommitAllStreams() {
	CommitAllActiveStreams()
}

func CommitAllActiveStreams() {
	activeStreamsMu.Lock()
	defer activeStreamsMu.Unlock()

	for _, s := range activeStreams {
		if s != nil {
			s.mu.Lock()
			if s.activeEncoder != 0 {
				MsgSendNoArgs(s.activeEncoder, selEndEncoding)
				s.activeEncoder = 0
			}
			if s.activeCmdBuf != 0 {
				MsgSendNoArgs(s.activeCmdBuf, selCommit)
				s.trackCommitted(s.activeCmdBuf)
				s.activeCmdBuf = 0
			}
			s.mu.Unlock()
		}
	}
}

func (d *Driver) CreateStream() (backend.Stream, error) {
	return d.CreateStreamWithQoS(d.qos)
}

func (d *Driver) CreateStreamWithQoS(qos backend.GPUQoS) (backend.Stream, error) {
	applyQoS(qos)
	queue := msgSendNewCommandQueue(d.device, selNewCommandQueue)
	if queue == 0 {
		return nil, errors.New("failed to create Metal command queue")
	}
	s := &MetalStream{queue: queue}
	registerStream(s)
	return s, nil
}

func (d *Driver) DestroyStream(stream backend.Stream) error {
	_ = d.CommitDeferred(stream)
	if ms := LookupMetalStream(stream); ms != nil {
		err := ms.waitPending()
		unregisterStream(ms)
		msgSendRelease(stream.Handle(), SelRelease)
		return err
	}
	msgSendRelease(stream.Handle(), SelRelease)
	return nil
}

// trackCommitted records a just-committed command buffer as pending so it can
// be checked for errors (and released) once its status is read.
func (ms *MetalStream) trackCommitted(buf uintptr) {
	if buf != 0 && buf == ms.activeBoundBuf && ms.activeBound != nil {
		b, n := ms.activeBound, ms.activeICBCmds
		ms.activeBound, ms.activeBoundBuf, ms.activeICBCmds = nil, 0, 0
		ms.trackCommittedFor(buf, b, n)
		return
	}
	ms.trackCommittedFor(buf, nil, 0)
}

// pendingCmdBuf is one committed command buffer awaiting its status, plus what
// it cost: bound/cmds are the adaptive submission bound that sized it and the
// number of ICB commands it carried, and are nil/0 for a buffer that did not
// come from an ICB replay (an MPS kernel, a blit, an eager dispatch).
type pendingCmdBuf struct {
	buf   uintptr
	bound *submitBound
	cmds  int
}

// trackCommittedFor records a just-committed command buffer as pending, noting
// the submission bound it was cut by so waitPending can resize that bound from
// the GPU window the buffer actually took.
func (ms *MetalStream) trackCommittedFor(buf uintptr, bound *submitBound, cmds int) {
	if buf == 0 {
		return
	}

	ms.pending = append(ms.pending, pendingCmdBuf{buf: buf, bound: bound, cmds: cmds})
	ms.submitted++
	ms.lastCmdBuf = buf
}

// OptimizePlannedCommandBuffer runs optimizeIndirectCommandBuffer on icb via a
// blit encoder, synchronously, so later ExecuteICB replays skip per-command overhead.
func (d *Driver) OptimizePlannedCommandBuffer(icb backend.PlannedCommandBuffer, commandCount int) error {
	if icb == nil || commandCount <= 0 || d == nil || d.defaultQueue == 0 {
		return nil
	}
	if selOptimizeICB == 0 || msgSendOptimizeICB == nil {
		return nil
	}
	buf := newRetainedCommandBuffer(d.defaultQueue)
	if buf == 0 {
		return errors.New("OptimizePlannedCommandBuffer: failed to create command buffer")
	}
	defer func() {
		if SelRelease != 0 {
			send0(buf, SelRelease)
		}
	}()
	blit := MsgSendNoArgs(buf, selBlitCommandEncoder)
	if blit == 0 {
		return errors.New("OptimizePlannedCommandBuffer: failed to create blit encoder")
	}
	setEncoderLabel(blit, "gpuer-icb-optimize")
	msgSendOptimizeICB(blit, selOptimizeICB, icb.Handle(), 0, uintptr(commandCount))
	MsgSendNoArgs(blit, selEndEncoding)
	send0(buf, selCommit)
	send0(buf, selWaitUntilCompleted)
	return cmdBufError(buf, 0)
}

// setEncoderLabel sets an Objective-C command encoder's debug label from a Go string.
func setEncoderLabel(encoder uintptr, label string) {
	if encoder == 0 || msgSendCStr == nil {
		return
	}
	c := append([]byte(label), 0)
	if ns := msgSendCStr(GetClass("NSString"), GetSel("stringWithUTF8String:"), &c[0]); ns != 0 {
		msgSend1Arg(encoder, GetSel("setLabel:"), ns)
	}
}

// encoderFaultReport formats the per-encoder MTLCommandBufferEncoderInfo list
// from a failed command buffer's error (label + error state for each encoder).
func encoderFaultReport(errObj uintptr) string {
	if errObj == 0 || msgSendCStr == nil {
		return ""
	}
	userInfo := MsgSendNoArgs(errObj, GetSel("userInfo"))
	if userInfo == 0 {
		return ""
	}
	keyName := []byte("MTLCommandBufferEncoderInfoErrorKey\x00")
	key := msgSendCStr(GetClass("NSString"), GetSel("stringWithUTF8String:"), &keyName[0])
	if key == 0 {
		return ""
	}
	arr := msgSend1Arg(userInfo, GetSel("objectForKey:"), key)
	if arr == 0 {
		return ""
	}
	n := int(MsgSendNoArgs(arr, GetSel("count")))
	if n == 0 {
		return ""
	}
	states := []string{"unknown", "completed", "affected", "pending", "faulted"}
	var b strings.Builder
	for i := 0; i < n; i++ {
		info := msgSend1Arg(arr, GetSel("objectAtIndex:"), uintptr(i))
		if info == 0 {
			continue
		}
		label := "<unlabelled>"
		if ls := MsgSendNoArgs(info, GetSel("label")); ls != 0 {
			if c := msgSendNoArgsReturnPtr(ls, GetSel("UTF8String")); c != nil {
				label = cStringToGoString(c)
			}
		}

		st := int(MsgSendNoArgs(info, GetSel("errorState")))
		name := "state?"
		if st >= 0 && st < len(states) {
			name = states[st]
		}
		fmt.Fprintf(&b, " [encoder %q: %s]", label, name)
	}
	return b.String()
}

// cmdBufError returns nil unless buf's status is MTLCommandBufferStatusError
// (5), in which case it builds an error from the buffer's localized description
// and per-encoder fault report, tagged with submission for diagnosis.
func cmdBufError(buf uintptr, submission uint64) error {
	if send0(buf, GetSel("status")) != 5 {
		return nil
	}
	var errMsg string
	if errObj := send0(buf, GetSel("error")); errObj != 0 {
		if desc := send0(errObj, GetSel("localizedDescription")); desc != 0 {

			if cstr := msgSendNoArgsReturnPtr(desc, GetSel("UTF8String")); cstr != nil {
				errMsg = cStringToGoString(cstr)
			}
		}
	}
	return fmt.Errorf("Metal command buffer #%d failed with status=5 error: %s%s",
		submission, errMsg, encoderFaultReport(send0(buf, GetSel("error"))))
}

// waitPending drains and waits on every command buffer committed on this
// stream since the last wait, releasing each and returning the first error seen.
func (ms *MetalStream) waitPending() error {
	ms.mu.Lock()
	bufs := ms.pending
	ms.pending = nil
	first := ms.submitted - uint64(len(bufs))
	ms.lastCmdBuf = 0
	ms.mu.Unlock()

	var firstErr error
	resize := map[*submitBound]struct{}{}
	for i, e := range bufs {
		if err := waitCommandBuffer(e.buf, first+uint64(i)); err != nil {
			if firstErr == nil {
				firstErr = err
			}
			if errors.Is(err, errCommandBufferTimeout) {

				continue
			}
		}
		// Sizing the next submissions from the GPU's own timestamps rather than
		// from how long this wait blocked: the host may arrive here long after
		// the work ran, which would read as a submission that cost nothing and
		// talk the bound up past what the watchdog allows.
		if e.bound != nil {
			if d := cmdBufGPUWindow(e.buf); d > 0 {
				e.bound.observe(e.cmds, d)
				resize[e.bound] = struct{}{}
			}
		}
		if SelRelease != 0 {
			send0(e.buf, SelRelease)
		}
	}
	for b := range resize {
		b.resize()
	}
	return firstErr
}

// errCommandBufferTimeout reports that a command buffer did not complete within
// commandBufferWaitTimeout.
var errCommandBufferTimeout = errors.New("command buffer did not complete")

// commandBufferWaitTimeout bounds how long the host will wait for one command
// buffer. Generous by design -- it is a deadlock guard, not a scheduling knob,
// and it must never fire on legitimately slow work. It is not unbounded
// because the unbounded wait is the exact failure mode this guards against
// (a GPU fault pinning the process at 0% CPU with no way out).
const commandBufferWaitTimeout = 300 * time.Second

// waitCommandBuffer waits for buf to complete, bounded by
// commandBufferWaitTimeout to guard against a GPU-fault deadlock, and
// returns cmdBufError's verdict (or errCommandBufferTimeout on timeout).
func waitCommandBuffer(buf uintptr, submission uint64) error {
	done := make(chan struct{})
	go func() {
		send0(buf, selWaitUntilCompleted)
		close(done)
	}()
	timer := time.NewTimer(commandBufferWaitTimeout)
	defer timer.Stop()
	select {
	case <-done:
		return cmdBufError(buf, submission)
	case <-timer.C:
		return fmt.Errorf("Metal command buffer #%d: %w after %s (GPU appears hung)",
			submission, errCommandBufferTimeout, commandBufferWaitTimeout)
	}
}

func (d *Driver) SynchronizeDevice() error {
	activeStreamsMu.Lock()
	defer activeStreamsMu.Unlock()

	var firstErr error
	for _, s := range activeStreams {
		if s == nil {
			continue
		}
		s.mu.Lock()
		s.commitActiveLocked()
		s.mu.Unlock()
		if err := s.waitPending(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}

func (d *Driver) LoadModule(data []byte) (backend.Module, error) {
	return MetalModule{handle: 0x9000}, nil
}

func (d *Driver) GetFunction(mod backend.Module, name string) (backend.Function, error) {
	if mMod, ok := mod.(MetalModule); ok {
		if mMod.engine != nil {
			handle := mMod.engine.GetKernel(name)
			if handle != 0 {
				selMaxThreads := GetSel("maxTotalThreadsPerThreadgroup")
				maxThreads := int(MsgSendNoArgs(handle, selMaxThreads))
				return MetalFunction{handle: handle, maxThreads: maxThreads}, nil
			}
		} else if mMod.handle == 0x9000 {
			return MetalFunction{handle: stubFunctionHandle, maxThreads: 1024}, nil
		}
	}
	return MetalFunction{handle: 0, maxThreads: 0}, fmt.Errorf("function %s not found", name)
}

// stubFunctionHandle is the placeholder function GetFunction returns for the stub module; launching it does nothing.
const stubFunctionHandle = uintptr(0x9500)

// LaunchKernel dispatches fn (a pipeline state from GetFunction) with gridX*gridY*gridZ threadgroups of blockX*blockY*blockZ
// threads on stream, like cuLaunchKernel. Metal binds buffers first ([[buffer(0..n-1)]]) and scalars after them, so the
// backend.DevicePtr arguments must come before the scalar ones. It used to be an empty stub that reported success without
// running anything (found on Apple hardware: every direct launch left its outputs untouched).
func (d *Driver) LaunchKernel(fn backend.Function, gridX, gridY, gridZ int, blockX, blockY, blockZ int, sharedMemBytes int, stream backend.Stream, args ...any) error {
	if fn == nil || fn.Handle() == 0 {
		return fmt.Errorf("metal LaunchKernel: no function")
	}
	var bufs []backend.DevicePtr
	var scalars []any
	for i, a := range args {
		if p, ok := a.(backend.DevicePtr); ok {
			if len(scalars) > 0 {
				return fmt.Errorf("metal LaunchKernel: buffer argument %d follows a scalar; Metal binds buffers first", i)
			}
			bufs = append(bufs, p)
			continue
		}
		scalars = append(scalars, a)
	}
	if fn.Handle() == stubFunctionHandle { // the placeholder function of the stub module (LoadModule without an engine)
		return nil
	}
	d.launchOnce.Do(func() { d.launcher = NewMSLKernelLoader() })
	var tg []int
	if sharedMemBytes > 0 {
		tg = []int{sharedMemBytes}
	}
	dim := func(v int) uint32 { return uint32(max(v, 1)) }
	return d.launcher.DispatchCompute(fn.Handle(), [3]uint32{dim(gridX), dim(gridY), dim(gridZ)},
		[3]uint32{dim(blockX), dim(blockY), dim(blockZ)}, bufs, scalars, stream, tg...)
}

func (d *Driver) CommitDeferred(stream backend.Stream) error {
	if ms := LookupMetalStream(stream); ms != nil {
		ms.mu.Lock()
		defer ms.mu.Unlock()
		ms.commitActiveLocked()
	}
	return nil
}

// CoreCount returns the cached GPU core count, probing IOKit first and
// falling back to a CPU-count-based heuristic (then 32) if that fails.
func (d *Driver) CoreCount() int {
	if d.coreCount > 0 {
		return d.coreCount
	}

	if n := detectGPUCoreCountIOKit(); n > 0 {
		d.coreCount = n
		return d.coreCount
	}

	d.coreCount = detectAppleGPUCores()
	if d.coreCount <= 0 {
		d.coreCount = 32
	}
	return d.coreCount
}

func detectAppleGPUCores() int {

	cpuCount := runtime.NumCPU()
	if cpuCount >= 16 {
		return 40
	} else if cpuCount >= 12 {
		return 30
	} else if cpuCount >= 10 {
		return 18
	}
	return 10
}

// Close commits and drains all streams, then releases the default queue and device.
func (d *Driver) Close() error {
	d.CommitAllStreams()
	if d.defaultQueue != 0 {
		unregisterDefaultStream(d.defaultQueue)
		msgSendRelease(d.defaultQueue, SelRelease)
		d.defaultQueue = 0
	}
	if d.device != 0 {
		msgSendRelease(d.device, SelRelease)
		d.device = 0
	}
	return nil
}

type MetalIndirectCommandBuffer struct {
	handle uintptr
}

func (m MetalIndirectCommandBuffer) Handle() uintptr {
	return m.handle
}

// Release releases the underlying indirect command buffer's Objective-C handle.
func (m MetalIndirectCommandBuffer) Release() {
	if m.handle != 0 {
		forgetBound(m.handle)
		msgSendRelease(m.handle, SelRelease)
	}
}

func (m MetalIndirectCommandBuffer) CommandAtIndex(index int) backend.PlannedComputeCommand {
	cmd := msgSendICBCommandAtIndex(m.handle, selIndirectComputeCommandAtIndex, uintptr(index))
	if cmd == 0 {
		panic(fmt.Sprintf("CommandAtIndex returned 0 for index %d with icb %x", index, m.handle))
	}
	return MetalIndirectComputeCommand{handle: cmd}
}

type MetalIndirectComputeCommand struct {
	handle uintptr
}

func (m MetalIndirectComputeCommand) SetComputePipelineState(pipeline backend.Function) {
	msgSendSetComputePipelineState(m.handle, selSetComputePipelineState, pipeline.Handle())
}

func (m MetalIndirectComputeCommand) SetKernelBuffer(buffer backend.DevicePtr, offset int64, index int) {
	var bufHandle uintptr
	var bufOffset int64
	if buffer != nil {
		if mptr, ok := buffer.(MetalDevicePtr); ok {
			bufHandle = mptr.buffer
			bufOffset = mptr.offset + offset
		}
	}
	msgSendSetKernelBuffer(m.handle, selSetKernelBuffer, bufHandle, uintptr(bufOffset), uintptr(index))
}

func (m MetalIndirectComputeCommand) ConcurrentDispatchThreadgroups(gridDim [3]uint32, blockDim [3]uint32) {
	grid := [3]uintptr{uintptr(gridDim[0]), uintptr(gridDim[1]), uintptr(gridDim[2])}
	block := [3]uintptr{uintptr(blockDim[0]), uintptr(blockDim[1]), uintptr(blockDim[2])}
	msgSendConcurrentDispatch(m.handle, selConcurrentDispatch, &grid, &block)
}

// SetThreadgroupMemoryLength gives the command length bytes of threadgroup memory at [[threadgroup(index)]], rounded up to
// the 16-byte granularity Metal requires -- the ICB twin of the encoder's setThreadgroupMemoryLength:atIndex: that
// MSLKernelLoader.DispatchCompute issues for a kernel whose scratch is sized per launch.
func (m MetalIndirectComputeCommand) SetThreadgroupMemoryLength(length, index int) {
	msgSendSetTGMem(m.handle, selSetICBThreadgroupMemory, uintptr((length+15)&^15), uintptr(index))
}

func (m MetalIndirectComputeCommand) SetBarrier() {
	if selSetBarrier != 0 {
		MsgSendNoArgs(m.handle, selSetBarrier)
	}
}

func (d *Driver) NewPlannedCommandBuffer(maxCommandCount int) (backend.PlannedCommandBuffer, error) {
	descClass := GetClass("MTLIndirectCommandBufferDescriptor")
	if descClass == 0 {
		return nil, errors.New("failed to get MTLIndirectCommandBufferDescriptor class")
	}
	desc := msgSendNewICBDescriptor(descClass, selNewICBDescriptor)
	if desc == 0 {
		return nil, errors.New("failed to allocate MTLIndirectCommandBufferDescriptor")
	}
	defer msgSendRelease(desc, SelRelease)

	msgSendSetCommandTypes(desc, selSetCommandTypes, 32)
	msgSendSetInheritPipelineState(desc, selSetInheritPipelineState, 0)
	msgSendSetInheritBuffers(desc, selSetInheritBuffers, 0)
	msgSendSetMaxKernelBufferBindCount(desc, selSetMaxKernelBufferBindCount, 31)

	icb := msgSendNewICB(d.device, selNewICB, desc, uintptr(maxCommandCount), 0)
	if icb == 0 {
		return nil, errors.New("failed to create MTLIndirectCommandBuffer")
	}

	return MetalIndirectCommandBuffer{handle: icb}, nil
}

// executeICBRanges replays commands [0,commandCount) of icb, cut into as many
// command buffers as the program's adaptive submission bound asks for -- see
// icbSubmitBound.go for why a whole program in one command buffer is what Metal's
// GPU watchdog kills. It used to be a single executeCommandsInBuffer: call in a
// single buffer, which is still what happens once the bound has grown to cover
// the whole range.
func (ms *MetalStream) executeICBRanges(icb backend.PlannedCommandBuffer, commandCount int, readWrite, readOnly []backend.DevicePtr) error {
	if commandCount <= 0 {
		return nil
	}
	// per is how much of the program one command buffer may carry; 0 is the whole
	// range, which is what this did unconditionally before the watchdog faults
	// described in icbSubmitBound.go. Every command in a compiled ICB already
	// carries its own barrier, so cutting the range across command buffers only
	// adds ordering (buffers on one queue run in order) and cannot reorder work.
	bound := boundFor(icb.Handle())
	per := bound.commandsPerSubmit(commandCount)
	if per <= 0 {
		per = commandCount
	}
	// A buffer still open from a DIFFERENT program is committed first, so the
	// window one buffer reports belongs to one program's commands and the
	// cost-per-command the bound is resized from stays meaningful. A replayed
	// resident program (decode) and a prefill tile each hit the same bound every
	// time and never reach this; a streamed model, which compiles one program per
	// layer, now lands each layer in its own command buffer and pays a commit for
	// it. Worth it either way: Round 129 found that chaining many DIFFERENT ICBs
	// with no sync between them was a real hazard that an unrelated device sync
	// had been masking, and a command buffer per program orders them by
	// construction.
	if ms.activeBound != nil && ms.activeBound != bound {
		ms.commitActiveLocked()
	}
	for start := 0; start < commandCount; start += per {
		n := per
		if start+n > commandCount {
			n = commandCount - start
		}
		if err := ms.encodeICBRange(icb, start, n, readWrite, readOnly); err != nil {
			return err
		}
		ms.activeBound, ms.activeBoundBuf = bound, ms.activeCmdBuf
		ms.activeICBCmds += n
		// Everything but the tail is committed here: the point of the split is
		// that no single command buffer holds the whole program. The tail is left
		// open so the caller's own CommitDeferred / SynchronizeDevice still
		// decides when a replay is submitted, and so a policy that batches
		// several replays into one buffer (ReplayPolicy.CommitEvery) keeps doing
		// that once the bound has grown back to the whole range.
		if start+n < commandCount {
			ms.commitActiveLocked()
		}
	}
	return nil
}

// commitActiveLocked ends the stream's open encoder and commits its command
// buffer, tracking it as pending. ms.mu must be held -- this is CommitDeferred's
// body without the locking, for callers that already hold it.
func (ms *MetalStream) commitActiveLocked() {
	if ms.activeEncoder != 0 {
		send0(ms.activeEncoder, selEndEncoding)
		ms.activeEncoder = 0
	}
	if ms.activeCmdBuf != 0 {
		send0(ms.activeCmdBuf, selCommit)
		ms.trackCommitted(ms.activeCmdBuf)
		ms.activeCmdBuf = 0
	}
}

// encodeICBRange encodes commands [start, start+n) of icb into the stream's
// deferred command buffer, marking readWrite/readOnly resources used first so
// the GPU tracks their hazards. The encoder is labelled with the range it
// replays, which is what names the offending slice when a command buffer faults.
func (ms *MetalStream) encodeICBRange(icb backend.PlannedCommandBuffer, start, n int, readWrite, readOnly []backend.DevicePtr) error {
	if ms.activeCmdBuf == 0 {
		ms.activeCmdBuf = newRetainedCommandBuffer(ms.queue)
		if ms.activeCmdBuf == 0 {
			return errors.New("failed to create command buffer")
		}
	}
	if ms.activeEncoder == 0 {
		ms.activeEncoder = newICBEncoder(ms.activeCmdBuf)
		if ms.activeEncoder == 0 {
			return errors.New("failed to create compute command encoder")
		}

		setEncoderLabel(ms.activeEncoder, fmt.Sprintf("gpuer-icb[%d:%d]", start, n))
	}
	UseResidentBuffers(ms.activeEncoder)
	useResources(ms.activeEncoder, readWrite, mtlUsageReadWrite)
	useResources(ms.activeEncoder, readOnly, mtlUsageRead)
	msgSendExecuteICB(ms.activeEncoder, selExecuteICB, icb.Handle(), uintptr(start), uintptr(n))
	MsgSendNoArgs(ms.activeEncoder, selEndEncoding)
	ms.activeEncoder = 0
	return nil
}

// newRetainedCommandBuffer creates a command buffer on queue with error
// options enabled (falling back to a plain commandBuffer if the descriptor
// path fails) and retains it so it survives past the autorelease pool pop.
func newRetainedCommandBuffer(queue uintptr) uintptr {

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	pool := AutoreleasePoolPush()
	buf := uintptr(0)

	if descClass := GetClass("MTLCommandBufferDescriptor"); descClass != 0 {
		if d := MsgSendNoArgs(MsgSendNoArgs(descClass, GetSel("alloc")), GetSel("init")); d != 0 {
			msgSend1Arg(d, GetSel("setErrorOptions:"), 1)
			buf = msgSend1Arg(queue, GetSel("commandBufferWithDescriptor:"), d)
			msgSendRelease(d, SelRelease)
		}
	}
	if buf == 0 {
		buf = MsgSendNoArgs(queue, selCommandBuffer)
	}
	if buf != 0 {
		if selRetain == 0 {
			selRetain = GetSel("retain")
		}
		if selRetain != 0 {
			send0(buf, selRetain)
		}
	}
	AutoreleasePoolPop(pool)
	return buf
}

// newICBEncoder creates a compute command encoder on cmdBuf for replaying an
// indirect command buffer.
func newICBEncoder(cmdBuf uintptr) uintptr {
	return MsgSendNoArgs(cmdBuf, GetSel("computeCommandEncoder"))
}

func (d *Driver) ExecutePlanned(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	ms := LookupMetalStream(stream)
	if ms == nil {
		return errors.New("invalid stream type")
	}
	ms.mu.Lock()
	defer ms.mu.Unlock()

	if ms.activeCmdBuf == 0 {
		ms.activeCmdBuf = newRetainedCommandBuffer(ms.queue)
		if ms.activeCmdBuf == 0 {
			return errors.New("failed to create command buffer")
		}
	}

	if ms.activeEncoder == 0 {
		ms.activeEncoder = MsgSendNoArgs(ms.activeCmdBuf, GetSel("computeCommandEncoder"))
		if ms.activeEncoder == 0 {
			return errors.New("failed to create compute command encoder")
		}
	}

	UseResidentBuffers(ms.activeEncoder)
	selUseResource := GetSel("useResource:usage:")
	for _, res := range resources {
		if mptr, ok := res.(MetalDevicePtr); ok && mptr.buffer != 0 {
			msgSendUseResource(ms.activeEncoder, selUseResource, mptr.buffer, 3)
		}
	}

	for i := 0; i < commandCount; i++ {
		msgSendExecuteICB(ms.activeEncoder, selExecuteICB, icb.Handle(), uintptr(i), 1)
		if i < commandCount-1 {
			msgSendMemoryBarrier(ms.activeEncoder, selMemoryBarrier, 1)
		}
	}

	MsgSendNoArgs(ms.activeEncoder, selEndEncoding)
	ms.activeEncoder = 0

	return nil
}

// ExecutePlannedBulk executes a pre-recorded PlannedCommandBuffer with
// executeCommandsInBuffer:withRange: calls covering the whole [0,commandCount)
// range -- one of them per command buffer the submission bound asks for, and a
// single one covering everything once that bound has grown to the whole range --
// relying on each command's own PlannedComputeCommand.SetBarrier()
// flag (recorded at compile time — see icb_compile.go's barrierAfter) for
// ordering, instead of ExecutePlanned's per-command loop + manual encoder-level
// memoryBarrierWithScope: between every single command.
//
// SAFE, but ONLY if every command's SetBarrier() is placed on the correct
// side of the dependency (Round 80, then its own follow-up): an initial
// attempt at this method appeared unsafe -- a 2-command dependency read stale
// data even with SetBarrier() called between the two commands. Root cause:
// SetBarrier() means "commands prior to THIS one must complete before this one
// executes" (Apple's doc text for the method, and TestDriver_ExecutePlannedBulk,
// which pins both placements: on the consumer the chain is ordered, on the
// producer the consumer still reads stale data) -- the barrier belongs on the CONSUMER of
// a dependency, not the producer. CompileProgram originally placed it
// on the producer; fixed to place it on the consumer instead (see its
// command-creation loop's comment). With that fix,
// TestICBCompilerFusedLayer_ExecuteBulk (a real 21-op decode layer, not just
// the trivial 2-command probe) passes at cosine >=0.999999 against the
// (since-deleted) persistent on-GPU interpreter this replaced. Kept as a
// separate method from ExecutePlanned (rather than
// changing ExecutePlanned itself) because ExecutePlanned's callers were written and
// validated against its own over-conservative always-barrier behavior and
// may not place SetBarrier() correctly on their own commands — only use this
// for ICBs built by a compiler (like CompileProgram) that is known to
// place barriers on the correct side.
//
// The overhead this fixes is real and well-quantified (Round 80): ExecutePlanned
// pays a separate Objective-C message send for BOTH executeCommandsInBuffer
// AND memoryBarrierWithScope: for every command, regardless of whether that
// command actually needs a barrier — measured at ~11.6us/op marginal cost
// (vs the old persistent-kernel design's own custom spin-wait epoch
// barrier's ~2.3us/op, benchmarked at the time). ExecutePlannedBulk's marginal
// cost for the same trivial payload is ~0.72us/op — cheaper than even that
// spin-wait barrier — and on the real 42-layer fused decode-layer stack this
// becomes a genuine ~13-14% throughput win over the old design (~0.60ms/
// layer vs ~0.70ms/layer, stable across repeated runs), reversing Round 80's
// original finding (with ExecutePlanned, not ExecutePlannedBulk) that the old
// persistent-kernel design won by ~12%.
// MTLResourceUsage bits.
const (
	mtlUsageRead      = uintptr(1) // MTLResourceUsageRead
	mtlUsageReadWrite = uintptr(3) // Read | Write
)

func useResources(encoder uintptr, resources []backend.DevicePtr, usage uintptr) {
	selUseResource := GetSel("useResource:usage:")
	for _, res := range resources {
		if mptr, ok := res.(MetalDevicePtr); ok && mptr.buffer != 0 {
			msgSendUseResource(encoder, selUseResource, mptr.buffer, usage)
		}
	}
}

// ExecutePlannedBulkUsage is ExecutePlannedBulk with separate readWrite/readOnly
// resource lists, so read-only resources are marked with MTLResourceUsageRead
// instead of ReadWrite.
func (d *Driver) ExecutePlannedBulkUsage(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, readWrite, readOnly []backend.DevicePtr) error {
	ms := LookupMetalStream(stream)
	if ms == nil {
		return errors.New("invalid stream type")
	}
	ms.mu.Lock()
	defer ms.mu.Unlock()

	return ms.executeICBRanges(icb, commandCount, readWrite, readOnly)
}

func (d *Driver) ExecutePlannedBulk(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	ms := LookupMetalStream(stream)
	if ms == nil {
		return errors.New("invalid stream type")
	}
	ms.mu.Lock()
	defer ms.mu.Unlock()

	return ms.executeICBRanges(icb, commandCount, resources, nil)
}

// MaxBufferBytes returns the device's maxBufferLength, or 0 if unavailable.
func (d *Driver) MaxBufferBytes() int64 {
	if d == nil || d.device == 0 {
		return 0
	}
	if err := LoadMetalSymbols(); err != nil {
		return 0
	}
	if selMaxBufferLength == 0 {
		return 0
	}
	return int64(MsgSendNoArgs(d.device, selMaxBufferLength))
}

// RecommendedMaxWorkingSetBytes returns the device's recommendedMaxWorkingSetSize,
// or 0 if unavailable.
func (d *Driver) RecommendedMaxWorkingSetBytes() int64 {
	if d == nil || d.device == 0 {
		return 0
	}
	if err := LoadMetalSymbols(); err != nil || selRecMaxWorkingSet == 0 {
		return 0
	}
	return int64(MsgSendNoArgs(d.device, selRecMaxWorkingSet))
}

var _ backend.AllocatedMemoryReporter = (*Driver)(nil)

// AllocatedMemory returns the device's currentAllocatedSize: the bytes of every resource this process holds on the
// device, whichever driver allocated them, since every driver of the process shares the one system default device.
// Other processes do not move it, so a leak shows in it alone. 0 if unavailable.
func (d *Driver) AllocatedMemory() int64 {
	if d == nil || d.device == 0 {
		return 0
	}
	if err := LoadMetalSymbols(); err != nil || selCurrentAllocated == 0 {
		return 0
	}
	return int64(MsgSendNoArgs(d.device, selCurrentAllocated))
}

// ZeroBuffer clears the first n bytes (clamped to the buffer's size) of ptr's
// host-visible contents.
func (d *Driver) ZeroBuffer(ptr backend.DevicePtr, n int64) error {
	mp, ok := ptr.(MetalDevicePtr)
	if !ok {
		return errors.New("ZeroBuffer: not a Metal device pointer")
	}
	if n <= 0 {
		return nil
	}
	if n > mp.size {
		n = mp.size
	}
	base := mp.cpuAddr
	if base == nil {
		base = MsgSendGetContents(mp.buffer, SelContents)
		if base == nil {
			return errors.New("ZeroBuffer: buffer has no host-visible contents")
		}
	}
	clear(unsafe.Slice((*byte)(unsafe.Pointer(uintptr(base)+uintptr(mp.offset))), n))
	return nil
}

// unregisterDefaultStream removes the default stream wrapping the given queue
// so a closed driver does not leave a stale default stream behind.
func unregisterDefaultStream(queue uintptr) {
	activeStreamsMu.Lock()
	defer activeStreamsMu.Unlock()
	for i, stream := range activeStreams {
		if stream != nil && stream.isDefault && stream.queue == queue {
			activeStreams = append(activeStreams[:i], activeStreams[i+1:]...)
			return
		}
	}
}

// Residency of buffers reached only by address.
//
// A kernel argument is made resident by binding it, but a buffer a shader reaches by dereferencing a 64-bit
// gpuAddress (the MoE expert units, whose addresses live in a table) is bound to nothing, so Metal is never told the
// GPU needs it. Such a read does not fault; it returns zeros. Allocations up to one 16 KB page happen to survive it
// because they are suballocated out of ranges that are already resident, which is why the fault only ever showed on
// real expert slabs and never in the small-shape tests.
//
// The buffers registered here are marked with useResource on every encoder this driver opens, so an address-only
// read sees its data whatever the allocation size.
var (
	residentMu  sync.Mutex
	residentSet = map[uintptr]struct{}{}
)

// AddResidentBuffers declares buffers the GPU reaches by address rather than as a kernel argument.
func AddResidentBuffers(ptrs []backend.DevicePtr) {
	residentMu.Lock()
	defer residentMu.Unlock()
	for _, p := range ptrs {
		if mp, ok := p.(MetalDevicePtr); ok && mp.buffer != 0 {
			residentSet[mp.buffer] = struct{}{}
		}
	}
}

// RemoveResidentBuffers drops buffers registered with AddResidentBuffers (call before freeing them).
func RemoveResidentBuffers(ptrs []backend.DevicePtr) {
	residentMu.Lock()
	defer residentMu.Unlock()
	for _, p := range ptrs {
		if mp, ok := p.(MetalDevicePtr); ok {
			delete(residentSet, mp.buffer)
		}
	}
}

// UseResidentBuffers marks every registered buffer used on encoder. Read-only: nothing writes an expert unit from
// the GPU.
func UseResidentBuffers(encoder uintptr) {
	if encoder == 0 {
		return
	}
	residentMu.Lock()
	defer residentMu.Unlock()
	if len(residentSet) == 0 {
		return
	}
	sel := GetSel("useResource:usage:")
	for buf := range residentSet {
		msgSendUseResource(encoder, sel, buf, mtlUsageRead)
	}
}

// AddResidentBuffers implements backend.AddressableResidency.
func (d *Driver) AddResidentBuffers(ptrs []backend.DevicePtr) { AddResidentBuffers(ptrs) }

// RemoveResidentBuffers implements backend.AddressableResidency.
func (d *Driver) RemoveResidentBuffers(ptrs []backend.DevicePtr) { RemoveResidentBuffers(ptrs) }
