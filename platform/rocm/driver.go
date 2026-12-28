package rocm

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 63 // hipDeviceAttributeMultiprocessorCount of the HIP runtime
)

// captureMu is the process-wide guard between graph capture (see
// plannedCommandBuffer.go's buildOrGetGraphExec) and every BLOCKING,
// host-synchronizing HIP call this package makes (MemcpyH2D/MemcpyD2H/
// MemcpyD2D's synchronous forms, SynchronizeDevice) -- across EVERY
// *Driver instance in the process, not just the one doing the capturing.
//
// This exists because HIP's own documented capture-mode isolation did not
// hold on real hardware. hipStreamCaptureModeThreadLocal is supposed to
// confine "no synchronous ops" to the capturing thread's OWN other
// streams, leaving a completely independent Driver (its own hipCtx_t, its
// own stream -- see this package's own per-Driver isolation) free to run
// its own blocking calls concurrently. A real, controlled test (one
// Driver capturing an LLM decode graph, a second, independent Driver
// doing an ordinary TTS audio readback, both in one process) still hit
// hipErrorStreamCaptureImplicit (code 906) with thread-local mode
// correctly in place and correctly scoped to the capturing goroutine's
// own OS thread (see buildOrGetGraphExec's own doc comment) -- meaning
// this ROCm build's actual capture-mode semantics are coarser than CUDA's
// documentation describes, not a bug in how this driver uses them.
//
// So this package no longer trusts HIP's own capture-mode isolation at
// all: an explicit RWMutex guarantees it instead, correctly regardless of
// what the underlying driver actually does. The capture window itself is
// brief (recording, not replay -- HipGraphLaunch, the actual per-token/
// per-layer replay call, is never bracketed by Begin/EndCapture and so
// never blocks on this), so the write-lock's cost is paid once per
// distinct command-buffer shape, not on every call.
var captureMu sync.RWMutex

type RocmDevicePtr struct {
	addr uintptr
	size int64
}

func (p RocmDevicePtr) Uintptr() uintptr {
	return p.addr
}

func (p RocmDevicePtr) Size() int64 {
	return p.size
}

func (p RocmDevicePtr) Offset(offset int64, size int64) backend.DevicePtr {
	return RocmDevicePtr{
		addr: p.addr + intconv.To[uintptr](offset),
		size: size,
	}
}

func (p RocmDevicePtr) RawPointer() uintptr {
	return p.addr
}

// NewRocmDevicePtr wraps a raw HIP device address and size as a RocmDevicePtr.
func NewRocmDevicePtr(addr uintptr, size int64) RocmDevicePtr {
	return RocmDevicePtr{addr: addr, size: size}
}

type RocmStream struct {
	handle uintptr
}

func (s RocmStream) Handle() uintptr {
	return s.handle
}

type RocmModule struct {
	handle uintptr
}

func (m RocmModule) Handle() uintptr {
	return m.handle
}

// NewRocmModule wraps a loaded hipModule_t handle as a RocmModule.
func NewRocmModule(handle uintptr) RocmModule {
	return RocmModule{handle: handle}
}

type RocmFunction struct {
	name   string
	handle uintptr
}

func (f RocmFunction) Handle() uintptr {
	return f.handle
}

// NewRocmFunction wraps a resolved hipFunction_t handle as a RocmFunction.
func NewRocmFunction(name string, handle uintptr) RocmFunction {
	return RocmFunction{name: name, handle: handle}
}

type Driver struct {
	ctx    uintptr
	device int32
	qos    backend.GPUQoS

	modMu      sync.Mutex
	modules    []uintptr                  // every module LoadModule returned; unloaded by Close
	pinned     map[unsafe.Pointer]uintptr // host ranges registered by PinHost -> their GPU VA
	streams    map[uintptr]struct{}       // streams from CreateStream not yet destroyed (Close destroys the rest)
	hostAllocs map[unsafe.Pointer]uintptr // ranges from AllocPinned (hipHostMalloc) -> size, freed on Close
	mappedHost map[uintptr]unsafe.Pointer // GPU VA of a range from MapHost -> its host address, until UnmapHost

	execStream backend.Stream // stream planned buffers run on when the caller passes none (see planStream)
	capStream  uintptr        // the stream CaptureStream is recording, 0 outside it (see CapturedDispatches)

	othersOnce sync.Once
	others     int64 // VRAM held by other programs when FreeMemory was first asked
}

func NewDriver() *Driver {
	return &Driver{qos: backend.QO_S_BACKGROUND}
}

func (d *Driver) Name() string {
	return "rocm"
}

func (d *Driver) SetQoS(qos backend.GPUQoS) {
	d.qos = qos
}

func (d *Driver) Init() error {
	if err := LoadSymbols(); err != nil {
		return err
	}

	if res := HipInit(0); res != 0 {
		return fmt.Errorf("HipInit failed: code %d", res)
	}

	device, err := selectBestDevice()
	if err != nil {
		return err
	}
	d.device = device

	if HipSetDevice != nil {
		if res := HipSetDevice(device); res != 0 {
			return fmt.Errorf("HipSetDevice failed: code %d", res)
		}
	}

	if res := HipCtxCreate(&d.ctx, 0, device); res != 0 {
		return fmt.Errorf("HipCtxCreate failed: code %d", res)
	}

	return nil
}

// EnsureCurrent is the exported form of ensureCurrent: it locks the calling goroutine to its OS
// thread and makes d.device current, returning the unlock to call when done.
func (d *Driver) EnsureCurrent() func() { return d.ensureCurrent() }

func (d *Driver) ensureCurrent() func() {
	runtime.LockOSThread()
	if HipSetDevice != nil {
		HipSetDevice(d.device)
	}
	return runtime.UnlockOSThread
}

func (d *Driver) Alloc(size int64) (backend.DevicePtr, error) {
	defer d.ensureCurrent()()
	var ptr uintptr
	if res := HipMalloc(&ptr, intconv.To[uintptr](size)); res != 0 {
		return nil, fmt.Errorf("HipMalloc failed: code %d", res)
	}
	return RocmDevicePtr{addr: ptr, size: size}, nil
}

func (d *Driver) Free(ptr backend.DevicePtr) error {
	if ptr == nil || ptr.Uintptr() == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	if res := HipFree(ptr.Uintptr()); res != 0 {
		return fmt.Errorf("HipFree failed: code %d", res)
	}
	return nil
}

func (d *Driver) PrewarmMemory(ptr backend.DevicePtr) {}

func (d *Driver) MemcpyH2D(dst backend.DevicePtr, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	captureMu.RLock()
	defer captureMu.RUnlock()
	defer d.ensureCurrent()()
	res := HipMemcpyH2D(dst.Uintptr(), unsafe.Pointer(&src[0]), uintptr(len(src))) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(src)
	if res != 0 {
		return fmt.Errorf("HipMemcpyH2D failed: code %d", res)
	}
	return nil
}

func (d *Driver) MemcpyH2DAsync(dst backend.DevicePtr, src []byte, stream backend.Stream) error {
	if len(src) == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}
	var pinner runtime.Pinner
	pinner.Pin(&src[0])
	defer pinner.Unpin()

	res := HipMemcpyH2DAsync(dst.Uintptr(), unsafe.Pointer(&src[0]), uintptr(len(src)), sh) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(src)
	if res != 0 {
		return fmt.Errorf("HipMemcpyH2DAsync failed: code %d", res)
	}
	return nil
}

func (d *Driver) MemcpyD2H(dst []byte, src backend.DevicePtr) error {
	return d.MemcpyD2HDirect(dst, src)
}

func (d *Driver) MemcpyD2HDirect(dst []byte, src backend.DevicePtr) error {
	if len(dst) == 0 {
		return nil
	}
	captureMu.RLock()
	defer captureMu.RUnlock()
	defer d.ensureCurrent()()
	res := HipMemcpyD2H(unsafe.Pointer(&dst[0]), src.Uintptr(), uintptr(len(dst))) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(dst)
	if res != 0 {
		return fmt.Errorf("HipMemcpyD2H failed: code %d", res)
	}
	return nil
}

func (d *Driver) MemcpyD2HAsync(dst []byte, src backend.DevicePtr, stream backend.Stream) error {
	if len(dst) == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}
	var pinner runtime.Pinner
	pinner.Pin(&dst[0])
	defer pinner.Unpin()

	res := HipMemcpyD2HAsync(unsafe.Pointer(&dst[0]), src.Uintptr(), uintptr(len(dst)), sh) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(dst)
	if res != 0 {
		return fmt.Errorf("HipMemcpyD2HAsync failed: code %d", res)
	}
	return nil
}

func (d *Driver) MemcpyD2D(dst backend.DevicePtr, dstOffset int64, src backend.DevicePtr, srcOffset int64, size int64) error {
	if size == 0 {
		return nil
	}
	captureMu.RLock()
	defer captureMu.RUnlock()
	defer d.ensureCurrent()()
	if res := HipMemcpyDtoD(dst.Uintptr()+intconv.To[uintptr](dstOffset), src.Uintptr()+intconv.To[uintptr](srcOffset), intconv.To[uintptr](size)); res != 0 {
		return fmt.Errorf("HipMemcpyDtoD failed: code %d", res)
	}
	return nil
}

func (d *Driver) MemcpyD2DAsync(dst backend.DevicePtr, dstOffset int64, src backend.DevicePtr, srcOffset int64, size int64, stream backend.Stream) error {
	if size == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}
	if res := HipMemcpyDtoDAsync(dst.Uintptr()+intconv.To[uintptr](dstOffset), src.Uintptr()+intconv.To[uintptr](srcOffset), intconv.To[uintptr](size), sh); res != 0 {
		return fmt.Errorf("HipMemcpyDtoDAsync failed: code %d", res)
	}
	return nil
}

func (d *Driver) CreateStream() (backend.Stream, error) {
	return d.CreateStreamWithQoS(d.qos)
}

func (d *Driver) CreateStreamWithQoS(qos backend.GPUQoS) (backend.Stream, error) {
	defer d.ensureCurrent()()
	var sh uintptr
	if HipStreamCreateWithPriority != nil && HipDeviceGetStreamPriorityRange != nil {
		var least, greatest int32
		if res := HipDeviceGetStreamPriorityRange(&least, &greatest); res == 0 {
			var priority int32
			switch qos {
			case backend.QO_S_BACKGROUND:
				priority = least
			case backend.QO_S_DEFAULT:
				priority = 0
			case backend.QO_S_HIGH:
				priority = greatest
			default:
				priority = least
			}
			if res := HipStreamCreateWithPriority(&sh, 0, priority); res == 0 {
				d.streamMade(sh)
				return RocmStream{handle: sh}, nil
			}
		}
	}
	if res := HipStreamCreate(&sh); res != 0 {
		return nil, fmt.Errorf("HipStreamCreate failed: code %d", res)
	}
	d.streamMade(sh)
	return RocmStream{handle: sh}, nil
}

func (d *Driver) DestroyStream(stream backend.Stream) error {
	defer d.ensureCurrent()()
	if !d.streamKilled(stream.Handle()) {
		return nil // already destroyed (by this call or by Close)
	}
	if res := HipStreamDestroy(stream.Handle()); res != 0 {
		return fmt.Errorf("HipStreamDestroy failed: code %d", res)
	}
	return nil
}

func (d *Driver) SynchronizeDevice() error {
	captureMu.RLock()
	defer captureMu.RUnlock()
	defer d.ensureCurrent()()
	if res := HipDeviceSynchronize(); res != 0 {
		return fmt.Errorf("HipDeviceSynchronize failed: code %d", res)
	}
	return nil
}

func (d *Driver) LoadModule(data []byte) (backend.Module, error) {
	if len(data) == 0 {
		return nil, errors.New("empty module data")
	}
	defer d.ensureCurrent()()
	mh, err := unbundleAndLoad(func(obj []byte) (int, uintptr) {
		var h uintptr
		res := HipModuleLoadData(&h, unsafe.Pointer(&obj[0])) // #nosec G103 -- the driver call takes the address of the host buffer
		return res, h
	}, data)
	if err != nil {
		return nil, err
	}
	d.modMu.Lock()
	d.modules = append(d.modules, mh)
	d.modMu.Unlock()
	return RocmModule{handle: mh}, nil
}

// GetFunction resolves a kernel by name from a loaded module via HipModuleGetFunction.
func (d *Driver) GetFunction(mod backend.Module, name string) (backend.Function, error) {
	if mod == nil {
		return nil, errors.New("nil module")
	}
	defer d.ensureCurrent()()
	var fh uintptr
	res := HipModuleGetFunction(&fh, mod.Handle(), name)
	if HipGetLastError != nil {
		HipGetLastError()
	}
	if res != 0 {
		return nil, fmt.Errorf("HipModuleGetFunction failed: code %d", res)
	}
	return RocmFunction{name: name, handle: fh}, nil
}

func (d *Driver) LaunchKernel(fn backend.Function, gridX, gridY, gridZ int, blockX, blockY, blockZ int, sharedMemBytes int, stream backend.Stream, args ...any) error {
	if fn == nil {
		return errors.New("nil function")
	}
	rFn, ok := fn.(RocmFunction)
	if !ok {
		return errors.New("invalid function type")
	}
	defer d.ensureCurrent()()

	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}

	kernelArgs := make([]unsafe.Pointer, len(args))
	for i, arg := range args {
		switch v := arg.(type) {
		case backend.DevicePtr:
			addr := v.Uintptr()
			kernelArgs[i] = unsafe.Pointer(&addr) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case int32:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case uint32:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case int:
			v32 := intconv.Wrap[int32](v)
			kernelArgs[i] = unsafe.Pointer(&v32) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case uint64:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case float32:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case bool:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case string:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case [4]int32:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case []int32:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case []backend.DevicePtr:
			kernelArgs[i] = unsafe.Pointer(&v) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case nil:
			var nullAddr uintptr = 0
			kernelArgs[i] = unsafe.Pointer(&nullAddr) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		default:
			return fmt.Errorf("unsupported kernel argument type: %T", arg)
		}
	}

	var argsPtr unsafe.Pointer
	if len(kernelArgs) > 0 {
		argsPtr = unsafe.Pointer(&kernelArgs[0]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
	}

	if res := HipModuleLaunchKernel(rFn.handle, gridX, gridY, gridZ, blockX, blockY, blockZ, sharedMemBytes, sh, argsPtr, nil); res != 0 {
		return fmt.Errorf("HipModuleLaunchKernel failed: code %d", res)
	}
	return nil
}

func (d *Driver) CommitDeferred(stream backend.Stream) error {
	return nil
}

// hipDeviceAttributeMultiprocessorCount's ordinal. A manual count against
// the installed HIP SDK 7.2 header gave 64 and was WRONG (off by one) —
// confirmed by compiling and running a one-line host program that prints
// `(int)hipDeviceAttributeMultiprocessorCount` against the real header
// (HipDeviceGetAttribute(&cus, 64, 0) returned hipErrorInvalidValue on real
// hardware). The real value, from that program's output, is 63.

func (d *Driver) CoreCount() int {
	if HipDeviceGetAttribute == nil {
		return 96
	}
	defer d.ensureCurrent()()
	var cus int32
	if res := HipDeviceGetAttribute(&cus, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d.device); res != 0 || cus <= 0 {
		return 96
	}
	return int(cus)
}

// selectBestDevice picks the HIP device ordinal with the most compute units, falling back to
// device 0 if no device's attribute query succeeds.
func selectBestDevice() (int32, error) {
	count := int32(1)
	if HipGetDeviceCount != nil {
		var n int32
		if res := HipGetDeviceCount(&n); res == 0 && n > 0 {
			count = n
		}
	}

	var best int32
	bestCUs := int32(-1)
	for i := int32(0); i < count; i++ {
		var dev int32
		if res := HipDeviceGet(&dev, i); res != 0 {
			continue
		}
		cus := int32(0)
		if HipDeviceGetAttribute != nil {
			HipDeviceGetAttribute(&cus, HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev)
		}
		if cus > bestCUs {
			bestCUs = cus
			best = dev
		}
	}
	if bestCUs < 0 {
		return 0, fmt.Errorf("HipDeviceGet failed for every device ordinal in [0,%d)", count)
	}
	return best, nil
}

// Close synchronizes the device, unpins and frees pinned host memory, destroys any still-live
// streams and loaded modules, and destroys the HIP context.
func (d *Driver) Close() error {
	if d.ctx == 0 && len(d.modules) == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	if HipDeviceSynchronize != nil {
		HipDeviceSynchronize()
	}
	d.unpinAll()
	d.freeAllPinnedAllocs()
	d.destroyLiveStreams()
	d.modMu.Lock()
	if d.execStream != nil && HipStreamDestroy != nil {
		HipStreamDestroy(d.execStream.Handle())
		d.execStream = nil
	}
	mods := d.modules
	d.modules = nil
	d.modMu.Unlock()
	if HipModuleUnload != nil {
		for _, m := range mods {
			HipModuleUnload(m)
		}
	}
	if d.ctx != 0 && HipCtxDestroy != nil {
		if res := HipCtxDestroy(d.ctx); res != 0 {
			return fmt.Errorf("HipCtxDestroy failed: code %d", res)
		}
	}
	d.ctx = 0
	return nil
}

func (d *Driver) ExecutePlanned(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	defer d.ensureCurrent()()
	return executePlannedCommon(icb, commandCount, d.planStream(stream))
}

func (d *Driver) ExecutePlannedBulk(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	defer d.ensureCurrent()()
	return executePlannedCommon(icb, commandCount, d.planStream(stream))
}

// planStream returns stream if it is non-nil and has a real handle, otherwise lazily creates and
// caches a dedicated stream on the Driver for planned-buffer execution.
func (d *Driver) planStream(stream backend.Stream) backend.Stream {
	if stream != nil && stream.Handle() != 0 {
		return stream
	}
	d.modMu.Lock()
	defer d.modMu.Unlock()
	if d.execStream == nil {
		if HipStreamCreate == nil {
			return stream
		}
		var sh uintptr
		if res := HipStreamCreate(&sh); res != 0 {
			return stream
		}
		d.execStream = RocmStream{handle: sh}
	}
	return d.execStream
}

// RawCPUPointer has no CPU-addressable backing for a device pointer on ROCm; GPU memory is never
// host-mapped here.
func (d *Driver) RawCPUPointer(ptr backend.DevicePtr) unsafe.Pointer {
	return nil
}

// NeedsPointerArgICBKernels reports that ROCm's planned-buffer kernels take device addresses as
// plain pointer arguments (see captureCommands), not Metal-style bound-buffer indices.
func (d *Driver) NeedsPointerArgICBKernels() bool { return true }

// hipDeviceAttributeComputeCapabilityMajor's ordinal (verified against the
// ROCm 7.2 header with a host program; RDNA4/gfx12 reports major 12).

// WideBatchGrid reports the batch-row threshold above which batched kernels switch to the
// wide-grid launch shape.
func (d *Driver) WideBatchGrid() int { return 64 }

// DenseAttentionWMMA reports that the matrix-unit dense attention kernels are available: gfx12 only.
func (d *Driver) DenseAttentionWMMA() bool { return d.GEMMRowsPerBlock() == 256 }

// PLEProjWMMA reports that the matrix-unit per-layer-embedding projection kernel is available:
// gfx12 only.
func (d *Driver) PLEProjWMMA() bool { return d.GEMMRowsPerBlock() == 256 }

// FlashPrefillWMMA reports that the matrix-unit flash-attention prefill kernels are available:
// gfx12 only.
func (d *Driver) FlashPrefillWMMA() bool { return d.GEMMRowsPerBlock() == 256 }

// MoEWMMA reports the matrix-unit expert GEMMs (moe_*_wmma_<format>_icb_kernel, 128 pairs of an expert per block) used for the
// prefill tiles of routed-expert models.
func (d *Driver) MoEWMMA() bool { return d.GEMMRowsPerBlock() == 256 }

// MoECaps reports that this backend has every routed-expert kernel (shaders/moe.hip).
func (d *Driver) MoECaps() backend.MoECaps { return backend.MoEAllCaps() }

// StreamKernels reports the kernels of core/engine/program/streams.go (shaders/streams.hip): residual streams, the
// delta product and attention over selected tokens.
func (d *Driver) StreamKernels() bool { return true }

// Conv2DWMMA reports that the matrix-unit 2D convolution kernels are available: gfx12 only.
func (d *Driver) Conv2DWMMA() bool { return d.GEMMRowsPerBlock() == 256 }

// GEMMRowsPerBlock returns 256 on gfx12 (RDNA4, matrix-unit kernels tile 256 rows per block) and
// 64 on every other GPU generation.
func (d *Driver) GEMMRowsPerBlock() int {
	const hipDeviceAttributeComputeCapabilityMajor = 23
	if HipDeviceGetAttribute == nil {
		return 64
	}
	defer d.ensureCurrent()()
	var major int32
	if res := HipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, d.device); res == 0 && major == 12 {
		return 256
	}
	return 64
}

// PadRowSkip reports that the recurrent (DeltaNet) kernels, the KV store and the
// attention kernels treat a row whose position is negative as padding: no state
// is advanced, nothing is stored, nothing is read. A batched prefill of rows of
// different lengths pads the shorter ones with such rows rather than repeating
// their last token, which advanced a recurrent layer's state once more for every
// padded row. Drivers whose kernels do not know the marker do not report it, and
// the caller falls back to repeating the last token.
func (d *Driver) PadRowSkip() bool { return true }

// TreeAttention reports that the batched KV store and decode attention kernels
// implement tree verification (state[14] != 0: seqPos carries position, KV slot and
// an ancestor mask per row) and that kv_tree_compact_kernel exists, so a draft tree
// can be verified in one pass.
func (d *Driver) TreeAttention() bool { return true }

// PLEProjGEMV reports that ple_proj_gemv_icb_kernel (shaders/ple_gemv.hip, fp32 per-layer-embedding
// projection that streams the weights once for up to 16 rows) is available. Platforms
// without it use the scalar ple_update_batched kernel.
func (d *Driver) PLEProjGEMV() bool { return true }

// DenseGEMVRowBlocks reports that the small-batch dense / bf16 / fp16 GEMV kernels
// (gemv_batched_f32, gemv_batched_bf16, gemv_batched_f16 in shaders/matmul.hip) use the
// row-block launch shape: grid = outDim blocks of 256 threads for outDim < 2048 (the threads of
// a block split one row's K range), else grid = ceil(outDim / 8) (a wave per row).
func (d *Driver) DenseGEMVRowBlocks() bool { return true }
