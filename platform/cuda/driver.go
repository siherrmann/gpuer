package cuda

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

type CudaDevicePtr struct {
	addr uintptr
	size int64
}

func (p CudaDevicePtr) Uintptr() uintptr {
	return p.addr
}

func (p CudaDevicePtr) Size() int64 {
	return p.size
}

func (p CudaDevicePtr) Offset(offset int64, size int64) backend.DevicePtr {
	return CudaDevicePtr{
		addr: p.addr + intconv.To[uintptr](offset),
		size: size,
	}
}

func (p CudaDevicePtr) RawPointer() uintptr {
	return p.addr
}

type CudaStream struct {
	handle uintptr
}

func (s CudaStream) Handle() uintptr {
	return s.handle
}

type CudaModule struct {
	handle uintptr
}

func (m CudaModule) Handle() uintptr {
	return m.handle
}

// NewCudaModule wraps a raw CUmodule handle as a backend.Module.
func NewCudaModule(handle uintptr) CudaModule {
	return CudaModule{handle: handle}
}

type CudaFunction struct {
	handle uintptr
}

func (f CudaFunction) Handle() uintptr {
	return f.handle
}

// NewCudaFunction wraps a raw CUfunction handle as a backend.Function.
func NewCudaFunction(handle uintptr) CudaFunction {
	return CudaFunction{handle: handle}
}

type Driver struct {
	ctx    uintptr
	device int32
	qos    backend.GPUQoS
	caps   moduleCaps

	modMu      sync.Mutex
	modules    []uintptr                  // every module LoadModule returned; unloaded by Close
	pinned     map[unsafe.Pointer]uintptr // PinHost ranges -> device-visible address
	hostAllocs map[unsafe.Pointer]uintptr // AllocPinned ranges -> size
	execStream backend.Stream             // stream used by ExecutePlanned when the caller passes none
	capStream  uintptr                    // the stream CaptureStream is recording, 0 outside it (see CapturedDispatches)

	othersOnce sync.Once
	others     int64 // VRAM held by other programs when FreeMemory was first asked
}

func NewDriver() *Driver {
	return &Driver{qos: backend.QO_S_BACKGROUND}
}

func (d *Driver) Name() string {
	return "cuda"
}

func (d *Driver) SetQoS(qos backend.GPUQoS) {
	d.qos = qos
}

func (d *Driver) Init() error {
	if err := LoadSymbols(); err != nil {
		return err
	}
	if res := CuInit(0); res != 0 {
		return fmt.Errorf("CuInit failed: code %d", res)
	}
	var device int32
	if res := CuDeviceGet(&device, 0); res != 0 {
		return fmt.Errorf("CuDeviceGet failed: code %d", res)
	}
	d.device = device
	_ = loadExtraSymbols() // optional: events, pinned memory, device attributes, memory info
	if res := CuCtxCreate(&d.ctx, 0, device); res != 0 {
		return fmt.Errorf("CuCtxCreate failed: code %d", res)
	}
	return nil
}

// EnsureCurrent exposes ensureCurrent so other packages (e.g. gpubase) can
// pin the OS thread and make this driver's CUDA context current before
// issuing calls through it.
func (d *Driver) EnsureCurrent() func() { return d.ensureCurrent() }

func (d *Driver) ensureCurrent() func() {
	runtime.LockOSThread()
	if CuCtxSetCurrent != nil && d.ctx != 0 {
		CuCtxSetCurrent(d.ctx)
	}
	return runtime.UnlockOSThread
}

func (d *Driver) Alloc(size int64) (backend.DevicePtr, error) {
	defer d.ensureCurrent()()
	var ptr uintptr
	if res := CuMemAlloc(&ptr, intconv.To[uintptr](size)); res != 0 {
		return nil, fmt.Errorf("CuMemAlloc failed: code %d", res)
	}
	return CudaDevicePtr{addr: ptr, size: size}, nil
}

func (d *Driver) Free(ptr backend.DevicePtr) error {
	if ptr == nil || ptr.Uintptr() == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	if res := CuMemFree(ptr.Uintptr()); res != 0 {
		return fmt.Errorf("CuMemFree failed: code %d", res)
	}
	return nil
}

func (d *Driver) PrewarmMemory(ptr backend.DevicePtr) {}

func (d *Driver) MemcpyH2D(dst backend.DevicePtr, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	res := CuMemcpyH2D(dst.Uintptr(), unsafe.Pointer(&src[0]), uintptr(len(src))) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(src)
	if res != 0 {
		return fmt.Errorf("CuMemcpyH2D failed: code %d", res)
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

	res := CuMemcpyH2DAsync(dst.Uintptr(), unsafe.Pointer(&src[0]), uintptr(len(src)), sh) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(src)
	if res != 0 {
		return fmt.Errorf("CuMemcpyH2DAsync failed: code %d", res)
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
	defer d.ensureCurrent()()
	res := CuMemcpyD2H(unsafe.Pointer(&dst[0]), src.Uintptr(), uintptr(len(dst))) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(dst)
	if res != 0 {
		return fmt.Errorf("CuMemcpyD2H failed: code %d", res)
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

	res := CuMemcpyD2HAsync(unsafe.Pointer(&dst[0]), src.Uintptr(), uintptr(len(dst)), sh) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(dst)
	if res != 0 {
		return fmt.Errorf("CuMemcpyD2HAsync failed: code %d", res)
	}
	return nil
}

func (d *Driver) MemcpyD2D(dst backend.DevicePtr, dstOffset int64, src backend.DevicePtr, srcOffset int64, size int64) error {
	if size == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	if res := CuMemcpyDtoD(dst.Uintptr()+intconv.To[uintptr](dstOffset), src.Uintptr()+intconv.To[uintptr](srcOffset), intconv.To[uintptr](size)); res != 0 {
		return fmt.Errorf("CuMemcpyDtoD failed: code %d", res)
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
	if res := CuMemcpyDtoDAsync(dst.Uintptr()+intconv.To[uintptr](dstOffset), src.Uintptr()+intconv.To[uintptr](srcOffset), intconv.To[uintptr](size), sh); res != 0 {
		return fmt.Errorf("CuMemcpyDtoDAsync failed: code %d", res)
	}
	return nil
}

func (d *Driver) CreateStream() (backend.Stream, error) {
	return d.CreateStreamWithQoS(d.qos)
}

func (d *Driver) CreateStreamWithQoS(qos backend.GPUQoS) (backend.Stream, error) {
	defer d.ensureCurrent()()
	var sh uintptr
	if CuStreamCreateWithPriority != nil && CuCtxGetStreamPriorityRange != nil {
		var least, greatest int32
		if res := CuCtxGetStreamPriorityRange(&least, &greatest); res == 0 {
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
			if res := CuStreamCreateWithPriority(&sh, 0, priority); res == 0 {
				return CudaStream{handle: sh}, nil
			}
		}
	}
	if res := CuStreamCreate(&sh, 0); res != 0 {
		return nil, fmt.Errorf("CuStreamCreate failed: code %d", res)
	}
	return CudaStream{handle: sh}, nil
}

func (d *Driver) DestroyStream(stream backend.Stream) error {
	defer d.ensureCurrent()()
	if res := CuStreamDestroy(stream.Handle()); res != 0 {
		return fmt.Errorf("CuStreamDestroy failed: code %d", res)
	}
	return nil
}

func (d *Driver) SynchronizeDevice() error {
	defer d.ensureCurrent()()
	if res := CuCtxSynchronize(); res != 0 {
		return fmt.Errorf("CuCtxSynchronize failed: code %d", res)
	}
	return nil
}

func (d *Driver) LoadModule(data []byte) (backend.Module, error) {
	if len(data) == 0 {
		return nil, errors.New("empty module data")
	}
	defer d.ensureCurrent()()
	var handle uintptr
	res := CuModuleLoadData(&handle, unsafe.Pointer(&data[0])) // #nosec G103 -- the driver call takes the address of the host buffer
	runtime.KeepAlive(data)
	if res != 0 {
		return nil, fmt.Errorf("CuModuleLoadData failed: code %d", res)
	}
	d.modMu.Lock()
	d.modules = append(d.modules, handle)
	d.modMu.Unlock()
	return CudaModule{handle: handle}, nil
}

func (d *Driver) GetFunction(mod backend.Module, name string) (backend.Function, error) {
	defer d.ensureCurrent()()
	nameBytes := append([]byte(name), 0)
	var fn uintptr
	if res := CuModuleGetFunction(&fn, mod.Handle(), &nameBytes[0]); res != 0 {
		return nil, fmt.Errorf("CuModuleGetFunction failed: code %d", res)
	}
	return CudaFunction{handle: fn}, nil
}

func (d *Driver) LaunchKernel(fn backend.Function, gridX, gridY, gridZ int, blockX, blockY, blockZ int, sharedMemBytes int, stream backend.Stream, args ...any) error {
	defer d.ensureCurrent()()
	n := len(args)
	if n > 32 {
		return fmt.Errorf("exceeded maximum supported kernel arguments (32): got %d", n)
	}

	var argValues [32]uint64
	var argVec4 [32][4]int32
	var argPtrs [32]unsafe.Pointer

	for i, arg := range args {
		switch val := arg.(type) {
		case backend.DevicePtr:
			argValues[i] = uint64(val.Uintptr())
			argPtrs[i] = unsafe.Pointer(&argValues[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case float32:
			argValues[i] = uint64(math.Float32bits(val))
			argPtrs[i] = unsafe.Pointer(&argValues[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case int32:
			argValues[i] = uint64(intconv.Wrap[uint32](val))
			argPtrs[i] = unsafe.Pointer(&argValues[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case uint32:
			argValues[i] = uint64(val)
			argPtrs[i] = unsafe.Pointer(&argValues[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case uint64:
			argValues[i] = val
			argPtrs[i] = unsafe.Pointer(&argValues[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case int64:
			argValues[i] = intconv.Wrap[uint64](val)
			argPtrs[i] = unsafe.Pointer(&argValues[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case int:
			argValues[i] = uint64(intconv.Wrap[uint32](val))
			argPtrs[i] = unsafe.Pointer(&argValues[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		case [4]int32:
			argVec4[i] = val
			argPtrs[i] = unsafe.Pointer(&argVec4[i]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		default:
			return fmt.Errorf("unsupported kernel argument type: %T", arg)
		}
	}

	var kernelParams *unsafe.Pointer
	if n > 0 {
		kernelParams = &argPtrs[0]
	}

	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}

	if res := CuLaunchKernel(fn.Handle(),
		intconv.To[uint32](gridX), intconv.To[uint32](gridY), intconv.To[uint32](gridZ),
		intconv.To[uint32](blockX), intconv.To[uint32](blockY), intconv.To[uint32](blockZ),
		intconv.To[uint32](sharedMemBytes), sh,
		kernelParams, nil); res != 0 {
		return fmt.Errorf("CuLaunchKernel failed: code %d", res)
	}
	return nil
}

func (d *Driver) CommitDeferred(stream backend.Stream) error {
	return nil
}

func (d *Driver) CoreCount() int {
	return 128
}

// Close releases the planned-execution stream, unpins and frees all pinned
// host memory, unloads every loaded module, and destroys the CUDA context.
func (d *Driver) Close() error {
	if d.ctx == 0 {
		return nil
	}
	defer d.ensureCurrent()()
	d.releasePlanStream()
	d.unpinAll()
	d.freeAllPinnedAllocs()
	d.modMu.Lock()
	mods := d.modules
	d.modules = nil
	d.modMu.Unlock()
	if CuModuleUnload != nil {
		for _, m := range mods {
			CuModuleUnload(m)
		}
	}
	var err error
	if CuCtxDestroy != nil {
		if res := CuCtxDestroy(d.ctx); res != 0 {
			err = fmt.Errorf("CuCtxDestroy failed: code %d", res)
		}
	}
	d.ctx = 0
	return err
}

// RawCPUPointer has no CPU-addressable backing for a device pointer on CUDA;
// GPU memory is never host-mapped here.
func (d *Driver) RawCPUPointer(ptr backend.DevicePtr) unsafe.Pointer {
	return nil
}

// NeedsPointerArgICBKernels reports that CUDA's planned-buffer kernels take
// device addresses as plain pointer arguments (see plannedCommandBuffer.go),
// not Metal-style bound-buffer indices.
func (d *Driver) NeedsPointerArgICBKernels() bool { return true }
