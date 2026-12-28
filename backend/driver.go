package backend

import (
	"errors"
	"fmt"
	"strings"
	"unsafe"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

const (
	QO_S_BACKGROUND GPUQoS = iota // lowest priority, yields to the user interface
	QO_S_DEFAULT                  // the priority of the process
	QO_S_HIGH                     // highest priority, for a foreground run
)

// DevicePtr represents a pointer to a memory buffer on the GPU.
type DevicePtr interface {
	// Uintptr returns the raw pointer address, which can be passed to GPU libraries.
	Uintptr() uintptr
	// Size returns the size of the allocated memory block in bytes.
	Size() int64
	// Offset returns a new DevicePtr pointing to a sub-range within the existing buffer.
	Offset(offset int64, size int64) DevicePtr
	// RawPointer returns the physical memory virtual address on unified memory / GPU.
	RawPointer() uintptr
}

// GPUQoS represents the hardware compute queue quality of service / execution priority.
type GPUQoS int

func (q GPUQoS) String() string {
	switch q {
	case QO_S_BACKGROUND:
		return "background"
	case QO_S_DEFAULT:
		return "default"
	case QO_S_HIGH:
		return "high"
	default:
		return "background"
	}
}

func ParseGPUQoS(name string) (GPUQoS, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "background":
		return QO_S_BACKGROUND, nil
	case "default":
		return QO_S_DEFAULT, nil
	case "high":
		return QO_S_HIGH, nil
	default:
		return QO_S_BACKGROUND, fmt.Errorf("unknown gpu-qos: %q (expected background, default, or high)", name)
	}
}

// Stream represents an execution stream (e.g. CUDA stream, Metal command queue, ROCm stream)
// used to queue asynchronous GPU tasks.
type Stream interface {
	// Handle returns the underlying raw pointer or handle to the stream/command queue.
	Handle() uintptr
}

// Module represents a loaded GPU program (e.g. compiled PTX or Metal Library).
type Module interface {
	// Handle returns the underlying pointer or handle to the module.
	Handle() uintptr
}

// Function represents a compiled shader/kernel function ready to be launched.
type Function interface {
	// Handle returns the underlying pointer or handle to the function.
	Handle() uintptr
}

// PlannedCommandBuffer represents a GPU-encoded buffer of commands.
type PlannedCommandBuffer interface {
	Handle() uintptr
	CommandAtIndex(index int) PlannedComputeCommand
}

// PlannedComputeCommand represents a single pre-recorded compute dispatch command.
type PlannedComputeCommand interface {
	SetComputePipelineState(pipeline Function)
	SetKernelBuffer(buffer DevicePtr, offset int64, index int)
	ConcurrentDispatchThreadgroups(gridDim [3]uint32, blockDim [3]uint32)
	SetBarrier()
}

// DriverContext encapsulates the GPU driver, the active stream, and the context step position.
type DriverContext struct {
	Driver        GPUDriver
	Stream        Stream
	StartPos      int
	MaxSeqLen     int
	SlidingWindow int
	KVQuantType   QuantType
	NumKVHeads    int
}

// ErrBatchUnsupported is how a driver says it has no pre-encoded replay
// primitive. Callers test for it with errors.Is and fall back, instead of
// having to know which backend they are on -- and instead of a driver
// returning nil from a batch call it never performed, which reports success
// for uncomputed output.
var ErrBatchUnsupported = errors.New("backend has no batched replay primitive")

// GPUDriver defines the common interface for memory allocation, asynchronous memory transfers,
// stream management, and custom kernel launching across CUDA, Metal, ROCm, and Mock platforms.
type GPUDriver interface {
	// Name returns the platform name (e.g. "cuda", "metal", "rocm", "mock").
	Name() string

	// Init initializes the driver. It must be safe to call multiple times.
	Init() error

	// SetQoS configures the execution quality of service / priority level for new streams.
	SetQoS(qos GPUQoS)

	// Alloc allocates memory of the specified size (in bytes) on the GPU device.
	Alloc(size int64) (DevicePtr, error)

	// Free deallocates a previously allocated memory block.
	Free(ptr DevicePtr) error

	// MemcpyH2D copies data synchronously from Host memory to Device memory:
	// the call blocks until the bytes have landed in dst.
	//
	// "Synchronous" describes only the copy itself, NOT its ordering
	// against other work already enqueued on the device. On a backend
	// where GPU dispatches are recorded into a deferred/batched command
	// buffer that is not yet committed (Metal's MathEngine dispatch path,
	// see gpuer/core/engine/eagerOps.go), a kernel that has been dispatched but
	// not yet run can still be waiting to READ or WRITE dst when this call
	// returns -- MemcpyH2D does not drain that work first or after. A
	// caller that reuses a buffer across steps (a KV cache seeded once,
	// then read every step; a per-frame input buffer written before each
	// step's kernels run) and needs this write to be strictly before or
	// after a specific dispatch must call SynchronizeDevice itself around
	// the upload. See modelrunner/modalities/tts/transformer.go's SeedKV
	// and flowlm.go's uploadNoise for the two directions of this hazard
	// found in production, and this package's MemcpyD2D doc comment for
	// the blit version of the same trap.
	MemcpyH2D(dst DevicePtr, src []byte) error

	// MemcpyH2DAsync copies data asynchronously from Host memory to Device memory on the specified stream.
	MemcpyH2DAsync(dst DevicePtr, src []byte, stream Stream) error

	// MemcpyD2H copies data synchronously from Device memory to Host memory:
	// unlike MemcpyH2D above, implementations are expected to drain
	// in-flight/uncommitted work on the device before reading src, so the
	// bytes returned reflect every dispatch issued before this call (the
	// Metal implementation does this via SynchronizeDevice).
	MemcpyD2H(dst []byte, src DevicePtr) error

	// MemcpyD2HDirect copies data directly from Device memory to Host memory without triggering a full device synchronization barrier.
	MemcpyD2HDirect(dst []byte, src DevicePtr) error

	// MemcpyD2HAsync copies data asynchronously from Device memory to Host memory on the specified stream.
	MemcpyD2HAsync(dst []byte, src DevicePtr, stream Stream) error

	// MemcpyD2D copies data synchronously from one Device memory block to
	// another: implementations must drain in-flight/uncommitted work on
	// the device before reading src, exactly like MemcpyD2H.
	//
	// This was NOT always true on Metal: an earlier version built and
	// committed its own private command buffer on the driver's default
	// queue and waited only for that buffer, so a kernel still sitting in
	// a caller's own deferred/uncommitted command buffer (the normal shape
	// of a MathEngine dispatch, see gpuer/core/engine/eagerOps.go) had not
	// necessarily even been submitted to the GPU yet, let alone finished
	// -- the blit would then deterministically read pre-kernel memory.
	// This corrupted modelrunner's TTS transformer's KV cache in exactly
	// this shape (a kernel wrote K, RoPE rotated it in place, and a
	// MemcpyD2D into the cache read it before RoPE had even been
	// committed). Fixed by draining the device first, like MemcpyD2H
	// always did; see platform/metal/driver.go's MemcpyD2D and
	// tests/shaders/memcpyOrdering_test.go for the regression test.
	MemcpyD2D(dst DevicePtr, dstOffset int64, src DevicePtr, srcOffset int64, size int64) error

	// MemcpyD2DAsync copies data asynchronously from one Device memory block to another on the specified stream.
	MemcpyD2DAsync(dst DevicePtr, dstOffset int64, src DevicePtr, srcOffset int64, size int64, stream Stream) error

	// CreateStream creates a new execution stream on the device using default/configured QoS.
	CreateStream() (Stream, error)

	// CreateStreamWithQoS creates a new execution stream with an explicit QoS level.
	CreateStreamWithQoS(qos GPUQoS) (Stream, error)

	// PrewarmMemory touches pages across parallel worker threads to eliminate MMU page fault stalls.
	PrewarmMemory(ptr DevicePtr)

	// DestroyStream destroys an execution stream.
	DestroyStream(stream Stream) error

	// SynchronizeDevice blocks the caller until all tasks on the device have finished.
	SynchronizeDevice() error

	// LoadModule loads a GPU module (compiled shader code like PTX or Metal metallib/MSL).
	LoadModule(data []byte) (Module, error)

	// GetFunction retrieves a shader function from a loaded module.
	GetFunction(mod Module, name string) (Function, error)

	// LaunchKernel launches a GPU kernel function asynchronously on the given stream.
	// Arguments can be DevicePtr, numeric types, or raw pointers.
	LaunchKernel(fn Function, gridX, gridY, gridZ int, blockX, blockY, blockZ int, sharedMemBytes int, stream Stream, args ...any) error

	// CommitDeferred commits any pending deferred command buffers on the stream.
	CommitDeferred(stream Stream) error

	// CoreCount returns the number of physical compute units (Cores on Metal, SMs on CUDA, CUs on ROCm).
	CoreCount() int

	// ExecutePlanned executes a pre-recorded PlannedCommandBuffer asynchronously.
	ExecutePlanned(icb PlannedCommandBuffer, commandCount int, stream Stream, resources []DevicePtr) error

	// ExecutePlannedBulk executes commands [0,commandCount) of a pre-recorded
	// PlannedCommandBuffer in ONE range-execute call, relying on each
	// command's own SetBarrier() for ordering instead of a manual full
	// barrier after every command (see ExecutePlanned) — the fast, correctness-
	// verified replay path CompileProgram's compiled output is
	// designed for (~3-4x cheaper per-command than ExecutePlanned on Metal).
	ExecutePlannedBulk(icb PlannedCommandBuffer, commandCount int, stream Stream, resources []DevicePtr) error

	// NewPlannedCommandBuffer creates a new ICB with the specified maximum command count.
	NewPlannedCommandBuffer(maxCommandCount int) (PlannedCommandBuffer, error)

	// RawCPUPointer returns the CPU-accessible virtual address of a GPU buffer.
	// On Apple Silicon unified memory, CPU and GPU share the same physical RAM —
	// the returned pointer can be read/written directly from Go with atomic ops,
	// eliminating all purego/Obj-C overhead for ring-buffer polling and state writes.
	// Returns nil if the backend does not support direct CPU access (e.g. discrete GPU).
	RawCPUPointer(ptr DevicePtr) unsafe.Pointer
}

// AllocSlice allocates a device buffer of the size of data and uploads it.
// An empty slice gives a nil buffer, so a caller can pass an optional tensor
// straight through.
func AllocSlice[T any](driver GPUDriver, data []T) (DevicePtr, error) {
	if len(data) == 0 {
		return nil, nil
	}
	size := int64(len(data)) * intconv.To[int64](unsafe.Sizeof(data[0]))
	buf, err := driver.Alloc(size)
	if err != nil {
		return nil, err
	}
	byteSlice := membytes.Of(data)[:size]
	if err := driver.MemcpyH2D(buf, byteSlice); err != nil {
		_ = driver.Free(buf)
		return nil, err
	}
	return buf, nil
}

// ReadSlice downloads len(dst) elements from a device buffer. An empty dst or
// a nil buffer is a no-op.
func ReadSlice[T any](driver GPUDriver, buf DevicePtr, dst []T) error {
	if len(dst) == 0 || buf == nil {
		return nil
	}
	size := int64(len(dst)) * intconv.To[int64](unsafe.Sizeof(dst[0]))
	byteSlice := membytes.Of(dst)[:size]
	return driver.MemcpyD2H(byteSlice, buf)
}
