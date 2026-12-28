package cpu

import (
	"errors"
	"fmt"
	"runtime"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

type DevicePtr struct {
	data   []byte
	offset int64
	size   int64
}

// WrapBytes wraps an existing byte slice as a DevicePtr without copying, so the slice's backing
// array is read and written in place through the returned pointer.
func WrapBytes(data []byte) *DevicePtr {
	return &DevicePtr{data: data, size: int64(len(data))}
}

func (p *DevicePtr) Uintptr() uintptr {
	if len(p.data) > 0 {
		return uintptr(unsafe.Pointer(&p.data[0])) + intconv.Wrap[uintptr](p.offset) // #nosec G103 -- the address of host memory for a call that takes one
	}
	return 0
}

func (p *DevicePtr) Size() int64 {
	return p.size
}

func (p *DevicePtr) Offset(bytes int64, size int64) backend.DevicePtr {
	return &DevicePtr{
		data:   p.data,
		offset: p.offset + bytes,
		size:   size,
	}
}

func (p *DevicePtr) RawPointer() uintptr {
	return p.Uintptr()
}

// Bytes returns the backing slice from this pointer's offset to the end of the underlying buffer.
func (p *DevicePtr) Bytes() []byte {
	return p.data[p.offset:]
}

type Stream struct{}

func (s *Stream) Handle() uintptr {
	return 0
}

type Driver struct {
}

func NewDriver() *Driver {
	return &Driver{}
}

func (d *Driver) Init() error {
	return nil
}

func (d *Driver) Name() string {
	return "cpu"
}

func (d *Driver) Alloc(size int64) (backend.DevicePtr, error) {
	if size < 0 {
		return nil, errors.New("negative size")
	}
	return &DevicePtr{
		data:   make([]byte, size),
		offset: 0,
		size:   size,
	}, nil
}

func (d *Driver) Free(ptr backend.DevicePtr) error {
	return nil
}

func (d *Driver) PrewarmMemory(ptr backend.DevicePtr) {}

func (d *Driver) MemcpyH2D(dst backend.DevicePtr, src []byte) error {
	dPtr, ok := dst.(*DevicePtr)
	if !ok {
		return errors.New("invalid device pointer type")
	}
	if int64(len(src)) > dPtr.size {
		return fmt.Errorf("source size %d exceeds destination size %d", len(src), dPtr.size)
	}
	copy(dPtr.data[dPtr.offset:], src)
	return nil
}

func (d *Driver) MemcpyD2H(dst []byte, src backend.DevicePtr) error {
	return d.MemcpyD2HDirect(dst, src)
}

func (d *Driver) MemcpyD2HDirect(dst []byte, src backend.DevicePtr) error {
	sPtr, ok := src.(*DevicePtr)
	if !ok {
		return errors.New("invalid device pointer type")
	}
	if int64(len(dst)) > sPtr.size {
		return fmt.Errorf("destination size %d exceeds source size %d", len(dst), sPtr.size)
	}
	copy(dst, sPtr.data[sPtr.offset:sPtr.offset+int64(len(dst))])
	return nil
}

func (d *Driver) MemcpyD2D(dst backend.DevicePtr, dstOffset int64, src backend.DevicePtr, srcOffset int64, size int64) error {
	dPtr, ok := dst.(*DevicePtr)
	if !ok {
		return errors.New("invalid destination device pointer type")
	}
	sPtr, ok := src.(*DevicePtr)
	if !ok {
		return errors.New("invalid source device pointer type")
	}
	if dstOffset+size > dPtr.size || srcOffset+size > sPtr.size {
		return errors.New("out of bounds memory copy")
	}
	copy(dPtr.data[dPtr.offset+dstOffset:], sPtr.data[sPtr.offset+srcOffset:sPtr.offset+srcOffset+size])
	return nil
}

func (d *Driver) MemcpyH2DAsync(dst backend.DevicePtr, src []byte, stream backend.Stream) error {
	return d.MemcpyH2D(dst, src)
}

func (d *Driver) MemcpyD2HAsync(dst []byte, src backend.DevicePtr, stream backend.Stream) error {
	return d.MemcpyD2H(dst, src)
}

func (d *Driver) MemcpyD2DAsync(dst backend.DevicePtr, dstOffset int64, src backend.DevicePtr, srcOffset int64, size int64, stream backend.Stream) error {
	return d.MemcpyD2D(dst, dstOffset, src, srcOffset, size)
}

func (d *Driver) SetQoS(qos backend.GPUQoS) {}

func (d *Driver) CreateStream() (backend.Stream, error) {
	return &Stream{}, nil
}

func (d *Driver) CreateStreamWithQoS(qos backend.GPUQoS) (backend.Stream, error) {
	return &Stream{}, nil
}

func (d *Driver) DestroyStream(stream backend.Stream) error {
	return nil
}

func (d *Driver) SynchronizeDevice() error {
	return nil
}

func (d *Driver) LoadModule(data []byte) (backend.Module, error) {
	return &Module{}, nil
}

func (d *Driver) CommitDeferred(stream backend.Stream) error {
	return nil
}

func (d *Driver) CoreCount() int {
	return runtime.NumCPU()
}

// StreamKernels reports the kernels of core/engine/program/streams.go (residual streams, the delta product and
// attention over selected tokens).
func (d *Driver) StreamKernels() bool { return true }

func (d *Driver) Close() error {
	return nil
}

type CPUIndirectComputeCommand struct {
	pipeline backend.Function
	buffers  map[int]backend.DevicePtr
	offsets  map[int]int64
	gridDim  [3]uint32
	blockDim [3]uint32
	barrier  bool
}

func (c *CPUIndirectComputeCommand) SetComputePipelineState(pipeline backend.Function) {
	c.pipeline = pipeline
}

func (c *CPUIndirectComputeCommand) SetKernelBuffer(buffer backend.DevicePtr, offset int64, index int) {
	c.buffers[index] = buffer
	c.offsets[index] = offset
}

func (c *CPUIndirectComputeCommand) ConcurrentDispatchThreadgroups(gridDim [3]uint32, blockDim [3]uint32) {
	c.gridDim = gridDim
	c.blockDim = blockDim
}

func (c *CPUIndirectComputeCommand) SetBarrier() {
	c.barrier = true
}

type CPUIndirectCommandBuffer struct {
	handle   uintptr
	commands []backend.PlannedComputeCommand
}

func (m *CPUIndirectCommandBuffer) Handle() uintptr {
	return m.handle
}

func (m *CPUIndirectCommandBuffer) CommandAtIndex(index int) backend.PlannedComputeCommand {
	if index < 0 || index >= len(m.commands) {
		return &CPUIndirectComputeCommand{
			buffers: make(map[int]backend.DevicePtr),
			offsets: make(map[int]int64),
		}
	}
	return m.commands[index]
}

// ExecutePlanned replays commandCount commands of a CPU planned command buffer; stream and
// resources are ignored since CPU execution is synchronous.
func (d *Driver) ExecutePlanned(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	return d.runPlanned(icb, commandCount)
}

func (d *Driver) ExecutePlannedBulk(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	return d.runPlanned(icb, commandCount)
}

func (d *Driver) NewPlannedCommandBuffer(maxCommandCount int) (backend.PlannedCommandBuffer, error) {
	if maxCommandCount < 0 {
		return nil, fmt.Errorf("invalid maxCommandCount %d: must not be negative", maxCommandCount)
	}
	cmds := make([]backend.PlannedComputeCommand, maxCommandCount)
	for i := 0; i < maxCommandCount; i++ {
		cmds[i] = &CPUIndirectComputeCommand{
			buffers: make(map[int]backend.DevicePtr),
			offsets: make(map[int]int64),
		}
	}
	return &CPUIndirectCommandBuffer{
		handle:   1,
		commands: cmds,
	}, nil
}

// RawCPUPointer returns the host address of a CPU DevicePtr's data at its current offset, or nil
// for a nil, non-CPU, or out-of-range pointer.
func (d *Driver) RawCPUPointer(ptr backend.DevicePtr) unsafe.Pointer {
	if ptr == nil {
		return nil
	}
	if p, ok := ptr.(*DevicePtr); ok {
		if len(p.data) == 0 || p.offset < 0 || p.offset >= int64(len(p.data)) {
			return nil
		}
		return unsafe.Pointer(&p.data[p.offset]) // #nosec G103 -- the address of host memory for a call that takes one
	}
	return nil
}
