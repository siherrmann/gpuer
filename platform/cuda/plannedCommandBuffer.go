package cuda

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// maxPlannedKernelArgs mirrors the 31-buffer ICB limit (core/engine/compile's maxKernelBuffers) with a little headroom.
const maxPlannedKernelArgs = 32

// CUDA's backing for backend.PlannedCommandBuffer: the "record once, replay with a single CPU call" primitive of
// core/engine/compile.CompileProgram, the CUDA counterpart of platform/rocm/plannedCommandBuffer.go (HIP graph). Recording
// only fills in a plain Go struct per command slot; the cudaGraph is built lazily on the first
// ExecutePlanned/ExecutePlannedBulk call by STREAM CAPTURE around ordinary cuLaunchKernel calls, cached as a
// CUgraphExec and replayed with cuGraphLaunch, so each token costs one CPU-side call however many kernels the
// program has. Stream capture serialises the captured launches in enqueue order, a superset of the per-command
// barriers SetBarrier requests (recorded, not load-bearing). Every kernel argument is a device pointer
// (NeedsPointerArgICBKernels), so each is passed as an 8-byte value.
// UNTESTED ON HARDWARE.

type cudaPlannedCmd struct {
	fn      CudaFunction
	bufArgs []uintptr // positional kernel arguments; index == compile.go's argIdx
	grid    [3]uint32
	tg      [3]uint32
	barrier bool
}

// CudaPlannedCommandBuffer is CUDA's backend.PlannedCommandBuffer.
type CudaPlannedCommandBuffer struct {
	mu   sync.Mutex
	d    *Driver
	cmds []cudaPlannedCmd

	graphExec  uintptr // cached CUgraphExec; 0 until first execute
	builtFor   int     // commandCount graphExec was captured for
	capturedOn uintptr // stream handle graphExec was captured on
}

var captureMu sync.Mutex // one capture at a time (thread-local capture mode still shares the driver's graph state)

func (d *Driver) NewPlannedCommandBuffer(maxCommandCount int) (backend.PlannedCommandBuffer, error) {
	if maxCommandCount <= 0 {
		return nil, errors.New("NewPlannedCommandBuffer: maxCommandCount must be positive")
	}
	return &CudaPlannedCommandBuffer{d: d, cmds: make([]cudaPlannedCmd, maxCommandCount)}, nil
}

func (pcb *CudaPlannedCommandBuffer) Handle() uintptr { return 0 }

func (pcb *CudaPlannedCommandBuffer) CommandAtIndex(index int) backend.PlannedComputeCommand {
	return &cudaPlannedComputeCommand{pcb: pcb, idx: index}
}

// Release destroys the cached graph.
func (pcb *CudaPlannedCommandBuffer) Release() {
	pcb.mu.Lock()
	defer pcb.mu.Unlock()
	if pcb.graphExec != 0 && cuGraphExecDestroy != nil {
		defer pcb.d.ensureCurrent()()
		cuGraphExecDestroy(pcb.graphExec)
	}
	pcb.graphExec = 0
	pcb.builtFor = 0
}

type cudaPlannedComputeCommand struct {
	pcb *CudaPlannedCommandBuffer
	idx int
}

func (c *cudaPlannedComputeCommand) SetComputePipelineState(pipeline backend.Function) {
	if fn, ok := pipeline.(CudaFunction); ok {
		c.pcb.cmds[c.idx].fn = fn
	}
}

func (c *cudaPlannedComputeCommand) SetKernelBuffer(buffer backend.DevicePtr, offset int64, index int) {
	cmd := &c.pcb.cmds[c.idx]
	for len(cmd.bufArgs) <= index {
		cmd.bufArgs = append(cmd.bufArgs, 0)
	}
	var addr uintptr
	if buffer != nil {
		addr = buffer.Uintptr() + intconv.To[uintptr](offset)
	}
	cmd.bufArgs[index] = addr
}

func (c *cudaPlannedComputeCommand) ConcurrentDispatchThreadgroups(gridDim [3]uint32, blockDim [3]uint32) {
	cmd := &c.pcb.cmds[c.idx]
	cmd.grid = gridDim
	cmd.tg = blockDim
}

func (c *cudaPlannedComputeCommand) SetBarrier() {
	c.pcb.cmds[c.idx].barrier = true
}

func (pcb *CudaPlannedCommandBuffer) buildOrGetGraphExec(commandCount int, streamHandle uintptr) (uintptr, error) {
	if err := loadCaptureSymbols(); err != nil {
		return 0, fmt.Errorf("%w: %v", backend.ErrBatchUnsupported, err)
	}
	if commandCount < 0 || commandCount > len(pcb.cmds) {
		return 0, fmt.Errorf("buildOrGetGraphExec: commandCount %d out of range [0,%d]", commandCount, len(pcb.cmds))
	}

	pcb.mu.Lock()
	defer pcb.mu.Unlock()

	if pcb.graphExec != 0 && pcb.builtFor == commandCount && pcb.capturedOn == streamHandle {
		return pcb.graphExec, nil
	}
	if pcb.graphExec != 0 {
		cuGraphExecDestroy(pcb.graphExec)
		pcb.graphExec = 0
	}

	const cuStreamCaptureModeThreadLocal = 1
	captureMu.Lock()
	if res := cuStreamBeginCapture(streamHandle, cuStreamCaptureModeThreadLocal); res != 0 {
		captureMu.Unlock()
		return 0, fmt.Errorf("cuStreamBeginCapture failed: code %d", res)
	}

	captureErr := captureCommands(pcb.cmds[:commandCount], streamHandle)

	var graph uintptr
	endRes := cuStreamEndCapture(streamHandle, &graph)
	captureMu.Unlock()

	if captureErr != nil {
		if graph != 0 {
			cuGraphDestroy(graph)
		}
		return 0, captureErr
	}
	if endRes != 0 {
		return 0, fmt.Errorf("cuStreamEndCapture failed: code %d", endRes)
	}

	var graphExec uintptr
	instRes := cuGraphInstantiateWithFlags(&graphExec, graph, 0)
	cuGraphDestroy(graph)
	if instRes != 0 {
		return 0, fmt.Errorf("cuGraphInstantiateWithFlags failed: code %d", instRes)
	}

	pcb.graphExec = graphExec
	pcb.builtFor = commandCount
	pcb.capturedOn = streamHandle
	return graphExec, nil
}

func captureCommands(cmds []cudaPlannedCmd, streamHandle uintptr) error {
	argStorage := make([][]uintptr, len(cmds))
	for i := range cmds {
		cmd := &cmds[i]
		if cmd.fn.handle == 0 {
			return fmt.Errorf("captureCommands: command %d has no pipeline set", i)
		}
		argStorage[i] = make([]uintptr, maxPlannedKernelArgs)
		copy(argStorage[i], cmd.bufArgs)
		kernelArgs := make([]unsafe.Pointer, len(argStorage[i]))
		for j := range argStorage[i] {
			kernelArgs[j] = unsafe.Pointer(&argStorage[i][j]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		}
		var argsPtr *unsafe.Pointer
		if len(kernelArgs) > 0 {
			argsPtr = &kernelArgs[0]
		}
		if res := CuLaunchKernel(cmd.fn.handle,
			cmd.grid[0], cmd.grid[1], cmd.grid[2],
			cmd.tg[0], cmd.tg[1], cmd.tg[2],
			0, streamHandle, argsPtr, nil); res != 0 {
			return fmt.Errorf("cuLaunchKernel (capture) failed for command %d: code %d", i, res)
		}
	}
	return nil
}

func (d *Driver) executePlannedCommon(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream) error {
	pcb, ok := icb.(*CudaPlannedCommandBuffer)
	if !ok || pcb == nil {
		return fmt.Errorf("%w: invalid or nil planned command buffer", backend.ErrBatchUnsupported)
	}
	defer d.ensureCurrent()()
	sh := d.planStream(stream).Handle()
	graphExec, err := pcb.buildOrGetGraphExec(commandCount, sh)
	if err != nil {
		return err
	}
	if res := cuGraphLaunch(graphExec, sh); res != 0 {
		return fmt.Errorf("cuGraphLaunch failed: code %d", res)
	}
	return nil
}

func (d *Driver) ExecutePlanned(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	return d.executePlannedCommon(icb, commandCount, stream)
}

func (d *Driver) ExecutePlannedBulk(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, resources []backend.DevicePtr) error {
	return d.executePlannedCommon(icb, commandCount, stream)
}

// planStream returns stream, or (the legacy null stream cannot be captured) a driver-owned stream when the caller
// passed none.
func (d *Driver) planStream(stream backend.Stream) backend.Stream {
	if stream != nil && stream.Handle() != 0 {
		return stream
	}
	d.modMu.Lock()
	defer d.modMu.Unlock()
	if d.execStream == nil {
		var sh uintptr
		if CuStreamCreate == nil || CuStreamCreate(&sh, 0) != 0 {
			if stream == nil {
				return CudaStream{}
			}
			return stream
		}
		d.execStream = CudaStream{handle: sh}
	}
	return d.execStream
}

func (d *Driver) releasePlanStream() {
	d.modMu.Lock()
	s := d.execStream
	d.execStream = nil
	d.modMu.Unlock()
	if s != nil && s.Handle() != 0 && CuStreamDestroy != nil {
		CuStreamDestroy(s.Handle())
	}
}
