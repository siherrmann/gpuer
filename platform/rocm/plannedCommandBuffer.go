package rocm

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	MAX_PLANNED_KERNEL_ARGS = 32 // arguments one recorded command can carry, the widest kernel of the tree
)

// This file is ROCm's backing for backend.PlannedCommandBuffer — the "record
// once, replay with a single CPU call" primitive core/engine/compile.CompileProgram
// and core/engine/graph.PlannedExecutor use for the whole VM op set (see that
// package's doc comments; PlannedExecutor is the ONLY Executor the LLM VM
// runner, VAE, CLIP and U-Net are ever constructed with). Metal backs it with
// an MTLIndirectCommandBuffer; ROCm backs it with a HIP Graph.
//
// Recording (SetComputePipelineState/SetKernelBuffer/
// ConcurrentDispatchThreadgroups/SetBarrier) only fills in a plain Go struct
// per command slot — no HIP calls happen yet, mirroring how compile.go calls
// these once, up front, before any execution. The actual hipGraph_t is built
// lazily, on the first ExecutePlanned/ExecutePlannedBulk call, via STREAM
// CAPTURE around ordinary HipModuleLaunchKernel calls (see loader.go's Graph
// symbols doc comment for why capture was chosen over hand-building
// hipKernelNodeParams node by node: it reuses the exact launch call already
// verified against real hardware instead of an unconfirmed struct-ABI path).
// The resulting hipGraphExec_t is cached on the RocmPlannedCommandBuffer and
// replayed with hipGraphLaunch on every subsequent call — one CPU-side call
// per token/layer regardless of how many kernels the program contains, which
// is the actual "no CPU interruption between GPU ops" property this exists
// for.
//
// Command ordering: stream capture serializes every captured op in
// enqueue order by default (no fork/join capture is used here), which is a
// strict superset of what SetBarrier's selective per-command barriers
// request — see compile.go's own comment thread on assignBarriers being
// made conservative after the concurrent-ICB path was found broken. So
// SetBarrier is recorded but not currently load-bearing: full ordering is
// always at least as correct, just not maximally fast. Exploiting true
// concurrency (parallel branches in the graph for independent commands) is
// a real follow-up optimization, not attempted here.

// maxPlannedKernelArgs mirrors the 31-buffer ICB limit (core/engine/compile's
// maxKernelBuffers) with a little headroom.

// rocmPlannedCmd is one recorded-but-not-yet-submitted dispatch.
type rocmPlannedCmd struct {
	fn      RocmFunction
	bufArgs []uintptr // positional kernel arguments; index == compile.go's argIdx
	grid    [3]uint32
	tg      [3]uint32
	barrier bool // recorded for parity with Metal; see file doc comment
}

// RocmPlannedCommandBuffer is ROCm's backend.PlannedCommandBuffer.
type RocmPlannedCommandBuffer struct {
	mu   sync.Mutex
	cmds []rocmPlannedCmd

	graphExec  uintptr // cached hipGraphExec_t; 0 until first execute
	builtFor   int     // commandCount graphExec was captured for
	capturedOn uintptr // stream handle graphExec was captured on
}

func (d *Driver) NewPlannedCommandBuffer(maxCommandCount int) (backend.PlannedCommandBuffer, error) {
	if maxCommandCount <= 0 {
		return nil, errors.New("NewPlannedCommandBuffer: maxCommandCount must be positive")
	}
	return &RocmPlannedCommandBuffer{cmds: make([]rocmPlannedCmd, maxCommandCount)}, nil
}

// Handle is unused on ROCm: the HIP graph is replayed via buildOrGetGraphExec, not a raw handle.
func (pcb *RocmPlannedCommandBuffer) Handle() uintptr { return 0 }

func (pcb *RocmPlannedCommandBuffer) CommandAtIndex(index int) backend.PlannedComputeCommand {
	return &rocmPlannedComputeCommand{pcb: pcb, idx: index}
}

// Release destroys the cached hipGraphExec_t, if any, so a stale graph is never replayed.
func (pcb *RocmPlannedCommandBuffer) Release() {
	pcb.mu.Lock()
	defer pcb.mu.Unlock()
	if pcb.graphExec != 0 && HipGraphExecDestroy != nil {
		HipGraphExecDestroy(pcb.graphExec)
	}
	pcb.graphExec = 0
	pcb.builtFor = 0
}

type rocmPlannedComputeCommand struct {
	pcb *RocmPlannedCommandBuffer
	idx int
}

func (c *rocmPlannedComputeCommand) SetComputePipelineState(pipeline backend.Function) {
	if fn, ok := pipeline.(RocmFunction); ok {
		c.pcb.cmds[c.idx].fn = fn
	}
}

func (c *rocmPlannedComputeCommand) SetKernelBuffer(buffer backend.DevicePtr, offset int64, index int) {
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

func (c *rocmPlannedComputeCommand) ConcurrentDispatchThreadgroups(gridDim [3]uint32, blockDim [3]uint32) {
	cmd := &c.pcb.cmds[c.idx]
	cmd.grid = gridDim
	cmd.tg = blockDim
}

func (c *rocmPlannedComputeCommand) SetBarrier() {
	c.pcb.cmds[c.idx].barrier = true
}

// buildOrGetGraphExec returns the cached hipGraphExec_t for (commandCount, streamHandle), capturing a
// fresh one via HipStreamBeginCapture/captureCommands/HipStreamEndCapture/HipGraphInstantiate when the
// cache is empty or was built for a different shape or stream, under captureMu so no other Driver's
// blocking HIP calls race the capture.
func buildOrGetGraphExec(pcb *RocmPlannedCommandBuffer, commandCount int, streamHandle uintptr) (uintptr, error) {
	if HipStreamBeginCapture == nil || HipStreamEndCapture == nil || HipGraphInstantiate == nil || HipGraphLaunch == nil {
		return 0, fmt.Errorf("%w: HIP graph symbols unavailable", backend.ErrBatchUnsupported)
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
		if HipGraphExecDestroy != nil {
			HipGraphExecDestroy(pcb.graphExec)
		}
		pcb.graphExec = 0
	}

	const hipStreamCaptureModeThreadLocal = 1
	captureMu.Lock()
	if res := HipStreamBeginCapture(streamHandle, hipStreamCaptureModeThreadLocal); res != 0 {
		captureMu.Unlock()
		return 0, fmt.Errorf("hipStreamBeginCapture failed: code %d", res)
	}

	captureErr := captureCommands(pcb.cmds[:commandCount], streamHandle)

	var graph uintptr
	endRes := HipStreamEndCapture(streamHandle, &graph)
	captureMu.Unlock()

	if captureErr != nil {
		if graph != 0 && HipGraphDestroy != nil {
			HipGraphDestroy(graph)
		}
		return 0, captureErr
	}
	if endRes != 0 {
		return 0, fmt.Errorf("hipStreamEndCapture failed: code %d", endRes)
	}

	var graphExec uintptr
	instRes := HipGraphInstantiate(&graphExec, graph, nil, nil, 0)
	if HipGraphDestroy != nil {
		HipGraphDestroy(graph)
	}
	if instRes != 0 {
		return 0, fmt.Errorf("hipGraphInstantiate failed: code %d", instRes)
	}

	pcb.graphExec = graphExec
	pcb.builtFor = commandCount
	pcb.capturedOn = streamHandle
	return graphExec, nil
}

// captureCommands replays each recorded command as an ordinary HipModuleLaunchKernel call on
// streamHandle, which stream capture records into the graph being built; it fails if any command has
// no pipeline bound.
func captureCommands(cmds []rocmPlannedCmd, streamHandle uintptr) error {
	argStorage := make([][]uintptr, len(cmds))
	for i := range cmds {
		cmd := &cmds[i]
		if cmd.fn.handle == 0 {
			return fmt.Errorf("captureCommands: command %d has no pipeline set", i)
		}
		argStorage[i] = make([]uintptr, MAX_PLANNED_KERNEL_ARGS)
		copy(argStorage[i], cmd.bufArgs)
		kernelArgs := make([]unsafe.Pointer, len(argStorage[i]))
		for j := range argStorage[i] {
			kernelArgs[j] = unsafe.Pointer(&argStorage[i][j]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		}
		var argsPtr unsafe.Pointer
		if len(kernelArgs) > 0 {
			argsPtr = unsafe.Pointer(&kernelArgs[0]) // #nosec G103 -- the driver reads the kernel arguments through their addresses
		}
		if res := HipModuleLaunchKernel(cmd.fn.handle,
			int(cmd.grid[0]), int(cmd.grid[1]), int(cmd.grid[2]),
			int(cmd.tg[0]), int(cmd.tg[1]), int(cmd.tg[2]),
			0, streamHandle, argsPtr, nil); res != 0 {
			return fmt.Errorf("hipModuleLaunchKernel (capture) failed for command %d: code %d", i, res)
		}
	}
	return nil
}

func executePlannedCommon(icb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream) error {
	pcb, ok := icb.(*RocmPlannedCommandBuffer)
	if !ok || pcb == nil {
		return fmt.Errorf("%w: invalid or nil planned command buffer", backend.ErrBatchUnsupported)
	}
	var sh uintptr
	if stream != nil {
		sh = stream.Handle()
	}
	graphExec, err := buildOrGetGraphExec(pcb, commandCount, sh)
	if err != nil {
		return err
	}
	if res := HipGraphLaunch(graphExec, sh); res != 0 {
		return fmt.Errorf("hipGraphLaunch failed: code %d", res)
	}
	return nil
}
