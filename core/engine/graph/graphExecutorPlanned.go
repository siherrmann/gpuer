package graph

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/program"
)

// PlannedExecutor is the Executor for backends with an indirect-command-buffer
// style batch primitive (Metal today). It is currently the ONLY Executor
// Graph is ever constructed with -- every real call site (VAE, CLIP, U-Net,
// the LLM VM runner) hardcodes &PlannedExecutor{...}.
//
// A DirectExecutor used to exist here to serve backends with no batch
// primitive, running the same program one dispatch at a time -- but its
// RunProgram was never actually implemented (unconditionally returned
// ErrOpUnsupported) and it was never instantiated anywhere. Deleted as dead
// code. The consequence: on a backend where Compile fails with
// ErrBatchUnsupported, Graph's runDirect() falls back to THIS type's
// RunProgram, which itself calls Compile again -- so today a backend with no
// batch primitive has no way to execute a Graph program at all. VAE's and
// CLIP's own modelrunner-side eager implementations (decodeLatentsDevEager,
// CLIPTextEncoder's host-driven per-layer loop) are what actually makes those
// operations work on such a backend, not Graph's fallback -- a real
// per-op-dispatch Executor is future work, not this round's.
type PlannedExecutor struct {
	Driver backend.GPUDriver
	Module backend.Module
}

// compiledPlannedExecutable adapts compile.CompiledProgram to the Executable interface.
type compiledPlannedExecutable struct {
	c   *compile.CompiledProgram
	drv backend.GPUDriver
}

func (e *compiledPlannedExecutable) Release() {
	if e.c != nil {
		_ = e.drv.SynchronizeDevice()
		e.c.Release()
		e.c = nil
	}
}

func (x *PlannedExecutor) Compile(prog *program.KernelProgram, bufs compile.PlannedBuffers) (Executable, error) {
	if x.Driver == nil || x.Module == nil {
		return nil, fmt.Errorf("%w: PlannedExecutor has no driver/module", ErrBatchUnsupported)
	}
	c, err := compile.CompileProgram(x.Driver, x.Module, prog, bufs)
	if err != nil {
		return nil, err
	}
	return &compiledPlannedExecutable{c: c, drv: x.Driver}, nil
}

func (x *PlannedExecutor) Replay(exe Executable, stream backend.Stream, times int, before func(int, Executable) error, policy ReplayPolicy) error {
	e, ok := exe.(*compiledPlannedExecutable)
	if !ok || e.c == nil {
		return fmt.Errorf("PlannedExecutor.Replay: not an ICB executable")
	}
	for i := 0; i < times; i++ {
		if before != nil {
			if err := before(i, exe); err != nil {
				return err
			}
		}
		if err := x.dispatch(e.c, stream); err != nil {
			return err
		}
		last := i+1 == times
		if policy.SyncEach {
			if err := x.Driver.CommitDeferred(stream); err != nil {
				return err
			}
			if err := x.Driver.SynchronizeDevice(); err != nil {
				return err
			}
			continue
		}
		if policy.CommitEvery > 0 && !last && (i+1)%policy.CommitEvery == 0 {
			if err := x.Driver.CommitDeferred(stream); err != nil {
				return err
			}
		}
	}
	if policy.CommitAtEnd && !policy.SyncEach {
		if err := x.Driver.CommitDeferred(stream); err != nil {
			return err
		}
	}
	if policy.SyncAtEnd && !policy.SyncEach {
		if err := x.Driver.SynchronizeDevice(); err != nil {
			return err
		}
	}
	return nil
}

// plannedBulkUsageDriver is the optional driver capability for declaring a compiled
// ICB's read-only resources as read-only. Drivers without it fall back to the
// single-list ExecutePlannedBulk, which is behaviourally identical.
type plannedBulkUsageDriver interface {
	ExecutePlannedBulkUsage(pcb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, readWrite, readOnly []backend.DevicePtr) error
}

// dispatch launches a compiled program, using the bulk form with separate
// read-only resources on the drivers that offer it.
func (x *PlannedExecutor) dispatch(c *compile.CompiledProgram, stream backend.Stream) error {
	if d, ok := x.Driver.(plannedBulkUsageDriver); ok && len(c.ResourcesRO) > 0 {
		return d.ExecutePlannedBulkUsage(c.ICB, c.NumCommands, stream, c.ResourcesRW, c.ResourcesRO)
	}
	return x.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, stream, c.Resources)
}

// RunProgram compiles a program against the buffers and runs it once, for a
// caller that does not keep the compiled form.
func (x *PlannedExecutor) RunProgram(prog *program.KernelProgram, bufs compile.PlannedBuffers, stream backend.Stream) error {
	exe, err := x.Compile(prog, bufs)
	if err != nil {
		return err
	}
	defer exe.Release()
	return x.Replay(exe, stream, 1, nil, FinishedPolicy)
}
