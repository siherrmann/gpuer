package engine

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

// commitEvery: flush the deferred command buffer every N chained decode
// tokens instead of building one command buffer for the whole
// MaxTokensToGen run. A single giant command buffer means the GPU sits idle for
// the entire encode loop and then runs N tokens back-to-back with no scheduler
// preemption point — the same "one long uninterrupted GPU dispatch" shape that
// has historically starved WindowServer and tripped the watchdog on long
// generations. Splitting it bounds encode/schedule pressure, overlaps encode
// with execution, and gives the OS natural gaps.
//
// 16, chosen after a real-model A/B (2026-09-03): unbounded (commit only at
// the very end), a fresh-process `--max-tokens 128` decode on Gemma-4 E4B
// HUNG the GPU (status=5, watchdog) — the single ~128*978-command buffer is
// one uninterrupted dispatch. At 8/16/32 it completed cleanly at ~21-22 tok/s
// with no measurable throughput difference between them; 16 was marginally
// best. It is not configurable: unbounded is the exact hang it guards
// against.

// graphFor is the runner's graph, created on first use and rebound to the
// stream of this context.
func (r *VMRunner) graphFor(ctx backend.DriverContext) *graph.Graph {
	const commitEvery = 16
	if r.graph == nil {
		r.graph = graph.NewGraph(&graph.PlannedExecutor{Driver: r.driver, Module: r.mathEngine.Module()}, ctx.Stream)
		if r.cacheLimit > 0 {
			r.graph.CacheLimit = r.cacheLimit
		}
	}
	r.graph.SetStream(ctx.Stream)
	r.graph.Policy = graph.ChainedPolicy(commitEvery)
	return r.graph
}

// runProgram compiles a program once and replays it state.MaxTokensToGen times
// (at least once), replay i at token position state.TokenPos+i.
//
// The runner is the one owner of that position: no kernel advances it, so each
// replay writes exactly one new value, never a second increment on top of a
// device-side one. The caller has already uploaded the state for replay 0; for
// every later replay the previous one is awaited first, because the state write
// is a host write that lands at once rather than through the queue, and the
// previous replay may still be reading the old position.
func (r *VMRunner) runProgram(ctx backend.DriverContext, name string, prog *program.KernelProgram,
	bufs compile.PlannedBuffers, state program.VMRuntimeState) error {
	loopCount := max(int(state.MaxTokensToGen), 1)
	basePos := state.TokenPos
	advance := func(i int, _ graph.Executable) error {
		if i == 0 {
			return nil
		}
		if err := r.driver.CommitDeferred(ctx.Stream); err != nil {
			return fmt.Errorf("replay %d: committing the previous replay: %w", i, err)
		}
		if err := r.driver.SynchronizeDevice(); err != nil {
			return fmt.Errorf("replay %d: awaiting the previous replay: %w", i, err)
		}
		state.TokenPos = basePos + intconv.To[int32](i)
		if err := r.uploadState(ctx, bufs.State, stateBytes(&state)); err != nil {
			return fmt.Errorf("replay %d: advancing the token position: %w", i, err)
		}
		return nil
	}
	g := r.graphFor(ctx)
	g.Bind(bufs)
	return g.StartPlanned().AddProgram(name, prog).ExecuteForEach(loopCount, advance)
}

// stateBytes is the raw byte view of a runtime state, as the device reads it.
func stateBytes(state *program.VMRuntimeState) []byte {
	return membytes.OfValue(state)
}

// plannedBuffersFor is the buffer set the compiler addresses: the arena of the
// memory manager together with the model buffers of this request.
func (r *VMRunner) plannedBuffersFor(stateBuf backend.DevicePtr, bufs VMBuffers) compile.PlannedBuffers {
	return compile.PlannedBuffers{
		ActPool: r.memory.ActivationScratchpad(), Weights: bufs.Weights,
		KV: bufs.KV, KVQuant: bufs.KVQuant, KVQuantFmt: bufs.KVQuantFmt, KVQuantBlkBytes: bufs.KVQuantBlkBytes,
		State:      stateBuf,
		PinnedRows: bufs.PinnedRows,
		OutputRing: bufs.OutputRing, ReadyCount: bufs.ReadyCount, SeqPos: bufs.SeqPos, RowsPerSeq: bufs.RowsPerSeq,
		PLETokenEmbd: r.memory.PLETokenEmbd(), PLEModelProj: r.memory.PLEModelProj(), PLEProjNorm: r.memory.PLEProjNorm(),
		DeltaNetState: bufs.DeltaNetState, DeltaNetConvHistory: bufs.DeltaNetConvHistory,
		WeightChunks:   bufs.WeightChunks,
		KVChunks:       bufs.KVChunks,
		MRoPEPositions: bufs.MRoPEPositions, MRoPEBlockPositions: bufs.MRoPEBlockPositions,
		AttnMass:      bufs.AttnMass,
		HadamardSigns: bufs.HadamardSigns,
		LoRA:          bufs.LoRA,
		MoETable:      bufs.MoETable,
		MoEUsage:      bufs.MoEUsage,
	}
}

// ExecutePlanned compiles the program into one command buffer and replays it,
// which is the path every decode step takes.
func (r *VMRunner) ExecutePlanned(
	ctx backend.DriverContext,
	prog *program.KernelProgram,
	state program.VMRuntimeState,
	actPoolFloats int,
	bufs VMBuffers,
	totalGroups ...uint32,
) error {
	if prog == nil || prog.Len() == 0 {
		return nil
	}
	if err := r.EnsureBuffers(actPoolFloats); err != nil {
		return fmt.Errorf("ExecutePlanned: failed to ensure VM device buffers: %w", err)
	}
	stateBuf := r.memory.StateBuffer()
	if err := r.uploadState(ctx, stateBuf, stateBytes(&state)); err != nil {
		return fmt.Errorf("ExecutePlanned: failed to upload VM runtime state: %w", err)
	}

	if err := r.runProgram(ctx, "vm", prog, r.plannedBuffersFor(stateBuf, bufs), state); err != nil {
		return fmt.Errorf("ExecutePlanned: %w", err)
	}
	return nil
}

// LayeredPrograms is one forward pass split into dispatchable pieces. Pre and
// Tail may be nil. Each Layers[i] is a self-contained single-layer program.
type LayeredPrograms struct {
	Pre    *program.KernelProgram   // e.g. batched OP_PLE_UPDATE (runs once, before the layers)
	Layers []*program.KernelProgram // one per transformer block, in order
	Tail   *program.KernelProgram   // e.g. final RMSNorm + LM-head sample
	// LayerOf gives the weight layer each program runs, for a stack whose pieces are not one per layer: a
	// looped model visits a layer once per pass, so several programs read the SAME weights. nil means the
	// pieces are the layers, which is what every other stack is, and is what WeightLayer falls back to.
	LayerOf []int
}

// WeightLayer is the layer whose weights program i reads.
func (lp LayeredPrograms) WeightLayer(i int) int {
	if i >= 0 && i < len(lp.LayerOf) {
		return lp.LayerOf[i]
	}
	return i
}
