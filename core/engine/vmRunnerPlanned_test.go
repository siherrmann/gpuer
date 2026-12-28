package engine

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/graph"
	"github.com/siherrmann/gpuer/core/engine/program"
)

// newPlannedRunner builds a runner on the mocked ICB driver with a real memory manager.
func newPlannedRunner(t *testing.T) (*VMRunner, backend.GPUDriver, backend.DevicePtr) {
	t.Helper()
	d, module := newICBTestDriver(t)
	mathEng := newICBTestMathEngine(t, module)
	runner := NewVMRunner(d, mathEng)
	require.NotNil(t, runner)
	t.Cleanup(func() { _ = runner.Close() })
	w, err := d.Alloc(1 << 12)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(w) })
	return runner, d, w
}

func rmsProg(t *testing.T) *program.KernelProgram {
	t.Helper()
	prog, err := program.NewProgramBuilder().
		RMSNorm(0, 1024, 2048, 256, 1e-5, 0).
		Halt().
		Build()
	require.NoError(t, err)
	return prog
}

func TestVMRunner_graphFor(t *testing.T) {
	runner, d, _ := newPlannedRunner(t)
	ctx := backend.DriverContext{Driver: d}

	t.Run("creates the graph lazily with a chained policy", func(t *testing.T) {
		require.Nil(t, runner.graph)
		g := runner.graphFor(ctx)
		require.NotNil(t, g)
		assert.Same(t, g, runner.graph)
		assert.Equal(t, graph.ChainedPolicy(16), g.Policy)
	})
	t.Run("reuses the same graph on later calls", func(t *testing.T) {
		assert.Same(t, runner.graphFor(ctx), runner.graphFor(ctx))
	})
	t.Run("applies a configured cache limit to a new graph", func(t *testing.T) {
		r2, d2, _ := newPlannedRunner(t)
		r2.SetGraphCacheLimit(7)
		g := r2.graphFor(backend.DriverContext{Driver: d2})
		assert.Equal(t, 7, g.CacheLimit)
	})
}

func TestVMRunner_runProgram(t *testing.T) {
	runner, d, w := newPlannedRunner(t)
	ctx := backend.DriverContext{Driver: d}
	require.NoError(t, runner.EnsureBuffers(1024))
	prog := rmsProg(t)
	bufs := compile.PlannedBuffers{ActPool: runner.memory.ActivationScratchpad(), Weights: w, State: runner.memory.StateBuffer()}

	readPos := func(t *testing.T) int32 {
		var st program.VMRuntimeState
		require.NoError(t, d.MemcpyD2H(stateBytes(&st), bufs.State))
		return st.TokenPos
	}

	t.Run("runs a program once for loop count 1", func(t *testing.T) {
		assert.NoError(t, runner.runProgram(ctx, "vm", prog, bufs, program.VMRuntimeState{TokenPos: 3, MaxTokensToGen: 1}))
	})
	t.Run("non-positive loop count is clamped to one iteration", func(t *testing.T) {
		assert.NoError(t, runner.runProgram(ctx, "vm", prog, bufs, program.VMRuntimeState{MaxTokensToGen: 0}))
		assert.NoError(t, runner.runProgram(ctx, "vm", prog, bufs, program.VMRuntimeState{MaxTokensToGen: -3}))
	})
	t.Run("multi-iteration loop replays the cached program", func(t *testing.T) {
		assert.NoError(t, runner.runProgram(ctx, "vm", prog, bufs, program.VMRuntimeState{TokenPos: 4, MaxTokensToGen: 20}))
		require.NotNil(t, runner.graph)
		assert.True(t, runner.graph.CacheHealthy())
	})
	t.Run("each replay advances the token position by exactly one", func(t *testing.T) {
		st := program.VMRuntimeState{TokenPos: 10, MaxSeqLen: 64, ActiveBatchSize: 2, MaxTokensToGen: 4}
		require.NoError(t, runner.uploadState(ctx, bufs.State, stateBytes(&st)))
		require.NoError(t, runner.runProgram(ctx, "vm", prog, bufs, st))
		assert.Equal(t, int32(13), readPos(t), "the last of 4 replays runs at TokenPos+3")
		var got program.VMRuntimeState
		require.NoError(t, d.MemcpyD2H(stateBytes(&got), bufs.State))
		st.TokenPos = 13
		assert.Equal(t, st, got, "only the token position moves")
		assert.Equal(t, stateBytes(&got), runner.lastState, "the upload cache knows the advanced position")
	})
	t.Run("a single replay keeps the uploaded position", func(t *testing.T) {
		st := program.VMRuntimeState{TokenPos: 21, MaxSeqLen: 64, MaxTokensToGen: 1}
		require.NoError(t, runner.uploadState(ctx, bufs.State, stateBytes(&st)))
		require.NoError(t, runner.runProgram(ctx, "vm", prog, bufs, st))
		assert.Equal(t, int32(21), readPos(t))
	})
	t.Run("compile failure is returned", func(t *testing.T) {
		bad := &VMRunner{driver: newPlanFailDriver(t), mathEngine: runner.mathEngine, memory: runner.memory}
		assert.Error(t, bad.runProgram(ctx, "vm", prog, bufs, program.VMRuntimeState{MaxTokensToGen: 1}))
	})
}

func TestVMRunner_plannedBuffersFor(t *testing.T) {
	runner, d, w := newPlannedRunner(t)
	require.NoError(t, runner.EnsureBuffers(1024))
	state := runner.memory.StateBuffer()
	kv, err := d.Alloc(256)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(kv) })
	ring, err := d.Alloc(256)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(ring) })

	t.Run("maps every VMBuffers field and memory manager buffer", func(t *testing.T) {
		got := runner.plannedBuffersFor(state, VMBuffers{
			RowsPerSeq: 8, Weights: w, KV: kv, OutputRing: ring, KVQuantFmt: "q8_0", KVQuantBlkBytes: 36, MRoPEPositions: w, MRoPEBlockPositions: kv,
		})
		assert.Equal(t, w.Uintptr(), got.MRoPEPositions.Uintptr())
		assert.Equal(t, kv.Uintptr(), got.MRoPEBlockPositions.Uintptr())
		assert.Equal(t, 8, got.RowsPerSeq)
		assert.Equal(t, w.Uintptr(), got.Weights.Uintptr())
		assert.Equal(t, kv.Uintptr(), got.KV.Uintptr())
		assert.Equal(t, ring.Uintptr(), got.OutputRing.Uintptr())
		assert.Equal(t, state.Uintptr(), got.State.Uintptr())
		assert.Equal(t, runner.memory.ActivationScratchpad().Uintptr(), got.ActPool.Uintptr())
		assert.Equal(t, "q8_0", got.KVQuantFmt)
		assert.Equal(t, 36, got.KVQuantBlkBytes)
	})
	t.Run("unset optional buffers stay nil", func(t *testing.T) {
		got := runner.plannedBuffersFor(state, VMBuffers{Weights: w})
		assert.Nil(t, got.KVQuant)
		assert.Nil(t, got.PinnedRows)
		assert.Nil(t, got.SeqPos)
		assert.Nil(t, got.DeltaNetState)
		assert.Nil(t, got.MRoPEPositions)
		assert.Nil(t, got.MRoPEBlockPositions)
		assert.Nil(t, got.HadamardSigns)
		assert.Empty(t, got.WeightChunks)
		assert.Empty(t, got.KVChunks)
	})
	t.Run("carries the PLE buffers of the memory manager", func(t *testing.T) {
		runner.SetPLEBuffers(w, kv, ring)
		got := runner.plannedBuffersFor(state, VMBuffers{})
		require.NotNil(t, got.PLETokenEmbd)
		assert.Equal(t, w.Uintptr(), got.PLETokenEmbd.Uintptr())
		assert.Equal(t, kv.Uintptr(), got.PLEModelProj.Uintptr())
		assert.Equal(t, ring.Uintptr(), got.PLEProjNorm.Uintptr())
	})
}

func TestVMRunner_ExecutePlanned(t *testing.T) {
	t.Run("first call compiles and dispatches", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		ctx := backend.DriverContext{Driver: d}
		err := runner.ExecutePlanned(ctx, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 1}, 4096, VMBuffers{Weights: w})
		assert.NoError(t, err)
		require.NotNil(t, runner.graph)
		assert.Equal(t, 1, runner.graph.CacheLen())
	})

	t.Run("second call with identical buffers reuses the cached ICB", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		ctx := backend.DriverContext{Driver: d}
		prog := rmsProg(t)
		bufs := VMBuffers{Weights: w}
		require.NoError(t, runner.ExecutePlanned(ctx, prog, program.VMRuntimeState{MaxTokensToGen: 1}, 4096, bufs))
		require.NoError(t, runner.ExecutePlanned(ctx, prog, program.VMRuntimeState{MaxTokensToGen: 1}, 4096, bufs))
		assert.Equal(t, 1, runner.graph.CacheLen())
	})

	t.Run("multi-token loop dispatches loopCount times without error", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		ctx := backend.DriverContext{Driver: d}
		err := runner.ExecutePlanned(ctx, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 20}, 4096, VMBuffers{Weights: w})
		assert.NoError(t, err)
	})

	t.Run("nil and empty programs are a no-op", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		ctx := backend.DriverContext{Driver: d}
		assert.NoError(t, runner.ExecutePlanned(ctx, nil, program.VMRuntimeState{}, 4096, VMBuffers{Weights: w}))
		assert.NoError(t, runner.ExecutePlanned(ctx, &program.KernelProgram{}, program.VMRuntimeState{}, 4096, VMBuffers{Weights: w}))
		assert.Nil(t, runner.graph)
	})

	t.Run("missing memory manager is an error", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		runner.SetMemoryManager(nil)
		err := runner.ExecutePlanned(backend.DriverContext{Driver: d}, rmsProg(t), program.VMRuntimeState{}, 4096, VMBuffers{Weights: w})
		assert.ErrorContains(t, err, "failed to ensure VM device buffers")
	})

	t.Run("state upload failure is wrapped", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		runner.driver = newH2DFailDriver(t)
		err := runner.ExecutePlanned(backend.DriverContext{Driver: d}, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 1}, 4096, VMBuffers{Weights: w})
		assert.ErrorIs(t, err, assert.AnError)
		assert.ErrorContains(t, err, "failed to upload VM runtime state")
	})

	t.Run("compile failure is wrapped", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		runner.driver = newPlanFailDriver(t)
		err := runner.ExecutePlanned(backend.DriverContext{Driver: d}, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 1}, 4096, VMBuffers{Weights: w})
		assert.Error(t, err)
		assert.ErrorContains(t, err, "ExecutePlanned:")
	})

	t.Run("compiled-region cache is bounded", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		ctx := backend.DriverContext{Driver: d}
		bufs := VMBuffers{Weights: w}
		const generations = graph.DEFAULT_CACHE_LIMIT * 5
		for i := 0; i < generations; i++ {
			require.NoError(t, runner.ExecutePlanned(ctx, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 1}, 4096, bufs))
		}
		require.NotNil(t, runner.graph)
		assert.LessOrEqual(t, runner.graph.CacheLen(), graph.DEFAULT_CACHE_LIMIT,
			"the compiled-region cache grew with the number of distinct programs executed")
		assert.True(t, runner.graph.CacheHealthy(), "a retained region was released")

		require.NoError(t, runner.Close())
		assert.Nil(t, runner.graph)
	})

	t.Run("fluent builder chain produces an executable program", func(t *testing.T) {
		prog, err := program.NewProgramBuilder().
			RMSNorm(0, 1024, 2048, 4096, 1e-5, 0).
			QuantizedGEMV(2048, 4096, 6144, 4096, 4096, program.QUANT_Q_4_K).
			RoPE(6144, 6144, 32, 8, 128, 10000.0).
			FlashAttentionBatchedDecodeSplit(6144, 10000, 20000, 30000, 40000, 1, 32, 8, 128, 0.088, 50.0, 0).
			QuantizedGEMV(30000, 60000, 70000, 4096, 4096, program.QUANT_Q_4_K).
			ResidualAdd(0, 70000, 0, 4096, 1.0).
			RMSNorm(0, 80000, 2048, 4096, 1e-5, 0).
			QuantizedGEMV(2048, 90000, 100000, 4096, 11008, program.QUANT_Q_4_K).
			QuantizedGEMV(2048, 110000, 120000, 4096, 11008, program.QUANT_Q_4_K).
			SwiGLU(100000, 120000, 130000, 11008).
			QuantizedGEMV(130000, 140000, 150000, 11008, 4096, program.QUANT_Q_4_K).
			ResidualAdd(0, 150000, 0, 4096, 1.0).
			Halt().
			Build()
		require.NoError(t, err)
		require.NotNil(t, prog)
		assert.Equal(t, 14, prog.Len())

		runner, d, w := newPlannedRunner(t)
		err = runner.ExecutePlanned(backend.DriverContext{Driver: d}, prog, program.VMRuntimeState{MaxTokensToGen: 1}, 1<<16, VMBuffers{Weights: w})
		assert.NoError(t, err)
	})

	t.Run("CPU driver and engine execute RMSNorm end to end", func(t *testing.T) {
		ctx, eng, alloc := newEagerTestCtx(t)
		runner := NewVMRunner(ctx.Driver, eng)
		require.NotNil(t, runner)
		defer runner.Close()
		require.NoError(t, runner.EnsureBuffers(1024*1024))
		dWeights := alloc()
		bufs := VMBuffers{Weights: dWeights, KV: dWeights, OutputRing: dWeights, ReadyCount: dWeights, PinnedRows: dWeights}

		prog := rmsProg(t)
		assert.NoError(t, runner.ExecutePlanned(ctx, prog, program.VMRuntimeState{}, 1024, bufs))

		gb := &program.ProgramBuilder{}
		gb.RMSNorm(0, 1024, 2048, 256, 1e-5, 0)
		gb.Halt()
		gbProg, gerr := gb.Build()
		require.NoError(t, gerr)
		assert.NoError(t, runner.ExecutePlanned(ctx, gbProg, program.VMRuntimeState{}, 1024, bufs))

		assert.NoError(t, runner.ExecutePlanned(ctx, prog, program.VMRuntimeState{
			MaxTokensToGen: 16, EOSTokenID: 2, VocabSize: 32000,
		}, 1024, bufs))

		var st program.VMRuntimeState
		require.NoError(t, runner.ReadState(&st))
		assert.Equal(t, uint32(32000), uint32(st.VocabSize))
	})
}

func TestLayeredPrograms_WeightLayer(t *testing.T) {
	t.Run("without a map the pieces are the layers", func(t *testing.T) {
		lp := LayeredPrograms{Layers: make([]*program.KernelProgram, 3)}
		assert.Equal(t, 0, lp.WeightLayer(0))
		assert.Equal(t, 2, lp.WeightLayer(2))
	})

	t.Run("a looped stack maps several pieces onto one layer", func(t *testing.T) {
		lp := LayeredPrograms{Layers: make([]*program.KernelProgram, 4), LayerOf: []int{0, 1, 1, 2}}
		assert.Equal(t, 1, lp.WeightLayer(1))
		assert.Equal(t, 1, lp.WeightLayer(2), "the second visit of layer 1 reads the same weights")
		assert.Equal(t, 2, lp.WeightLayer(3))
	})

	t.Run("a piece past the map falls back to its own index", func(t *testing.T) {
		lp := LayeredPrograms{LayerOf: []int{5}}
		assert.Equal(t, 5, lp.WeightLayer(0))
		assert.Equal(t, 7, lp.WeightLayer(7))
	})
}

func TestStateBytes(t *testing.T) {
	t.Run("views the state in place, word 0 first", func(t *testing.T) {
		st := program.VMRuntimeState{TokenPos: 0x01020304}
		b := stateBytes(&st)
		assert.Len(t, b, int(unsafe.Sizeof(st)))
		assert.Equal(t, []byte{4, 3, 2, 1}, b[:4])
		b[0] = 5
		assert.Equal(t, int32(0x01020305), st.TokenPos)
	})
}
