package engine

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/kvcache"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// capsEngine adds the optional managedDispatcher capability to a MathEngine.
type capsEngine struct {
	backend.MathEngine
}

func (capsEngine) SetManagedDispatch(backend.DriverContext, bool) {}
func (capsEngine) EncoderMemoryBarrier(backend.DriverContext)     {}

func TestCreateActivationMemoryPlan(t *testing.T) {
	t.Run("lays out every region back to back", func(t *testing.T) {
		p := CreateActivationMemoryPlan(4, 8, 2, 1, 2, 3, 1)
		assert.Equal(t, uint64(0), p.HiddenIn)
		assert.Equal(t, uint64(4), p.NormIn)
		assert.Equal(t, uint64(8), p.ActQ)
		assert.Equal(t, uint64(12), p.ActK)
		assert.Equal(t, uint64(14), p.ActV)
		assert.Equal(t, uint64(16), p.AttnScores)
		assert.Equal(t, uint64(22), p.AttnProbs)
		assert.Equal(t, uint64(28), p.AttnOut)
		assert.Equal(t, uint64(32), p.PostAttnNorm)
		assert.Equal(t, uint64(36), p.FFNIn)
		assert.Equal(t, uint64(40), p.FFNGate)
		assert.Equal(t, uint64(48), p.FFNUp)
		assert.Equal(t, uint64(56), p.FFNActOut)
		assert.Equal(t, uint64(64), p.FFNDownOut)
		assert.Equal(t, uint64(68), p.PLEScratch)
		assert.Equal(t, uint64(68+48*512), p.PLEGate)
		assert.Equal(t, p.PLEGate+512, p.HiddenOut)
		assert.Equal(t, p.HiddenOut+4, p.FinalNormWeights)
		assert.Equal(t, p.FinalNormWeights+4, p.TokenIds)
		assert.Equal(t, uint32(p.TokenIds+4), p.GridBarrierOffset)
		assert.Equal(t, p.GridBarrierOffset+64, p.TotalAllocFloats)
	})

	t.Run("non-positive batch size behaves like batch 1", func(t *testing.T) {
		want := CreateActivationMemoryPlan(4, 8, 2, 1, 2, 3, 1)
		assert.Equal(t, want, CreateActivationMemoryPlan(4, 8, 2, 1, 2, 3, 0))
		assert.Equal(t, want, CreateActivationMemoryPlan(4, 8, 2, 1, 2, 3, -5))
	})

	t.Run("batching grows the pool", func(t *testing.T) {
		one := CreateActivationMemoryPlan(4, 8, 2, 1, 2, 3, 1)
		two := CreateActivationMemoryPlan(4, 8, 2, 1, 2, 3, 2)
		assert.Greater(t, two.TotalAllocFloats, one.TotalAllocFloats)
		assert.Equal(t, uint64(8), two.NormIn)
	})

	t.Run("Gemma-4 E4B shaped plan feeds a layer program at the planned offsets", func(t *testing.T) {
		mem := CreateActivationMemoryPlan(2048, 8192, 16, 8, 128, 4096, 1)

		// Regions are laid out in a fixed order, so the offsets must ascend.
		ordered := []uint64{mem.HiddenIn, mem.NormIn, mem.ActQ, mem.ActK, mem.ActV, mem.AttnScores, mem.AttnProbs,
			mem.AttnOut, mem.PostAttnNorm, mem.FFNIn, mem.FFNGate, mem.FFNUp, mem.FFNActOut, mem.FFNDownOut,
			mem.PLEScratch, mem.PLEGate, mem.HiddenOut}
		for i := 1; i < len(ordered); i++ {
			assert.Greater(t, ordered[i], ordered[i-1], "region %d must start after region %d", i, i-1)
		}
		assert.Greater(t, uint64(mem.TotalAllocFloats), mem.HiddenOut)

		builder := program.NewProgramBuilder()
		builder.GemmaRMSNorm(mem.HiddenIn, 0, mem.NormIn, 2048, 1e-6)
		builder.QuantizedGEMV(mem.NormIn, 4096, mem.ActQ, 2048, 16*128, program.QUANT_Q_4_K)
		builder.QuantizedGEMV(mem.NormIn, 8192, mem.ActK, 2048, 8*128, program.QUANT_Q_4_K)
		builder.QuantizedGEMV(mem.NormIn, 12288, mem.ActV, 2048, 8*128, program.QUANT_Q_4_K)
		builder.QKNorm(mem.ActQ, mem.ActK, 16384, 16384, 16, 8, 128, 1e-6, 1)
		builder.DynamicRoPE(mem.ActQ, mem.ActK, 16, 8, 128, 10000.0, true)
		builder.KVStore(mem.ActK, mem.ActV, 0, 1048576, 8, 128, 512, true)
		builder.FlashAttentionBatchedDecodeSplit(mem.ActQ, 0, 1048576, mem.AttnOut, mem.AttnScores, 1, 16, 8, 128, 0.088, 50.0, 512)
		builder.QuantizedGEMV(mem.AttnOut, 20480, mem.FFNDownOut, 16*128, 2048, program.QUANT_Q_4_K)
		builder.ResidualAdd(mem.HiddenIn, mem.FFNDownOut, mem.HiddenIn, 2048, 1.0)
		builder.GemmaRMSNorm(mem.HiddenIn, 24576, mem.FFNIn, 2048, 1e-6)
		builder.QuantizedGEMV(mem.FFNIn, 28672, mem.FFNGate, 2048, 8192, program.QUANT_Q_4_K)
		builder.QuantizedGEMV(mem.FFNIn, 32768, mem.FFNUp, 2048, 8192, program.QUANT_Q_4_K)
		builder.GeGLU(mem.FFNGate, mem.FFNUp, mem.FFNActOut, 8192)
		builder.QuantizedGEMV(mem.FFNActOut, 36864, mem.FFNDownOut, 8192, 2048, program.QUANT_Q_4_K)
		builder.ResidualAdd(mem.HiddenIn, mem.FFNDownOut, mem.HiddenOut, 2048, 1.0)
		builder.Halt()

		prog, err := builder.Build()
		require.NoError(t, err)
		ops := prog.Ops()
		require.Equal(t, 18, prog.Len(), "flash-attention decode split emits a partial and a merge op")
		require.Len(t, ops, 18)

		want := []program.VMOpCode{
			program.OP_RMS_NORM, program.OP_Q_4_KGEMV, program.OP_Q_4_KGEMV, program.OP_Q_4_KGEMV,
			program.OP_QK_NORM, program.OP_RO_PE_ROTATE, program.OP_KV_STORE,
			program.OP_FLASH_ATTENTION, program.OP_FLASH_ATTENTION,
			program.OP_Q_4_KGEMV, program.OP_ADD_RESIDUAL, program.OP_RMS_NORM,
			program.OP_Q_4_KGEMV, program.OP_Q_4_KGEMV, program.OP_GE_GLU, program.OP_Q_4_KGEMV,
			program.OP_ADD_RESIDUAL, program.OP_HALT,
		}
		for i, w := range want {
			assert.Equal(t, uint32(w), ops[i].OpCode, "op %d", i)
		}

		assert.Equal(t, uint64(mem.HiddenIn), ops[0].InAOffset, "first norm reads the planned hidden state")
		assert.Equal(t, uint64(mem.NormIn), ops[0].OutOffset, "first norm writes the planned norm buffer")
		assert.Equal(t, uint64(mem.HiddenOut), ops[16].OutOffset, "the last residual lands in the planned hidden-out region")
	})
}

func TestNewVMRunner(t *testing.T) {
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	defer d.Close()

	t.Run("creates its own memory manager", func(t *testing.T) {
		r := NewVMRunner(d, nil)
		require.NotNil(t, r)
		assert.NotNil(t, r.Memory())
		require.NoError(t, r.Close())
	})
	t.Run("nil driver leaves the memory manager unset", func(t *testing.T) {
		r := NewVMRunner(nil, nil)
		require.NotNil(t, r)
		assert.Nil(t, r.Memory())
	})
}

func TestVMRunner_resolveEngineCaps(t *testing.T) {
	t.Run("plain engine has no optional capabilities", func(t *testing.T) {
		r := &VMRunner{mathEngine: mocks.NewMockMathEngine(t)}
		r.resolveEngineCaps()
		assert.Nil(t, r.md)
		assert.Nil(t, r.gpuProf)
	})
	t.Run("detects managed dispatch", func(t *testing.T) {
		r := &VMRunner{mathEngine: capsEngine{mocks.NewMockMathEngine(t)}}
		r.resolveEngineCaps()
		assert.NotNil(t, r.md)
	})
	t.Run("nil engine is tolerated", func(t *testing.T) {
		r := &VMRunner{}
		assert.NotPanics(t, r.resolveEngineCaps)
		assert.Nil(t, r.md)
	})
}

func TestVMRunner_SetMemoryManager(t *testing.T) {
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	defer d.Close()

	t.Run("replaces the memory manager", func(t *testing.T) {
		r := NewVMRunner(d, nil)
		other := kvcache.NewMemoryManager(d)
		r.SetMemoryManager(other)
		assert.Same(t, other, r.Memory())
	})
	t.Run("nil runner is a no-op", func(t *testing.T) {
		var r *VMRunner
		assert.NotPanics(t, func() { r.SetMemoryManager(kvcache.NewMemoryManager(d)) })
	})
}

func TestVMRunner_Memory(t *testing.T) {
	t.Run("nil runner has no memory", func(t *testing.T) {
		var r *VMRunner
		assert.Nil(t, r.Memory())
	})
	t.Run("returns the configured manager", func(t *testing.T) {
		d := cpu.NewDriver()
		require.NoError(t, d.Init())
		defer d.Close()
		m := kvcache.NewMemoryManager(d)
		assert.Same(t, m, (&VMRunner{memory: m}).Memory())
	})
}

func TestVMRunner_SetPLEBuffers(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	a, b, c := alloc(), alloc(), alloc()

	t.Run("forwards to the memory manager", func(t *testing.T) {
		m := kvcache.NewMemoryManager(ctx.Driver)
		r := &VMRunner{memory: m}
		r.SetPLEBuffers(a, b, c)
		assert.Equal(t, a.Uintptr(), m.PLETokenEmbd().Uintptr())
		assert.Equal(t, b.Uintptr(), m.PLEModelProj().Uintptr())
		assert.Equal(t, c.Uintptr(), m.PLEProjNorm().Uintptr())
	})
	t.Run("nil runner and nil memory are no-ops", func(t *testing.T) {
		var r *VMRunner
		assert.NotPanics(t, func() { r.SetPLEBuffers(a, b, c) })
		assert.NotPanics(t, func() { (&VMRunner{}).SetPLEBuffers(a, b, c) })
	})
}

func TestVMRunner_ClearGraphCache(t *testing.T) {
	t.Run("no graph yet is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { (&VMRunner{}).ClearGraphCache() })
	})
	t.Run("drops every cached program", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		require.NoError(t, runner.ExecutePlanned(backend.DriverContext{Driver: d}, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 1}, 4096, VMBuffers{Weights: w}))
		require.Equal(t, 1, runner.graph.CacheLen())
		runner.ClearGraphCache()
		assert.Equal(t, 0, runner.graph.CacheLen())
	})
}

func TestVMRunner_SetGraphCacheLimit(t *testing.T) {
	t.Run("nil runner is a no-op", func(t *testing.T) {
		var r *VMRunner
		assert.NotPanics(t, func() { r.SetGraphCacheLimit(5) })
	})
	t.Run("non-positive limits are ignored", func(t *testing.T) {
		r := &VMRunner{}
		r.SetGraphCacheLimit(0)
		r.SetGraphCacheLimit(-2)
		assert.Equal(t, 0, r.cacheLimit)
	})
	t.Run("stores the limit for a future graph", func(t *testing.T) {
		r := &VMRunner{}
		r.SetGraphCacheLimit(9)
		assert.Equal(t, 9, r.cacheLimit)
	})
	t.Run("updates an existing graph", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		require.NoError(t, runner.ExecutePlanned(backend.DriverContext{Driver: d}, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 1}, 4096, VMBuffers{Weights: w}))
		runner.SetGraphCacheLimit(3)
		assert.Equal(t, 3, runner.graph.CacheLimit)
	})
}

func TestVMRunner_EnsureBuffers(t *testing.T) {
	t.Run("nil runner is an error", func(t *testing.T) {
		var r *VMRunner
		assert.Error(t, r.EnsureBuffers(1))
	})
	t.Run("nil memory manager is an error", func(t *testing.T) {
		assert.Error(t, (&VMRunner{}).EnsureBuffers(1))
	})
	t.Run("allocates state and activation buffers", func(t *testing.T) {
		ctx, eng, _ := newEagerTestCtx(t)
		r := NewVMRunner(ctx.Driver, eng)
		defer r.Close()
		require.NoError(t, r.EnsureBuffers(4096))
		assert.NotNil(t, r.Memory().StateBuffer())
		assert.NotNil(t, r.ActivationPool())
	})
}

func TestVMRunner_ActivationPool(t *testing.T) {
	t.Run("nil runner and nil memory give nil", func(t *testing.T) {
		var r *VMRunner
		assert.Nil(t, r.ActivationPool())
		assert.Nil(t, (&VMRunner{}).ActivationPool())
	})
	t.Run("returns the scratchpad of the memory manager", func(t *testing.T) {
		runner, _, _ := newPlannedRunner(t)
		require.NoError(t, runner.EnsureBuffers(1024))
		assert.NotNil(t, runner.ActivationPool())
		assert.Equal(t, runner.Memory().ActivationScratchpad().Uintptr(), runner.ActivationPool().Uintptr())
	})
}

func TestVMRunner_ReadState(t *testing.T) {
	t.Run("nil runner, nil memory and nil state are no-ops", func(t *testing.T) {
		var r *VMRunner
		var st program.VMRuntimeState
		assert.NoError(t, r.ReadState(&st))
		assert.NoError(t, (&VMRunner{}).ReadState(&st))
		runner, _, _ := newPlannedRunner(t)
		assert.NoError(t, runner.ReadState(nil))
	})
	t.Run("no state buffer yet leaves the state untouched", func(t *testing.T) {
		ctx, _, _ := newEagerTestCtx(t)
		r := NewVMRunner(ctx.Driver, nil)
		defer r.Close()
		st := program.VMRuntimeState{VocabSize: 5}
		assert.NoError(t, r.ReadState(&st))
		assert.Equal(t, uint32(5), uint32(st.VocabSize))
	})
	t.Run("reads back the uploaded runtime state", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		want := program.VMRuntimeState{MaxTokensToGen: 1, EOSTokenID: 7, VocabSize: 100}
		require.NoError(t, runner.ExecutePlanned(backend.DriverContext{Driver: d}, rmsProg(t), want, 4096, VMBuffers{Weights: w}))
		var got program.VMRuntimeState
		require.NoError(t, runner.ReadState(&got))
		assert.Equal(t, want, got)
	})
	t.Run("propagates a device read error", func(t *testing.T) {
		runner, _, _ := newPlannedRunner(t)
		require.NoError(t, runner.EnsureBuffers(1024))
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyD2H(mock.Anything, mock.Anything).Return(assert.AnError).Once()
		runner.driver = drv
		var st program.VMRuntimeState
		assert.ErrorIs(t, runner.ReadState(&st), assert.AnError)
	})
}

func TestVMRunner_Close(t *testing.T) {
	t.Run("nil runner is a no-op", func(t *testing.T) {
		var r *VMRunner
		assert.NoError(t, r.Close())
	})
	t.Run("runner without graph or memory closes cleanly", func(t *testing.T) {
		assert.NoError(t, (&VMRunner{}).Close())
	})
	t.Run("releases the graph and the memory manager", func(t *testing.T) {
		runner, d, w := newPlannedRunner(t)
		require.NoError(t, runner.ExecutePlanned(backend.DriverContext{Driver: d}, rmsProg(t), program.VMRuntimeState{MaxTokensToGen: 1}, 4096, VMBuffers{Weights: w}))
		require.NotNil(t, runner.graph)
		require.NoError(t, runner.Close())
		assert.Nil(t, runner.graph)
	})
}

func TestActivationMemoryPlan_WithLoRA(t *testing.T) {
	base := ActivationMemoryPlan{TotalAllocFloats: 1000}

	t.Run("appends the two adapter buffers after the plan", func(t *testing.T) {
		p := base.WithLoRA(4, 8, 16)
		assert.Equal(t, uint64(1000), p.LoRATmp)
		assert.Equal(t, uint64(1000+4*8), p.LoRADelta)
		assert.Equal(t, uint32(1000+4*8+4*16), p.TotalAllocFloats)
	})

	t.Run("a rank of zero or less leaves the plan alone", func(t *testing.T) {
		assert.Equal(t, base, base.WithLoRA(4, 0, 16))
		assert.Equal(t, base, base.WithLoRA(4, -1, 16))
	})

	t.Run("leaves the buffers of the plan it extends where they are", func(t *testing.T) {
		in := ActivationMemoryPlan{TotalAllocFloats: 1000, HiddenIn: 7, AttnOut: 9}
		p := in.WithLoRA(4, 8, 16)
		assert.Equal(t, in.HiddenIn, p.HiddenIn)
		assert.Equal(t, in.AttnOut, p.AttnOut)
	})
}

func TestActivationMemoryPlan_WithMoE(t *testing.T) {
	base := ActivationMemoryPlan{TotalAllocFloats: 1000}
	const rows, experts, topK, inter, hidden = 4, 128, 8, 576, 2304

	t.Run("appends the routed-expert buffers in order", func(t *testing.T) {
		p := base.WithMoE(rows, experts, topK, inter, hidden)
		sc := program.MoEScratchLayout(rows, topK)
		assert.Equal(t, uint64(1000), p.MoELogits)
		assert.Equal(t, p.MoELogits+uint64(rows*experts), p.MoEScratch)
		assert.Equal(t, p.MoEScratch+sc.Floats, p.MoEAct)
		assert.Equal(t, p.MoEAct+uint64(rows*topK*inter), p.MoEY)
		assert.Equal(t, uint32(p.MoEY+uint64(rows*topK*hidden)), p.TotalAllocFloats)
	})

	t.Run("no experts or no top-k leaves the plan alone", func(t *testing.T) {
		assert.Equal(t, base, base.WithMoE(rows, 0, topK, inter, hidden))
		assert.Equal(t, base, base.WithMoE(rows, experts, 0, inter, hidden))
	})

	t.Run("stacks after the adapter buffers when both are asked for", func(t *testing.T) {
		p := base.WithLoRA(4, 8, 16).WithMoE(rows, experts, topK, inter, hidden)
		assert.Greater(t, p.MoELogits, p.LoRADelta)
	})
}
