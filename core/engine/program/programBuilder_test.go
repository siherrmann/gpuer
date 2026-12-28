package program

import (
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestKernelProgram_Ops(t *testing.T) {
	t.Run("nil program has no ops", func(t *testing.T) {
		var p *KernelProgram
		assert.Nil(t, p.Ops())
	})
	t.Run("returns built ops", func(t *testing.T) {
		b := NewProgramBuilder().RMSNorm(0, 1024, 2048, 256, 1e-5, 0).DenseGEMV(2048, 4096, 0, 256, 512).SiLU(0, 1024, 256).Q4KGEMV(1024, 2048, 0, 256, 512)
		prog, err := b.Build()
		require.NoError(t, err)
		require.Len(t, prog.Ops(), 4)
		assert.Equal(t, uint32(OP_RMS_NORM), prog.Ops()[0].OpCode)
		assert.Equal(t, uint32(OP_DENSE_GEMV), prog.Ops()[1].OpCode)
		assert.Equal(t, uint32(OP_SI_LU), prog.Ops()[2].OpCode)
		assert.Equal(t, uint32(OP_Q_4_KGEMV), prog.Ops()[3].OpCode)
	})
	t.Run("hazard-prone sequence keeps its order", func(t *testing.T) {
		b := NewProgramBuilder()
		b.RMSNorm(0, 1024, 0, 256, 1e-5, 0)
		b.DenseGEMV(0, 2048, 1024, 256, 512)
		b.SiLU(1024, 0, 256)
		prog, err := b.Build()
		require.NoError(t, err)
		require.Equal(t, 3, prog.Len())
		assert.Equal(t, uint32(OP_RMS_NORM), prog.Ops()[0].OpCode)
		assert.Equal(t, uint32(OP_DENSE_GEMV), prog.Ops()[1].OpCode)
		assert.Equal(t, uint32(OP_SI_LU), prog.Ops()[2].OpCode)
	})
	t.Run("empty program has empty ops", func(t *testing.T) {
		prog, err := NewProgramBuilder().Build()
		require.NoError(t, err)
		assert.Empty(t, prog.Ops())
	})
}

func TestKernelProgram_Len(t *testing.T) {
	t.Run("nil program is zero", func(t *testing.T) {
		var p *KernelProgram
		assert.Equal(t, 0, p.Len())
	})
	t.Run("counts ops", func(t *testing.T) {
		prog, err := NewProgramBuilder().SiLU(0, 1, 8).GELU(0, 1, 8).Build()
		require.NoError(t, err)
		assert.Equal(t, 2, prog.Len())
	})
}

func TestNewProgramBuilder(t *testing.T) {
	t.Run("starts empty with spare capacity", func(t *testing.T) {
		b := NewProgramBuilder()
		require.NotNil(t, b)
		assert.Equal(t, 0, b.Len())
		assert.GreaterOrEqual(t, cap(b.Bytecode()), 128)
	})
	t.Run("builders are independent", func(t *testing.T) {
		a, c := NewProgramBuilder(), NewProgramBuilder()
		a.SiLU(0, 1, 8)
		assert.Equal(t, 0, c.Len())
	})
	t.Run("runtime state is 64 bytes and a micro op 112 bytes", func(t *testing.T) {
		assert.Equal(t, uintptr(64), unsafe.Sizeof(VMRuntimeState{}))
		assert.Equal(t, uintptr(112), unsafe.Sizeof(VMMicroOp{}))
	})
}

func TestProgramBuilder_Build(t *testing.T) {
	t.Run("nil builder errors", func(t *testing.T) {
		var b *ProgramBuilder
		p, err := b.Build()
		assert.Nil(t, p)
		assert.ErrorContains(t, err, "nil")
	})
	t.Run("sticky builder error is returned", func(t *testing.T) {
		b := NewProgramBuilder().Slice(0, 1, 2, 4, 3, 4)
		p, err := b.Build()
		assert.Nil(t, p)
		assert.ErrorContains(t, err, "Slice")
	})
	t.Run("second build copies and does not alias the first", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(0, 1, 8)
		p1, err := b.Build()
		require.NoError(t, err)
		p2, err := b.Build()
		require.NoError(t, err)
		b.Bytecode()[0].DimM = 99
		assert.Equal(t, int32(99), p1.Ops()[0].DimM, "first program shares the original array")
		assert.Equal(t, int32(8), p2.Ops()[0].DimM, "second program is a private copy")
	})
	t.Run("clear after build does not corrupt the built program", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(0, 1, 8)
		p, err := b.Build()
		require.NoError(t, err)
		b.Clear()
		b.GELU(0, 1, 4)
		assert.Equal(t, uint32(OP_SI_LU), p.Ops()[0].OpCode)
		assert.Equal(t, int32(8), p.Ops()[0].DimM)
	})
}

func TestProgramBuilder_Bytecode(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		assert.Empty(t, NewProgramBuilder().Bytecode())
	})
	t.Run("exposes emitted ops in order", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(0, 1, 8).Halt()
		bc := b.Bytecode()
		require.Len(t, bc, 2)
		assert.Equal(t, uint32(OP_SI_LU), bc[0].OpCode)
		assert.Equal(t, uint32(OP_HALT), bc[1].OpCode)
	})
}

func TestProgramBuilder_AppendRaw(t *testing.T) {
	t.Run("appends raw ops and chains", func(t *testing.T) {
		b := NewProgramBuilder()
		r := b.AppendRaw(VMMicroOp{OpCode: 7}, VMMicroOp{OpCode: 9})
		assert.Same(t, b, r)
		require.Equal(t, 2, b.Len())
		assert.Equal(t, uint32(7), b.Bytecode()[0].OpCode)
		assert.Equal(t, uint32(9), b.Bytecode()[1].OpCode)
	})
	t.Run("no ops is a no-op", func(t *testing.T) {
		assert.Equal(t, 0, NewProgramBuilder().AppendRaw().Len())
	})
	t.Run("appends after existing ops", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(0, 1, 8).AppendRaw(VMMicroOp{OpCode: 3})
		require.Equal(t, 2, b.Len())
		assert.Equal(t, uint32(3), b.Bytecode()[1].OpCode)
	})
}

func TestProgramBuilder_Len(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		b := NewProgramBuilder()
		assert.Equal(t, 0, b.Len())
		b.SiLU(0, 1, 8)
		assert.Equal(t, 1, b.Len())
		b.FlashAttentionBatchedDecodeSplit(0, 1, 2, 3, 4, 2, 8, 4, 256, 1.0, 0, 512)
		assert.Equal(t, 3, b.Len(), "split flash attention emits partial and merge")
	})
}

func TestProgramBuilder_Clear(t *testing.T) {
	t.Run("empties an unbuilt builder", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(0, 1, 8)
		b.Clear()
		assert.Equal(t, 0, b.Len())
	})
	t.Run("resets sticky error", func(t *testing.T) {
		b := NewProgramBuilder().Slice(0, 1, 2, 4, 3, 4)
		b.Clear()
		_, err := b.Build()
		assert.NoError(t, err)
	})
	t.Run("after build drops the shared array", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(0, 1, 8)
		_, err := b.Build()
		require.NoError(t, err)
		b.Clear()
		assert.Equal(t, 0, b.Len())
		b.GELU(0, 1, 4)
		p, err := b.Build()
		require.NoError(t, err)
		assert.Equal(t, 1, p.Len())
	})
}

func TestProgramBuilder_RMSNorm(t *testing.T) {
	t.Run("emits a single-batch norm", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RMSNorm(1, 2, 3, 256, 1e-5, 1))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_RMS_NORM), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 256, DimK: 1, ScalarParam1: 1e-5, Flags: 1}, op)
	})
}

func TestProgramBuilder_RMSNormBatched(t *testing.T) {
	t.Run("carries batch in DimK", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RMSNormBatched(1, 2, 3, 256, 1e-6, 0, 8))
		assert.Equal(t, int32(8), op.DimK)
		assert.Equal(t, int32(256), op.DimM)
		assert.Equal(t, float32(1e-6), op.ScalarParam1)
	})
	t.Run("non-positive batch is clamped to one", func(t *testing.T) {
		for _, bs := range []int{0, -3} {
			op := only(t, NewProgramBuilder().RMSNormBatched(1, 2, 3, 256, 1e-6, 0, bs))
			assert.Equal(t, int32(1), op.DimK)
		}
	})
}

func TestProgramBuilder_RMSNormBatchedWithResidualAdd(t *testing.T) {
	t.Run("sets residual bit and offset", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RMSNormBatchedWithResidualAdd(0, 1024, 2048, 3072, 256, 1e-5, 2, 4))
		assert.Equal(t, uint32(OP_RMS_NORM), op.OpCode)
		assert.Equal(t, int32(4), op.DimK, "batchSize carried in DimK")
		assert.Equal(t, uint64(3072), op.IndexOffset)
		assert.Equal(t, uint32(2)|RMS_NORM_ADD_RESIDUAL_BIT, op.Flags)
	})
	t.Run("non-positive batch is clamped to one", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RMSNormBatchedWithResidualAdd(0, 1, 2, 3, 16, 1e-5, 0, 0))
		assert.Equal(t, int32(1), op.DimK)
	})
}

func TestProgramBuilder_GemmaRMSNorm(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GemmaRMSNorm(1, 2, 3, 64, 1e-6))
		assert.Equal(t, uint32(OP_RMS_NORM), op.OpCode)
		assert.Zero(t, op.Flags, "norm type 0")
		assert.Equal(t, int32(1), op.DimK)
		assert.Equal(t, int32(64), op.DimM)
	})
}

func TestProgramBuilder_LayerNorm(t *testing.T) {
	t.Run("emits layer norm", func(t *testing.T) {
		op := only(t, NewProgramBuilder().LayerNorm(1, 2, 3, 4, 5, 64, 1e-5))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_LAYER_NORM), InAOffset: 1, InBOffset: 2, AuxOffset: 3, OutOffset: 4, DimM: 64, DimK: 5, ScalarParam1: 1e-5}, op)
	})
	t.Run("rows below one are clamped", func(t *testing.T) {
		op := only(t, NewProgramBuilder().LayerNorm(1, 2, 3, 4, 0, 64, 1e-5))
		assert.Equal(t, int32(1), op.DimK)
	})
	t.Run("missing gamma or beta is an error", func(t *testing.T) {
		for _, c := range [][2]uint64{{0, 3}, {2, 0}, {0, 0}} {
			b := NewProgramBuilder().LayerNorm(1, c[0], c[1], 4, 1, 64, 1e-5)
			assert.Equal(t, 0, b.Len())
			_, err := b.Build()
			assert.ErrorContains(t, err, "LayerNorm")
		}
	})
}

func TestProgramBuilder_QKNorm(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QKNorm(1, 2, 3, 4, 8, 4, 256, 1e-6, 5))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_QK_NORM), OutOffset: 1, InAOffset: 2, InBOffset: 3, AuxOffset: 4, DimN: 8, DimM: 4, DimK: 256, ScalarParam1: 1e-6, Flags: 5}, op)
		assert.Zero(t, op.ScalarParam2, "no V offset")
	})
}

func TestProgramBuilder_QKVNorm(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QKVNorm(1, 2, 77, 3, 4, 8, 4, 256, 1e-6, 0x101))
		assert.Equal(t, uint32(OP_QK_NORM), op.OpCode)
		assert.Equal(t, float32(77), op.ScalarParam2, "V offset travels in ScalarParam2")
		assert.Equal(t, uint32(0x101), op.Flags)
		assert.Equal(t, int32(8), op.DimN)
		assert.Equal(t, int32(4), op.DimM)
	})
}

func TestProgramBuilder_QKVNormWithVCacheFusion(t *testing.T) {
	t.Run("linear cache", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QKVNormWithVCacheFusion(0, 2048, 4096, 0, 1024, 8, 4, 256, 1e-5, 1, 65536, 4096, false))
		assert.Equal(t, uint32(OP_QK_NORM), op.OpCode)
		assert.Equal(t, uint32(1)|QK_NORM_FUSE_V_CACHE_BIT, op.Flags)
		assert.Equal(t, uint64(65536), op.IndexOffset)
		assert.Equal(t, float32(4096), op.ScalarParam2)
		assert.Equal(t, float32(4096), op.ScalarParam3)
	})
	t.Run("circular cache sets ring bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QKVNormWithVCacheFusion(0, 1, 2, 3, 4, 8, 4, 256, 1e-5, 0, 5, 512, true))
		assert.Equal(t, QK_NORM_FUSE_V_CACHE_BIT|QK_NORM_CIRCULAR_BIT, op.Flags)
	})
}

func TestProgramBuilder_RoPE(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPE(1, 2, 8, 4, 256, 10000))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_RO_PE_ROTATE), OutOffset: 1, InAOffset: 2, DimN: 8, DimM: 4, DimK: 256, ScalarParam1: 10000}, op)
	})
}

func TestProgramBuilder_DynamicRoPE(t *testing.T) {
	t.Run("is interleaved rope with full rotary dim", func(t *testing.T) {
		op := only(t, NewProgramBuilder().DynamicRoPE(1, 2, 8, 4, 256, 1e6, true))
		assert.Equal(t, uint32(OP_RO_PE_ROTATE), op.OpCode)
		assert.Equal(t, uint32(RO_PE_INTERLEAVED), op.Flags)
		assert.Equal(t, float32(1e6), op.ScalarParam1)
		assert.Equal(t, float32(256), op.ScalarParam2)
	})
	t.Run("isSWA does not change the emitted op", func(t *testing.T) {
		a := only(t, NewProgramBuilder().DynamicRoPE(1, 2, 8, 4, 64, 1e4, true))
		c := only(t, NewProgramBuilder().DynamicRoPE(1, 2, 8, 4, 64, 1e4, false))
		assert.Equal(t, a, c)
	})
}

func TestProgramBuilder_RoPEAdvanced(t *testing.T) {
	t.Run("defaults theta and rotary dim", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_NEO_X}))
		assert.Equal(t, float32(10000), op.ScalarParam1)
		assert.Equal(t, float32(128), op.ScalarParam2)
		assert.Equal(t, uint32(RO_PE_NEO_X), op.Flags)
	})
	t.Run("rotary dim larger than head dim falls back to full", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{RotaryDim: 999, ThetaBase: 5}))
		assert.Equal(t, float32(128), op.ScalarParam2)
		assert.Equal(t, float32(5), op.ScalarParam1)
	})
	t.Run("partial rotary dim is kept", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{RotaryDim: 64}))
		assert.Equal(t, float32(64), op.ScalarParam2)
	})
	t.Run("2D spatial packs the grid in AuxOffset", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_2_D_SPATIAL, SpatialH: 3, SpatialW: 5}))
		assert.Equal(t, uint64(3<<16|5), op.AuxOffset)
		assert.Equal(t, uint32(RO_PE_2_D_SPATIAL), op.Flags)
	})
	t.Run("fused K cache in NeoX mode", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_NEO_X, FuseKCache: true, Circular: true, KCacheOffset: 4096, WindowSize: 512}))
		assert.Equal(t, uint32(RO_PE_NEO_X)|RO_PE_FUSE_K_CACHE_BIT|RO_PE_CIRCULAR_BIT, op.Flags)
		assert.Equal(t, uint64(4096), op.AuxOffset)
		assert.Equal(t, uint64(512), op.IndexOffset)
	})
	t.Run("fused K cache linear has no circular bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_NEO_X, FuseKCache: true}))
		assert.Equal(t, uint32(RO_PE_NEO_X)|RO_PE_FUSE_K_CACHE_BIT, op.Flags)
	})
	t.Run("fuse is ignored outside NeoX", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_INTERLEAVED, FuseKCache: true, KCacheOffset: 9}))
		assert.Zero(t, op.Flags&RO_PE_FUSE_K_CACHE_BIT)
		assert.Zero(t, op.AuxOffset)
	})
	t.Run("batched decode sets its bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_NEO_X, BatchedDecode: true}))
		assert.Equal(t, uint32(RO_PE_NEO_X)|RO_PE_BATCHED_DECODE_BIT, op.Flags)
	})
	t.Run("leading dims rotate by one position per row", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_LEADING, RotaryDim: 32, BatchedDecode: true}))
		assert.Equal(t, uint32(RO_PE_LEADING)|RO_PE_BATCHED_DECODE_BIT, op.Flags)
		assert.Equal(t, float32(32), op.ScalarParam2)
		assert.Zero(t, op.Pad)
	})
	t.Run("leading dims carry the axes of three-axis positions", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_LEADING, RotaryDim: 64, AxisPairs: [2]int{12, 10}, AxisRows: 7}))
		assert.Equal(t, [8]uint32{10, 10, 7}, op.Pad)
	})
	t.Run("fused K cache wins over batched decode", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPEAdvanced(1, 2, 8, 4, 128, RoPEConfig{Mode: RO_PE_NEO_X, FuseKCache: true, BatchedDecode: true}))
		assert.Zero(t, op.Flags&RO_PE_BATCHED_DECODE_BIT)
	})
}

func TestRoPEConfig_axisPad(t *testing.T) {
	t.Run("no axes leave the words empty", func(t *testing.T) {
		pad, err := RoPEConfig{Mode: RO_PE_LEADING}.axisPad(64)
		require.NoError(t, err)
		assert.Zero(t, pad)
	})
	t.Run("what the rotation cannot do is refused", func(t *testing.T) {
		for name, cfg := range map[string]RoPEConfig{
			"axes of another mode":     {Mode: RO_PE_NEO_X, AxisPairs: [2]int{12, 10}, AxisRows: 1},
			"a fused K store":          {Mode: RO_PE_LEADING, FuseKCache: true},
			"more pairs than the dims": {Mode: RO_PE_LEADING, AxisPairs: [2]int{24, 10}, AxisRows: 1},
			"axes without rows":        {Mode: RO_PE_LEADING, AxisPairs: [2]int{12, 10}},
		} {
			_, err := cfg.axisPad(64)
			require.Errorf(t, err, "%s", name)
		}
		_, err := RoPEConfig{Mode: RO_PE_LEADING}.axisPad(63)
		require.Error(t, err, "odd dims")
	})
}

func TestProgramBuilder_RoPE2D(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RoPE2D(0, 2048, 8, 4, 256, 16, 8, 10000.0))
		assert.Equal(t, uint32(OP_RO_PE_ROTATE), op.OpCode)
		assert.Equal(t, uint32(RO_PE_2_D_SPATIAL), op.Flags)
		assert.Equal(t, uint64(16<<16|8), op.AuxOffset)
	})
}

func TestProgramBuilder_MRoPE(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MRoPE(1, 2, 28, 4, 128, 10, [2]int{16, 24}, 1e6, RO_PE_NEO_X))
		assert.Equal(t, VMMicroOp{
			OpCode: uint32(OP_M_RO_PE_ROTATE), InAOffset: 1, InBOffset: 2, DimN: 28, DimM: 4, DimK: 128,
			ScalarParam1: 1e6, ScalarParam2: 16, ScalarParam3: 24, ScalarParam4: 10, Flags: uint32(RO_PE_NEO_X),
		}, op)
	})
}

func TestProgramBuilder_KVStore(t *testing.T) {
	t.Run("linear", func(t *testing.T) {
		op := only(t, NewProgramBuilder().KVStore(1, 2, 3, 4, 4, 256, 0, false))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_KV_STORE), InAOffset: 1, InBOffset: 2, AuxOffset: 3, OutOffset: 4, DimM: 4, DimK: 256}, op)
	})
	t.Run("circular sets bit 0 and carries the window", func(t *testing.T) {
		op := only(t, NewProgramBuilder().KVStore(1, 2, 3, 4, 4, 256, 1536, true))
		assert.Equal(t, uint32(1), op.Flags)
		assert.Equal(t, float32(1536), op.ScalarParam2)
	})
	t.Run("shared kvStore helper flag matrix", func(t *testing.T) {
		cases := []struct {
			name              string
			circular, batched bool
			wantFlags         uint32
		}{
			{"neither", false, false, 0},
			{"circular", true, false, 1},
			{"batched", false, true, 2},
			{"both", true, true, 3},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				op := only(t, NewProgramBuilder().kvStore(1, 2, 3, 4, 2, 64, 100, c.circular, c.batched))
				assert.Equal(t, c.wantFlags, op.Flags)
				assert.Equal(t, int32(2), op.DimM)
				assert.Equal(t, int32(64), op.DimK)
				assert.Equal(t, float32(100), op.ScalarParam2)
				assert.Equal(t, uint64(3), op.AuxOffset)
				assert.Equal(t, uint64(4), op.OutOffset)
			})
		}
	})
}

func TestProgramBuilder_KVStoreBatchedDecode(t *testing.T) {
	t.Run("sets batched bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().KVStoreBatchedDecode(2048, 4096, 0, 65536, 4, 256, 4096, false))
		assert.Equal(t, uint32(OP_KV_STORE), op.OpCode)
		assert.Equal(t, uint32(2), op.Flags)
	})
	t.Run("combines with circular", func(t *testing.T) {
		op := only(t, NewProgramBuilder().KVStoreBatchedDecode(1, 2, 3, 4, 4, 256, 128, true))
		assert.Equal(t, uint32(3), op.Flags)
	})
}

func TestProgramBuilder_FlashAttentionBatchedDecodeSplit(t *testing.T) {
	t.Run("emits partial and merge with linear cache", func(t *testing.T) {
		b := NewProgramBuilder().FlashAttentionBatchedDecodeSplit(1, 2, 3, 4, 5, 2, 8, 4, 256, 0.5, 30, 512)
		require.Equal(t, 2, b.Len())
		p, m := b.Bytecode()[0], b.Bytecode()[1]
		assert.Equal(t, uint32(OP_FLASH_ATTENTION), p.OpCode)
		assert.NotZero(t, p.Flags&FLASH_SPLIT_PARTIAL_BIT)
		assert.Zero(t, p.Flags&FLASH_SPLIT_MERGE_BIT)
		assert.NotZero(t, m.Flags&FLASH_SPLIT_MERGE_BIT)
		assert.Zero(t, m.Flags&FLASH_SPLIT_PARTIAL_BIT)
		for _, op := range []VMMicroOp{p, m} {
			assert.NotZero(t, op.Flags&FLASH_BATCHED_DECODE_BIT)
			assert.Equal(t, uint32(512), op.Flags&FLASH_WINDOW_MASK)
			assert.Equal(t, uint64(1), op.InAOffset)
			assert.Equal(t, uint64(2), op.AuxOffset, "k cache")
			assert.Equal(t, uint64(3), op.InBOffset, "v cache")
			assert.Equal(t, uint64(4), op.OutOffset)
			assert.Equal(t, uint64(5), op.IndexOffset)
			assert.Equal(t, float32(0.5), op.ScalarParam1)
			assert.Equal(t, float32(30), op.ScalarParam2)
			assert.Equal(t, uint32(2), op.Pad[0])
			assert.Zero(t, op.Pad[1], "linear cache")
		}
	})
}

func TestProgramBuilder_FlashAttentionBatchedDecodeSplitRing(t *testing.T) {
	t.Run("carries the ring length in Pad[1]", func(t *testing.T) {
		b := NewProgramBuilder().FlashAttentionBatchedDecodeSplitRing(0, 1, 2, 3, 4, 2, 8, 4, 256, 1.0, 0, 512, 1536)
		require.Equal(t, 2, b.Len(), "partial and merge ops")
		for _, op := range b.Bytecode() {
			assert.Equal(t, uint32(512), op.Flags&FLASH_WINDOW_MASK, "the window stays the span")
			assert.Equal(t, uint32(2), op.Pad[0], "batch")
			assert.Equal(t, uint32(1536), op.Pad[1], "ring length")
		}
	})
	t.Run("batch below one is clamped", func(t *testing.T) {
		b := NewProgramBuilder().FlashAttentionBatchedDecodeSplitRing(0, 1, 2, 3, 4, 0, 8, 4, 256, 1.0, 0, 512, 0)
		for _, op := range b.Bytecode() {
			assert.Equal(t, uint32(1), op.Pad[0])
		}
	})
	t.Run("window is masked to 20 bits", func(t *testing.T) {
		b := NewProgramBuilder().FlashAttentionBatchedDecodeSplitRing(0, 1, 2, 3, 4, 1, 8, 4, 256, 1.0, 0, 1<<21|7, 0)
		assert.Equal(t, uint32(7), b.Bytecode()[0].Flags&FLASH_WINDOW_MASK)
	})
}

func TestProgramBuilder_DenseGEMV(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().DenseGEMV(1, 2, 3, 256, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_DENSE_GEMV), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 256, DimN: 512}, op)
	})
}

func TestProgramBuilder_Q4KGEMV(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Q4KGEMV(1, 2, 3, 256, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_Q_4_KGEMV), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 256, DimN: 512}, op)
	})
}

func TestProgramBuilder_Q6KGEMV(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Q6KGEMV(1, 2, 3, 256, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_Q_6_KGEMV), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 256, DimN: 512}, op)
	})
}

func TestProgramBuilder_QuantizedGEMVPinnedSplit(t *testing.T) {
	cases := []struct {
		name      string
		q         VMQuantType
		wantOp    VMOpCode
		wantFlags uint32
	}{
		{"q4k", QUANT_Q_4_K, OP_Q_4_KGEMV, GEMV_PINNED_SPLIT_BIT},
		{"q6k", QUANT_Q_6_K, OP_Q_6_KGEMV, GEMV_PINNED_SPLIT_BIT},
		{"q8_0 keeps its quant flag on the dense op", QUANT_Q_8_0, OP_DENSE_GEMV, GEMV_PINNED_SPLIT_BIT | uint32(QUANT_Q_8_0)},
		{"fp32", QUANT_FP_32, OP_DENSE_GEMV, GEMV_PINNED_SPLIT_BIT},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			op := only(t, NewProgramBuilder().QuantizedGEMVPinnedSplit(1, 2, 3, 4, 256, 512, 32, c.q))
			assert.Equal(t, uint32(c.wantOp), op.OpCode)
			assert.Equal(t, c.wantFlags, op.Flags)
			assert.Equal(t, uint64(4), op.AuxOffset, "pinned weights")
			assert.Equal(t, int32(32), op.DimK, "pinned rows")
			assert.Equal(t, int32(256), op.DimM)
			assert.Equal(t, int32(512), op.DimN)
		})
	}
}

func TestProgramBuilder_QuantizedGEMMActB(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QuantizedGEMMActB(1, 2, 3, 7, 64, 32))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_DENSE_GEMM), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 64, DimN: 32, DimK: 7, Flags: uint32(QUANT_FP_32) | GEMM_B_IN_ACT_POOL_BIT}, op)
	})
}

func TestProgramBuilder_Q4KGEMVWithResidualAdd(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Q4KGEMVWithResidualAdd(1, 2, 3, 4, 256, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_Q_4_KGEMV), InAOffset: 1, InBOffset: 2, OutOffset: 3, IndexOffset: 4, DimM: 256, DimN: 512, Flags: GEMV_RESIDUAL_ADD_BIT}, op)
		assert.Zero(t, op.Flags&GEMV_PINNED_SPLIT_BIT, "mutually exclusive with hot split")
	})
}

func TestProgramBuilder_QuantizedGEMV(t *testing.T) {
	t.Run("q6k dispatches the K-quant op", func(t *testing.T) {
		assert.Equal(t, uint32(OP_Q_6_KGEMV), only(t, NewProgramBuilder().QuantizedGEMV(1, 2, 3, 256, 512, QUANT_Q_6_K)).OpCode)
	})
	t.Run("q4k dispatches the K-quant op", func(t *testing.T) {
		assert.Equal(t, uint32(OP_Q_4_KGEMV), only(t, NewProgramBuilder().QuantizedGEMV(1, 2, 3, 256, 512, QUANT_Q_4_K)).OpCode)
	})
	t.Run("other types use the dense op with quant flag", func(t *testing.T) {
		for _, q := range []VMQuantType{QUANT_FP_32, QUANT_FP_16, QUANT_Q_8_0, QUANT_BF_16, QUANT_Q_4_0} {
			op := only(t, NewProgramBuilder().QuantizedGEMV(1, 2, 3, 256, 512, q))
			assert.Equal(t, uint32(OP_DENSE_GEMV), op.OpCode)
			assert.Equal(t, uint32(q), op.Flags)
			assert.Equal(t, uint64(2), op.InBOffset, "weights stay operand B")
			assert.Equal(t, int32(256), op.DimM)
			assert.Equal(t, int32(512), op.DimN)
		}
	})
}

func TestProgramBuilder_Q4KGEMM(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Q4KGEMM(1, 2, 3, 8, 256, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_Q_4_KGEMM), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimK: 8, DimM: 256, DimN: 512}, op)
	})
}

func TestProgramBuilder_QuantizedGEMM(t *testing.T) {
	t.Run("K-quants and fp32 use their dedicated ops", func(t *testing.T) {
		assert.Equal(t, uint32(OP_Q_4_KGEMM), only(t, NewProgramBuilder().QuantizedGEMM(1, 2, 3, 8, 256, 512, QUANT_Q_4_K)).OpCode)
		assert.Equal(t, uint32(OP_Q_6_KGEMM), only(t, NewProgramBuilder().QuantizedGEMM(1, 2, 3, 8, 256, 512, QUANT_Q_6_K)).OpCode)
		op := only(t, NewProgramBuilder().QuantizedGEMM(1, 2, 3, 8, 256, 512, QUANT_FP_32))
		assert.Equal(t, uint32(OP_DENSE_GEMM), op.OpCode)
		assert.Zero(t, op.Flags)
	})
	t.Run("legacy quants use dense gemm with quant flag", func(t *testing.T) {
		for _, q := range []VMQuantType{QUANT_Q_8_0, QUANT_Q_4_0, QUANT_Q_5_K, QUANT_BF_16, QUANT_PQ_2_0} {
			op := only(t, NewProgramBuilder().QuantizedGEMM(1, 2, 3, 8, 256, 512, q))
			assert.Equal(t, uint32(OP_DENSE_GEMM), op.OpCode)
			assert.Equal(t, uint32(q), op.Flags)
			assert.Equal(t, int32(8), op.DimK, "batch")
			assert.Equal(t, int32(256), op.DimM)
			assert.Equal(t, int32(512), op.DimN)
		}
	})
	t.Run("fp16 keeps the batch", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QuantizedGEMM(1, 2, 3, 8, 256, 512, QUANT_FP_16))
		assert.Equal(t, uint32(OP_DENSE_GEMM), op.OpCode)
		assert.Equal(t, int32(8), op.DimK)
		assert.Equal(t, uint32(QUANT_FP_16), op.Flags)
	})
}

func TestProgramBuilder_Q6KGEMM(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Q6KGEMM(1, 2, 3, 8, 256, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_Q_6_KGEMM), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 256, DimN: 512, DimK: 8}, op)
	})
}

func TestProgramBuilder_DenseGEMM(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().DenseGEMM(1, 2, 3, 8, 256, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_DENSE_GEMM), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 256, DimN: 512, DimK: 8}, op)
	})
}

func TestProgramBuilder_GeGLU(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GeGLU(1, 2, 3, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_GE_GLU), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 512}, op)
	})
}

func TestProgramBuilder_SwiGLU(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().SwiGLU(1, 2, 3, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_SWI_GLU), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 512}, op)
	})
}

func TestProgramBuilder_QuickGELUPlain(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QuickGELUPlain(1, 2, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_QUICK_GELU), InAOffset: 1, OutOffset: 2, DimM: 512, Flags: QUICK_GELU_PLAIN_BIT}, op)
	})
}

func TestProgramBuilder_QuickGELU(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QuickGELU(1, 2, 3, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_QUICK_GELU), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 512}, op)
		assert.Zero(t, op.Flags&QUICK_GELU_PLAIN_BIT, "gated form")
	})
}

func TestProgramBuilder_ReGLU(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ReGLU(1, 2, 3, 512))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_RE_GLU), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 512}, op)
	})
}

// unaryActivation checks the shared shape of GELU, SiLU and Sigmoid.
func unaryActivation(t *testing.T, emit func(b *ProgramBuilder, in, out uint64, dim int) *ProgramBuilder, code VMOpCode) {
	t.Helper()
	t.Run("emits op", func(t *testing.T) {
		op := only(t, emit(NewProgramBuilder(), 1, 2, 64))
		assert.Equal(t, VMMicroOp{OpCode: uint32(code), InAOffset: 1, OutOffset: 2, DimM: 64}, op)
	})
	t.Run("non-positive dim emits nothing", func(t *testing.T) {
		for _, d := range []int{0, -5} {
			b := emit(NewProgramBuilder(), 1, 2, d)
			assert.Equal(t, 0, b.Len())
		}
	})
}

func TestProgramBuilder_GELU(t *testing.T) {
	unaryActivation(t, (*ProgramBuilder).GELU, OP_GELU)
}

func TestProgramBuilder_SiLU(t *testing.T) {
	unaryActivation(t, (*ProgramBuilder).SiLU, OP_SI_LU)
}

func TestProgramBuilder_Sigmoid(t *testing.T) {
	unaryActivation(t, (*ProgramBuilder).Sigmoid, OP_SIGMOID)
}

func TestProgramBuilder_ElementwiseMul(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ElementwiseMul(1, 2, 3, 64))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_ELEMENTWISE_MUL), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 64}, op)
	})
}

func TestProgramBuilder_ResidualAdd(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ResidualAdd(1, 2, 3, 64, 0.5))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_ADD_RESIDUAL), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 64, ScalarParam1: 0.5}, op)
	})
}

func TestProgramBuilder_AddBias(t *testing.T) {
	t.Run("emits op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().AddBias(1, 2, 3, 4, 64))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_ADD_BIAS), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 4, DimN: 64}, op)
	})
	t.Run("rows below one are clamped", func(t *testing.T) {
		assert.Equal(t, int32(1), only(t, NewProgramBuilder().AddBias(1, 2, 3, 0, 64)).DimM)
	})
}

func TestProgramBuilder_Scale(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Scale(1, 2, 64, 0.125))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_SCALE), InAOffset: 1, OutOffset: 2, DimM: 64, ScalarParam1: 0.125}, op)
	})
}

func TestProgramBuilder_PLEUpdateWithScale(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().PLEUpdateWithScale(1, 2, 3, 35, 256, 2560, 0.25, QUANT_Q_8_0))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_PLE_UPDATE), InAOffset: 1, OutOffset: 2, IndexOffset: 3, DimM: 35, DimN: 256, DimK: 2560, ScalarParam1: 0.25, Flags: uint32(QUANT_Q_8_0)}, op)
	})
}

func TestProgramBuilder_PLEUpdate(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().PLEUpdate(1, 2, 3, 35, 256, 2560, QUANT_Q_4_K))
		assert.Equal(t, uint32(OP_PLE_UPDATE), op.OpCode)
		assert.Zero(t, op.ScalarParam1, "no projection scale")
		assert.Equal(t, uint32(QUANT_Q_4_K), op.Flags)
		assert.Equal(t, int32(35), op.DimM)
	})
}

func TestProgramBuilder_ThreadgroupBarrier(t *testing.T) {
	t.Run("on empty builder emits a grid sync op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ThreadgroupBarrier())
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_GRID_SYNC), Flags: 0x80}, op)
	})
	t.Run("otherwise flags the previous op", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(1, 2, 8).ThreadgroupBarrier()
		require.Equal(t, 1, b.Len())
		assert.Equal(t, uint32(OP_SI_LU), b.Bytecode()[0].OpCode)
		assert.Equal(t, uint32(0x80), b.Bytecode()[0].Flags)
	})
	t.Run("keeps existing flag bits", func(t *testing.T) {
		b := NewProgramBuilder().QuickGELUPlain(1, 2, 8).ThreadgroupBarrier()
		assert.Equal(t, QUICK_GELU_PLAIN_BIT|0x80, b.Bytecode()[0].Flags)
	})
}

func TestProgramBuilder_GridSync(t *testing.T) {
	t.Run("always emits a separate op", func(t *testing.T) {
		b := NewProgramBuilder().SiLU(1, 2, 8).GridSync()
		require.Equal(t, 2, b.Len())
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_GRID_SYNC), Flags: 0x80}, b.Bytecode()[1])
		assert.Zero(t, b.Bytecode()[0].Flags, "previous op untouched")
	})
}

func TestProgramBuilder_Barrier(t *testing.T) {
	t.Run("aliases GridSync", func(t *testing.T) {
		a := NewProgramBuilder().SiLU(1, 2, 8).Barrier()
		c := NewProgramBuilder().SiLU(1, 2, 8).GridSync()
		assert.Equal(t, c.Bytecode(), a.Bytecode())
	})
}

func TestProgramBuilder_Halt(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Halt())
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_HALT)}, op)
	})
}

func TestProgramBuilder_CausalConv1DSiLU(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().CausalConv1DSiLU(1, 2, 3, 4, 10, 8192, 4, 2))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_CAUSAL_CONV_1_D_SI_LU), InAOffset: 1, InBOffset: 2, AuxOffset: 3, OutOffset: 4, DimM: 10, DimN: 8192, DimK: 4, ScalarParam1: 2}, op)
	})
}

func TestProgramBuilder_L2NormQK(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().L2NormQK(5, 10, 16, 128, 1e-6))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_L_2_NORM_QK), OutOffset: 5, DimM: 10, DimN: 16, DimK: 128, ScalarParam1: 1e-6}, op)
	})
}

func TestProgramBuilder_GatedDeltaRule(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GatedDeltaRule(1, 2, 3, 4, 2, 5, 32, 16, 128, 1e-6, backend.DELTANET_GATE_SILU))
		assert.Equal(t, VMMicroOp{
			OpCode: uint32(OP_GATED_DELTA_RULE), AuxOffset: 1, InAOffset: 2, InBOffset: 3, OutOffset: 4,
			DimM: 32, DimN: 16, DimK: 128, ScalarParam1: 5, ScalarParam2: 1e-6, ScalarParam3: 2,
		}, op)
	})
}

func TestProgramBuilder_DeinterleaveHalves(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().DeinterleaveHalves(1, 2, 3, 10, 16, 128))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_DEINTERLEAVE_HALVES), InAOffset: 1, OutOffset: 2, AuxOffset: 3, DimM: 10, DimN: 16, DimK: 128}, op)
	})
}

func TestProgramBuilder_DeinterleaveQKV(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().DeinterleaveQKV(1, 2, 10, 128, 256))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_DEINTERLEAVE_QKV), InAOffset: 1, OutOffset: 2, DimM: 10, DimN: 128, DimK: 256}, op)
	})
}

func TestProgramBuilder_GroupNorm(t *testing.T) {
	t.Run("full parameters", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GroupNorm(1, 2, 3, 4, 2, 64, 8, 8, 32, 1e-5, false))
		assert.Equal(t, uint32(OP_GROUP_NORM), op.OpCode)
		assert.Equal(t, uint32(32)<<GROUP_NORM_NUM_GROUPS_SHIFT|GROUP_NORM_HAS_GAMMA_BIT|GROUP_NORM_HAS_BETA_BIT, op.Flags)
		assert.Equal(t, int32(64), op.DimM)
		assert.Equal(t, int32(8), op.DimN)
		assert.Equal(t, int32(8), op.DimK)
		assert.Equal(t, uint32(2), op.Pad[0], "batch")
		assert.Equal(t, uint64(3), op.AuxOffset, "beta")
	})
	t.Run("absent gamma and beta clear their bits", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GroupNorm(1, 0, 0, 4, 1, 64, 8, 8, 32, 1e-5, false))
		assert.Equal(t, uint32(32)<<GROUP_NORM_NUM_GROUPS_SHIFT, op.Flags)
	})
	t.Run("only gamma", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GroupNorm(1, 2, 0, 4, 1, 64, 8, 8, 1, 1e-5, false))
		assert.NotZero(t, op.Flags&GROUP_NORM_HAS_GAMMA_BIT)
		assert.Zero(t, op.Flags&GROUP_NORM_HAS_BETA_BIT)
	})
	t.Run("weights in act pool sets the shared bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GroupNorm(1, 2, 3, 4, 1, 64, 8, 8, 32, 1e-5, true))
		assert.NotZero(t, op.Flags&RMS_NORM_WEIGHT_IN_ACT_POOL_BIT)
	})
	t.Run("non-positive group count becomes one", func(t *testing.T) {
		op := only(t, NewProgramBuilder().GroupNorm(1, 0, 0, 4, 1, 64, 8, 8, 0, 1e-5, false))
		assert.Equal(t, uint32(1), op.Flags>>GROUP_NORM_NUM_GROUPS_SHIFT)
	})
}

func TestProgramBuilder_NearestUpsample2D(t *testing.T) {
	t.Run("emits op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().NearestUpsample2D(1, 2, 2, 64, 8, 8, 2))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_UPSAMPLE_2_D), InAOffset: 1, OutOffset: 2, DimM: 64, DimN: 8, DimK: 8, Flags: 2, Pad: [8]uint32{2}}, op)
	})
	t.Run("non-positive scale becomes one", func(t *testing.T) {
		assert.Equal(t, uint32(1), only(t, NewProgramBuilder().NearestUpsample2D(1, 2, 1, 4, 8, 8, 0)).Flags)
	})
}

func TestProgramBuilder_CFGGuidance(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().CFGGuidance(1, 2, 3, 4096, 7.5))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_CFG_GUIDANCE), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 4096, ScalarParam1: 7.5}, op)
	})
}

func TestProgramBuilder_CFGRescale(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().CFGRescale(1, 2, 4096, 0.7))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_CFG_RESCALE), InAOffset: 1, OutOffset: 2, DimM: 4096, ScalarParam1: 0.7}, op)
	})
}

func TestProgramBuilder_ConcatDualEmb(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ConcatDualEmb(1, 2, 3, 77, 768, 1280))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_CONCAT_DUAL_EMB), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 77, DimN: 768, DimK: 1280}, op)
	})
}

func TestConv2DPack(t *testing.T) {
	t.Run("packs six nibbles", func(t *testing.T) {
		f, ok := Conv2DPack(3, 5, 1, 2, 4, 6)
		require.True(t, ok)
		assert.Equal(t, uint32(3|5<<4|1<<8|2<<12|4<<16|6<<20), f)
	})
	t.Run("max value fits", func(t *testing.T) {
		f, ok := Conv2DPack(15, 15, 15, 15, 15, 15)
		assert.True(t, ok)
		assert.Equal(t, uint32(0xFFFFFF), f)
	})
	t.Run("zero is valid", func(t *testing.T) {
		f, ok := Conv2DPack(0, 0, 0, 0, 0, 0)
		assert.True(t, ok)
		assert.Zero(t, f)
	})
	t.Run("out of range is rejected", func(t *testing.T) {
		for _, c := range [][6]int{{16, 1, 1, 1, 0, 0}, {1, 16, 1, 1, 0, 0}, {1, 1, 16, 1, 0, 0}, {1, 1, 1, 16, 0, 0}, {1, 1, 1, 1, 16, 0}, {1, 1, 1, 1, 0, 16}, {-1, 1, 1, 1, 0, 0}} {
			f, ok := Conv2DPack(c[0], c[1], c[2], c[3], c[4], c[5])
			assert.False(t, ok, "%v", c)
			assert.Zero(t, f)
		}
	})
}

func TestConv2DUnpack(t *testing.T) {
	t.Run("round trips every valid geometry sample", func(t *testing.T) {
		for kH := 0; kH <= 15; kH += 5 {
			for sW := 0; sW <= 15; sW += 7 {
				f, ok := Conv2DPack(kH, 3, 2, sW, 1, 15-kH)
				require.True(t, ok)
				a, b, c, d, e, g := Conv2DUnpack(f)
				assert.Equal(t, [6]int32{int32(kH), 3, 2, int32(sW), 1, int32(15 - kH)}, [6]int32{a, b, c, d, e, g})
			}
		}
	})
	t.Run("ignores bits above the geometry", func(t *testing.T) {
		f, _ := Conv2DPack(3, 3, 1, 1, 1, 1)
		a, b, c, d, e, g := Conv2DUnpack(f | CONV_2D_HAS_BIAS_BIT | CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT)
		assert.Equal(t, [6]int32{3, 3, 1, 1, 1, 1}, [6]int32{a, b, c, d, e, g})
	})
	t.Run("zero", func(t *testing.T) {
		a, b, c, d, e, g := Conv2DUnpack(0)
		assert.Equal(t, [6]int32{}, [6]int32{a, b, c, d, e, g})
	})
}

func TestProgramBuilder_Conv2D(t *testing.T) {
	t.Run("emits op with packed geometry", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Conv2D(1, 2, 3, 4, 2, 16, 32, 8, 9, 3, 3, 1, 1, 1, 1, false))
		flags, _ := Conv2DPack(3, 3, 1, 1, 1, 1)
		assert.Equal(t, VMMicroOp{
			OpCode: uint32(OP_CONV_2_D), InAOffset: 1, InBOffset: 2, AuxOffset: 3, OutOffset: 4,
			DimM: 16, DimN: 8, DimK: 9, ScalarParam2: 32, Flags: flags, Pad: [8]uint32{2},
		}, op)
	})
	t.Run("weights in act pool sets a bit clear of the geometry", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Conv2D(1, 2, 3, 4, 1, 16, 32, 8, 8, 3, 3, 2, 2, 1, 1, true))
		assert.NotZero(t, op.Flags&CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT)
		kH, kW, sH, sW, pH, pW := Conv2DUnpack(op.Flags)
		assert.Equal(t, [6]int32{3, 3, 2, 2, 1, 1}, [6]int32{kH, kW, sH, sW, pH, pW})
	})
	t.Run("oversized geometry is an error", func(t *testing.T) {
		b := NewProgramBuilder().Conv2D(1, 2, 3, 4, 1, 16, 32, 8, 8, 16, 3, 1, 1, 0, 0, false)
		assert.Equal(t, 0, b.Len())
		_, err := b.Build()
		assert.ErrorContains(t, err, "Conv2D")
	})
	t.Run("zero bias offset is an error", func(t *testing.T) {
		b := NewProgramBuilder().Conv2D(1, 2, 0, 4, 1, 16, 32, 8, 8, 3, 3, 1, 1, 1, 1, false)
		assert.Equal(t, 0, b.Len())
		_, err := b.Build()
		assert.ErrorContains(t, err, "biasOffset")
	})
}

func TestProgramBuilder_ComputeEulerSchedule(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ComputeEulerSchedule(1, 2, 3, 4, 5, 1000, 20, 0.00085, 0.012))
		assert.Equal(t, VMMicroOp{
			OpCode: uint32(OP_COMPUTE_EULER_SCHEDULE), InAOffset: 1, InBOffset: 2, AuxOffset: 3, IndexOffset: 4, OutOffset: 5,
			DimM: 1000, DimN: 20, ScalarParam1: 0.00085, ScalarParam2: 0.012,
		}, op)
	})
}

func TestProgramBuilder_ElementwiseAdd(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ElementwiseAdd(1, 2, 3, 99))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_ELEMENTWISE_ADD), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 99}, op)
	})
}

func TestProgramBuilder_Clamp(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Clamp(1, 2, 99, -1, 1))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_CLAMP), InAOffset: 1, OutOffset: 2, DimM: 99, ScalarParam1: -1, ScalarParam2: 1}, op)
	})
}

func TestProgramBuilder_BiasAddNCHW(t *testing.T) {
	t.Run("weights pool", func(t *testing.T) {
		op := only(t, NewProgramBuilder().BiasAddNCHW(1, 2, 3, 2, 64, 100, false))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_BIAS_ADD_NCHW), InAOffset: 1, InBOffset: 2, OutOffset: 3, DimM: 2, DimN: 64, DimK: 100}, op)
	})
	t.Run("act pool sets flag", func(t *testing.T) {
		op := only(t, NewProgramBuilder().BiasAddNCHW(1, 2, 3, 2, 64, 100, true))
		assert.Equal(t, RMS_NORM_WEIGHT_IN_ACT_POOL_BIT, op.Flags)
	})
}

func TestProgramBuilder_Slice(t *testing.T) {
	t.Run("emits op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Slice(1, 2, 10, 8, 2, 4))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_SLICE), InAOffset: 1, OutOffset: 2, DimM: 10, DimN: 8, DimK: 2, Pad: [8]uint32{4}}, op)
	})
	t.Run("slice reaching the end is allowed", func(t *testing.T) {
		assert.Equal(t, 1, NewProgramBuilder().Slice(1, 2, 10, 8, 4, 4).Len())
	})
	t.Run("invalid ranges are errors", func(t *testing.T) {
		cases := map[string][2]int{"negative start": {-1, 2}, "zero length": {0, 0}, "negative length": {2, -1}, "past the end": {6, 4}}
		for name, c := range cases {
			t.Run(name, func(t *testing.T) {
				b := NewProgramBuilder().Slice(1, 2, 10, 8, c[0], c[1])
				assert.Equal(t, 0, b.Len())
				_, err := b.Build()
				assert.ErrorContains(t, err, "Slice")
			})
		}
	})
}

func TestProgramBuilder_TransposePermute(t *testing.T) {
	t.Run("4D identity", func(t *testing.T) {
		op := only(t, NewProgramBuilder().TransposePermute(1, 2, []int{2, 3, 4, 5}, []int{0, 1, 2, 3}))
		assert.Equal(t, int32(2), op.DimM)
		assert.Equal(t, int32(3), op.DimN)
		assert.Equal(t, int32(4), op.DimK)
		assert.Equal(t, uint32(5), op.Pad[0])
		assert.Equal(t, uint32(0|1<<2|2<<4|3<<6), op.Flags)
	})
	t.Run("2D is left padded with unit dims", func(t *testing.T) {
		op := only(t, NewProgramBuilder().TransposePermute(1, 2, []int{2, 3}, []int{1, 0}))
		assert.Equal(t, int32(1), op.DimM)
		assert.Equal(t, int32(1), op.DimN)
		assert.Equal(t, int32(2), op.DimK)
		assert.Equal(t, uint32(3), op.Pad[0])
		assert.Equal(t, uint32(0|1<<2|3<<4|2<<6), op.Flags)
	})
	t.Run("3D permutation", func(t *testing.T) {
		op := only(t, NewProgramBuilder().TransposePermute(1, 2, []int{2, 3, 4}, []int{2, 0, 1}))
		assert.Equal(t, uint32(0|3<<2|1<<4|2<<6), op.Flags)
		assert.Equal(t, uint32(4), op.Pad[0])
	})
	t.Run("1D", func(t *testing.T) {
		op := only(t, NewProgramBuilder().TransposePermute(1, 2, []int{5}, []int{0}))
		assert.Equal(t, uint32(5), op.Pad[0])
		assert.Equal(t, uint32(0|1<<2|2<<4|3<<6), op.Flags)
	})
	t.Run("invalid arguments are errors", func(t *testing.T) {
		cases := map[string]struct{ shape, perm []int }{
			"length mismatch": {[]int{2, 3}, []int{0}},
			"empty":           {nil, nil},
			"rank five":       {[]int{1, 1, 1, 1, 1}, []int{0, 1, 2, 3, 4}},
			"zero dim":        {[]int{2, 0}, []int{0, 1}},
			"negative dim":    {[]int{2, -1}, []int{0, 1}},
			"duplicate perm":  {[]int{2, 3}, []int{0, 0}},
			"perm too large":  {[]int{2, 3}, []int{0, 2}},
			"negative perm":   {[]int{2, 3}, []int{-1, 0}},
		}
		for name, c := range cases {
			t.Run(name, func(t *testing.T) {
				b := NewProgramBuilder().TransposePermute(1, 2, c.shape, c.perm)
				assert.Equal(t, 0, b.Len())
				_, err := b.Build()
				assert.ErrorContains(t, err, "TransposePermute")
			})
		}
	})
}

func TestProgramBuilder_Hadamard(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Hadamard(1, 2, 4, 1024, 128, HADAMARD_SIGNS_BEFORE|HADAMARD_SIGNS_AFTER, 77, 9))
		assert.Equal(t, VMMicroOp{
			OpCode: uint32(OP_HADAMARD), InAOffset: 1, OutOffset: 2, DimM: 4, DimN: 1024, DimK: 128,
			Flags: 3, Pad: [8]uint32{77, 9},
		}, op)
	})
}

func TestProgramBuilder_SoftmaxRows(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().SoftmaxRows(1, 2, 8, 64, 0.125))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_SOFTMAX_ROWS), InAOffset: 1, OutOffset: 2, DimM: 8, DimN: 64, ScalarParam1: 0.125}, op)
		assert.Zero(t, op.Flags&SOFTMAX_CAUSAL_BIT)
	})
}

func TestProgramBuilder_SoftmaxRowsCausal(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().SoftmaxRowsCausal(1, 2, 8, 64, 16, 0.125))
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_SOFTMAX_ROWS), InAOffset: 1, OutOffset: 2, DimM: 8, DimN: 64, ScalarParam1: 0.125, Flags: SOFTMAX_CAUSAL_BIT, Pad: [8]uint32{16}}, op)
	})
}

func TestProgramBuilder_ConvTranspose2D(t *testing.T) {
	t.Run("emits op with packed geometry", func(t *testing.T) {
		op := only(t, NewProgramBuilder().ConvTranspose2D(1, 2, 3, 4, 2, 16, 32, 8, 9, 4, 4, 2, 2, 1, 1, true))
		flags, _ := Conv2DPack(4, 4, 2, 2, 1, 1)
		assert.Equal(t, VMMicroOp{
			OpCode: uint32(OP_CONV_TRANSPOSE_2_D), InAOffset: 1, InBOffset: 2, AuxOffset: 3, OutOffset: 4,
			DimM: 16, DimN: 8, DimK: 9, ScalarParam2: 32, Flags: flags | CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT, Pad: [8]uint32{2},
		}, op)
	})
	t.Run("oversized geometry is an error", func(t *testing.T) {
		b := NewProgramBuilder().ConvTranspose2D(1, 2, 3, 4, 1, 16, 32, 8, 8, 4, 4, 20, 2, 1, 1, false)
		assert.Equal(t, 0, b.Len())
		_, err := b.Build()
		assert.ErrorContains(t, err, "ConvTranspose2D")
	})
	t.Run("zero bias offset is an error", func(t *testing.T) {
		b := NewProgramBuilder().ConvTranspose2D(1, 2, 0, 4, 1, 16, 32, 8, 8, 4, 4, 2, 2, 1, 1, false)
		assert.Equal(t, 0, b.Len())
		_, err := b.Build()
		assert.ErrorContains(t, err, "biasOffset")
	})
}

func TestProgramBuilder_Pool2D(t *testing.T) {
	t.Run("average pooling", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Pool2D(1, 2, 2, 16, 8, 9, 2, 2, 2, 2, 0, 0, false))
		flags, _ := Conv2DPack(2, 2, 2, 2, 0, 0)
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_POOL_2_D), InAOffset: 1, OutOffset: 2, DimM: 16, DimN: 8, DimK: 9, Flags: flags, Pad: [8]uint32{2}}, op)
	})
	t.Run("max pooling sets its bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().Pool2D(1, 2, 1, 16, 8, 8, 3, 3, 2, 2, 1, 1, true))
		assert.NotZero(t, op.Flags&POOL_2_D_IS_MAX_BIT)
		kH, _, sH, _, pH, _ := Conv2DUnpack(op.Flags)
		assert.Equal(t, [3]int32{3, 2, 1}, [3]int32{kH, sH, pH})
	})
	t.Run("oversized geometry is an error", func(t *testing.T) {
		b := NewProgramBuilder().Pool2D(1, 2, 1, 16, 8, 8, 99, 3, 2, 2, 1, 1, true)
		assert.Equal(t, 0, b.Len())
		_, err := b.Build()
		assert.ErrorContains(t, err, "Pool2D")
	})
}

func TestProgramBuilder_kvStore(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().kvStore(1, 2, 3, 4, 2, 128, 512, false, false))
		assert.Equal(t, uint32(OP_KV_STORE), op.OpCode)
		assert.Equal(t, [4]uint64{1, 2, 3, 4}, [4]uint64{op.InAOffset, op.InBOffset, op.AuxOffset, op.OutOffset})
		assert.Equal(t, [2]int32{2, 128}, [2]int32{op.DimM, op.DimK})
		assert.Equal(t, float32(512), op.ScalarParam2)
		assert.Zero(t, op.Flags)
	})

	t.Run("the circular window is the low flag bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().kvStore(1, 2, 3, 4, 2, 128, 512, true, false))
		assert.Equal(t, uint32(1), op.Flags)
	})

	t.Run("the batched decode form is the second flag bit", func(t *testing.T) {
		op := only(t, NewProgramBuilder().kvStore(1, 2, 3, 4, 2, 128, 0, false, true))
		assert.Equal(t, uint32(2), op.Flags)
	})

	t.Run("both flags can be set at once", func(t *testing.T) {
		op := only(t, NewProgramBuilder().kvStore(1, 2, 3, 4, 2, 128, 512, true, true))
		assert.Equal(t, uint32(3), op.Flags)
	})
}

func TestProgramBuilder_LoRAGEMM(t *testing.T) {
	t.Run("encodes the micro-op reading B from the adapter pool", func(t *testing.T) {
		op := only(t, NewProgramBuilder().LoRAGEMM(1, 2, 3, 15, 2304, 8))
		assert.Equal(t, uint32(OP_DENSE_GEMM), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.InBOffset, op.OutOffset})
		assert.Equal(t, [3]int32{2304, 8, 15}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.NotZero(t, op.Flags&GEMM_B_IN_LORA_POOL_BIT)
		assert.Equal(t, uint32(QUANT_FP_32), op.Flags&^GEMM_B_IN_LORA_POOL_BIT, "the adapter matrices are dense fp32")
	})

	t.Run("does not read B from the activation pool", func(t *testing.T) {
		op := only(t, NewProgramBuilder().LoRAGEMM(1, 2, 3, 1, 8, 8))
		assert.Zero(t, op.Flags&GEMM_B_IN_ACT_POOL_BIT)
	})
}

func TestProgramBuilder_FlashAttentionBatchedDecodeSplitRingSink(t *testing.T) {
	const sink = uint64(0x5_0000_0055)

	t.Run("marks every op with the sink and its byte offset", func(t *testing.T) {
		prog, err := NewProgramBuilder().FlashAttentionBatchedDecodeSplitRingSink(1, 2, 3, 4, 5, 2, 8, 2, 128, 0.088, 0, 64, 0, sink).Build()
		require.NoError(t, err)
		require.NotZero(t, prog.Len())
		for i, op := range prog.Ops() {
			assert.NotZerof(t, op.Flags&FLASH_SINK_BIT, "op %d", i)
			assert.Equalf(t, sink, Join64(op.Pad[2], op.Pad[3]), "op %d", i)
		}
	})

	t.Run("is the plain ring form in everything else", func(t *testing.T) {
		plain, err := NewProgramBuilder().FlashAttentionBatchedDecodeSplitRing(1, 2, 3, 4, 5, 2, 8, 2, 128, 0.088, 0, 64, 0).Build()
		require.NoError(t, err)
		withSink, err := NewProgramBuilder().FlashAttentionBatchedDecodeSplitRingSink(1, 2, 3, 4, 5, 2, 8, 2, 128, 0.088, 0, 64, 0, 0).Build()
		require.NoError(t, err)
		require.Equal(t, plain.Len(), withSink.Len())
		for i := range plain.Ops() {
			want := plain.Ops()[i]
			want.Flags |= FLASH_SINK_BIT
			assert.Equalf(t, want, withSink.Ops()[i], "op %d", i)
		}
	})
}
