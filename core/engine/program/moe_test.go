package program

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMoEScratchLayout(t *testing.T) {
	t.Run("lays the blocks out in order, each on its alignment", func(t *testing.T) {
		s := MoEScratchLayout(3, 2)
		assert.Zero(t, s.Ids)
		for _, off := range []uint64{s.Ids, s.Wts, s.Counts, s.Pairs, s.Active, s.NActive, s.Floats} {
			assert.Zerof(t, off%moeScratchAlignment, "offset %d is not aligned", off)
		}
		assert.Less(t, s.Ids, s.Wts)
		assert.Less(t, s.Wts, s.Counts)
		assert.Less(t, s.Counts, s.Pairs)
		assert.Less(t, s.Pairs, s.Active)
		assert.Less(t, s.Active, s.NActive)
		assert.Less(t, s.NActive, s.Floats)
	})

	t.Run("gives the ids and the weights one slot per token and expert", func(t *testing.T) {
		s := MoEScratchLayout(8, 4)
		assert.GreaterOrEqual(t, s.Wts-s.Ids, uint64(8*4))
		assert.GreaterOrEqual(t, s.Counts-s.Wts, uint64(8*4))
	})

	t.Run("gives the counts and the active list one slot per expert", func(t *testing.T) {
		s := MoEScratchLayout(1, 1)
		assert.GreaterOrEqual(t, s.Pairs-s.Counts, uint64(MoEMaxExperts))
		assert.GreaterOrEqual(t, s.NActive-s.Active, uint64(MoEMaxExperts))
	})

	t.Run("grows the pair list with the tokens", func(t *testing.T) {
		assert.Greater(t, MoEScratchLayout(16, 2).Floats, MoEScratchLayout(8, 2).Floats)
	})
}

func TestProgramBuilder_MoERoute(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoERoute(10, 20, 3, 128, 8, MOE_ROUTE_SIGMOID, 2.5, 7))
		assert.Equal(t, uint32(OP_MOE_ROUTE), op.OpCode)
		assert.Equal(t, uint64(10), op.InAOffset)
		assert.Equal(t, uint64(20), op.OutOffset)
		assert.Equal(t, [3]int32{3, 128, 8}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, MOE_ROUTE_SIGMOID, op.Flags)
		assert.Equal(t, float32(2.5), op.ScalarParam1)
		assert.Equal(t, uint32(7), op.Pad[0], "the layer selects the usage-counter row")
	})

	t.Run("does not set the fused-logits flag", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoERoute(10, 20, 3, 128, 8, 0, 1, 0))
		assert.Zero(t, op.Flags&MOE_ROUTE_FUSED_LOGITS)
	})
}

func TestProgramBuilder_MoEGateUp(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoEGateUp(1, 2, 3, 4, 2304, 576, 8, 1234, 5, 128, QUANT_Q_4_1))
		assert.Equal(t, uint32(OP_MOE_GATE_UP), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.OutOffset, op.AuxOffset})
		assert.Equal(t, [3]int32{2304, 576, 4}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, uint32(QUANT_Q_4_1), op.Flags)
		assert.Equal(t, [4]uint32{8, 1234, 5, 128}, [4]uint32{op.Pad[0], op.Pad[1], op.Pad[2], op.Pad[3]})
	})
}

func TestProgramBuilder_MoEDown(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoEDown(1, 2, 3, 4, 576, 2304, 8, 1234, 5, 128, QUANT_Q_4_1))
		assert.Equal(t, uint32(OP_MOE_DOWN), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.OutOffset, op.AuxOffset})
		assert.Equal(t, [3]int32{576, 2304, 4}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, [4]uint32{8, 1234, 5, 128}, [4]uint32{op.Pad[0], op.Pad[1], op.Pad[2], op.Pad[3]})
	})

	t.Run("uses the same field layout as the gate/up op", func(t *testing.T) {
		gu := only(t, NewProgramBuilder().MoEGateUp(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, QUANT_FP_32))
		dn := only(t, NewProgramBuilder().MoEDown(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, QUANT_FP_32))
		gu.OpCode = dn.OpCode
		assert.Equal(t, gu, dn)
	})
}

func TestProgramBuilder_MoECombine(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoECombine(1, 2, 3, 4, 5, 6, 2304, 8, true))
		assert.Equal(t, uint32(OP_MOE_COMBINE), op.OpCode)
		assert.Equal(t, uint64(1), op.InAOffset)
		assert.Equal(t, uint64(2), op.InBOffset)
		assert.Equal(t, uint64(3), op.IndexOffset)
		assert.Equal(t, uint64(4), op.OutOffset)
		assert.Equal(t, uint64(5), op.AuxOffset)
		assert.Equal(t, [3]int32{6, 2304, 8}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, MOE_COMBINE_SHARED, op.Flags)
	})

	t.Run("leaves the shared flag unset without a shared expert", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoECombine(1, 2, 3, 4, 5, 6, 2304, 8, false))
		assert.Zero(t, op.Flags&MOE_COMBINE_SHARED)
	})
}

func TestProgramBuilder_MoERouteFromHidden(t *testing.T) {
	t.Run("encodes the micro-op with the fused-logits flag", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoERouteFromHidden(1, 2, 3, 4, 5, 128, 2304, 8, MOE_ROUTE_RENORM, 1.5, 9))
		assert.Equal(t, uint32(OP_MOE_ROUTE), op.OpCode)
		assert.Equal(t, uint64(3), op.InAOffset, "the logits land where the plain route reads them")
		assert.Equal(t, uint64(1), op.InBOffset)
		assert.Equal(t, uint64(2), op.AuxOffset)
		assert.Equal(t, uint64(4), op.OutOffset)
		assert.Equal(t, [3]int32{5, 128, 8}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, MOE_ROUTE_RENORM|MOE_ROUTE_FUSED_LOGITS, op.Flags)
		assert.Equal(t, float32(1.5), op.ScalarParam1)
		assert.Equal(t, [2]uint32{9, 2304}, [2]uint32{op.Pad[0], op.Pad[1]})
	})

	t.Run("builds into a program", func(t *testing.T) {
		prog, err := NewProgramBuilder().MoERouteFromHidden(1, 2, 3, 4, 5, 128, 2304, 8, 0, 1, 0).Build()
		require.NoError(t, err)
		assert.Equal(t, 1, prog.Len())
	})
}

func TestProgramBuilder_MoEUp(t *testing.T) {
	t.Run("is the gate/up op under its own opcode with the bound", func(t *testing.T) {
		want := only(t, NewProgramBuilder().MoEGateUp(1, 2, 3, 4, 2304, 576, 8, 0, 5, 128, QUANT_MX_FP_4))
		want.OpCode, want.ScalarParam1 = uint32(OP_MOE_UP), 16
		assert.Equal(t, want, only(t, NewProgramBuilder().MoEUp(1, 2, 3, 4, 2304, 576, 8, 5, 128, QUANT_MX_FP_4, 16)))
	})
}

func TestMoEFormat(t *testing.T) {
	t.Run("names a plain format", func(t *testing.T) {
		qt, ok := MoEFormat(QUANT_FP_8_B)
		assert.True(t, ok)
		assert.Equal(t, backend.QUANT_FP_8_B, qt)
	})

	t.Run("tiered units and fp32 are no plain format", func(t *testing.T) {
		for _, q := range []VMQuantType{QUANT_MOE_TIER, QUANT_FP_32, 200} {
			_, ok := MoEFormat(q)
			assert.Falsef(t, ok, "%d", q)
		}
	})
}

func TestMoEQuant(t *testing.T) {
	t.Run("every expert format has its own quant, and back", func(t *testing.T) {
		seen := map[VMQuantType]bool{}
		for _, qt := range backend.MoEFormats {
			q, ok := MoEQuant(qt)
			require.Truef(t, ok, "%v", qt)
			assert.Falsef(t, seen[q], "%v", qt)
			seen[q] = true
			back, ok := MoEFormat(q)
			assert.True(t, ok)
			assert.Equal(t, qt, back)
		}
	})

	t.Run("a format without expert kernels has none", func(t *testing.T) {
		_, ok := MoEQuant(backend.QUANT_T_3_2)
		assert.False(t, ok)
	})
}
