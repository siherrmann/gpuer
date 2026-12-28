package program

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProgramBuilder_QSAGroupKey(t *testing.T) {
	t.Run("records the planes, the gain and the rope", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QSAGroupKey(1, 2, 3, 5, 4, 128, 1e-6, 0, RoPEConfig{Mode: RO_PE_LEADING, RotaryDim: 64, ThetaBase: 1e7}))
		assert.Equal(t, uint32(OP_QSA_GROUP_KEY), op.OpCode)
		assert.Equal(t, [3]uint64{1, 3, 2}, [3]uint64{op.InAOffset, op.InBOffset, op.OutOffset})
		assert.Equal(t, [3]int32{5, 4, 128}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, [2]float32{1e-6, 1e7}, [2]float32{op.ScalarParam1, op.ScalarParam2})
		assert.Equal(t, [4]uint32{64}, [4]uint32(op.Pad[1:5]), "no axes")
		assert.Zero(t, op.Flags)
	})

	t.Run("a head dim off the 32-float blocks is refused", func(t *testing.T) {
		_, err := NewProgramBuilder().QSAGroupKey(1, 2, 3, 5, 4, 100, 1e-6, 0, RoPEConfig{Mode: RO_PE_LEADING, RotaryDim: 64}).Build()
		require.Error(t, err)
	})

	t.Run("more rotary dims than the head has are refused", func(t *testing.T) {
		_, err := NewProgramBuilder().QSAGroupKey(1, 2, 3, 5, 4, 128, 1e-6, 0, RoPEConfig{Mode: RO_PE_LEADING, RotaryDim: 130}).Build()
		require.Error(t, err)
	})

	t.Run("without rotary dims and base the whole head turns by base 10000", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QSAGroupKey(1, 2, 3, 5, 4, 128, 1e-6, 0, RoPEConfig{Mode: RO_PE_LEADING}))
		assert.Equal(t, uint32(128), op.Pad[1])
		assert.Equal(t, float32(10000), op.ScalarParam2)
	})

	t.Run("records the axes of the frequencies", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QSAGroupKey(1, 2, 3, 5, 4, 128, 1e-6, 0, RoPEConfig{Mode: RO_PE_LEADING, RotaryDim: 64, AxisPairs: [2]int{12, 10}, AxisRows: 8}))
		assert.Equal(t, [4]uint32{64, 10, 10, 8}, [4]uint32(op.Pad[1:5]))
	})

	for name, rope := range map[string]RoPEConfig{
		"another rope mode":              {Mode: RO_PE_NEO_X, RotaryDim: 64},
		"an odd rotary dim":              {Mode: RO_PE_LEADING, RotaryDim: 63},
		"more axis pairs than there are": {Mode: RO_PE_LEADING, RotaryDim: 64, AxisPairs: [2]int{30, 10}, AxisRows: 5},
		"positions for too few rows":     {Mode: RO_PE_LEADING, RotaryDim: 64, AxisPairs: [2]int{12, 10}, AxisRows: 4},
	} {
		t.Run(name+" is refused", func(t *testing.T) {
			_, err := NewProgramBuilder().QSAGroupKey(1, 2, 3, 5, 4, 128, 1e-6, 0, rope).Build()
			require.ErrorContains(t, err, "QSAGroupKey")
		})
	}
}

func TestProgramBuilder_QSAScore(t *testing.T) {
	t.Run("records the operands, the heads and the group stride", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QSAScore(1, 2, 3, 6, 4, 128, 4, 512, 0.5))
		assert.Equal(t, uint32(OP_QSA_SCORE), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.AuxOffset, op.OutOffset})
		assert.Equal(t, [3]int32{6, 4, 128}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, [2]uint32{4, 512}, [2]uint32{op.Pad[1], op.Pad[2]})
		assert.Equal(t, float32(0.5), op.ScalarParam1)
	})

	t.Run("a zero group stride is refused", func(t *testing.T) {
		_, err := NewProgramBuilder().QSAScore(1, 2, 3, 6, 4, 128, 4, 0, 0.5).Build()
		require.Error(t, err)
	})
}

func TestProgramBuilder_QSASelect(t *testing.T) {
	t.Run("records the operands and the budget", func(t *testing.T) {
		op := only(t, NewProgramBuilder().QSASelect(1, 2, 6, 4, 512, 128))
		assert.Equal(t, uint32(OP_QSA_SELECT), op.OpCode)
		assert.Equal(t, [2]uint64{1, 2}, [2]uint64{op.InAOffset, op.OutOffset})
		assert.Equal(t, int32(6), op.DimM)
		assert.Equal(t, [3]uint32{4, 512, 128}, [3]uint32{op.Pad[1], op.Pad[2], op.Pad[3]})
	})

	t.Run("a zero budget is refused", func(t *testing.T) {
		_, err := NewProgramBuilder().QSASelect(1, 2, 6, 4, 512, 0).Build()
		require.Error(t, err)
	})
}

func TestProgramBuilder_FlashAttentionQSA(t *testing.T) {
	t.Run("marks both passes and carries the selection", func(t *testing.T) {
		ops := NewProgramBuilder().FlashAttentionQSA(1, 2, 3, 4, 5, 2, 16, 2, 256, 0.0625, 1<<33, 7, 512, 4).Bytecode()
		require.Len(t, ops, 2)
		for _, op := range ops {
			assert.NotZero(t, op.Flags&FLASH_QSA_BIT)
			assert.Equal(t, uint64(1<<33), Join64(op.Pad[4], op.Pad[5]))
			assert.Equal(t, uint64(7), Join64(op.Pad[6], op.Pad[7]))
			assert.Equal(t, [2]float32{512, 4}, [2]float32{op.ScalarParam3, op.ScalarParam4})
		}
		assert.NotZero(t, ops[1].Flags&FLASH_SPLIT_MERGE_BIT)
	})

	t.Run("a zero group size is refused", func(t *testing.T) {
		_, err := NewProgramBuilder().FlashAttentionQSA(1, 2, 3, 4, 5, 2, 16, 2, 256, 0.0625, 6, 7, 512, 0).Build()
		require.Error(t, err)
	})
}
