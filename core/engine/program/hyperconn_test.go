package program

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestProgramBuilder_RMSNormGrouped(t *testing.T) {
	t.Run("records the groups, the rows and the norm type", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RMSNormGrouped(1, 2, 3, 5, 4, 2048, 1e-6, 0))
		assert.Equal(t, uint32(OP_RMS_NORM_GROUPED), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.InBOffset, op.OutOffset})
		assert.Equal(t, [3]int32{2048, 4, 5}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, float32(1e-6), op.ScalarParam1)
		assert.Zero(t, op.Flags)
	})
	t.Run("zero rows and groups count as one", func(t *testing.T) {
		op := only(t, NewProgramBuilder().RMSNormGrouped(0, 0, 0, 0, 0, 8, 1e-6, 1))
		assert.Equal(t, [2]int32{1, 1}, [2]int32{op.DimN, op.DimK})
	})
}

func TestProgramBuilder_HCMix(t *testing.T) {
	t.Run("records the operands and the shape", func(t *testing.T) {
		op := only(t, NewProgramBuilder().HCMix(1, 2, 3, 6, 4, 2048))
		assert.Equal(t, uint32(OP_HC_MIX), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.InBOffset, op.OutOffset})
		assert.Equal(t, [3]int32{6, 4, 2048}, [3]int32{op.DimM, op.DimN, op.DimK})
	})
}

func TestProgramBuilder_SigmoidGatedAdd(t *testing.T) {
	t.Run("records the operands, the shape and the scale", func(t *testing.T) {
		op := only(t, NewProgramBuilder().SigmoidGatedAdd(1, 2, 3, 6, 4, 2048, 2))
		assert.Equal(t, uint32(OP_SIGMOID_GATED_ADD), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.InBOffset, op.OutOffset})
		assert.Equal(t, [3]int32{6, 4, 2048}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, float32(2), op.ScalarParam1)
	})
}

func TestProgramBuilder_PLENgramGate(t *testing.T) {
	t.Run("records the four operands and the shape", func(t *testing.T) {
		op := only(t, NewProgramBuilder().PLENgramGate(1, 2, 3, 4, 6, 4, 2048))
		assert.Equal(t, uint32(OP_PLE_NGRAM_GATE), op.OpCode)
		assert.Equal(t, [4]uint64{1, 2, 3, 4}, [4]uint64{op.InAOffset, op.InBOffset, op.AuxOffset, op.OutOffset})
		assert.Equal(t, [3]int32{6, 4, 2048}, [3]int32{op.DimM, op.DimN, op.DimK})
	})
}
