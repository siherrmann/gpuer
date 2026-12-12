package program

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestProgramBuilder_AttnBlockMass(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().AttnBlockMass(10, 20, 2, 8, 2, 256, 0.125, 30, 512, 64, 5))
		assert.Equal(t, uint32(OP_ATTN_BLOCK_MASS), op.OpCode)
		assert.Equal(t, uint64(10), op.InAOffset)
		assert.Equal(t, uint64(20), op.AuxOffset)
		assert.Equal(t, [3]int32{8, 2, 256}, [3]int32{op.DimN, op.DimM, op.DimK})
		assert.Equal(t, float32(0.125), op.ScalarParam1)
		assert.Equal(t, float32(30), op.ScalarParam2)
		assert.Equal(t, uint32(512), op.Flags, "the window is the whole flags word")
		assert.Equal(t, [3]uint32{2, 64, 5}, [3]uint32{op.Pad[0], op.Pad[1], op.Pad[2]})
	})

	t.Run("a batch below one counts as one row", func(t *testing.T) {
		op := only(t, NewProgramBuilder().AttnBlockMass(0, 0, 0, 1, 1, 64, 1, 0, 0, 0, 0))
		assert.Equal(t, uint32(1), op.Pad[0])
	})

	t.Run("carries no sink", func(t *testing.T) {
		op := only(t, NewProgramBuilder().AttnBlockMass(0, 0, 1, 1, 1, 64, 1, 0, 0, 0, 0))
		assert.Zero(t, op.Pad[3])
	})
}

func TestProgramBuilder_AttnBlockMassSink(t *testing.T) {
	t.Run("marks the sink and splits its byte offset over two words", func(t *testing.T) {
		const off = uint64(0x1_0000_0020)
		op := only(t, NewProgramBuilder().AttnBlockMassSink(10, 20, 2, 8, 2, 256, 0.125, 0, 0, 0, 3, off))
		assert.Equal(t, uint32(1), op.Pad[3])
		assert.Equal(t, uint32(0x20), op.Pad[4])
		assert.Equal(t, uint32(1), op.Pad[5])
		assert.Equal(t, off, Join64(op.Pad[4], op.Pad[5]))
	})

	t.Run("is the plain op in everything else", func(t *testing.T) {
		plain := only(t, NewProgramBuilder().AttnBlockMass(10, 20, 2, 8, 2, 256, 0.125, 30, 512, 64, 5))
		sink := only(t, NewProgramBuilder().AttnBlockMassSink(10, 20, 2, 8, 2, 256, 0.125, 30, 512, 64, 5, 0))
		sink.Pad[3] = 0
		assert.Equal(t, plain, sink)
	})
}
