package program

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDeltaProduct_MixedDim(t *testing.T) {
	t.Run("queries, keys and values of all updates", func(t *testing.T) {
		assert.Equal(t, 24*(128+3*(128+64)), DeltaProduct{Heads: 24, Updates: 3}.MixedDim())
	})
}

func TestDeltaProduct_ControlDim(t *testing.T) {
	t.Run("decay, update rates and gate", func(t *testing.T) {
		assert.Equal(t, 24+72+1536, DeltaProduct{Heads: 24, Updates: 3}.ControlDim())
	})
}

func TestDeltaProduct_StateFloats(t *testing.T) {
	t.Run("one key by value matrix per head", func(t *testing.T) {
		assert.Equal(t, 24*128*64, DeltaProduct{Heads: 24, Updates: 3}.StateFloats())
	})
}

func TestTokenSelectRows(t *testing.T) {
	t.Run("all rows of a short cache, fewer of a long one, never none", func(t *testing.T) {
		assert.Equal(t, 512, TokenSelectRows(512, 65536))
		assert.Equal(t, 32, TokenSelectRows(512, 1<<20))
		assert.Equal(t, 1, TokenSelectRows(512, 1<<30))
	})
}

func TestTokenMaskWords(t *testing.T) {
	t.Run("a started word counts", func(t *testing.T) {
		assert.Equal(t, 1, TokenMaskWords(1))
		assert.Equal(t, 1, TokenMaskWords(32))
		assert.Equal(t, 2, TokenMaskWords(33))
	})
}

func TestProgramBuilder_ClampedSquareReLU(t *testing.T) {
	t.Run("records the shape and the bound", func(t *testing.T) {
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_CLAMPED_SQUARE_RELU), OutOffset: 1, DimM: 2, DimN: 3, ScalarParam1: 16},
			only(t, NewProgramBuilder().ClampedSquareReLU(1, 2, 3, 16)))
	})

	t.Run("a zero bound is refused", func(t *testing.T) {
		_, err := NewProgramBuilder().ClampedSquareReLU(1, 2, 3, 0).Build()
		require.Error(t, err)
	})
}

func TestProgramBuilder_StreamRead(t *testing.T) {
	t.Run("records the operands and the shape", func(t *testing.T) {
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_STREAM_READ), InAOffset: 1, InBOffset: 2, AuxOffset: 3, OutOffset: 4, DimM: 5, DimN: 6, DimK: 7, ScalarParam1: 0.5},
			only(t, NewProgramBuilder().StreamRead(1, 2, 3, 4, 5, 6, 7, 0.5)))
	})

	t.Run("no streams are refused", func(t *testing.T) {
		_, err := NewProgramBuilder().StreamRead(1, 2, 3, 4, 5, 0, 7, 0.5).Build()
		require.Error(t, err)
	})
}

func TestProgramBuilder_StreamWrite(t *testing.T) {
	t.Run("records the operands and the shape", func(t *testing.T) {
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_STREAM_WRITE), InAOffset: 1, InBOffset: 2, AuxOffset: 3, OutOffset: 4, DimM: 5, DimN: 3, DimK: 7},
			only(t, NewProgramBuilder().StreamWrite(1, 2, 3, 4, 5, 3, 7)))
	})

	t.Run("more streams than the kernel holds are refused", func(t *testing.T) {
		_, err := NewProgramBuilder().StreamWrite(1, 2, 3, 4, 5, STREAM_WRITE_MAX+1, 7).Build()
		require.Error(t, err)
	})
}

func TestProgramBuilder_DeltaProduct(t *testing.T) {
	t.Run("the state and norm offsets keep all 64 bits", func(t *testing.T) {
		d := DeltaProduct{Mixed: 1, Control: 2, DecayBias: 3, DecayScale: 4, Norm: 5<<32 | 6, State: 7<<32 | 8, Heads: 9, Updates: 3, DecayMin: -1, Eps: 0.5}
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_DELTA_PRODUCT), InAOffset: 1, InBOffset: 2, AuxOffset: 3, IndexOffset: 4, OutOffset: 10, DimM: 11, DimN: 12, DimK: 9,
			ScalarParam1: -1, ScalarParam2: 0.5, Pad: [8]uint32{3, 8, 7, 6, 5}}, only(t, NewProgramBuilder().DeltaProduct(10, 11, 12, d)))
	})

	t.Run("no updates are refused", func(t *testing.T) {
		_, err := NewProgramBuilder().DeltaProduct(10, 11, 12, DeltaProduct{Heads: 9}).Build()
		require.Error(t, err)
	})
}

func TestProgramBuilder_TokenSelect(t *testing.T) {
	t.Run("records the operands, the budget and the slots", func(t *testing.T) {
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_TOKEN_SELECT), InAOffset: 1, InBOffset: 2, AuxOffset: 3, IndexOffset: 4, OutOffset: 5, DimM: 6, DimN: 7, DimK: 128,
			Pad: [8]uint32{9, 10}}, only(t, NewProgramBuilder().TokenSelect(1, 2, 3, 4, 5, 6, 7, 128, 9, 10)))
	})

	t.Run("a geometry the kernel does not hold is refused", func(t *testing.T) {
		for name, b := range map[string]*ProgramBuilder{
			"heads":           NewProgramBuilder().TokenSelect(1, 2, 3, 4, 5, 6, TOKEN_SELECT_MAX_HEADS+1, 32, 9, 10),
			"key dim":         NewProgramBuilder().TokenSelect(1, 2, 3, 4, 5, 6, 4, 100, 9, 10),
			"heads * key dim": NewProgramBuilder().TokenSelect(1, 2, 3, 4, 5, 6, 8, 256, 9, 10),
			"budget":          NewProgramBuilder().TokenSelect(1, 2, 3, 4, 5, 6, 4, 128, 0, 10),
		} {
			_, err := b.Build()
			require.Errorf(t, err, "%s", name)
		}
	})
}

func TestProgramBuilder_FlashAttentionMasked(t *testing.T) {
	t.Run("records the planes, the mask and the heads", func(t *testing.T) {
		assert.Equal(t, VMMicroOp{OpCode: uint32(OP_FLASH_ATTENTION_MASKED), InAOffset: 1, AuxOffset: 2, InBOffset: 3, IndexOffset: 4, OutOffset: 5, DimM: 6, DimN: 16, DimK: 128,
			ScalarParam1: 0.5, Pad: [8]uint32{2, 4096}}, only(t, NewProgramBuilder().FlashAttentionMasked(1, 2, 3, 4, 5, 6, 16, 2, 128, 4096, 0.5)))
	})

	t.Run("a geometry the kernel does not hold is refused", func(t *testing.T) {
		for name, b := range map[string]*ProgramBuilder{
			"head dim":             NewProgramBuilder().FlashAttentionMasked(1, 2, 3, 4, 5, 6, 16, 2, 512, 4096, 0.5),
			"heads per K/V head":   NewProgramBuilder().FlashAttentionMasked(1, 2, 3, 4, 5, 6, 12, 1, 128, 4096, 0.5),
			"heads over K/V heads": NewProgramBuilder().FlashAttentionMasked(1, 2, 3, 4, 5, 6, 16, 3, 128, 4096, 0.5),
		} {
			_, err := b.Build()
			require.Errorf(t, err, "%s", name)
		}
	})
}
