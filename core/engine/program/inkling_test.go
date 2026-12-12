package program

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestProgramBuilder_setErr(t *testing.T) {
	t.Run("keeps the first error", func(t *testing.T) {
		b := NewProgramBuilder()
		b.setErr(assert.AnError)
		b.setErr(errors.New("second"))
		assert.ErrorIs(t, b.err, assert.AnError)
	})

	t.Run("a nil error leaves the builder clean", func(t *testing.T) {
		b := NewProgramBuilder()
		b.setErr(nil)
		assert.NoError(t, b.err)
	})

	t.Run("Build reports it", func(t *testing.T) {
		b := NewProgramBuilder()
		b.setErr(assert.AnError)
		_, err := b.Build()
		assert.ErrorIs(t, err, assert.AnError)
	})
}

func TestLo32(t *testing.T) {
	t.Run("is the low word", func(t *testing.T) {
		assert.Equal(t, uint32(0xDEADBEEF), lo32(0x1234_DEADBEEF))
	})

	t.Run("is zero for a value that lives entirely above the word", func(t *testing.T) {
		assert.Zero(t, lo32(1<<32))
	})
}

func TestHi32(t *testing.T) {
	t.Run("is the high word", func(t *testing.T) {
		assert.Equal(t, uint32(0x1234), hi32(0x1234_DEADBEEF))
	})

	t.Run("is zero below the word boundary", func(t *testing.T) {
		assert.Zero(t, hi32(0xFFFFFFFF))
	})
}

func TestJoin64(t *testing.T) {
	t.Run("recombines a split offset", func(t *testing.T) {
		const off = uint64(0x1234_DEADBEEF)
		assert.Equal(t, off, Join64(lo32(off), hi32(off)))
	})

	t.Run("round trips every boundary value", func(t *testing.T) {
		for _, off := range []uint64{0, 1, 0xFFFFFFFF, 1 << 32, ^uint64(0)} {
			assert.Equalf(t, off, Join64(lo32(off), hi32(off)), "%#x", off)
		}
	})
}

func TestProgramBuilder_InklingDepthMix(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingDepthMix(1, 2, 3, 4, 5, 2304, 3, 2, 0x1_0000_0010, 0x2_0000_0020, 1e-6))
		assert.Equal(t, uint32(OP_INKLING_DEPTH_MIX), op.OpCode)
		assert.Equal(t, [4]uint64{1, 2, 3, 4}, [4]uint64{op.InAOffset, op.AuxOffset, op.InBOffset, op.OutOffset})
		assert.Equal(t, [3]int32{5, 2304, 3}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, uint32(2), op.Flags, "the query count is the flags word")
		assert.Equal(t, float32(1e-6), op.ScalarParam1)
		assert.Equal(t, uint64(0x1_0000_0010), Join64(op.Pad[0], op.Pad[1]))
		assert.Equal(t, uint64(0x2_0000_0020), Join64(op.Pad[2], op.Pad[3]))
	})

	t.Run("refuses a query count outside one to four", func(t *testing.T) {
		for _, n := range []int{0, 5} {
			b := NewProgramBuilder().InklingDepthMix(0, 0, 0, 0, 1, 8, 1, n, 0, 0, 0)
			_, err := b.Build()
			assert.ErrorContainsf(t, err, "unsupported", "nQuery=%d", n)
		}
	})

	t.Run("refuses more than seven bank states", func(t *testing.T) {
		_, err := NewProgramBuilder().InklingDepthMix(0, 0, 0, 0, 1, 8, 8, 1, 0, 0, 0).Build()
		assert.ErrorContains(t, err, "unsupported")
	})
}

func TestProgramBuilder_InklingRowClip(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingRowClip(1, 2, 3, 4, 2304, 8, INKLING_CLIP_SCALE, 0.5, 0.25, 0.125))
		assert.Equal(t, uint32(OP_INKLING_ROW_CLIP), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.OutOffset, op.InBOffset})
		assert.Equal(t, [3]int32{4, 2304, 8}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, INKLING_CLIP_SCALE, op.Flags)
		assert.Equal(t, [3]float32{0.5, 0.25, 0.125}, [3]float32{op.ScalarParam1, op.ScalarParam2, op.ScalarParam3})
	})

	t.Run("a head count below one counts as one", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingRowClip(0, 1, 0, 1, 8, 0, 0, 0, 0, 0))
		assert.Equal(t, int32(1), op.DimK)
	})
}

func TestProgramBuilder_InklingShortConv(t *testing.T) {
	t.Run("encodes the micro-op without the state pool", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingShortConv(1, 2, 3, 4, 5, 6, 512, 4, 3, 8, 1.5))
		assert.Equal(t, uint32(OP_INKLING_SHORT_CONV), op.OpCode)
		assert.Equal(t, [5]uint64{1, 2, 3, 4, 5}, [5]uint64{op.InAOffset, op.InBOffset, op.AuxOffset, op.OutOffset, op.IndexOffset})
		assert.Equal(t, [3]int32{6, 512, 4}, [3]int32{op.DimM, op.DimN, op.DimK})
		assert.Equal(t, INKLING_CONV_DYNAMIC, op.Flags)
		assert.Equal(t, float32(3), op.ScalarParam1)
		assert.Equal(t, float32(1.5), op.ScalarParam2)
		assert.Equal(t, uint32(8), op.Pad[0])
	})

	t.Run("leaves the dynamic flag unset without heads", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingShortConv(1, 2, 3, 4, 0, 6, 512, 4, 1, 0, 1))
		assert.Zero(t, op.Flags)
	})

	t.Run("rows per sequence below one counts as one", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingShortConv(1, 2, 3, 4, 0, 6, 512, 4, 0, 0, 1))
		assert.Equal(t, float32(1), op.ScalarParam1)
	})

	t.Run("refuses a kernel size outside two to eight", func(t *testing.T) {
		for _, k := range []int{1, 9} {
			_, err := NewProgramBuilder().InklingShortConv(1, 2, 3, 4, 0, 1, 8, k, 1, 0, 1).Build()
			assert.ErrorContainsf(t, err, "outside [2, 8]", "kernel=%d", k)
		}
	})

	t.Run("refuses channels that do not split into the heads", func(t *testing.T) {
		_, err := NewProgramBuilder().InklingShortConv(1, 2, 3, 4, 5, 1, 10, 4, 1, 3, 1).Build()
		assert.ErrorContains(t, err, "do not split")
	})

	t.Run("refuses an output that aliases the input", func(t *testing.T) {
		_, err := NewProgramBuilder().InklingShortConv(1, 2, 3, 1, 0, 1, 8, 4, 1, 0, 1).Build()
		assert.ErrorContains(t, err, "must not alias")
	})
}

func TestProgramBuilder_InklingShortConvState(t *testing.T) {
	t.Run("sets the state-pool flag", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingShortConvState(1, 2, 3, 4, 0, 6, 512, 4, 1, 0, 1))
		assert.Equal(t, INKLING_CONV_STATE_POOL, op.Flags)
	})

	t.Run("is the plain op in everything else", func(t *testing.T) {
		plain := only(t, NewProgramBuilder().InklingShortConv(1, 2, 3, 4, 5, 6, 512, 4, 3, 8, 1.5))
		state := only(t, NewProgramBuilder().InklingShortConvState(1, 2, 3, 4, 5, 6, 512, 4, 3, 8, 1.5))
		plain.Flags |= INKLING_CONV_STATE_POOL
		assert.Equal(t, plain, state)
	})
}

func TestProgramBuilder_inklingShortConv(t *testing.T) {
	t.Run("puts the pool bits it is given into the flags", func(t *testing.T) {
		op := only(t, NewProgramBuilder().inklingShortConv(1, 2, 3, 4, 0, 6, 512, 4, 1, 0, 1, INKLING_CONV_STATE_POOL))
		assert.Equal(t, INKLING_CONV_STATE_POOL, op.Flags)
	})

	t.Run("adds the dynamic bit to the pool bits", func(t *testing.T) {
		op := only(t, NewProgramBuilder().inklingShortConv(1, 2, 3, 4, 5, 6, 512, 4, 1, 8, 1, INKLING_CONV_STATE_POOL))
		assert.Equal(t, INKLING_CONV_STATE_POOL|INKLING_CONV_DYNAMIC, op.Flags)
	})

	t.Run("emits nothing when it rejects the geometry", func(t *testing.T) {
		b := NewProgramBuilder().inklingShortConv(1, 2, 3, 4, 0, 1, 8, 1, 1, 0, 1, 0)
		assert.Zero(t, b.Len())
	})
}

func TestProgramBuilder_InklingLoopPrep(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingLoopPrep(1, 2, 3, 4, 2304, 1e-6))
		assert.Equal(t, uint32(OP_INKLING_LOOP_PREP), op.OpCode)
		assert.Equal(t, [3]uint64{1, 2, 3}, [3]uint64{op.InAOffset, op.AuxOffset, op.OutOffset})
		assert.Equal(t, [2]int32{4, 2304}, [2]int32{op.DimM, op.DimN})
		assert.Equal(t, float32(1e-6), op.ScalarParam1)
	})
}

func TestProgramBuilder_InklingLoopMix(t *testing.T) {
	t.Run("encodes the micro-op", func(t *testing.T) {
		op := only(t, NewProgramBuilder().InklingLoopMix(1, 2, 3, 4, 5, 2304))
		assert.Equal(t, uint32(OP_INKLING_LOOP_MIX), op.OpCode)
		assert.Equal(t, [5]uint64{1, 2, 3, 4, 5}, [5]uint64{op.InAOffset, op.AuxOffset, op.InBOffset, op.IndexOffset, op.OutOffset})
		assert.Equal(t, int32(2304), op.DimM)
	})
}

func TestProgramBuilder_FlashAttentionRelBias(t *testing.T) {
	build := func(nRel, extent int) *ProgramBuilder {
		return NewProgramBuilder().FlashAttentionRelBias(1, 2, 3, 4, 5, 2, 8, 2, 128, 0.088, 64, 0,
			0x1_0000_0011, 0x2_0000_0022, 0x3_0000_0033, nRel, extent)
	}

	t.Run("marks every op of the attention with the relative bias and its buffers", func(t *testing.T) {
		b := build(16, 1024)
		prog, err := b.Build()
		require.NoError(t, err)
		require.NotZero(t, prog.Len())
		for i, op := range prog.Ops() {
			assert.NotZerof(t, op.Flags&FLASH_REL_BIAS_BIT, "op %d", i)
			assert.Equalf(t, uint64(0x3_0000_0033), Join64(op.Pad[2], op.Pad[3]), "op %d table", i)
			assert.Equalf(t, uint64(0x1_0000_0011), Join64(op.Pad[4], op.Pad[5]), "op %d rel", i)
			assert.Equalf(t, uint64(0x2_0000_0022), Join64(op.Pad[6], op.Pad[7]), "op %d sink", i)
			assert.Equalf(t, float32(16), op.ScalarParam3, "op %d width", i)
			assert.Equalf(t, float32(1024), op.ScalarParam4, "op %d extent", i)
		}
	})

	t.Run("refuses a bias width outside one to thirty-two", func(t *testing.T) {
		for _, n := range []int{0, 33} {
			_, err := build(n, 1024).Build()
			assert.ErrorContainsf(t, err, "unsupported relative bias", "nRel=%d", n)
		}
	})

	t.Run("refuses an extent below one", func(t *testing.T) {
		_, err := build(16, 0).Build()
		assert.ErrorContains(t, err, "unsupported relative bias")
	})
}

func TestProgramBuilder_MoERouteFromHiddenBias(t *testing.T) {
	t.Run("selects by sigmoid and bias and carries the bias offset", func(t *testing.T) {
		const bias = uint64(0x4_0000_0044)
		op := only(t, NewProgramBuilder().MoERouteFromHiddenBias(1, 2, bias, 3, 4, 5, 128, 2304, 8, 0, 1, 0))
		assert.NotZero(t, op.Flags&MOE_ROUTE_SIGMOID)
		assert.NotZero(t, op.Flags&MOE_ROUTE_SEL_BIAS)
		assert.NotZero(t, op.Flags&MOE_ROUTE_FUSED_LOGITS)
		assert.Equal(t, bias, Join64(op.Pad[2], op.Pad[3]))
	})
}

func TestProgramBuilder_MoEGateUpSiTU(t *testing.T) {
	t.Run("sets the SiTU flag and its two betas", func(t *testing.T) {
		op := only(t, NewProgramBuilder().MoEGateUpSiTU(1, 2, 3, 4, 2304, 576, 8, 1234, 5, 128, QUANT_Q_4_1, 4, 25))
		assert.NotZero(t, op.Flags&MOE_ACT_SITU)
		assert.Equal(t, [2]float32{4, 25}, [2]float32{op.ScalarParam1, op.ScalarParam2})
	})

	t.Run("is the plain gate/up op in everything else", func(t *testing.T) {
		plain := only(t, NewProgramBuilder().MoEGateUp(1, 2, 3, 4, 2304, 576, 8, 1234, 5, 128, QUANT_Q_4_1))
		situ := only(t, NewProgramBuilder().MoEGateUpSiTU(1, 2, 3, 4, 2304, 576, 8, 1234, 5, 128, QUANT_Q_4_1, 0, 0))
		plain.Flags |= MOE_ACT_SITU
		assert.Equal(t, plain, situ)
	})
}
