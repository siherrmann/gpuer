package compile

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

// q41Gemv is one M=1 q4_1 projection of inDim to outDim.
func q41Gemv(in, weight, out uint64, inDim, outDim int32) program.VMMicroOp {
	return program.VMMicroOp{
		OpCode: uint32(program.OP_DENSE_GEMV), InAOffset: in, InBOffset: weight, OutOffset: out,
		DimM: inDim, DimN: outDim, Flags: uint32(program.QUANT_Q_4_1),
	}
}

func TestIsQ41Gemv(t *testing.T) {
	t.Run("accepts a q4_1 GEMV over a whole number of blocks", func(t *testing.T) {
		assert.True(t, isQ41Gemv(q41Gemv(0, 0, 64, 256, 64)))
	})

	t.Run("rejects another quant format", func(t *testing.T) {
		op := q41Gemv(0, 0, 64, 256, 64)
		op.Flags = uint32(program.QUANT_Q_4_K)
		assert.False(t, isQ41Gemv(op))
	})

	t.Run("rejects an input dimension that is not a whole number of blocks", func(t *testing.T) {
		assert.False(t, isQ41Gemv(q41Gemv(0, 0, 64, 300, 64)))
	})

	t.Run("rejects another opcode", func(t *testing.T) {
		op := q41Gemv(0, 0, 64, 256, 64)
		op.OpCode = uint32(program.OP_DENSE_GEMM)
		assert.False(t, isQ41Gemv(op))
	})

	t.Run("rejects a GEMV that carries any other flag", func(t *testing.T) {
		op := q41Gemv(0, 0, 64, 256, 64)
		op.Flags |= program.GEMV_RESIDUAL_ADD_BIT
		assert.False(t, isQ41Gemv(op), "a fused residual is not part of the fused kernels")
	})
}

func TestOverlap(t *testing.T) {
	t.Run("ranges that share an element overlap", func(t *testing.T) {
		assert.True(t, overlap(0, 10, 9, 10))
		assert.True(t, overlap(9, 10, 0, 10))
	})

	t.Run("a range inside another overlaps", func(t *testing.T) {
		assert.True(t, overlap(0, 100, 10, 1))
	})

	t.Run("ranges that just touch do not overlap", func(t *testing.T) {
		assert.False(t, overlap(0, 10, 10, 10))
		assert.False(t, overlap(10, 10, 0, 10))
	})

	t.Run("an empty first range overlaps nothing", func(t *testing.T) {
		assert.False(t, overlap(0, 0, 0, 10))
	})

	t.Run("an empty second range counts as the point it sits on", func(t *testing.T) {
		// The callers only ever pass positive counts, so the asymmetry does
		// not reach them; it is recorded here so a reader is not surprised.
		assert.True(t, overlap(0, 10, 5, 0))
		assert.False(t, overlap(0, 10, 10, 0))
	})
}

func TestCompileQ41Fused(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	var pool constPool
	const inDim, outDim = 256, 64

	swiGLU := func(gateOut, upOut, out uint64, n int32) program.VMMicroOp {
		return program.VMMicroOp{
			OpCode: uint32(program.OP_SWI_GLU), InAOffset: gateOut, InBOffset: upOut, OutOffset: out, DimM: n,
		}
	}

	t.Run("fuses gate, up and the SwiGLU into one kernel", func(t *testing.T) {
		ops := []program.VMMicroOp{
			q41Gemv(0, 0, 1024, inDim, outDim),
			q41Gemv(0, 4096, 2048, inDim, outDim),
			swiGLU(1024, 2048, 3072, outDim),
		}
		cmds, consumed, ok := compileQ41Fused(ops, 0, bufs, &pool)
		require.True(t, ok)
		assert.Equal(t, 3, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_GEMV_GATE_UP_Q4_1, cmds[0].kernel)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("refuses to fuse when the output overlaps the input it still reads", func(t *testing.T) {
		ops := []program.VMMicroOp{
			q41Gemv(0, 0, 1024, inDim, outDim),
			q41Gemv(0, 4096, 2048, inDim, outDim),
			swiGLU(1024, 2048, 0, outDim),
		}
		_, _, ok := compileQ41Fused(ops, 0, bufs, &pool)
		assert.False(t, ok)
	})

	t.Run("fuses three projections of one input", func(t *testing.T) {
		ops := []program.VMMicroOp{
			q41Gemv(0, 0, 1024, inDim, outDim),
			q41Gemv(0, 4096, 2048, inDim, outDim),
			q41Gemv(0, 8192, 3072, inDim, outDim),
		}
		cmds, consumed, ok := compileQ41Fused(ops, 0, bufs, &pool)
		require.True(t, ok)
		assert.Equal(t, 3, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_GEMV_X3_Q4_1, cmds[0].kernel)
	})

	t.Run("refuses three projections whose outputs overlap each other", func(t *testing.T) {
		ops := []program.VMMicroOp{
			q41Gemv(0, 0, 1024, inDim, outDim),
			q41Gemv(0, 4096, 1024, inDim, outDim),
			q41Gemv(0, 8192, 3072, inDim, outDim),
		}
		_, _, ok := compileQ41Fused(ops, 0, bufs, &pool)
		assert.False(t, ok)
	})

	t.Run("refuses a run that is not three ops long", func(t *testing.T) {
		ops := []program.VMMicroOp{q41Gemv(0, 0, 1024, inDim, outDim), q41Gemv(0, 4096, 2048, inDim, outDim)}
		_, _, ok := compileQ41Fused(ops, 0, bufs, &pool)
		assert.False(t, ok)
	})

	t.Run("refuses a first op that is not a q4_1 GEMV", func(t *testing.T) {
		ops := []program.VMMicroOp{
			{OpCode: uint32(program.OP_RMS_NORM)},
			q41Gemv(0, 4096, 2048, inDim, outDim),
			q41Gemv(0, 8192, 3072, inDim, outDim),
		}
		_, _, ok := compileQ41Fused(ops, 0, bufs, &pool)
		assert.False(t, ok)
	})

	t.Run("refuses projections of different inputs", func(t *testing.T) {
		ops := []program.VMMicroOp{
			q41Gemv(0, 0, 1024, inDim, outDim),
			q41Gemv(512, 4096, 2048, inDim, outDim),
			q41Gemv(0, 8192, 3072, inDim, outDim),
		}
		_, _, ok := compileQ41Fused(ops, 0, bufs, &pool)
		assert.False(t, ok)
	})
}
