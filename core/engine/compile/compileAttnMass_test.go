package compile

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func TestCompileAttnMass(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)
	mass, err := driver.Alloc(1 << 16)
	require.NoError(t, err)
	op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
		return b.AttnBlockMass(0, 0, 16, 8, 2, 128, 0.0884, 30, 512, 1536, 3)
	})
	compile := func(b PlannedBuffers) ([]plannedCmd, int, error) {
		var pool constPool
		return compileAttnMass([]program.VMMicroOp{op}, 0, b, &pool, driver)
	}

	t.Run("one command with the accumulator buffer", func(t *testing.T) {
		b := bufs
		b.AttnMass = mass
		cmds, n, err := compile(b)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_ATTN_BLOCK_MASS, cmds[0].kernel)
		assert.Equal(t, [3]uint32{16 * 8, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{32, 1, 1}, cmds[0].tg)
		assert.Len(t, cmds[0].bufArgs, 4)
		assert.Len(t, cmds[0].constOffsets, 9)
		assert.Len(t, cmds[0].trailingBufArgs, 2) // sink (nil here), seqPos
	})
	t.Run("needs the accumulator buffer", func(t *testing.T) {
		_, _, err := compile(bufs)
		assert.ErrorContains(t, err, "PlannedBuffers.AttnMass")
	})
	t.Run("a quantized KV pool selects the dequantizing kernel", func(t *testing.T) {
		b := bufs
		b.AttnMass = mass
		b.KVQuant, b.KVQuantFmt, b.KVQuantBlkBytes = bufs.KV, "q8_0", 36
		cmds, _, err := compile(b)
		require.NoError(t, err)
		assert.Equal(t, backend.KernelName("attn_block_mass_q8_0_kernel"), cmds[0].kernel)
		b.KVQuantFmt = "q4_1"
		cmds, _, err = compile(b)
		require.NoError(t, err)
		assert.Equal(t, backend.KernelName("attn_block_mass_q4_1_kernel"), cmds[0].kernel)
	})
	t.Run("a quantized KV pool needs a head dim that is a multiple of 32", func(t *testing.T) {
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.AttnBlockMass(0, 0, 16, 8, 2, 100, 0.1, 0, 0, 0, 0)
		})
		b := bufs
		b.AttnMass = mass
		b.KVQuant, b.KVQuantFmt, b.KVQuantBlkBytes = bufs.KV, "q8_0", 36
		var pool constPool
		_, _, err := compileAttnMass([]program.VMMicroOp{op}, 0, b, &pool, driver)
		assert.ErrorContains(t, err, "multiple of 32")
	})
	t.Run("geometry the kernel would skip without measuring is rejected", func(t *testing.T) {
		for _, c := range []struct{ heads, kvHeads, hd int }{
			{16, 8, backend.AttnMassMaxHeadDim + 4},
			{backend.AttnMassMaxHeads + 2, 2, 128},
		} {
			op := buildOp(t, func(pb *program.ProgramBuilder) *program.ProgramBuilder {
				return pb.AttnBlockMass(0, 0, 1, c.heads, c.kvHeads, c.hd, 0.1, 0, 0, 0, 0)
			})
			b := bufs
			b.AttnMass = mass
			var pool constPool
			_, _, err := compileAttnMass([]program.VMMicroOp{op}, 0, b, &pool, driver)
			assert.ErrorContains(t, err, "unsupported geometry", "heads %d, head dim %d", c.heads, c.hd)
		}
	})
}
