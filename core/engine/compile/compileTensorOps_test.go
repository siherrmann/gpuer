package compile

import (
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCompileSlice(t *testing.T) {
	t.Run("compiles to one slice kernel command with a barrier", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Slice(0, 1024, 64, 128, 16, 32)
		})
		cmds, consumed, err := compileSlice([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "slice_kernel", cmds[0].kernel)
		assert.True(t, cmds[0].barrierAfter)
		assert.NotEmpty(t, cmds[0].bufArgs)
	})
}

func TestCompileTransposePermute(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("valid shape", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.TransposePermute(0, 1024, []int{2, 3, 4}, []int{2, 0, 1})
		})
		cmds, consumed, err := compileTransposePermute([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "transpose_permute_kernel", cmds[0].kernel)
	})

	t.Run("degenerate shape errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_TRANSPOSE_PERMUTE)}
		_, _, err := compileTransposePermute([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileSoftmaxRows(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("plain", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.SoftmaxRows(0, 1024, 8, 256, 1.0)
		})
		cmds, consumed, err := compileSoftmaxRows([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "softmax_kernel", cmds[0].kernel)
	})

	t.Run("causal", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.SoftmaxRowsCausal(0, 1024, 8, 256, 4, 1.0)
		})
		cmds, consumed, err := compileSoftmaxRows([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "softmax_causal_kernel", cmds[0].kernel)
	})
}
