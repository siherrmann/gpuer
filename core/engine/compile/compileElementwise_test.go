package compile

import (
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCompileGLU(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("SwiGLU", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.SwiGLU(0, 1024, 2048, 512) })
		cmds, consumed, err := compileGLU([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "swiglu_kernel", cmds[0].kernel)
	})

	t.Run("GeGLU", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.GeGLU(0, 1024, 2048, 512) })
		cmds, _, err := compileGLU([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "geglu_kernel", cmds[0].kernel)
	})
}

func TestCompileGELU(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.GELU(0, 1024, 512) })
		cmds, consumed, err := compileGELU([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gelu_kernel", cmds[0].kernel)
	})
}

func TestCompileSiLU(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.SiLU(0, 1024, 512) })
		cmds, consumed, err := compileSiLU([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "silu_kernel", cmds[0].kernel)
	})
}

func TestCompileSigmoid(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.Sigmoid(0, 1024, 512) })
		cmds, consumed, err := compileSigmoid([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "sigmoid_kernel", cmds[0].kernel)
	})
}

func TestCompileElementwiseMul(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.ElementwiseMul(0, 1024, 2048, 512) })
		cmds, consumed, err := compileElementwiseMul([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "mul_kernel", cmds[0].kernel)
	})
}

func TestCompileAddBias(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.AddBias(0, 1024, 4096, 8, 64) })
		cmds, consumed, err := compileAddBias([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "bias_add_kernel", cmds[0].kernel)
		assert.Equal(t, uint32(8), cmds[0].grid[0])
	})
}

func TestCompileScale(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.Scale(0, 1024, 512, 0.5) })
		cmds, consumed, err := compileScale([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "scale_kernel", cmds[0].kernel)
	})
}

func TestCompileElementwiseAdd(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.ElementwiseAdd(0, 1024, 2048, 512) })
		cmds, consumed, err := compileElementwiseAdd([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "add_kernel", cmds[0].kernel)
	})
}

func TestCompileClamp(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.Clamp(0, 1024, 512, -1, 1) })
		cmds, consumed, err := compileClamp([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "clamp_kernel", cmds[0].kernel)
	})
}

func TestCompileQuickGELU(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("plain", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.QuickGELUPlain(0, 1024, 512) })
		cmds, consumed, err := compileQuickGELU([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "quick_gelu_kernel", cmds[0].kernel)
	})

	t.Run("gated form has no kernel", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.QuickGELU(0, 1024, 2048, 512) })
		_, _, err := compileQuickGELU([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}
