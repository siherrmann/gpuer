package compile

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

// compileOne lowers a one-op program through fn and returns its commands.
func compileOne(t *testing.T, fn compileFn, bufs PlannedBuffers, driver backend.GPUDriver,
	build func(*program.ProgramBuilder) *program.ProgramBuilder) ([]plannedCmd, int, error) {
	t.Helper()
	var pool constPool
	return fn([]program.VMMicroOp{buildOp(t, build)}, 0, bufs, &pool, driver)
}

func TestCompileInklingDepthMix(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles to one depth-mix command per row", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileInklingDepthMix, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingDepthMix(0, 4096, 0, 8192, 4, 256, 3, 2, 1024, 1024, 1e-6)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_INKLING_DEPTH_MIX, cmds[0].kernel)
		assert.Equal(t, [3]uint32{4, 1, 1}, cmds[0].grid)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("reads the current state alone without bank states", func(t *testing.T) {
		cmds, _, err := compileOne(t, compileInklingDepthMix, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingDepthMix(0, 4096, 0, 8192, 4, 256, 0, 1, 0, 0, 1e-6)
			})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, cmds[0].bufArgs[0].RawPointer(), cmds[0].bufArgs[1].RawPointer())
	})

	t.Run("refuses a geometry the kernel cannot run", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingDepthMix(0, 4096, 0, 8192, 4, 256, 3, 2, 1024, 1024, 1e-6)
		})
		op.DimM = 0 // no rows
		_, _, err := compileInklingDepthMix([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "unsupported geometry")
	})

	t.Run("refuses a stride that does not fit in the constant word", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingDepthMix(0, 4096, 0, 8192, 4, 256, 3, 2, 1<<40, 1024, 1e-6)
		})
		_, _, err := compileInklingDepthMix([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "exceed 32 bits")
	})
}

func TestCompileInklingRowClip(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles to one row-clip command", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileInklingRowClip, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingRowClip(0, 4096, 0, 4, 256, 8, 0, 1, 0, 0)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_INKLING_ROW_CLIP, cmds[0].kernel)
	})

	t.Run("refuses a width past the kernel's own limit", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingRowClip(0, 4096, 0, 4, 1024, 8, 0, 1, 0, 0)
		})
		_, _, err := compileInklingRowClip([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "unsupported geometry")
	})

	t.Run("refuses to scale by position without the position buffer", func(t *testing.T) {
		var pool constPool
		noPos := bufs
		noPos.SeqPos = nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingRowClip(0, 4096, 0, 4, 256, 8, program.INKLING_CLIP_TAU, 1, 0, 0)
		})
		_, _, err := compileInklingRowClip([]program.VMMicroOp{op}, 0, noPos, &pool, driver)
		assert.ErrorContains(t, err, "SeqPos is nil")
	})
}

func TestCompileInklingShortConv(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles to the convolution and its history update", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileInklingShortConv, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingShortConv(0, 0, 4096, 8192, 0, 4, 512, 4, 1, 0, 1)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 2, "the history update is its own dispatch, ordered after the convolution")
		assert.Equal(t, backend.KERNEL_INKLING_SHORT_CONV, cmds[0].kernel)
		assert.Equal(t, backend.KERNEL_INKLING_CONV_HISTORY, cmds[1].kernel)
	})

	t.Run("refuses a geometry the kernel cannot run", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingShortConv(0, 0, 4096, 8192, 0, 4, 512, 4, 1, 0, 1)
		})
		op.DimN = 0 // no channels
		_, _, err := compileInklingShortConv([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "unsupported geometry")
	})

	t.Run("refuses the state-pool form without that pool", func(t *testing.T) {
		var pool constPool
		noState := bufs
		noState.DeltaNetState = nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingShortConvState(0, 0, 4096, 8192, 0, 4, 512, 4, 1, 0, 1)
		})
		_, _, err := compileInklingShortConv([]program.VMMicroOp{op}, 0, noState, &pool, driver)
		assert.ErrorContains(t, err, "needs PlannedBuffers")
	})
}

func TestCompileInklingLoopPrep(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles to one loop-prep command", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileInklingLoopPrep, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingLoopPrep(0, 4096, 8192, 4, 256, 1e-6)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_INKLING_LOOP_PREP, cmds[0].kernel)
		assert.True(t, cmds[0].barrierAfter)
	})
}

func TestCompileInklingLoopMix(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles to one loop-mix command", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileInklingLoopMix, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingLoopMix(0, 4096, 8192, 12288, 16384, 1024)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_INKLING_LOOP_MIX, cmds[0].kernel)
	})
}
