package compile

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func TestCompileHadamard(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)
	signs, err := driver.Alloc(1 << 16)
	require.NoError(t, err)
	withSigns := bufs
	withSigns.HadamardSigns = signs

	compileOne := func(t *testing.T, b PlannedBuffers, build func(*program.ProgramBuilder) *program.ProgramBuilder) (*constPool, []plannedCmd, int, error) {
		t.Helper()
		var pool constPool
		op := buildOp(t, build)
		cmds, n, err := compileHadamard([]program.VMMicroOp{op}, 0, b, &pool, driver)
		return &pool, cmds, n, err
	}

	t.Run("plain transform without signs", func(t *testing.T) {
		pool, cmds, n, err := compileOne(t, bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 3, 256, 64, 0, 0, 0)
		})
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		require.Len(t, cmds, 1)
		assert.Equal(t, string(backend.KERNEL_HADAMARD_TRANSFORM), string(cmds[0].kernel))
		assert.Equal(t, [3]uint32{4, 3, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{256, 1, 1}, cmds[0].tg)
		assert.True(t, cmds[0].barrierAfter)
		require.Len(t, cmds[0].bufArgs, 3)
		require.Len(t, cmds[0].constOffsets, 5)
		want := []uint32{3, 256, 64, 0, 0}
		for i, w := range want {
			assert.Equal(t, w, readConstU32(pool, cmds[0].constOffsets[i]), "const %d", i)
		}
		// without a sign table the third operand is a placeholder view of the input
		assert.Equal(t, cmds[0].bufArgs[0].RawPointer(), cmds[0].bufArgs[2].RawPointer())
	})

	t.Run("a transform without sign flags ignores a bound sign table", func(t *testing.T) {
		_, cmds, _, err := compileOne(t, withSigns, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 1<<15, 128, 0, 0, 0)
		})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, cmds[0].bufArgs[0].RawPointer(), cmds[0].bufArgs[2].RawPointer())
	})

	t.Run("sign table is sliced at Pad[0] floats", func(t *testing.T) {
		pool, cmds, _, err := compileOne(t, withSigns, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 2, 128, 128, program.HADAMARD_SIGNS_BEFORE|program.HADAMARD_SIGNS_AFTER, 10, 0)
		})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		got := cmds[0].bufArgs[2]
		assert.Equal(t, uintptr(40), got.RawPointer()-signs.RawPointer())
		assert.Equal(t, int64(128*4), got.Size())
		assert.Equal(t, program.HADAMARD_SIGNS_BEFORE|program.HADAMARD_SIGNS_AFTER, readConstU32(pool, cmds[0].constOffsets[3]))
	})

	t.Run("permutation out of place is accepted and forwarded", func(t *testing.T) {
		pool, cmds, _, err := compileOne(t, bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 64, 64, 0, 0, 7)
		})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uint32(7), readConstU32(pool, cmds[0].constOffsets[4]))
	})

	errCases := []struct {
		name  string
		bufs  PlannedBuffers
		build func(*program.ProgramBuilder) *program.ProgramBuilder
		want  string
	}{
		{"signs flag without sign table", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 64, 64, program.HADAMARD_SIGNS_BEFORE, 0, 0)
		}, "HadamardSigns"},
		{"zero rows", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 0, 64, 64, 0, 0, 0)
		}, "unsupported geometry"},
		{"zero block", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 64, 0, 0, 0, 0)
		}, "unsupported geometry"},
		{"block above 1024", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 2048, 2048, 0, 0, 0)
		}, "unsupported geometry"},
		{"block not a power of two", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 96, 96, 0, 0, 0)
		}, "unsupported geometry"},
		{"width smaller than block", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 32, 64, 0, 0, 0)
		}, "unsupported geometry"},
		{"width not a multiple of block", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(0, 4096, 1, 96, 64, 0, 0, 0)
		}, "unsupported geometry"},
		{"permutation in place", bufs, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Hadamard(128, 128, 1, 64, 64, 0, 0, 3)
		}, "cannot run in place"},
	}
	for _, c := range errCases {
		t.Run("error: "+c.name, func(t *testing.T) {
			_, cmds, n, err := compileOne(t, c.bufs, c.build)
			require.Error(t, err)
			assert.ErrorContains(t, err, c.want)
			assert.Nil(t, cmds)
			assert.Zero(t, n)
		})
	}
}
