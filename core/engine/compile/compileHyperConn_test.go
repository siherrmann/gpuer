package compile

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func TestCompileRMSNormGrouped(t *testing.T) {
	t.Run("one threadgroup per group of every row", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RMSNormGrouped(0, 64, 1024, 3, 4, 64, 1e-6, 1)
		})
		cmds, consumed, err := compileRMSNormGrouped([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, string(backend.KERNEL_RMSNORM_GROUPED), c.kernel)
		assert.Equal(t, [3]uint32{12, 1, 1}, c.grid)
		assert.Equal(t, int64(4*64*4), c.bufArgs[1].Size(), "the gain spans every group")
		for k, w := range []uint32{64, 4, 1} {
			assert.Equal(t, w, readConstU32(&pool, c.constOffsets[k]), "const %d", k)
		}
		assert.InDelta(t, 1e-6, readConstF32(&pool, c.constOffsets[3]), 1e-9)
	})
}

func TestCompileHCMix(t *testing.T) {
	t.Run("one thread per output element", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.HCMix(0, 2048, 4096, 2, 4, 256) })
		cmds, consumed, err := compileHCMix([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, string(backend.KERNEL_HC_MIX), cmds[0].kernel)
		assert.Equal(t, [3]uint32{2, 1, 1}, cmds[0].grid)
		assert.Equal(t, int64(2*256*4), cmds[0].bufArgs[2].Size())
	})
}

func TestCompileSigmoidGatedAdd(t *testing.T) {
	t.Run("one thread per stream element, the scale as the last constant", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.SigmoidGatedAdd(0, 2048, 4096, 2, 4, 256, 2)
		})
		cmds, consumed, err := compileSigmoidGatedAdd([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, string(backend.KERNEL_SIGMOID_GATED_ADD), cmds[0].kernel)
		assert.Equal(t, [3]uint32{8, 1, 1}, cmds[0].grid)
		assert.Equal(t, float32(2), readConstF32(&pool, cmds[0].constOffsets[3]))
	})
}

func TestCompilePLENgramGate(t *testing.T) {
	t.Run("one threadgroup per row and stream", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.PLENgramGate(0, 2048, 4096, 6144, 2, 4, 256)
		})
		cmds, consumed, err := compilePLENgramGate([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, string(backend.KERNEL_PLE_NGRAM_GATE), cmds[0].kernel)
		assert.Equal(t, [3]uint32{8, 1, 1}, cmds[0].grid)
		assert.Equal(t, int64(2*256*4), cmds[0].bufArgs[2].Size(), "one value row per token")
	})
}
