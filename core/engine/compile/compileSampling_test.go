package compile

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func TestCompilePLEUpdate(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("no PLE tensors bound is a no-op bypass", func(t *testing.T) {
		var pool constPool
		noPLE := bufs
		noPLE.PLETokenEmbd, noPLE.PLEModelProj = nil, nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.PLEUpdate(0, 1024, 2048, 4, 64, 256, program.QUANT_FP_32)
		})
		cmds, consumed, err := compilePLEUpdate([]program.VMMicroOp{op}, 0, noPLE, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		assert.Empty(t, cmds)
	})

	t.Run("missing state errors", func(t *testing.T) {
		var pool constPool
		noState := bufs
		noState.State = nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.PLEUpdate(0, 1024, 2048, 4, 64, 256, program.QUANT_FP_32)
		})
		_, _, err := compilePLEUpdate([]program.VMMicroOp{op}, 0, noState, &pool, driver)
		assert.Error(t, err)
	})

	t.Run("explicit projScale is carried through as-is", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.PLEUpdateWithScale(0, 1024, 2048, 4, 64, 256, 0.5, program.QUANT_FP_32)
		})
		cmds, consumed, err := compilePLEUpdate([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "ple_update_batched_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{128, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 7)
		require.Len(t, cmds[0].constOffsets, 5)
		assert.Equal(t, uint32(4), readConstU32(&pool, cmds[0].constOffsets[0]))
		assert.Equal(t, uint32(64), readConstU32(&pool, cmds[0].constOffsets[1]))
		assert.Equal(t, uint32(256), readConstU32(&pool, cmds[0].constOffsets[2]))
		assert.Equal(t, float32(0.5), readConstF32(&pool, cmds[0].constOffsets[3]))
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("zero projScale defaults to 1/sqrt(hiddenDim)", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.PLEUpdate(0, 1024, 2048, 4, 64, 256, program.QUANT_FP_32)
		})
		cmds, _, err := compilePLEUpdate([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		want := float32(1.0 / math.Sqrt(256))
		assert.InDelta(t, want, readConstF32(&pool, cmds[0].constOffsets[3]), 1e-9)
	})

	t.Run("pleGroups falls back to 16 when CoreCount is 0", func(t *testing.T) {
		var pool constPool
		zeroCoreDriver := mocks.NewMockGPUDriver(t)
		zeroCoreDriver.EXPECT().CoreCount().Return(0)
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.PLEUpdate(0, 1024, 2048, 4, 64, 256, program.QUANT_FP_32)
		})
		cmds, _, err := compilePLEUpdate([]program.VMMicroOp{op}, 0, bufs, &pool, zeroCoreDriver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, [3]uint32{16, 1, 1}, cmds[0].grid)
	})

	t.Run("a per-layer width beyond the lanes' accumulators is rejected", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.PLEUpdate(0, 1024, 2048, 4, 288, 256, program.QUANT_FP_32)
		})
		_, _, err := compilePLEUpdate([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "per-layer width up to 256")
	})
}
