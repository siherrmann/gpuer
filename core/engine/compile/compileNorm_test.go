package compile

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// readConstU32 reads one little-endian word out of the constant pool.
func readConstU32(pool *constPool, off int64) uint32 {
	return binary.LittleEndian.Uint32(pool.bytes[off : off+4])
}

func readConstF32(pool *constPool, off int64) float32 {
	return math.Float32frombits(readConstU32(pool, off))
}

func TestCompileRMSNorm(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("plain", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RMSNorm(0, 1024, 2048, 256, 1e-5, 0)
		})
		cmds, consumed, err := compileRMSNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "rmsnorm_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{1, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{ADD_NORM_THREADS, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 3)
		assert.Equal(t, uintptr(1024), cmds[0].bufArgs[1].RawPointer()-bufs.Weights.RawPointer())
		assert.Len(t, cmds[0].constOffsets, 3)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("batched", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RMSNormBatched(0, 1024, 2048, 256, 1e-5, 0, 4)
		})
		cmds, consumed, err := compileRMSNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, [3]uint32{4, 1, 1}, cmds[0].grid)
	})

	t.Run("weight in act pool", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{
			OpCode: uint32(program.OP_RMS_NORM), InAOffset: 0, InBOffset: 512, OutOffset: 2048,
			DimM: 256, DimK: 1, ScalarParam1: 1e-5, Flags: program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT,
		}
		cmds, consumed, err := compileRMSNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "rmsnorm_kernel", cmds[0].kernel)
		require.Len(t, cmds[0].bufArgs, 3)
		assert.Equal(t, uintptr(512*4), cmds[0].bufArgs[1].RawPointer()-bufs.ActPool.RawPointer())
	})

	t.Run("residual add fusion bit", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RMSNormBatchedWithResidualAdd(0, 1024, 2048, 4096, 256, 1e-5, 0, 1)
		})
		cmds, consumed, err := compileRMSNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "rmsnorm_add_kernel", cmds[0].kernel)
		require.Len(t, cmds[0].bufArgs, 4)
		assert.Equal(t, uintptr(4096*4), cmds[0].bufArgs[3].RawPointer()-bufs.ActPool.RawPointer())
		assert.Len(t, cmds[0].constOffsets, 3)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("unrecognized flag bits errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_RMS_NORM), DimM: 256, Flags: 1 << 20}
		_, _, err := compileRMSNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileLayerNorm(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("single row", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.LayerNorm(0, 1024, 2048, 4096, 1, 256, 1e-5)
		})
		cmds, consumed, err := compileLayerNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "layernorm_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{1, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{32, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 4)
		assert.Len(t, cmds[0].constOffsets, 2)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("multiple rows scales the grid", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.LayerNorm(0, 1024, 2048, 4096, 8, 128, 1e-5)
		})
		cmds, _, err := compileLayerNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, [3]uint32{8, 1, 1}, cmds[0].grid)
	})

	t.Run("zero DimK clamps rows to one", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_LAYER_NORM), DimM: 64, DimK: 0}
		cmds, _, err := compileLayerNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, [3]uint32{1, 1, 1}, cmds[0].grid)
	})
}

func TestCompileQKNorm(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("plain, no V passthrough", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QKNorm(0, 4096, 100, 200, 8, 4, 64, 1e-5, 0)
		})
		cmds, consumed, err := compileQKNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "qknorm_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{8, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{32, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 5)
		assert.Nil(t, cmds[0].bufArgs[4])
		assert.Len(t, cmds[0].constOffsets, 5)
	})

	t.Run("with V passthrough", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QKVNorm(0, 4096, 8192, 100, 200, 8, 4, 64, 1e-5, 0)
		})
		cmds, _, err := compileQKNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		require.Len(t, cmds[0].bufArgs, 5)
		require.NotNil(t, cmds[0].bufArgs[4])
		assert.Equal(t, uintptr(8192*4), cmds[0].bufArgs[4].RawPointer()-bufs.ActPool.RawPointer())
	})

	t.Run("grid scales with nHeads, clipped to 1024", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QKNorm(0, 4096, 100, 200, 2000, 4, 64, 1e-5, 0)
		})
		cmds, _, err := compileQKNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uint32(1024), cmds[0].grid[0])
	})

	t.Run("zero nHeads floors the grid to one", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_QK_NORM), DimN: 0, DimM: 4, DimK: 64}
		cmds, _, err := compileQKNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uint32(1), cmds[0].grid[0])
	})

	t.Run("VCache fusion", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QKVNormWithVCacheFusion(0, 4096, 8192, 100, 200, 8, 4, 64, 1e-5, 0, 0, 128, true)
		})
		cmds, consumed, err := compileQKNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "qknorm_kvstore_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{16, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{32, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 7)
		require.Len(t, cmds[0].constOffsets, 7)
		assert.Equal(t, uint32(1), readConstU32(&pool, cmds[0].constOffsets[6]))
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("VCache fusion without circular clears the flag", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QKVNormWithVCacheFusion(0, 4096, 8192, 100, 200, 8, 4, 64, 1e-5, 0, 0, 128, false)
		})
		cmds, _, err := compileQKNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uint32(0), readConstU32(&pool, cmds[0].constOffsets[6]))
	})

	t.Run("unrecognized flag bits errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_QK_NORM), DimN: 8, DimM: 4, DimK: 64, Flags: 1 << 9}
		_, _, err := compileQKNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileL2NormQK(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("plain", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.L2NormQK(0, 4, 2, 64, 1e-6)
		})
		cmds, consumed, err := compileL2NormQK([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "l2norm_qk_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{8, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{32, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 1)
		assert.Len(t, cmds[0].constOffsets, 4)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("totalRows clipped to 1024", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.L2NormQK(0, 2000, 1, 8, 1e-6)
		})
		cmds, _, err := compileL2NormQK([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uint32(1024), cmds[0].grid[0])
	})

	t.Run("zero rows floors the grid to one", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.L2NormQK(0, 0, 4, 64, 1e-6)
		})
		cmds, _, err := compileL2NormQK([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uint32(1), cmds[0].grid[0])
	})
}

func TestCompileAddResidual(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("plain, no following op", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.ResidualAdd(0, 4096, 8192, 1500, 1.0)
		})
		cmds, consumed, err := compileAddResidual([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "add_scaled_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{2, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{1024, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 3)
		assert.Len(t, cmds[0].constOffsets, 2)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("fusion triggers when add-then-norm lines up", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().
			ResidualAdd(0, 4096, 8192, 1024, 1.0).
			RMSNormBatched(8192, 2048, 16384, 256, 1e-5, 0, 4).
			Build()
		require.NoError(t, err)
		ops := prog.Ops()
		require.Len(t, ops, 2)

		cmds, consumed, err := compileAddResidual(ops, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 2, consumed, "the add AND the norm are both consumed by the fused command")
		require.Len(t, cmds, 1)
		assert.Equal(t, "add_rmsnorm_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{4, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{ADD_NORM_THREADS, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 5)
		assert.Equal(t, uintptr(0), cmds[0].bufArgs[0].RawPointer()-bufs.ActPool.RawPointer())
		assert.Equal(t, uintptr(4096*4), cmds[0].bufArgs[1].RawPointer()-bufs.ActPool.RawPointer())
		assert.Equal(t, uintptr(8192*4), cmds[0].bufArgs[2].RawPointer()-bufs.ActPool.RawPointer())
		assert.Equal(t, uintptr(2048), cmds[0].bufArgs[3].RawPointer()-bufs.Weights.RawPointer())
		assert.Equal(t, uintptr(16384*4), cmds[0].bufArgs[4].RawPointer()-bufs.ActPool.RawPointer())
		require.Len(t, cmds[0].constOffsets, 4)
		assert.Equal(t, uint32(256), readConstU32(&pool, cmds[0].constOffsets[0]))
		assert.Equal(t, float32(1.0), readConstF32(&pool, cmds[0].constOffsets[3]))
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("no fusion: next op is not RMSNorm", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().
			ResidualAdd(0, 4096, 8192, 1024, 1.0).
			ResidualAdd(8192, 100, 200, 1024, 1.0).
			Build()
		require.NoError(t, err)
		ops := prog.Ops()

		cmds, consumed, err := compileAddResidual(ops, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "add_scaled_kernel", cmds[0].kernel)
	})

	t.Run("no fusion: norm reads a different offset than the add wrote", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().
			ResidualAdd(0, 4096, 8192, 1024, 1.0).
			RMSNormBatched(9999, 2048, 16384, 256, 1e-5, 0, 4).
			Build()
		require.NoError(t, err)
		ops := prog.Ops()

		cmds, consumed, err := compileAddResidual(ops, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "add_scaled_kernel", cmds[0].kernel)
	})

	t.Run("no fusion: dimensions do not line up", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().
			ResidualAdd(0, 4096, 8192, 1024, 1.0).
			RMSNormBatched(8192, 2048, 16384, 999, 1e-5, 0, 1).
			Build()
		require.NoError(t, err)
		ops := prog.Ops()

		cmds, consumed, err := compileAddResidual(ops, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "add_scaled_kernel", cmds[0].kernel)
	})

	t.Run("no fusion: norm already carries the mirror add-fusion bit", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().
			ResidualAdd(0, 4096, 8192, 1024, 1.0).
			RMSNormBatchedWithResidualAdd(8192, 2048, 16384, 20000, 256, 1e-5, 0, 4).
			Build()
		require.NoError(t, err)
		ops := prog.Ops()

		cmds, consumed, err := compileAddResidual(ops, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "add_scaled_kernel", cmds[0].kernel)
	})
}
