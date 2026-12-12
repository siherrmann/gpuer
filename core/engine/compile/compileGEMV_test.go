package compile

import (
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestQ4kRowStride(t *testing.T) {
	t.Run("is the packed byte stride of a q4_K row", func(t *testing.T) {
		assert.Equal(t, int64(144), q4kRowStride(1))
		assert.Equal(t, int64(288), q4kRowStride(257))
	})
}

func TestQ6kRowStride(t *testing.T) {
	t.Run("is the packed byte stride of a q6_K row", func(t *testing.T) {
		assert.Equal(t, int64(210), q6kRowStride(1))
		assert.Equal(t, int64(420), q6kRowStride(257))
	})
}

func TestGemvM1Dispatch(t *testing.T) {
	driver, _ := newCompileTestBufs(t)

	t.Run("q4k gemm", func(t *testing.T) {
		kernel, _, _, ok := gemvM1Dispatch(driver, program.OP_Q_4_KGEMM, program.QUANT_FP_32, 512)
		assert.True(t, ok)
		assert.Equal(t, "gemv_q4_K_kernel", kernel)
	})

	t.Run("dense bf16 forces 1024 threads", func(t *testing.T) {
		_, grid, tg, ok := gemvM1Dispatch(driver, program.OP_DENSE_GEMM, program.QUANT_BF_16, 512)
		assert.True(t, ok)
		assert.Equal(t, uint32(1024), tg[0])
		assert.Equal(t, uint32(512), grid[0])
	})

	t.Run("dense fp16 forces 1024 threads on the fp16 kernel", func(t *testing.T) {
		kernel, grid, tg, ok := gemvM1Dispatch(driver, program.OP_DENSE_GEMM, program.QUANT_FP_16, 512)
		assert.True(t, ok)
		assert.Equal(t, "gemv_f16_kernel", kernel)
		assert.Equal(t, uint32(1024), tg[0])
		assert.Equal(t, uint32(512), grid[0])
	})
}

func TestCompileQ4KGEMV(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("single", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Q4KGEMV(0, 0, 4096, 256, 512)
		})
		cmds, consumed, err := compileQ4KGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_q4_K_kernel", cmds[0].kernel)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("grouped safe skips barriers between members", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().
			Q4KGEMV(0, 0, 4096, 256, 512).
			Q4KGEMV(0, 8192, 6144, 256, 512).
			Build()
		require.NoError(t, err)
		ops := prog.Ops()

		cmds, consumed, err := compileQ4KGEMV(ops, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 2, consumed)
		require.Len(t, cmds, 2)
		assert.False(t, cmds[0].barrierAfter)
		assert.True(t, cmds[1].barrierAfter)
	})

	t.Run("grouped unsafe forces a barrier on every member", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().
			Q4KGEMV(0, 0, 4096, 256, 512).
			Q4KGEMV(0, 8192, 100, 256, 512).
			Build()
		require.NoError(t, err)
		ops := prog.Ops()

		cmds, _, err := compileQ4KGEMV(ops, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 2)
		assert.True(t, cmds[0].barrierAfter)
		assert.True(t, cmds[1].barrierAfter)
	})

	t.Run("residual add fusion", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Q4KGEMVWithResidualAdd(0, 0, 4096, 8192, 256, 512)
		})
		cmds, _, err := compileQ4KGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_residual_q4_K_kernel", cmds[0].kernel)
	})

	t.Run("pinned split reads the pinned rows from PinnedRows and the rest from Weights", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMVPinnedSplit(0, 0, 4096, 8192, 256, 512, 8, program.QUANT_Q_4_K)
		})
		cmds, consumed, err := compileQ4KGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 2)
		assert.Equal(t, uintptr(8192), cmds[0].bufArgs[1].RawPointer()-bufs.PinnedRows.RawPointer())
		assert.Equal(t, uintptr(8*144), cmds[1].bufArgs[1].RawPointer()-bufs.Weights.RawPointer())
	})

	t.Run("unrecognized flags errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_Q_4_KGEMV), OutOffset: 4096, DimM: 256, DimN: 512, Flags: 1 << 20}
		_, _, err := compileQ4KGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestQ4kPinnedSplit(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	pinned := func(rows int32) program.VMMicroOp {
		return buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMVPinnedSplit(0, 0, 4096, 8192, 256, 512, int(rows), program.QUANT_Q_4_K)
		})
	}

	t.Run("splits the rows into a pinned and a streamed dispatch, barrier on the last", func(t *testing.T) {
		var pool constPool
		cmds, err := q4kPinnedSplit(pinned(8), 0, 144, bufs, &pool, true)
		require.NoError(t, err)
		require.Len(t, cmds, 2)
		assert.Equal(t, "gemv_q4_K_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{2, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{(504 + 3) / 4, 1, 1}, cmds[1].grid)
		assert.Equal(t, uintptr(4096*4), cmds[0].bufArgs[2].RawPointer()-bufs.ActPool.RawPointer())
		assert.Equal(t, uintptr((4096+8)*4), cmds[1].bufArgs[2].RawPointer()-bufs.ActPool.RawPointer())
		assert.False(t, cmds[0].barrierAfter)
		assert.True(t, cmds[1].barrierAfter)
	})

	t.Run("every row pinned emits only the pinned dispatch", func(t *testing.T) {
		var pool constPool
		cmds, err := q4kPinnedSplit(pinned(512), 0, 144, bufs, &pool, true)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("without PinnedRows errors", func(t *testing.T) {
		var pool constPool
		noPinned := bufs
		noPinned.PinnedRows = nil
		_, err := q4kPinnedSplit(pinned(8), 0, 144, noPinned, &pool, true)
		assert.Error(t, err)
	})
}

func TestCompileQ6KDenseGEMV(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	cases := []struct {
		name       string
		build      func(*program.ProgramBuilder) *program.ProgramBuilder
		wantKernel string
	}{
		{"q6k", func(b *program.ProgramBuilder) *program.ProgramBuilder { return b.Q6KGEMV(0, 0, 4096, 256, 512) }, "gemv_q6_K_kernel"},
		{"dense fp32", func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.QUANT_FP_32)
		}, "gemv_f32_kernel"},
		{"dense bf16", func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.QUANT_BF_16)
		}, "gemv_bf16_kernel"},
		{"dense fp16", func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.QUANT_FP_16)
		}, "gemv_f16_kernel"},
		{"dense q8_0", func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.QUANT_Q_8_0)
		}, "gemv_q8_0_kernel"},
		{"dense q4_0", func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.QUANT_Q_4_0)
		}, "gemv_q4_0_kernel"},
		{"dense q5_K", func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.QUANT_Q_5_K)
		}, "gemv_q5_K_kernel"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var pool constPool
			op := buildOp(t, c.build)
			cmds, consumed, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

			require.NoError(t, err)
			assert.Equal(t, 1, consumed)
			require.Len(t, cmds, 1)
			assert.Equal(t, c.wantKernel, cmds[0].kernel)
		})
	}

	t.Run("dense fp16 reads 2 bytes per weight and one block per row", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMV(0, 0, 4096, 256, 512, program.QUANT_FP_16)
		})
		cmds, _, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, [3]uint32{512, 1, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{1024, 1, 1}, cmds[0].tg)
	})

	t.Run("unsupported dense quant errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_DENSE_GEMV), DimM: 256, DimN: 512, Flags: uint32(program.QUANT_Q_6_K) + 100}
		_, _, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})

	t.Run("unrecognized flags errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{OpCode: uint32(program.OP_DENSE_GEMV), DimM: 256, DimN: 512, Flags: 0x100}
		_, _, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})

	t.Run("pinned split emits a pinned dispatch from PinnedRows and a cold dispatch from Weights", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMVPinnedSplit(0, 0, 4096, 8192, 256, 512, 64, program.QUANT_PQ_2_0)
		})
		cmds, consumed, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed, "one source op, even though it emits two commands")
		require.Len(t, cmds, 2)

		const rowBytes = 2 * 34
		pinned, cold := cmds[0], cmds[1]

		assert.Equal(t, "gemv_pq2_0_kernel", pinned.kernel)
		assert.False(t, pinned.barrierAfter)
		require.Len(t, pinned.bufArgs, 3)
		assert.Equal(t, uintptr(8192), pinned.bufArgs[1].RawPointer()-bufs.PinnedRows.RawPointer())
		assert.Equal(t, uintptr(4096*4), pinned.bufArgs[2].RawPointer()-bufs.ActPool.RawPointer())
		require.Len(t, pinned.constOffsets, 2)
		assert.Equal(t, uint32(64), readConstU32(&pool, pinned.constOffsets[1]))

		assert.Equal(t, "gemv_pq2_0_kernel", cold.kernel)
		assert.True(t, cold.barrierAfter)
		require.Len(t, cold.bufArgs, 3)
		assert.Equal(t, uintptr(64*rowBytes), cold.bufArgs[1].RawPointer()-bufs.Weights.RawPointer())
		assert.Equal(t, uintptr((4096+64)*4), cold.bufArgs[2].RawPointer()-bufs.ActPool.RawPointer())
		require.Len(t, cold.constOffsets, 2)
		assert.Equal(t, uint32(512-64), readConstU32(&pool, cold.constOffsets[1]))
	})

	t.Run("pinned split covering every row emits only the pinned dispatch", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMVPinnedSplit(0, 0, 4096, 8192, 256, 512, 512, program.QUANT_PQ_2_0)
		})
		cmds, _, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uintptr(8192), cmds[0].bufArgs[1].RawPointer()-bufs.PinnedRows.RawPointer())
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("pinned split with zero pinned rows emits only the cold dispatch", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMVPinnedSplit(0, 0, 4096, 8192, 256, 512, 0, program.QUANT_PQ_2_0)
		})
		cmds, _, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, uintptr(0), cmds[0].bufArgs[1].RawPointer()-bufs.Weights.RawPointer())
		assert.Equal(t, uint32(512), readConstU32(&pool, cmds[0].constOffsets[1]))
	})

	t.Run("pinned split without bufs.PinnedRows errors", func(t *testing.T) {
		var pool constPool
		noPinned := bufs
		noPinned.PinnedRows = nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMVPinnedSplit(0, 0, 4096, 8192, 256, 512, 64, program.QUANT_PQ_2_0)
		})
		_, _, err := compileQ6KDenseGEMV([]program.VMMicroOp{op}, 0, noPinned, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileGEMM(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("M1 routes to the Q4K GEMV kernel", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Q4KGEMM(0, 0, 4096, 1, 256, 512)
		})
		cmds, consumed, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_q4_K_kernel", cmds[0].kernel)
	})

	t.Run("M1 dense bf16 forces 1024 threads", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMM(0, 0, 4096, 1, 256, 512, program.QUANT_BF_16)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_bf16_kernel", cmds[0].kernel)
	})

	t.Run("M1 dense fp16 uses the fp16 GEMV", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMM(0, 0, 4096, 1, 256, 512, program.QUANT_FP_16)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_f16_kernel", cmds[0].kernel)
	})

	t.Run("small M dense fp16 keeps the batch in the batched fp16 GEMV", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMM(0, 0, 4096, 8, 256, 512, program.QUANT_FP_16)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_batched_f16_kernel", cmds[0].kernel)
		require.Len(t, cmds[0].constOffsets, 3)
		assert.Equal(t, uint32(8), readConstU32(&pool, cmds[0].constOffsets[0]))
		assert.Equal(t, uint32(256), readConstU32(&pool, cmds[0].constOffsets[1]))
		assert.Equal(t, uint32(512), readConstU32(&pool, cmds[0].constOffsets[2]))
	})

	t.Run("large M dense fp16 passes quant code 1 to the MMA GEMM", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMM(0, 0, 4096, 64, 256, 512, program.QUANT_FP_16)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemm_mma_kernel", cmds[0].kernel)
		require.Len(t, cmds[0].constOffsets, 4)
		assert.Equal(t, uint32(1), readConstU32(&pool, cmds[0].constOffsets[3]), "quantType 1 = fp16")
	})

	t.Run("small M routes to a batched GEMV kernel", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Q4KGEMM(0, 0, 4096, 8, 256, 512)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_batched_q4_K_kernel", cmds[0].kernel)
	})

	t.Run("small M dense routes to the batched dense kernel with one simdgroup per row", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.DenseGEMM(0, 0, 4096, 8, 256, 512)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemv_batched_f32_kernel", cmds[0].kernel)
		assert.Equal(t, [3]uint32{64, 1, 1}, cmds[0].grid, "512 rows over 8 simdgroups a threadgroup")
		assert.Equal(t, [3]uint32{256, 1, 1}, cmds[0].tg)
	})

	t.Run("large M routes to the MMA GEMM kernel", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Q4KGEMM(0, 0, 4096, 64, 256, 512)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "gemm_mma_kernel", cmds[0].kernel)
	})

	t.Run("B operand from the activation pool", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QuantizedGEMMActB(0, 4096, 8192, 1, 256, 512)
		})
		cmds, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
	})

	t.Run("activation-pool B with a quantized weight errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{
			OpCode: uint32(program.OP_DENSE_GEMM), OutOffset: 8192,
			DimM: 256, DimN: 512, DimK: 1,
			Flags: program.GEMM_B_IN_ACT_POOL_BIT | uint32(program.QUANT_BF_16),
		}
		_, _, err := compileGEMM([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}
