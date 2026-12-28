package compile

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestKvqF(t *testing.T) {
	t.Run("views the quantised KV cache at the block offset", func(t *testing.T) {
		_, bufs := newCompileTestBufs(t)
		bufs.KVQuant = bufs.KV
		bufs.KVQuantBlkBytes = 34

		got := kvqF(bufs, 64, 32)
		assert.Equal(t, uintptr(bufs.KV.Uintptr())+68, got.Uintptr())
	})
}

func TestCompileMRoPE(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("valid", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MRoPE(0, 1024, 8, 4, 64, 4, [2]int{16, 24}, 10000, program.RO_PE_NEO_X)
		})
		cmds, consumed, err := compileMRoPE([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "mrope_rotate_kernel", cmds[0].kernel)
	})

	t.Run("missing MRoPEPositions errors", func(t *testing.T) {
		var pool constPool
		noPos := bufs
		noPos.MRoPEPositions = nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MRoPE(0, 1024, 8, 4, 64, 4, [2]int{16, 24}, 10000, program.RO_PE_NEO_X)
		})
		_, _, err := compileMRoPE([]program.VMMicroOp{op}, 0, noPos, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileRoPE(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("plain", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RoPE(0, 1024, 8, 4, 64, 10000)
		})
		cmds, consumed, err := compileRoPE([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "rope_pairwise_kernel", cmds[0].kernel)
	})

	t.Run("fused kcache", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RoPEAdvanced(0, 1024, 8, 4, 64, program.RoPEConfig{
				Mode: program.RO_PE_NEO_X, ThetaBase: 10000, FuseKCache: true, KCacheOffset: 2048, WindowSize: 128,
			})
		})
		cmds, consumed, err := compileRoPE([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "rope_neox_kvstore_kernel", cmds[0].kernel)
	})

	t.Run("batched decode", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RoPEAdvanced(0, 1024, 8, 4, 64, program.RoPEConfig{
				Mode: program.RO_PE_INTERLEAVED, ThetaBase: 10000, BatchedDecode: true,
			})
		})
		cmds, _, err := compileRoPE([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "rope_pairwise_kernel", cmds[0].kernel)
	})

	t.Run("fuse kcache with wrong mode errors", func(t *testing.T) {
		var pool constPool
		op := program.VMMicroOp{
			OpCode: uint32(program.OP_RO_PE_ROTATE), DimN: 8, DimM: 4, DimK: 64,
			Flags: program.RO_PE_FUSE_K_CACHE_BIT | uint32(program.RO_PE_INTERLEAVED),
		}
		_, _, err := compileRoPE([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileRoPELeading(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)
	compileOp := func(t *testing.T, bufs PlannedBuffers, cfg program.RoPEConfig) ([]plannedCmd, *constPool, error) {
		var pool constPool
		cfg.Mode, cfg.ThetaBase = program.RO_PE_LEADING, 10000
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.RoPEAdvanced(0, 1024, 8, 4, 64, cfg)
		})
		cmds, _, err := compileRoPE([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		return cmds, &pool, err
	}

	t.Run("one position per row", func(t *testing.T) {
		cmds, pool, err := compileOp(t, bufs, program.RoPEConfig{RotaryDim: 32, BatchedDecode: true})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_ROPE_LEADING, cmds[0].kernel)
		for k, w := range map[int]uint32{0: 8, 1: 4, 2: 64, 3: 32, 5: 1, 6: 0, 7: 0, 8: 0} {
			assert.Equal(t, w, readConstU32(pool, cmds[0].constOffsets[k]), "const %d", k)
		}
		assert.Equal(t, bufs.SeqPos, cmds[0].trailingBufArgs[0])
	})

	t.Run("three-axis positions", func(t *testing.T) {
		cfg := program.RoPEConfig{RotaryDim: 32, AxisPairs: [2]int{6, 5}, AxisRows: 9}
		cmds, pool, err := compileOp(t, bufs, cfg)
		require.NoError(t, err)
		for k, w := range map[int]uint32{5: 0, 6: 9, 7: 5, 8: 5} {
			assert.Equal(t, w, readConstU32(pool, cmds[0].constOffsets[k]), "const %d", k)
		}
		assert.Equal(t, bufs.MRoPEPositions, cmds[0].trailingBufArgs[0])

		without := bufs
		without.MRoPEPositions = nil
		_, _, err = compileOp(t, without, cfg)
		require.ErrorContains(t, err, "MRoPEPositions")
	})
}

func TestCompileKVStore(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("fp32", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.KVStore(0, 1024, 2048, 4096, 4, 64, 128, true)
		})
		cmds, consumed, err := compileKVStore([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "kv_store_kernel", cmds[0].kernel)
	})

	t.Run("quantized", func(t *testing.T) {
		var pool constPool
		qBufs := bufs
		qBufs.KVQuant = bufs.KV
		qBufs.KVQuantFmt = "q8_0"
		qBufs.KVQuantBlkBytes = 36
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.KVStore(0, 1024, 2048, 4096, 4, 64, 128, true)
		})
		cmds, _, err := compileKVStore([]program.VMMicroOp{op}, 0, qBufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KVStoreQuantKernel("q8_0"), cmds[0].kernel)
	})
}

func TestCompileFlashAttention(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("batched decode partial then merge share a grid sized by the work", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().FlashAttentionBatchedDecodeSplit(0, 1024, 2048, 4096, 8192, 2, 8, 4, 64, 0.125, 0, 128).Build()
		require.NoError(t, err)
		ops := prog.Ops()
		require.Len(t, ops, 2)

		partial, _, err := compileFlashAttention(ops, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, partial, 1)
		assert.Equal(t, "flash_decode_partial_kernel", partial[0].kernel)

		merge, _, err := compileFlashAttention(ops, 1, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, merge, 1)
		assert.Equal(t, "flash_decode_merge_kernel", merge[0].kernel)
		assert.Equal(t, flashDecodeGrid([3]uint32{256, 1, 1}, 2, 8), partial[0].grid, "sized by the work")
		assert.Equal(t, partial[0].grid, merge[0].grid, "the pair agrees on the split count only with the same grid")
	})

	t.Run("batched decode needs state", func(t *testing.T) {
		var pool constPool
		noState := bufs
		noState.State = nil
		prog, err := program.NewProgramBuilder().FlashAttentionBatchedDecodeSplit(0, 1024, 2048, 4096, 8192, 2, 8, 4, 64, 0.125, 0, 128).Build()
		require.NoError(t, err)
		ops := prog.Ops()

		_, _, err = compileFlashAttention(ops, 0, noState, &pool, driver)
		assert.Error(t, err)
	})

	t.Run("batched decode rejects a head the split-KV kernels would truncate", func(t *testing.T) {
		for _, hd := range []int{516, 1024, 66} {
			var pool constPool
			prog, err := program.NewProgramBuilder().FlashAttentionBatchedDecodeSplit(0, 1024, 2048, 4096, 8192, 2, 8, 4, hd, 0.125, 0, 128).Build()
			require.NoError(t, err)
			for idx := range prog.Ops() {
				_, _, err = compileFlashAttention(prog.Ops(), idx, bufs, &pool, driver)
				assert.ErrorContains(t, err, "multiple of 4 up to 512", "head dim %d, op %d", hd, idx)
			}
		}
	})

	t.Run("batched decode takes the widest head the kernels hold", func(t *testing.T) {
		var pool constPool
		prog, err := program.NewProgramBuilder().FlashAttentionBatchedDecodeSplit(0, 1024, 2048, 4096, 8192, 2, 8, 4, 512, 0.125, 0, 128).Build()
		require.NoError(t, err)
		_, _, err = compileFlashAttention(prog.Ops(), 0, bufs, &pool, driver)
		assert.NoError(t, err)
	})
}

func TestFlashDecodeGrid(t *testing.T) {
	tg := [3]uint32{256, 1, 1} // 8 simdgroups per threadgroup

	t.Run("every row-head gets a simdgroup for each of its splits", func(t *testing.T) {
		// 32 rows x 16 heads x 16 splits = 8192 simdgroups.
		assert.Equal(t, [3]uint32{1024, 1, 1}, flashDecodeGrid(tg, 32, 16))
	})

	t.Run("one decode row gets its full split count", func(t *testing.T) {
		assert.Equal(t, [3]uint32{32, 1, 1}, flashDecodeGrid(tg, 1, 16))
	})

	t.Run("a zero batch counts as one row", func(t *testing.T) {
		assert.Equal(t, flashDecodeGrid(tg, 1, 8), flashDecodeGrid(tg, 0, 8))
	})
}

// TestRelBiasGrid pins the launch width of the relative-bias attention pair. The
// dispatch is grid-strided over (row, head, split) items, so a grid sized for
// decode silently turns a prefill tile into one long serial dispatch -- which is
// the GPU-watchdog fault relBiasGrid's own comment records.
func TestRelBiasGrid(t *testing.T) {
	core := [3]uint32{16, 1, 1} // what CoreCount gives
	tg := [3]uint32{256, 1, 1}  // 8 simdgroups per threadgroup

	t.Run("decode keeps the core-count grid", func(t *testing.T) {
		assert.Equal(t, core, relBiasGrid(core, tg, 1, 16), "one row's 16 items fit in the core-count grid")
	})

	t.Run("a prefill tile gets a simdgroup per item", func(t *testing.T) {
		// 1088 rows x 16 heads = 17408 items, 8 simdgroups to a threadgroup.
		assert.Equal(t, [3]uint32{2176, 1, 1}, relBiasGrid(core, tg, 1088, 16))
	})

	t.Run("the grid never shrinks below the core count", func(t *testing.T) {
		assert.Equal(t, core, relBiasGrid(core, tg, 4, 16), "64 items would ask for 8 threadgroups; the device wants 16")
	})

	t.Run("a partial threadgroup of items still gets its threadgroup", func(t *testing.T) {
		// 17 rows x 16 heads = 272 items divides evenly into 34 threadgroups, so
		// rounding up must not add an empty 35th.
		assert.Equal(t, [3]uint32{34, 1, 1}, relBiasGrid(core, tg, 17, 16))
		assert.Equal(t, [3]uint32{37, 1, 1}, relBiasGrid(core, tg, 17, 17), "289 items do not divide by 8: the last one still gets a threadgroup")
	})

	t.Run("a head count of zero is one head", func(t *testing.T) {
		assert.Equal(t, [3]uint32{136, 1, 1}, relBiasGrid(core, tg, 1088, 0))
	})

	t.Run("a threadgroup under one simdgroup counts as one", func(t *testing.T) {
		assert.Equal(t, [3]uint32{64, 1, 1}, relBiasGrid(core, [3]uint32{8, 1, 1}, 64, 1))
	})

	t.Run("the other grid dimensions are left alone", func(t *testing.T) {
		got := relBiasGrid([3]uint32{16, 3, 5}, tg, 1088, 16)
		assert.Equal(t, [3]uint32{2176, 3, 5}, got)
	})
}

// prefillWMMADriver answers the matrix-unit prefill probe flashTiledPath asks.
type prefillWMMADriver struct {
	backend.GPUDriver
	wmma bool
}

func (d prefillWMMADriver) FlashPrefillWMMA() bool { return d.wmma }

func TestFlashTiledPath(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	bufs.RowsPerSeq = 16
	yes := prefillWMMADriver{wmma: true}

	t.Run("takes the tiled path for a whole number of 16-row tiles", func(t *testing.T) {
		assert.True(t, flashTiledPath(yes, bufs, 32, 256, false))
	})

	t.Run("a driver without the capability never takes it", func(t *testing.T) {
		assert.False(t, flashTiledPath(prefillWMMADriver{}, bufs, 32, 256, false))
	})

	t.Run("a driver that does not answer the probe never takes it", func(t *testing.T) {
		assert.False(t, flashTiledPath(struct{ backend.GPUDriver }{}, bufs, 32, 256, false))
	})

	t.Run("fewer than sixteen rows per sequence never takes it", func(t *testing.T) {
		few := bufs
		few.RowsPerSeq = 8
		assert.False(t, flashTiledPath(yes, few, 32, 256, false))
	})

	t.Run("rows per sequence that are not a multiple of sixteen never take it", func(t *testing.T) {
		odd := bufs
		odd.RowsPerSeq = 24
		assert.False(t, flashTiledPath(yes, odd, 48, 256, false))
	})

	t.Run("a batch that is not a whole number of tiles never takes it", func(t *testing.T) {
		assert.False(t, flashTiledPath(yes, bufs, 40, 256, false))
	})

	t.Run("a head dimension off the 16 grid or past 512 never takes it", func(t *testing.T) {
		assert.False(t, flashTiledPath(yes, bufs, 32, 100, false))
		assert.False(t, flashTiledPath(yes, bufs, 32, 1024, false))
	})

	t.Run("a sink only takes it where the prefill kernel carries one", func(t *testing.T) {
		for _, hd := range []uint32{64, 128, 256, 512} {
			assert.Equalf(t, backend.SinkPrefillSupported(int(hd)), flashTiledPath(yes, bufs, 32, hd, true), "headDim %d", hd)
		}
	})
}

func TestCompileFlashRelBias(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	const batchN, nHeads, nKVHeads, headDim = 2, 8, 2, 128
	grid, tg := [3]uint32{4, 1, 1}, [3]uint32{32, 1, 1}

	// The split form emits a partial pass and a merge pass; each is compiled
	// on its own, so the test picks the one it wants out of the program.
	relBiasOp := func(nRel, extent int, merge bool) program.VMMicroOp {
		prog, err := program.NewProgramBuilder().FlashAttentionRelBias(0, 0, 0, 4096, 8192,
			batchN, nHeads, nKVHeads, headDim, 0.088, 64, 0, 16384, 20480, 0, nRel, extent).Build()
		require.NoError(t, err)
		for _, op := range prog.Ops() {
			if (op.Flags&program.FLASH_SPLIT_MERGE_BIT != 0) == merge {
				return op
			}
		}
		require.FailNow(t, "the relative-bias attention emitted no such pass")
		return program.VMMicroOp{}
	}

	t.Run("compiles the partial pass to the relative-bias kernel", func(t *testing.T) {
		var pool constPool
		cmds, consumed, err := compileFlashRelBias(relBiasOp(16, 1024, false), 0, bufs, &pool, grid, tg,
			bufs.KV, bufs.KV, batchN, nHeads, nKVHeads, headDim, 64, 0, 1024, 1024)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.FlashDecodePartialRelBKernel(bufs.KVQuantFmt), cmds[0].kernel)
	})

	t.Run("compiles the merge pass to the relative-bias merge kernel", func(t *testing.T) {
		var pool constPool
		cmds, consumed, err := compileFlashRelBias(relBiasOp(16, 1024, true), 0, bufs, &pool, grid, tg,
			bufs.KV, bufs.KV, batchN, nHeads, nKVHeads, headDim, 64, 0, 1024, 1024)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_FLASH_DECODE_MERGE_RSINK, cmds[0].kernel)
	})

	t.Run("refuses a bias width outside one to thirty-two", func(t *testing.T) {
		for _, nRel := range []int{0, 33} {
			var pool constPool
			op := relBiasOp(16, 1024, false)
			op.ScalarParam3 = float32(nRel)
			_, _, err := compileFlashRelBias(op, 0, bufs, &pool, grid, tg, bufs.KV, bufs.KV,
				batchN, nHeads, nKVHeads, headDim, 64, 0, 1024, 1024)
			assert.ErrorContainsf(t, err, "width", "nRel=%d", nRel)
		}
	})

	t.Run("refuses an extent below one", func(t *testing.T) {
		var pool constPool
		op := relBiasOp(16, 1024, false)
		op.ScalarParam4 = 0
		_, _, err := compileFlashRelBias(op, 0, bufs, &pool, grid, tg, bufs.KV, bufs.KV,
			batchN, nHeads, nKVHeads, headDim, 64, 0, 1024, 1024)
		assert.ErrorContains(t, err, "extent")
	})
}
