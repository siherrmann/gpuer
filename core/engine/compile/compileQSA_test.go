package compile

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func TestKvPlane(t *testing.T) {
	t.Run("an fp32 pool is viewed in floats", func(t *testing.T) {
		_, bufs := newCompileTestBufs(t)
		assert.Equal(t, bufs.KV.Uintptr()+64*4, kvPlane(bufs, 64).Uintptr())
	})

	t.Run("a quantized pool is viewed in its blocks", func(t *testing.T) {
		_, bufs := newCompileTestBufs(t)
		bufs.KVQuant, bufs.KVQuantBlkBytes, bufs.KVQuantFmt = bufs.KV, 36, backend.KV_QUANT_Q_8_0
		assert.Equal(t, bufs.KV.Uintptr()+2*36, kvPlane(bufs, 64).Uintptr())
	})
}

func TestCompileQSAGroupKey(t *testing.T) {
	op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
		return b.QSAGroupKey(0, 4096, 64, 5, 4, 128, 1e-6, 0, program.RoPEConfig{Mode: program.RO_PE_LEADING, RotaryDim: 64, ThetaBase: 1e7})
	})

	t.Run("one 32-thread threadgroup per row with the rope and norm constants", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		cmds, consumed, err := compileQSAGroupKey([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, backend.KERNEL_QSA_GROUP_KEY, c.kernel)
		assert.Equal(t, [3]uint32{5, 1, 1}, c.grid)
		assert.Equal(t, [3]uint32{32, 1, 1}, c.tg)
		assert.Equal(t, int64(128*4), c.bufArgs[2].Size(), "the gain spans one head")
		for k, w := range []uint32{5, 128, 4, 64} {
			assert.Equal(t, w, readConstU32(&pool, c.constOffsets[k]), "const %d", k)
		}
		assert.Equal(t, float32(1e7), readConstF32(&pool, c.constOffsets[4]))
		assert.Equal(t, float32(1e-6), readConstF32(&pool, c.constOffsets[5]))
		for k := 7; k < 10; k++ {
			assert.Zero(t, readConstU32(&pool, c.constOffsets[k]), "no axes, const %d", k)
		}
		assert.Equal(t, []backend.DevicePtr{bufs.SeqPos, bufs.MRoPEBlockPositions}, c.trailingBufArgs)
	})

	t.Run("a quantized pool takes the kernel of its format", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.KVQuant, bufs.KVQuantBlkBytes, bufs.KVQuantFmt = bufs.KV, 36, backend.KV_QUANT_Q_8_0
		var pool constPool
		cmds, _, err := compileQSAGroupKey([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_QSA_GROUP_KEY_Q8_0, cmds[0].kernel)
	})

	t.Run("refuses a program without a state block", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.State = nil
		var pool constPool
		_, _, err := compileQSAGroupKey([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.Error(t, err)
	})

	axes := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
		return b.QSAGroupKey(0, 4096, 64, 5, 4, 128, 1e-6, 0, program.RoPEConfig{Mode: program.RO_PE_LEADING, RotaryDim: 64, AxisPairs: [2]int{12, 11}, AxisRows: 5})
	})
	t.Run("three axes take their constants", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		cmds, _, err := compileQSAGroupKey([]program.VMMicroOp{axes}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		for k, w := range []uint32{5, 11, 9} {
			assert.Equal(t, w, readConstU32(&pool, cmds[0].constOffsets[7+k]), "const %d", 7+k)
		}
	})

	t.Run("refuses three axes without the positions of the groups", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.MRoPEBlockPositions = nil
		var pool constPool
		_, _, err := compileQSAGroupKey([]program.VMMicroOp{axes}, 0, bufs, &pool, driver)
		require.ErrorContains(t, err, "MRoPEBlockPositions")
		_, _, err = compileQSAGroupKey([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err, "one position per row does not need them")
	})
}

func TestCompileQSAScore(t *testing.T) {
	t.Run("one simdgroup per row and group, capped", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QSAScore(0, 4096, 8192, 3, 4, 128, 4, 64, 0.5)
		})
		cmds, consumed, err := compileQSAScore([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, backend.KERNEL_QSA_SCORE, c.kernel)
		assert.Equal(t, [3]uint32{3 * 64 / 8, 1, 1}, c.grid)
		assert.Equal(t, int64(3*64*4), c.bufArgs[2].Size(), "one score per row and group")
		for k, w := range []uint32{3, 4, 128, 4, 64} {
			assert.Equal(t, w, readConstU32(&pool, c.constOffsets[k]), "const %d", k)
		}
		assert.Equal(t, float32(0.5), readConstF32(&pool, c.constOffsets[5]))

		big := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QSAScore(0, 4096, 8192, 512, 4, 128, 4, 65536, 0.5)
		})
		cmds, _, err = compileQSAScore([]program.VMMicroOp{big}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, uint32(QSA_SCORE_MAX_GROUPS), cmds[0].grid[0])
	})
}

func TestCompileQSASelect(t *testing.T) {
	t.Run("one threadgroup per row", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.QSASelect(0, 4096, 3, 4, 64, 16)
		})
		cmds, consumed, err := compileQSASelect([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, backend.KERNEL_QSA_SELECT, c.kernel)
		assert.Equal(t, [3]uint32{3, 1, 1}, c.grid)
		assert.Equal(t, [3]uint32{QSA_SELECT_THREADS, 1, 1}, c.tg)
		assert.Equal(t, int64(2*3*4), c.bufArgs[1].Size(), "two words per row")
		for k, w := range []uint32{3, 4, 64, 16} {
			assert.Equal(t, w, readConstU32(&pool, c.constOffsets[k]), "const %d", k)
		}
	})
}

func TestCompileFlashQSA(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	const batchN, nHeads, nKVHeads, headDim = 2, 16, 2, 256
	tg := [3]uint32{256, 1, 1}
	qsaOp := func(merge bool, stride int) program.VMMicroOp {
		for _, op := range program.NewProgramBuilder().FlashAttentionQSA(0, 0, 0, 4096, 8192,
			batchN, nHeads, nKVHeads, headDim, 0.0625, 16384, 20480, max(stride, 1), 4).Bytecode() {
			if (op.Flags&program.FLASH_SPLIT_MERGE_BIT != 0) == merge {
				if stride == 0 {
					op.ScalarParam3 = 0
				}
				return op
			}
		}
		require.FailNow(t, "the QSA attention emitted no such pass")
		return program.VMMicroOp{}
	}

	t.Run("compiles the partial pass to the QSA kernel with the selection buffers", func(t *testing.T) {
		var pool constPool
		cmds, consumed, err := compileFlashQSA(qsaOp(false, 64), 0, bufs, &pool, tg, bufs.KV, bufs.KV, batchN, nHeads, nKVHeads, headDim, 1024, 1024)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, backend.KERNEL_FLASH_DECODE_PARTIAL_QSA, c.kernel)
		assert.Equal(t, int64(batchN*64*4), c.bufArgs[5].Size())
		assert.Equal(t, int64(batchN*2*4), c.bufArgs[6].Size())
		assert.Equal(t, uint32(64), readConstU32(&pool, c.constOffsets[8]))
		assert.Equal(t, uint32(4), readConstU32(&pool, c.constOffsets[9]))
	})

	t.Run("compiles the merge pass to the plain merge kernel", func(t *testing.T) {
		var pool constPool
		cmds, _, err := compileFlashQSA(qsaOp(true, 64), 0, bufs, &pool, tg, bufs.KV, bufs.KV, batchN, nHeads, nKVHeads, headDim, 1024, 1024)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_FLASH_DECODE_MERGE, cmds[0].kernel)
	})

	t.Run("refuses a zero group stride", func(t *testing.T) {
		var pool constPool
		_, _, err := compileFlashQSA(qsaOp(false, 0), 0, bufs, &pool, tg, bufs.KV, bufs.KV, batchN, nHeads, nKVHeads, headDim, 1024, 1024)
		require.Error(t, err)
	})
}
