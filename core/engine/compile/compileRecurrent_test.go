package compile

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func TestDeltaStateF(t *testing.T) {
	_, bufs := newCompileTestBufs(t)

	t.Run("nil DeltaNetState returns nil, not a panic", func(t *testing.T) {
		assert.Nil(t, deltaStateF(PlannedBuffers{}, 0, 10))
	})
	t.Run("view is offset in floats and sized in floats", func(t *testing.T) {
		v := deltaStateF(bufs, 16, 4)
		require.NotNil(t, v)
		assert.Equal(t, uintptr(64), v.RawPointer()-bufs.DeltaNetState.RawPointer())
		assert.Equal(t, int64(16), v.Size())
	})
}

func TestDeltaHistF(t *testing.T) {
	_, bufs := newCompileTestBufs(t)

	t.Run("nil buf returns nil, not a panic", func(t *testing.T) {
		assert.Nil(t, deltaHistF(nil, 0, 10))
	})
	t.Run("view is offset in floats and sized in floats", func(t *testing.T) {
		v := deltaHistF(bufs.DeltaNetConvHistory, 8, 2)
		require.NotNil(t, v)
		assert.Equal(t, uintptr(32), v.RawPointer()-bufs.DeltaNetConvHistory.RawPointer())
		assert.Equal(t, int64(8), v.Size())
	})
}

func TestCompileCausalConv1DSiLU(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)
	plain := mocks.NewMockGPUDriver(t)

	run := func(t *testing.T, d backend.GPUDriver, b PlannedBuffers, numRows, convDim, convKernel, rowsPerSeq int) (*constPool, []plannedCmd, int, error) {
		t.Helper()
		var pool constPool
		op := buildOp(t, func(pb *program.ProgramBuilder) *program.ProgramBuilder {
			return pb.CausalConv1DSiLU(0, 4096, 8192, 16384, numRows, convDim, convKernel, rowsPerSeq)
		})
		cmds, n, err := compileCausalConv1DSiLU([]program.VMMicroOp{op}, 0, b, &pool, d)
		return &pool, cmds, n, err
	}

	t.Run("emits compute then history update", func(t *testing.T) {
		pool, cmds, n, err := run(t, driver, bufs, 8, 64, 4, 2)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		require.Len(t, cmds, 2)

		assert.Equal(t, string(backend.KERNEL_CAUSAL_CONV1D_SILU), string(cmds[0].kernel))
		assert.Equal(t, [3]uint32{2, 1, 1}, cmds[0].grid) // 8*64 elements / 256
		assert.Equal(t, [3]uint32{256, 1, 1}, cmds[0].tg)
		require.Len(t, cmds[0].bufArgs, 5)
		assert.Equal(t, int64(8*64*4), cmds[0].bufArgs[0].Size())
		assert.Equal(t, int64(64*4*4), cmds[0].bufArgs[1].Size())
		assert.Equal(t, int64(4*64*3*4), cmds[0].bufArgs[2].Size(), "history = batch*convDim*(K-1)")
		assert.Equal(t, bufs.SeqPos, cmds[0].bufArgs[4])
		for i, w := range []uint32{8, 64, 4, 2} {
			assert.Equal(t, w, readConstU32(pool, cmds[0].constOffsets[i]), "compute const %d", i)
		}
		assert.True(t, cmds[0].barrierAfter)

		assert.Equal(t, string(backend.KERNEL_CAUSAL_CONV1D_UPDATE_HISTORY), string(cmds[1].kernel))
		assert.Equal(t, [3]uint32{1, 1, 1}, cmds[1].grid) // batch*convDim = 256
		require.Len(t, cmds[1].bufArgs, 2)
		for i, w := range []uint32{64, 4, 2, 4} {
			assert.Equal(t, w, readConstU32(pool, cmds[1].constOffsets[i]), "update const %d", i)
		}
		assert.Equal(t, []backend.DevicePtr{bufs.SeqPos}, cmds[1].trailingBufArgs)
		assert.True(t, cmds[1].barrierAfter)
	})

	t.Run("rowsPerSeq zero defaults to one row per sequence", func(t *testing.T) {
		pool, cmds, _, err := run(t, driver, bufs, 4, 32, 4, 0)
		require.NoError(t, err)
		require.Len(t, cmds, 2)
		assert.Equal(t, uint32(1), readConstU32(pool, cmds[0].constOffsets[3]))
		assert.Equal(t, uint32(4), readConstU32(pool, cmds[1].constOffsets[3]), "batch = rows")
	})

	t.Run("grids round up and never reach zero", func(t *testing.T) {
		_, cmds, _, err := run(t, driver, bufs, 10, 64, 4, 1) // 640 elements -> 3 groups
		require.NoError(t, err)
		assert.Equal(t, uint32(3), cmds[0].grid[0])
		assert.Equal(t, uint32(3), cmds[1].grid[0])

		_, cmds, _, err = run(t, driver, bufs, 0, 0, 4, 1)
		require.NoError(t, err)
		assert.Equal(t, uint32(1), cmds[0].grid[0])
		assert.Equal(t, uint32(1), cmds[1].grid[0])
	})

	t.Run("missing conv history leaves a nil binding", func(t *testing.T) {
		noHist := bufs
		noHist.DeltaNetConvHistory = nil
		_, cmds, _, err := run(t, driver, noHist, 8, 64, 4, 2)
		require.NoError(t, err)
		assert.Nil(t, cmds[0].bufArgs[2])
		assert.Nil(t, cmds[1].bufArgs[1])
	})

	t.Run("every driver gets SeqPos as the history update's trailing arg", func(t *testing.T) {
		_, cmds, _, err := run(t, plain, bufs, 8, 64, 4, 2)
		require.NoError(t, err)
		assert.Equal(t, []backend.DevicePtr{bufs.SeqPos}, cmds[1].trailingBufArgs)
	})

	t.Run("a conv kernel wider than the history update's shift array is rejected", func(t *testing.T) {
		_, _, _, err := run(t, driver, bufs, 8, 64, 17, 1)
		assert.ErrorContains(t, err, "conv kernel size in (0, 16]")
	})

	t.Run("a zero conv kernel is rejected", func(t *testing.T) {
		_, _, _, err := run(t, driver, bufs, 8, 64, 0, 1)
		assert.ErrorContains(t, err, "conv kernel size in (0, 16]")
	})

	t.Run("the widest shifted conv kernel compiles", func(t *testing.T) {
		_, cmds, _, err := run(t, driver, bufs, 8, 64, 16, 1)
		require.NoError(t, err)
		assert.Len(t, cmds, 2)
	})
}

func TestCompileGatedDeltaRule(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)
	plain := mocks.NewMockGPUDriver(t)

	run := func(t *testing.T, d backend.GPUDriver, b PlannedBuffers, batchB, rowsPerSeq, vHeads, kHeads, headDim int) (*constPool, []plannedCmd, int, error) {
		t.Helper()
		var pool constPool
		op := buildOp(t, func(pb *program.ProgramBuilder) *program.ProgramBuilder {
			return pb.GatedDeltaRule(0, 0, 1024, 32768, batchB, rowsPerSeq, vHeads, kHeads, headDim, 1e-6, backend.DELTANET_GATE_SILU)
		})
		cmds, n, err := compileGatedDeltaRule([]program.VMMicroOp{op}, 0, b, &pool, d)
		return &pool, cmds, n, err
	}

	t.Run("single dispatch with all operands", func(t *testing.T) {
		pool, cmds, n, err := run(t, driver, bufs, 2, 3, 4, 2, 8)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, string(backend.KERNEL_GATED_DELTA_RULE), string(c.kernel))
		assert.Equal(t, [3]uint32{8, 1, 1}, c.grid, "batch*vHeads groups")
		assert.Equal(t, [3]uint32{8, 1, 1}, c.tg, "one thread per head dim")
		require.Len(t, c.bufArgs, 9)
		assert.Equal(t, int64(2*4*8*8*4), c.bufArgs[0].Size(), "state = batch*vHeads*hd*hd")
		assert.Equal(t, int64(6*2*8*4), c.bufArgs[1].Size(), "q = rows*kHeads*hd")
		assert.Equal(t, int64(6*4*8*4), c.bufArgs[3].Size(), "v = rows*vHeads*hd")
		assert.Equal(t, int64(6*4*4), c.bufArgs[4].Size(), "beta = rows*vHeads")
		assert.Equal(t, int64(8*4), c.bufArgs[7].Size(), "norm weight = headDim")
		require.Len(t, c.constOffsets, 7)
		for i, w := range []uint32{3, 4, 2, 8} {
			assert.Equal(t, w, readConstU32(pool, c.constOffsets[i]), "const %d", i)
		}
		assert.InDelta(t, 1e-6, readConstF32(pool, c.constOffsets[4]), 1e-9)
		assert.Equal(t, uint32(2), readConstU32(pool, c.constOffsets[5]))
		assert.Equal(t, uint32(backend.DELTANET_GATE_SILU), readConstU32(pool, c.constOffsets[6]), "the output gate")
		require.Len(t, c.trailingBufArgs, 3)
		assert.Equal(t, bufs.SeqPos, c.trailingBufArgs[2])
		assert.True(t, c.barrierAfter)
	})

	t.Run("operand layout follows the packed base offset", func(t *testing.T) {
		_, cmds, _, err := run(t, driver, bufs, 1, 2, 4, 2, 8)
		require.NoError(t, err)
		a := cmds[0].bufArgs
		base := bufs.ActPool.RawPointer()
		qElems := uintptr(2 * 2 * 8)
		assert.Equal(t, base, a[1].RawPointer())
		assert.Equal(t, base+qElems*4, a[2].RawPointer(), "k follows q")
		assert.Equal(t, base+2*qElems*4, a[3].RawPointer(), "v follows k")
		assert.Equal(t, bufs.Weights.RawPointer()+1024+4*4*2, a[7].RawPointer(), "norm weight follows ssmA and dtBias")
	})

	t.Run("batch zero defaults to one", func(t *testing.T) {
		pool, cmds, _, err := run(t, driver, bufs, 0, 2, 4, 2, 8)
		require.NoError(t, err)
		assert.Equal(t, uint32(4), cmds[0].grid[0])
		assert.Equal(t, uint32(1), readConstU32(pool, cmds[0].constOffsets[5]))
	})

	t.Run("missing delta state leaves a nil binding", func(t *testing.T) {
		noState := bufs
		noState.DeltaNetState = nil
		_, cmds, _, err := run(t, driver, noState, 1, 2, 4, 2, 8)
		require.NoError(t, err)
		assert.Nil(t, cmds[0].bufArgs[0])
	})

	t.Run("every driver gets dtBias, ssmA and SeqPos trailing", func(t *testing.T) {
		_, cmds, _, err := run(t, plain, bufs, 1, 2, 4, 2, 8)
		require.NoError(t, err)
		require.Len(t, cmds[0].trailingBufArgs, 3)
		assert.Equal(t, bufs.SeqPos, cmds[0].trailingBufArgs[2])
	})

	t.Run("a head wider than the kernel's staging is rejected", func(t *testing.T) {
		_, _, _, err := run(t, driver, bufs, 1, 1, 1, 1, 640)
		assert.ErrorContains(t, err, "head dim in (0, 512]")
	})

	t.Run("the widest staged head compiles", func(t *testing.T) {
		_, cmds, _, err := run(t, driver, bufs, 1, 1, 1, 1, 512)
		require.NoError(t, err)
		assert.Equal(t, [3]uint32{512, 1, 1}, cmds[0].tg)
	})
}

func TestCompileDeinterleaveHalves(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	run := func(t *testing.T, seqLen, heads, headDim int) (*constPool, []plannedCmd, int, error) {
		t.Helper()
		var pool constPool
		op := buildOp(t, func(pb *program.ProgramBuilder) *program.ProgramBuilder {
			return pb.DeinterleaveHalves(0, 4096, 8192, seqLen, heads, headDim)
		})
		cmds, n, err := compileDeinterleaveHalves([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		return &pool, cmds, n, err
	}

	t.Run("splits an interleaved input into two outputs", func(t *testing.T) {
		pool, cmds, n, err := run(t, 4, 8, 16)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, string(backend.KERNEL_DEINTERLEAVE_HALVES), string(c.kernel))
		assert.Equal(t, [3]uint32{2, 1, 1}, c.grid)
		require.Len(t, c.bufArgs, 3)
		assert.Equal(t, int64(512*2*4), c.bufArgs[0].Size())
		assert.Equal(t, int64(512*4), c.bufArgs[1].Size())
		assert.Equal(t, int64(512*4), c.bufArgs[2].Size())
		for i, w := range []uint32{4, 8, 16} {
			assert.Equal(t, w, readConstU32(pool, c.constOffsets[i]))
		}
		assert.True(t, c.barrierAfter)
	})
	t.Run("empty extent still launches one group", func(t *testing.T) {
		_, cmds, _, err := run(t, 0, 8, 16)
		require.NoError(t, err)
		assert.Equal(t, uint32(1), cmds[0].grid[0])
	})
	t.Run("grid rounds up", func(t *testing.T) {
		_, cmds, _, err := run(t, 1, 1, 257)
		require.NoError(t, err)
		assert.Equal(t, uint32(2), cmds[0].grid[0])
	})
}

func TestCompileDeinterleaveQKV(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	run := func(t *testing.T, rows, key, value int) (*constPool, []plannedCmd, int, error) {
		t.Helper()
		var pool constPool
		op := buildOp(t, func(pb *program.ProgramBuilder) *program.ProgramBuilder {
			return pb.DeinterleaveQKV(0, 8192, rows, key, value)
		})
		cmds, n, err := compileDeinterleaveQKV([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		return &pool, cmds, n, err
	}

	t.Run("covers rows * (2*key+value) elements", func(t *testing.T) {
		pool, cmds, n, err := run(t, 10, 64, 128)
		require.NoError(t, err)
		assert.Equal(t, 1, n)
		require.Len(t, cmds, 1)
		c := cmds[0]
		assert.Equal(t, string(backend.KERNEL_DEINTERLEAVE_QKV), string(c.kernel))
		assert.Equal(t, [3]uint32{10, 1, 1}, c.grid, "2560 elements / 256")
		require.Len(t, c.bufArgs, 2)
		assert.Equal(t, int64(2560*4), c.bufArgs[0].Size())
		assert.Equal(t, int64(2560*4), c.bufArgs[1].Size())
		for i, w := range []uint32{10, 64, 128} {
			assert.Equal(t, w, readConstU32(pool, c.constOffsets[i]))
		}
		assert.True(t, c.barrierAfter)
	})
	t.Run("single small row is one group", func(t *testing.T) {
		_, cmds, _, err := run(t, 1, 16, 32)
		require.NoError(t, err)
		assert.Equal(t, uint32(1), cmds[0].grid[0])
	})
	t.Run("zero rows still launches one group", func(t *testing.T) {
		_, cmds, _, err := run(t, 0, 16, 32)
		require.NoError(t, err)
		assert.Equal(t, uint32(1), cmds[0].grid[0])
	})
}
