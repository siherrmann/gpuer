package compile

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
)

// noStreams is a driver without the StreamKernels capability.
type noStreams struct{ backend.GPUDriver }

// streamCase is one op, the function that lowers it and the single dispatch expected of it.
type streamCase struct {
	compile compileFn
	build   func(*program.ProgramBuilder) *program.ProgramBuilder
	kernel  backend.KernelName
	grid    [3]uint32
	consts  []uint32 // fp32 constants as their bits
}

// compileStreamCase lowers c's op over bufs.
func compileStreamCase(t *testing.T, c streamCase, driver backend.GPUDriver, bufs PlannedBuffers) ([]plannedCmd, *constPool, error) {
	t.Helper()
	var pool constPool
	cmds, consumed, err := c.compile([]program.VMMicroOp{buildOp(t, c.build)}, 0, bufs, &pool, driver)
	if err == nil {
		require.Equal(t, 1, consumed)
	}
	return cmds, &pool, err
}

// streamDispatch checks c's dispatch and that a driver without the kernels refuses the op.
func streamDispatch(t *testing.T, c streamCase) {
	t.Helper()
	t.Run("dispatches the kernel", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		cmds, pool, err := compileStreamCase(t, c, driver, bufs)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, c.kernel, cmds[0].kernel)
		assert.Equal(t, c.grid, cmds[0].grid)
		assert.True(t, cmds[0].barrierAfter)
		require.Len(t, cmds[0].constOffsets, len(c.consts))
		for k, w := range c.consts {
			assert.Equal(t, w, readConstU32(pool, cmds[0].constOffsets[k]), "const %d", k)
		}
	})

	t.Run("refuses a driver without the kernels", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		_, _, err := compileStreamCase(t, c, noStreams{driver}, bufs)
		require.ErrorContains(t, err, "stream kernels")
	})
}

func TestCheckStreamKernels(t *testing.T) {
	driver, _ := newCompileTestBufs(t)

	t.Run("a driver that reports them passes", func(t *testing.T) {
		require.NoError(t, checkStreamKernels(driver, 0))
	})

	t.Run("a driver that does not is named with the op", func(t *testing.T) {
		require.ErrorContains(t, checkStreamKernels(noStreams{driver}, 3), "index 3")
	})
}

func TestCheckTokenPool(t *testing.T) {
	t.Run("one pool, a state block and positions pass", func(t *testing.T) {
		_, bufs := newCompileTestBufs(t)
		require.NoError(t, checkTokenPool(bufs, 0))
	})

	t.Run("anything missing is refused", func(t *testing.T) {
		for name, drop := range map[string]func(*PlannedBuffers){
			"pool":      func(b *PlannedBuffers) { b.KV = nil },
			"one piece": func(b *PlannedBuffers) { b.KVChunks.Buffers = []backend.DevicePtr{b.KV} },
			"state":     func(b *PlannedBuffers) { b.State = nil },
			"positions": func(b *PlannedBuffers) { b.SeqPos = nil },
		} {
			_, bufs := newCompileTestBufs(t)
			drop(&bufs)
			require.Errorf(t, checkTokenPool(bufs, 0), "%s", name)
		}
	})
}

func TestCompileClampedSquareReLU(t *testing.T) {
	streamDispatch(t, streamCase{compileClampedSquareReLU, func(b *program.ProgramBuilder) *program.ProgramBuilder {
		return b.ClampedSquareReLU(0, 3, 300, 16)
	}, backend.KERNEL_CLAMPED_SQUARE_RELU, [3]uint32{4, 1, 1}, []uint32{900, math.Float32bits(16)}})
}

func TestCompileStreamRead(t *testing.T) {
	streamDispatch(t, streamCase{compileStreamRead, func(b *program.ProgramBuilder) *program.ProgramBuilder {
		return b.StreamRead(0, 0, 0, 0, 5, 3, 300, 0.5)
	}, backend.KERNEL_STREAM_READ, [3]uint32{5, 1, 1}, []uint32{5, 3, 300, math.Float32bits(0.5)}})
}

func TestCompileStreamWrite(t *testing.T) {
	streamDispatch(t, streamCase{compileStreamWrite, func(b *program.ProgramBuilder) *program.ProgramBuilder {
		return b.StreamWrite(0, 0, 0, 0, 5, 3, 300)
	}, backend.KERNEL_STREAM_WRITE, [3]uint32{6, 1, 1}, []uint32{5, 3, 300}})
}

func TestCompileDeltaProduct(t *testing.T) {
	c := streamCase{compileDeltaProduct, func(b *program.ProgramBuilder) *program.ProgramBuilder {
		return b.DeltaProduct(0, 2, 4, program.DeltaProduct{Heads: 3, Updates: 3, DecayMin: -1, Eps: 0.5})
	}, backend.KERNEL_DELTA_PRODUCT, [3]uint32{6, 1, 1}, []uint32{4, 2, 3, 3, math.Float32bits(-1), math.Float32bits(0.5)}}
	streamDispatch(t, c)

	t.Run("refuses a program without a recurrent state", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.DeltaNetState = nil
		_, _, err := compileStreamCase(t, c, driver, bufs)
		require.ErrorContains(t, err, "DeltaNetState")
	})
}

func TestCompileTokenSelect(t *testing.T) {
	sel := func(slots int) streamCase {
		return streamCase{compileTokenSelect, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.TokenSelect(0, 0, 64, 0, 0, 2, 4, 128, 2048, slots)
		}, backend.KERNEL_TOKEN_SELECT, [3]uint32{2, 1, 1}, []uint32{0, 2, 4, 128, 2048, uint32(slots)}}
	}
	streamDispatch(t, sel(4096))

	t.Run("rows take turns with the scores of a long cache", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		cmds, pool, err := compileStreamCase(t, sel(20<<20), driver, bufs)
		require.NoError(t, err)
		require.Len(t, cmds, 2)
		for i, c := range cmds {
			assert.Equal(t, [3]uint32{1, 1, 1}, c.grid)
			assert.True(t, c.barrierAfter, "the next rows write to the same scores")
			assert.Equal(t, uint32(i), readConstU32(pool, c.constOffsets[0]))
		}
	})

	t.Run("a quantized pool takes the kernel and the blocks of its format", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.KVQuant, bufs.KVQuantBlkBytes, bufs.KVQuantFmt = bufs.KV, 36, backend.KV_QUANT_Q_8_0
		cmds, _, err := compileStreamCase(t, sel(4096), driver, bufs)
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_TOKEN_SELECT_Q8_0, cmds[0].kernel)
		assert.Equal(t, bufs.KVQuant.Uintptr()+2*36, cmds[0].bufArgs[2].Uintptr())
	})

	t.Run("refuses a program without positions", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.SeqPos = nil
		_, _, err := compileStreamCase(t, sel(4096), driver, bufs)
		require.ErrorContains(t, err, "SeqPos")
	})
}

func TestCompileFlashAttentionMasked(t *testing.T) {
	attend := func(rows int, grid [3]uint32) streamCase {
		return streamCase{compileFlashAttentionMasked, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.FlashAttentionMasked(0, 64, 128, 0, 0, rows, 16, 2, 128, 4096, 0.5)
		}, backend.KERNEL_FLASH_ATTENTION_MASKED, grid, []uint32{uint32(rows), 16, 2, 128, 4096, math.Float32bits(0.5)}}
	}
	streamDispatch(t, attend(1, [3]uint32{16, 1, 1}))

	t.Run("many rows share a threadgroup between the heads of a K/V head", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		cmds, _, err := compileStreamCase(t, attend(64, [3]uint32{}), driver, bufs)
		require.NoError(t, err)
		assert.Equal(t, [3]uint32{2, 64, 1}, cmds[0].grid)
	})

	t.Run("a quantized pool takes the kernel of its format", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.KVQuant, bufs.KVQuantBlkBytes, bufs.KVQuantFmt = bufs.KV, 24, backend.KV_QUANT_Q_4_1
		cmds, _, err := compileStreamCase(t, attend(1, [3]uint32{}), driver, bufs)
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_FLASH_ATTENTION_MASKED_Q4_1, cmds[0].kernel)
	})

	t.Run("refuses a chunked pool", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		bufs.KVChunks.Buffers = []backend.DevicePtr{bufs.KV}
		_, _, err := compileStreamCase(t, attend(1, [3]uint32{}), driver, bufs)
		require.ErrorContains(t, err, "one piece")
	})
}
