package compile

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCompileGroupNorm(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("with gamma and beta", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.GroupNorm(0, 1024, 2048, 4096, 1, 8, 4, 4, 2, 1e-5, false)
		})
		cmds, consumed, err := compileGroupNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "groupnorm_kernel", cmds[0].kernel)
		assert.Equal(t, uint32(2), cmds[0].grid[0])
		assert.Equal(t, [3]uint32{backend.GroupNormThreads, 1, 1}, cmds[0].tg)
	})

	t.Run("without gamma or beta", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.GroupNorm(0, 0, 0, 4096, 1, 8, 4, 4, 2, 1e-5, false)
		})
		cmds, _, err := compileGroupNorm([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "groupnorm_kernel", cmds[0].kernel)
	})
}

func TestCompileUpsample2D(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.NearestUpsample2D(0, 4096, 1, 4, 8, 8, 2)
		})
		cmds, consumed, err := compileUpsample2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "nearest_upsample2d_kernel", cmds[0].kernel)
	})
}

func TestCompileConv2D(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("valid", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Conv2D(0, 0, 2048, 4096, 1, 4, 8, 8, 8, 3, 3, 1, 1, 1, 1, false)
		})
		cmds, consumed, err := compileConv2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "conv2d_kernel", cmds[0].kernel)
	})

	convOp := func(t *testing.T) program.VMMicroOp {
		return buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Conv2D(0, 0, 2048, 4096, 1, 8, 32, 8, 8, 3, 3, 1, 1, 1, 1, false)
		})
	}

	t.Run("a driver with a matrix-unit convolution gets the fp16 kernel for a large conv", func(t *testing.T) {
		var pool constPool
		cmds, _, err := compileConv2D([]program.VMMicroOp{convOp(t)}, 0, bufs, &pool, wmmaDriver{driver})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "conv2d_wmma_kernel", cmds[0].kernel)
	})

	t.Run("FullPrecisionConv keeps the fp32 kernel on such a driver", func(t *testing.T) {
		var pool constPool
		full := bufs
		full.FullPrecisionConv = true
		cmds, _, err := compileConv2D([]program.VMMicroOp{convOp(t)}, 0, full, &pool, wmmaDriver{driver})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, "conv2d_kernel", cmds[0].kernel)
	})

	t.Run("degenerate geometry errors", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Conv2D(0, 0, 2048, 4096, 1, 4, 8, 8, 8, 3, 3, 0, 1, 1, 1, false)
		})
		_, _, err := compileConv2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})

	t.Run("a conv over the command budget becomes commands over channel ranges", func(t *testing.T) {
		// The SDXL UNet's 3x3 2560 -> 1280 conv at 32x32: 60 GFLOP, two commands of 640 channels.
		const inC, outC, hw = 2560, 1280, 32 * 32
		const inOff, wOff, bOff, outOff = 0, 64, 8 << 20, 1 << 20
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Conv2D(inOff, wOff, bOff, outOff, 1, inC, outC, 32, 32, 3, 3, 1, 1, 1, 1, false)
		})
		cmds, consumed, err := compileConv2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 2)
		for k, c := range cmds {
			oc0 := int64(k * 640)
			assert.Equal(t, "conv2d_kernel", c.kernel)
			assert.Equal(t, [3]uint32{4, 4, 20}, c.grid)
			assert.Equal(t, uint32(640), readConstU32(&pool, c.constOffsets[2]), "outChan of command %d", k)
			assert.Equal(t, uint32(1), readConstU32(&pool, c.constOffsets[0]), "batch of command %d", k)
			assert.Equal(t, bufs.ActPool.Uintptr(), c.bufArgs[0].Uintptr(), "input of command %d", k)
			assert.Equal(t, bufs.Weights.Uintptr()+uintptr(wOff+oc0*inC*9*4), c.bufArgs[1].Uintptr(), "weights of command %d", k)
			assert.Equal(t, int64(640*inC*9*4), c.bufArgs[1].Size())
			assert.Equal(t, bufs.Weights.Uintptr()+uintptr(bOff+oc0*4), c.bufArgs[2].Uintptr(), "bias of command %d", k)
			assert.Equal(t, bufs.ActPool.Uintptr()+uintptr((outOff+oc0*hw)*4), c.bufArgs[3].Uintptr(), "output of command %d", k)
			assert.Equal(t, int64(640*hw*4), c.bufArgs[3].Size())
			assert.True(t, c.barrierAfter)
		}
	})

	t.Run("a batched conv over the budget is split per batch item", func(t *testing.T) {
		// 2 x (32 -> 32 at 1024x1024, 3x3): 19 GFLOP per item, 39 for both, so each item is a command of its own.
		const inC, outC, hw = 32, 32, 1024 * 1024
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Conv2D(0, 64, 4096, 0, 2, inC, outC, 1024, 1024, 3, 3, 1, 1, 1, 1, true)
		})
		cmds, _, err := compileConv2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 2)
		for k, c := range cmds {
			assert.Equal(t, uint32(1), readConstU32(&pool, c.constOffsets[0]))
			assert.Equal(t, uint32(outC), readConstU32(&pool, c.constOffsets[2]))
			assert.Equal(t, bufs.ActPool.Uintptr()+uintptr(k*inC*hw*4), c.bufArgs[0].Uintptr(), "input of item %d", k)
			assert.Equal(t, bufs.ActPool.Uintptr()+uintptr(64*4), c.bufArgs[1].Uintptr(), "weights in the activation pool")
			assert.Equal(t, bufs.ActPool.Uintptr()+uintptr(k*outC*hw*4), c.bufArgs[3].Uintptr(), "output of item %d", k)
		}
	})
}

func Test_conv2DParts(t *testing.T) {
	covers := func(t *testing.T, parts [][4]int32, batch, outChan int32) {
		t.Helper()
		seen := map[[2]int32]int{}
		for _, p := range parts {
			for b := p[0]; b < p[0]+p[1]; b++ {
				for oc := p[2]; oc < p[2]+p[3]; oc++ {
					seen[[2]int32{b, oc}]++
				}
			}
		}
		require.Len(t, seen, int(batch*outChan))
		for k, n := range seen {
			require.Equalf(t, 1, n, "batch %d channel %d", k[0], k[1])
		}
	}

	t.Run("a conv within the limit is one part", func(t *testing.T) {
		assert.Equal(t, [][4]int32{{0, 3, 0, 40}}, conv2DParts(3, 40, 10, 1200))
	})
	t.Run("channels split into balanced multiples of 32", func(t *testing.T) {
		parts := conv2DParts(1, 1280, 1, 728)
		assert.Equal(t, [][4]int32{{0, 1, 0, 640}, {0, 1, 640, 640}}, parts)
		covers(t, parts, 1, 1280)
	})
	t.Run("no part exceeds the limit", func(t *testing.T) {
		for _, c := range []struct{ outChan, limit int32 }{{1280, 100}, {320, 33}, {300, 70}, {13, 5}, {128, 9}, {3, 1}} {
			parts := conv2DParts(2, c.outChan, 1, int64(c.limit))
			covers(t, parts, 2, c.outChan)
			for _, p := range parts {
				assert.LessOrEqualf(t, int64(p[1])*int64(p[3]), int64(c.limit), "outChan %d limit %d part %v", c.outChan, c.limit, p)
			}
		}
	})
	t.Run("ranges are multiples of 8 when fewer than 32 channels fit", func(t *testing.T) {
		parts := conv2DParts(1, 64, 1, 20)
		assert.Equal(t, [][4]int32{{0, 1, 0, 16}, {0, 1, 16, 16}, {0, 1, 32, 16}, {0, 1, 48, 16}}, parts)
	})
	t.Run("a channel over the limit is a part of its own", func(t *testing.T) {
		assert.Equal(t, [][4]int32{{0, 1, 0, 1}, {0, 1, 1, 1}, {1, 1, 0, 1}, {1, 1, 1, 1}}, conv2DParts(2, 2, 100, 50))
	})
	t.Run("whole batch items when the channels fit", func(t *testing.T) {
		assert.Equal(t, [][4]int32{{0, 1, 0, 40}, {1, 1, 0, 40}, {2, 1, 0, 40}}, conv2DParts(3, 40, 10, 400))
	})
}

func TestCompileComputeEulerSchedule(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("valid", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.ComputeEulerSchedule(0, 64, 128, 192, 256, 1000, 20, 0.0001, 0.02)
		})
		cmds, consumed, err := compileComputeEulerSchedule([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "euler_schedule_kernel", cmds[0].kernel)
	})

	t.Run("zero steps errors", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.ComputeEulerSchedule(0, 64, 128, 192, 256, 1000, 0, 0.0001, 0.02)
		})
		_, _, err := compileComputeEulerSchedule([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileConvTranspose2D(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("valid", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.ConvTranspose2D(0, 0, 2048, 4096, 1, 4, 8, 8, 8, 3, 3, 1, 1, 1, 1, false)
		})
		cmds, consumed, err := compileConvTranspose2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "conv_transpose2d_kernel", cmds[0].kernel)
	})

	t.Run("degenerate geometry errors", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.ConvTranspose2D(0, 0, 2048, 4096, 1, 4, 8, 8, 8, 3, 3, 0, 1, 1, 1, false)
		})
		_, _, err := compileConvTranspose2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompilePool2D(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("max pooling", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Pool2D(0, 4096, 1, 4, 8, 8, 2, 2, 2, 2, 0, 0, true)
		})
		cmds, consumed, err := compilePool2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "pool2d_kernel", cmds[0].kernel)
	})

	t.Run("average pooling", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Pool2D(0, 4096, 1, 4, 8, 8, 2, 2, 2, 2, 0, 0, false)
		})
		cmds, _, err := compilePool2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
	})

	t.Run("degenerate geometry errors", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.Pool2D(0, 4096, 1, 4, 8, 8, 2, 2, 0, 2, 0, 0, true)
		})
		_, _, err := compilePool2D([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileCFGGuidance(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.CFGGuidance(0, 1024, 2048, 512, 7.5)
		})
		cmds, consumed, err := compileCFGGuidance([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "cfg_guidance_kernel", cmds[0].kernel)
	})
}

func TestCompileCFGRescale(t *testing.T) {
	t.Run("compiles to its kernel command", func(t *testing.T) {
		driver, bufs := newCompileTestBufs(t)
		var pool constPool

		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.CFGRescale(0, 1024, 512, 0.7)
		})
		cmds, consumed, err := compileCFGRescale([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "cfg_rescale_kernel", cmds[0].kernel)
	})
}

func TestCompileConcatDualEmb(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("valid", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.ConcatDualEmb(0, 1024, 4096, 8, 16, 16)
		})
		cmds, consumed, err := compileConcatDualEmb([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "concat_dual_emb_kernel", cmds[0].kernel)
	})

	t.Run("degenerate shape errors", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.ConcatDualEmb(0, 1024, 4096, 8, 0, 0)
		})
		_, _, err := compileConcatDualEmb([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.Error(t, err)
	})
}

func TestCompileBiasAddNCHW(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("bias in weights pool", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.BiasAddNCHW(0, 1024, 4096, 1, 8, 16, false)
		})
		cmds, consumed, err := compileBiasAddNCHW([]program.VMMicroOp{op}, 0, bufs, &pool, driver)

		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, "bias_add_nchw_kernel", cmds[0].kernel)
	})

	t.Run("bias in act pool", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.BiasAddNCHW(0, 512, 4096, 1, 8, 16, true)
		})
		cmds, _, err := compileBiasAddNCHW([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		require.Len(t, cmds, 1)
	})
}
