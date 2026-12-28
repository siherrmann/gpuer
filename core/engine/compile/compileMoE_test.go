package compile

import (
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestMoeGroupedKernel pins which routed-expert projection form a shape gets. The threshold is the only part of
// the grouped kernels that is a judgement rather than a correctness property, so it is worth holding still: too
// low and a prefill tile with too few pairs per expert runs a kernel measured SLOWER than the decode form it
// replaced (0.88x for gate/up at 4 pairs), too high and the win is left on the table (7.8x for down at 32).
func TestMoeGroupedKernel(t *testing.T) {
	// Inkling 2 Mini: hidden 2304, expert intermediate 576, 128 experts, top-8, so nTok/16 pairs per expert.
	const h, i, e, k = 2304, 576, 128, 8
	gateUp := func(nTok int) (backend.KernelName, bool) {
		return moeGroupedKernel(backend.MOE_GATE_UP, nTok, k, h, i, e)
	}
	down := func(nTok int) (backend.KernelName, bool) { return moeGroupedKernel(backend.MOE_DOWN, nTok, k, i, h, e) }

	t.Run("decode stays on the decode form", func(t *testing.T) {
		_, use := gateUp(1)
		assert.False(t, use, "one row gives an expert no pairs to amortise a weight pass with")
		_, use = down(1)
		assert.False(t, use)
	})

	t.Run("down takes the grouped form from three pairs per expert and gate up from five", func(t *testing.T) {
		name, use := down(48) // 3 pairs each: 1.2x
		assert.True(t, use)
		assert.Equal(t, backend.KERNEL_MOE_DOWN_GROUPED_Q4_1, name)
		name, use = gateUp(80) // 5 pairs each: 1.9x
		assert.True(t, use)
		assert.Equal(t, backend.KERNEL_MOE_GATE_UP_GROUPED_Q4_1, name)
	})

	t.Run("below that the decode form keeps it", func(t *testing.T) {
		_, use := down(32) // 2 pairs each: 0.65x
		assert.False(t, use)
		_, use = gateUp(64) // 4 pairs each: 0.88x
		assert.False(t, use)
	})

	t.Run("the SiTU variant is picked for a SiTU gate up", func(t *testing.T) {
		name, use := moeGroupedKernel(backend.MOE_GATE_UP_SITU, 512, k, h, i, e)
		assert.True(t, use)
		assert.Equal(t, backend.KERNEL_MOE_GATE_UP_SITU_GROUPED_Q4_1, name)
	})

	t.Run("widths the thresholds cannot speak for keep the decode form", func(t *testing.T) {
		_, use := moeGroupedKernel(backend.MOE_DOWN, 4096, k, 128, h, e) // inDim of four k-steps
		assert.False(t, use, "too little inDim to amortise the staging")
		_, use = moeGroupedKernel(backend.MOE_DOWN, 4096, k, i, 32, e) // outDim under one 64-row tile
		assert.False(t, use, "most of the output tile would be masked")
		_, use = moeGroupedKernel(backend.MOE_DOWN, 4096, k, 300, h, e) // inDim not a whole number of q4_1 blocks
		assert.False(t, use)
	})

	t.Run("a degenerate shape is not an error", func(t *testing.T) {
		for _, c := range [][3]int{{0, k, e}, {512, 0, e}, {512, k, 0}} {
			_, use := moeGroupedKernel(backend.MOE_DOWN, c[0], c[1], i, h, c[2])
			assert.False(t, use, "nTok=%d topK=%d experts=%d", c[0], c[1], c[2])
		}
	})

	t.Run("every slab stages the bytes and the elements the fragments then read", func(t *testing.T) {
		const rawStrideWords = 11 * 4 // MG_MOE_RAW_STRIDE uint4 per staged row, in 4-byte words

		for _, inDim := range []int{256, 512, 2304, 576, 288, 32, 1568, 100 * 32} {
			t.Run(fmt.Sprintf("inDim%d", inDim), func(t *testing.T) {
				require.Zero(t, inDim%32, "the gate only lets through a whole number of 32-element blocks")
				nBlocks := inDim / 32
				nSlabs := (nBlocks + 7) / 8
				rowBytes := nBlocks * 20

				staged := make([]bool, rowBytes) // bytes of one weight row that some slab stages
				blocksRead := 0                  // blocks the fragment loop consumes
				floats := make([]bool, inDim)    // activation elements some slab stages

				for slab := 0; slab < nSlabs; slab++ {
					nb := nBlocks - slab*8
					if nb > 8 {
						nb = 8
					}
					require.Positive(t, nb, "slab %d of %d is empty: the slab count is wrong", slab, nSlabs)
					blocksRead += nb

					if nb == 8 {
						for w := 0; w < 10; w++ { // ten 16-byte loads
							off := slab*160 + w*16
							require.LessOrEqual(t, off+16, rowBytes, "full slab %d word %d runs past the row", slab, w)
							for b := off; b < off+16; b++ {
								require.False(t, staged[b], "byte %d staged twice", b)
								staged[b] = true
							}
							require.Less(t, w*4+3, rawStrideWords, "staged row overruns MG_MOE_RAW_STRIDE")
						}
					} else {
						for u := 0; u < nb*5; u++ { // nb * 20 bytes, a word at a time
							off := slab*160 + u*4
							require.LessOrEqual(t, off+4, rowBytes, "tail slab word %d runs past the row", u)
							for b := off; b < off+4; b++ {
								require.False(t, staged[b], "byte %d staged twice", b)
								staged[b] = true
							}
							require.Less(t, u, rawStrideWords, "staged tail row overruns MG_MOE_RAW_STRIDE")
						}
					}

					for k4 := 0; k4 < nb*32/4; k4++ {
						for i := 0; i < 4; i++ {
							e := slab*256 + k4*4 + i
							require.Less(t, e, inDim, "activation staging runs past inDim")
							require.False(t, floats[e], "activation element %d staged twice", e)
							floats[e] = true
						}
					}
				}

				for b, ok := range staged {
					require.True(t, ok, "byte %d of the weight row was never staged", b)
				}
				for e, ok := range floats {
					require.True(t, ok, "activation element %d was never staged", e)
				}
				assert.Equal(t, nBlocks, blocksRead, "the fragment loop consumes every staged block exactly once")
			})
		}
	})
}

// TestMoEWMMATailStagingCovers models the staging arithmetic of the ROCm and CUDA grouped expert kernels
// (platform/{rocm,cuda}/shaders/moe.{hip,cu}, mg_moe_wmma_op) after they were given a tail slab, and checks the
// one property that cannot be eyeballed: that the slabs together stage each weight row exactly once, end on the
// row's last byte, and never write past the staging buffer.
//
// It is a model and not the kernel. Neither hipcc nor nvcc exists on this machine, so those two kernels are
// UNVERIFIED here -- they are not even syntax-checked, let alone run. What this does cover is the indexing, which
// is where a tail path goes wrong: a slab count that drops the last blocks, a word offset that overruns the row,

func TestMoeScratchPtrs(t *testing.T) {
	_, bufs := newCompileTestBufs(t)
	const base, nTok, topK = 1024, 8, 4

	t.Run("points every block at its place in the activation pool", func(t *testing.T) {
		l := program.MoEScratchLayout(nTok, topK)
		ids, wts, counts, pairs, active, nActive := moeScratchPtrs(bufs, base, nTok, topK)
		for i, want := range []uint64{l.Ids, l.Wts, l.Counts, l.Pairs, l.Active, l.NActive} {
			got := []backend.DevicePtr{ids, wts, counts, pairs, active, nActive}[i]
			assert.Equalf(t, uintptr((base+want)*4), got.RawPointer()-bufs.ActPool.RawPointer(), "block %d", i)
		}
	})

	t.Run("sizes the blocks the kernels write", func(t *testing.T) {
		ids, wts, counts, pairs, active, nActive := moeScratchPtrs(bufs, base, nTok, topK)
		assert.Equal(t, int64(nTok*topK*4), ids.Size())
		assert.Equal(t, int64(nTok*topK*4), wts.Size())
		assert.Equal(t, int64(program.MoEMaxExperts*4), counts.Size())
		assert.Equal(t, int64(program.MoEMaxExperts*nTok*4), pairs.Size())
		assert.Equal(t, int64(program.MoEMaxExperts*4), active.Size())
		assert.Equal(t, int64(4), nActive.Size())
	})
}

func TestCompileMoERoute(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles to one routing command", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileMoERoute, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoERoute(0, 4096, 8, 128, 4, program.MOE_ROUTE_SIGMOID, 1, 0)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_MOE_ROUTE, cmds[0].kernel)
	})

	t.Run("a layer of more than 256 experts takes the wide router", func(t *testing.T) {
		cmds, _, err := compileOne(t, compileMoERoute, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoERoute(0, 4096, 8, 300, 4, program.MOE_ROUTE_SIGMOID, 1, 0)
			})
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_MOE_ROUTE_WIDE, cmds[0].kernel)
		assert.Equal(t, [3]uint32{512, 1, 1}, cmds[0].tg)
		assert.Len(t, cmds[0].bufArgs, 8)

		cmds, _, err = compileOne(t, compileMoERoute, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoERouteFromHiddenBias(0, 0, 1024, 4096, 8192, 8, 300, 256, 4, 0, 1, 0)
			})
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_MOE_ROUTE_BIAS_WIDE, cmds[1].kernel)
		assert.Len(t, cmds[1].bufArgs, 9)
	})

	t.Run("a platform without the wide router refuses such a layer", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoERoute(0, 4096, 8, 300, 4, 0, 1, 0)
		})
		_, _, err := compileMoERoute([]program.VMMicroOp{op}, 0, bufs, &pool, baseExpertDriver{driver})
		assert.ErrorContains(t, err, "unsupported geometry")
	})

	t.Run("computes the logits itself for the fused form", func(t *testing.T) {
		cmds, _, err := compileOne(t, compileMoERoute, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoERouteFromHidden(0, 0, 4096, 8192, 8, 128, 256, 4, program.MOE_ROUTE_SIGMOID, 1, 0)
			})
		require.NoError(t, err)
		require.Len(t, cmds, 2)
		assert.Equal(t, backend.KERNEL_MOE_ROUTER_LOGITS, cmds[0].kernel)
		assert.Equal(t, backend.KERNEL_MOE_ROUTE, cmds[1].kernel)
	})

	t.Run("refuses a geometry the kernel cannot run", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoERoute(0, 4096, 8, 128, 4, 0, 1, 0)
		})
		op.DimN = program.MoEMaxExperts + 1
		_, _, err := compileMoERoute([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "unsupported geometry")
	})

	t.Run("refuses a router width that is not a multiple of four", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoERouteFromHidden(0, 0, 4096, 8192, 8, 128, 258, 4, 0, 1, 0)
		})
		_, _, err := compileMoERoute([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "multiple of 4")
	})

	t.Run("refuses the selection bias without sigmoid scores", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoERoute(0, 4096, 8, 128, 4, program.MOE_ROUTE_SEL_BIAS, 1, 0)
		})
		_, _, err := compileMoERoute([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "needs sigmoid scores")
	})

	t.Run("refuses to run without the usage counters", func(t *testing.T) {
		var pool constPool
		noUsage := bufs
		noUsage.MoEUsage = nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoERoute(0, 4096, 8, 128, 4, 0, 1, 0)
		})
		_, _, err := compileMoERoute([]program.VMMicroOp{op}, 0, noUsage, &pool, driver)
		assert.ErrorContains(t, err, "MoEUsage")
	})
}

// baseExpertDriver is a driver that does not report MoECaps: it has the expert kernels of every platform and no more.
type baseExpertDriver struct{ backend.GPUDriver }

// wmmaExpertDriver is a driver with every expert kernel, the matrix-unit prefill forms included.
type wmmaExpertDriver struct{ backend.GPUDriver }

func (wmmaExpertDriver) MoECaps() backend.MoECaps { return backend.MoEAllCaps() }
func (wmmaExpertDriver) MoEWMMA() bool            { return true }

func TestCompileMoEExpert(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles the gate/up projection", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileMoEExpert, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoEGateUp(0, 4096, 8192, 1, 2304, 576, 8, 1234, 0, 128, program.QUANT_Q_4_1)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.NotEmpty(t, cmds)
	})

	t.Run("compiles the down projection", func(t *testing.T) {
		cmds, _, err := compileOne(t, compileMoEExpert, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoEDown(0, 4096, 8192, 1, 576, 2304, 8, 1234, 0, 128, program.QUANT_Q_4_1)
			})
		require.NoError(t, err)
		require.NotEmpty(t, cmds)
	})

	t.Run("refuses a weight format that has no expert kernel", func(t *testing.T) {
		var pool constPool
		for _, quant := range []program.VMQuantType{program.QUANT_FP_32, 200} {
			op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoEGateUp(0, 4096, 8192, 1, 2304, 576, 8, 1234, 0, 128, quant)
			})
			_, _, err := compileMoEExpert([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
			assert.ErrorContains(t, err, "no expert kernel")
		}
	})

	t.Run("refuses what the platform's kernels do not read", func(t *testing.T) {
		var pool constPool
		base := baseExpertDriver{driver}
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoEDown(0, 4096, 8192, 1, 512, 256, 8, 1234, 0, 128, program.QUANT_Q_4_K)
		})
		_, _, err := compileMoEExpert([]program.VMMicroOp{op}, 0, bufs, &pool, base)
		assert.ErrorContains(t, err, "no expert kernel on this platform")
		op = buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoEUp(0, 4096, 8192, 1, 512, 256, 8, 0, 128, program.QUANT_Q_4_1, 16)
		})
		_, _, err = compileMoEExpert([]program.VMMicroOp{op}, 0, bufs, &pool, base)
		assert.ErrorContains(t, err, "without a gate")
	})

	t.Run("refuses tiered units for experts without a gate", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoEUp(0, 4096, 8192, 1, 512, 256, 8, 0, 128, program.QUANT_MOE_TIER, 16)
		})
		_, _, err := compileMoEExpert([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "no expert kernel")
	})

	t.Run("every format takes its own kernels, the matrix-unit ones for whole prefill tiles", func(t *testing.T) {
		tiled := bufs
		tiled.RowsPerSeq = 160
		for _, qt := range backend.MoEFormats {
			quant, ok := program.MoEQuant(qt)
			require.True(t, ok)
			for projection, build := range map[backend.MoEProjection]func(*program.ProgramBuilder) *program.ProgramBuilder{
				backend.MOE_GATE_UP: func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.MoEGateUp(0, 4096, 8192, 160, 256, 300, 2, 1234, 0, 8, quant)
				},
				backend.MOE_GATE_UP_SITU: func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.MoEGateUpSiTU(0, 4096, 8192, 160, 256, 300, 2, 1234, 0, 8, quant, 4, 25)
				},
				backend.MOE_UP: func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.MoEUp(0, 4096, 8192, 160, 256, 300, 2, 0, 8, quant, 16)
				},
				backend.MOE_DOWN: func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.MoEDown(0, 4096, 8192, 160, 256, 300, 2, 1234, 0, 8, quant)
				},
			} {
				scalars := map[backend.MoEProjection]int{backend.MOE_GATE_UP: 5, backend.MOE_GATE_UP_SITU: 7, backend.MOE_UP: 6, backend.MOE_DOWN: 5}[projection]
				cmds, _, err := compileOne(t, compileMoEExpert, bufs, wmmaExpertDriver{driver}, build)
				require.NoError(t, err)
				require.Len(t, cmds, 1)
				assert.Equal(t, backend.MoEExpertKernel(projection, false, qt), cmds[0].kernel)
				assert.Equal(t, [3]uint32{75, 8, 1}, cmds[0].grid)
				assert.Len(t, cmds[0].constOffsets, scalars)

				cmds, _, err = compileOne(t, compileMoEExpert, tiled, wmmaExpertDriver{driver}, build)
				require.NoError(t, err)
				require.Len(t, cmds, 1)
				assert.Equal(t, backend.MoEExpertKernel(projection, true, qt), cmds[0].kernel)
				assert.Equal(t, [3]uint32{5, 2, 8}, cmds[0].grid)
				assert.Equal(t, [3]uint32{256, 1, 1}, cmds[0].tg)
				assert.Len(t, cmds[0].constOffsets, scalars)
			}
		}
	})

	t.Run("up reads the rows of the tokens and down those of the pairs", func(t *testing.T) {
		for _, c := range []struct {
			code program.VMOpCode
			rows int64
		}{{program.OP_MOE_UP, 4}, {program.OP_MOE_DOWN, 4 * 2}} {
			var pool constPool
			op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoEUp(0, 4096, 8192, 4, 256, 64, 2, 0, 8, program.QUANT_MX_FP_4, 16)
			})
			op.OpCode = uint32(c.code)
			cmds, _, err := compileMoEExpert([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
			require.NoError(t, err)
			assert.Equal(t, c.rows*256*4, cmds[0].bufArgs[0].Size())
		}
	})

	t.Run("refuses to run without the expert address table", func(t *testing.T) {
		var pool constPool
		noTable := bufs
		noTable.MoETable = nil
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoEGateUp(0, 4096, 8192, 1, 2304, 576, 8, 1234, 0, 128, program.QUANT_Q_4_1)
		})
		_, _, err := compileMoEExpert([]program.VMMicroOp{op}, 0, noTable, &pool, driver)
		assert.ErrorContains(t, err, "MoETable")
	})

	t.Run("refuses an input dimension that is not a whole number of blocks", func(t *testing.T) {
		var pool constPool
		op := buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.MoEGateUp(0, 4096, 8192, 1, 2300, 576, 8, 1234, 0, 128, program.QUANT_Q_4_1)
		})
		_, _, err := compileMoEExpert([]program.VMMicroOp{op}, 0, bufs, &pool, driver)
		assert.ErrorContains(t, err, "unsupported geometry")
	})
}

// tierGroupedDriver is a driver that offers the grouped form of the tiered expert units.
type tierGroupedDriver struct{ backend.GPUDriver }

func (tierGroupedDriver) MoEGroupedTier() bool { return true }

func TestMoeTierGrouped(t *testing.T) {
	t.Run("takes the grouped form from the measured pairs per expert of each format", func(t *testing.T) {
		for _, gateUp := range []bool{true, false} {
			for _, qt := range backend.MoETierFormats {
				minPairs := backend.MoETierGroupedMinPairs(gateUp, qt)
				assert.True(t, moeTierGrouped(gateUp, qt, 256*minPairs/8, 8, 256))
				assert.False(t, moeTierGrouped(gateUp, qt, 256*minPairs/8-1, 8, 256))
			}
		}
	})

	t.Run("a decode row keeps the decode form", func(t *testing.T) {
		assert.False(t, moeTierGrouped(false, backend.QUANT_T_3_2, 1, 8, 256))
	})

	t.Run("no experts is no grouped form", func(t *testing.T) {
		assert.False(t, moeTierGrouped(true, backend.QUANT_T_3_2, 4096, 8, 0))
	})
}

func TestCompileMoETier(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)
	opN := func(gateUp bool, in, nTok int, flags uint32) program.VMMicroOp {
		return buildOp(t, func(b *program.ProgramBuilder) *program.ProgramBuilder {
			if gateUp {
				b = b.MoEGateUp(0, 4096, 8192, nTok, in, 512, 8, 0, 0, 256, program.QUANT_MOE_TIER)
			} else {
				b = b.MoEDown(0, 4096, 8192, nTok, in, 2048, 8, 0, 0, 256, program.QUANT_MOE_TIER)
			}
			b.Bytecode()[0].Flags |= flags
			return b
		})
	}
	op := func(gateUp bool, in int, flags uint32) program.VMMicroOp { return opN(gateUp, in, 1, flags) }

	t.Run("one dispatch per tier format", func(t *testing.T) {
		var pool constPool
		cmds, consumed, err := compileMoEExpert([]program.VMMicroOp{op(true, 2048, 0)}, 0, bufs, &pool, driver)
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 2)
		assert.Equal(t, []backend.KernelName{backend.KERNEL_MOE_GATE_UP_T3_2, backend.KERNEL_MOE_GATE_UP_P5_1}, []backend.KernelName{cmds[0].kernel, cmds[1].kernel})
		assert.Len(t, cmds[0].constOffsets, 4)
	})

	t.Run("down takes the down kernels", func(t *testing.T) {
		var pool constPool
		cmds, _, err := compileMoETier(op(false, 512, 0), 0, bufs, &pool, driver, false)
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_MOE_DOWN_T3_2, cmds[0].kernel)
	})

	t.Run("a prefill tile takes the grouped form where the driver has it", func(t *testing.T) {
		var pool constPool
		nTok := 256 * backend.MoETierGroupedMinPairs(true, backend.QUANT_T_3_2) / 8
		cmds, _, err := compileMoETier(opN(true, 2048, nTok, 0), 0, bufs, &pool, tierGroupedDriver{driver}, true)
		require.NoError(t, err)
		require.Len(t, cmds, 2)
		assert.Equal(t, []backend.KernelName{backend.KERNEL_MOE_GATE_UP_GROUPED_T3_2, backend.KERNEL_MOE_GATE_UP_GROUPED_P5_1}, []backend.KernelName{cmds[0].kernel, cmds[1].kernel})
		assert.Equal(t, [3]uint32{512 / backend.MoEGroupedRowsPerBlock, 256, 1}, cmds[0].grid)
		assert.Equal(t, [3]uint32{backend.MoEGroupedThreads, 1, 1}, cmds[0].tg)
	})

	t.Run("each format takes its own crossover", func(t *testing.T) {
		var pool constPool
		nTok := 256 * backend.MoETierGroupedMinPairs(true, backend.QUANT_P_5_1) / 8
		cmds, _, err := compileMoETier(opN(true, 2048, nTok, 0), 0, bufs, &pool, tierGroupedDriver{driver}, true)
		require.NoError(t, err)
		assert.Equal(t, []backend.KernelName{backend.KERNEL_MOE_GATE_UP_T3_2, backend.KERNEL_MOE_GATE_UP_GROUPED_P5_1}, []backend.KernelName{cmds[0].kernel, cmds[1].kernel})
		assert.Equal(t, [3]uint32{64, 1, 1}, cmds[0].tg)
	})

	t.Run("a decode row keeps the decode form on a driver with the grouped form", func(t *testing.T) {
		var pool constPool
		cmds, _, err := compileMoETier(op(false, 512, 0), 0, bufs, &pool, tierGroupedDriver{driver}, false)
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_MOE_DOWN_T3_2, cmds[0].kernel)
		assert.Equal(t, [3]uint32{64, 1, 1}, cmds[0].tg)
	})

	t.Run("a prefill tile keeps the decode form on a driver without the grouped form", func(t *testing.T) {
		var pool constPool
		cmds, _, err := compileMoETier(opN(false, 512, 1024, 0), 0, bufs, &pool, driver, false)
		require.NoError(t, err)
		assert.Equal(t, backend.KERNEL_MOE_DOWN_T3_2, cmds[0].kernel)
	})

	t.Run("refuses the SiTU activation", func(t *testing.T) {
		var pool constPool
		_, _, err := compileMoETier(op(true, 2048, program.MOE_ACT_SITU), 0, bufs, &pool, driver, true)
		assert.ErrorContains(t, err, "SiTU")
	})

	t.Run("refuses an input of no whole block", func(t *testing.T) {
		var pool constPool
		_, _, err := compileMoETier(op(true, 96, 0), 0, bufs, &pool, driver, true)
		assert.ErrorContains(t, err, "unsupported geometry")
	})

	t.Run("refuses to run without the expert address table", func(t *testing.T) {
		var pool constPool
		noTable := bufs
		noTable.MoETable = nil
		_, _, err := compileMoETier(op(true, 2048, 0), 0, noTable, &pool, driver, true)
		assert.ErrorContains(t, err, "MoETable")
	})
}

func TestMoeExpertConsts(t *testing.T) {
	t.Run("adds the five shape words in order", func(t *testing.T) {
		var pool constPool
		got := moeExpertConsts(&pool, 8, 2304, 576, 4, 1234)
		require.Len(t, got, 5)
		for i := 1; i < len(got); i++ {
			assert.Greaterf(t, got[i], got[i-1], "constant %d is not after the one before", i)
		}
	})

	t.Run("adds what the activation takes after them", func(t *testing.T) {
		var pool constPool
		plain := moeExpertConsts(&pool, 8, 2304, 576, 4, 1234)
		situ := moeExpertConsts(&pool, 8, 2304, 576, 4, 1234, 4, 25)
		assert.Len(t, plain, 5)
		assert.Len(t, situ, 7)
	})

	t.Run("gives a second op its own slots", func(t *testing.T) {
		// The pool appends; it does not look for a word it already holds, so
		// two ops of the same shape get two sets of constants.
		var pool constPool
		first := moeExpertConsts(&pool, 8, 2304, 576, 4, 1234)
		second := moeExpertConsts(&pool, 8, 2304, 576, 4, 1234)
		require.Len(t, second, len(first))
		assert.Greater(t, second[0], first[len(first)-1])
	})
}

func TestCompileMoECombine(t *testing.T) {
	driver, bufs := newCompileTestBufs(t)

	t.Run("compiles to one combine command over the hidden width", func(t *testing.T) {
		cmds, consumed, err := compileOne(t, compileMoECombine, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoECombine(0, 4096, 8192, 12288, 16384, 8, 2304, 4, true)
			})
		require.NoError(t, err)
		assert.Equal(t, 1, consumed)
		require.Len(t, cmds, 1)
		assert.Equal(t, backend.KERNEL_MOE_COMBINE, cmds[0].kernel)
		assert.Equal(t, [3]uint32{(2304 + 255) / 256, 8, 1}, cmds[0].grid)
		assert.True(t, cmds[0].barrierAfter)
	})

	t.Run("binds the hidden rows in place of the shared output when there is none", func(t *testing.T) {
		cmds, _, err := compileOne(t, compileMoECombine, bufs, driver,
			func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.MoECombine(0, 4096, 8192, 12288, 16384, 8, 2304, 4, false)
			})
		require.NoError(t, err)
		require.Len(t, cmds, 1)
		assert.Equal(t, cmds[0].bufArgs[2].RawPointer(), cmds[0].bufArgs[3].RawPointer(),
			"the shared slot is bound but unread, so it points at the hidden rows")
	})
}
