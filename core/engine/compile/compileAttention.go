package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileAttention.go: CompileProgram's attention-pipeline opcodes --
// program.OP_M_RO_PE_ROTATE, program.OP_RO_PE_ROTATE, program.OP_KV_STORE, program.OP_FLASH_ATTENTION. See compile.go's
// own top-of-file comment for the full file map and compileNorm.go for the
// shared per-opcode function contract every compileXxx here follows.

// kvqF views the quantised KV pool at the block the float offset falls in.
func kvqF(bufs PlannedBuffers, floatOffset uint64, count int64) backend.DevicePtr {
	return bufs.KVQuant.Offset(intconv.To[int64](floatOffset/32)*int64(bufs.KVQuantBlkBytes), count)
}

// compileMRoPE lowers the OP_M_RO_PE_ROTATE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileMRoPE(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if bufs.MRoPEPositions == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_MROPE_ROTATE at index %d needs PlannedBuffers.MRoPEPositions, got nil", i)
	}
	mNumRows := int(op.ScalarParam4)
	mNHeads := int(op.DimN)
	mNKVHeads := int(op.DimM)
	mHeadDim := int(op.DimK)
	mSec0 := int32(op.ScalarParam2)
	mSec1 := int32(op.ScalarParam3)
	mMode := op.Flags
	qElems := intconv.To[int32](mNumRows * mNHeads * mHeadDim)
	kElems := intconv.To[int32](mNumRows * mNKVHeads * mHeadDim)
	total := mNumRows * mNHeads * (mHeadDim / 2)
	return []plannedCmd{{
		kernel: backend.KERNEL_MROPE_ROTATE,
		grid:   [3]uint32{intconv.To[uint32]((total + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, qElems),
			actF(bufs, op.InBOffset, kElems),
			bufs.MRoPEPositions,
		},
		constOffsets: []int64{
			pool.add(intconv.To[uint32](mNumRows)), pool.add(intconv.To[uint32](mNHeads)), pool.add(intconv.To[uint32](mNKVHeads)), pool.add(intconv.To[uint32](mHeadDim)),
			pool.add(intconv.Wrap[uint32](mSec0)), pool.add(intconv.Wrap[uint32](mSec1)), pool.add(op.ScalarParam1), pool.add(uint32(mMode)),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileRoPE lowers the OP_RO_PE_ROTATE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileRoPE(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	nHeads := intconv.Wrap[uint32](op.DimN)
	nKVHeads := intconv.Wrap[uint32](op.DimM)
	headDim := intconv.Wrap[uint32](op.DimK)
	rotDim := uint32(op.ScalarParam2)
	if rotDim == 0 {
		rotDim = headDim
	}
	totalThreads := nHeads * (rotDim / 2)
	qElems := intconv.Wrap[int32](nHeads * headDim)
	kElems := intconv.Wrap[int32](nKVHeads * headDim)
	mode := op.Flags & 0xFF
	if op.Flags&program.RO_PE_FUSE_K_CACHE_BIT != 0 {
		if bufs.KVQuant != nil {
			return nil, 0, fmt.Errorf("CompileProgram: OP_ROPE_ROTATE at index %d fuses the K-cache write into fp32 KV, which a quantized KV pool does not have -- build the graph with a separate KVStore (blocks.LayerConfig.KVQuantized)", i)
		}
		if mode != uint32(program.RO_PE_NEO_X) {
			return nil, 0, fmt.Errorf("CompileProgram: OP_ROPE_ROTATE at index %d has program.RoPEFuseKCacheBit with mode %d, only program.RO_PE_NEO_X (%d) is supported fused", i, mode, program.RO_PE_NEO_X)
		}
		return []plannedCmd{{
			kernel: backend.KERNEL_ROPE_NEOX_KVSTORE,
			grid:   [3]uint32{(totalThreads + 127) / 128, 1, 1}, tg: [3]uint32{128, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.OutOffset, qElems), actF(bufs, op.InAOffset, kElems),
				kvF(bufs, op.AuxOffset, 0), bufs.State,
			},
			constOffsets: []int64{
				pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim), pool.add(op.ScalarParam1), pool.add(float32(rotDim)),
				pool.add(intconv.To[uint32](op.IndexOffset)), pool.add(boolU32(op.Flags&program.RO_PE_CIRCULAR_BIT != 0)),
			},
			barrierAfter: true,
		}}, 1, nil
	}
	if op.Flags&^(uint32(0xFF)|program.RO_PE_BATCHED_DECODE_BIT) != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_ROPE_ROTATE at index %d has unrecognized flag bits 0x%x", i, op.Flags&^(uint32(0xFF)|program.RO_PE_BATCHED_DECODE_BIT))
	}
	modeArg := mode
	if op.Flags&program.RO_PE_BATCHED_DECODE_BIT != 0 {
		modeArg |= 0x100
	}
	ropeGridY := uint32(1)
	if h, ok := driver.(interface{ WideBatchGrid() int }); ok && h.WideBatchGrid() > 1 {
		ropeGridY = intconv.To[uint32](h.WideBatchGrid())
	}
	if mode == uint32(program.RO_PE_LEADING) {
		return compileRoPELeading(op, i, bufs, pool, [3]uint32{(totalThreads + 127) / 128, ropeGridY, 1}, rotDim)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_ROPE_PAIRWISE,
		grid:   [3]uint32{(totalThreads + 127) / 128, ropeGridY, 1}, tg: [3]uint32{128, 1, 1},
		bufArgs:         []backend.DevicePtr{actF(bufs, op.OutOffset, qElems), actF(bufs, op.InAOffset, kElems), bufs.State},
		constOffsets:    []int64{pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim), pool.add(op.ScalarParam1), pool.add(float32(rotDim)), pool.add(modeArg)},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
		barrierAfter:    true,
	}}, 1, nil
}

// compileRoPELeading lowers an OP_RO_PE_ROTATE of mode RO_PE_LEADING to one rope_leading_kernel dispatch over grid. The
// trailing buffer holds the positions the rotation reads: the rows' own (SeqPos), or the three-axis ones when the op
// deals its frequencies out to axes (RoPEConfig.AxisPairs).
func compileRoPELeading(op program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, grid [3]uint32, rotDim uint32) ([]plannedCmd, int, error) {
	pairsH, pairsW, axisRows := op.Pad[0], op.Pad[1], op.Pad[2]
	positions := bufs.SeqPos
	if axisRows > 0 {
		if positions = bufs.MRoPEPositions; positions == nil {
			return nil, 0, fmt.Errorf("CompileProgram: OP_RO_PE_ROTATE at index %d rotates by three-axis positions and needs bufs.MRoPEPositions", i)
		}
	}
	nHeads, nKVHeads, headDim := intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimK)
	return []plannedCmd{{
		kernel: backend.KERNEL_ROPE_LEADING,
		grid:   grid, tg: [3]uint32{128, 1, 1},
		bufArgs: []backend.DevicePtr{actF(bufs, op.OutOffset, intconv.Wrap[int32](nHeads*headDim)), actF(bufs, op.InAOffset, intconv.Wrap[int32](nKVHeads*headDim)), bufs.State},
		constOffsets: []int64{
			pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim), pool.add(rotDim), pool.add(op.ScalarParam1),
			pool.add(boolU32(op.Flags&program.RO_PE_BATCHED_DECODE_BIT != 0)), pool.add(axisRows), pool.add(pairsH), pool.add(pairsW),
		},
		trailingBufArgs: []backend.DevicePtr{positions},
		barrierAfter:    true,
	}}, 1, nil
}

// compileKVStore lowers the OP_KV_STORE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileKVStore(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	nKVHeads := intconv.Wrap[uint32](op.DimM)
	headDim := intconv.Wrap[uint32](op.DimK)
	kvElems := intconv.Wrap[int32](nKVHeads * headDim)
	if bufs.KVQuant != nil {
		if headDim%32 != 0 {
			return nil, 0, fmt.Errorf("CompileProgram: OP_KV_STORE at index %d: a quantized KV pool needs headDim %% 32 == 0, got %d", i, headDim)
		}
		bph := headDim / 32
		// One 32-lane block per (kv head, 32-float block); gridDim.y splits the
		// rows of a prefill tile across blocks (they write different slots).
		const rowSplits = 16
		return []plannedCmd{{
			kernel: backend.KVStoreQuantKernel(bufs.KVQuantFmt),
			grid:   [3]uint32{nKVHeads * bph, rowSplits, 1}, tg: [3]uint32{32, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, kvElems), actF(bufs, op.InBOffset, kvElems),
				kvqF(bufs, op.AuxOffset, 0), kvqF(bufs, op.OutOffset, 0), bufs.State,
			},
			constOffsets:    []int64{pool.add(nKVHeads), pool.add(headDim), pool.add(uint32(op.ScalarParam2)), pool.add(op.Flags)},
			trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
			barrierAfter:    true,
		}}, 1, nil
	}
	totalThreads := minU32(nKVHeads*headDim, 1024)
	return []plannedCmd{{
		kernel: backend.KERNEL_KV_STORE,
		grid:   [3]uint32{1, 1, 1}, tg: [3]uint32{totalThreads, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, kvElems), actF(bufs, op.InBOffset, kvElems),
			kvF(bufs, op.AuxOffset, 0), kvF(bufs, op.OutOffset, 0), bufs.State,
		},
		constOffsets:    []int64{pool.add(nKVHeads), pool.add(headDim), pool.add(op.ScalarParam2), pool.add(op.Flags)},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
		barrierAfter:    true,
	}}, 1, nil
}

// flashDecodeMaxHeadDim is the widest head the split-KV flash decode kernels (partial, merge and their quantized,
// sink, relative-bias and QSA twins) take: each of the 32 lanes holds at most four float4 slots of a row, so wider dims
// would be dropped from scores and output without an error.
const flashDecodeMaxHeadDim = 512

// compileFlashAttention lowers the OP_FLASH_ATTENTION micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileFlashAttention(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	nHeads := intconv.Wrap[uint32](op.DimN)
	nKVHeads := intconv.Wrap[uint32](op.DimM)
	headDim := intconv.Wrap[uint32](op.DimK)
	qElems := intconv.Wrap[int32](nHeads * headDim)
	windowSize := op.Flags & 0xFFFFF
	ring := op.Pad[1]
	scratchFloats := intconv.Wrap[int32](nHeads * flashMaxSplits * (headDim + 2))
	flashGroups := intconv.To[uint32](driver.CoreCount())
	if flashGroups == 0 {
		flashGroups = 16
	}
	grid := [3]uint32{flashGroups, 1, 1}
	tg := [3]uint32{256, 1, 1}
	switch {
	case op.Flags&program.FLASH_BATCHED_DECODE_BIT != 0:
		// A quantized KV pool swaps the K/V buffers and the two kernels that read
		// them (the merge kernel only sees partial results, so it is shared).
		kBuf, vBuf := kvF(bufs, op.AuxOffset, 0), kvF(bufs, op.InBOffset, 0)
		tiledKernel := backend.FlashPrefillWMMAKernel(int(headDim))
		partialKernel := backend.KERNEL_FLASH_DECODE_PARTIAL
		if bufs.KVQuant != nil {
			kBuf, vBuf = kvqF(bufs, op.AuxOffset, 0), kvqF(bufs, op.InBOffset, 0)
			tiledKernel = backend.FlashPrefillWMMAQuantKernel(int(headDim), bufs.KVQuantFmt)
			partialKernel = backend.FlashDecodePartialQuantKernel(bufs.KVQuantFmt)
		}
		if bufs.State == nil {
			return nil, 0, fmt.Errorf("CompileProgram: batched OP_FLASH_ATTENTION at index %d needs bufs.State", i)
		}
		if headDim == 0 || headDim%4 != 0 || headDim > flashDecodeMaxHeadDim {
			return nil, 0, fmt.Errorf("CompileProgram: batched OP_FLASH_ATTENTION at index %d needs a head dim that is a multiple of 4 up to %d, got %d", i, flashDecodeMaxHeadDim, headDim)
		}
		batchN := op.Pad[0]
		if batchN < 1 {
			batchN = 1
		}
		bScratch := int32(batchN) * scratchFloats
		bQElems := int32(batchN) * qElems
		if op.Flags&program.FLASH_QSA_BIT != 0 {
			return compileFlashQSA(op, i, bufs, pool, tg, kBuf, vBuf, batchN, nHeads, nKVHeads, headDim, bScratch, bQElems)
		}
		if op.Flags&program.FLASH_REL_BIAS_BIT != 0 {
			return compileFlashRelBias(op, i, bufs, pool, relBiasGrid(grid, tg, batchN, nHeads), tg, kBuf, vBuf, batchN, nHeads, nKVHeads, headDim, windowSize, ring, bScratch, bQElems)
		}
		grid = flashDecodeGrid(tg, batchN, nHeads)
		sink := op.Flags&program.FLASH_SINK_BIT != 0
		var sinkBuf backend.DevicePtr
		if sink {
			sinkBuf = wByte(bufs, uint64(op.Pad[2])|uint64(op.Pad[3])<<32, nHeads*4)
		}
		tiled := flashTiledPath(driver, bufs, batchN, headDim, sink)
		if op.Flags&program.FLASH_SPLIT_MERGE_BIT != 0 {
			if tiled {
				return nil, 1, nil
			}
			if sink {
				return []plannedCmd{{
					kernel: backend.KERNEL_FLASH_DECODE_MERGE_SINK, grid: grid, tg: tg,
					bufArgs: []backend.DevicePtr{
						actF(bufs, op.IndexOffset, bScratch), actF(bufs, op.OutOffset, bQElems), bufs.State, sinkBuf,
					},
					constOffsets: []int64{pool.add(batchN), pool.add(nHeads), pool.add(headDim), pool.add(windowSize)},
					barrierAfter: true,
				}}, 1, nil
			}
			return []plannedCmd{{
				kernel: backend.KERNEL_FLASH_DECODE_MERGE, grid: grid, tg: tg,
				bufArgs: []backend.DevicePtr{
					actF(bufs, op.IndexOffset, bScratch), actF(bufs, op.OutOffset, bQElems), bufs.State,
				},
				constOffsets: []int64{pool.add(batchN), pool.add(nHeads), pool.add(headDim), pool.add(windowSize)},
				barrierAfter: true,
			}}, 1, nil
		}
		var prefill []plannedCmd
		if tiled {
			mi := i + 1
			if mi >= len(ops) || ops[mi].Flags&program.FLASH_SPLIT_MERGE_BIT == 0 || ops[mi].Flags&program.FLASH_BATCHED_DECODE_BIT == 0 {
				return nil, 0, fmt.Errorf("CompileProgram: batched OP_FLASH_ATTENTION partial at index %d is not followed by its merge op", i)
			}
			tiledBufs := []backend.DevicePtr{
				actF(bufs, op.InAOffset, bQElems), kBuf, vBuf,
				actF(bufs, ops[mi].OutOffset, bQElems), bufs.State,
			}
			if sink {
				tiledKernel = backend.FlashPrefillWMMASinkKernel(int(headDim), bufs.KVQuantFmt)
				tiledBufs = append(tiledBufs, sinkBuf)
			}
			prefill = []plannedCmd{{
				kernel: tiledKernel,
				grid:   [3]uint32{(batchN + 15) / 16, nHeads, 1}, tg: [3]uint32{32, 1, 1},
				bufArgs: tiledBufs,
				constOffsets: []int64{
					pool.add(batchN), pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim),
					pool.add(windowSize), pool.add(op.ScalarParam1), pool.add(op.ScalarParam2), pool.add(ring),
					pool.add(intconv.To[uint32](bufs.RowsPerSeq)),
				},
				trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
				barrierAfter:    true,
			}}
			return prefill, 1, nil
		}
		return append(prefill, plannedCmd{
			kernel: partialKernel, grid: grid, tg: tg,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, bQElems), kBuf, vBuf,
				actF(bufs, op.IndexOffset, bScratch), bufs.State,
			},
			constOffsets: []int64{
				pool.add(batchN), pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim),
				pool.add(windowSize), pool.add(op.ScalarParam1), pool.add(op.ScalarParam2), pool.add(ring),
			},
			trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
			barrierAfter:    true,
		}), 1, nil

	default:
		return nil, 0, fmt.Errorf("CompileProgram: OP_FLASH_ATTENTION at index %d is not a batched decode op; only the batched split-KV path is supported", i)
	}
}

// flashTiledPath reports whether a batched flash attention of batchN rows is compiled to the tiled WMMA prefill
// kernel (which writes the final output in the partial op and leaves the merge op empty).
func flashTiledPath(driver backend.GPUDriver, bufs PlannedBuffers, batchN, headDim uint32, sink bool) bool {
	if h, ok := driver.(interface{ FlashPrefillWMMA() bool }); ok && h.FlashPrefillWMMA() && bufs.RowsPerSeq >= 16 && bufs.RowsPerSeq%16 == 0 &&
		batchN%intconv.To[uint32](bufs.RowsPerSeq) == 0 && headDim%16 == 0 && headDim <= 512 &&
		(!sink || backend.SinkPrefillSupported(int(headDim))) {
		return true
	}
	return false
}

// flashMaxSplits is the most key-range splits one (row, head) gets in the split-KV decode attention (MG_FA_MAX_SPLITS);
// the partials scratch holds that many records per (row, head).
const flashMaxSplits = 16

// flashDecodeGrid sizes the split-KV decode attention by its work: enough simdgroups for every (row, head) to take
// its full split count. Every (row, head) has flashMaxSplits split items whose key ranges follow the row's own span
// (mg_fd_row_chunk), and a simdgroup walks its items one after another, so a grid of one threadgroup per core left a
// 32-row block-diffusion pass of Qwen3-0.6B (512 row-heads) to walk many splits a simdgroup. Simdgroups past the work
// exit at once.
func flashDecodeGrid(tg [3]uint32, batchN, nHeads uint32) [3]uint32 {
	perTG := max(tg[0]/32, 1)
	items := max(batchN, 1) * max(nHeads, 1) * flashMaxSplits
	return [3]uint32{(items + perTG - 1) / perTG, 1, 1}
}

// relBiasGrid sizes the relative-bias attention dispatch by the work it has, not
// by the device's core count.
//
// That path has no tiled prefill kernel (see compileFlashRelBias): one simdgroup
// takes one (row, head, split) item and walks its whole key range. A grid of
// CoreCount threadgroups suits decode, where one row's items barely fill the
// device -- but it hands a whole prefill tile to those same ~128 simdgroups, so a
// 1088-row tile's 26112 items queue up ~204 deep per simdgroup. A simdgroup per
// item instead, which on Inkling 2 Mini's attention shape (24 heads over 8 KV
// heads, head dim 128, 16-wide relative vector, extent 1024) measured 2.8x faster
// on the dispatch, interleaved against the old grid and stable to under 1%:
//
//	rows=128  pos=0     1.80 ms -> 0.89 ms      rows=512  pos=0     18.2 ms -> 7.5 ms
//	rows=128  pos=1536  35.7 ms -> 13.1 ms      rows=512  pos=1536   160 ms -> 57 ms
//	rows=1088 pos=0     92.3 ms -> 33.4 ms      rows=1088 pos=1536   406 ms -> 144 ms
//
// Note what those numbers also say: even the worst of them is well inside Metal's
// GPU watchdog, so this dispatch is NOT the one that faults a wide prefill tile
// (that is moe_down_q4_1_kernel -- see platform/metal/icbSubmitBound.go). This is
// a throughput fix, not a hang fix.
//
// Decode keeps the core-count grid, since its own item count is far below it. The
// grid does not change a row's result: each row splits its keys on its own span
// (mg_fd_row_chunk) whatever the grid.
func relBiasGrid(grid, tg [3]uint32, batchN, nHeads uint32) [3]uint32 {
	perTG := tg[0] / 32
	if perTG < 1 {
		perTG = 1
	}
	heads := nHeads
	if heads < 1 {
		heads = 1
	}
	items := batchN * heads
	if want := (items + perTG - 1) / perTG; want > grid[0] {
		grid[0] = want
	}
	return grid
}

// compileFlashRelBias lowers a batched OP_FLASH_ATTENTION carrying program.FLASH_REL_BIAS_BIT (Inkling 2): the
// relative-bias partial kernel for the pool's KV format, then the per-row sink merge. No tiled prefill variant
// exists, so prefill tiles take the same two kernels.
func compileFlashRelBias(op program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, grid, tg [3]uint32, kBuf, vBuf backend.DevicePtr,
	batchN, nHeads, nKVHeads, headDim, windowSize, ring uint32, bScratch, bQElems int32) ([]plannedCmd, int, error) {
	nRel, extent := uint32(op.ScalarParam3), uint32(op.ScalarParam4)
	if nRel < 1 || nRel > 32 || extent < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: relative-bias OP_FLASH_ATTENTION at index %d has width %d / extent %d", i, nRel, extent)
	}
	rowHeads := intconv.Wrap[int32](batchN * nHeads)
	if op.Flags&program.FLASH_SPLIT_MERGE_BIT != 0 {
		return []plannedCmd{{
			kernel: backend.KERNEL_FLASH_DECODE_MERGE_RSINK, grid: grid, tg: tg,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.IndexOffset, bScratch), actF(bufs, op.OutOffset, bQElems), bufs.State,
				actF(bufs, program.Join64(op.Pad[6], op.Pad[7]), rowHeads),
			},
			constOffsets: []int64{pool.add(batchN), pool.add(nHeads), pool.add(headDim), pool.add(windowSize)},
			barrierAfter: true,
		}}, 1, nil
	}
	return []plannedCmd{{
		kernel: backend.FlashDecodePartialRelBKernel(bufs.KVQuantFmt), grid: grid, tg: tg,
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, bQElems), kBuf, vBuf, actF(bufs, op.IndexOffset, bScratch), bufs.State,
			actF(bufs, program.Join64(op.Pad[4], op.Pad[5]), rowHeads*int32(nRel)),
			wByte(bufs, program.Join64(op.Pad[2], op.Pad[3]), extent*nRel*4),
		},
		constOffsets: []int64{
			pool.add(batchN), pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim),
			pool.add(windowSize), pool.add(op.ScalarParam1), pool.add(float32(0)), pool.add(ring),
			pool.add(nRel), pool.add(extent),
		},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
		barrierAfter:    true,
	}}, 1, nil
}
