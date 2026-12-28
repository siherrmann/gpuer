package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// QSA_SCORE_MAX_GROUPS caps the threadgroups of a QSA score dispatch: one simdgroup scores one (row, group) pair and
// walks the rest grid-strided, so a long prefill tile (hundreds of rows times tens of thousands of groups) does not
// ask for millions of threadgroups.
const QSA_SCORE_MAX_GROUPS = 4096

// QSA_SELECT_THREADS is the threadgroup width of qsa_select_kernel, one threadgroup per row.
const QSA_SELECT_THREADS = 256

// kvPlane views the KV pool at a float offset in the pool's own format: fp32 floats or quantized blocks.
func kvPlane(bufs PlannedBuffers, floatOffset uint64) backend.DevicePtr {
	if bufs.KVQuant != nil {
		return kvqF(bufs, floatOffset, 0)
	}
	return kvF(bufs, floatOffset, 0)
}

// compileQSAGroupKey lowers the OP_QSA_GROUP_KEY micro-op at i to one qsa_group_key kernel dispatch (one simdgroup
// per row) for the pool's KV format and reports how many micro-ops it consumed.
func compileQSAGroupKey(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if bufs.State == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_QSA_GROUP_KEY at index %d needs bufs.State", i)
	}
	rows, groupSize, headDim := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	pairsH, pairsW, axisRows := op.Pad[2], op.Pad[3], op.Pad[4]
	if axisRows > 0 && bufs.MRoPEBlockPositions == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_QSA_GROUP_KEY at index %d rotates by three-axis positions and needs bufs.MRoPEBlockPositions", i)
	}
	return []plannedCmd{{
		kernel: backend.QSAGroupKeyKernel(bufs.KVQuantFmt),
		grid:   [3]uint32{rows, 1, 1}, tg: [3]uint32{32, 1, 1},
		bufArgs: []backend.DevicePtr{
			kvPlane(bufs, op.InAOffset), kvPlane(bufs, op.OutOffset), wByte(bufs, op.InBOffset, headDim*4), bufs.State,
		},
		constOffsets: []int64{
			pool.add(rows), pool.add(headDim), pool.add(groupSize), pool.add(op.Pad[1]),
			pool.add(op.ScalarParam2), pool.add(op.ScalarParam1), pool.add(op.Flags & 0xFF),
			pool.add(axisRows), pool.add(pairsH), pool.add(pairsW),
		},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos, bufs.MRoPEBlockPositions},
		barrierAfter:    true,
	}}, 1, nil
}

// compileQSAScore lowers the OP_QSA_SCORE micro-op at i to one qsa_score kernel dispatch for the pool's KV format
// and reports how many micro-ops it consumed.
func compileQSAScore(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if bufs.State == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_QSA_SCORE at index %d needs bufs.State", i)
	}
	rows, heads, headDim := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	groupSize, stride := op.Pad[1], op.Pad[2]
	tg := [3]uint32{256, 1, 1}
	items := rows * stride
	grid := [3]uint32{min((items+tg[0]/32-1)/(tg[0]/32), QSA_SCORE_MAX_GROUPS), 1, 1}
	return []plannedCmd{{
		kernel: backend.QSAScoreKernel(bufs.KVQuantFmt),
		grid:   grid, tg: tg,
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.Wrap[int32](rows*heads*headDim)), kvPlane(bufs, op.AuxOffset),
			actF(bufs, op.OutOffset, intconv.Wrap[int32](rows*stride)), bufs.State,
		},
		constOffsets: []int64{
			pool.add(rows), pool.add(heads), pool.add(headDim), pool.add(groupSize), pool.add(stride), pool.add(op.ScalarParam1),
		},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
		barrierAfter:    true,
	}}, 1, nil
}

// compileQSASelect lowers the OP_QSA_SELECT micro-op at i to one qsa_select_kernel dispatch (one threadgroup per
// row) and reports how many micro-ops it consumed.
func compileQSASelect(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if bufs.State == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_QSA_SELECT at index %d needs bufs.State", i)
	}
	rows := intconv.Wrap[uint32](op.DimM)
	groupSize, stride, budget := op.Pad[1], op.Pad[2], op.Pad[3]
	return []plannedCmd{{
		kernel: backend.KERNEL_QSA_SELECT,
		grid:   [3]uint32{rows, 1, 1}, tg: [3]uint32{QSA_SELECT_THREADS, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.Wrap[int32](rows*stride)), actF(bufs, op.OutOffset, intconv.Wrap[int32](2*rows)), bufs.State,
		},
		constOffsets:    []int64{pool.add(rows), pool.add(groupSize), pool.add(stride), pool.add(budget)},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
		barrierAfter:    true,
	}}, 1, nil
}

// compileFlashQSA lowers a batched OP_FLASH_ATTENTION carrying program.FLASH_QSA_BIT (Qwen4): the QSA-restricted
// partial kernel for the pool's KV format, then the plain merge. No tiled prefill variant exists, so prefill tiles
// take the same two kernels.
func compileFlashQSA(op program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, tg [3]uint32, kBuf, vBuf backend.DevicePtr,
	batchN, nHeads, nKVHeads, headDim uint32, bScratch, bQElems int32) ([]plannedCmd, int, error) {
	stride, groupSize := uint32(op.ScalarParam3), uint32(op.ScalarParam4)
	if stride < 1 || groupSize < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: QSA OP_FLASH_ATTENTION at index %d has group stride %d / size %d", i, stride, groupSize)
	}
	grid := flashDecodeGrid(tg, batchN, nHeads)
	if op.Flags&program.FLASH_SPLIT_MERGE_BIT != 0 {
		return []plannedCmd{{
			kernel: backend.KERNEL_FLASH_DECODE_MERGE, grid: grid, tg: tg,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.IndexOffset, bScratch), actF(bufs, op.OutOffset, bQElems), bufs.State,
			},
			constOffsets: []int64{pool.add(batchN), pool.add(nHeads), pool.add(headDim), pool.add(uint32(0))},
			barrierAfter: true,
		}}, 1, nil
	}
	return []plannedCmd{{
		kernel: backend.FlashDecodePartialQSAKernel(bufs.KVQuantFmt), grid: grid, tg: tg,
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, bQElems), kBuf, vBuf, actF(bufs, op.IndexOffset, bScratch), bufs.State,
			actF(bufs, program.Join64(op.Pad[4], op.Pad[5]), intconv.Wrap[int32](batchN*stride)),
			actF(bufs, program.Join64(op.Pad[6], op.Pad[7]), intconv.Wrap[int32](2*batchN)),
		},
		constOffsets: []int64{
			pool.add(batchN), pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim),
			pool.add(uint32(0)), pool.add(op.ScalarParam1), pool.add(float32(0)), pool.add(uint32(0)),
			pool.add(stride), pool.add(groupSize),
		},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
		barrierAfter:    true,
	}}, 1, nil
}
