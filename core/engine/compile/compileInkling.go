package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileInkling.go: CompileProgram's Inkling 2 opcodes -- program.OP_INKLING_DEPTH_MIX, program.OP_INKLING_ROW_CLIP,
// program.OP_INKLING_SHORT_CONV, program.OP_INKLING_LOOP_PREP, program.OP_INKLING_LOOP_MIX. See
// core/engine/program/inkling.go for the field contract.

// compileInklingDepthMix lowers OP_INKLING_DEPTH_MIX to one threadgroup per row.
func compileInklingDepthMix(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows, hidden, nBank, nQuery := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK), op.Flags
	bankStride, outStride := program.Join64(op.Pad[0], op.Pad[1]), program.Join64(op.Pad[2], op.Pad[3])
	if nQuery < 1 || nQuery > 4 || nBank > 7 || rows < 1 || hidden < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_DEPTH_MIX at index %d has unsupported geometry (rows=%d hidden=%d bank=%d queries=%d)", i, rows, hidden, nBank, nQuery)
	}
	if bankStride > 0xFFFFFFFF || outStride > 0xFFFFFFFF {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_DEPTH_MIX at index %d: strides exceed 32 bits", i)
	}
	rowElems := intconv.Wrap[int32](rows * hidden)
	bank := actF(bufs, op.AuxOffset, rowElems)
	if nBank > 0 {
		bank = actF(bufs, op.InAOffset, intconv.To[int32](uint64(nBank-1)*bankStride)+rowElems)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_INKLING_DEPTH_MIX,
		grid:   [3]uint32{rows, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			bank, actF(bufs, op.AuxOffset, rowElems), wByte(bufs, op.InBOffset, nQuery*hidden*4),
			actF(bufs, op.OutOffset, intconv.To[int32](uint64(nQuery-1)*outStride)+rowElems),
		},
		constOffsets: []int64{
			pool.add(rows), pool.add(hidden), pool.add(nBank), pool.add(nQuery), pool.add(uint32(bankStride)), pool.add(uint32(outStride)), pool.add(op.ScalarParam1),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileInklingRowClip lowers OP_INKLING_ROW_CLIP to one 32-lane group per row.
func compileInklingRowClip(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows, width, heads, flags := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK), op.Flags
	if heads < 1 {
		heads = 1
	}
	if rows < 1 || width < 1 || width > 512 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_ROW_CLIP at index %d has unsupported geometry (rows=%d width=%d)", i, rows, width)
	}
	if flags&program.INKLING_CLIP_TAU != 0 && bufs.SeqPos == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_ROW_CLIP at index %d scales by position but PlannedBuffers.SeqPos is nil", i)
	}
	elems := intconv.Wrap[int32](rows * width)
	in := actF(bufs, op.InAOffset, elems)
	scale := in
	if flags&program.INKLING_CLIP_SCALE != 0 {
		scale = wByte(bufs, op.InBOffset, heads*width*4)
	}
	seqPos := bufs.SeqPos
	if seqPos == nil {
		seqPos = in
	}
	const rowsPerTG = 8
	return []plannedCmd{{
		kernel: backend.KERNEL_INKLING_ROW_CLIP,
		grid:   [3]uint32{(rows + rowsPerTG - 1) / rowsPerTG, 1, 1}, tg: [3]uint32{rowsPerTG * 32, 1, 1},
		bufArgs: []backend.DevicePtr{in, actF(bufs, op.OutOffset, elems), scale},
		constOffsets: []int64{
			pool.add(rows), pool.add(width), pool.add(heads), pool.add(flags), pool.add(op.ScalarParam1), pool.add(op.ScalarParam2), pool.add(op.ScalarParam3),
		},
		trailingBufArgs: []backend.DevicePtr{seqPos},
		barrierAfter:    true,
	}}, 1, nil
}

// compileInklingShortConv lowers OP_INKLING_SHORT_CONV to the convolution kernel followed by the history update
// (inkling_conv_history_kernel, which carries the last K-1 real inputs of every channel).
func compileInklingShortConv(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	numRows, channels, kernel := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	rowsPerSeq := uint32(op.ScalarParam1)
	if rowsPerSeq == 0 {
		rowsPerSeq = 1
	}
	heads := uint32(0)
	if op.Flags&program.INKLING_CONV_DYNAMIC != 0 {
		heads = op.Pad[0]
	}
	if kernel < 2 || kernel > 8 || numRows < 1 || channels < 1 || (heads > 0 && channels%heads != 0) {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_SHORT_CONV at index %d has unsupported geometry (rows=%d channels=%d kernel=%d heads=%d)", i, numRows, channels, kernel, heads)
	}
	histPool, poolName := bufs.DeltaNetConvHistory, "DeltaNetConvHistory"
	if op.Flags&program.INKLING_CONV_STATE_POOL != 0 {
		histPool, poolName = bufs.DeltaNetState, "DeltaNetState"
	}
	if histPool == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_SHORT_CONV at index %d needs PlannedBuffers.%s", i, poolName)
	}
	if bufs.SeqPos == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_SHORT_CONV at index %d needs PlannedBuffers.SeqPos", i)
	}
	totalElems := int64(numRows) * int64(channels)
	batchB := numRows / rowsPerSeq
	if batchB < 1 {
		batchB = 1
	}
	historyBuf := deltaHistF(histPool, op.AuxOffset, int64(batchB)*int64(channels)*int64(kernel-1))
	x := actF(bufs, op.InAOffset, intconv.To[int32](totalElems))
	taps := x
	if heads > 0 {
		taps = actF(bufs, op.IndexOffset, intconv.Wrap[int32](numRows*heads*kernel))
	}
	const convTG = 256
	groups := (intconv.To[uint32](totalElems) + convTG - 1) / convTG
	compute := plannedCmd{
		kernel: backend.KERNEL_INKLING_SHORT_CONV,
		grid:   [3]uint32{groups, 1, 1}, tg: [3]uint32{convTG, 1, 1},
		bufArgs: []backend.DevicePtr{
			x, wByte(bufs, op.InBOffset, channels*kernel*4), historyBuf, taps, actF(bufs, op.OutOffset, intconv.To[int32](totalElems)), bufs.SeqPos,
		},
		constOffsets: []int64{
			pool.add(numRows), pool.add(channels), pool.add(kernel), pool.add(rowsPerSeq), pool.add(heads), pool.add(op.ScalarParam2),
		},
		barrierAfter: true,
	}
	updGroups := (batchB*channels + convTG - 1) / convTG
	update := plannedCmd{
		kernel: backend.KERNEL_INKLING_CONV_HISTORY,
		grid:   [3]uint32{updGroups, 1, 1}, tg: [3]uint32{convTG, 1, 1},
		bufArgs: []backend.DevicePtr{x, historyBuf, bufs.SeqPos},
		constOffsets: []int64{
			pool.add(channels), pool.add(kernel), pool.add(rowsPerSeq), pool.add(batchB),
		},
		barrierAfter: true,
	}
	return []plannedCmd{compute, update}, 1, nil
}

// compileInklingLoopPrep lowers OP_INKLING_LOOP_PREP to one threadgroup per row.
func compileInklingLoopPrep(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows, hidden := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN)
	if rows < 1 || hidden < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_LOOP_PREP at index %d has unsupported geometry (rows=%d hidden=%d)", i, rows, hidden)
	}
	elems := intconv.Wrap[int32](rows * hidden)
	return []plannedCmd{{
		kernel: backend.KERNEL_INKLING_LOOP_PREP,
		grid:   [3]uint32{rows, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, elems), actF(bufs, op.AuxOffset, elems), actF(bufs, op.OutOffset, 2*elems),
		},
		constOffsets: []int64{pool.add(rows), pool.add(hidden), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}

// compileInklingLoopMix lowers OP_INKLING_LOOP_MIX to a 1D elementwise launch.
func compileInklingLoopMix(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	n := intconv.Wrap[uint32](op.DimM)
	if n < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_INKLING_LOOP_MIX at index %d has no elements", i)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_INKLING_LOOP_MIX,
		grid:   [3]uint32{(n + 255) / 256, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.Wrap[int32](n)), actF(bufs, op.AuxOffset, intconv.Wrap[int32](n)), actF(bufs, op.InBOffset, intconv.Wrap[int32](n)),
			actF(bufs, op.IndexOffset, intconv.Wrap[int32](n)), actF(bufs, op.OutOffset, intconv.Wrap[int32](n)),
		},
		constOffsets: []int64{pool.add(n)},
		barrierAfter: true,
	}}, 1, nil
}
