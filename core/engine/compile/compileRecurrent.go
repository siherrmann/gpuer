package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileRecurrent.go: CompileProgram's Gated DeltaNet / recurrent-attention
// opcodes -- program.OpCausalConv1DSiLU, program.OpGatedDeltaRule, program.OpDeinterleaveHalves,
// program.OpDeinterleaveQKV (the Qwen3.5 "qwen35" hybrid architecture's
// linear-attention layers). See compile.go's own top-of-file comment for the
// full file map and compileNorm.go for the shared per-opcode function
// contract every compileXxx here follows.

// deltaStateF views the DeltaNet state pool at a float offset, nil when the
// program has no state pool bound.
func deltaStateF(bufs PlannedBuffers, floatOffset uint64, count int64) backend.DevicePtr {
	if bufs.DeltaNetState == nil {
		return nil
	}
	return bufs.DeltaNetState.Offset(intconv.To[int64](floatOffset)*4, count*4)
}

func deltaHistF(buf backend.DevicePtr, floatOffset uint64, count int64) backend.DevicePtr {
	if buf == nil {
		return nil
	}
	return buf.Offset(intconv.To[int64](floatOffset)*4, count*4)
}

// causalConv1DMaxKernel is the widest conv kernel causal_conv1d_update_history_kernel takes: it shifts the history
// through a private array of 15 floats (kernel size - 1) and returns without writing above it, leaving the history stale.
const causalConv1DMaxKernel = 16

// compileCausalConv1DSiLU lowers the OP_CAUSAL_CONV_1_D_SI_LU micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileCausalConv1DSiLU(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	numRows := intconv.Wrap[uint32](op.DimM)
	convDim := intconv.Wrap[uint32](op.DimN)
	convKernel := intconv.Wrap[uint32](op.DimK)
	if convKernel == 0 || convKernel > causalConv1DMaxKernel {
		return nil, 0, fmt.Errorf("CompileProgram: OP_CAUSAL_CONV_1_D_SI_LU at index %d needs a conv kernel size in (0, %d], got %d", i, causalConv1DMaxKernel, convKernel)
	}
	rowsPerSeq := uint32(op.ScalarParam1)
	if rowsPerSeq == 0 {
		rowsPerSeq = 1
	}
	totalElems := int64(numRows) * int64(convDim)
	batchB := numRows / rowsPerSeq
	historyElems := int64(batchB) * int64(convDim) * int64(convKernel-1)
	historyBuf := deltaHistF(bufs.DeltaNetConvHistory, op.AuxOffset, historyElems)

	const convTG = 256
	groups := (intconv.To[uint32](totalElems) + convTG - 1) / convTG
	if groups == 0 {
		groups = 1
	}
	compute := plannedCmd{
		kernel: backend.KERNEL_CAUSAL_CONV1D_SILU,
		grid:   [3]uint32{groups, 1, 1}, tg: [3]uint32{convTG, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](totalElems)),
			wByte(bufs, op.InBOffset, convDim*convKernel*4),
			historyBuf,
			actF(bufs, op.OutOffset, intconv.To[int32](totalElems)),
			bufs.SeqPos,
		},
		constOffsets: []int64{
			pool.add(numRows), pool.add(convDim), pool.add(convKernel), pool.add(rowsPerSeq),
		},
		barrierAfter: true,
	}
	totalBC := int64(batchB) * int64(convDim)
	updGroups := (intconv.To[uint32](totalBC) + convTG - 1) / convTG
	if updGroups == 0 {
		updGroups = 1
	}
	update := plannedCmd{
		kernel: backend.KERNEL_CAUSAL_CONV1D_UPDATE_HISTORY,
		grid:   [3]uint32{updGroups, 1, 1}, tg: [3]uint32{convTG, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](totalElems)),
			historyBuf,
		},
		constOffsets: []int64{
			pool.add(convDim), pool.add(convKernel), pool.add(rowsPerSeq), pool.add(batchB),
		},
		trailingBufArgs: []backend.DevicePtr{bufs.SeqPos},
		barrierAfter:    true,
	}
	return []plannedCmd{compute, update}, 1, nil
}

// gatedDeltaRuleMaxHeadDim is the widest head gated_delta_rule_kernel takes: its generic form stages q and k in 512
// floats of threadgroup memory each (CUDA and ROCm return without writing above it, Metal would overrun the scratch).
const gatedDeltaRuleMaxHeadDim = 512

// compileGatedDeltaRule lowers the OP_GATED_DELTA_RULE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileGatedDeltaRule(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	numVHeads := intconv.Wrap[uint32](op.DimM)
	numKHeads := intconv.Wrap[uint32](op.DimN)
	headDim := intconv.Wrap[uint32](op.DimK)
	rowsPerSeq := uint32(op.ScalarParam1)
	batchB := uint32(op.ScalarParam3)
	if batchB == 0 {
		batchB = 1
	}
	if headDim == 0 || headDim > gatedDeltaRuleMaxHeadDim {
		return nil, 0, fmt.Errorf("CompileProgram: OP_GATED_DELTA_RULE at index %d needs a head dim in (0, %d], got %d", i, gatedDeltaRuleMaxHeadDim, headDim)
	}
	numRows := batchB * rowsPerSeq

	qElems := int64(numRows) * int64(numKHeads) * int64(headDim)
	vElems := int64(numRows) * int64(numVHeads) * int64(headDim)
	scalarElems := int64(numRows) * int64(numVHeads)
	base := op.InAOffset
	qOff := base
	kOff := qOff + intconv.To[uint64](qElems)
	vOff := kOff + intconv.To[uint64](qElems)
	betaRawOff := vOff + intconv.To[uint64](vElems)
	alphaRawOff := betaRawOff + intconv.To[uint64](scalarElems)
	zOff := alphaRawOff + intconv.To[uint64](scalarElems)

	ssmAByteOff := op.InBOffset
	dtBiasByteOff := ssmAByteOff + uint64(numVHeads)*4
	normWeightByteOff := dtBiasByteOff + uint64(numVHeads)*4

	stateElems := int64(batchB) * int64(numVHeads) * int64(headDim) * int64(headDim)
	return []plannedCmd{{
		kernel: backend.KERNEL_GATED_DELTA_RULE,
		grid:   [3]uint32{batchB * numVHeads, 1, 1}, tg: [3]uint32{headDim, 1, 1},
		bufArgs: []backend.DevicePtr{
			deltaStateF(bufs, op.AuxOffset, stateElems),
			actF(bufs, qOff, intconv.To[int32](qElems)),
			actF(bufs, kOff, intconv.To[int32](qElems)),
			actF(bufs, vOff, intconv.To[int32](vElems)),
			actF(bufs, betaRawOff, intconv.To[int32](scalarElems)),
			actF(bufs, alphaRawOff, intconv.To[int32](scalarElems)),
			actF(bufs, zOff, intconv.To[int32](vElems)),
			wByte(bufs, normWeightByteOff, headDim*4),
			actF(bufs, op.OutOffset, intconv.To[int32](vElems)),
		},
		constOffsets: []int64{
			pool.add(rowsPerSeq), pool.add(numVHeads), pool.add(numKHeads), pool.add(headDim), pool.add(op.ScalarParam2), pool.add(batchB),
			pool.add(op.Flags),
		},
		trailingBufArgs: []backend.DevicePtr{
			wByte(bufs, dtBiasByteOff, numVHeads*4),
			wByte(bufs, ssmAByteOff, numVHeads*4),
			bufs.SeqPos,
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileDeinterleaveHalves lowers the OP_DEINTERLEAVE_HALVES micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileDeinterleaveHalves(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	seqLen := intconv.Wrap[uint32](op.DimM)
	numHeads := intconv.Wrap[uint32](op.DimN)
	headDim := intconv.Wrap[uint32](op.DimK)
	totalOut := int64(seqLen) * int64(numHeads) * int64(headDim)

	const dTG = 256
	groups := (intconv.To[uint32](totalOut) + dTG - 1) / dTG
	if groups == 0 {
		groups = 1
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_DEINTERLEAVE_HALVES,
		grid:   [3]uint32{groups, 1, 1}, tg: [3]uint32{dTG, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](totalOut*2)),
			actF(bufs, op.OutOffset, intconv.To[int32](totalOut)),
			actF(bufs, op.AuxOffset, intconv.To[int32](totalOut)),
		},
		constOffsets: []int64{
			pool.add(seqLen), pool.add(numHeads), pool.add(headDim),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileDeinterleaveQKV lowers the OP_DEINTERLEAVE_QKV micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileDeinterleaveQKV(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows := intconv.Wrap[uint32](op.DimM)
	keyDim := intconv.Wrap[uint32](op.DimN)
	valueDim := intconv.Wrap[uint32](op.DimK)
	convDim := 2*keyDim + valueDim
	totalIn := int64(rows) * int64(convDim)

	const dqTG = 256
	groups := (intconv.To[uint32](totalIn) + dqTG - 1) / dqTG
	if groups == 0 {
		groups = 1
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_DEINTERLEAVE_QKV,
		grid:   [3]uint32{groups, 1, 1}, tg: [3]uint32{dqTG, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](totalIn)),
			actF(bufs, op.OutOffset, intconv.To[int32](totalIn)),
		},
		constOffsets: []int64{
			pool.add(rows), pool.add(keyDim), pool.add(valueDim),
		},
		barrierAfter: true,
	}}, 1, nil
}
