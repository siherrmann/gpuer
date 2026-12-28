package program

import (
	"fmt"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Ops of Qwen4's QSA indexer (model_type qwen4_moe). Each full-attention layer has an index layer next to it in the
// KV pool: one head of IndexHeadDim floats per position. Its K plane holds the raw index key of every position (an
// ordinary KV store), its V plane, at the slot of the last position of every complete compression group of
// groupSize positions, that group's key: the mean of the group's raw keys, RMS-normalised and rotated at the group's
// first position (OP_QSA_GROUP_KEY). A query scores every complete group (OP_QSA_SCORE), keeps the budget best
// (OP_QSA_SELECT) and attends to their positions plus the positions after the last complete group (the attention op
// with FLASH_QSA_BIT). A row with no more complete groups than the budget keeps them all, which is exact causal
// attention.
const (
	// OP_QSA_GROUP_KEY: for every row whose position p ends a group (p % DimN == DimN-1), the key of group p/DimN.
	// InAOffset = the index layer's K plane (float offset in the KV pool), OutOffset = its V plane, InBOffset = the
	// gain (weights pool byte offset, fp32 [DimK]; (1 + gain) for normType 0, else gain, in Flags), DimM = rows, DimN =
	// groupSize, DimK = head dim, ScalarParam1 = eps, ScalarParam2 = rope theta, Pad[1] = rotary dims (RO_PE_LEADING),
	// Pad[2..4] = the axes of RoPEConfig.axisPad: when they are set the rotation is by the T, H and W position of the
	// group's first token, read per row from PlannedBuffers.MRoPEBlockPositions, else by the group's first slot.
	OP_QSA_GROUP_KEY VMOpCode = 81
	// OP_QSA_SCORE: scores[r][g] = ScalarParam1 * sum_h relu(<q[r][h], key_g>) for every complete group g of row r.
	// InAOffset = q (act, [DimM, DimN, DimK]), AuxOffset = the index layer's V plane (KV pool), OutOffset = scores
	// (act, [DimM, Pad[2]]), DimM = rows, DimN = query heads, DimK = head dim, Pad[1] = groupSize, Pad[2] = groups per
	// row of scores.
	OP_QSA_SCORE VMOpCode = 82
	// OP_QSA_SELECT: sel[r] = the threshold of row r's Pad[3] best complete groups (qsa_select_kernel). InAOffset =
	// scores (act), OutOffset = sel (act, [DimM, 2] u32), DimM = rows, Pad[1] = groupSize, Pad[2] = groups per row of
	// scores, Pad[3] = budget in groups.
	OP_QSA_SELECT VMOpCode = 83
)

// FLASH_QSA_BIT marks a batched flash attention restricted to the keys the QSA indexer selected: Pad[4..5] the
// scores, Pad[6..7] the selection (activation float offsets), ScalarParam3 the groups per row of scores,
// ScalarParam4 the group size.
const FLASH_QSA_BIT = uint32(1) << 26

// QSAGroupKey appends OP_QSA_GROUP_KEY over rows rows. rope gives the rotation of a key: its Mode must be RO_PE_LEADING
// (RotaryDim 0 = the whole head, ThetaBase 0 = 10000), with AxisPairs set it needs PlannedBuffers.MRoPEBlockPositions,
// AxisRows entries per axis. The other fields of rope do not apply.
func (b *ProgramBuilder) QSAGroupKey(rawKeyOffset, groupKeyOffset, gainOffset uint64, rows, groupSize, headDim int, eps float32, normType uint32, rope RoPEConfig) *ProgramBuilder {
	rotaryDim, theta := rope.RotaryDim, rope.ThetaBase
	if rotaryDim == 0 {
		rotaryDim = headDim
	}
	if theta <= 0 {
		theta = 10000.0
	}
	if groupSize < 1 || headDim%32 != 0 || headDim > 256 || rotaryDim < 0 || rotaryDim > headDim || rope.Mode != RO_PE_LEADING {
		b.setErr(fmt.Errorf("QSAGroupKey: unsupported group size %d / head dim %d / rotary dims %d / rope mode %d", groupSize, headDim, rotaryDim, rope.Mode))
		return b
	}
	axes, err := rope.axisPad(rotaryDim)
	if err == nil && axes[2] != 0 && int(axes[2]) < rows {
		err = fmt.Errorf("three-axis positions of %d rows for %d rows", axes[2], rows)
	}
	if err != nil {
		b.setErr(fmt.Errorf("QSAGroupKey: %w", err))
		return b
	}
	op := VMMicroOp{
		OpCode:       uint32(OP_QSA_GROUP_KEY),
		InAOffset:    rawKeyOffset,
		InBOffset:    gainOffset,
		OutOffset:    groupKeyOffset,
		DimM:         intconv.To[int32](max(rows, 1)),
		DimN:         intconv.To[int32](groupSize),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: eps,
		ScalarParam2: theta,
		Flags:        normType,
	}
	op.Pad[1], op.Pad[2], op.Pad[3], op.Pad[4] = uint32(rotaryDim), axes[0], axes[1], axes[2]
	b.bytecode = append(b.bytecode, op)
	return b
}

// QSAScore appends OP_QSA_SCORE over rows rows of heads query heads.
func (b *ProgramBuilder) QSAScore(qOffset, groupKeyOffset, scoresOffset uint64, rows, heads, headDim, groupSize, groupStride int, scale float32) *ProgramBuilder {
	if groupSize < 1 || groupStride < 1 || headDim%4 != 0 {
		b.setErr(fmt.Errorf("QSAScore: unsupported group size %d / stride %d / head dim %d", groupSize, groupStride, headDim))
		return b
	}
	op := VMMicroOp{
		OpCode:       uint32(OP_QSA_SCORE),
		InAOffset:    qOffset,
		AuxOffset:    groupKeyOffset,
		OutOffset:    scoresOffset,
		DimM:         intconv.To[int32](max(rows, 1)),
		DimN:         intconv.To[int32](max(heads, 1)),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: scale,
	}
	op.Pad[1], op.Pad[2] = intconv.To[uint32](groupSize), intconv.To[uint32](groupStride)
	b.bytecode = append(b.bytecode, op)
	return b
}

// QSASelect appends OP_QSA_SELECT over rows rows keeping budget groups each.
func (b *ProgramBuilder) QSASelect(scoresOffset, selOffset uint64, rows, groupSize, groupStride, budget int) *ProgramBuilder {
	if groupSize < 1 || groupStride < 1 || budget < 1 {
		b.setErr(fmt.Errorf("QSASelect: unsupported group size %d / stride %d / budget %d", groupSize, groupStride, budget))
		return b
	}
	op := VMMicroOp{
		OpCode:    uint32(OP_QSA_SELECT),
		InAOffset: scoresOffset,
		OutOffset: selOffset,
		DimM:      intconv.To[int32](max(rows, 1)),
	}
	op.Pad[1], op.Pad[2], op.Pad[3] = intconv.To[uint32](groupSize), intconv.To[uint32](groupStride), intconv.To[uint32](budget)
	b.bytecode = append(b.bytecode, op)
	return b
}

// FlashAttentionQSA is FlashAttentionBatchedDecodeSplit restricted to the keys the QSA indexer selected
// (FLASH_QSA_BIT): scoresOffset and selOffset are float offsets in the activation pool.
func (b *ProgramBuilder) FlashAttentionQSA(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset uint64, batch, nHeads, nKVHeads, headDim int, scale float32,
	scoresOffset, selOffset uint64, groupStride, groupSize int) *ProgramBuilder {
	if groupSize < 1 || groupStride < 1 {
		b.setErr(fmt.Errorf("FlashAttentionQSA: unsupported group size %d / stride %d", groupSize, groupStride))
		return b
	}
	n := len(b.bytecode)
	b.FlashAttentionBatchedDecodeSplit(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset, batch, nHeads, nKVHeads, headDim, scale, 0, 0)
	for i := n; i < len(b.bytecode); i++ {
		op := &b.bytecode[i]
		op.Flags |= FLASH_QSA_BIT
		op.Pad[4], op.Pad[5] = lo32(scoresOffset), hi32(scoresOffset)
		op.Pad[6], op.Pad[7] = lo32(selOffset), hi32(selOffset)
		op.ScalarParam3 = float32(groupStride)
		op.ScalarParam4 = float32(groupSize)
	}
	return b
}
