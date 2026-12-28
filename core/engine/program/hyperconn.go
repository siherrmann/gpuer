package program

import "github.com/siherrmann/gpuer/core/intconv"

// Ops of the hyper-connection family (Qwen4, model_type qwen4_moe). The residual stream of a row is hc streams of H
// floats. Before a block, the streams are normalised group by group (OP_RMS_NORM_GROUPED), a low-rank projection of
// them gives a per-element mixing logit, and OP_HC_MIX folds the streams into the block input; after the block,
// OP_SIGMOID_GATED_ADD adds its output back into every stream with a per-stream sigmoid gate. OP_PLE_NGRAM_GATE is
// the per-stream gate of Qwen4's hashed n-gram per-layer embedding; the same gated add also gates the shared expert.
const (
	// OP_RMS_NORM_GROUPED: RMSNorm of every DimM-float group of every row, group g of a row scaled by the gain
	// (InBOffset, weights pool byte offset, fp32 [DimN*DimM]): (1 + gamma) for normType 0, else gamma (Flags).
	// InAOffset = in, OutOffset = out (may alias in), DimM = group length, DimN = groups per row, DimK = rows,
	// ScalarParam1 = eps.
	OP_RMS_NORM_GROUPED VMOpCode = 77
	// OP_HC_MIX: out[r][c] = (1/DimN) * sum_s sigmoid(mix[r][s][c]) * normed[r][s][c]. InAOffset = normed,
	// InBOffset = mix (act), OutOffset = out, DimM = rows, DimN = streams, DimK = H.
	OP_HC_MIX VMOpCode = 78
	// OP_SIGMOID_GATED_ADD: acc[r][s][c] += y[r][c] * ScalarParam1 * sigmoid(logit[r][s]). InAOffset = y,
	// InBOffset = logit (act), OutOffset = acc, DimM = rows, DimN = streams, DimK = H.
	OP_SIGMOID_GATED_ADD VMOpCode = 79
	// OP_PLE_NGRAM_GATE: per (row, stream) d = key[r][s] . query[r][s] / sqrt(DimK), out[r][s] = sigmoid(sign(d) *
	// sqrt(max(|d|, 1e-6))) * value[r]. InAOffset = key, InBOffset = query, AuxOffset = value, OutOffset = out (all
	// act), DimM = rows, DimN = streams, DimK = H.
	OP_PLE_NGRAM_GATE VMOpCode = 80
)

// RMSNormGrouped appends OP_RMS_NORM_GROUPED: RMSNorm of each of the groups dim-float groups of each of rows rows,
// group g scaled by the gain at weight byte offset weightOffset + g*dim*4.
func (b *ProgramBuilder) RMSNormGrouped(inOffset, weightOffset, outOffset uint64, rows, groups, dim int, eps float32, normType uint32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_RMS_NORM_GROUPED),
		InAOffset:    inOffset,
		InBOffset:    weightOffset,
		OutOffset:    outOffset,
		DimM:         intconv.To[int32](dim),
		DimN:         intconv.To[int32](max(groups, 1)),
		DimK:         intconv.To[int32](max(rows, 1)),
		ScalarParam1: eps,
		Flags:        normType,
	})
	return b
}

// HCMix appends OP_HC_MIX: folds the streams streams of each row into one block input, weighted by sigmoid(mix).
func (b *ProgramBuilder) HCMix(normedOffset, mixOffset, outOffset uint64, rows, streams, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_HC_MIX),
		InAOffset: normedOffset,
		InBOffset: mixOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](max(rows, 1)),
		DimN:      intconv.To[int32](max(streams, 1)),
		DimK:      intconv.To[int32](dim),
	})
	return b
}

// SigmoidGatedAdd appends OP_SIGMOID_GATED_ADD: adds y to every stream of acc, stream s of row r scaled by
// scale * sigmoid(logit[r][s]).
func (b *ProgramBuilder) SigmoidGatedAdd(yOffset, logitOffset, accOffset uint64, rows, streams, dim int, scale float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:       uint32(OP_SIGMOID_GATED_ADD),
		InAOffset:    yOffset,
		InBOffset:    logitOffset,
		OutOffset:    accOffset,
		DimM:         intconv.To[int32](max(rows, 1)),
		DimN:         intconv.To[int32](max(streams, 1)),
		DimK:         intconv.To[int32](dim),
		ScalarParam1: scale,
	})
	return b
}

// PLENgramGate appends OP_PLE_NGRAM_GATE: the n-gram value of each row, gated per stream by its key-query match.
func (b *ProgramBuilder) PLENgramGate(keyOffset, queryOffset, valueOffset, outOffset uint64, rows, streams, dim int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode:    uint32(OP_PLE_NGRAM_GATE),
		InAOffset: keyOffset,
		InBOffset: queryOffset,
		AuxOffset: valueOffset,
		OutOffset: outOffset,
		DimM:      intconv.To[int32](max(rows, 1)),
		DimN:      intconv.To[int32](max(streams, 1)),
		DimK:      intconv.To[int32](dim),
	})
	return b
}
