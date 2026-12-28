package program

import "github.com/siherrmann/gpuer/core/intconv"

// OP_ATTN_BLOCK_MASS: the attention measurement tap (baseline/Attn-report.md). Emitted right after the attention of a layer when the graph builder asks for
// it (modelrunner/graph/blocks AttnMassBuild); it reads the layer's queries (post norm / RoPE, the same buffer the attention just consumed) and K cache and adds
// the per-segment probability mass of the question rows to PlannedBuffers.AttnMass (layout and semantics: backend/attnmass.go). It changes nothing else.
//
//	InAOffset = Q activation (float offset), AuxOffset = K cache (float offset, the cache the attention of this layer reads -- for a shared-KV layer the
//	source layer's), DimN/DimM/DimK = nHeads/nKVHeads/headDim, ScalarParam1 = scale, ScalarParam2 = softcap (0 = none), Flags = window (0 = global),
//	Pad[0] = batch rows, Pad[1] = ring slots (0 = linear), Pad[2] = layer slot.
//
// The K cache is read in the pool's format (fp32, q8_0 or q4_1: PlannedBuffers.KVQuant*, dequantized in the kernel). A learned attention sink is carried by AttnBlockMassSink
// (Pad[3] = 1, Pad[4..5] = weight byte offset of the nHeads sink logits). A tree-verification tile is rejected at run time (kernel).
const OP_ATTN_BLOCK_MASS VMOpCode = 71

// AttnBlockMass appends OP_ATTN_BLOCK_MASS.
func (b *ProgramBuilder) AttnBlockMass(qOffset, kCacheOffset uint64, batch, nHeads, nKVHeads, headDim int, scale, softcap float32, windowSize, ringSlots, slot int) *ProgramBuilder {
	if batch < 1 {
		batch = 1
	}
	op := VMMicroOp{
		OpCode:       uint32(OP_ATTN_BLOCK_MASS),
		InAOffset:    qOffset,
		AuxOffset:    kCacheOffset,
		DimN:         intconv.To[int32](nHeads),
		DimM:         intconv.To[int32](nKVHeads),
		DimK:         intconv.To[int32](headDim),
		ScalarParam1: scale,
		ScalarParam2: softcap,
		Flags:        intconv.To[uint32](windowSize),
	}
	op.Pad[0] = uint32(batch)
	op.Pad[1] = intconv.To[uint32](ringSlots)
	op.Pad[2] = intconv.To[uint32](slot)
	b.bytecode = append(b.bytecode, op)
	return b
}

// AttnBlockMassSink is AttnBlockMass for a layer with a learned per-head attention sink: the nHeads fp32 sink logits stored in the weights pool at
// sinkWeightOffset (byte offset) join each head's softmax denominator and receive no mass (Pad[3] = 1, Pad[4..5] = the offset). Same layout as the sink of
// FlashAttentionBatchedDecodeSplitRingSink.
func (b *ProgramBuilder) AttnBlockMassSink(qOffset, kCacheOffset uint64, batch, nHeads, nKVHeads, headDim int, scale, softcap float32, windowSize, ringSlots, slot int, sinkWeightOffset uint64) *ProgramBuilder {
	b.AttnBlockMass(qOffset, kCacheOffset, batch, nHeads, nKVHeads, headDim, scale, softcap, windowSize, ringSlots, slot)
	op := &b.bytecode[len(b.bytecode)-1]
	op.Pad[3] = 1
	op.Pad[4] = intconv.Wrap[uint32](sinkWeightOffset)
	op.Pad[5] = uint32(sinkWeightOffset >> 32)
	return b
}
