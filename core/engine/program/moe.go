package program

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Mixture-of-experts ops (see platform/*/shaders/moe.hip for the kernels and the layout contract).
//
// A routed layer is emitted as   router GEMV -> OP_MOE_ROUTE -> OP_MOE_GATE_UP -> OP_MOE_DOWN -> OP_MOE_COMBINE
// with the expert weights reached through PlannedBuffers.MoETable (one 64-bit device address per
// (layer, expert) unit holding the gate|up|down matrices back to back), so which experts are
// resident in VRAM and which are read in place from host memory is a table-content decision made
// outside the compiled program.
const (
	// OP_MOE_ROUTE: router logits [DimM tokens, DimN experts] at InAOffset -> top-DimK routing in the scratch
	// block at OutOffset (MoEScratchLayout). Flags: MOE_ROUTE_SIGMOID / MOE_ROUTE_RENORM. ScalarParam1 = weight
	// scale. Pad[0] = layer index (selects the usage-counter row of PlannedBuffers.MoEUsage, when bound).
	OP_MOE_ROUTE VMOpCode = 67
	// OP_MOE_GATE_UP: per active expert, gate/up GEMV with SwiGLU fused. InAOffset = hidden rows [nTok, DimM=inDim],
	// OutOffset = activations [nTok*topK, DimN=outDim], AuxOffset = scratch block, DimK = nTok, Flags = weight quant,
	// Pad[0] = topK, Pad[1] = matBytes (the gate or the up matrix), Pad[2] = layer index (table row), Pad[3] = experts per layer.
	OP_MOE_GATE_UP VMOpCode = 68
	// OP_MOE_DOWN: per active expert, down GEMV; same field use as OP_MOE_GATE_UP (InAOffset = activations of the
	// pairs, OutOffset = y [nTok*topK, DimN=outDim]). The down matrix lies 2*Pad[1] behind the unit address, so its
	// format may be another one than that of gate and up.
	OP_MOE_DOWN VMOpCode = 69
	// OP_MOE_COMBINE: out = hidden + shared + sum_k w_k * y_k. InAOffset = y, InBOffset = shared (used when
	// Flags&MOE_COMBINE_SHARED), IndexOffset = hidden, OutOffset = out, AuxOffset = scratch block,
	// DimM = nTok, DimN = hidden dim, DimK = topK.
	OP_MOE_COMBINE VMOpCode = 70
	// OP_MOE_UP: OP_MOE_GATE_UP for experts without a gate matrix (unit = up | down): the same fields (Pad[1] is unread),
	// ScalarParam1 = bound of the activation max(0, bound*tanh(up/bound))^2.
	OP_MOE_UP VMOpCode = 100

	MOE_ROUTE_SIGMOID = uint32(1) // scores are sigmoid(logit); otherwise softmax over the experts
	MOE_ROUTE_RENORM  = uint32(2) // renormalise the selected scores to sum to 1
	// MOE_ROUTE_FUSED_LOGITS: OP_MOE_ROUTE also computes the router logits itself (exact fp32): InBOffset = hidden rows
	// [nTok, Pad[1]], AuxOffset = router weight byte offset ([nExperts, Pad[1]] fp32 in the weights pool); the logits land at
	// InAOffset before routing.
	MOE_ROUTE_FUSED_LOGITS = uint32(4)
	MOE_COMBINE_SHARED     = uint32(1) // add the shared-expert output
	// MoEMaxExperts is the number of experts the scratch block has room for (backend.MoECaps.MaxExperts of a platform
	// may be less).
	MoEMaxExperts       = 512
	moeScratchAlignment = 64
)

// MoEScratch is the float-offset layout of the routing scratch block (all int32/float32, 4 bytes each).
type MoEScratch struct {
	Ids, Wts, Counts, Pairs, Active, NActive uint64 // offsets relative to the block base
	Floats                                   uint64 // total size of the block in floats
}

// MoEScratchLayout lays out the routing scratch for nTok tokens and topK experts per token:
// ids[nTok*topK] | wts[nTok*topK] | counts[MoEMaxExperts] | pairs[MoEMaxExperts*nTok] | active[MoEMaxExperts] | nActive[1].
func MoEScratchLayout(nTok, topK int) MoEScratch {
	up := func(v uint64) uint64 {
		return (v + moeScratchAlignment - 1) / moeScratchAlignment * moeScratchAlignment
	}
	var s MoEScratch
	cur := uint64(0)
	s.Ids = cur
	cur = up(cur + intconv.To[uint64](nTok*topK))
	s.Wts = cur
	cur = up(cur + intconv.To[uint64](nTok*topK))
	s.Counts = cur
	cur = up(cur + MoEMaxExperts)
	s.Pairs = cur
	cur = up(cur + intconv.To[uint64](MoEMaxExperts*nTok))
	s.Active = cur
	cur = up(cur + MoEMaxExperts)
	s.NActive = cur
	cur = up(cur + 1)
	s.Floats = cur
	return s
}

// MoERoute emits OP_MOE_ROUTE.
func (b *ProgramBuilder) MoERoute(logitsOffset, scratchOffset uint64, nTok, nExperts, topK int, flags uint32, scale float32, layer int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_MOE_ROUTE), InAOffset: logitsOffset, OutOffset: scratchOffset,
		DimM: intconv.To[int32](nTok), DimN: intconv.To[int32](nExperts), DimK: intconv.To[int32](topK), Flags: flags, ScalarParam1: scale,
		Pad: [8]uint32{intconv.To[uint32](layer)},
	})
	return b
}

// MoEGateUp emits OP_MOE_GATE_UP. quant is the format of the gate and up matrices: one of plain units (MoEQuant), whose
// matrices lie back to back, matBytes being the size of the gate or the up matrix, or QUANT_MOE_TIER (tiered units, whose
// header places the matrices; matBytes is then unread).
func (b *ProgramBuilder) MoEGateUp(xOffset, actOffset, scratchOffset uint64, nTok, inDim, outDim, topK int, matBytes uint32, layer, expertsPerLayer int, quant VMQuantType) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_MOE_GATE_UP), InAOffset: xOffset, OutOffset: actOffset, AuxOffset: scratchOffset,
		DimM: intconv.To[int32](inDim), DimN: intconv.To[int32](outDim), DimK: intconv.To[int32](nTok), Flags: uint32(quant),
		Pad: [8]uint32{intconv.To[uint32](topK), matBytes, intconv.To[uint32](layer), intconv.To[uint32](expertsPerLayer)},
	})
	return b
}

// MoEDown emits OP_MOE_DOWN. quant is the format of the down matrix, which may differ from that of gate and up in plain
// units; matBytes is that of MoEGateUp (the down matrix lies 2*matBytes into the unit), or half the size of the up matrix
// behind MoEUp.
func (b *ProgramBuilder) MoEDown(actOffset, yOffset, scratchOffset uint64, nTok, inDim, outDim, topK int, matBytes uint32, layer, expertsPerLayer int, quant VMQuantType) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_MOE_DOWN), InAOffset: actOffset, OutOffset: yOffset, AuxOffset: scratchOffset,
		DimM: intconv.To[int32](inDim), DimN: intconv.To[int32](outDim), DimK: intconv.To[int32](nTok), Flags: uint32(quant),
		Pad: [8]uint32{intconv.To[uint32](topK), matBytes, intconv.To[uint32](layer), intconv.To[uint32](expertsPerLayer)},
	})
	return b
}

// MoECombine emits OP_MOE_COMBINE. sharedOffset is ignored unless hasShared.
func (b *ProgramBuilder) MoECombine(yOffset, sharedOffset, hiddenOffset, outOffset, scratchOffset uint64, nTok, hidden, topK int, hasShared bool) *ProgramBuilder {
	flags := uint32(0)
	if hasShared {
		flags |= MOE_COMBINE_SHARED
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_MOE_COMBINE), InAOffset: yOffset, InBOffset: sharedOffset, IndexOffset: hiddenOffset,
		OutOffset: outOffset, AuxOffset: scratchOffset,
		DimM: intconv.To[int32](nTok), DimN: intconv.To[int32](hidden), DimK: intconv.To[int32](topK), Flags: flags,
	})
	return b
}

// MoERouteFromHidden emits OP_MOE_ROUTE with MOE_ROUTE_FUSED_LOGITS: router logits from the hidden rows with the
// router weight at routerWeightOffset (bytes, weights pool), then top-k routing.
func (b *ProgramBuilder) MoERouteFromHidden(hiddenOffset, routerWeightOffset, logitsOffset, scratchOffset uint64, nTok, nExperts, hidden, topK int, flags uint32, scale float32, layer int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_MOE_ROUTE), InAOffset: logitsOffset, InBOffset: hiddenOffset, AuxOffset: routerWeightOffset, OutOffset: scratchOffset,
		DimM: intconv.To[int32](nTok), DimN: intconv.To[int32](nExperts), DimK: intconv.To[int32](topK), Flags: flags | MOE_ROUTE_FUSED_LOGITS, ScalarParam1: scale,
		Pad: [8]uint32{intconv.To[uint32](layer), intconv.To[uint32](hidden)},
	})
	return b
}

// MoEUp emits OP_MOE_UP, the up product of experts without a gate: act = max(0, bound*tanh(up/bound))^2. The down
// product is MoEDown with half the size of the up matrix as matBytes, which puts it right behind the up matrix.
func (b *ProgramBuilder) MoEUp(xOffset, actOffset, scratchOffset uint64, nTok, inDim, outDim, topK, layer, expertsPerLayer int, quant VMQuantType, bound float32) *ProgramBuilder {
	b.MoEGateUp(xOffset, actOffset, scratchOffset, nTok, inDim, outDim, topK, 0, layer, expertsPerLayer, quant)
	op := &b.bytecode[len(b.bytecode)-1]
	op.OpCode, op.ScalarParam1 = uint32(OP_MOE_UP), bound
	return b
}

// moeQuants are the backend formats of plain expert units (backend.MoEFormats) as the expert ops take them.
var moeQuants = map[VMQuantType]backend.QuantType{
	QUANT_Q_4_0: backend.QUANT_Q_4_0, QUANT_Q_4_1: backend.QUANT_Q_4_1, QUANT_Q_8_0: backend.QUANT_Q_8_0,
	QUANT_Q_4_K: backend.QUANT_Q_4_K, QUANT_Q_5_K: backend.QUANT_Q_5_K, QUANT_Q_6_K: backend.QUANT_Q_6_K,
	QUANT_PQ_2_0: backend.QUANT_PQ_2_0, QUANT_P_5_1: backend.QUANT_P_5_1, QUANT_FP_8_B: backend.QUANT_FP_8_B,
	QUANT_MX_FP_4: backend.QUANT_MX_FP_4, QUANT_FP_16: backend.QUANT_FP_16, QUANT_BF_16: backend.QUANT_BF_16,
}

// MoEFormat is the backend format of plain expert units that quant names. ok is false for any other quant, QUANT_MOE_TIER
// included.
func MoEFormat(quant VMQuantType) (qt backend.QuantType, ok bool) {
	qt, ok = moeQuants[quant]
	return qt, ok
}

// MoEQuant is the inverse of MoEFormat: what MoEGateUp, MoEUp and MoEDown take for matrices of format qt.
func MoEQuant(qt backend.QuantType) (quant VMQuantType, ok bool) {
	for q, f := range moeQuants {
		if f == qt {
			return q, true
		}
	}
	return 0, false
}
