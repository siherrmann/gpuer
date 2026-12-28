package program

import (
	"fmt"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Ops of the Inkling 2 family (thinkingmachines/Inkling-2-*, GGUF architectures "inkling2" and "inkling2_loop").
// The attention of these models carries no RoPE: a per-query relative-position bias (a d_rel-wide projection of the
// query input against a learned [extent][d_rel] table) and an input-dependent per-query sink carry the positions.
// Residual streams restart every few layers and are re-joined by a softmax over the earlier block outputs ("block
// attention residuals", OP_INKLING_DEPTH_MIX); every attention and FFN output passes a causal short convolution with
// a carried history (OP_INKLING_SHORT_CONV); the looped variant mixes a message from the previous pass into the input
// of every looped layer (OP_INKLING_LOOP_PREP / OP_INKLING_LOOP_MIX around two small projections).
const (
	// OP_INKLING_DEPTH_MIX: for every row r and query q, out[q][r] = sum_s softmax_s(<w_q, n_s> / sqrt(H)) * n_s with
	// n_s = x_s / rms(x_s) over the states s = bank[0..DimK-1] followed by cur. InAOffset = bank (act, state j at
	// InAOffset + j*bankStride), AuxOffset = cur (act), InBOffset = queries (weights, fp32 [nQuery][H]),
	// OutOffset = out (act, query q at OutOffset + q*outStride), DimM = rows, DimN = H, DimK = bank states,
	// Flags = nQuery, ScalarParam1 = eps, Pad[0..1] = bankStride (floats, lo/hi), Pad[2..3] = outStride (lo/hi).
	OP_INKLING_DEPTH_MIX VMOpCode = 72
	// OP_INKLING_ROW_CLIP: per row of DimN floats: optionally x *= scale[row % DimK] (INKLING_CLIP_SCALE, fp32
	// [DimK][DimN] at InBOffset in the weights pool), then either x *= min(1, t / |x|) with t = ScalarParam1 or, with
	// INKLING_CLIP_RMS, x /= sqrt(mean(x^2) + ScalarParam1); then optionally (INKLING_CLIP_TAU) x *= 1 + alpha *
	// log(max(1, (pos + 1) / floor)) with alpha = ScalarParam2, floor = ScalarParam3 and pos the position of the row's
	// token (row / DimK) from the bound per-row positions. InAOffset = in, OutOffset = out (may alias), DimM = rows.
	OP_INKLING_ROW_CLIP VMOpCode = 73
	// OP_INKLING_SHORT_CONV: causal short convolution with a residual, out = (x + conv(x) + dyn(x)) * ScalarParam2,
	// where conv(x)[p, c] = sum_k w[c][k] * x[p - (K-1) + k, c] (taps before the tile come from the carried history)
	// and, with INKLING_CONV_DYNAMIC, dyn(x)[p, c] = sum_l taps[p][c / (C / heads)][l] * x[p - l, c] (taps at
	// IndexOffset, act, [rows][heads][K]). InAOffset = x, InBOffset = w (weights, fp32 [C][K]), AuxOffset = history
	// (float offset in PlannedBuffers.DeltaNetConvHistory, [B][C][K-1]), OutOffset = out (must not alias x),
	// DimM = rows, DimN = C, DimK = K, ScalarParam1 = rows per sequence, Pad[0] = heads. The history is advanced by
	// the same op (the update kernel runs after the convolution).
	OP_INKLING_SHORT_CONV VMOpCode = 74
	// OP_INKLING_LOOP_PREP: out[r] = [x[r] / rms(x[r]), m[r] / rms(m[r])] (2*DimN floats per row). InAOffset = x,
	// AuxOffset = m, OutOffset = out, DimM = rows, DimN = H, ScalarParam1 = eps.
	OP_INKLING_LOOP_PREP VMOpCode = 75
	// OP_INKLING_LOOP_MIX: out = x - tanh(f) * x + tanh(g) * m elementwise over DimM floats. InAOffset = x,
	// AuxOffset = m, InBOffset = g (act), IndexOffset = f (act), OutOffset = out (may alias x).
	OP_INKLING_LOOP_MIX VMOpCode = 76

	INKLING_CLIP_SCALE   = uint32(1) // OP_INKLING_ROW_CLIP: per-head channel scale from the weights pool
	INKLING_CLIP_TAU     = uint32(2) // OP_INKLING_ROW_CLIP: multiply by the log-scaled position factor
	INKLING_CLIP_RMS     = uint32(4) // OP_INKLING_ROW_CLIP: gamma-less RMS norm instead of the L2 clip
	INKLING_CONV_DYNAMIC = uint32(1) // OP_INKLING_SHORT_CONV: add the input-dependent per-head taps
	// INKLING_CONV_STATE_POOL: OP_INKLING_SHORT_CONV keeps its history in PlannedBuffers.DeltaNetState instead of
	// DeltaNetConvHistory (two pools let histories of different channel counts each have one per-sequence stride).
	INKLING_CONV_STATE_POOL = uint32(2)

	// FLASH_REL_BIAS_BIT: the batched flash attention carries a per-query relative-position bias and a per-query sink
	// (Inkling 2): score(q, s) = scale * <q, k_s> + (d < extent ? <r_q, table[d]> : 0) with d = pos(q) - s, and the
	// merge adds exp(sink_q) to the softmax denominator. Pad[2..3] = table byte offset (weights, fp32 [extent][nRel]),
	// Pad[4..5] = r float offset (act, [rows][nHeads][nRel]), Pad[6..7] = sink float offset (act, [rows][nHeads]),
	// ScalarParam3 = nRel, ScalarParam4 = extent.
	FLASH_REL_BIAS_BIT = uint32(1) << 25

	// MOE_ROUTE_SEL_BIAS: OP_MOE_ROUTE selects the top-k experts by sigmoid(logit) + bias[e] (the weights stay
	// sigmoid(logit)); bias fp32 [nExperts] at weights byte offset Pad[2] | Pad[3]<<32. Requires MOE_ROUTE_SIGMOID.
	MOE_ROUTE_SEL_BIAS = uint32(8)
	// MOE_ACT_SITU: OP_MOE_GATE_UP applies SiTU, beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb), instead of SwiGLU;
	// beta = ScalarParam1, lb = ScalarParam2 (lb <= 0: the up branch is not capped). Lives above the quant byte.
	MOE_ACT_SITU = uint32(1) << 8
)

// setErr keeps the first builder error (Build reports it).
func (b *ProgramBuilder) setErr(err error) {
	if b.err == nil {
		b.err = err
	}
}

func lo32(v uint64) uint32 { return intconv.Wrap[uint32](v) }
func hi32(v uint64) uint32 { return uint32(v >> 32) }

// Join64 recombines a lo/hi pair of Pad words into one 64-bit offset.
func Join64(lo, hi uint32) uint64 { return uint64(lo) | uint64(hi)<<32 }

// InklingDepthMix emits OP_INKLING_DEPTH_MIX over nBank bank states (stride bankStride floats) plus cur.
func (b *ProgramBuilder) InklingDepthMix(bankOffset, curOffset, queryWeightOffset, outOffset uint64, rows, hidden, nBank, nQuery int, bankStride, outStride uint64, eps float32) *ProgramBuilder {
	if nQuery < 1 || nQuery > 4 || nBank < 0 || nBank > 7 {
		b.setErr(fmt.Errorf("InklingDepthMix: unsupported %d queries over %d bank states", nQuery, nBank))
		return b
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_INKLING_DEPTH_MIX), InAOffset: bankOffset, AuxOffset: curOffset, InBOffset: queryWeightOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](rows), DimN: intconv.To[int32](hidden), DimK: int32(nBank), Flags: uint32(nQuery), ScalarParam1: eps,
		Pad: [8]uint32{lo32(bankStride), hi32(bankStride), lo32(outStride), hi32(outStride)},
	})
	return b
}

// InklingRowClip emits OP_INKLING_ROW_CLIP. scaleOffset is read only with INKLING_CLIP_SCALE.
func (b *ProgramBuilder) InklingRowClip(inOffset, outOffset, scaleOffset uint64, rows, width, heads int, flags uint32, thresholdOrEps, alpha, floor float32) *ProgramBuilder {
	if heads < 1 {
		heads = 1
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_INKLING_ROW_CLIP), InAOffset: inOffset, OutOffset: outOffset, InBOffset: scaleOffset,
		DimM: intconv.To[int32](rows), DimN: intconv.To[int32](width), DimK: int32(heads), Flags: flags,
		ScalarParam1: thresholdOrEps, ScalarParam2: alpha, ScalarParam3: floor,
	})
	return b
}

// InklingShortConv emits OP_INKLING_SHORT_CONV. dynHeads == 0 means no dynamic taps (tapsOffset unused).
func (b *ProgramBuilder) InklingShortConv(xOffset, weightOffset, historyOffset, outOffset, tapsOffset uint64, rows, channels, kernel, rowsPerSeq, dynHeads int, scale float32) *ProgramBuilder {
	return b.inklingShortConv(xOffset, weightOffset, historyOffset, outOffset, tapsOffset, rows, channels, kernel, rowsPerSeq, dynHeads, scale, 0)
}

// InklingShortConvState emits OP_INKLING_SHORT_CONV with INKLING_CONV_STATE_POOL: as InklingShortConv, with the
// history at a float offset in PlannedBuffers.DeltaNetState.
func (b *ProgramBuilder) InklingShortConvState(xOffset, weightOffset, historyOffset, outOffset, tapsOffset uint64, rows, channels, kernel, rowsPerSeq, dynHeads int, scale float32) *ProgramBuilder {
	return b.inklingShortConv(xOffset, weightOffset, historyOffset, outOffset, tapsOffset, rows, channels, kernel, rowsPerSeq, dynHeads, scale, INKLING_CONV_STATE_POOL)
}

// inklingShortConv is the shared body of the short-convolution builders (pool: 0 or INKLING_CONV_STATE_POOL).
func (b *ProgramBuilder) inklingShortConv(xOffset, weightOffset, historyOffset, outOffset, tapsOffset uint64, rows, channels, kernel, rowsPerSeq, dynHeads int, scale float32, pool uint32) *ProgramBuilder {
	if kernel < 2 || kernel > 8 {
		b.setErr(fmt.Errorf("InklingShortConv: kernel size %d is outside [2, 8]", kernel))
		return b
	}
	if dynHeads > 0 && channels%dynHeads != 0 {
		b.setErr(fmt.Errorf("InklingShortConv: %d channels do not split into %d heads", channels, dynHeads))
		return b
	}
	if xOffset == outOffset {
		b.setErr(fmt.Errorf("InklingShortConv: out must not alias x (the history update reads x after the convolution)"))
		return b
	}
	flags := pool
	if dynHeads > 0 {
		flags |= INKLING_CONV_DYNAMIC
	}
	if rowsPerSeq < 1 {
		rowsPerSeq = 1
	}
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_INKLING_SHORT_CONV), InAOffset: xOffset, InBOffset: weightOffset, AuxOffset: historyOffset, OutOffset: outOffset,
		IndexOffset: tapsOffset, DimM: intconv.To[int32](rows), DimN: intconv.To[int32](channels), DimK: int32(kernel), Flags: flags,
		ScalarParam1: float32(rowsPerSeq), ScalarParam2: scale, Pad: [8]uint32{intconv.To[uint32](dynHeads)},
	})
	return b
}

// InklingLoopPrep emits OP_INKLING_LOOP_PREP.
func (b *ProgramBuilder) InklingLoopPrep(xOffset, msgOffset, outOffset uint64, rows, hidden int, eps float32) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_INKLING_LOOP_PREP), InAOffset: xOffset, AuxOffset: msgOffset, OutOffset: outOffset,
		DimM: intconv.To[int32](rows), DimN: intconv.To[int32](hidden), ScalarParam1: eps,
	})
	return b
}

// InklingLoopMix emits OP_INKLING_LOOP_MIX over n floats.
func (b *ProgramBuilder) InklingLoopMix(xOffset, msgOffset, gainOffset, forgetOffset, outOffset uint64, n int) *ProgramBuilder {
	b.bytecode = append(b.bytecode, VMMicroOp{
		OpCode: uint32(OP_INKLING_LOOP_MIX), InAOffset: xOffset, AuxOffset: msgOffset, InBOffset: gainOffset, IndexOffset: forgetOffset,
		OutOffset: outOffset, DimM: intconv.To[int32](n),
	})
	return b
}

// FlashAttentionRelBias is FlashAttentionBatchedDecodeSplitRing with the Inkling 2 relative-position bias and
// per-query sink (FLASH_REL_BIAS_BIT): relOffset/sinkOffset are float offsets in the activation pool, tableOffset a
// byte offset in the weights pool.
func (b *ProgramBuilder) FlashAttentionRelBias(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset uint64, batch, nHeads, nKVHeads, headDim int, scale float32, windowSize, ringSlots int,
	relOffset, sinkOffset, tableOffset uint64, nRel, extent int) *ProgramBuilder {
	if nRel < 1 || nRel > 32 || extent < 1 {
		b.setErr(fmt.Errorf("FlashAttentionRelBias: unsupported relative bias width %d / extent %d", nRel, extent))
		return b
	}
	n := len(b.bytecode)
	b.FlashAttentionBatchedDecodeSplitRing(qOffset, kCacheOffset, vCacheOffset, attnOutOffset, partialsOffset, batch, nHeads, nKVHeads, headDim, scale, 0, windowSize, ringSlots)
	for i := n; i < len(b.bytecode); i++ {
		op := &b.bytecode[i]
		op.Flags |= FLASH_REL_BIAS_BIT
		op.Pad[2], op.Pad[3] = lo32(tableOffset), hi32(tableOffset)
		op.Pad[4], op.Pad[5] = lo32(relOffset), hi32(relOffset)
		op.Pad[6], op.Pad[7] = lo32(sinkOffset), hi32(sinkOffset)
		op.ScalarParam3 = float32(nRel)
		op.ScalarParam4 = float32(extent)
	}
	return b
}

// MoERouteFromHiddenBias is MoERouteFromHidden selecting by sigmoid(logit) + bias (MOE_ROUTE_SEL_BIAS).
func (b *ProgramBuilder) MoERouteFromHiddenBias(hiddenOffset, routerWeightOffset, biasOffset, logitsOffset, scratchOffset uint64, nTok, nExperts, hidden, topK int, flags uint32, scale float32, layer int) *ProgramBuilder {
	b.MoERouteFromHidden(hiddenOffset, routerWeightOffset, logitsOffset, scratchOffset, nTok, nExperts, hidden, topK, flags|MOE_ROUTE_SIGMOID|MOE_ROUTE_SEL_BIAS, scale, layer)
	op := &b.bytecode[len(b.bytecode)-1]
	op.Pad[2], op.Pad[3] = lo32(biasOffset), hi32(biasOffset)
	return b
}

// MoEGateUpSiTU is MoEGateUp with the SiTU activation (MOE_ACT_SITU).
func (b *ProgramBuilder) MoEGateUpSiTU(xOffset, actOffset, scratchOffset uint64, nTok, inDim, outDim, topK int, matBytes uint32, layer, expertsPerLayer int, quant VMQuantType, beta, linBeta float32) *ProgramBuilder {
	b.MoEGateUp(xOffset, actOffset, scratchOffset, nTok, inDim, outDim, topK, matBytes, layer, expertsPerLayer, quant)
	op := &b.bytecode[len(b.bytecode)-1]
	op.Flags |= MOE_ACT_SITU
	op.ScalarParam1, op.ScalarParam2 = beta, linBeta
	return b
}
