package fixtures

import (
	"fmt"
	"math"

	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	FULL_DECODE_NUM_LAYERS         = 42
	FULL_DECODE_CORRECTNESS_LAYERS = 1
)

// FullDecodeOffsets is the activation-pool layout of the full 42-layer Gemma-4 decode step (offsets in floats).
type FullDecodeOffsets struct {
	TokIds, PleScratch                                    uint64 // global (once per token)
	HiddenIn                                              uint64 // shared residual stream, persists across layers
	NormIn, ActQ, ActK, ActV, AttnOut, Partials, WoOut    uint64 // shared per-layer scratch (layers run sequentially, safe to reuse)
	FfnIn, FfnGate, FfnUp, FfnActOut, PleGate, HighwayOut uint64
	FinalNormOut, Total                                   uint64
}

// FullDecodeActLayout computes the FullDecodeOffsets for numLayers layers.
func FullDecodeActLayout(numLayers int) FullDecodeOffsets {
	qDim := uint64(ATTN_N_HEADS * ATTN_HEAD_DIM)
	kvDim := uint64(ATTN_NKV_HEADS * ATTN_HEAD_DIM)
	scratchFloats := uint64(ATTN_N_HEADS * 16 * (ATTN_HEAD_DIM + 2))

	var o FullDecodeOffsets
	o.TokIds = 0

	o.PleScratch = 4
	o.HiddenIn = o.PleScratch + intconv.To[uint64](numLayers)*FUSED_PLE_DIM
	o.NormIn = o.HiddenIn + ATTN_HIDDEN_DIM
	o.ActQ = o.NormIn + ATTN_HIDDEN_DIM
	o.ActK = o.ActQ + qDim
	o.ActV = o.ActK + kvDim
	o.AttnOut = o.ActV + kvDim
	o.Partials = o.AttnOut + qDim
	o.WoOut = o.Partials + scratchFloats
	o.FfnIn = o.WoOut + ATTN_HIDDEN_DIM
	o.FfnGate = o.FfnIn + ATTN_HIDDEN_DIM
	o.FfnUp = o.FfnGate + MLP_INTER_DIM
	o.FfnActOut = o.FfnUp + MLP_INTER_DIM
	o.PleGate = o.FfnActOut + MLP_INTER_DIM
	o.HighwayOut = o.PleGate + FUSED_PLE_DIM
	o.FinalNormOut = o.HighwayOut + ATTN_HIDDEN_DIM

	o.Total = o.FinalNormOut + ATTN_HIDDEN_DIM
	return o
}

// BuildFullDecodeStepProgram builds the full decode-step kernel program (all layers, PLE, final norm, LM head, sampling).
func BuildFullDecodeStepProgram(o FullDecodeOffsets, wp *FusedLayerWeightPool, lp *PleLMWeightPool, numLayers int) *gprogram.KernelProgram {
	if lp.NumLayers < numLayers {
		panic(fmt.Sprintf("fixtures: PLE weight pool sized for %d layers but program has %d (PLE kernels would read out of bounds)", lp.NumLayers, numLayers))
	}
	qDim := ATTN_N_HEADS * ATTN_HEAD_DIM
	kvDim := ATTN_NKV_HEADS * ATTN_HEAD_DIM
	kPlane := ATTN_NKV_HEADS * ATTN_MAX_SEQ_LEN * ATTN_HEAD_DIM
	scale := float32(1.0 / math.Sqrt(float64(ATTN_HEAD_DIM)))
	const circular = true

	kb := gprogram.NewProgramBuilder()
	kb.PLEUpdateWithScale(o.HiddenIn, o.PleScratch, o.TokIds, numLayers, FUSED_PLE_DIM, ATTN_HIDDEN_DIM, 0.0, gprogram.QUANT_Q_4_K)

	for l := 0; l < numLayers; l++ {
		kCacheOffset := uint64(int64(l) * int64(kPlane) * 2)
		vCacheOffset := kCacheOffset + uint64(kPlane)
		pleVecOff := o.PleScratch + uint64(l)*FUSED_PLE_DIM
		kb.RMSNormBatched(o.HiddenIn, intconv.To[uint64](wp.OffAttnNorm), o.NormIn, ATTN_HIDDEN_DIM, 1e-6, 0, 1).
			QuantizedGEMV(o.NormIn, intconv.To[uint64](wp.OffQ), o.ActQ, ATTN_HIDDEN_DIM, qDim, gprogram.QUANT_Q_4_K).
			QuantizedGEMV(o.NormIn, intconv.To[uint64](wp.OffK), o.ActK, ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
			QuantizedGEMV(o.NormIn, intconv.To[uint64](wp.OffV), o.ActV, ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
			QKVNormWithVCacheFusion(o.ActQ, o.ActK, o.ActV, intconv.To[uint64](wp.OffQNorm), intconv.To[uint64](wp.OffKNorm),
				ATTN_N_HEADS, ATTN_NKV_HEADS, ATTN_HEAD_DIM, 1e-6, 0x100|1, vCacheOffset, ATTN_WINDOW_SIZE, circular).
			RoPEAdvanced(o.ActQ, o.ActK, ATTN_N_HEADS, ATTN_NKV_HEADS, ATTN_HEAD_DIM, gprogram.RoPEConfig{
				Mode: gprogram.RO_PE_NEO_X, RotaryDim: ATTN_HEAD_DIM, ThetaBase: ATTN_THETA,
				FuseKCache: true, KCacheOffset: kCacheOffset, WindowSize: ATTN_WINDOW_SIZE, Circular: circular,
			}).
			FlashAttentionBatchedDecodeSplitRing(o.ActQ, kCacheOffset, vCacheOffset, o.AttnOut, o.Partials, 1, ATTN_N_HEADS, ATTN_NKV_HEADS, ATTN_HEAD_DIM, scale, 0.0, ATTN_WINDOW_SIZE, ATTN_WINDOW_SIZE).
			QuantizedGEMV(o.AttnOut, intconv.To[uint64](wp.OffWo), o.WoOut, qDim, ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
			RMSNormBatchedWithResidualAdd(o.WoOut, intconv.To[uint64](wp.OffPostAttnNorm), o.HiddenIn, o.HiddenIn, ATTN_HIDDEN_DIM, 1e-6, 0, 1).
			RMSNormBatched(o.HiddenIn, intconv.To[uint64](wp.OffMLPNorm), o.FfnIn, ATTN_HIDDEN_DIM, 1e-6, 0, 1).
			QuantizedGEMV(o.FfnIn, intconv.To[uint64](wp.OffGate), o.FfnGate, ATTN_HIDDEN_DIM, MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
			QuantizedGEMV(o.FfnIn, intconv.To[uint64](wp.OffUp), o.FfnUp, ATTN_HIDDEN_DIM, MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
			SwiGLU(o.FfnGate, o.FfnUp, o.FfnActOut, MLP_INTER_DIM).
			Q4KGEMVWithResidualAdd(o.FfnActOut, intconv.To[uint64](wp.OffDown), o.HiddenIn, o.HiddenIn, MLP_INTER_DIM, ATTN_HIDDEN_DIM).
			QuantizedGEMV(o.HiddenIn, intconv.To[uint64](wp.OffInpGate), o.PleGate, ATTN_HIDDEN_DIM, FUSED_PLE_DIM, gprogram.QUANT_Q_4_K).
			GELU(o.PleGate, o.PleGate, FUSED_PLE_DIM).
			ElementwiseMul(o.PleGate, pleVecOff, o.PleGate, FUSED_PLE_DIM).
			QuantizedGEMV(o.PleGate, intconv.To[uint64](wp.OffProj), o.HighwayOut, FUSED_PLE_DIM, ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
			ResidualAdd(o.HiddenIn, o.HighwayOut, o.HiddenIn, ATTN_HIDDEN_DIM, 1.0).
			Scale(o.HiddenIn, o.HiddenIn, ATTN_HIDDEN_DIM, 0.9)
	}

	kb.RMSNormBatched(o.HiddenIn, intconv.To[uint64](wp.OffAttnNorm), o.FinalNormOut, ATTN_HIDDEN_DIM, 1e-6, 0, 1)

	prog, err := kb.Build()
	if err != nil {
		panic(err)
	}
	return prog
}
