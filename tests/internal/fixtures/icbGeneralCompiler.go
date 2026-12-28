package fixtures

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// FullLayerOffsets is the activation-pool layout of one full decoder layer (offsets in floats).
type FullLayerOffsets struct {
	HiddenIn, NormIn, ActQ, ActK, ActV, AttnOut, Partials, WoOut,
	FfnIn, FfnGate, FfnUp, FfnActOut, FfnDownOut, Total uint64
}

// FullLayerActOffsets computes the FullLayerOffsets for the Gemma-4 SWA layer shape.
func FullLayerActOffsets() FullLayerOffsets {
	qDim := uint64(ATTN_N_HEADS * ATTN_HEAD_DIM)
	kvDim := uint64(ATTN_NKV_HEADS * ATTN_HEAD_DIM)
	scratchFloats := uint64(ATTN_N_HEADS * 16 * (ATTN_HEAD_DIM + 2))

	var o FullLayerOffsets
	o.HiddenIn = 0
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
	o.FfnDownOut = o.FfnActOut + MLP_INTER_DIM
	o.Total = o.FfnDownOut + ATTN_HIDDEN_DIM
	return o
}

// fullLayerWeightPool combines the attention block's weights (norm, Q, K, V,
// qNorm, kNorm, Wo) and the MLP block's weights (norm, gate, up, down) into
// one 256-byte-aligned pool, pseudo-random bytes - reuses attnWeightPool's
// and mlpWeightPool's own field layout idea but as one combined allocation
// so a single PlannedBuffers.Weights / VMBuffers.Weights covers the whole layer,
// matching how a real model's per-layer weight slice works.
type FullLayerWeightPool struct {
	Buf                                                      backend.DevicePtr
	OffAttnNorm, OffQ, OffK, OffV, OffQNorm, OffKNorm, OffWo int64
	OffMLPNorm, OffGate, OffUp, OffDown                      int64
}

// NewFullLayerWeightPool allocates and fills a FullLayerWeightPool on bh.
func NewFullLayerWeightPool(t testing.TB, bh *harness.Raw) *FullLayerWeightPool {
	qDim := ATTN_N_HEADS * ATTN_HEAD_DIM
	kvDim := ATTN_NKV_HEADS * ATTN_HEAD_DIM
	qBytes := Q4KBytes(qDim, ATTN_HIDDEN_DIM)
	kvBytes := Q4KBytes(kvDim, ATTN_HIDDEN_DIM)
	woBytes := Q4KBytes(ATTN_HIDDEN_DIM, qDim)
	gateBytes := Q4KBytes(MLP_INTER_DIM, MLP_HIDDEN_DIM)
	downBytes := Q4KBytes(MLP_HIDDEN_DIM, MLP_INTER_DIM)
	normBytes := int64(ATTN_HIDDEN_DIM * 4)
	qnBytes := int64(ATTN_HEAD_DIM * 4)

	offAttnNorm := int64(0)
	offQ := AlignUp256(offAttnNorm + normBytes)
	offK := AlignUp256(offQ + qBytes)
	offV := AlignUp256(offK + kvBytes)
	offQNorm := AlignUp256(offV + kvBytes)
	offKNorm := AlignUp256(offQNorm + qnBytes)
	offWo := AlignUp256(offKNorm + qnBytes)
	offMLPNorm := AlignUp256(offWo + woBytes)
	offGate := AlignUp256(offMLPNorm + normBytes)
	offUp := AlignUp256(offGate + gateBytes)
	offDown := AlignUp256(offUp + gateBytes)
	total := offDown + downBytes

	pool := make([]byte, total)
	FillPseudoRandom(pool)
	onesish := func(n int) []float32 {
		f := make([]float32, n)
		for i := range f {
			f[i] = 1.0 + 0.01*float32(i%7-3)
		}
		return f
	}
	putF := func(off int64, f []float32) {
		copy(pool[off:off+int64(len(f)*4)], membytes.Of(f))
	}
	putF(offAttnNorm, onesish(ATTN_HIDDEN_DIM))
	putF(offQNorm, onesish(ATTN_HEAD_DIM))
	putF(offKNorm, onesish(ATTN_HEAD_DIM))
	putF(offMLPNorm, onesish(MLP_HIDDEN_DIM))

	buf, err := bh.D.Alloc(total)
	require.NoError(t, err)
	require.NoError(t, bh.D.MemcpyH2D(buf, pool))

	return &FullLayerWeightPool{
		Buf: buf, OffAttnNorm: offAttnNorm, OffQ: offQ, OffK: offK, OffV: offV,
		OffQNorm: offQNorm, OffKNorm: offKNorm, OffWo: offWo,
		OffMLPNorm: offMLPNorm, OffGate: offGate, OffUp: offUp, OffDown: offDown,
	}
}

// BuildFullLayerProgram builds the one-layer kernel program for the given layout and weights.
func BuildFullLayerProgram(o FullLayerOffsets, wp *FullLayerWeightPool) *gprogram.KernelProgram {
	qDim := ATTN_N_HEADS * ATTN_HEAD_DIM
	kvDim := ATTN_NKV_HEADS * ATTN_HEAD_DIM
	kPlane := ATTN_NKV_HEADS * ATTN_MAX_SEQ_LEN * ATTN_HEAD_DIM
	scale := float32(1.0 / math.Sqrt(float64(ATTN_HEAD_DIM)))

	kb := gprogram.NewProgramBuilder()
	kb.RMSNormBatched(o.HiddenIn, intconv.To[uint64](wp.OffAttnNorm), o.NormIn, ATTN_HIDDEN_DIM, 1e-6, 0, 1).
		QuantizedGEMV(o.NormIn, intconv.To[uint64](wp.OffQ), o.ActQ, ATTN_HIDDEN_DIM, qDim, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.NormIn, intconv.To[uint64](wp.OffK), o.ActK, ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.NormIn, intconv.To[uint64](wp.OffV), o.ActV, ATTN_HIDDEN_DIM, kvDim, gprogram.QUANT_Q_4_K).
		QKVNorm(o.ActQ, o.ActK, o.ActV, intconv.To[uint64](wp.OffQNorm), intconv.To[uint64](wp.OffKNorm), ATTN_N_HEADS, ATTN_NKV_HEADS, ATTN_HEAD_DIM, 1e-6, 1).
		RoPEAdvanced(o.ActQ, o.ActK, ATTN_N_HEADS, ATTN_NKV_HEADS, ATTN_HEAD_DIM, gprogram.RoPEConfig{
			Mode: gprogram.RO_PE_NEO_X, RotaryDim: ATTN_HEAD_DIM, ThetaBase: ATTN_THETA,
		}).
		KVStore(o.ActK, o.ActV, 0, uint64(kPlane), ATTN_NKV_HEADS, ATTN_HEAD_DIM, ATTN_WINDOW_SIZE, true).
		FlashAttentionBatchedDecodeSplit(o.ActQ, 0, uint64(kPlane), o.AttnOut, o.Partials, 1, ATTN_N_HEADS, ATTN_NKV_HEADS, ATTN_HEAD_DIM, scale, 0.0, ATTN_WINDOW_SIZE).
		QuantizedGEMV(o.AttnOut, intconv.To[uint64](wp.OffWo), o.WoOut, qDim, ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
		ResidualAdd(o.HiddenIn, o.WoOut, o.HiddenIn, ATTN_HIDDEN_DIM, 1.0).
		RMSNormBatched(o.HiddenIn, intconv.To[uint64](wp.OffMLPNorm), o.FfnIn, ATTN_HIDDEN_DIM, 1e-6, 0, 1).
		QuantizedGEMV(o.FfnIn, intconv.To[uint64](wp.OffGate), o.FfnGate, ATTN_HIDDEN_DIM, MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
		QuantizedGEMV(o.FfnIn, intconv.To[uint64](wp.OffUp), o.FfnUp, ATTN_HIDDEN_DIM, MLP_INTER_DIM, gprogram.QUANT_Q_4_K).
		SwiGLU(o.FfnGate, o.FfnUp, o.FfnActOut, MLP_INTER_DIM).
		QuantizedGEMV(o.FfnActOut, intconv.To[uint64](wp.OffDown), o.FfnDownOut, MLP_INTER_DIM, ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
		ResidualAdd(o.HiddenIn, o.FfnDownOut, o.HiddenIn, ATTN_HIDDEN_DIM, 1.0)
	prog, err := kb.Build()
	if err != nil {
		panic(err)
	}
	return prog
}

// SeedFullLayerActivations returns the deterministic initial activation pool for o.
func SeedFullLayerActivations(o FullLayerOffsets) []float32 {
	seed := make([]float32, o.Total)
	for i := range seed {
		seed[i] = 0.01 * float32(i%13-6)
	}
	return seed
}
