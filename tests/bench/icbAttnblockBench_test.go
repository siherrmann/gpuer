package bench

// Round 78 follow-up (2026-09-02): the MLP block validated the ICB-per-op
// architecture on GEMV-dominated work. This does the same for the attention
// block - the remaining major decode-layer op sequence, and the one Round 76
// found unusually inefficient in its current (interpreter-embedded) form
// (flash-attention-decode ~17 GB/s effective). Real Gemma-4 E4B SWA-layer
// shapes: hiddenDim=2560, nHeads=8, nKVHeads=2, headDim=256, windowSize=512.
//
// Uses the UNFUSED op sequence (plain QKNorm + plain RoPE + separate
// KVStore, not the decode-time V-cache/K-cache-fused variants) on both
// sides, since that's what the existing standalone kernels
// (qknorm_kernel, rope_pairwise_kernel, kv_store_kernel) support - this
// still validates whether attention's op MIX benefits from independent
// per-op compilation, which is the question this round needs answered
// before deciding whether attention joins the ICB path or stays on the
// megakernel. flash_decode_partial_kernel/flash_decode_merge_kernel are new
// standalone wrappers added this round for mg_flash_decode_partial/merge -
// every other op here already had one.

import (
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

type attnBlockRunner struct {
	bh          *harness.Raw
	wp          *fixtures.AttnWeightPool
	dKV         backend.DevicePtr
	prog        *gprogram.KernelProgram
	st          gprogram.VMRuntimeState
	twb         int
	groups      uint32
	offHiddenIn uint64
}

func (a *attnBlockRunner) run(b testing.TB) {
	require.NoError(b, a.bh.RT.ExecutePlanned(a.bh.Ctx, a.prog, a.st, a.twb, gengine.VMBuffers{Weights: a.wp.Buf, KV: a.dKV}, a.groups))
	require.NoError(b, a.bh.D.SynchronizeDevice())
}

func setupAttnBlock(b testing.TB) *attnBlockRunner {
	bh := harness.NewRaw(b)
	groups := harness.Groups(bh.D)

	wp := fixtures.NewAttnWeightPool(b, bh)

	qDim := uint64(fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM)
	kvDim := uint64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_HEAD_DIM)
	kPlane := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM
	scratchFloats := uint64(fixtures.ATTN_N_HEADS * 16 * (fixtures.ATTN_HEAD_DIM + 2))

	offHiddenIn := uint64(0)
	offNormIn := offHiddenIn + fixtures.ATTN_HIDDEN_DIM
	offActQ := offNormIn + fixtures.ATTN_HIDDEN_DIM
	offActK := offActQ + qDim
	offActV := offActK + kvDim
	offAttnOut := offActV + kvDim
	offPartials := offAttnOut + qDim
	offWoOut := offPartials + scratchFloats
	totalAct := int(offWoOut) + fixtures.ATTN_HIDDEN_DIM
	twb := totalAct + 64

	dKV, err := bh.D.Alloc(int64(2*kPlane) * 4)
	require.NoError(b, err)
	require.NoError(b, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

	scale := float32(1.0 / math.Sqrt(float64(fixtures.ATTN_HEAD_DIM)))
	kb := gprogram.NewProgramBuilder()
	kb.RMSNormBatched(offHiddenIn, uint64(wp.OffNorm), offNormIn, fixtures.ATTN_HIDDEN_DIM, 1e-6, 0, 1).
		QuantizedGEMV(offNormIn, uint64(wp.OffQ), offActQ, fixtures.ATTN_HIDDEN_DIM, int(qDim), gprogram.QUANT_Q_4_K).
		QuantizedGEMV(offNormIn, uint64(wp.OffK), offActK, fixtures.ATTN_HIDDEN_DIM, int(kvDim), gprogram.QUANT_Q_4_K).
		QuantizedGEMV(offNormIn, uint64(wp.OffV), offActV, fixtures.ATTN_HIDDEN_DIM, int(kvDim), gprogram.QUANT_Q_4_K).
		QKVNorm(offActQ, offActK, offActV, uint64(wp.OffQNorm), uint64(wp.OffKNorm), fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, 1e-6, 1).
		RoPEAdvanced(offActQ, offActK, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, gprogram.RoPEConfig{
			Mode: gprogram.RO_PE_NEO_X, RotaryDim: fixtures.ATTN_HEAD_DIM, ThetaBase: fixtures.ATTN_THETA,
		}).
		KVStore(offActK, offActV, 0, uint64(kPlane), fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, fixtures.ATTN_WINDOW_SIZE, true).
		FlashAttentionBatchedDecodeSplit(offActQ, 0, uint64(kPlane), offAttnOut, offPartials, 1, fixtures.ATTN_N_HEADS, fixtures.ATTN_NKV_HEADS, fixtures.ATTN_HEAD_DIM, scale, 0.0, fixtures.ATTN_WINDOW_SIZE).
		QuantizedGEMV(offAttnOut, uint64(wp.OffWo), offWoOut, int(qDim), fixtures.ATTN_HIDDEN_DIM, gprogram.QUANT_Q_4_K).
		ResidualAdd(offHiddenIn, offWoOut, offHiddenIn, fixtures.ATTN_HIDDEN_DIM, 1.0)
	prog, err := kb.Build()
	require.NoError(b, err)
	require.NoError(b, bh.RT.EnsureBuffers(twb))

	seed := make([]float32, totalAct)
	for i := range seed {
		seed[i] = 0.01 * float32(i%13-6)
	}
	require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(totalAct)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), totalAct*4)))

	st := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1}
	st.Pad[0] = uint32(totalAct)

	return &attnBlockRunner{
		bh: bh, wp: wp, dKV: dKV, prog: prog, st: st, twb: twb, groups: groups, offHiddenIn: offHiddenIn,
	}
}

func benchAttnBlock(b *testing.B) {
	a := setupAttnBlock(b)
	defer a.bh.Close()
	defer a.bh.D.Free(a.wp.Buf)
	defer a.bh.D.Free(a.dKV)

	for i := 0; i < 20; i++ {
		a.run(b)
	}

	qDim := uint64(fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM)
	kvDim := uint64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_HEAD_DIM)
	streamed := float64(fixtures.Q4KBytes(int(qDim), fixtures.ATTN_HIDDEN_DIM)) + float64(fixtures.Q4KBytes(int(kvDim), fixtures.ATTN_HIDDEN_DIM))*2 + float64(fixtures.Q4KBytes(fixtures.ATTN_HIDDEN_DIM, int(qDim)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		a.run(b)
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	b.ReportMetric(streamed/spi/1e9, "GB/s")
	b.ReportMetric(spi*1e3, "ms/layer")
}

func BenchmarkAttnBlock(b *testing.B) { benchAttnBlock(b) }
