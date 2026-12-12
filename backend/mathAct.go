package backend

// Activation-dtype ops (plan platform-unification T6a, baseline/T6-design.md). A model with a half-precision fast path keeps its
// residual stream in fp32 and runs GEMMs / attention on "act" tensors: fp16 on the GPUs, fp32 on the CPU (no fp16 units there; the
// fp32 AVX2 GEMM is the fast path). The dtype is a PLATFORM property reported by ActivationDType, not a per-call argument: the
// ops below name the dtype of each buffer in their documentation ("f32" = float32, "act" = ActivationDType()), and a caller
// allocates act buffers with ActivationDType().Size() bytes per element. (A per-call DType would multiply every kernel by the
// dtype set without a consumer; the DType enum is the extension point if bf16 activations ever get one.)
//
// These ops are what the EmbeddingGemma 2 batched path (modelrunner/modalities/embed) used to launch as private "eg_*" kernels;
// they are general building blocks for any packed-varlen fp16 encoder: RMSNorm into act, fused residual RMSNorm, RoPE+QK-norm
// prep, tile attention (WMMA on gfx12), GEMM, gated activations, pooling, L2 normalisation.

// DType is an element type of a device buffer.
type DType int32

const (
	DTYPE_F32  DType = iota // float32
	DTYPE_F16               // IEEE binary16
	DTYPE_BF16              // bfloat16 (reserved)
)

// Size is the element size in bytes.
func (d DType) Size() int {
	if d == DTYPE_F32 {
		return 4
	}
	return 2
}

type actOps interface {
	// ActivationDType is the element type of "act" buffers on this platform: DTYPE_F16 on the GPUs, DTYPE_F32 on the CPU.
	ActivationDType() DType

	// CastToAct: out[i] = act(in[i] * scale), i < n. in f32, out act (fp16 conversion saturates at +-65504).
	CastToAct(ctx DriverContext, in, out DevicePtr, n int, scale float32) error

	// RMSNormToAct: out[r,:] = act(in[r,:] * rsqrt(mean(in[r,:]^2) + eps) * gamma), r < rows. in f32 [rows x dim], gamma f32 [dim]
	// (the "standard" form, gamma multiplies), out act.
	RMSNormToAct(ctx DriverContext, in, gamma, out DevicePtr, rows, dim int, eps float32) error

	// RMSNormAddToAct: resid[r,:] = (resid[r,:] + RMSNorm(in[r,:]) * gamma) * outScale, in place (f32), and, when out != nil,
	// out[r,:] = act(resid[r,:]) -- the sandwich-norm residual update plus the act copy for the next GEMM.
	RMSNormAddToAct(ctx DriverContext, in, gamma, resid, out DevicePtr, rows, dim int, eps, outScale float32) error

	// RoPEInvFreq: out[t] = theta^(-2t/headDim), t < headDim/2 (f32).
	RoPEInvFreq(ctx DriverContext, out DevicePtr, headDim int, theta float32) error

	// QKVPrep, in place on the fused rows qkv [tokens x (nHeads+2*nKVHeads)*headDim] (act): per (token, head) RMSNorm without
	// gain for v, with qGamma for q heads and kGamma for k heads (f32 [headDim]), then split-half (NeoX) RoPE for q and k with
	// positions pos[tokens] (int32) and invFreq (f32 [headDim/2]).
	QKVPrep(ctx DriverContext, qkv, qGamma, kGamma, pos, invFreq DevicePtr, tokens, nHeads, nKVHeads, headDim int, eps float32) error

	// GeGLUConcatAct: in [rows x 2*inter] = gate|up per row (act); out[r,i] = gelu_tanh(gate) * up (act, [rows x inter]).
	// inter must be a multiple of 8.
	GeGLUConcatAct(ctx DriverContext, in, out DevicePtr, rows, inter int) error

	// GeGLUAct: out[i] = gelu_tanh(a[i]) * b[i], i < n (all act; out may alias a).
	GeGLUAct(ctx DriverContext, a, b, out DevicePtr, n int) error

	// VarlenAttentionAct: bidirectional attention (scale 1) over packed q|k|v rows (act, [T x (nHeads+2*nKVHeads)*headDim]),
	// out act [T x nHeads*headDim]. The work is described by query tiles of up to 16 consecutive tokens of one sequence:
	// tileTok0[i] = first query token, tileCnt[i] = number of queries (0 = padding tile, skipped), tileSeqStart/tileSeqLen = the
	// tile's sequence (all int32 [tiles]). window > 0 limits attention to +-window tokens for sequences longer than window+1.
	// On the GPUs headDim must be 256 or 512 (WMMA, gfx12); other platforms/widths report an error.
	VarlenAttentionAct(ctx DriverContext, qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen DevicePtr, tiles, nHeads, nKVHeads, headDim, window int) error

	// GemmAct: out[m,n] = A[m,k] . W[n,k]^T with a, w act and fp32 accumulation; out is f32 when out32, else act. The vendor
	// library (hipBLAS / cuBLAS GemmEx) is a platform property; without it the platform's own tiled kernel runs.
	GemmAct(ctx DriverContext, a, w, out DevicePtr, m, n, k int, out32 bool) error

	// EmbeddingLookupScaled: out[r,:] = table[ids[r],:] * scale, r < rows (ids int32, table and out f32 [* x dim]).
	EmbeddingLookupScaled(ctx DriverContext, ids, table, out DevicePtr, rows, dim int, scale float32) error

	// SegmentMeanPool: out[s,:] = mean of the rows x[seqStart[s] .. seqStart[s]+seqLen[s]) (f32 rows [* x dim]); an empty
	// segment (seqLen == 0, padding of a bucketed batch) gives a zero row.
	SegmentMeanPool(ctx DriverContext, x, seqStart, seqLen, out DevicePtr, nSeq, dim int) error

	// SegmentMatMul: out[s,:] = a[s,:] . W^T for every segment s < nSeq with seqLen[s] != 0 (a f32 [nSeq x k], w f32 [n x k],
	// out f32 [nSeq x n]); skipped segments leave out untouched.
	SegmentMatMul(ctx DriverContext, a, w, out, seqLen DevicePtr, nSeq, n, k int) error

	// L2NormRows: x[r,:] /= ||x[r,:]|| in place (f32 [rows x dim]); a zero row stays zero.
	L2NormRows(ctx DriverContext, x DevicePtr, rows, dim int) error
}
