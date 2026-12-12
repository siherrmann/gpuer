#ifndef TRAINING_ATTENTION_GEMM_HIP
#define TRAINING_ATTENTION_GEMM_HIP

#include "common.hip"
#include "training_norm.hip"
#include "training_attention.hip"

// Attention score after scaling and optional soft-cap: s = raw * scale, then cap * tanh(s / cap) when cap > 0.
// raw: raw q.k product; scale: score scale; cap: soft-cap, <= 0 disables.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_chunk_score(float raw, float scale, float cap) {
    float s = raw * scale;
    if (cap > 0.0f) s = cap * tanhf(s / cap);
    return s;
}

// Softmax of one chunk of score rows: P = softmax(score) over the visible keys (mode 0, also writes lse) or P = exp(score - lse) from a saved lse (mode 1, backward recomputation).
// S holds the raw scores per head as CR rows of ld floats for keys [k0, k0 + kr); row ri is query row i = r0 + ri. Visible keys follow mgt_att_span, optionally clipped to the packed-batch segment start seg[i].
// S: [nH, headStride] f32 read; P: [nH, headStride] f32 write (may alias S); lse: [T, nH] f32 write (mode 0) or read (mode 1); seg: [T] f32 segment start per row (read when useSeg); T: rows; nH: heads; r0: first query row of the chunk; k0: first key of the chunk; kr: keys in the chunk; ld: row stride in floats; headStride: per-head stride in floats; window: sliding window (0 = all); bidir: bidirectional; scale: score scale; cap: soft-cap (<= 0 off); mode: 0 forward, 1 from lse; useSeg: nonzero to honour seg.
// Launch: grid (chunk rows, nH), any block size (256 used); blockIdx.x = ri, blockIdx.y = head.
extern "C" __global__ void attn_chunk_softmax_kernel(const float* S, float* P, float* lse, const float* seg, int T, int nH, int r0, int k0, int kr, int ld,
                                                      size_t headStride, int window, int bidir, float scale, float cap, int mode, int useSeg) {
    int ri = blockIdx.x, h = blockIdx.y;
    int i = r0 + ri;
    if (i >= T) return;
    MgtAttShape sh = {T, nH, 1, 1, window, bidir, scale, cap};
    int lo, hi;
    mgt_att_span(sh, i, &lo, &hi);
    if (useSeg && !bidir) lo = max(lo, (int)seg[i]); // packed batch: a row sees only its own segment
    lo = max(lo, k0);
    hi = min(hi, k0 + kr);
    const float* srow = S + (size_t)h * headStride + (size_t)ri * ld;
    float* prow = P + (size_t)h * headStride + (size_t)ri * ld;
    float L;
    if (mode == 0) {
        float m = -INFINITY;
        for (int j = lo + threadIdx.x; j < hi; j += blockDim.x) m = fmaxf(m, mgt_chunk_score(srow[j - k0], scale, cap));
        m = mgt_block_max(m);
        float l = 0.0f;
        for (int j = lo + threadIdx.x; j < hi; j += blockDim.x) l += expf(mgt_chunk_score(srow[j - k0], scale, cap) - m);
        l = mgt_block_sum(l);
        L = m + logf(l);
        if (threadIdx.x == 0) lse[(size_t)i * nH + h] = L;
    } else {
        L = lse[(size_t)i * nH + h];
    }
    for (int j = k0 + threadIdx.x; j < k0 + kr; j += blockDim.x)
        prow[j - k0] = (j >= lo && j < hi) ? expf(mgt_chunk_score(srow[j - k0], scale, cap) - L) : 0.0f;
}

// Softmax backward of one chunk, in place on dP: dS = P * (dP - Di) * (cap ? 1 - (score/cap)^2 : 1) * scale.
// S: [nH, headStride] f32 read (raw scores); P: [nH, headStride] f32 read; dP: [nH, headStride] f32 read-modify-write (becomes dS); delta: [T, nH] f32 read (Di); T: rows; nH: heads; r0: first query row; k0: first key (unused); kr: keys in the chunk; ld: row stride in floats; headStride: per-head stride in floats; scale: score scale; cap: soft-cap (<= 0 off).
// Launch: grid (chunk rows, nH), 256 threads per block; blockIdx.x = ri, blockIdx.y = head.
extern "C" __global__ void attn_chunk_ds_kernel(const float* S, const float* P, float* dP, const float* delta, int T, int nH, int r0,
                                                 int k0, int kr, int ld, size_t headStride, float scale, float cap) {
    int ri = blockIdx.x, h = blockIdx.y;
    int i = r0 + ri;
    if (i >= T) return;
    size_t base = (size_t)h * headStride + (size_t)ri * ld;
    float Di = delta[(size_t)i * nH + h];
    for (int j = threadIdx.x; j < kr; j += blockDim.x) {
        float p = P[base + j];
        float g = p * (dP[base + j] - Di);
        if (cap > 0.0f && p != 0.0f) {
            float r = mgt_chunk_score(S[base + j], scale, cap) / cap;
            g *= 1.0f - r * r;
        }
        dP[base + j] = g * scale;
    }
}

// Learned attention sink (one logit per head in the softmax denominator, no value): run after attn_chunk_softmax_kernel mode 0 to fold it in, lse' = logaddexp(lse, sink[h]) and P *= exp(lse - lse'). Mode 1 then needs nothing more.
// P: [nH, headStride] f32 read-modify-write; lse: [T, nH] f32 read-modify-write; sinks: [nH] f32 read; T: rows; nH: heads; r0: first query row; kr: keys in the chunk; ld: row stride in floats; headStride: per-head stride in floats.
// Launch: grid (chunk rows, nH), 256 threads per block; blockIdx.x = ri, blockIdx.y = head.
extern "C" __global__ void attn_sink_fix_kernel(float* P, float* lse, const float* sinks, int T, int nH, int r0, int kr, int ld, size_t headStride) {
    int ri = blockIdx.x, h = blockIdx.y;
    int i = r0 + ri;
    if (i >= T) return;
    float L = lse[(size_t)i * nH + h];
    float z = sinks[h];
    float mx = fmaxf(L, z);
    float Ln = mx + logf(expf(L - mx) + expf(z - mx));
    float f = expf(L - Ln);
    float* prow = P + (size_t)h * headStride + (size_t)ri * ld;
    for (int j = threadIdx.x; j < kr; j += blockDim.x) prow[j] *= f;
    if (threadIdx.x == 0) lse[(size_t)i * nH + h] = Ln;
}

#endif // TRAINING_ATTENTION_GEMM_HIP
