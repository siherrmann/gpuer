#include <metal_stdlib>
using namespace metal;

// Scales (and optionally softcaps) a raw attention score. This file's kernels do the element-wise
// work that lies between the two training_gemm2.metal GEMMs forming S[h] = Q[h] K[kvh]^T (port of
// platform/rocm/shaders/training_attention_gemm.hip, its header documents the layout of S).
// raw: unscaled score; scale: 1/sqrt(hd); cap: softcap limit, 0 = none.
// Reference: trainer/ops/attention.go (the host op); parity test trainer/gpu TestDevOpsAttention.
inline float mgt_chunk_score(float raw, float scale, float cap) {
    float s = raw * scale;
    if (cap > 0.0f) s = cap * precise::tanh(s / cap);
    return s;
}

// grid (rows, nH), any block size. mode 0: forward (normalise, write lse); mode 1: P from the saved lse.
kernel void attn_chunk_softmax_kernel(CF S [[buffer(0)]], DF P [[buffer(1)]], DF lse [[buffer(2)]], CF seg [[buffer(3)]], KI T [[buffer(4)]],
                                      KI nH [[buffer(5)]], KI r0 [[buffer(6)]], KI k0 [[buffer(7)]], KI kr [[buffer(8)]],
                                      KI ld [[buffer(9)]], constant ulong& headStride [[buffer(10)]], KI window [[buffer(11)]],
                                      KI bidir [[buffer(12)]], KF scale [[buffer(13)]], KF cap [[buffer(14)]],
                                      KI mode [[buffer(15)]], KI useSeg [[buffer(16)]], MGT_IDS) {
    MGT_PART
    int ri = (int)blockIdx.x, h = (int)blockIdx.y;
    int i = r0 + ri;
    if (i >= T) return; // uniform per threadgroup: no thread of it reaches a barrier
    MgtAttShape sh = {T, nH, 1, 1, window, bidir, scale, cap};
    int lo, hi;
    mgt_att_span(sh, i, &lo, &hi);
    if (useSeg && !bidir) lo = max(lo, (int)seg[i]); // packed batch: a row sees only its own segment
    lo = max(lo, k0);
    hi = min(hi, k0 + kr);
    device const float* srow = S + (ulong)h * headStride + (ulong)ri * ld;
    device float* prow = P + (ulong)h * headStride + (ulong)ri * ld;
    float L;
    if (mode == 0) {
        float m = -INFINITY;
        for (int j = lo + (int)threadIdx.x; j < hi; j += (int)blockDim.x) m = max(m, mgt_chunk_score(srow[j - k0], scale, cap));
        m = MGT_BLOCK_MAX(m);
        float l = 0.0f;
        for (int j = lo + (int)threadIdx.x; j < hi; j += (int)blockDim.x) l += precise::exp(mgt_chunk_score(srow[j - k0], scale, cap) - m);
        l = MGT_BLOCK_SUM(l);
        L = m + precise::log(l);
        if (threadIdx.x == 0) lse[(ulong)i * nH + h] = L;
    } else {
        L = lse[(ulong)i * nH + h];
    }
    for (int j = k0 + (int)threadIdx.x; j < k0 + kr; j += (int)blockDim.x)
        prow[j - k0] = (j >= lo && j < hi) ? precise::exp(mgt_chunk_score(srow[j - k0], scale, cap) - L) : 0.0f;
}

// grid (rows, nH). dP is overwritten with dS = P * (dP - Di) * (cap ? 1 - (score/cap)^2 : 1) * scale.
kernel void attn_chunk_ds_kernel(CF S [[buffer(0)]], CF P [[buffer(1)]], DF dP [[buffer(2)]], CF delta [[buffer(3)]],
                                 KI T [[buffer(4)]], KI nH [[buffer(5)]], KI r0 [[buffer(6)]], KI k0 [[buffer(7)]],
                                 KI kr [[buffer(8)]], KI ld [[buffer(9)]], constant ulong& headStride [[buffer(10)]],
                                 KF scale [[buffer(11)]], KF cap [[buffer(12)]], MGT_IDS) {
    int ri = (int)blockIdx.x, h = (int)blockIdx.y;
    int i = r0 + ri;
    if (i >= T) return;
    ulong base = (ulong)h * headStride + (ulong)ri * ld;
    float Di = delta[(ulong)i * nH + h];
    for (int j = (int)threadIdx.x; j < kr; j += (int)blockDim.x) {
        float p = P[base + j];
        float g = p * (dP[base + j] - Di);
        if (cap > 0.0f && p != 0.0f) {
            float r = mgt_chunk_score(S[base + j], scale, cap) / cap;
            g *= 1.0f - r * r;
        }
        dP[base + j] = g * scale;
    }
}

// Learned attention sink (one logit per head in the softmax denominator, no value): after mode 0 of attn_chunk_softmax_kernel, fold the sink in:
// lse' = logaddexp(lse, sink[h]) and P *= exp(lse - lse'). Mode 1 (P from the saved lse) then needs nothing more. grid (rows, nH).
kernel void attn_sink_fix_kernel(DF P [[buffer(0)]], DF lse [[buffer(1)]], CF sinks [[buffer(2)]], KI T [[buffer(3)]], KI nH [[buffer(4)]],
                                 KI r0 [[buffer(5)]], KI kr [[buffer(6)]], KI ld [[buffer(7)]], constant ulong& headStride [[buffer(8)]], MGT_IDS) {
    int ri = (int)blockIdx.x, h = (int)blockIdx.y;
    int i = r0 + ri;
    if (i >= T) return;
    float L = lse[(ulong)i * nH + h];
    float z = sinks[h];
    float mx = max(L, z);
    float Ln = mx + precise::log(precise::exp(L - mx) + precise::exp(z - mx));
    float f = precise::exp(L - Ln);
    device float* prow = P + (ulong)h * headStride + (ulong)ri * ld;
    for (int j = (int)threadIdx.x; j < kr; j += (int)blockDim.x) prow[j] *= f;
    if (threadIdx.x == 0) lse[(ulong)i * nH + h] = Ln;
}
