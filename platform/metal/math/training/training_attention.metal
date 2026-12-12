#include <metal_stdlib>
using namespace metal;

// Attention shape shared by the chunked-GEMM attention kernels (training_attention_gemm.metal does the
// score/output element-wise work around the batched products in training_gemm2.metal;
// trainer/ops/attention_gemm.go describes the whole pipeline). q, o are [T, nH*hd]; k, v are
// [T, nKV*hd]; lse is [T, nH]. window/bidir pick the visible keys of row i: causal j in
// [max(0, i-window+1), i] (window 0 = all), bidir j in [0, T).
// Reference: trainer/ops/attention.go; PyTorch autograd in trainer/ops/torch_test.go.
struct MgtAttShape {
    int T, nH, nKV, hd, window, bidir;
    float scale, cap;
};

// Half-open range [lo, hi) of keys visible to query row i.
// s: shape and masking parameters; i: query row; lo, hi: outputs, first key and one past the last key.
// Per-thread helper, no launch geometry.
inline void mgt_att_span(thread const MgtAttShape& s, int i, thread int* lo, thread int* hi) {
    if (s.bidir) { *lo = 0; *hi = s.T; return; }
    int l = 0;
    if (s.window > 0 && i - s.window + 1 > 0) l = i - s.window + 1;
    *lo = l;
    *hi = i + 1;
}

// Di = sum_c dO * O  per (row, head)
kernel void attn_bwd_delta_kernel(CF dO [[buffer(0)]], CF o [[buffer(1)]], DF delta [[buffer(2)]], KI hd [[buffer(3)]], MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * hd; // blockIdx.x = i * nH + h
    float s = 0.0f;
    for (int c = threadIdx.x; c < hd; c += blockDim.x) s += dO[base + c] * o[base + c];
    s = MGT_BLOCK_SUM(s);
    if (threadIdx.x == 0) delta[blockIdx.x] = s;
}
