#ifndef TRAINING_ATTENTION_HIP
#define TRAINING_ATTENTION_HIP

#include "common.hip"
#include "training_norm.hip"

// Shape and masking parameters shared by the training attention kernels: T rows, nH query heads, nKV key/value heads, head width hd.
// Visible keys of row i: causal j in [max(0, i-window+1), i] (window 0 = all); bidir: j in [0, T). scale multiplies q.k; cap > 0 soft-caps the score as cap * tanh(score / cap).
struct MgtAttShape {
    int T, nH, nKV, hd, window, bidir;
    float scale, cap;
};

// Half-open range [lo, hi) of keys visible to query row i.
// s: shape and masking parameters; i: query row; lo, hi: outputs, first key and one past the last key.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mgt_att_span(const MgtAttShape& s, int i, int* lo, int* hi) {
    if (s.bidir) { *lo = 0; *hi = s.T; return; }
    int l = 0;
    if (s.window > 0 && i - s.window + 1 > 0) l = i - s.window + 1;
    *lo = l;
    *hi = i + 1;
}

// Attention backward row term Di = sum_c dO[i,h,c] * O[i,h,c] per (row, head); the backward recomputes probabilities as exp(score - lse) and needs Di.
// dO: [T*nH, hd] f32 read; o: [T*nH, hd] f32 read (forward output); delta: [T*nH] f32 write; hd: head width.
// Launch: T*nH blocks (blockIdx.x = i * nH + h), 128 threads per block.
extern "C" __global__ void attn_bwd_delta_kernel(const float* dO, const float* o, float* delta, int hd) {
    size_t base = (size_t)blockIdx.x * hd;
    float s = 0.0f;
    for (int c = threadIdx.x; c < hd; c += blockDim.x) s += dO[base + c] * o[base + c];
    s = mgt_block_sum(s);
    if (threadIdx.x == 0) delta[blockIdx.x] = s;
}

#endif // TRAINING_ATTENTION_HIP
