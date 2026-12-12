#ifndef KV_RELB_HIP
#define KV_RELB_HIP

#include "common.hip"
#include "attention.hip"

// The key policy of mg_fd_walk (attention) for the relative-position bias: every key of the split is seen and lane
// i < nRel adds rel_q[i] * relTable[d][i], d = qPos - s, while d < extent (the walk sums the lanes with the dot product).
// table: [extent, nRel] f32; relLane: this lane's rel_q entry; qPos, extent, nRel: the row's position and the table shape.
struct MgFdRelBiasKeys {
    const float* table;
    float relLane;
    int qPos, extent, nRel;
    __device__ __forceinline__ bool sees(int s) const { return true; }
    __device__ __forceinline__ float bias(int s, unsigned int lane) const {
        const int dist = qPos - s;
        return (dist < extent && (int)lane < nRel) ? relLane * table[(size_t)dist * (size_t)nRel + lane] : 0.0f;
    }
    __device__ __forceinline__ bool masks() const { return false; }
};

// Batched split-KV decode attention with the Inkling 2 relative-position bias, partial pass: as flash_decode_partial_kernel, with score(q, s) = scale <q, k_s> + (d < extent ? <rel_q, relTable[d]> : 0), d = pos(q) - s. UNIT is 1 for fp32 rows (T = float) and 32 for quantized blocks (T = block type); the bias term is folded into the same 32-lane reduction as the dot product. The walk takes blocks of 4 keys at headDim 128 (mg_fd_walk<4>): relBiasGrid runs a group per (row, head) through all its splits, so the bias loads of larger blocks cost more than they save.
// q: [B, nHeads, headDim] f32 read; kCache, vCache: K/V rows read; partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 write; state: u32 state block read; rel: [B, nHeads, nRel] f32 read; relTable: [extent, nRel] f32 read; pB, pNHeads, pNKVHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none); pScale: score scale; pSoftcap: unused (0); pCircularWindow: ring length (0 = linear); pNRel (<= 32), pExtent: bias table shape; seqPos: [B] i32 per-row positions.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
template <typename T, int UNIT>
__device__ __forceinline__ void mg_fd_partial_relb(
    const float* q, const T* kCache, const T* vCache, float* partials,
    const unsigned int* state, const float* rel, const float* relTable,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pNRel, const unsigned int* pExtent,
    const int* seqPos
) {
    unsigned int B = *pB, nHeads = *pNHeads, nKVHeads = *pNKVHeads, headDim = *pHeadDim, windowSize = *pWindowSize;
    float scale = *pScale;
    unsigned int circularWindow = *pCircularWindow;
    int nRel = (int)*pNRel, extent = (int)*pExtent;
    unsigned int tokenPos = state[0];
    unsigned int maxSeqLen = state[1];
    unsigned int Tt = state[13];
    if (Tt < 1u) Tt = 1u;
    int hd = (int)headDim;
    int hd4 = hd / 4;
    int unitsPerRow = hd / UNIT;
    unsigned int pstride = headDim + 2u;
    int gqaRatio = (nKVHeads > 0) ? ((int)nHeads / (int)nKVHeads) : 1;
    if (gqaRatio < 1) gqaRatio = 1;

    size_t perSeq = (size_t)state[12] / (size_t)UNIT;
    if (perSeq == 0) perSeq = (size_t)nKVHeads * (size_t)maxSeqLen * (size_t)unitsPerRow;

    unsigned int simdLane = threadIdx.x & 31u;
    unsigned int simdGroupsPerTG = mg_attn_umax(1u, blockDim.x / 32u);
    unsigned int globalSimdId = blockIdx.x * simdGroupsPerTG + (threadIdx.x >> 5);
    unsigned int totalSimdGroups = mg_attn_umax(1u, gridDim.x * simdGroupsPerTG);
    const unsigned int nSplits = MG_FA_MAX_SPLITS;
    unsigned int totalItems = B * mg_attn_umax(1u, nHeads) * nSplits;

    for (unsigned int item = globalSimdId; item < totalItems; item += totalSimdGroups) {
        unsigned int sp = item % nSplits;
        unsigned int bh = item / nSplits;
        unsigned int bt = bh / nHeads;
        unsigned int h = bh % nHeads;
        unsigned int b = bt / Tt;
        int kvHead = (int)h / gqaRatio;

        int qPos = seqPos ? seqPos[bt] : (int)tokenPos;
        int seqLen = qPos + 1;
        int sStart = ((int)windowSize > 0 && seqLen > (int)windowSize) ? (seqLen - (int)windowSize) : 0;
        int spanB = seqLen - sStart;
        if (spanB < 1) spanB = 1;
        int chunk = mg_fd_row_chunk(spanB);
        int s0 = sStart + (int)sp * chunk;
        int s1 = min(s0 + chunk, seqLen);

        float relLane = ((int)simdLane < nRel) ? rel[(size_t)bh * (size_t)nRel + simdLane] : 0.0f;
        float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        size_t kvHeadStride = (circularWindow != 0u) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvSeqBase = (size_t)b * perSeq + ((size_t)kvHead * kvHeadStride) * (size_t)unitsPerRow;

        float m, l;
        float4 o[4];
        const auto kv = mg_fd_kv(kCache + kvSeqBase, vCache + kvSeqBase, unitsPerRow);
        const MgFdRelBiasKeys keys = {relTable, relLane, qPos, extent, nRel};
        mg_fd_walk<4>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, 0.0f, simdLane, m, l, o);
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// Relative-bias partial pass over the fp32 KV pool; scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// q, kCache, vCache, partials, state, rel, relTable, pB, pNHeads, pNKVHeads, pHeadDim, pWindowSize, pScale, pSoftcap, pCircularWindow, pNRel, pExtent, seqPos: as mg_fd_partial_relb.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_relb_kernel(
    const float* q, const float* kCache, const float* vCache, float* partials,
    const unsigned int* state, const float* rel, const float* relTable,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pNRel, const unsigned int* pExtent,
    const int* seqPos
) {
    mg_fd_partial_relb<float, 1>(q, kCache, vCache, partials, state, rel, relTable, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, pNRel, pExtent, seqPos);
}

// q8_0 twin of flash_decode_partial_relb_kernel: K/V read from quantized blocks.
// Arguments as flash_decode_partial_relb_kernel with q8_0 block caches.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_relb_q8_0_kernel(
    const float* q, const mg_attn_blk_q8_0* kCache, const mg_attn_blk_q8_0* vCache, float* partials,
    const unsigned int* state, const float* rel, const float* relTable,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pNRel, const unsigned int* pExtent,
    const int* seqPos
) {
    mg_fd_partial_relb<mg_attn_blk_q8_0, 32>(q, kCache, vCache, partials, state, rel, relTable, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, pNRel, pExtent, seqPos);
}

// q4_1 twin of flash_decode_partial_relb_kernel: K/V read from quantized blocks.
// Arguments as flash_decode_partial_relb_kernel with q4_1 block caches.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_relb_q4_1_kernel(
    const float* q, const mg_attn_blk_q4_1* kCache, const mg_attn_blk_q4_1* vCache, float* partials,
    const unsigned int* state, const float* rel, const float* relTable,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pNRel, const unsigned int* pExtent,
    const int* seqPos
) {
    mg_fd_partial_relb<mg_attn_blk_q4_1, 32>(q, kCache, vCache, partials, state, rel, relTable, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, pNRel, pExtent, seqPos);
}

// Flash-decode merge with one input-dependent sink logit per (row, head) (Inkling 2): out = sum_i p_i v_i / (sum_i p_i + exp(sink - m)).
// partials: split records read; out: [B, nHeads, headDim] f32 write; state: u32 state block (0 = tokenPos) read; sinks: [B, nHeads] f32 read; pB, pNHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none).
// Launch: 1D, one 32-lane group per (row, head) grid-strided over the blocks; block size a multiple of 32.
extern "C" __global__ void flash_decode_merge_rsink_kernel(
    const float* partials, float* out, const unsigned int* state, const float* sinks,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pHeadDim, const unsigned int* pWindowSize
) {
    unsigned int B = *pB, nHeads = *pNHeads, headDim = *pHeadDim;
    int hd = (int)headDim;
    unsigned int pstride = headDim + 2u;

    unsigned int simdLane = threadIdx.x & 31u;
    unsigned int simdGroupsPerTG = mg_attn_umax(1u, blockDim.x / 32u);
    unsigned int globalSimdId = blockIdx.x * simdGroupsPerTG + (threadIdx.x >> 5);
    unsigned int totalSimdGroups = mg_attn_umax(1u, gridDim.x * simdGroupsPerTG);
    const unsigned int nSplits = MG_FA_MAX_SPLITS;
    unsigned int totalBH = B * mg_attn_umax(1u, nHeads);

    for (unsigned int bh = globalSimdId; bh < totalBH; bh += totalSimdGroups) {
        const float* base = partials + (size_t)(bh * nSplits) * (size_t)pstride;
        mg_fd_merge(base, pstride, hd, simdLane, out + (size_t)bh * (size_t)hd, true, sinks[bh]);
    }
}

#endif // KV_RELB_HIP
