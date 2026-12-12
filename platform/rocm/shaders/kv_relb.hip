#ifndef KV_RELB_HIP
#define KV_RELB_HIP

#include "common.hip"
#include "attention.hip"

// Loads four consecutive fp32 K/V values of one cached row.
// row: first float of the row read; d4: float4 index.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_relb_load4(const float* row, int d4) {
    return ((const float4*)row)[d4];
}

// Loads four consecutive values of one quantized cached row (dequantized as consumed).
// row: first block of the row read; d4: float4 index.
// Per-thread helper, no launch geometry.
template <typename BLK>
__device__ __forceinline__ float4 mg_relb_load4(const BLK* row, int d4) {
    return mg_attn_dequant4(row + (d4 >> 3), (d4 * 4) & 31);
}

// Batched split-KV decode attention with the Inkling 2 relative-position bias, partial pass: as flash_decode_partial_kernel, with score(q, s) = scale <q, k_s> + (d < extent ? <rel_q, relTable[d]> : 0), d = pos(q) - s. UNIT is 1 for fp32 rows (T = float) and 32 for quantized blocks (T = block type); the bias term is folded into the same 32-lane reduction as the dot product.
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

        const float4* qVec4 = (const float4*)(q + (size_t)bh * (size_t)hd);
        float relLane = ((int)simdLane < nRel) ? rel[(size_t)bh * (size_t)nRel + simdLane] : 0.0f;
        float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        size_t kvHeadStride = (circularWindow != 0u) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvSeqBase = (size_t)b * perSeq + ((size_t)kvHead * kvHeadStride) * (size_t)unitsPerRow;

        float m = -1e30f;
        float l = 0.0f;
        float oLocal[16];
#pragma unroll
        for (int i = 0; i < 16; i++) oLocal[i] = 0.0f;

        for (int s = s0; s < s1; s++) {
            int slot = (circularWindow != 0u) ? (s % (int)circularWindow) : s;
            const T* kRow = kCache + kvSeqBase + (size_t)slot * (size_t)unitsPerRow;
            const T* vRow = vCache + kvSeqBase + (size_t)slot * (size_t)unitsPerRow;

            float part = 0.0f;
            for (int d4 = (int)simdLane; d4 < hd4; d4 += 32) {
                part += mg_attn_dot4(qVec4[d4], mg_relb_load4(kRow, d4));
            }
            part *= scale;
            int dist = qPos - s;
            if (dist < extent && (int)simdLane < nRel) part += relLane * relTable[(size_t)dist * (size_t)nRel + simdLane];
            float score = mg_attn_simd_sum(part);

            float nm = fmaxf(m, score);
            float alpha = expf(m - nm);
            float beta = expf(score - nm);
            l = l * alpha + beta;
            m = nm;
#pragma unroll
            for (int i4 = 0; i4 < 4; i4++) {
                int d4 = (int)simdLane + i4 * 32;
                if (d4 >= hd4) continue;
                float4 vv = mg_relb_load4(vRow, d4);
                oLocal[i4 * 4 + 0] = oLocal[i4 * 4 + 0] * alpha + beta * vv.x;
                oLocal[i4 * 4 + 1] = oLocal[i4 * 4 + 1] * alpha + beta * vv.y;
                oLocal[i4 * 4 + 2] = oLocal[i4 * 4 + 2] * alpha + beta * vv.z;
                oLocal[i4 * 4 + 3] = oLocal[i4 * 4 + 3] * alpha + beta * vv.w;
            }
        }

        if (s0 >= s1) { m = -1e30f; l = 0.0f; }
        if (simdLane == 0) { pOut[0] = m; pOut[1] = l; }
#pragma unroll
        for (int i4 = 0; i4 < 4; i4++) {
            int d4 = (int)simdLane + i4 * 32;
            if (d4 >= hd4) continue;
            int dBase = d4 * 4;
            pOut[2 + dBase + 0] = oLocal[i4 * 4 + 0];
            pOut[2 + dBase + 1] = oLocal[i4 * 4 + 1];
            pOut[2 + dBase + 2] = oLocal[i4 * 4 + 2];
            pOut[2 + dBase + 3] = oLocal[i4 * 4 + 3];
        }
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
        const float sinkV = sinks[bh];

        float m = sinkV;
        for (unsigned int sp = 0; sp < nSplits; sp++) {
            m = fmaxf(m, base[(size_t)sp * (size_t)pstride + 0]);
        }
        float l = expf(sinkV - m);
        float acc[16];
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] = 0.0f;
        for (unsigned int sp = 0; sp < nSplits; sp++) {
            const float* p = base + (size_t)sp * (size_t)pstride;
            // An empty split (l = 0, past the row's own split count) adds exactly zero; skipping it saves its reads.
            if (p[1] == 0.0f) continue;
            float w = expf(p[0] - m);
            l += p[1] * w;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                int d = (int)simdLane + i * 32;
                if (d < hd) acc[i] += p[2 + d] * w;
            }
        }
        float inv = (l > 0.0f) ? (1.0f / l) : 1.0f;
        float* outRow = out + (size_t)bh * (size_t)hd;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            int d = (int)simdLane + i * 32;
            if (d < hd) outRow[d] = acc[i] * inv;
        }
    }
}

#endif // KV_RELB_HIP
