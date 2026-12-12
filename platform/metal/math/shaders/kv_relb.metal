#include <metal_stdlib>
using namespace metal;

// The key policy of mg_fd_walk (attention.metal) for the relative-position bias: every key of the split is seen and
// lane i < nRel adds rel_q[i] * relTable[d][i], d = qPos - s, while d < extent (the walk sums the lanes with the dot
// product).
struct MgFdRelBiasKeys {
    device const float* table;
    float relLane;
    int qPos, extent, nRel;
    bool sees(int s) const { return true; }
    float bias(int s, uint lane) const {
        const int dist = qPos - s;
        return (dist < extent && (int)lane < nRel) ? relLane * table[(size_t)dist * (size_t)nRel + lane] : 0.0f;
    }
    bool masks() const { return false; }
};

// Batched split-KV decode attention with the Inkling 2 relative-position bias, partial pass: as flash_decode_partial_kernel, with score(q, s) = scale <q, k_s> + (d < extent ? <rel_q, relTable[d]> : 0), d = pos(q) - s. UNIT is 1 for fp32 rows (T = float) and 32 for quantized blocks (T = block type); the bias term is folded into the same simdgroup reduction as the dot product.
// The walk takes blocks of 4 keys at headDim 128, not mg_fd_walk's usual 8: a prefill tile runs a simdgroup per (row, head) through all its splits (relBiasGrid), so the dispatch is bound by instruction issue, and the bias loads of 8 keys cost more there than the larger block saves (Inkling 2 Mini, 512 rows: 36.2 ms at 4 keys, 39.6 ms at 8, 38.5 ms for the one-key walk before).
// q: [B, nHeads, headDim] f32 read; kCache, vCache: K/V rows read; partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 write; state: u32 state block read; rel: [B, nHeads, nRel] f32 read; relTable: [extent, nRel] f32 read; B, nHeads, nKVHeads, headDim: shape; windowSize: sliding window (0 = none); scale: score scale; circularWindow: ring length (0 = linear); nRel (<= 32), extent: bias table shape; seqPos: [B] i32 per-row positions; tgId, simdId, simdLane, numTGs, tgSize: thread position.
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, head, split) grid-strided.
template <typename T, int UNIT>
inline void mg_fd_partial_relb(
    device const float* q, device const T* kCache, device const T* vCache, device float* partials,
    device atomic_uint* state, device const float* rel, device const float* relTable,
    uint B, uint nHeads, uint nKVHeads, uint headDim, uint windowSize, float scale, uint circularWindow,
    int nRel, int extent, device const int* seqPos,
    uint tgId, uint simdId, uint simdLane, uint numTGs, uint tgSize)
{
    uint32_t tokenPos = atomic_load_explicit(state + 0, memory_order_relaxed);
    uint32_t maxSeqLen = atomic_load_explicit(state + 1, memory_order_relaxed);
    uint Tt = atomic_load_explicit(state + 13, memory_order_relaxed);
    if (Tt < 1u) Tt = 1u;
    int hd = (int)headDim;
    int hd4 = hd / 4;
    int unitsPerRow = hd / UNIT;
    uint pstride = headDim + 2u;
    int gqaRatio = (nKVHeads > 0) ? ((int)nHeads / (int)nKVHeads) : 1;
    if (gqaRatio < 1) gqaRatio = 1;

    size_t perSeq = (size_t)atomic_load_explicit(state + 12, memory_order_relaxed) / (size_t)UNIT;
    if (perSeq == 0) perSeq = (size_t)nKVHeads * (size_t)maxSeqLen * (size_t)unitsPerRow;

    uint simdGroupsPerTG = max(1u, tgSize / 32u);
    uint globalSimdId = tgId * simdGroupsPerTG + simdId;
    uint totalSimdGroups = max(1u, numTGs * simdGroupsPerTG);
    const uint nSplits = MG_FA_MAX_SPLITS;
    uint totalItems = B * max(1u, nHeads) * nSplits;

    for (uint item = globalSimdId; item < totalItems; item += totalSimdGroups) {
        uint sp = item % nSplits;
        uint bh = item / nSplits;
        uint bt = bh / nHeads;
        uint h = bh % nHeads;
        uint b = bt / Tt;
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
        device float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        size_t headStrideSlots = (circularWindow != 0) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvSeqBase = (size_t)b * perSeq + ((size_t)kvHead * headStrideSlots) * (size_t)unitsPerRow;

        float m, l;
        float4 o[4];
        const auto kv = mg_fd_kv(kCache + kvSeqBase, vCache + kvSeqBase, unitsPerRow);
        const MgFdRelBiasKeys keys = {relTable, relLane, qPos, extent, nRel};
        mg_fd_walk<4>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, 0.0f, simdLane, m, l, o);
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// Defines a relative-bias partial kernel over mg_fd_partial_relb for one KV row type (fp32 or a quantized block).
// q, kCache, vCache, partials, state, rel, relTable, B, nHeads, nKVHeads, headDim, windowSize, scale, softcap (unused), circularWindow, nRel, extent, seqPos: as mg_fd_partial_relb.
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, head, split) grid-strided.
#define MG_DEFINE_FD_PARTIAL_RELB(NAME, T, UNIT)                                                \
kernel void NAME(                                                                               \
    device const float* q [[buffer(0)]],                                                        \
    device const T* kCache [[buffer(1)]],                                                       \
    device const T* vCache [[buffer(2)]],                                                       \
    device float* partials [[buffer(3)]],                                                       \
    device atomic_uint* state [[buffer(4)]],                                                    \
    device const float* rel [[buffer(5)]],                                                      \
    device const float* relTable [[buffer(6)]],                                                 \
    constant uint32_t& B [[buffer(7)]],                                                         \
    constant uint32_t& nHeads [[buffer(8)]],                                                    \
    constant uint32_t& nKVHeads [[buffer(9)]],                                                  \
    constant uint32_t& headDim [[buffer(10)]],                                                  \
    constant uint32_t& windowSize [[buffer(11)]],                                               \
    constant float& scale [[buffer(12)]],                                                       \
    constant float& softcap [[buffer(13)]],                                                     \
    constant uint32_t& circularWindow [[buffer(14)]],                                           \
    constant uint32_t& nRel [[buffer(15)]],                                                     \
    constant uint32_t& extent [[buffer(16)]],                                                   \
    device const int* seqPos [[buffer(17)]],                                                    \
    uint tgId [[threadgroup_position_in_grid]],                                                 \
    uint simdId [[simdgroup_index_in_threadgroup]],                                             \
    uint simdLane [[thread_index_in_simdgroup]],                                                \
    uint numTGs [[threadgroups_per_grid]],                                                      \
    uint tgSize [[threads_per_threadgroup]])                                                    \
{                                                                                               \
    mg_fd_partial_relb<T, UNIT>(q, kCache, vCache, partials, state, rel, relTable, B, nHeads,   \
        nKVHeads, headDim, windowSize, scale, circularWindow, (int)nRel, (int)extent, seqPos,   \
        tgId, simdId, simdLane, numTGs, tgSize);                                                \
}

MG_DEFINE_FD_PARTIAL_RELB(flash_decode_partial_relb_kernel, float, 1)
MG_DEFINE_FD_PARTIAL_RELB(flash_decode_partial_relb_q8_0_kernel, mg_attn_blk_q8_0, 32)
MG_DEFINE_FD_PARTIAL_RELB(flash_decode_partial_relb_q4_1_kernel, mg_attn_blk_q4_1, 32)

// Flash-decode merge with one input-dependent sink logit per (row, head) (Inkling 2): out = sum_i p_i v_i / (sum_i p_i + exp(sink - m)).
// partials: split records read; out: [B, nHeads, headDim] f32 write; state: u32 state block (0 = tokenPos) read; sinks: [B, nHeads] f32 read; B, nHeads, headDim: shape; windowSize: sliding window (0 = none).
// Launch: 1D, one simdgroup per (row, head) grid-strided over the threadgroups; threadgroup size a multiple of 32.
kernel void flash_decode_merge_rsink_kernel(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    device atomic_uint* state [[buffer(2)]],
    device const float* sinks [[buffer(3)]],
    constant uint32_t& B [[buffer(4)]],
    constant uint32_t& nHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant uint32_t& windowSize [[buffer(7)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint numTGs [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint pstride = headDim + 2u;
    uint simdGroupsPerTG = max(1u, tgSize / 32u);
    uint globalSimdId = tgId * simdGroupsPerTG + simdId;
    uint totalSimdGroups = max(1u, numTGs * simdGroupsPerTG);
    const uint nSplits = MG_FA_MAX_SPLITS;
    uint totalBH = B * max(1u, nHeads);

    for (uint bh = globalSimdId; bh < totalBH; bh += totalSimdGroups) {
        device const float* base = partials + (size_t)(bh * nSplits) * (size_t)pstride;
        const float sinkV = sinks[bh];
        mg_fd_merge(base, pstride, (int)headDim, simdLane, out + (size_t)bh * (size_t)headDim, true, sinkV);
    }
}
