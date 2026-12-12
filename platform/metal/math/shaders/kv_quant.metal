#include <metal_stdlib>
using namespace metal;

struct mg_attn_blk_q8_0 {
    float scale;
    char qs[32];
};
struct mg_attn_blk_q4_1 {
    float d;
    float m;
    uchar qs[16];
};

// Quantizes one 32-float block to q8_0 (scale = amax / 127, round half away from zero): the 32 lanes of the simdgroup each hold one element.
// val: this lane's element; lane: simdgroup lane 0..31; out: block write.
// Helper for one simdgroup, no launch geometry.
inline void mg_attn_store_block(float val, uint lane, device mg_attn_blk_q8_0* out) {
    float amax = simd_max(fabs(val));
    // precise:: because the library is built with fast math: an approximate divide moves the reciprocal by an ulp
    // and flips values sitting on an exact .5 tie to the other integer, so a handful of the pool's bytes came out
    // one step off the host quantizer (3 to 173 of 1.2 M). Same reason as the quantiser in quantization.metal.
    float scale = precise::divide(amax, 127.0f);
    float inv = (scale > 0.0f) ? precise::divide(1.0f, scale) : 0.0f;
    int q = (int)round(val * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    out->qs[lane] = (char)q;
    if (lane == 0) out->scale = scale;
}

// Dequantizes four consecutive q8_0 values starting at element o of the block.
// b: block read; o: first element, multiple of 4.
// Per-thread helper, no launch geometry.
inline float4 mg_attn_dequant4(device const mg_attn_blk_q8_0* b, int o) {
    float s = b->scale;
    return float4((float)b->qs[o + 0] * s, (float)b->qs[o + 1] * s,
                  (float)b->qs[o + 2] * s, (float)b->qs[o + 3] * s);
}

// Quantizes one 32-float block to q4_1 (d = (max - min) / 15, min; element 2i in the low nibble of byte i, 2i + 1 in the high nibble): the 32 lanes of the simdgroup each hold one element.
// val: this lane's element; lane: simdgroup lane 0..31; out: block write.
// Helper for one simdgroup, no launch geometry.
inline void mg_attn_store_block(float val, uint lane, device mg_attn_blk_q4_1* out) {
    float mn = simd_min(val);
    float mx = simd_max(val);
    // d as a multiply by the folded constant and inv as a precise reciprocal, which is exactly what the host
    // quantiser does; a precise::divide here instead would move d by an ulp and flip .5 ties the other way.
    float d = (mx - mn) * (1.0f / 15.0f);
    float inv = (d > 0.0f) ? precise::divide(1.0f, d) : 0.0f;
    int q = (int)round((val - mn) * inv);
    q = q < 0 ? 0 : (q > 15 ? 15 : q);
    uint pair = (uint)q | ((uint)simd_shuffle_down(q, (ushort)1) << 4);
    if ((lane & 1u) == 0u) out->qs[lane >> 1] = (uchar)pair;
    if (lane == 0u) { out->d = d; out->m = mn; }
}

// Dequantizes four consecutive q4_1 values starting at element o of the block.
// b: block read; o: first element, multiple of 4.
// Per-thread helper, no launch geometry.
inline float4 mg_attn_dequant4(device const mg_attn_blk_q4_1* b, int o) {
    float d = b->d, m = b->m;
    uint b0 = b->qs[o >> 1];
    uint b1 = b->qs[(o >> 1) + 1];
    return float4((float)(b0 & 0xFu) * d + m, (float)((b0 >> 4) & 0xFu) * d + m,
                  (float)(b1 & 0xFu) * d + m, (float)((b1 >> 4) & 0xFu) * d + m);
}

// Quantizes row `row` of the dispatch into slot `pos` of the sequence region starting at block regBlk; every lane of the simdgroup takes part (the block quantizers use simdgroup reductions) and an out-of-range slot skips uniformly.
// newK, newV: f32 source rows read; kCache, vCache: quantized KV blocks write; rowStride: floats per row; h: kv head; headDim: head width; bph: blocks per head; blkInHead: block within the head; headSlots: slots per head; ring, windowSize: ring mode and length; row: source row; regBlk: first block of the sequence region; pos: position; lane: simdgroup lane.
// Helper for one simdgroup, no launch geometry.
template <typename BLK>
inline void mg_kv_store_row_q(
    device const float* newK, device const float* newV, device BLK* kCache, device BLK* vCache,
    size_t rowStride, uint h, uint headDim, uint bph, uint blkInHead, int headSlots, bool ring, uint windowSize,
    int row, size_t regBlk, int pos, uint lane)
{
    int slot = ring ? (pos % (int)windowSize) : pos;
    if (slot < 0 || slot >= headSlots) return;
    size_t dstBlk = regBlk + ((size_t)h * (size_t)headSlots + (size_t)slot) * (size_t)bph + blkInHead;
    size_t src = (size_t)row * rowStride + (size_t)h * (size_t)headDim + (size_t)blkInHead * 32u + lane;
    mg_attn_store_block(newK[src], lane, kCache + dstBlk);
    mg_attn_store_block(newV[src], lane, vCache + dstBlk);
}

// Quantizes one 32-float block per (kv head, block of its head dim) for every row of the dispatch; tgp.y splits the rows (rows write different slots). Row modes as in kv_store_kernel: activeBatch <= 1 stores one token at state[0]; flags & 2 (batched decode) maps row bt to sequence bt / T at position seqPos[bt] (tree rows: slot seqPos[activeBatch + bt]); otherwise consecutive positions of one sequence.
// newK, newV: [activeBatch, nKVHeads, headDim] f32 read; kCache, vCache: quantized KV blocks write; state: u32 state block read; nKVHeads, headDim: shape; windowSize: ring length (0 = none); flags: store flags; seqPos: [activeBatch] i32 positions or null; tgp, tgDim: threadgroup position and grid size; lane: simdgroup lane.
// Launch: see MG_DEFINE_KV_STORE_Q.
template <typename BLK>
inline void mg_kv_store_batched_q(
    device const float* newK, device const float* newV, device BLK* kCache, device BLK* vCache,
    device const uint32_t* state, uint nKVHeads, uint headDim, uint windowSize, uint flags,
    device const int* seqPos, uint2 tgp, uint2 tgDim, uint lane)
{
    const uint bph = headDim / 32u;
    const uint groupIdx = tgp.x;
    if (groupIdx >= nKVHeads * bph) return; // uniform per threadgroup
    const uint h = groupIdx / bph;
    const uint blkInHead = groupIdx % bph;
    const int tokenPos = state ? (int)state[0] : 0;
    const int maxSeqLen = state ? (int)state[1] : 4096;
    const int activeBatch = state ? (int)state[3] : 1;
    const bool circular = (flags & 1u) != 0u;
    const size_t rowStride = (size_t)nKVHeads * (size_t)headDim;
    // Ring mode: windowSize is the ring length R; heads stride by R slots.
    const bool ring = ((int)windowSize > 0 && circular);
    const int headSlots = ring ? (int)windowSize : maxSeqLen;

    if (activeBatch <= 1) {
        if (tgp.y == 0) {
            mg_kv_store_row_q<BLK>(newK, newV, kCache, vCache, rowStride, h, headDim, bph, blkInHead, headSlots, ring, windowSize,
                                   0, 0, tokenPos, lane);
        }
    } else if ((flags & 2u) != 0u) {
        const size_t perSeqBlk = (state ? (size_t)state[12] : 0) / 32u;
        int Tt = state ? (int)state[13] : 1;
        if (Tt < 1) Tt = 1;
        // tree verification (state[14]): the KV slot is seqPos[activeBatch + bt], the position seqPos[bt]
        const bool treeRow = state && state[14] != 0u && seqPos;
        for (int bt = (int)tgp.y; bt < activeBatch; bt += (int)tgDim.y) {
            const int posBt = treeRow ? seqPos[activeBatch + bt] : (seqPos ? seqPos[bt] : tokenPos);
            // A row at a negative position is padding and stores nothing; see the fp32 store in kv_cache.metal.
            if (seqPos && posBt < 0) continue;
            mg_kv_store_row_q<BLK>(newK, newV, kCache, vCache, rowStride, h, headDim, bph, blkInHead, headSlots, ring, windowSize,
                                   bt, (size_t)(bt / Tt) * perSeqBlk, posBt, lane);
        }
    } else {
        for (int b = (int)tgp.y; b < activeBatch; b += (int)tgDim.y) {
            mg_kv_store_row_q<BLK>(newK, newV, kCache, vCache, rowStride, h, headDim, bph, blkInHead, headSlots, ring, windowSize,
                                   b, 0, tokenPos + b, lane);
        }
    }
}

// Defines kv_store_<fmt>_kernel (eager launch) over mg_kv_store_batched_q, one per quantized KV format; binding as kv_store_kernel with block-typed caches.
// newK, newV: [activeBatch, nKVHeads, headDim] f32 read; kCache, vCache: quantized KV blocks write; state: u32 state block read; nKVHeads, headDim: shape; windowSize: ring length (0 = none); flags: store flags; seqPos: [activeBatch] i32 positions or null.
// Launch: 2D, (nKVHeads * headDim / 32, row groups) threadgroups of 32 threads; tgp.x = (kv head, block), tgp.y splits the rows.
#define MG_DEFINE_KV_STORE_Q(NAME, BLK)                                                         \
kernel void NAME(                                                                               \
    device const float* newK [[buffer(0)]],                                                     \
    device const float* newV [[buffer(1)]],                                                     \
    device BLK* kCache [[buffer(2)]],                                                           \
    device BLK* vCache [[buffer(3)]],                                                           \
    device const uint32_t* state [[buffer(4)]],                                                 \
    constant uint32_t& nKVHeads [[buffer(5)]],                                                  \
    constant uint32_t& headDim [[buffer(6)]],                                                   \
    constant uint32_t& windowSize [[buffer(7)]],                                                \
    constant uint32_t& flags [[buffer(8)]],                                                     \
    device const int* seqPos [[buffer(9)]],                                                     \
    uint2 tgp [[threadgroup_position_in_grid]],                                                 \
    uint2 tgDim [[threadgroups_per_grid]],                                                      \
    uint lane [[thread_index_in_simdgroup]]                                                     \
) {                                                                                             \
    mg_kv_store_batched_q<BLK>(newK, newV, kCache, vCache, state, nKVHeads, headDim, windowSize, \
                               flags, seqPos, tgp, tgDim, lane);                                \
}

MG_DEFINE_KV_STORE_Q(kv_store_q8_0_kernel, mg_attn_blk_q8_0)
MG_DEFINE_KV_STORE_Q(kv_store_q4_1_kernel, mg_attn_blk_q4_1)

// The quantised KV rows of one (sequence, KV head) for mg_fd_walk (attention.metal): k and v point at slot 0's first
// block, bph blocks per slot; a float4 is dequantised as it is read.
template <typename BLK>
struct MgFdKVQ {
    device const BLK* k;
    device const BLK* v;
    int bph;
    float4 key(int slot, int d4) const { return mg_attn_dequant4(k + (size_t)slot * (size_t)bph + (d4 >> 3), (d4 * 4) & 31); }
    float4 val(int slot, int d4) const { return mg_attn_dequant4(v + (size_t)slot * (size_t)bph + (d4 >> 3), (d4 * 4) & 31); }
};

// The K/V accessor of mg_fd_walk for one cache row type: fp32 rows of unitsPerRow floats, or quantised rows of
// unitsPerRow blocks; k and v point at slot 0 of the (sequence, KV head).
// Per-thread helpers, no launch geometry.
inline MgFdKVF32 mg_fd_kv(device const float* k, device const float* v, int unitsPerRow) {
    return MgFdKVF32{k, v, unitsPerRow};
}
template <typename BLK>
inline MgFdKVQ<BLK> mg_fd_kv(device const BLK* k, device const BLK* v, int unitsPerRow) {
    return MgFdKVQ<BLK>{k, v, unitsPerRow};
}

// flash_decode_partial_kernel (attention.metal) with K/V read from quantized blocks, dequantized per float4 as consumed.
// Arguments as in the MG_DEFINE_FD_PARTIAL_Q kernels; tgId..tgSize: threadgroup, simdgroup and lane ids and launch dimensions.
// Launch: see MG_DEFINE_FD_PARTIAL_Q.
template <typename BLK>
inline void mg_fd_partial_q(
    device const float* q, device const BLK* kCache, device const BLK* vCache, device float* partials,
    device atomic_uint* state, uint B, uint nHeads, uint nKVHeads, uint headDim, uint windowSize,
    float scale, float softcap, uint circularWindow, device const int* seqPos,
    uint tgId, uint simdId, uint simdLane, uint numTGs, uint tgSize)
{
    uint32_t tokenPos = atomic_load_explicit(state + 0, memory_order_relaxed);
    uint32_t maxSeqLen = atomic_load_explicit(state + 1, memory_order_relaxed);
    uint T = atomic_load_explicit(state + 13, memory_order_relaxed);
    if (T < 1u) T = 1u;
    int hd = (int)headDim;
    int hd4 = hd / 4;
    int bph = hd / 32;
    uint pstride = headDim + 2u;
    int gqaRatio = (nKVHeads > 0) ? ((int)nHeads / (int)nKVHeads) : 1;
    if (gqaRatio < 1) gqaRatio = 1;

    size_t perSeqBlk = (size_t)atomic_load_explicit(state + 12, memory_order_relaxed) / 32u;
    if (perSeqBlk == 0) perSeqBlk = (size_t)nKVHeads * (size_t)maxSeqLen * (size_t)bph;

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
        uint b = bt / T;
        int kvHead = (int)h / gqaRatio;

        int seqLen = (seqPos ? seqPos[bt] : (int)tokenPos) + 1;
        int sStart = ((int)windowSize > 0 && seqLen > (int)windowSize) ? (seqLen - (int)windowSize) : 0;
        // Tree verification (state[14] != 0): seqPos holds five arrays of B entries -- position, KV slot, ancestor mask
        // (slots 0-31), mask (slots 32-63), tile base slot (see flash_decode_partial_kernel).
        int sEnd = seqLen;
        int tBase = 0;
        uint mLo = 0u, mHi = 0u;
        const bool treeRow = (atomic_load_explicit(state + 14, memory_order_relaxed) != 0u) && (seqPos != nullptr);
        if (treeRow) {
            mLo = (uint)seqPos[2 * B + bt];
            mHi = (uint)seqPos[3 * B + bt];
            tBase = seqPos[4 * B + bt];
            sEnd = mg_tree_row_end(tBase, mLo, mHi);
        }
        int spanB = sEnd - sStart;
        if (spanB < 1) spanB = 1;
        int chunk = mg_fd_row_chunk(spanB);

        int s0 = sStart + (int)sp * chunk;
        int s1 = min(s0 + chunk, sEnd);

        device float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        // circularWindow carries the ring length R (0 = linear); heads stride by R slots.
        size_t kvHeadStride = (circularWindow != 0u) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvBlkBase = (size_t)b * perSeqBlk + ((size_t)kvHead * kvHeadStride) * (size_t)bph;

        float m, l;
        float4 o[4];
        const MgFdKVQ<BLK> kv = mg_fd_kv(kCache + kvBlkBase, vCache + kvBlkBase, bph);
        const MgFdTreeKeys keys = {treeRow, tBase, mLo, mHi};
        mg_fd_walk<8>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, softcap, simdLane, m, l, o);
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// Defines flash_decode_partial_<fmt>_kernel (eager launch) over mg_fd_partial_q, one per quantized KV format; binding identical to flash_decode_partial_kernel (attention.metal).
// q: [B, nHeads, headDim] f32 read; kCache, vCache: quantized KV blocks read; partials: split records write; state: u32 state block read; B, nHeads, nKVHeads, headDim: shape; windowSize: sliding window (0 = none); scale: score scale; softcap: tanh cap (<= 0 = none); circularWindow: ring length (0 = linear); seqPos: [B] i32 per-row positions (tree rows: five arrays of B) or null.
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, head, split).
#define MG_DEFINE_FD_PARTIAL_Q(NAME, BLK)                                                       \
kernel void NAME(                                                                               \
    device const float* q [[buffer(0)]],                                                        \
    device const BLK* kCache [[buffer(1)]],                                                     \
    device const BLK* vCache [[buffer(2)]],                                                     \
    device float* partials [[buffer(3)]],                                                       \
    device atomic_uint* state [[buffer(4)]],                                                \
    constant uint32_t& B [[buffer(5)]],                                                         \
    constant uint32_t& nHeads [[buffer(6)]],                                                    \
    constant uint32_t& nKVHeads [[buffer(7)]],                                                  \
    constant uint32_t& headDim [[buffer(8)]],                                                   \
    constant uint32_t& windowSize [[buffer(9)]],                                                \
    constant float& scale [[buffer(10)]],                                                       \
    constant float& softcap [[buffer(11)]],                                                     \
    constant uint32_t& circularWindow [[buffer(12)]],                                           \
    device const int* seqPos [[buffer(13)]],                                                    \
    uint tgId [[threadgroup_position_in_grid]],                                                 \
    uint simdId [[simdgroup_index_in_threadgroup]],                                             \
    uint simdLane [[thread_index_in_simdgroup]],                                                \
    uint numTGs [[threadgroups_per_grid]],                                                      \
    uint tgSize [[threads_per_threadgroup]]                                                     \
) {                                                                                             \
    mg_fd_partial_q<BLK>(q, kCache, vCache, partials, state, B, nHeads, nKVHeads, headDim,  \
        windowSize, scale, softcap, circularWindow, seqPos, tgId, simdId, simdLane, numTGs, tgSize); \
}

MG_DEFINE_FD_PARTIAL_Q(flash_decode_partial_q8_0_kernel, mg_attn_blk_q8_0)
MG_DEFINE_FD_PARTIAL_Q(flash_decode_partial_q4_1_kernel, mg_attn_blk_q4_1)
