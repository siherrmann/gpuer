#include <metal_stdlib>
using namespace metal;

#define MG_ATTN_MASS_HDR 16u
#define MG_ATTN_MASS_MAXSEG 256u
#define MG_ATTN_MASS_MAXSLOTS 128u
#define MG_ATTN_MASS_MAXBKT 130u
#define MG_ATTN_MASS_SEGSTART (MG_ATTN_MASS_HDR)
#define MG_ATTN_MASS_SEGBUCKET (MG_ATTN_MASS_SEGSTART + MG_ATTN_MASS_MAXSEG)
#define MG_ATTN_MASS_MAXHEADS 64u
#define MG_ATTN_MASS_WEIGHT (MG_ATTN_MASS_SEGBUCKET + MG_ATTN_MASS_MAXSEG)
#define MG_ATTN_MASS_SCALE (MG_ATTN_MASS_WEIGHT + MG_ATTN_MASS_MAXSLOTS * MG_ATTN_MASS_MAXHEADS)
#define MG_ATTN_MASS_RED (MG_ATTN_MASS_SCALE + MG_ATTN_MASS_MAXBKT)
#define MG_ATTN_MASS_DETAIL 9216u
#define MG_ATTN_MASS_MAXHD4 256
#define MG_ATTN_MASS_FLAG_RENORM 1u
#define MG_ATTN_MASS_FLAG_DETAIL 2u

// Atomically adds v to the float stored in *p with a compare-exchange loop.
// p: float bits in an atomic_uint, read/write; v: addend.
// Per-thread helper, no launch geometry.
inline void mg_am_atomic_add(device atomic_uint* p, float v) {
    uint old = atomic_load_explicit(p, memory_order_relaxed);
    while (true) {
        uint nw = as_type<uint>(as_type<float>(old) + v);
        if (atomic_compare_exchange_weak_explicit(p, &old, nw, memory_order_relaxed, memory_order_relaxed)) break;
    }
}

// Dot product of the query (float4 in threadgroup memory) with key row `row` (= kvHead * headStride + slot) of an fp32 K cache. The quantized-cache overloads live in kv_quant_attn_mass.metal.
// sq: query, hd/4 float4; kc: fp32 cache; row: key row index; hd: head dim (multiple of 4).
// Per-thread helper, no launch geometry.
inline float mg_am_dot(threadgroup const float4* sq, device const float* kc, ulong row, uint hd) {
    device const float4* k4 = (device const float4*)(kc + row * (ulong)hd);
    float a = 0.0f;
    for (uint d = 0; d < hd / 4u; d++) a += dot(sq[d], k4[d]);
    return a;
}

// Attention measurement tap (program.OP_ATTN_BLOCK_MASS): per (row, head) softmax mass of every key segment, accumulated atomically into meta.
// q: [B, nHeads, headDim] f32 read; kCache: [nKVHeads, stride, headDim] in the element type KT (f32, or q8_0 / q4_1 blocks of 32) read; meta: u32 header (segments, buckets, query range, flags) followed by float accumulators, read/write (floats added with a CAS loop); state: u32 state block (0 = tokenPos, 1 = maxSeqLen, 13 = rows per sequence); B, nHeads, nKVHeads, headDim: shape; windowSize: sliding window (0 = none); scale: score scale; softcap: tanh cap (<= 0 = none); ring: ring length (0 = linear); slot: measurement slot; sink: [nHeads] f32 learned attention-sink logits (they join the softmax denominator and receive no mass) or null; seqPos: [B] i32 per-row position or null.
// Launch: 1D, B * nHeads threadgroups of 32 threads (one simdgroup); threadgroup = (row, head). Only rows of sequence 0 inside [qStart, qEnd) work; a padded duplicate row is skipped; with the detail flag clear a (slot, head) of weight 0 is skipped altogether.
// Layout: backend/attnmass.go; reference: platform/cpu/math/kernels_attnmass.go. Passes: row max, per-segment sum of exp(score - max), then denominators and atomic mass accumulation.
template <typename KT>
inline void mg_attn_block_mass(
    device const float* q, device const KT* kCache, device atomic_uint* meta, device atomic_uint* state,
    uint B, uint nHeads, uint nKVHeads, uint headDim, uint windowSize, float scale, float softcap, uint ring, uint slot,
    device const float* sink, device const int* seqPos,
    threadgroup float4* sq, threadgroup float* shE, uint tgId, uint simdLane
) {
    auto mw = [&](uint i) -> uint { return atomic_load_explicit(meta + i, memory_order_relaxed); };
    const uint bt = tgId / nHeads, h = tgId % nHeads;
    uint T = atomic_load_explicit(state + 13, memory_order_relaxed);
    if (T < 1u) T = 1u;
    if (bt >= B || bt / T != 0u) return;
    const uint nSeg = mw(0), nBkt = mw(1), qStart = mw(2), qEnd = mw(3), nLast = mw(4), nSlots = mw(5), maxHeads = mw(6), flags = mw(7);
    if (nSeg < 1u || nSeg > MG_ATTN_MASS_MAXSEG || nBkt < 3u || nBkt > MG_ATTN_MASS_MAXBKT || slot >= nSlots || nHeads > maxHeads || maxHeads > MG_ATTN_MASS_MAXHEADS || headDim > 4u * MG_ATTN_MASS_MAXHD4) return;
    const float wgt = as_type<float>(mw(MG_ATTN_MASS_WEIGHT + slot * MG_ATTN_MASS_MAXHEADS + h));
    const bool detail = (flags & MG_ATTN_MASS_FLAG_DETAIL) != 0u;
    if (!detail && wgt == 0.0f) return; // the reduced vector does not count this (layer, head): nothing to measure
    const float lenExp = as_type<float>(mw(8));
    int pos = (int)atomic_load_explicit(state + 0, memory_order_relaxed);
    if (seqPos) {
        pos = seqPos[bt];
        if ((bt % T) > 0u && seqPos[bt - 1u] == pos) return;
    }
    if (pos < (int)qStart || pos >= (int)qEnd) return;

    const int seqLen = pos + 1;
    const int sStart = (windowSize > 0u && seqLen > (int)windowSize) ? (seqLen - (int)windowSize) : 0;
    const uint gqa = (nKVHeads > 0u && nHeads >= nKVHeads) ? (nHeads / nKVHeads) : 1u;
    const ulong headStride = ring ? (ulong)ring : (ulong)atomic_load_explicit(state + 1, memory_order_relaxed);
    const ulong kvRow0 = (ulong)(h / gqa) * headStride;
    const uint hd4 = headDim / 4u;
    device const float4* q4 = (device const float4*)(q + (ulong)(bt * nHeads + h) * (ulong)headDim);
    for (uint d = simdLane; d < hd4; d += 32u) sq[d] = q4[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool hasSink = sink != nullptr;
    const float sinkV = hasSink ? sink[h] : 0.0f;

    float m = hasSink ? sinkV : -3.0e38f;
    for (int s = sStart + (int)simdLane; s < seqLen; s += 32) {
        const int sl = ring ? (s % (int)ring) : s;
        float a = mg_am_dot(sq, kCache, kvRow0 + (ulong)sl, headDim) * scale;
        if (softcap > 0.0f) a = softcap * precise::tanh(a / softcap);
        m = max(m, a);
    }
    m = simd_max(m);

    for (uint i = 0; i < nSeg; i++) {
        const int s0 = max((int)mw(MG_ATTN_MASS_SEGSTART + i), sStart);
        const int s1 = (i + 1u < nSeg) ? min((int)mw(MG_ATTN_MASS_SEGSTART + i + 1u), seqLen) : seqLen;
        float e = 0.0f;
        for (int s = s0 + (int)simdLane; s < s1; s += 32) {
            const int sl = ring ? (s % (int)ring) : s;
            float a = mg_am_dot(sq, kCache, kvRow0 + (ulong)sl, headDim) * scale;
            if (softcap > 0.0f) a = softcap * precise::tanh(a / softcap);
            e += exp(a - m);
        }
        e = simd_sum(e);
        if (simdLane == 0u) shE[i] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint nBlocks = nBkt - 2u;
    float l = 0.0f, lb = 0.0f;
    for (uint i = simdLane; i < nSeg; i += 32u) {
        l += shE[i];
        if (mw(MG_ATTN_MASS_SEGBUCKET + i) < nBlocks) lb += shE[i];
    }
    l = simd_sum(l);
    lb = simd_sum(lb);
    if (hasSink) l += exp(sinkV - m); // the sink takes its share of the denominator, no bucket
    const bool renorm = (flags & MG_ATTN_MASS_FLAG_RENORM) != 0u;
    for (uint i = simdLane; i < nSeg; i += 32u) {
        const uint bk = mw(MG_ATTN_MASS_SEGBUCKET + i);
        const float e = shE[i];
        // detail groups 2/3: the renormalised twins of 0/1 (denominator over the block segments only)
        if (detail && lb > 0.0f && bk < nBlocks) {
            mg_am_atomic_add(meta + MG_ATTN_MASS_DETAIL + (ulong)((2u * nSlots + slot) * maxHeads + h) * nBkt + bk, e / lb);
            if (nLast != 0u && pos >= (int)qEnd - (int)nLast) mg_am_atomic_add(meta + MG_ATTN_MASS_DETAIL + (ulong)((3u * nSlots + slot) * maxHeads + h) * nBkt + bk, e / lb);
        }
        for (uint g = 0; g < 2u; g++) {
            if (g == 1u && (nLast == 0u || pos < (int)qEnd - (int)nLast)) continue;
            if (detail) mg_am_atomic_add(meta + MG_ATTN_MASS_DETAIL + (ulong)((g * nSlots + slot) * maxHeads + h) * nBkt + bk, e / l);
            float den = l;
            if (renorm) {
                if (bk >= nBlocks) continue;
                den = lb;
            }
            if (den <= 0.0f) continue;
            float v = e;
            if (bk < nBlocks && lenExp != 0.0f) {
                const int segEnd = (i + 1u < nSeg) ? (int)mw(MG_ATTN_MASS_SEGSTART + i + 1u) : seqLen;
                const int segLen = segEnd - (int)mw(MG_ATTN_MASS_SEGSTART + i);
                v /= pow((float)max(segLen, 1), lenExp);
            }
            mg_am_atomic_add(meta + MG_ATTN_MASS_RED + g * MG_ATTN_MASS_MAXBKT + bk, wgt * as_type<float>(mw(MG_ATTN_MASS_SCALE + bk)) * v / den);
        }
    }
}

// Defines one attn_block_mass kernel for the K cache element type KT. Arguments and launch as mg_attn_block_mass.
#define MG_ATTN_MASS_DEFINE_KERNEL(NAME, KT) \
kernel void NAME( \
    device const float* q [[buffer(0)]], \
    device const KT* kCache [[buffer(1)]], \
    device atomic_uint* meta [[buffer(2)]], \
    device atomic_uint* state [[buffer(3)]], \
    constant uint32_t& B [[buffer(4)]], \
    constant uint32_t& nHeads [[buffer(5)]], \
    constant uint32_t& nKVHeads [[buffer(6)]], \
    constant uint32_t& headDim [[buffer(7)]], \
    constant uint32_t& windowSize [[buffer(8)]], \
    constant float& scale [[buffer(9)]], \
    constant float& softcap [[buffer(10)]], \
    constant uint32_t& ring [[buffer(11)]], \
    constant uint32_t& slot [[buffer(12)]], \
    device const float* sink [[buffer(13)]], \
    device const int* seqPos [[buffer(14)]], \
    uint tgId [[threadgroup_position_in_grid]], \
    uint simdLane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float4 sq[MG_ATTN_MASS_MAXHD4]; \
    threadgroup float shE[MG_ATTN_MASS_MAXSEG]; \
    mg_attn_block_mass<KT>(q, kCache, meta, state, B, nHeads, nKVHeads, headDim, windowSize, scale, softcap, ring, slot, sink, seqPos, sq, shE, tgId, simdLane); \
}

MG_ATTN_MASS_DEFINE_KERNEL(attn_block_mass_kernel, float)
