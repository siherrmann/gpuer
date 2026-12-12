#ifndef ATTN_MASS_CU
#define ATTN_MASS_CU

#include "common.cu"
#include "attention.cu"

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

// XOR-shuffles v within a 32-lane group (width-32, so wave64 behaves like wave32).
// v: per-lane value; m: lane mask.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_am_shfl_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m, 32); }

// Dot product of the query (held as float4 in shared memory) with the key row `row` (= kvHead * headStride + slot) of an fp32 K cache.
// sq: query, hd/4 float4; kc: fp32 cache; row: key row index; hd: head dim (multiple of 4).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_am_dot(const float4* sq, const float* kc, size_t row, unsigned int hd) {
    const float4* k4 = (const float4*)(kc + row * (size_t)hd);
    float a = 0.0f;
    for (unsigned int d = 0; d < hd / 4u; d++) a += mg_attn_dot4(sq[d], k4[d]);
    return a;
}

// The same for a quantized K cache (q8_0 / q4_1 blocks of 32 values), dequantized per float4 as consumed (no fp32 copy of the cache).
// sq: query, hd/4 float4; kc: quantized cache; row: key row index; hd: head dim (multiple of 32).
// Per-thread helper, no launch geometry.
template <typename BLK>
__device__ __forceinline__ float mg_am_dot(const float4* sq, const BLK* kc, size_t row, unsigned int hd) {
    const BLK* b = kc + row * (size_t)(hd / 32u);
    float a = 0.0f;
    for (unsigned int d = 0; d < hd / 4u; d++) a += mg_attn_dot4(sq[d], mg_attn_dequant4(b + (d >> 3), (int)((d & 7u) * 4u)));
    return a;
}

// Attention measurement tap (program.OP_ATTN_BLOCK_MASS): per (row, head) softmax mass of every key segment, accumulated atomically into meta. All scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// q: [B, nHeads, headDim] f32 read; kCache: [nKVHeads, stride, headDim] in the element type KT (f32, or q8_0 / q4_1 blocks of 32) read; meta: u32 header (segments, buckets, query range, flags) followed by float accumulators, read/write; state: u32 state block (0 = tokenPos, 1 = maxSeqLen, 13 = rows per sequence); pB, pNHeads, pNKVHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none); pScale: score scale; pSoftcap: tanh cap (<= 0 = none); pRing: ring length (0 = linear); pSlot: measurement slot; sink: [nHeads] f32 learned attention-sink logits (they join the softmax denominator and receive no mass) or null; seqPos: [B] i32 per-row position or null.
// Launch: 1D, B * nHeads blocks of 32 threads (one 32-lane group); block = (row, head). Only rows of sequence 0 inside [qStart, qEnd) work; a padded duplicate row is skipped; with the detail flag clear a (slot, head) of weight 0 is skipped altogether.
// Layout: backend/attnmass.go; reference: platform/cpu/math/kernels_attnmass.go. Passes: row max, per-segment sum of exp(score - max), then denominators and atomic mass accumulation.
template <typename KT>
__device__ __forceinline__ void mg_attn_block_mass(
    const float* q,
    const KT* kCache,
    unsigned int* meta,
    const unsigned int* state,
    const unsigned int* pB,
    const unsigned int* pNHeads,
    const unsigned int* pNKVHeads,
    const unsigned int* pHeadDim,
    const unsigned int* pWindowSize,
    const float* pScale,
    const float* pSoftcap,
    const unsigned int* pRing,
    const unsigned int* pSlot,
    const float* sink,
    const int* seqPos
) {
    __shared__ float4 sq[MG_ATTN_MASS_MAXHD4];
    __shared__ float shE[MG_ATTN_MASS_MAXSEG];
    const unsigned int B = *pB, nHeads = *pNHeads, nKV = *pNKVHeads, hd = *pHeadDim, window = *pWindowSize, ring = *pRing, slot = *pSlot;
    const float scale = *pScale, softcap = *pSoftcap;
    const unsigned int item = blockIdx.x;
    const unsigned int bt = item / nHeads, h = item % nHeads;
    unsigned int T = state[13];
    if (T < 1u) T = 1u;
    if (bt >= B || bt / T != 0u) return;
    const unsigned int nSeg = meta[0], nBkt = meta[1], qStart = meta[2], qEnd = meta[3], nLast = meta[4], nSlots = meta[5], maxHeads = meta[6], flags = meta[7];
    if (nSeg < 1u || nSeg > MG_ATTN_MASS_MAXSEG || nBkt < 3u || nBkt > MG_ATTN_MASS_MAXBKT || slot >= nSlots || nHeads > maxHeads || maxHeads > MG_ATTN_MASS_MAXHEADS || hd > 4u * MG_ATTN_MASS_MAXHD4) return;
    float* mf = (float*)meta;
    const float wgt = mf[MG_ATTN_MASS_WEIGHT + slot * MG_ATTN_MASS_MAXHEADS + h];
    const bool detail = (flags & MG_ATTN_MASS_FLAG_DETAIL) != 0u;
    if (!detail && wgt == 0.0f) return; // the reduced vector does not count this (layer, head): nothing to measure
    const float lenExp = mf[8];
    int pos = (int)state[0];
    if (seqPos) {
        pos = seqPos[bt];
        if ((bt % T) > 0u && seqPos[bt - 1u] == pos) return;
    }
    if (pos < (int)qStart || pos >= (int)qEnd) return;

    const unsigned int lane = threadIdx.x & 31u;
    const int seqLen = pos + 1;
    const int sStart = (window > 0u && seqLen > (int)window) ? (seqLen - (int)window) : 0;
    const unsigned int gqa = (nKV > 0u && nHeads >= nKV) ? (nHeads / nKV) : 1u;
    const size_t headStride = ring ? (size_t)ring : (size_t)state[1];
    const size_t kvRow0 = (size_t)(h / gqa) * headStride;
    const unsigned int hd4 = hd / 4u;
    const float4* q4 = (const float4*)(q + (size_t)(bt * nHeads + h) * (size_t)hd);
    for (unsigned int d = lane; d < hd4; d += 32u) sq[d] = q4[d];
    __syncthreads();
    const bool hasSink = sink != nullptr;
    const float sinkV = hasSink ? sink[h] : 0.0f;

    float m = hasSink ? sinkV : -3.0e38f;
    for (int s = sStart + (int)lane; s < seqLen; s += 32) {
        const int sl = ring ? (s % (int)ring) : s;
        float a = mg_am_dot(sq, kCache, kvRow0 + (size_t)sl, hd) * scale;
        if (softcap > 0.0f) a = softcap * tanhf(a / softcap);
        m = fmaxf(m, a);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, mg_am_shfl_xor(m, o));

    for (unsigned int i = 0; i < nSeg; i++) {
        const int s0 = max((int)meta[MG_ATTN_MASS_SEGSTART + i], sStart);
        const int s1 = (i + 1u < nSeg) ? min((int)meta[MG_ATTN_MASS_SEGSTART + i + 1u], seqLen) : seqLen;
        float e = 0.0f;
        for (int s = s0 + (int)lane; s < s1; s += 32) {
            const int sl = ring ? (s % (int)ring) : s;
            float a = mg_am_dot(sq, kCache, kvRow0 + (size_t)sl, hd) * scale;
            if (softcap > 0.0f) a = softcap * tanhf(a / softcap);
            e += expf(a - m);
        }
        for (int o = 16; o > 0; o >>= 1) e += mg_am_shfl_xor(e, o);
        if (lane == 0u) shE[i] = e;
    }
    __syncthreads();

    const unsigned int nBlocks = nBkt - 2u;
    float l = 0.0f, lb = 0.0f;
    for (unsigned int i = lane; i < nSeg; i += 32u) {
        l += shE[i];
        if (meta[MG_ATTN_MASS_SEGBUCKET + i] < nBlocks) lb += shE[i];
    }
    for (int o = 16; o > 0; o >>= 1) { l += mg_am_shfl_xor(l, o); lb += mg_am_shfl_xor(lb, o); }
    if (hasSink) l += expf(sinkV - m); // the sink takes its share of the denominator, no bucket
    const bool renorm = (flags & MG_ATTN_MASS_FLAG_RENORM) != 0u;
    for (unsigned int i = lane; i < nSeg; i += 32u) {
        const unsigned int bk = meta[MG_ATTN_MASS_SEGBUCKET + i];
        const float e = shE[i];
        // detail groups 2/3: the renormalised twins of 0/1 (denominator over the block segments only)
        if (detail && lb > 0.0f && bk < nBlocks) {
            atomicAdd(mf + MG_ATTN_MASS_DETAIL + (size_t)((2u * nSlots + slot) * maxHeads + h) * nBkt + bk, e / lb);
            if (nLast != 0u && pos >= (int)qEnd - (int)nLast) atomicAdd(mf + MG_ATTN_MASS_DETAIL + (size_t)((3u * nSlots + slot) * maxHeads + h) * nBkt + bk, e / lb);
        }
        for (unsigned int g = 0; g < 2u; g++) {
            if (g == 1u && (nLast == 0u || pos < (int)qEnd - (int)nLast)) continue;
            if (detail) atomicAdd(mf + MG_ATTN_MASS_DETAIL + (size_t)((g * nSlots + slot) * maxHeads + h) * nBkt + bk, e / l);
            float den = l;
            if (renorm) {
                if (bk >= nBlocks) continue;
                den = lb;
            }
            if (den <= 0.0f) continue;
            float v = e;
            if (bk < nBlocks && lenExp != 0.0f) {
                int segEnd = (i + 1u < nSeg) ? (int)meta[MG_ATTN_MASS_SEGSTART + i + 1u] : seqLen;
                int segLen = segEnd - (int)meta[MG_ATTN_MASS_SEGSTART + i];
                v /= powf((float)max(segLen, 1), lenExp);
            }
            atomicAdd(mf + MG_ATTN_MASS_RED + g * MG_ATTN_MASS_MAXBKT + bk, wgt * mf[MG_ATTN_MASS_SCALE + bk] * v / den);
        }
    }
}

// fp32 K cache. Arguments and launch as mg_attn_block_mass.
extern "C" __global__ void attn_block_mass_kernel(
    const float* q, const float* kCache, unsigned int* meta, const unsigned int* state,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pRing, const unsigned int* pSlot,
    const float* sink, const int* seqPos
) {
    mg_attn_block_mass<float>(q, kCache, meta, state, pB, pNHeads, pNKVHeads, pHeadDim, pWindowSize, pScale, pSoftcap, pRing, pSlot, sink, seqPos);
}

// q8_0 K cache (36-byte blocks: fp32 scale + 32 int8). Arguments and launch as mg_attn_block_mass.
extern "C" __global__ void attn_block_mass_q8_0_kernel(
    const float* q, const mg_attn_blk_q8_0* kCache, unsigned int* meta, const unsigned int* state,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pRing, const unsigned int* pSlot,
    const float* sink, const int* seqPos
) {
    mg_attn_block_mass<mg_attn_blk_q8_0>(q, kCache, meta, state, pB, pNHeads, pNKVHeads, pHeadDim, pWindowSize, pScale, pSoftcap, pRing, pSlot, sink, seqPos);
}

// q4_1 K cache (24-byte blocks: fp32 d, fp32 min, 16 bytes of nibbles). Arguments and launch as mg_attn_block_mass.
extern "C" __global__ void attn_block_mass_q4_1_kernel(
    const float* q, const mg_attn_blk_q4_1* kCache, unsigned int* meta, const unsigned int* state,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pRing, const unsigned int* pSlot,
    const float* sink, const int* seqPos
) {
    mg_attn_block_mass<mg_attn_blk_q4_1>(q, kCache, meta, state, pB, pNHeads, pNKVHeads, pHeadDim, pWindowSize, pScale, pSoftcap, pRing, pSlot, sink, seqPos);
}

#endif // ATTN_MASS_CU
