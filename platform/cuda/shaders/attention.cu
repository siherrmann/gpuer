#ifndef ATTENTION_CU
#define ATTENTION_CU

#include "common.cu"

// Bounds the per-thread accumulator of mg_windowed_attention and mg_cross_attention: a wider head is computed in slices of this many dims.
#define MG_ATTN_HEAD_SLICE 160

// Bidirectional attention within each [segs[w], segs[w+1]) window of tokens (every token attends to all tokens of its own window); numSegs == 1 with segs = [0, numTokens] is plain full attention. One thread per (head, query token), single-pass online softmax. id is decomposed as (head, token) so the 32 lanes of a wave share k/v addresses (broadcast reads). queryStart/queryCount restrict one dispatch to a chunk of query rows; chunking does not change any row's result.
// q, k, v, out: [numTokens, nHeads, headDim] f32, token-major (q, k, v read; out write); segs: [numSegs + 1] i32 raw-token boundaries, segs[0] = 0, segs[numSegs] = numTokens; numSegs, numTokens, nHeads, headDim: shape; scale: score scale; queryStart, queryCount: query rows computed; id: global thread index.
// Launch: 1D, queryCount * nHeads threads; threads past that return.
__device__ __forceinline__ void mg_windowed_attention(
    const float* q,
    const float* k,
    const float* v,
    const int* segs,
    float* out,
    int numSegs,
    int numTokens,
    int nHeads,
    int headDim,
    float scale,
    int queryStart,
    int queryCount,
    unsigned int id
) {
    unsigned int total = (unsigned int)(queryCount * nHeads);
    if (id >= total) return;

    int h = (int)(id / (unsigned int)queryCount);
    int i = queryStart + (int)(id % (unsigned int)queryCount);

    int segStart = 0, segEnd = numTokens;
    for (int w = 0; w < numSegs; w++) {
        if (i >= segs[w] && i < segs[w + 1]) {
            segStart = segs[w];
            segEnd = segs[w + 1];
            break;
        }
    }

    int rowStride = nHeads * headDim;
    const float* qi = q + (size_t)i * (size_t)rowStride + (size_t)h * (size_t)headDim;

    // The accumulator holds MG_ATTN_HEAD_SLICE dims, so a wider head runs the softmax once per slice of that
    // many output dims, recomputing the scores; a head of up to MG_ATTN_HEAD_SLICE dims is one slice.
    float* oi = out + (size_t)i * (size_t)rowStride + (size_t)h * (size_t)headDim;
    for (int d0 = 0; d0 < headDim; d0 += MG_ATTN_HEAD_SLICE) {
        const int dn = min(headDim - d0, MG_ATTN_HEAD_SLICE);
        float m = -1e30f;
        float l = 0.0f;
        float oLocal[MG_ATTN_HEAD_SLICE];
        for (int d = 0; d < dn; d++) {
            oLocal[d] = 0.0f;
        }

        for (int j = segStart; j < segEnd; j++) {
            const float* kj = k + (size_t)j * (size_t)rowStride + (size_t)h * (size_t)headDim;
            float s = 0.0f;
            for (int d = 0; d < headDim; d++) {
                s += qi[d] * kj[d];
            }
            s *= scale;

            float newMax = fmaxf(m, s);
            float alpha = (j == segStart) ? 0.0f : expf(m - newMax);
            float beta = expf(s - newMax);
            l = (j == segStart) ? beta : (l * alpha + beta);
            m = newMax;

            const float* vj = v + (size_t)j * (size_t)rowStride + (size_t)h * (size_t)headDim;
            for (int d = 0; d < dn; d++) {
                oLocal[d] = oLocal[d] * alpha + beta * vj[d0 + d];
            }
        }

        float invL = (l > 0.0f) ? (1.0f / l) : 1.0f;
        for (int d = 0; d < dn; d++) {
            oi[d0 + d] = oLocal[d] * invL;
        }
    }
}

// Windowed bidirectional attention over token-major tensors (eager launch); see mg_windowed_attention.
// q, k, v, out: [numTokens, nHeads, headDim] f32 (q, k, v read; out write); segs: [numSegs + 1] i32 window boundaries read; numSegs, numTokens, nHeads, headDim: shape; scale: score scale; queryStart, queryCount: query rows computed by this dispatch.
// Launch: 1D, queryCount * nHeads threads.
extern "C" __global__ void windowed_attention_kernel(
    const float* q,
    const float* k,
    const float* v,
    const int* segs,
    float* out,
    int numSegs,
    int numTokens,
    int nHeads,
    int headDim,
    float scale,
    int queryStart,
    int queryCount
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_windowed_attention(q, k, v, segs, out, numSegs, numTokens, nHeads, headDim, scale, queryStart, queryCount, id);
}

// XOR-shuffles v within a 32-lane group (width-32, so wave64 behaves like wave32).
// v: per-lane value; m: lane mask.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_attn_shfl_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m, 32); }

// Shuffles an int down by o lanes within a 32-lane group.
// v: per-lane value; o: lane offset.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_attn_shfl_down_i(int v, int o) { return __shfl_down_sync(0xffffffffu, v, o, 32); }

// Sums v across a 32-lane group (Metal simd_sum); every lane receives the total.
// v: per-lane value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_attn_simd_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += mg_attn_shfl_xor(v, o);
    return v;
}

// Maximum of v across a 32-lane group (Metal simd_max); every lane receives the result.
// v: per-lane value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_attn_simd_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, mg_attn_shfl_xor(v, o));
    return v;
}

// Minimum of v across a 32-lane group (Metal simd_min); every lane receives the result.
// v: per-lane value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_attn_simd_min(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, mg_attn_shfl_xor(v, o));
    return v;
}

// Dot product of two float4 values.
// a, b: operands.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_attn_dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// Unsigned maximum.
// a, b: operands.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned int mg_attn_umax(unsigned int a, unsigned int b) { return a > b ? a : b; }

// Unsigned minimum.
// a, b: operands.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned int mg_attn_umin(unsigned int a, unsigned int b) { return a < b ? a : b; }

// End (exclusive) of a tree row's key range: one past the highest tile slot its 64-bit visibility mask sets, tBase for an empty mask. A tree row's mask holds its ancestors and itself, so this is its own slot + 1; a block-bidirectional row (every slot of its block set) sees to the block's end.
// tBase: tile base slot; mLo, mHi: mask of tile slots 0-31 and 32-63.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_tree_row_end(int tBase, unsigned int mLo, unsigned int mHi) {
    if (mHi != 0u) return tBase + 64 - __clz((int)mHi);
    if (mLo != 0u) return tBase + 32 - __clz((int)mLo);
    return tBase;
}


// Single-pass online-softmax attention for one (batch, query row, head) per thread over head-major tensors; a head wider than MG_ATTN_HEAD_SLICE is computed in slices.
// q: [batch, nHeads, seqLenQ, headDim] f32 read; k, v: [batch, nHeads, seqLenKV, headDim] f32 read; out: [batch, nHeads, seqLenQ, headDim] f32 write; batch, seqLenQ, seqLenKV, nHeads, headDim: shape; scale: score scale; isCausal: nonzero masks keys beyond the query row; id: global thread index.
// Launch: 1D, batch * seqLenQ * nHeads threads; threads past that return.
__device__ __forceinline__ void mg_cross_attention(
    const float* q, const float* k, const float* v, float* out,
    int batch, int seqLenQ, int seqLenKV, int nHeads, int headDim,
    float scale, int isCausal, unsigned int id
) {
    unsigned int totalThreads = (unsigned int)(batch * seqLenQ * nHeads);
    if (id >= totalThreads) return;

    unsigned int h = id % (unsigned int)nHeads;
    unsigned int tmp = id / (unsigned int)nHeads;
    unsigned int s = tmp % (unsigned int)seqLenQ;
    unsigned int b = tmp / (unsigned int)seqLenQ;

    size_t qOffset = (((size_t)b * nHeads + h) * seqLenQ + s) * (size_t)headDim;
    size_t outOffset = qOffset;

    unsigned int limit = (isCausal != 0) ? mg_attn_umin(s + 1u, (unsigned int)seqLenKV) : (unsigned int)seqLenKV;

    // The accumulator holds MG_ATTN_HEAD_SLICE dims, so a wider head runs the softmax once per slice of that many
    // output dims, recomputing the scores over the full head; a head of up to MG_ATTN_HEAD_SLICE dims is one slice.
    for (int d0 = 0; d0 < headDim; d0 += MG_ATTN_HEAD_SLICE) {
        const int dn = min(headDim - d0, MG_ATTN_HEAD_SLICE);
        float m = -1e30f;
        float l = 0.0f;
        float oLocal[MG_ATTN_HEAD_SLICE];
        for (int d = 0; d < dn; d++) oLocal[d] = 0.0f;

        for (unsigned int sk = 0; sk < limit; sk++) {
            size_t kOffset = (((size_t)b * nHeads + h) * seqLenKV + sk) * (size_t)headDim;
            float score = 0.0f;
            for (int dk = 0; dk < headDim; dk++) {
                score += q[qOffset + dk] * k[kOffset + dk];
            }
            score *= scale;

            float m_new = (m > score) ? m : score;
            float alpha = (sk == 0) ? 0.0f : expf(m - m_new);
            float beta = (sk == 0) ? 1.0f : expf(score - m_new);

            l = (sk == 0) ? 1.0f : (l * alpha + beta);
            m = m_new;

            size_t vOffset = kOffset + (size_t)d0;
            for (int d = 0; d < dn; d++) {
                oLocal[d] = oLocal[d] * alpha + beta * v[vOffset + d];
            }
        }

        float invL = l > 0.0f ? 1.0f / l : 1.0f;
        for (int d = 0; d < dn; d++) {
            out[outOffset + d0 + d] = oLocal[d] * invL;
        }
    }
}

// Cross attention over head-major tensors (eager launch); see mg_cross_attention.
// q: [batch, nHeads, seqLenQ, headDim] f32 read; k, v: [batch, nHeads, seqLenKV, headDim] f32 read; out: [batch, nHeads, seqLenQ, headDim] f32 write; batch, seqLenQ, seqLenKV, nHeads, headDim: shape; scale: score scale; isCausal: nonzero masks keys beyond the query row.
// Launch: 1D, batch * seqLenQ * nHeads threads.
extern "C" __global__ void cross_attention_kernel(
    const float* q, const float* k, const float* v, float* out,
    int batch, int seqLenQ, int seqLenKV, int nHeads, int headDim, float scale, int isCausal
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_cross_attention(q, k, v, out, batch, seqLenQ, seqLenKV, nHeads, headDim, scale, isCausal, id);
}

// ICB twin of cross_attention_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// q, k, v: f32 read; out: f32 write; pBatch, pSeqLenQ, pSeqLenKV, pNHeads, pHeadDim: shape; pScale: score scale; pIsCausal: nonzero masks keys beyond the query row.
// Launch: 1D, batch * seqLenQ * nHeads threads.
extern "C" __global__ void cross_attention_icb_kernel(
    const float* q, const float* k, const float* v, float* out,
    const int* pBatch, const int* pSeqLenQ, const int* pSeqLenKV, const int* pNHeads, const int* pHeadDim,
    const float* pScale, const int* pIsCausal
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_cross_attention(q, k, v, out, *pBatch, *pSeqLenQ, *pSeqLenKV, *pNHeads, *pHeadDim, *pScale, *pIsCausal, id);
}

// Maximum KV splits per (sequence, head) of the batched split-KV flash decode (partial online softmax per chunk, then a log-sum-exp merge).
#define MG_FA_MAX_SPLITS 16

// Keys per split of a row that attends span keys: the row takes min(ceil(span / 32), MG_FA_MAX_SPLITS) splits of equal
// length, the splits past them are empty. The split of a row depends on its own key range alone, never on the grid or on
// the other rows of the call, so a row's partial sums are formed and merged in the same order whether it runs alone, in a
// batch or as one row of a speculative verification: the records layout always has MG_FA_MAX_SPLITS slots per
// (row, head), and an empty split's record (m = -1e30, l = 0) adds exactly zero in the merge.
// span: attended key count.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_fd_row_chunk(int span) {
    int n = (span + 31) / 32;
    n = n < 1 ? 1 : (n > MG_FA_MAX_SPLITS ? MG_FA_MAX_SPLITS : n);
    return (span + n - 1) / n;
}

// Whether p holds on any lane of the 32-lane group (Metal simd_any).
// p: this lane's predicate.
// Per-thread helper, no launch geometry; called by all 32 lanes of the group.
__device__ __forceinline__ bool mg_attn_simd_any(bool p) { return __any_sync(0xffffffffu, p); }

// Reads v from lane src of the 32-lane group (Metal simd_shuffle).
// v: per-lane value; src: source lane, < 32.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_attn_shfl(float v, int src) { return __shfl_sync(0xffffffffu, v, src, 32); }

// The fp32 KV rows of one (sequence, KV head) for mg_fd_walk: k and v point at slot 0 of the head.
// key(slot, d4), val(slot, d4): float4 d4 of a row; hd: floats per row.
// Per-thread accessor, no launch geometry.
struct MgFdKVF32 {
    const float* k;
    const float* v;
    int hd;
    __device__ __forceinline__ float4 key(int slot, int d4) const { return ((const float4*)(k + (size_t)slot * (size_t)hd))[d4]; }
    __device__ __forceinline__ float4 val(int slot, int d4) const { return ((const float4*)(v + (size_t)slot * (size_t)hd))[d4]; }
};

// The keys a row of flash_decode_partial_kernel (and its quantised twins) sees inside its split: all, or for a tree
// verification row (tree) the tile slots its 64-bit mask sets (slots before tBase are context and always seen).
// Key policy of mg_fd_walk: sees(s) whether the row attends key s, bias(s, lane) the lane's share of an additive score
// term (none here), masks() whether an unseen key's V must be zeroed (a masked tree slot may hold anything).
struct MgFdTreeKeys {
    bool tree;
    int tBase;
    unsigned int mLo, mHi;
    __device__ __forceinline__ bool sees(int s) const {
        if (!tree || s < tBase) return true;
        const int jn = s - tBase;
        return ((jn < 32) ? ((mLo >> jn) & 1u) : ((jn < 64) ? ((mHi >> (jn - 32)) & 1u) : 0u)) != 0u;
    }
    __device__ __forceinline__ float bias(int s, unsigned int lane) const { return 0.0f; }
    __device__ __forceinline__ bool masks() const { return tree; }
};

// The walk of one (row, head, split) item of the split-KV decode partials over keys [s0, s1) in blocks of KB.
// kv: K/V accessor (key(slot, d4), val(slot, d4)); keys: key policy (sees, bias, masks); qRow: the query row; hd4: headDim / 4; cw: ring length (0 = linear); scale, softcap: score = scale <q, k> + bias, then softcap * tanh(score / softcap) when softcap > 0; lane: lane 0..31; mOut, lOut, o: the record (o[i4] is dims 4 * (lane + 32 * i4) .. + 3; slots past NI stay zero).
// Helper for one 32-lane group, no launch geometry.
// Each lane holds NI float4 slots of the row (NI = 1, 2, 4 covers headDim 128, 256, 512). A block's KB partial dots
// are reduced with a reduce-scatter (KB - 1 + log2(32 / KB) shuffles instead of a 5-shuffle sum per key) that leaves
// one key per group of 32 / KB lanes, so the block's exps, max and sum run once on the lanes and the output is rescaled
// once per block. No load sits behind a branch (a lane past hd4 reads slot hd4 - 1 against a zero query), so the KB
// keys' loads are in flight together. Blocks start at s0, so a row's sums depend on its own key range alone (batch
// invariance, see mg_fd_row_chunk). A key past s1 or one the policy does not see is dropped (its V zeroed where
// keys.masks()), and a block with no seen key is skipped whole.
template <int NI, int KB, typename KV, typename KEYS>
__device__ __forceinline__ void mg_fd_walk_blocks(
    const KV& kv, const KEYS& keys, const float* qRow, int hd4, int s0, int s1, int cw, float scale,
    float softcap, unsigned int lane, float& mOut, float& lOut, float4 (&o)[4]
) {
    float4 qv[NI];
    int dd[NI];
#pragma unroll
    for (int i4 = 0; i4 < NI; i4++) {
        const int d4 = (int)lane + i4 * 32;
        dd[i4] = min(d4, max(hd4 - 1, 0));
        qv[i4] = d4 < hd4 ? ((const float4*)qRow)[dd[i4]] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (int i4 = 0; i4 < 4; i4++) o[i4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // The lane's key: lane bit 4 is the key's top bit, bit 3 the next, down to bit 5 - log2(KB).
    constexpr unsigned int lowBit = 32u / (unsigned int)KB;
    const int myKey = (int)(lane / lowBit);
    const bool masks = keys.masks();
    float m = -1e30f, l = 0.0f;

    for (int t0 = s0; t0 < s1; t0 += KB) {
        const int s = t0 + myKey;
        const bool vis = s < s1 && keys.sees(s);
        if (!mg_attn_simd_any(vis)) continue;
        int slot[KB];
        float part[KB];
#pragma unroll
        for (int j = 0; j < KB; j++) {
            const int sj = min(t0 + j, s1 - 1);
            slot[j] = (cw != 0) ? (sj % cw) : sj;
            float acc = 0.0f;
#pragma unroll
            for (int i4 = 0; i4 < NI; i4++) acc += mg_attn_dot4(qv[i4], kv.key(slot[j], dd[i4]));
            part[j] = acc * scale + keys.bias(sj, lane);
        }
        // Reduce-scatter: each level halves the keys a lane holds (the lane with the mask bit set keeps the upper
        // half), until the lane holds a partial of its own key only; the xors below lowBit finish the sum.
#pragma unroll
        for (int n = KB / 2, mask = 16; n >= 1; n /= 2, mask /= 2) {
            const bool hi = (lane & (unsigned int)mask) != 0u;
#pragma unroll
            for (int j = 0; j < n; j++) {
                const float keep = hi ? part[j + n] : part[j];
                const float send = hi ? part[j] : part[j + n];
                part[j] = keep + mg_attn_shfl_xor(send, mask);
            }
        }
        float sc = part[0];
#pragma unroll
        for (int mask = (int)lowBit / 2; mask >= 1; mask /= 2) sc += mg_attn_shfl_xor(sc, mask);

        if (softcap > 0.0f) sc = softcap * tanhf(sc / softcap);
        sc = vis ? sc : -1e30f;
        float bm = sc;
#pragma unroll
        for (int mask = (int)lowBit; mask <= 16; mask *= 2) bm = fmaxf(bm, mg_attn_shfl_xor(bm, mask));
        const float nm = fmaxf(m, bm);
        const float alpha = expf(m - nm);
        const float p = vis ? expf(sc - nm) : 0.0f;
        float ps = p;
#pragma unroll
        for (int mask = (int)lowBit; mask <= 16; mask *= 2) ps += mg_attn_shfl_xor(ps, mask);
        l = l * alpha + ps;
        m = nm;

#pragma unroll
        for (int i4 = 0; i4 < NI; i4++) {
            o[i4].x *= alpha; o[i4].y *= alpha; o[i4].z *= alpha; o[i4].w *= alpha;
        }
#pragma unroll
        for (int j = 0; j < KB; j++) {
            const float pj = mg_attn_shfl(p, j * (int)lowBit);
#pragma unroll
            for (int i4 = 0; i4 < NI; i4++) {
                float4 vv = kv.val(slot[j], dd[i4]);
                if (masks && pj == 0.0f) vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                o[i4].x += pj * vv.x; o[i4].y += pj * vv.y; o[i4].z += pj * vv.z; o[i4].w += pj * vv.w;
            }
        }
    }
    mOut = m;
    lOut = l;
}

// mg_fd_walk_blocks for any headDim <= 512: one, two or four float4 slots per lane in blocks of KB1, KB1 / 2 or
// KB1 / 4 keys (at least one), so a block's loads (NI * KB float4 per lane) stay at KB1. KB1 = 8 for the plain
// partials; the relative-bias walk takes 4 (see mg_fd_partial_relb).
// Arguments as mg_fd_walk_blocks.
// Helper for one 32-lane group, no launch geometry.
template <int KB1, typename KV, typename KEYS>
__device__ __forceinline__ void mg_fd_walk(
    const KV& kv, const KEYS& keys, const float* qRow, int hd4, int s0, int s1, int cw, float scale,
    float softcap, unsigned int lane, float& m, float& l, float4 (&o)[4]
) {
    if (hd4 <= 32) {
        mg_fd_walk_blocks<1, KB1>(kv, keys, qRow, hd4, s0, s1, cw, scale, softcap, lane, m, l, o);
    } else if (hd4 <= 64) {
        mg_fd_walk_blocks<2, (KB1 / 2 > 1 ? KB1 / 2 : 1)>(kv, keys, qRow, hd4, s0, s1, cw, scale, softcap, lane, m, l, o);
    } else {
        mg_fd_walk_blocks<4, (KB1 / 4 > 1 ? KB1 / 4 : 1)>(kv, keys, qRow, hd4, s0, s1, cw, scale, softcap, lane, m, l, o);
    }
}

// Stores a walk's record [m, l, o] for headDim = 4 * hd4: lane 0 the softmax state, every lane its float4 slots.
// pOut: the record write; hd4: headDim / 4; s0, s1: the split's key range (an empty one stores m = -1e30, l = 0); m, l, o: the walk's record; lane: lane 0..31.
// Helper for one 32-lane group, no launch geometry.
__device__ __forceinline__ void mg_fd_store_record(float* pOut, int hd4, int s0, int s1, float m, float l, const float4 (&o)[4],
                                                   unsigned int lane) {
    if (s0 >= s1) { m = -1e30f; l = 0.0f; }
    if (lane == 0) { pOut[0] = m; pOut[1] = l; }
#pragma unroll
    for (int i4 = 0; i4 < 4; i4++) {
        const int d4 = (int)lane + i4 * 32;
        if (d4 >= hd4) continue;
        float* d = pOut + 2 + d4 * 4;
        d[0] = o[i4].x;
        d[1] = o[i4].y;
        d[2] = o[i4].z;
        d[3] = o[i4].w;
    }
}

// Merges the MG_FA_MAX_SPLITS split records of one (row, head) at base into outRow, with an optional sink logit that
// joins the denominator and carries no value.
// base: the row's records; pstride: headDim + 2; hd: headDim (even, <= 64 * N2); lane: lane 0..31; outRow: write; hasSink, sinkV: sink logit.
// Helper for one 32-lane group, no launch geometry.
// Lane sp reads split sp's (m, l), so the maximum and the weights take two group reductions instead of a serial pass
// over the splits, and the value pass reads float2 slots with no load behind a per-lane branch (a lane past headDim / 2
// reads the last slot and stores nothing). An empty split (l = 0, weight 0, uniform over the group) is skipped with its
// reads: a prefill tile leaves most of a short row's splits empty. The value sum still runs over the splits in order.
template <int N2>
__device__ __forceinline__ void mg_fd_merge_row(const float* base, unsigned int pstride, int hd, unsigned int lane, float* outRow,
                                                bool hasSink, float sinkV) {
    const unsigned int nSplits = MG_FA_MAX_SPLITS;
    const float* own = base + (size_t)min(lane, nSplits - 1u) * (size_t)pstride;
    const float mS = lane < nSplits ? own[0] : -1e30f;
    const float lS = lane < nSplits ? own[1] : 0.0f;
    float m = mg_attn_simd_max(mS);
    if (hasSink) m = fmaxf(m, sinkV);
    const float w = lS != 0.0f ? expf(mS - m) : 0.0f;
    float l = mg_attn_simd_sum(lS * w);
    if (hasSink) l += expf(sinkV - m);

    const int h2 = hd / 2;
    int dd[N2];
    float2 acc[N2];
#pragma unroll
    for (int i = 0; i < N2; i++) {
        dd[i] = min((int)lane + i * 32, max(h2 - 1, 0));
        acc[i] = make_float2(0.0f, 0.0f);
    }
    for (unsigned int sp = 0; sp < nSplits; sp++) {
        const float ws = mg_attn_shfl(w, (int)sp);
        if (ws == 0.0f) continue;
        const float2* p2 = (const float2*)(base + (size_t)sp * (size_t)pstride + 2);
#pragma unroll
        for (int i = 0; i < N2; i++) {
            const float2 x = p2[dd[i]];
            acc[i].x += x.x * ws;
            acc[i].y += x.y * ws;
        }
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 1.0f;
#pragma unroll
    for (int i = 0; i < N2; i++) {
        const int d2 = (int)lane + i * 32;
        if (d2 < h2) ((float2*)outRow)[d2] = make_float2(acc[i].x * inv, acc[i].y * inv);
    }
}

// mg_fd_merge_row for any even headDim <= 512.
// Arguments as mg_fd_merge_row.
// Helper for one 32-lane group, no launch geometry.
__device__ __forceinline__ void mg_fd_merge(const float* base, unsigned int pstride, int hd, unsigned int lane, float* outRow,
                                            bool hasSink, float sinkV) {
    if (hd <= 64) {
        mg_fd_merge_row<1>(base, pstride, hd, lane, outRow, hasSink, sinkV);
    } else if (hd <= 128) {
        mg_fd_merge_row<2>(base, pstride, hd, lane, outRow, hasSink, sinkV);
    } else if (hd <= 256) {
        mg_fd_merge_row<4>(base, pstride, hd, lane, outRow, hasSink, sinkV);
    } else {
        mg_fd_merge_row<8>(base, pstride, hd, lane, outRow, hasSink, sinkV);
    }
}

// Batched split-KV decode attention, partial pass: one online-softmax record per (row, head, split), written as [m, l, sum_s exp(score - m) * V[d]] (headDim + 2 floats, headDim <= 512). tokenPos/maxSeqLen come from state. Scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// q: [B, nHeads, headDim] f32 read; kCache, vCache: [B, nKVHeads, maxSeqLen, headDim] f32 read (per-sequence KV region); partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 write; state: u32 state block read; pB, pNHeads, pNKVHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none); pScale: score scale; pSoftcap: tanh cap (<= 0 = none); pCircularWindow: ring length (0 = linear); seqPos: [B] i32 per-row positions (tree rows: five arrays of B) or null.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_kernel(
    const float* q, const float* kCache, const float* vCache, float* partials,
    const unsigned int* state,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const int* seqPos
) {
    unsigned int B = *pB, nHeads = *pNHeads, nKVHeads = *pNKVHeads, headDim = *pHeadDim, windowSize = *pWindowSize;
    float scale = *pScale, softcap = *pSoftcap;
    unsigned int circularWindow = *pCircularWindow;
    unsigned int tokenPos = state[0];
    unsigned int maxSeqLen = state[1];
    unsigned int T = state[13];
    if (T < 1u) T = 1u;
    int hd = (int)headDim;
    int hd4 = hd / 4;
    unsigned int pstride = headDim + 2u;
    int gqaRatio = (nKVHeads > 0) ? ((int)nHeads / (int)nKVHeads) : 1;
    if (gqaRatio < 1) gqaRatio = 1;

    size_t perSeqKV = (size_t)state[12];
    if (perSeqKV == 0) perSeqKV = (size_t)nKVHeads * (size_t)maxSeqLen * (size_t)hd;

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
        unsigned int b = bt / T;
        int kvHead = (int)h / gqaRatio;

        int seqLen = (seqPos ? seqPos[bt] : (int)tokenPos) + 1;
        int sStart = ((int)windowSize > 0 && seqLen > (int)windowSize) ? (seqLen - (int)windowSize) : 0;
        // Tree verification (state[14] != 0): seqPos holds five arrays of B entries (position, KV slot, ancestor mask for slots 0-31, mask for slots 32-63, tile base slot). The key range ends at the last tile slot the row's mask makes visible (its own slot for a tree row, the tile's end for a block-bidirectional row) and tile slots outside the mask are skipped.
        int sEnd = seqLen;
        int tBase = 0;
        unsigned int mLo = 0u, mHi = 0u;
        const bool treeRow = (state[14] != 0u) && (seqPos != nullptr);
        if (treeRow) {
            mLo = (unsigned int)seqPos[2 * B + bt];
            mHi = (unsigned int)seqPos[3 * B + bt];
            tBase = seqPos[4 * B + bt];
            sEnd = mg_tree_row_end(tBase, mLo, mHi);
        }
        int spanB = sEnd - sStart;
        if (spanB < 1) spanB = 1;
        int chunk = mg_fd_row_chunk(spanB);

        int s0 = sStart + (int)sp * chunk;
        int s1 = min(s0 + chunk, sEnd);

        float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        // circularWindow carries the ring length R (0 = linear); heads stride by R slots.
        size_t kvHeadStride = (circularWindow != 0u) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvSeqBase = (size_t)b * perSeqKV + ((size_t)kvHead * kvHeadStride) * (size_t)hd;

        float m, l;
        float4 o[4];
        const MgFdKVF32 kv = {kCache + kvSeqBase, vCache + kvSeqBase, hd};
        const MgFdTreeKeys keys = {treeRow, tBase, mLo, mHi};
        mg_fd_walk<8>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, softcap, simdLane, m, l, o);
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// Merges the split records of flash_decode_partial_kernel with a log-sum-exp combine per (row, head).
// partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 read; out: [B, nHeads, headDim] f32 write; state: u32 state block (0 = tokenPos) read; pB, pNHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none).
// Launch: 1D, one 32-lane group per (row, head) grid-strided over the blocks; block size a multiple of 32.
extern "C" __global__ void flash_decode_merge_kernel(
    const float* partials, float* out, const unsigned int* state,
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
        mg_fd_merge(base, pstride, hd, simdLane, out + (size_t)bh * (size_t)hd, false, 0.0f);
    }
}

// Flash-decode merge with a learned attention sink (gpt-oss / Flint "softmax_type: learnable"): one extra per-head logit joins the softmax denominator and carries no value, out = sum_i p_i v_i / (sum_i p_i + exp(sink - m)). Separate kernel so models without a sink run the unchanged merge.
// partials: split records from flash_decode_partial_kernel read; out: [B, nHeads, headDim] f32 write; state: u32 state block (0 = tokenPos) read; sinks: [nHeads] f32 per-head sink logit read; pB, pNHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none).
// Launch: 1D, one 32-lane group per (row, head) grid-strided over the blocks; block size a multiple of 32.
extern "C" __global__ void flash_decode_merge_sink_kernel(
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
        mg_fd_merge(base, pstride, hd, simdLane, out + (size_t)bh * (size_t)hd, true, sinks[bh % mg_attn_umax(1u, nHeads)]);
    }
}

// Quantized KV block formats (match attention.metal): q8_0 = 36 B per 32 floats (fp32 scale + 32 int8); q4_1 = 24 B (fp32 d, fp32 min + 16 bytes of nibbles).
struct mg_attn_blk_q8_0 {
    float scale;
    signed char qs[32];
};
struct mg_attn_blk_q4_1 {
    float d;
    float m;
    unsigned char qs[16];
};

// Offsets a KV plane pointer by a float count, in units of the element type (overloaded per element type).
// p: KV plane base; floats: offset in floats (a multiple of 32 for block types).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ const float* mg_kv_at(const float* p, size_t floats) { return p + floats; }

// q8_0 overload of mg_kv_at: advances by floats / 32 blocks.
// p: q8_0 KV plane base; floats: offset in floats, a multiple of 32.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ const mg_attn_blk_q8_0* mg_kv_at(const mg_attn_blk_q8_0* p, size_t floats) { return p + (floats >> 5); }

// q4_1 overload of mg_kv_at: advances by floats / 32 blocks.
// p: q4_1 KV plane base; floats: offset in floats, a multiple of 32.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ const mg_attn_blk_q4_1* mg_kv_at(const mg_attn_blk_q4_1* p, size_t floats) { return p + (floats >> 5); }

// Quantizes one 32-float block to q8_0 (scale = amax / 127, round half away from zero): the 32 lanes of a group each hold one element.
// val: this lane's element; lane: lane 0..31; out: block write.
// Helper for one 32-lane group, no launch geometry.
__device__ __forceinline__ void mg_attn_store_block(float val, unsigned int lane, mg_attn_blk_q8_0* out) {
    float amax = mg_attn_simd_max(fabsf(val));
    float scale = amax / 127.0f;
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    int q = (int)roundf(val * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    out->qs[lane] = (signed char)q;
    if (lane == 0) out->scale = scale;
}

// Dequantizes four consecutive q8_0 values starting at element o of the block.
// b: block read; o: first element, multiple of 4.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_attn_dequant4(const mg_attn_blk_q8_0* b, int o) {
    float s = b->scale;
    return make_float4((float)b->qs[o + 0] * s, (float)b->qs[o + 1] * s,
                       (float)b->qs[o + 2] * s, (float)b->qs[o + 3] * s);
}

// Quantizes one 32-float block to q4_1 (d = (max - min) / 15, min; element 2i in the low nibble of byte i, 2i + 1 in the high nibble): the 32 lanes of a group each hold one element.
// val: this lane's element; lane: lane 0..31; out: block write.
// Helper for one 32-lane group, no launch geometry.
__device__ __forceinline__ void mg_attn_store_block(float val, unsigned int lane, mg_attn_blk_q4_1* out) {
    float mn = mg_attn_simd_min(val);
    float mx = mg_attn_simd_max(val);
    float d = (mx - mn) * (1.0f / 15.0f);
    float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = (int)roundf((val - mn) * inv);
    q = q < 0 ? 0 : (q > 15 ? 15 : q);
    unsigned int pair = (unsigned int)q | ((unsigned int)mg_attn_shfl_down_i(q, 1) << 4);
    if ((lane & 1u) == 0u) out->qs[lane >> 1] = (unsigned char)pair;
    if (lane == 0u) { out->d = d; out->m = mn; }
}

// Dequantizes four consecutive q4_1 values starting at element o of the block.
// b: block read; o: first element, multiple of 4.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_attn_dequant4(const mg_attn_blk_q4_1* b, int o) {
    float d = b->d, m = b->m;
    unsigned int b0 = b->qs[o >> 1];
    unsigned int b1 = b->qs[(o >> 1) + 1];
    return make_float4((float)(b0 & 0xFu) * d + m, (float)((b0 >> 4) & 0xFu) * d + m,
                       (float)(b1 & 0xFu) * d + m, (float)((b1 >> 4) & 0xFu) * d + m);
}

// The quantised KV rows of one (sequence, KV head) for mg_fd_walk, dequantised per float4 as consumed: k and v point at
// slot 0 of the head, bph blocks per row.
// key(slot, d4), val(slot, d4): float4 d4 of a row.
// Per-thread accessor, no launch geometry.
template <typename BLK>
struct MgFdKVQ {
    const BLK* k;
    const BLK* v;
    int bph;
    __device__ __forceinline__ float4 key(int slot, int d4) const { return mg_attn_dequant4(k + (size_t)slot * (size_t)bph + (d4 >> 3), (d4 * 4) & 31); }
    __device__ __forceinline__ float4 val(int slot, int d4) const { return mg_attn_dequant4(v + (size_t)slot * (size_t)bph + (d4 >> 3), (d4 * 4) & 31); }
};

// The K/V accessor of mg_fd_walk for one cache row type: fp32 rows of unitsPerRow floats, or quantised rows of
// unitsPerRow blocks; k and v point at slot 0 of the (sequence, KV head).
// k, v: row 0 of the head; unitsPerRow: floats or blocks per row.
// Per-thread helpers, no launch geometry.
__device__ __forceinline__ MgFdKVF32 mg_fd_kv(const float* k, const float* v, int unitsPerRow) {
    return MgFdKVF32{k, v, unitsPerRow};
}
template <typename BLK>
__device__ __forceinline__ MgFdKVQ<BLK> mg_fd_kv(const BLK* k, const BLK* v, int unitsPerRow) {
    return MgFdKVQ<BLK>{k, v, unitsPerRow};
}

// Quantizes one 32-float block per (kv head, block of its head dim) for every row of the dispatch; blockIdx.y splits the rows (rows write different slots). Row modes as in kv_store_kernel: activeBatch <= 1 stores one token at state[0]; flags & 2 (batched decode) maps row bt to sequence bt / T at position seqPos[bt] (tree rows: slot seqPos[activeBatch + bt]); otherwise consecutive positions of one sequence. A float offset is a block offset / 32 (headDim is a multiple of 32).
// newK, newV: [activeBatch, nKVHeads, headDim] f32 read; kCache, vCache: quantized KV blocks write; state: u32 state block read; pNKVHeads, pHeadDim, pWindowSize, pFlags: shape, ring length and store flags; seqPos: [activeBatch] i32 positions or null.
// Launch: see kv_store_q8_0_kernel; lane = threadIdx.x.
template <typename BLK>
__device__ __forceinline__ void mg_kv_store_batched_q(
    const float* newK, const float* newV, BLK* kCache, BLK* vCache, const unsigned int* state,
    const unsigned int* pNKVHeads, const unsigned int* pHeadDim, const unsigned int* pWindowSize, const unsigned int* pFlags,
    const int* seqPos
) {
    const unsigned int nKVHeads = *pNKVHeads, headDim = *pHeadDim, windowSize = *pWindowSize, flags = *pFlags;
    const unsigned int lane = threadIdx.x;
    const unsigned int bph = headDim / 32u;
    const unsigned int groupIdx = blockIdx.x;
    if (groupIdx >= nKVHeads * bph) return; // uniform per block
    const unsigned int h = groupIdx / bph;
    const unsigned int blkInHead = groupIdx % bph;
    const int tokenPos = state ? (int)state[0] : 0;
    const int maxSeqLen = state ? (int)state[1] : 4096;
    const int activeBatch = state ? (int)state[3] : 1;
    const bool circular = (flags & 1u) != 0u;
    const size_t rowStride = (size_t)nKVHeads * (size_t)headDim;

    auto storeRow = [&](int row, size_t regBlk, int pos) {
        // Ring mode: windowSize is the ring length R; heads stride by R slots.
        const bool ring = ((int)windowSize > 0 && circular);
        const int headSlots = ring ? (int)windowSize : maxSeqLen;
        int slot = ring ? (pos % (int)windowSize) : pos;
        if (slot < 0 || slot >= headSlots) return;
        size_t dstBlk = regBlk + ((size_t)h * (size_t)headSlots + (size_t)slot) * (size_t)bph + blkInHead;
        size_t src = (size_t)row * rowStride + (size_t)h * (size_t)headDim + (size_t)blkInHead * 32u + lane;
        mg_attn_store_block(newK[src], lane, kCache + dstBlk);
        mg_attn_store_block(newV[src], lane, vCache + dstBlk);
    };

    if (activeBatch <= 1) {
        if (blockIdx.y == 0) storeRow(0, 0, tokenPos);
    } else if ((flags & 2u) != 0u) {
        const size_t perSeqBlk = (state ? (size_t)state[12] : 0) / 32u;
        int Tt = state ? (int)state[13] : 1;
        if (Tt < 1) Tt = 1;
        for (int bt = (int)blockIdx.y; bt < activeBatch; bt += (int)gridDim.y) {
            // tree verification (state[14]): the KV slot is seqPos[activeBatch + bt], the position seqPos[bt]
            const bool treeRow = state && state[14] != 0u && seqPos;
            storeRow(bt, (size_t)(bt / Tt) * perSeqBlk, treeRow ? seqPos[activeBatch + bt] : (seqPos ? seqPos[bt] : tokenPos));
        }
    } else {
        for (int b = (int)blockIdx.y; b < activeBatch; b += (int)gridDim.y) storeRow(b, 0, tokenPos + b);
    }
}

// Quantizing K/V store for q8_0 caches (a q4_1 twin follows): kv_store_kernel with 32-float quantized blocks. Scalars are device pointers (compiled-plan binding).
// newK, newV: [activeBatch, nKVHeads, headDim] f32 read; kCache, vCache: quantized KV blocks write; state: u32 state block read; pNKVHeads, pHeadDim: shape; pWindowSize: ring length (0 = none); pFlags: store flags; seqPos: [activeBatch] i32 positions or null.
// Launch: 2D, (nKVHeads * headDim / 32, row groups) blocks of 32 threads; blockIdx.x = (kv head, block), blockIdx.y splits the rows.
extern "C" __global__ void kv_store_q8_0_kernel(
    const float* newK, const float* newV, mg_attn_blk_q8_0* kCache, mg_attn_blk_q8_0* vCache, const unsigned int* state,
    const unsigned int* pNKVHeads, const unsigned int* pHeadDim, const unsigned int* pWindowSize, const unsigned int* pFlags,
    const int* seqPos
) {
    mg_kv_store_batched_q<mg_attn_blk_q8_0>(newK, newV, kCache, vCache, state, pNKVHeads, pHeadDim, pWindowSize, pFlags, seqPos);
}
// q4_1 twin of kv_store_q8_0_kernel.
// Arguments and launch as kv_store_q8_0_kernel, with q4_1 blocks.
// Launch: 2D, (nKVHeads * headDim / 32, row groups) blocks of 32 threads.
extern "C" __global__ void kv_store_q4_1_kernel(
    const float* newK, const float* newV, mg_attn_blk_q4_1* kCache, mg_attn_blk_q4_1* vCache, const unsigned int* state,
    const unsigned int* pNKVHeads, const unsigned int* pHeadDim, const unsigned int* pWindowSize, const unsigned int* pFlags,
    const int* seqPos
) {
    mg_kv_store_batched_q<mg_attn_blk_q4_1>(newK, newV, kCache, vCache, state, pNKVHeads, pHeadDim, pWindowSize, pFlags, seqPos);
}

// flash_decode_partial_kernel with K/V read from quantized blocks through mg_fd_walk (MgFdKVQ); the merge kernel is shared.
// Arguments as flash_decode_partial_q8_0_kernel.
// Launch: see flash_decode_partial_q8_0_kernel.
template <typename BLK>
__device__ __forceinline__ void mg_fd_partial_q(
    const float* q, const BLK* kCache, const BLK* vCache, float* partials,
    const unsigned int* state,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const int* seqPos
) {
    unsigned int B = *pB, nHeads = *pNHeads, nKVHeads = *pNKVHeads, headDim = *pHeadDim, windowSize = *pWindowSize;
    float scale = *pScale, softcap = *pSoftcap;
    unsigned int circularWindow = *pCircularWindow;
    unsigned int tokenPos = state[0];
    unsigned int maxSeqLen = state[1];
    unsigned int T = state[13];
    if (T < 1u) T = 1u;
    int hd = (int)headDim;
    int hd4 = hd / 4;
    int bph = hd / 32;
    unsigned int pstride = headDim + 2u;
    int gqaRatio = (nKVHeads > 0) ? ((int)nHeads / (int)nKVHeads) : 1;
    if (gqaRatio < 1) gqaRatio = 1;

    size_t perSeqBlk = (size_t)state[12] / 32u;
    if (perSeqBlk == 0) perSeqBlk = (size_t)nKVHeads * (size_t)maxSeqLen * (size_t)bph;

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
        unsigned int b = bt / T;
        int kvHead = (int)h / gqaRatio;

        int seqLen = (seqPos ? seqPos[bt] : (int)tokenPos) + 1;
        int sStart = ((int)windowSize > 0 && seqLen > (int)windowSize) ? (seqLen - (int)windowSize) : 0;
        // Tree verification (state[14] != 0): seqPos holds five arrays of B entries (position, KV slot, ancestor mask for slots 0-31, mask for slots 32-63, tile base slot). The key range ends at the last tile slot the row's mask makes visible (its own slot for a tree row, the tile's end for a block-bidirectional row) and tile slots outside the mask are skipped.
        int sEnd = seqLen;
        int tBase = 0;
        unsigned int mLo = 0u, mHi = 0u;
        const bool treeRow = (state[14] != 0u) && (seqPos != nullptr);
        if (treeRow) {
            mLo = (unsigned int)seqPos[2 * B + bt];
            mHi = (unsigned int)seqPos[3 * B + bt];
            tBase = seqPos[4 * B + bt];
            sEnd = mg_tree_row_end(tBase, mLo, mHi);
        }
        int spanB = sEnd - sStart;
        if (spanB < 1) spanB = 1;
        int chunk = mg_fd_row_chunk(spanB);

        int s0 = sStart + (int)sp * chunk;
        int s1 = min(s0 + chunk, sEnd);

        float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        // circularWindow carries the ring length R (0 = linear); heads stride by R slots.
        size_t kvHeadStride = (circularWindow != 0u) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvBlkBase = (size_t)b * perSeqBlk + ((size_t)kvHead * kvHeadStride) * (size_t)bph;

        float m, l;
        float4 o[4];
        const MgFdKVQ<BLK> kv = {kCache + kvBlkBase, vCache + kvBlkBase, bph};
        const MgFdTreeKeys keys = {treeRow, tBase, mLo, mHi};
        mg_fd_walk<8>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, softcap, simdLane, m, l, o);
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// Quantized-KV flash_decode_partial_kernel for q8_0 (a q4_1 twin follows): K/V read from quantized blocks via mg_fd_partial_q. Binding as the fp32 kernel; scalars are device pointers (compiled-plan binding).
// q: [B, nHeads, headDim] f32 read; kCache, vCache: quantized KV blocks read; partials: split records write; state: u32 state block read; pB, pNHeads, pNKVHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none); pScale: score scale; pSoftcap: tanh cap (<= 0 = none); pCircularWindow: ring length (0 = linear); seqPos: [B] i32 per-row positions (tree rows: five arrays of B) or null.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_q8_0_kernel(
    const float* q, const mg_attn_blk_q8_0* kCache, const mg_attn_blk_q8_0* vCache, float* partials,
    const unsigned int* state,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const int* seqPos
) {
    mg_fd_partial_q<mg_attn_blk_q8_0>(q, kCache, vCache, partials, state, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, seqPos);
}
// q4_1 twin of flash_decode_partial_q8_0_kernel.
// Arguments and launch as flash_decode_partial_q8_0_kernel, with q4_1 blocks.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_q4_1_kernel(
    const float* q, const mg_attn_blk_q4_1* kCache, const mg_attn_blk_q4_1* vCache, float* partials,
    const unsigned int* state,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const int* seqPos
) {
    mg_fd_partial_q<mg_attn_blk_q4_1>(q, kCache, vCache, partials, state, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, seqPos);
}
// Threads sharing one head's key loop in cached_self_attention_kernel (one 32-lane group).
#ifndef MG_CACHED_ATTN_LANES
#define MG_CACHED_ATTN_LANES 32
#endif

// One query token against a KV cache with CAPACITY stride, laid out position-major [cacheCapacity][nHeads][headDim] with only [windowStart, validLen) written. Online softmax; the 32 lanes split the key loop and the per-lane partials are merged through shared memory.
// q: [nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [nHeads, headDim] f32 write; nHeads, headDim, cacheCapacity: shape; validLen: written positions; windowStart: first position to attend; scale: score scale; headIdx: head; lane: lane 0..31; tgAcc: [32 * headDim] f32 shared scratch; tgStats: [96] f32 shared scratch (running max, sum, rescale).
// Helper for one block of 32 lanes per head, no launch geometry.
__device__ __forceinline__ void mg_cached_self_attention(
    const float* q,
    const float* kCache,
    const float* vCache,
    float* out,
    int nHeads,
    int headDim,
    int cacheCapacity,
    int validLen,
    int windowStart,
    float scale,
    unsigned int headIdx,
    unsigned int lane,
    float* tgAcc,
    float* tgStats
) {
    (void)cacheCapacity;
    if ((int)headIdx >= nHeads) return;

    int first = windowStart < 0 ? 0 : windowStart;
    if (first > validLen) first = validLen;

    unsigned int qOffset = headIdx * (unsigned int)headDim;
    size_t headOff = (size_t)headIdx * (size_t)headDim;
    size_t posStride = (size_t)nHeads * (size_t)headDim;

    float* myAcc = tgAcc + lane * (unsigned int)headDim;
    for (int d = 0; d < headDim; d++) {
        myAcc[d] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;
    bool firstKey = true;

    for (int sk = first + (int)lane; sk < validLen; sk += MG_CACHED_ATTN_LANES) {
        size_t kOffset = (size_t)sk * posStride + headOff;
        float score = 0.0f;
        for (int dk = 0; dk < headDim; dk++) {
            score += q[qOffset + dk] * kCache[kOffset + dk];
        }
        score *= scale;

        float m_new = (m > score) ? m : score;
        float alpha = firstKey ? 0.0f : expf(m - m_new);
        float beta = expf(score - m_new);
        l = firstKey ? beta : (l * alpha + beta);
        m = m_new;
        for (int d = 0; d < headDim; d++) {
            myAcc[d] = myAcc[d] * alpha + beta * vCache[kOffset + d];
        }
        firstKey = false;
    }

    tgStats[lane] = firstKey ? -1e30f : m;
    tgStats[MG_CACHED_ATTN_LANES + lane] = firstKey ? 0.0f : l;
    __syncthreads();

    float gMax = -1e30f;
    for (int i = 0; i < MG_CACHED_ATTN_LANES; i++) {
        gMax = fmaxf(gMax, tgStats[i]);
    }
    float rescale = (gMax <= -1e29f) ? 0.0f : expf(tgStats[lane] - gMax);
    tgStats[2 * MG_CACHED_ATTN_LANES + lane] = rescale;
    __syncthreads();

    float denom = 0.0f;
    for (int i = 0; i < MG_CACHED_ATTN_LANES; i++) {
        denom += tgStats[MG_CACHED_ATTN_LANES + i] * tgStats[2 * MG_CACHED_ATTN_LANES + i];
    }
    float invL = denom > 0.0f ? 1.0f / denom : 0.0f;

    for (int d = (int)lane; d < headDim; d += MG_CACHED_ATTN_LANES) {
        float sum = 0.0f;
        for (int i = 0; i < MG_CACHED_ATTN_LANES; i++) {
            sum += tgAcc[i * headDim + d] * tgStats[2 * MG_CACHED_ATTN_LANES + i];
        }
        out[qOffset + d] = sum * invL;
    }
}

// Single-query attention against a capacity-strided position-major KV cache; see mg_cached_self_attention.
// q: [nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [nHeads, headDim] f32 write; nHeads, headDim, cacheCapacity: shape; validLen: written positions; windowStart: first position to attend; scale: score scale; dynamic shared memory: 32 * headDim accumulators followed by 96 per-lane stats.
// Launch: 1D, nHeads blocks of 32 threads; blockIdx.x = head, threadIdx.x = lane.
extern "C" __global__ void cached_self_attention_kernel(
    const float* q,
    const float* kCache,
    const float* vCache,
    float* out,
    int nHeads,
    int headDim,
    int cacheCapacity,
    int validLen,
    int windowStart,
    float scale
) {
    extern __shared__ float tgScratch[];
    float* tgAcc = tgScratch;
    float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q, kCache, vCache, out, nHeads, headDim, cacheCapacity, validLen, windowStart, scale,
                             blockIdx.x, threadIdx.x, tgAcc, tgStats);
}

// cached_self_attention for several query rows at once: row r sits at absolute position queryStart + r and attends keys [windowStart(r), queryStart + r] (causal with an offset, as a prefill after a prefilled cache needs).
// q: [numQueries, nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read (position-major, keys already stored); out: [numQueries, nHeads, headDim] f32 write; nHeads, headDim, cacheCapacity: shape; queryStart: position of row 0; numQueries: query rows; context: sliding window (0 = unbounded); scale: score scale; dynamic shared memory: (32 * headDim + 96) floats.
// Launch: 2D, (nHeads, numQueries) blocks of 32 threads; blockIdx.x = head, blockIdx.y = query row.
extern "C" __global__ void cached_self_attention_batched_kernel(
    const float* q,
    const float* kCache,
    const float* vCache,
    float* out,
    int nHeads,
    int headDim,
    int cacheCapacity,
    int queryStart,
    int numQueries,
    int context,
    float scale
) {
    int row = (int)blockIdx.y;
    if (row >= numQueries) return;

    int validLen = queryStart + row + 1;
    int windowStart = 0;
    if (context > 0 && validLen > context) {
        windowStart = validLen - context;
    }

    size_t rowOff = (size_t)row * (size_t)nHeads * (size_t)headDim;
    extern __shared__ float tgScratch[];
    float* tgAcc = tgScratch;
    float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q + rowOff, kCache, vCache, out + rowOff,
                              nHeads, headDim, cacheCapacity, validLen, windowStart, scale,
                              blockIdx.x, threadIdx.x, tgAcc, tgStats);
}

// State-block variant of cached_self_attention_kernel (backend/mathState.go): the position comes from state[0], so a compiled program serves every decode step.
// q: [nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [nHeads, headDim] f32 write; state: i32 state block read; nHeads, headDim, cacheCapacity: shape; window: sliding window (0 = unbounded); scale: score scale; dynamic shared memory: (32 * headDim + 96) floats.
// Launch: 1D, nHeads blocks of 32 threads; blockIdx.x = head.
extern "C" __global__ void cached_self_attention_dev_kernel(
    const float* q, const float* kCache, const float* vCache, float* out, const int* state,
    int nHeads, int headDim, int cacheCapacity, int window, float scale
) {
    int validLen = state[0] + 1;
    int windowStart = (window > 0 && validLen > window) ? validLen - window : 0;
    extern __shared__ float tgScratch[];
    float* tgAcc = tgScratch;
    float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q, kCache, vCache, out, nHeads, headDim, cacheCapacity, validLen, windowStart, scale,
                             blockIdx.x, threadIdx.x, tgAcc, tgStats);
}

// State-block variant of cached_self_attention_batched_kernel: the first query position is state[0], so a compiled program serves every step.
// q: [numQueries, nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [numQueries, nHeads, headDim] f32 write; state: i32 state block read; nHeads, headDim, cacheCapacity: shape; numQueries: query rows; context: sliding window (0 = unbounded); scale: score scale; dynamic shared memory: (32 * headDim + 96) floats.
// Launch: 2D, (nHeads, numQueries) blocks of 32 threads; blockIdx.x = head, blockIdx.y = query row.
extern "C" __global__ void cached_self_attention_batched_dev_kernel(
    const float* q, const float* kCache, const float* vCache, float* out, const int* state,
    int nHeads, int headDim, int cacheCapacity, int numQueries, int context, float scale
) {
    int row = (int)blockIdx.y;
    if (row >= numQueries) return;
    int validLen = state[0] + row + 1;
    int windowStart = 0;
    if (context > 0 && validLen > context) windowStart = validLen - context;
    size_t rowOff = (size_t)row * (size_t)nHeads * (size_t)headDim;
    extern __shared__ float tgScratch[];
    float* tgAcc = tgScratch;
    float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q + rowOff, kCache, vCache, out + rowOff,
                             nHeads, headDim, cacheCapacity, validLen, windowStart, scale,
                             blockIdx.x, threadIdx.x, tgAcc, tgStats);
}

// Appends rows at the position held in the state block: dst[(state[0] + r) * rowElems + i] = src[r * rowElems + i].
// src: [rows * rowElems] f32 read; dst: f32 KV buffer write; state: i32 state block (0 = tokenPos) read; total: rows * rowElems; rowElems: floats per row.
// Launch: 1D, total threads; no stride loop.
extern "C" __global__ void write_rows_dev_kernel(
    const float* src,
    float* dst,
    const int* state,
    int total,
    int rowElems
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= total) return;
    dst[(size_t)state[0] * (size_t)rowElems + (size_t)i] = src[i];
}

#endif // ATTENTION_CU
