#include <metal_stdlib>
using namespace metal;

// Bounds the per-thread accumulator of mg_windowed_attention and mg_cross_attention: a wider head is computed in slices of this many dims.
#define MG_ATTN_HEAD_SLICE 160

// Bidirectional attention within each [segs[w], segs[w+1]) window of tokens (every token attends to all tokens of its own window); numSegs == 1 with segs = [0, numTokens] is plain full attention. One thread per (head, query token), single-pass online softmax. id is decomposed as (head, token) so the 32 lanes of a SIMD group share k/v addresses (broadcast reads). queryStart/queryCount restrict one dispatch to a chunk of query rows so a full-attention layer can be split below the OS GPU watchdog; chunking does not change any row's result.
// q, k, v, out: [numTokens, nHeads, headDim] f32, token-major (q, k, v read; out write); segs: [numSegs + 1] i32 raw-token boundaries, segs[0] = 0, segs[numSegs] = numTokens; numSegs, numTokens, nHeads, headDim: shape; scale: score scale; queryStart, queryCount: query rows computed; id: global thread index.
// Launch: 1D, queryCount * nHeads threads; threads past that return.
inline void mg_windowed_attention(
    device const float* q,
    device const float* k,
    device const float* v,
    device const int32_t* segs,
    device float* out,
    int numSegs,
    int numTokens,
    int nHeads,
    int headDim,
    float scale,
    int queryStart,
    int queryCount,
    uint id
) {
    uint total = (uint)(queryCount * nHeads);
    if (id >= total) return;

    // id decomposes as (head, token-within-chunk), not (token, head): each SIMD group of 32 ids
    // then shares the same head and segStart/segEnd, so k[j]/v[j] below is the same address for
    // all 32 lanes -- a hardware broadcast read instead of 32 independent ones. This dropped a
    // real full-attention layer (2204-3600 tokens) from ~2.6s to a small fraction of that.
    // Window-attention layers stay correct either way and are already cheap, though they lose
    // some of this broadcast benefit where their windows don't line up with 32-token boundaries.
    int h = (int)(id / (uint)queryCount);
    int i = queryStart + (int)(id % (uint)queryCount);

    int segStart = 0, segEnd = numTokens;
    for (int w = 0; w < numSegs; w++) {
        if (i >= segs[w] && i < segs[w + 1]) {
            segStart = segs[w];
            segEnd = segs[w + 1];
            break;
        }
    }

    int rowStride = nHeads * headDim;
    device const float* qi = q + (size_t)i * (size_t)rowStride + (size_t)h * (size_t)headDim;

    // The accumulator holds MG_ATTN_HEAD_SLICE dims, so a wider head runs the softmax once per slice of that
    // many output dims, recomputing the scores; a head of up to MG_ATTN_HEAD_SLICE dims is one slice.
    device float* oi = out + (size_t)i * (size_t)rowStride + (size_t)h * (size_t)headDim;
    for (int d0 = 0; d0 < headDim; d0 += MG_ATTN_HEAD_SLICE) {
        const int dn = min(headDim - d0, MG_ATTN_HEAD_SLICE);
        float m = -1e30f;
        float l = 0.0f;
        float oLocal[MG_ATTN_HEAD_SLICE];
        for (int d = 0; d < dn; d++) {
            oLocal[d] = 0.0f;
        }

        for (int j = segStart; j < segEnd; j++) {
            device const float* kj = k + (size_t)j * (size_t)rowStride + (size_t)h * (size_t)headDim;
            float s = 0.0f;
            for (int d = 0; d < headDim; d++) {
                s += qi[d] * kj[d];
            }
            s *= scale;

            float newMax = max(m, s);
            float alpha = (j == segStart) ? 0.0f : exp(m - newMax);
            float beta = exp(s - newMax);
            l = (j == segStart) ? beta : (l * alpha + beta);
            m = newMax;

            device const float* vj = v + (size_t)j * (size_t)rowStride + (size_t)h * (size_t)headDim;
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
kernel void windowed_attention_kernel(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const int32_t* segs [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int32_t& numSegs [[buffer(5)]],
    constant int32_t& numTokens [[buffer(6)]],
    constant int32_t& nHeads [[buffer(7)]],
    constant int32_t& headDim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant int32_t& queryStart [[buffer(10)]],
    constant int32_t& queryCount [[buffer(11)]],
    uint id [[thread_position_in_grid]]
) {
    mg_windowed_attention(q, k, v, segs, out, (int)numSegs, (int)numTokens, (int)nHeads, (int)headDim, scale, (int)queryStart, (int)queryCount, id);
}


// Single-pass online-softmax attention for one (batch, query row, head) per thread over head-major tensors; a head wider than MG_ATTN_HEAD_SLICE is computed in slices.
// q: [batch, nHeads, seqLenQ, headDim] f32 read; k, v: [batch, nHeads, seqLenKV, headDim] f32 read; out: [batch, nHeads, seqLenQ, headDim] f32 write; batch, seqLenQ, seqLenKV, nHeads, headDim: shape; scale: score scale; isCausal: nonzero masks keys beyond the query row; id: global thread index.
// Launch: 1D, batch * seqLenQ * nHeads threads; threads past that return.
inline void mg_cross_attention(
    device const float* q,
    device const float* k,
    device const float* v,
    device float* out,
    int batch,
    int seqLenQ,
    int seqLenKV,
    int nHeads,
    int headDim,
    float scale,
    int isCausal,
    uint id
) {
    uint totalThreads = batch * seqLenQ * nHeads;
    if (id >= totalThreads) return;

    uint h = id % nHeads;
    uint tmp = id / nHeads;
    uint s = tmp % seqLenQ;
    uint b = tmp / seqLenQ;

    uint qOffset = ((b * nHeads + h) * seqLenQ + s) * headDim;
    uint outOffset = ((b * nHeads + h) * seqLenQ + s) * headDim;

    uint limit = (isCausal != 0) ? min((uint)(s + 1), (uint)seqLenKV) : (uint)seqLenKV;

    // The accumulator holds MG_ATTN_HEAD_SLICE dims, so a wider head runs the softmax once per slice of that many
    // output dims, recomputing the scores over the full head; a head of up to MG_ATTN_HEAD_SLICE dims is one slice.
    for (int d0 = 0; d0 < headDim; d0 += MG_ATTN_HEAD_SLICE) {
        const int dn = min(headDim - d0, MG_ATTN_HEAD_SLICE);
        float m = -1e30f;
        float l = 0.0f;
        float oLocal[MG_ATTN_HEAD_SLICE];
        for (int d = 0; d < dn; d++) {
            oLocal[d] = 0.0f;
        }

        for (uint sk = 0; sk < limit; sk++) {
            uint kOffset = ((b * nHeads + h) * seqLenKV + sk) * headDim;
            float score = 0.0f;
            for (int dk = 0; dk < headDim; dk++) {
                score += q[qOffset + dk] * k[kOffset + dk];
            }
            score *= scale;

            float m_new = (m > score) ? m : score;
            float alpha = (sk == 0) ? 0.0f : exp(m - m_new);
            float beta = (sk == 0) ? 1.0f : exp(score - m_new);

            l = (sk == 0) ? 1.0f : (l * alpha + beta);
            m = m_new;

            uint vOffset = kOffset + (uint)d0;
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
// Launch: 1D, one thread per (batch, query row, head); batch * seqLenQ * nHeads threads.
kernel void cross_attention_kernel(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& batch [[buffer(4)]],
    constant int32_t& seqLenQ [[buffer(5)]],
    constant int32_t& seqLenKV [[buffer(6)]],
    constant int32_t& nHeads [[buffer(7)]],
    constant int32_t& headDim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant int32_t& isCausal [[buffer(10)]],
    uint id [[thread_position_in_grid]]
) {
    mg_cross_attention(q, k, v, out, (int)batch, (int)seqLenQ, (int)seqLenKV, (int)nHeads, (int)headDim, scale, (int)isCausal, id);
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
inline int mg_fd_row_chunk(int span) {
    int n = clamp((span + 31) / 32, 1, MG_FA_MAX_SPLITS);
    return (span + n - 1) / n;
}

// End (exclusive) of a tree row's key range: one past the highest tile slot its 64-bit visibility mask sets, tBase for an empty mask. A tree row's mask holds its ancestors and itself, so this is its own slot + 1; a block-bidirectional row (every slot of its block set) sees to the block's end.
// tBase: tile base slot; mLo, mHi: mask of tile slots 0-31 and 32-63.
// Per-thread helper, no launch geometry.
inline int mg_tree_row_end(int tBase, uint mLo, uint mHi) {
    if (mHi != 0u) return tBase + 64 - (int)clz(mHi);
    if (mLo != 0u) return tBase + 32 - (int)clz(mLo);
    return tBase;
}

// One query row of a matrix-unit attention unit: where its record goes and which keys it sees.
struct MgFdRow {
    bool active;
    uint bh;
    int s0, s1, tBase;
    uint mLo, mHi;
};

// Describes query qi of (sequence b, KV head kvHead) for split sp, the way flash_decode_partial_kernel's scalar walk
// derives one (row, head, split) item. qi orders the rows of the sequence, then the query heads of the KV head.
inline MgFdRow mg_fd_row(uint qi, uint b, uint kvHead, uint sp, uint T, uint B, uint nHeads, uint gqa, uint qPerSeqKV,
                         int tokenPos, uint windowSize, bool treeMode, device const int* seqPos) {
    MgFdRow r;
    uint bt = b * T + qi / gqa;
    r.active = qi < qPerSeqKV && bt < B;
    r.bh = bt * nHeads + kvHead * gqa + qi % gqa;
    r.s0 = 0; r.s1 = 0; r.tBase = 0; r.mLo = 0u; r.mHi = 0u;
    if (!r.active) return r;
    int seqLen = (seqPos ? seqPos[bt] : tokenPos) + 1;
    int sStart = ((int)windowSize > 0 && seqLen > (int)windowSize) ? (seqLen - (int)windowSize) : 0;
    int sEnd = seqLen;
    if (treeMode) {
        r.mLo = (uint)seqPos[2 * B + bt];
        r.mHi = (uint)seqPos[3 * B + bt];
        r.tBase = seqPos[4 * B + bt];
        sEnd = mg_tree_row_end(r.tBase, r.mLo, r.mHi);
    }
    int spanB = max(sEnd - sStart, 1);
    int chunk = mg_fd_row_chunk(spanB);
    r.s0 = sStart + (int)sp * chunk;
    r.s1 = min(r.s0 + chunk, sEnd);
    return r;
}

// Whether row r attends key s: inside its split's range and, for a tree row, set in its mask.
inline bool mg_fd_row_sees(thread const MgFdRow& r, int s, bool treeMode) {
    if (!r.active || s < r.s0 || s >= r.s1) return false;
    if (!treeMode || s < r.tBase) return true;
    const int jn = s - r.tBase;
    const uint bit = (jn < 32) ? ((r.mLo >> jn) & 1u) : ((jn < 64) ? ((r.mHi >> (jn - 32)) & 1u) : 0u);
    return bit != 0u;
}

// The matrix-unit form of flash_decode_partial_kernel for headDim <= 128 (a multiple of 8) when a sequence has at
// least eight queries per KV head (a prefill tile, a block-diffusion pass, wide GQA): a simdgroup takes eight
// queries that read the same keys (rows of one sequence, query heads of one KV head) and one split, and walks the
// split's keys eight at a time in fp32 8x8 fragments: S = Q K^T, the online softmax on S's elements, O = O * alpha +
// P V. The scalar walk spent a 32-lane reduction and a scalar softmax on every (query, key) for one float4 of dot
// product per lane, which bound it by instruction count; here a key block costs two fragment products per 8 dims for
// eight queries. Records, split count and range rules are the scalar walk's, so the merge is shared.
// Each lane reads and writes its own two elements of a fragment (thread_elements: row er, columns ec and ec + 1), so
// nothing goes through threadgroup memory: a value handed between lanes through it and a fragment load was not
// reliably ordered by simdgroup_barrier while the threadgroup's other simdgroups ran (the PyTorch-checked decode
// tests failed on whichever position a busy neighbour hit). O stays in registers (16 fragments); Q is rebuilt from its
// row for every key block instead of held as 16 more fragments, because with both resident the dispatch faulted the
// GPU now and then inside a full model's command buffer (a GPU hang reported on the encoder, with every load already
// clamped in range): on 6 of 8 block-diffusion benchmark sweeps, and on none of 5 without them.
// K and V fragments load straight from the cache where the block is whole and contiguous, element by element where
// not.
// FULL: headDim is 128 (16 fragments), so the fragment loops carry no bound and their loads sit behind no branch: the
// runtime bound cost 7% of a decode step and 9% of a prefill tile at 32 query heads over 4 KV heads.
// worker, nWorkers: this simdgroup's index and the simdgroup count; lane: lane index; other arguments as
// flash_decode_partial_kernel's, after its prologue.
template <bool FULL>
inline void mg_fd_partial_mma(
    device const float* q, device const float* kCache, device const float* vCache, device float* partials,
    uint B, uint nHeads, uint nKVHeads, int hd, uint windowSize, float scale, float softcap, uint circularWindow,
    device const int* seqPos, uint T, int tokenPos, size_t headStrideSlots, size_t perSeqKV, uint gqa, uint nSplits,
    bool treeMode, uint worker, uint nWorkers, uint lane
) {
    const uint kvH = max(1u, nKVHeads);
    const uint nSeq = (B + T - 1u) / T;
    const uint qPerSeqKV = T * gqa;
    const uint nQG = (qPerSeqKV + 7u) / 8u;
    const uint totalUnits = nSeq * kvH * nQG * nSplits;
    const int hd8 = hd / 8;
    const uint pstride = (uint)hd + 2u;
    const int cw = (int)circularWindow;
    // The lane's elements of an 8x8 fragment: row er, columns ec and ec + 1. The lanes of one row differ in lane
    // bits 0 and 3, which the row reductions exchange.
    const uint er = ((lane >> 4) << 2) + ((lane >> 1) & 3u);
    const uint ec = (((lane >> 3) & 1u) << 2) + ((lane & 1u) << 1);

    for (uint unit = worker; unit < totalUnits; unit += nWorkers) {
        uint sp = unit % nSplits;
        uint rest = unit / nSplits;
        uint qg = rest % nQG;
        rest /= nQG;
        uint kvHead = rest % kvH;
        uint b = rest / kvH;

        MgFdRow r = mg_fd_row(qg * 8u + er, b, kvHead, sp, T, B, nHeads, gqa, qPerSeqKV, tokenPos, windowSize, treeMode, seqPos);
        const bool live = r.active && r.s0 < r.s1;
        const int u0 = simd_min(live ? r.s0 : INT_MAX);
        const int u1 = simd_max(live ? r.s1 : INT_MIN);
        // Every address below is a valid one even where its value is dropped: an inactive row reads row 0 and a key
        // past u1 reads key u1 - 1, so no load depends on the compiler keeping a guard in front of it.
        device const float* qRow = q + (size_t)(r.active ? r.bh : 0u) * (size_t)hd;

        simdgroup_float8x8 Of[16];
#pragma unroll
        for (int i = 0; i < 16; i++) Of[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float m = -1e30f, l = 0.0f;
        const size_t kvSeqBase = (size_t)b * perSeqKV + ((size_t)kvHead * headStrideSlots) * (size_t)hd;
        // slotOf: the cache slot of key s (the ring wraps it).
        #define MG_FD_SLOT(s) ((size_t)((cw != 0) ? ((s) % cw) : (s)) * (size_t)hd)

        for (int t0 = u0; t0 < u1; t0 += 8) {
            const bool direct = t0 + 8 <= u1 && (cw == 0 || (t0 % cw) + 8 <= cw);
            device const float* kBlk = kCache + kvSeqBase + MG_FD_SLOT(t0);
            device const float* vBlk = vCache + kvSeqBase + MG_FD_SLOT(t0);
            // Keys of the lane's K^T columns, and of its V row; past u1 they read as zero.
            const int kc0 = t0 + (int)ec, kc1 = kc0 + 1, kr = t0 + (int)er;

            simdgroup_float8x8 S = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
            for (int i = 0; i < 16; i++) {
                if (FULL || i < hd8) {
                    simdgroup_float8x8 Kt;
                    if (direct) {
                        simdgroup_load(Kt, kBlk + i * 8, (ulong)hd, ulong2(0, 0), true);
                    } else {
                        thread auto& e = Kt.thread_elements();
                        const float k0 = kCache[kvSeqBase + MG_FD_SLOT(min(kc0, u1 - 1)) + (size_t)(i * 8) + er];
                        const float k1 = kCache[kvSeqBase + MG_FD_SLOT(min(kc1, u1 - 1)) + (size_t)(i * 8) + er];
                        e[0] = kc0 < u1 ? k0 : 0.0f;
                        e[1] = kc1 < u1 ? k1 : 0.0f;
                    }
                    simdgroup_float8x8 Qi;
                    {
                        thread auto& e = Qi.thread_elements();
                        e[0] = r.active ? qRow[i * 8 + (int)ec] : 0.0f;
                        e[1] = r.active ? qRow[i * 8 + (int)ec + 1] : 0.0f;
                    }
                    simdgroup_multiply_accumulate(S, Qi, Kt, S);
                }
            }

            thread auto& se = S.thread_elements();
            float s0 = se[0] * scale, s1 = se[1] * scale;
            if (softcap > 0.0f) { s0 = softcap * tanh(s0 / softcap); s1 = softcap * tanh(s1 / softcap); }
            const bool v0 = mg_fd_row_sees(r, kc0, treeMode);
            const bool v1 = mg_fd_row_sees(r, kc1, treeMode);
            float x = max(v0 ? s0 : -1e30f, v1 ? s1 : -1e30f);
            x = max(x, simd_shuffle_xor(x, 1));
            x = max(x, simd_shuffle_xor(x, 8));
            const float nm = max(m, x);
            const float alpha = exp(m - nm);
            const float p0 = v0 ? exp(s0 - nm) : 0.0f, p1 = v1 ? exp(s1 - nm) : 0.0f;
            float z = p0 + p1;
            z += simd_shuffle_xor(z, 1);
            z += simd_shuffle_xor(z, 8);
            l = l * alpha + z;
            m = nm;

            simdgroup_float8x8 P;
            {
                thread auto& pe = P.thread_elements();
                pe[0] = p0;
                pe[1] = p1;
            }
#pragma unroll
            for (int i = 0; i < 16; i++) {
                if (FULL || i < hd8) {
                    simdgroup_float8x8 Vf;
                    if (direct) {
                        simdgroup_load(Vf, vBlk + i * 8, (ulong)hd);
                    } else {
                        thread auto& e = Vf.thread_elements();
                        const bool in = kr < u1;
                        device const float* vRow = vCache + kvSeqBase + MG_FD_SLOT(min(kr, u1 - 1)) + (size_t)(i * 8) + ec;
                        const float w0 = vRow[0], w1 = vRow[1];
                        e[0] = in ? w0 : 0.0f;
                        e[1] = in ? w1 : 0.0f;
                    }
                    thread auto& oe = Of[i].thread_elements();
                    oe[0] *= alpha;
                    oe[1] *= alpha;
                    simdgroup_multiply_accumulate(Of[i], P, Vf, Of[i]);
                }
            }
        }
        #undef MG_FD_SLOT

        // Every lane stays on the unit loop's path (the next unit's simd_min and fragment products need all 32);
        // only the stores of an inactive row's lanes are skipped.
        device float* out = partials + (size_t)((r.active ? r.bh : 0u) * nSplits + sp) * (size_t)pstride;
        if (r.active && ec == 0u) {
            out[0] = live ? m : -1e30f;
            out[1] = live ? l : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 16; i++) {
            if (FULL || i < hd8) {
                thread auto& oe = Of[i].thread_elements();
                if (r.active) {
                    out[2 + i * 8 + (int)ec] = oe[0];
                    out[2 + i * 8 + (int)ec + 1] = oe[1];
                }
            }
        }
    }
}

// The fp32 KV rows of one (sequence, KV head) for mg_fd_walk: k and v point at slot 0 of the head.
struct MgFdKVF32 {
    device const float* k;
    device const float* v;
    int hd;
    float4 key(int slot, int d4) const { return ((device const float4*)(k + (size_t)slot * (size_t)hd))[d4]; }
    float4 val(int slot, int d4) const { return ((device const float4*)(v + (size_t)slot * (size_t)hd))[d4]; }
};

// The keys a row of flash_decode_partial_kernel (and its quantised twins) sees inside its split: all, or for a tree
// verification row (tree) the tile slots its 64-bit mask sets (slots before tBase are context and always seen).
// Key policy of mg_fd_walk: sees(s) whether the row attends key s, bias(s, lane) the lane's share of an additive
// score term (none here), masks() whether an unseen key's V must be zeroed (a masked tree slot may hold anything).
struct MgFdTreeKeys {
    bool tree;
    int tBase;
    uint mLo, mHi;
    bool sees(int s) const {
        if (!tree || s < tBase) return true;
        const int jn = s - tBase;
        return ((jn < 32) ? ((mLo >> jn) & 1u) : ((jn < 64) ? ((mHi >> (jn - 32)) & 1u) : 0u)) != 0u;
    }
    float bias(int s, uint lane) const { return 0.0f; }
    bool masks() const { return tree; }
};

// The scalar walk of one (row, head, split) item of the split-KV decode partials (flash_decode_partial_kernel, its
// quantised, relative-bias and QSA twins): keys [s0, s1) in blocks of KB (2, 4 or 8), each lane holding NI float4
// slots of the row (dims 4 * (lane + 32 * i4), so NI = 1, 2, 4 covers headDim 128, 256, 512). A block's KB partial
// dots are reduced with a reduce-scatter (KB - 1 + log2(32 / KB) shuffles for KB keys instead of a 5-shuffle sum per
// key) that leaves one key per group of 32 / KB lanes (lane bits 4, 3, ... are the key's bits from the top), so the
// block's exps, max and sum run once on the lanes, and the output is rescaled once per block. The KB keys' loads do
// not depend on the running softmax and no load sits behind a branch (a lane past hd4 reads slot hd4 - 1 against a
// zero query), so they are in flight together; one key at a time behind a guarded load left a split latency bound (a
// 4k-context decode step reached 32 GB/s). Blocks start at s0, so a row's sums depend on its own key range alone
// (batch invariance, see mg_fd_row_chunk). A key past s1 reads key s1 - 1 and is dropped; a key the policy does not
// see is dropped the same way (its V zeroed where keys.masks()), and a block with no seen key is skipped whole.
// kv: K/V accessor (key(slot, d4), val(slot, d4)); keys: key policy (sees, bias, masks; MgFdTreeKeys); qRow: the
// query row; hd4: headDim / 4; cw: ring length (0 = linear); scale, softcap: score = scale <q, k> + bias, then
// softcap * tanh(score / softcap) when softcap > 0; m, l, o: the record (o[i4] is dims 4 * (lane + 32 * i4) .. + 3;
// slots past NI stay zero).
// Helper for one simdgroup, no launch geometry.
template <int NI, int KB, typename KV, typename KEYS>
inline void mg_fd_walk_blocks(
    thread const KV& kv, thread const KEYS& keys, device const float* qRow, int hd4, int s0, int s1, int cw, float scale,
    float softcap, uint lane, thread float& mOut, thread float& lOut, thread float4 (&o)[4]
) {
    float4 qv[NI];
    int dd[NI];
#pragma unroll
    for (int i4 = 0; i4 < NI; i4++) {
        const int d4 = (int)lane + i4 * 32;
        dd[i4] = min(d4, max(hd4 - 1, 0));
        qv[i4] = d4 < hd4 ? ((device const float4*)qRow)[dd[i4]] : float4(0.0f);
    }
#pragma unroll
    for (int i4 = 0; i4 < 4; i4++) o[i4] = float4(0.0f);
    // The lane's key: lane bit 4 is the key's top bit, bit 3 the next, down to bit 5 - log2(KB).
    constexpr uint lowBit = 32u / (uint)KB;
    const int myKey = (int)(lane / lowBit);
    const bool masks = keys.masks();
    float m = -1e30f, l = 0.0f;

    for (int t0 = s0; t0 < s1; t0 += KB) {
        const int s = t0 + myKey;
        const bool vis = s < s1 && keys.sees(s);
        if (!simd_any(vis)) continue;
        int slot[KB];
        float part[KB];
#pragma unroll
        for (int j = 0; j < KB; j++) {
            const int sj = min(t0 + j, s1 - 1);
            slot[j] = (cw != 0) ? (sj % cw) : sj;
            float acc = 0.0f;
#pragma unroll
            for (int i4 = 0; i4 < NI; i4++) acc += dot(qv[i4], kv.key(slot[j], dd[i4]));
            part[j] = acc * scale + keys.bias(sj, lane);
        }
        // Reduce-scatter: each level halves the keys a lane holds (the lane with the mask bit set keeps the upper
        // half), until the lane holds a partial of its own key only; the xors below lowBit finish the sum.
#pragma unroll
        for (int n = KB / 2, mask = 16; n >= 1; n /= 2, mask /= 2) {
            const bool hi = (lane & (uint)mask) != 0u;
#pragma unroll
            for (int j = 0; j < n; j++) {
                const float keep = hi ? part[j + n] : part[j];
                const float send = hi ? part[j] : part[j + n];
                part[j] = keep + simd_shuffle_xor(send, (ushort)mask);
            }
        }
        float sc = part[0];
#pragma unroll
        for (uint mask = lowBit / 2u; mask >= 1u; mask /= 2u) sc += simd_shuffle_xor(sc, (ushort)mask);

        if (softcap > 0.0f) sc = softcap * tanh(sc / softcap);
        sc = vis ? sc : -1e30f;
        float bm = sc;
#pragma unroll
        for (uint mask = lowBit; mask <= 16u; mask *= 2u) bm = max(bm, simd_shuffle_xor(bm, (ushort)mask));
        const float nm = max(m, bm);
        const float alpha = exp(m - nm);
        const float p = vis ? exp(sc - nm) : 0.0f;
        float ps = p;
#pragma unroll
        for (uint mask = lowBit; mask <= 16u; mask *= 2u) ps += simd_shuffle_xor(ps, (ushort)mask);
        l = l * alpha + ps;
        m = nm;

#pragma unroll
        for (int i4 = 0; i4 < NI; i4++) o[i4] *= alpha;
#pragma unroll
        for (int j = 0; j < KB; j++) {
            const float pj = simd_shuffle(p, (ushort)(j * (int)lowBit));
#pragma unroll
            for (int i4 = 0; i4 < NI; i4++) {
                float4 vv = kv.val(slot[j], dd[i4]);
                if (masks) vv = (pj != 0.0f) ? vv : float4(0.0f);
                o[i4] += pj * vv;
            }
        }
    }
    mOut = m;
    lOut = l;
}

// mg_fd_walk_blocks for any headDim <= 512: one, two or four float4 slots per lane in blocks of KB1, KB1 / 2 or
// KB1 / 4 keys (at least one). The block shrinks as the row widens so that a block's loads (NI * KB float4 per lane)
// stay at KB1: with sixteen in flight (8 keys at headDim 256) the pipelines dropped to 384 threads per threadgroup
// (from 512 for the fp32 kernel, which also holds the matrix-unit walk) and their dispatches hung the GPU now and
// then, on the scalar and the matrix-unit path and in the quantised kernels alike (the same fault mg_fd_partial_mma's
// comment records). KB1 = 8 for the plain partials; the relative-bias walk takes 4 (see mg_fd_partial_relb).
// Arguments as mg_fd_walk_blocks.
// Helper for one simdgroup, no launch geometry.
template <int KB1, typename KV, typename KEYS>
inline void mg_fd_walk(
    thread const KV& kv, thread const KEYS& keys, device const float* qRow, int hd4, int s0, int s1, int cw, float scale,
    float softcap, uint lane, thread float& m, thread float& l, thread float4 (&o)[4]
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
// pOut: the record write; s0, s1: the split's key range (an empty one stores m = -1e30, l = 0).
// Helper for one simdgroup, no launch geometry.
inline void mg_fd_store_record(device float* pOut, int hd4, int s0, int s1, float m, float l, thread const float4 (&o)[4],
                               uint lane) {
    if (s0 >= s1) { m = -1e30f; l = 0.0f; }
    if (lane == 0) { pOut[0] = m; pOut[1] = l; }
#pragma unroll
    for (int i4 = 0; i4 < 4; i4++) {
        const int d4 = (int)lane + i4 * 32;
        if (d4 >= hd4) continue;
        device float* d = pOut + 2 + d4 * 4;
        d[0] = o[i4].x;
        d[1] = o[i4].y;
        d[2] = o[i4].z;
        d[3] = o[i4].w;
    }
}

// Batched split-KV decode attention, partial pass: one online-softmax record per (row, head, split), written as [m, l, sum_s exp(score - m) * V[d]] (headDim + 2 floats, headDim <= 512). tokenPos/maxSeqLen come from state; tree-verification rows are described in the body.
// q: [B, nHeads, headDim] f32 read; kCache, vCache: [B, nKVHeads, maxSeqLen, headDim] f32 read (per-sequence KV region); partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 write; state: u32 state block read; B, nHeads, nKVHeads, headDim: shape; windowSize: sliding window (0 = none); scale: score scale; softcap: tanh cap (<= 0 = none); circularWindow: ring length (0 = linear); seqPos: [B] i32 per-row positions (tree rows: five arrays of B) or null.
kernel void flash_decode_partial_kernel(
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, head, split) grid-strided.
    device const float* q [[buffer(0)]],
    device const float* kCache [[buffer(1)]],
    device const float* vCache [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device atomic_uint* state [[buffer(4)]],
    constant uint32_t& B [[buffer(5)]],
    constant uint32_t& nHeads [[buffer(6)]],
    constant uint32_t& nKVHeads [[buffer(7)]],
    constant uint32_t& headDim [[buffer(8)]],
    constant uint32_t& windowSize [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant float& softcap [[buffer(11)]],
    constant uint32_t& circularWindow [[buffer(12)]],
    device const int* seqPos [[buffer(13)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint numTGs [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint32_t tokenPos = atomic_load_explicit(state + 0, memory_order_relaxed);
    uint32_t maxSeqLen = atomic_load_explicit(state + 1, memory_order_relaxed);
    // T = query rows per sequence (state word 13): 1 is decode; T > 1 is batched prefill where B is the total row count B*T, row bt belongs to sequence bt / T and attends [0, seqPos[bt]].
    uint T = atomic_load_explicit(state + 13, memory_order_relaxed);
    if (T < 1u) T = 1u;
    int hd = (int)headDim;
    int hd4 = hd / 4;
    uint pstride = headDim + 2u;
    int gqaRatio = (nKVHeads > 0) ? ((int)nHeads / (int)nKVHeads) : 1;
    if (gqaRatio < 1) gqaRatio = 1;

    // Per-sequence KV region stride in floats (state word 12; the whole per-sequence region of the multi-layer pool); falls back to one layer's K plane when unset.
    size_t perSeqKV = (size_t)atomic_load_explicit(state + 12, memory_order_relaxed);
    if (perSeqKV == 0) perSeqKV = (size_t)nKVHeads * (size_t)maxSeqLen * (size_t)hd;

    uint simdGroupsPerTG = max(1u, tgSize / 32u);
    uint globalSimdId = tgId * simdGroupsPerTG + simdId;
    uint totalSimdGroups = max(1u, numTGs * simdGroupsPerTG);
    const uint nSplits = MG_FA_MAX_SPLITS;
    uint totalItems = B * max(1u, nHeads) * nSplits;

    // The fragment path walks eight query heads of one KV head together; it takes them only when they all belong to one
    // query row (gqa a multiple of 8). Eight queries of different rows would walk the union of their key ranges in
    // 8-key blocks aligned to it, so a row's sums would depend on its neighbours: a verification row of speculative
    // decoding would no longer match the same row decoded alone.
    if (hd % 8 == 0 && hd <= 128 && gqaRatio % 8 == 0) {
        if (hd == 128) {
            mg_fd_partial_mma<true>(q, kCache, vCache, partials, B, nHeads, nKVHeads, hd, windowSize, scale, softcap, circularWindow,
                seqPos, T, (int)tokenPos, (circularWindow != 0) ? (size_t)circularWindow : (size_t)maxSeqLen, perSeqKV,
                (uint)gqaRatio, nSplits, (atomic_load_explicit(state + 14, memory_order_relaxed) != 0u) && (seqPos != nullptr),
                globalSimdId, totalSimdGroups, simdLane);
        } else {
            mg_fd_partial_mma<false>(q, kCache, vCache, partials, B, nHeads, nKVHeads, hd, windowSize, scale, softcap, circularWindow,
                seqPos, T, (int)tokenPos, (circularWindow != 0) ? (size_t)circularWindow : (size_t)maxSeqLen, perSeqKV,
                (uint)gqaRatio, nSplits, (atomic_load_explicit(state + 14, memory_order_relaxed) != 0u) && (seqPos != nullptr),
                globalSimdId, totalSimdGroups, simdLane);
        }
        return;
    }

    for (uint item = globalSimdId; item < totalItems; item += totalSimdGroups) {
        uint sp = item % nSplits;
        uint bh = item / nSplits;
        uint bt = bh / nHeads;
        uint h = bh % nHeads;
        uint b = bt / T;   // real sequence (KV region index)
        int kvHead = (int)h / gqaRatio;

        int seqLen = (seqPos ? seqPos[bt] : (int)tokenPos) + 1;
        int sStart = ((int)windowSize > 0 && seqLen > (int)windowSize) ? (seqLen - (int)windowSize) : 0;
        // Tree verification (state[14] != 0): seqPos holds five arrays of B entries (position, KV slot, ancestor mask for slots 0-31, mask for slots 32-63, tile base slot). The key range ends at the last tile slot the row's mask makes visible (its own slot for a tree row, the tile's end for a block-bidirectional row) and tile slots outside the mask are skipped.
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
        // circularWindow = ring length R (0 = linear): per-head stride is R slots in ring mode, maxSeqLen otherwise.
        size_t headStrideSlots = (circularWindow != 0) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvSeqBase = (size_t)b * perSeqKV + ((size_t)kvHead * headStrideSlots) * (size_t)hd;

        float m, l;
        float4 o[4];
        const MgFdKVF32 kv = {kCache + kvSeqBase, vCache + kvSeqBase, hd};
        const MgFdTreeKeys keys = {treeRow, tBase, mLo, mHi};
        mg_fd_walk<8>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, softcap, simdLane, m, l, o);
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// Merges the MG_FA_MAX_SPLITS split records of one (row, head) at base into outRow, with an optional sink logit that
// joins the denominator and carries no value. Lane sp reads split sp's (m, l), so the maximum and the weights take two
// simdgroup reductions instead of a serial pass over the splits, and the value pass reads float2 slots with no load
// behind a branch (a lane past headDim / 2 reads the last slot and stores nothing; an empty split, l = 0, adds exactly
// zero through a select, so a stale record cannot reach the sum): its loads are all in flight together, where the
// guarded per-dim loads of every split had made a decode step's merge a chain of round trips. The value sum still runs
// over the splits in order.
// base: the row's records; pstride: headDim + 2; hd: headDim (even, <= 64 * N2); lane: simdgroup lane; outRow: write;
// hasSink, sinkV: sink logit.
// Helper for one simdgroup, no launch geometry.
template <int N2>
inline void mg_fd_merge_row(device const float* base, uint pstride, int hd, uint lane, device float* outRow, bool hasSink,
                            float sinkV) {
    const uint nSplits = MG_FA_MAX_SPLITS;
    device const float* own = base + (size_t)min(lane, nSplits - 1u) * (size_t)pstride;
    const float mS = lane < nSplits ? own[0] : -1e30f;
    const float lS = lane < nSplits ? own[1] : 0.0f;
    float m = simd_max(mS);
    if (hasSink) m = max(m, sinkV);
    const float w = lS != 0.0f ? exp(mS - m) : 0.0f;
    float l = simd_sum(lS * w);
    if (hasSink) l += exp(sinkV - m);

    const int h2 = hd / 2;
    int dd[N2];
    float2 acc[N2];
#pragma unroll
    for (int i = 0; i < N2; i++) {
        dd[i] = min((int)lane + i * 32, max(h2 - 1, 0));
        acc[i] = float2(0.0f);
    }
    for (uint sp = 0; sp < nSplits; sp++) {
        const float ws = simd_shuffle(w, (ushort)sp);
        device const float2* p2 = (device const float2*)(base + (size_t)sp * (size_t)pstride + 2);
#pragma unroll
        for (int i = 0; i < N2; i++) {
            const float2 x = p2[dd[i]];
            acc[i] += ws != 0.0f ? x * ws : float2(0.0f);
        }
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 1.0f;
#pragma unroll
    for (int i = 0; i < N2; i++) {
        const int d2 = (int)lane + i * 32;
        if (d2 < h2) ((device float2*)outRow)[d2] = acc[i] * inv;
    }
}

// mg_fd_merge_row for any even headDim <= 512.
// Arguments as mg_fd_merge_row.
// Helper for one simdgroup, no launch geometry.
inline void mg_fd_merge(device const float* base, uint pstride, int hd, uint lane, device float* outRow, bool hasSink,
                        float sinkV) {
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

// Merges the split records of flash_decode_partial_kernel with a log-sum-exp combine per (row, head).
// partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 read; out: [B, nHeads, headDim] f32 write; state: u32 state block (0 = tokenPos) read; B, nHeads, headDim: shape; windowSize: sliding window (0 = none).
// Launch: 1D, one simdgroup per (row, head) grid-strided over the threadgroups; threadgroup size a multiple of 32.
kernel void flash_decode_merge_kernel(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    device atomic_uint* state [[buffer(2)]],
    constant uint32_t& B [[buffer(3)]],
    constant uint32_t& nHeads [[buffer(4)]],
    constant uint32_t& headDim [[buffer(5)]],
    constant uint32_t& windowSize [[buffer(6)]],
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
        mg_fd_merge(base, pstride, (int)headDim, simdLane, out + (size_t)bh * (size_t)headDim, false, 0.0f);
    }
}

// Bounds the per-thread accumulator of mg_cached_self_attention; loops clamp rather than overrun.
#ifndef MG_ATTN_MAX_HEAD_DIM
#define MG_ATTN_MAX_HEAD_DIM 160
#endif

// Threads sharing one head's key loop in cached_self_attention_kernel (one SIMD group).
#ifndef MG_CACHED_ATTN_LANES
#define MG_CACHED_ATTN_LANES 32
#endif

// One query token against a KV cache with CAPACITY stride, laid out position-major [cacheCapacity][nHeads][headDim] with only [windowStart, validLen) written (unlike mg_cross_attention, whose head stride is seqLenKV). Online softmax; the 32 lanes split the key loop and the per-lane partials are merged through threadgroup memory.
// q: [nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [nHeads, headDim] f32 write; nHeads, headDim, cacheCapacity: shape; validLen: written positions; windowStart: first position to attend; scale: score scale; headIdx: head; lane: lane 0..31; tgAcc: [32 * headDim] f32 threadgroup scratch; tgStats: [96] f32 threadgroup scratch (running max, sum, rescale).
// Helper for one threadgroup of 32 lanes per head, no launch geometry.
inline void mg_cached_self_attention(
    device const float* q,
    device const float* kCache,
    device const float* vCache,
    device float* out,
    int nHeads,
    int headDim,
    int cacheCapacity,
    int validLen,
    int windowStart,
    float scale,
    uint headIdx,
    uint lane,
    threadgroup float* tgAcc,
    threadgroup float* tgStats
) {
    if (headIdx >= (uint)nHeads) return;

    int first = windowStart < 0 ? 0 : windowStart;
    if (first > validLen) first = validLen;

    uint qOffset = headIdx * (uint)headDim;
    size_t headOff = (size_t)headIdx * (size_t)headDim;
    size_t posStride = (size_t)nHeads * (size_t)headDim;

    // Each lane owns a strided subset of the keys and keeps its own
    // online-softmax partial. Splitting the KEY loop rather than the head
    // dimension is what makes this parallel at all: there are only
    // nHeads heads (8 or 16 here), so a thread-per-head kernel leaves a
    // GPU with hundreds of cores running eight threads.
    threadgroup float* myAcc = tgAcc + lane * (uint)headDim;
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
        float alpha = firstKey ? 0.0f : exp(m - m_new);
        float beta = exp(score - m_new);
        l = firstKey ? beta : (l * alpha + beta);
        m = m_new;
        for (int d = 0; d < headDim; d++) {
            myAcc[d] = myAcc[d] * alpha + beta * vCache[kOffset + d];
        }
        firstKey = false;
    }

    // Combine the per-lane partials. Each lane's accumulator is scaled
    // to the group-wide maximum, then the rows are summed.
    tgStats[lane] = firstKey ? -1e30f : m;
    tgStats[MG_CACHED_ATTN_LANES + lane] = firstKey ? 0.0f : l;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gMax = -1e30f;
    for (int i = 0; i < MG_CACHED_ATTN_LANES; i++) {
        gMax = max(gMax, tgStats[i]);
    }
    float rescale = (gMax <= -1e29f) ? 0.0f : exp(tgStats[lane] - gMax);
    tgStats[2 * MG_CACHED_ATTN_LANES + lane] = rescale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

// Single-query attention against a capacity-strided position-major KV cache (eager launch); see mg_cached_self_attention.
// q: [nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [nHeads, headDim] f32 write; nHeads, headDim, cacheCapacity: shape; validLen: written positions; windowStart: first position to attend; scale: score scale; tgScratch: threadgroup scratch, 32 * headDim accumulators followed by 96 per-lane stats.
// Launch: 1D, nHeads threadgroups of 32 threads; headIdx = head, lane = thread in threadgroup.
kernel void cached_self_attention_kernel(
    device const float* q [[buffer(0)]],
    device const float* kCache [[buffer(1)]],
    device const float* vCache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& nHeads [[buffer(4)]],
    constant int32_t& headDim [[buffer(5)]],
    constant int32_t& cacheCapacity [[buffer(6)]],
    constant int32_t& validLen [[buffer(7)]],
    constant int32_t& windowStart [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    threadgroup float* tgScratch [[threadgroup(0)]],
    uint headIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]
) {
    // tgScratch is laid out as [32 * headDim] accumulators followed by
    // [3 * 32] per-lane statistics; the host allocates both in one block.
    threadgroup float* tgAcc = tgScratch;
    threadgroup float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q, kCache, vCache, out, (int)nHeads, (int)headDim,
                             (int)cacheCapacity, (int)validLen, (int)windowStart, scale,
                             headIdx, lane, tgAcc, tgStats);
}

// cached_self_attention for several query rows at once: row r sits at absolute position queryStart + r and attends keys [windowStart(r), queryStart + r] (causal with an offset, as a prefill after a prefilled cache needs).
// q: [numQueries, nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read (position-major, keys already stored); out: [numQueries, nHeads, headDim] f32 write; nHeads, headDim, cacheCapacity: shape; queryStart: position of row 0; numQueries: query rows; context: sliding window (0 = unbounded); scale: score scale; tgScratch: threadgroup scratch of (32 * headDim + 96) floats.
// Launch: 2D, (nHeads, numQueries) threadgroups of 32 threads; gid.x = head, gid.y = query row; lane is uint2 because Metal needs matching attribute dimensionality.
kernel void cached_self_attention_batched_kernel(
    device const float* q [[buffer(0)]],
    device const float* kCache [[buffer(1)]],
    device const float* vCache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& nHeads [[buffer(4)]],
    constant int32_t& headDim [[buffer(5)]],
    constant int32_t& cacheCapacity [[buffer(6)]],
    constant int32_t& queryStart [[buffer(7)]],
    constant int32_t& numQueries [[buffer(8)]],
    constant int32_t& context [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    threadgroup float* tgScratch [[threadgroup(0)]],
    uint2 gid [[threadgroup_position_in_grid]],
    // Metal requires every thread-position attribute in one kernel to
    // have the same dimensionality, so this is uint2 even though only
    // its x component is meaningful.
    uint2 lane [[thread_position_in_threadgroup]]
) {
    int row = (int)gid.y;
    if (row >= numQueries) return;

    int validLen = queryStart + row + 1;
    int windowStart = 0;
    if (context > 0 && validLen > context) {
        windowStart = validLen - context;
    }

    size_t rowOff = (size_t)row * (size_t)nHeads * (size_t)headDim;
    threadgroup float* tgAcc = tgScratch;
    threadgroup float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q + rowOff, kCache, vCache, out + rowOff,
                             nHeads, headDim, cacheCapacity, validLen, windowStart, scale,
                             gid.x, lane.x, tgAcc, tgStats);
}

// State-block variant of cached_self_attention_kernel (backend/mathState.go): the position comes from state[0], so a recorded command buffer serves every decode step.
// q: [nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [nHeads, headDim] f32 write; state: i32 state block read; nHeads, headDim, cacheCapacity: shape (headDim at most MG_ATTN_MAX_HEAD_DIM); window: sliding window (0 = unbounded); scale: score scale.
// Its scratch is declared here with a fixed size (MG_ATTN_MAX_HEAD_DIM), so the kernel needs no threadgroup-memory length from its launch.
// Launch: 1D, nHeads threadgroups of 32 threads; headIdx = head.
kernel void cached_self_attention_dev_kernel(
    device const float* q [[buffer(0)]],
    device const float* kCache [[buffer(1)]],
    device const float* vCache [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const int* state [[buffer(4)]],
    constant int32_t& nHeads [[buffer(5)]],
    constant int32_t& headDim [[buffer(6)]],
    constant int32_t& cacheCapacity [[buffer(7)]],
    constant int32_t& window [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint headIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]]
) {
    threadgroup float tgScratch[MG_CACHED_ATTN_LANES * MG_ATTN_MAX_HEAD_DIM + 3 * MG_CACHED_ATTN_LANES];
    int validLen = state[0] + 1;
    int windowStart = (window > 0 && validLen > window) ? validLen - window : 0;
    threadgroup float* tgAcc = tgScratch;
    threadgroup float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q, kCache, vCache, out, (int)nHeads, (int)headDim,
                             (int)cacheCapacity, validLen, windowStart, scale,
                             headIdx, lane, tgAcc, tgStats);
}

// State-block variant of cached_self_attention_batched_kernel: the first query position is state[0], so a recorded command buffer serves every step.
// q: [numQueries, nHeads, headDim] f32 read; kCache, vCache: [cacheCapacity, nHeads, headDim] f32 read; out: [numQueries, nHeads, headDim] f32 write; state: i32 state block read; nHeads, headDim, cacheCapacity: shape (headDim at most MG_ATTN_MAX_HEAD_DIM); numQueries: query rows; context: sliding window (0 = unbounded); scale: score scale.
// Its scratch is declared here for the same reason as cached_self_attention_dev_kernel's.
// Launch: 2D, (nHeads, numQueries) threadgroups of 32 threads; gid.x = head, gid.y = query row.
kernel void cached_self_attention_batched_dev_kernel(
    device const float* q [[buffer(0)]],
    device const float* kCache [[buffer(1)]],
    device const float* vCache [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const int* state [[buffer(4)]],
    constant int32_t& nHeads [[buffer(5)]],
    constant int32_t& headDim [[buffer(6)]],
    constant int32_t& cacheCapacity [[buffer(7)]],
    constant int32_t& numQueries [[buffer(8)]],
    constant int32_t& context [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]
) {
    threadgroup float tgScratch[MG_CACHED_ATTN_LANES * MG_ATTN_MAX_HEAD_DIM + 3 * MG_CACHED_ATTN_LANES];
    int row = (int)gid.y;
    if (row >= numQueries) return;
    int validLen = state[0] + row + 1;
    int windowStart = 0;
    if (context > 0 && validLen > context) windowStart = validLen - context;
    size_t rowOff = (size_t)row * (size_t)nHeads * (size_t)headDim;
    threadgroup float* tgAcc = tgScratch;
    threadgroup float* tgStats = tgScratch + MG_CACHED_ATTN_LANES * headDim;
    mg_cached_self_attention(q + rowOff, kCache, vCache, out + rowOff,
                             nHeads, headDim, cacheCapacity, validLen, windowStart, scale,
                             gid.x, lane.x, tgAcc, tgStats);
}

// Appends rows at the position held in the state block: dst[(state[0] + r) * rowElems + i] = src[r * rowElems + i].
// src: [rows * rowElems] f32 read; dst: f32 KV buffer write; state: i32 state block (0 = tokenPos) read; total: rows * rowElems; rowElems: floats per row; id: global thread index.
// Launch: 1D, total threads; no stride loop.
kernel void write_rows_dev_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const int* state [[buffer(2)]],
    constant int32_t& total [[buffer(3)]],
    constant int32_t& rowElems [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if ((int)id >= total) return;
    dst[(size_t)state[0] * (size_t)rowElems + (size_t)id] = src[id];
}
