#include <metal_stdlib>
using namespace metal;

// Loads four consecutive fp32 values of one index-plane row.
// row: first float of the row read; d4: float4 index.
// Per-thread helper, no launch geometry.
inline float4 mg_qsa_load4(device const float* row, int d4) {
    return ((device const float4*)row)[d4];
}

// Loads four consecutive values of one quantized index-plane row (mg_attn_dequant4 lives in kv_quant.metal, which precedes this file in the concatenated library).
// row: first block of the row read; d4: float4 index.
// Per-thread helper, no launch geometry.
template <typename BLK>
inline float4 mg_qsa_load4(device const BLK* row, int d4) {
    return mg_attn_dequant4(row + (d4 >> 3), (d4 * 4) & 31);
}

// Stores one 32-float block of an fp32 index-plane row: every lane its own element.
// val: this lane's element; lane: simdgroup lane; out: first float of the block write.
// Helper for one simdgroup, no launch geometry.
inline void mg_qsa_store_block(float val, uint lane, device float* out) {
    out[lane] = val;
}

// Stores one 32-float block of a quantized index-plane row through the KV quantizer of kv_quant.metal.
// val: this lane's element; lane: simdgroup lane; out: block write.
// Helper for one simdgroup, no launch geometry.
template <typename BLK>
inline void mg_qsa_store_block(float val, uint lane, device BLK* out) {
    mg_attn_store_block(val, lane, out);
}

// Units (floats or blocks) per sequence of the KV pool: state[12] / UNIT, or maxSeqLen rows of one head when unset.
// state: u32 state block read; unitsPerRow: units per head row.
// Per-thread helper, no launch geometry.
template <int UNIT>
inline size_t mg_qsa_per_seq(device atomic_uint* state, int unitsPerRow) {
    size_t perSeq = (size_t)atomic_load_explicit(state + 12, memory_order_relaxed) / (size_t)UNIT;
    if (perSeq == 0) perSeq = (size_t)atomic_load_explicit(state + 1, memory_order_relaxed) * (size_t)unitsPerRow;
    return perSeq;
}

// Whether a group of score sc and index g passes a row's selection (thr, tie): a score above thr, or equal with an index no later than tie (scores are non-negative, so their bits order like their values).
// sc: group score; g: group index; thr, tie: the row's selection.
// Per-thread helper, no launch geometry.
inline bool mg_qsa_taken(float sc, uint g, uint thr, uint tie) {
    uint b = as_type<uint>(sc);
    return b > thr || (b == thr && g <= tie);
}

// Writes the key of the group a row completes (Qwen4 QSA indexer): mean of the group's raw keys, RMS-normalised with (1 + gain) (normType 0) or gain, rotated over the leading rotaryDim dims (dim i with dim i + rotaryDim/2) at the group's first position, stored at the row's own slot of the V plane. UNIT is 1 for fp32 rows (T = float) and 32 for quantized blocks.
// raw: index K plane read; out: index V plane write; gain: [headDim] f32 read; state: u32 state block read; rows, headDim (multiple of 32, <= 256), groupSize, rotaryDim: shape; theta: rope base; eps: norm epsilon; normType: gain mode; axisStride: 0 = the first slot is the position, else the entries between the T, H and W positions of blockPos; pairsH, pairsW: as mg_rope_axis; seqPos: [rows] i32 positions or null; blockPos: [3, axisStride] i32 read, the position of the first token of every row's group (not read when axisStride is 0); x: [256] f32 threadgroup scratch; row: the row; lane: simdgroup lane.
// Launch: 1D, one threadgroup of 32 threads per row.
template <typename T, int UNIT>
inline void mg_qsa_group_key(
    device const T* raw, device T* out, device const float* gain, device atomic_uint* state,
    uint rows, uint headDim, uint groupSize, uint rotaryDim, float theta, float eps, uint normType,
    uint axisStride, uint pairsH, uint pairsW, device const int* seqPos, device const int* blockPos, threadgroup float* x, uint row, uint lane)
{
    if (row >= rows) return;
    int p = seqPos ? seqPos[row] : (int)atomic_load_explicit(state + 0, memory_order_relaxed);
    if (p < 0 || ((uint)p + 1u) % groupSize != 0u) return;
    uint Tt = max(atomic_load_explicit(state + 13, memory_order_relaxed), 1u);
    int hd = (int)headDim;
    int unitsPerRow = hd / UNIT;
    size_t base = (size_t)(row / Tt) * mg_qsa_per_seq<UNIT>(state, unitsPerRow);
    int first = p + 1 - (int)groupSize;

    float part = 0.0f;
    for (int d4 = (int)lane; d4 < hd / 4; d4 += 32) {
        float4 acc = float4(0.0f);
        for (int j = 0; j < (int)groupSize; j++) {
            acc += mg_qsa_load4(raw + base + (size_t)(first + j) * (size_t)unitsPerRow, d4);
        }
        acc /= (float)groupSize;
        part += dot(acc, acc);
        x[4 * d4 + 0] = acc.x; x[4 * d4 + 1] = acc.y; x[4 * d4 + 2] = acc.z; x[4 * d4 + 3] = acc.w;
    }
    float inv = rsqrt(simd_sum(part) / (float)hd + eps);
    for (int d = (int)lane; d < hd; d += 32) {
        float g = gain[d];
        x[d] *= inv * (normType == 0u ? 1.0f + g : g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int halfRot = (int)rotaryDim / 2;
    device T* dst = out + base + (size_t)p * (size_t)unitsPerRow;
    for (int bk = 0; bk < hd / 32; bk++) {
        int d = bk * 32 + (int)lane;
        float v = x[d];
        if (d < (int)rotaryDim) {
            int i = d < halfRot ? d : d - halfRot;
            int pos = axisStride == 0u ? first : blockPos[mg_rope_axis((uint)i, pairsH, pairsW) * axisStride + row];
            float freq = (float)pos / pow(theta, (float)(2 * i) / (float)rotaryDim);
            float c = cos(freq), s = sin(freq);
            v = d < halfRot ? x[d] * c - x[d + halfRot] * s : x[d] * c + x[i] * s;
        }
        mg_qsa_store_block(v, lane, dst + bk * (32 / UNIT));
    }
}

// Defines a QSA group-key kernel over mg_qsa_group_key for one KV row type.
// raw, out, gain, state, rows, headDim, groupSize, rotaryDim, theta, eps, normType, axisStride, pairsH, pairsW, seqPos, blockPos: as mg_qsa_group_key.
// Launch: 1D, one threadgroup of 32 threads per row.
#define MG_DEFINE_QSA_GROUP_KEY(NAME, T, UNIT)                                                    \
kernel void NAME(                                                                               \
    device const T* raw [[buffer(0)]],                                                          \
    device T* out [[buffer(1)]],                                                                \
    device const float* gain [[buffer(2)]],                                                     \
    device atomic_uint* state [[buffer(3)]],                                                    \
    constant uint32_t& rows [[buffer(4)]],                                                      \
    constant uint32_t& headDim [[buffer(5)]],                                                   \
    constant uint32_t& groupSize [[buffer(6)]],                                                 \
    constant uint32_t& rotaryDim [[buffer(7)]],                                                 \
    constant float& theta [[buffer(8)]],                                                        \
    constant float& eps [[buffer(9)]],                                                          \
    constant uint32_t& normType [[buffer(10)]],                                                 \
    constant uint32_t& axisStride [[buffer(11)]],                                               \
    constant uint32_t& pairsH [[buffer(12)]],                                                   \
    constant uint32_t& pairsW [[buffer(13)]],                                                   \
    device const int* seqPos [[buffer(14)]],                                                    \
    device const int* blockPos [[buffer(15)]],                                                  \
    uint tgId [[threadgroup_position_in_grid]],                                                 \
    uint simdLane [[thread_index_in_simdgroup]])                                                \
{                                                                                               \
    threadgroup float x[256];                                                                   \
    mg_qsa_group_key<T, UNIT>(raw, out, gain, state, rows, headDim, groupSize, rotaryDim, theta, \
        eps, normType, axisStride, pairsH, pairsW, seqPos, blockPos, x, tgId, simdLane);        \
}

MG_DEFINE_QSA_GROUP_KEY(qsa_group_key_kernel, float, 1)
MG_DEFINE_QSA_GROUP_KEY(qsa_group_key_q8_0_kernel, mg_attn_blk_q8_0, 32)
MG_DEFINE_QSA_GROUP_KEY(qsa_group_key_q4_1_kernel, mg_attn_blk_q4_1, 32)

// Scores the complete groups of every row (Qwen4 QSA indexer): scores[r][g] = scale * sum_h relu(<q[r][h], key_g>), key_g the V-plane row at the slot of g's last position. Entries past a row's complete groups are left as they are.
// q: [rows, heads, headDim] f32 read; keys: index V plane read; scores: [rows, stride] f32 write; state: u32 state block read; rows, heads, headDim (multiple of 4): shape; groupSize: positions per group; stride: groups per row of scores; scale: score scale; seqPos: [rows] i32 positions or null; tgId, simdId, simdLane, numTGs, tgSize: thread position.
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, group) grid-strided.
template <typename T, int UNIT>
inline void mg_qsa_score(
    device const float* q, device const T* keys, device float* scores, device atomic_uint* state,
    uint rows, uint heads, uint headDim, uint groupSize, uint stride, float scale, device const int* seqPos,
    uint tgId, uint simdId, uint simdLane, uint numTGs, uint tgSize)
{
    uint tokenPos = atomic_load_explicit(state + 0, memory_order_relaxed);
    uint Tt = max(atomic_load_explicit(state + 13, memory_order_relaxed), 1u);
    int hd = (int)headDim;
    int unitsPerRow = hd / UNIT;
    size_t perSeq = mg_qsa_per_seq<UNIT>(state, unitsPerRow);
    uint simdGroupsPerTG = max(1u, tgSize / 32u);
    uint globalSimdId = tgId * simdGroupsPerTG + simdId;
    uint totalSimdGroups = max(1u, numTGs * simdGroupsPerTG);
    uint items = rows * stride;

    for (uint item = globalSimdId; item < items; item += totalSimdGroups) {
        uint r = item / stride;
        uint g = item % stride;
        int p = seqPos ? seqPos[r] : (int)tokenPos;
        if (p < 0 || g >= ((uint)p + 1u) / groupSize) continue;
        device const T* key = keys + (size_t)(r / Tt) * perSeq + (size_t)(g * groupSize + groupSize - 1u) * (size_t)unitsPerRow;
        float acc = 0.0f;
        for (uint h = 0; h < heads; h++) {
            device const float4* qh = (device const float4*)(q + ((size_t)r * heads + h) * (size_t)hd);
            float part = 0.0f;
            for (int d4 = (int)simdLane; d4 < hd / 4; d4 += 32) {
                part += dot(qh[d4], mg_qsa_load4(key, d4));
            }
            float d = simd_sum(part);
            acc += d > 0.0f ? d : 0.0f;
        }
        if (simdLane == 0) scores[(size_t)r * stride + g] = acc * scale;
    }
}

// Defines a QSA score kernel over mg_qsa_score for one KV row type.
// q, keys, scores, state, rows, heads, headDim, groupSize, stride, scale, seqPos: as mg_qsa_score.
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, group) grid-strided.
#define MG_DEFINE_QSA_SCORE(NAME, T, UNIT)                                                        \
kernel void NAME(                                                                               \
    device const float* q [[buffer(0)]],                                                        \
    device const T* keys [[buffer(1)]],                                                         \
    device float* scores [[buffer(2)]],                                                         \
    device atomic_uint* state [[buffer(3)]],                                                    \
    constant uint32_t& rows [[buffer(4)]],                                                      \
    constant uint32_t& heads [[buffer(5)]],                                                     \
    constant uint32_t& headDim [[buffer(6)]],                                                   \
    constant uint32_t& groupSize [[buffer(7)]],                                                 \
    constant uint32_t& stride [[buffer(8)]],                                                    \
    constant float& scale [[buffer(9)]],                                                        \
    device const int* seqPos [[buffer(10)]],                                                    \
    uint tgId [[threadgroup_position_in_grid]],                                                 \
    uint simdId [[simdgroup_index_in_threadgroup]],                                             \
    uint simdLane [[thread_index_in_simdgroup]],                                                \
    uint numTGs [[threadgroups_per_grid]],                                                      \
    uint tgSize [[threads_per_threadgroup]])                                                    \
{                                                                                               \
    mg_qsa_score<T, UNIT>(q, keys, scores, state, rows, heads, headDim, groupSize, stride, scale, \
        seqPos, tgId, simdId, simdLane, numTGs, tgSize);                                        \
}

MG_DEFINE_QSA_SCORE(qsa_score_kernel, float, 1)
MG_DEFINE_QSA_SCORE(qsa_score_q8_0_kernel, mg_attn_blk_q8_0, 32)
MG_DEFINE_QSA_SCORE(qsa_score_q4_1_kernel, mg_attn_blk_q4_1, 32)

// Counts, over the threadgroup, the groups g < n of one row with pred(g, bits of score) and returns the total to every thread.
// Expands in qsa_select_kernel only (uses its row, n, tId, tgSize, simdLane, simdId and partials).
#define MG_QSA_COUNT(OUT, PRED)                                                                   \
{                                                                                               \
    uint c_ = 0;                                                                                \
    for (uint g = tId; g < n; g += tgSize) {                                                    \
        uint b = as_type<uint>(row[g]);                                                         \
        if (PRED) c_++;                                                                         \
    }                                                                                           \
    c_ = simd_sum(c_);                                                                          \
    if (simdLane == 0) partials[simdId] = c_;                                                   \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    uint t_ = 0;                                                                                \
    for (uint s_ = 0; s_ < (tgSize + 31u) / 32u; s_++) t_ += partials[s_];                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
    OUT = t_;                                                                                   \
}

// Selects the budget highest-scoring complete groups of each row (Qwen4 QSA indexer) as a threshold: sel[r] = (bits of the budget-th largest score, index of the last group equal to it that is still taken, ties towards the lower index); (0, 0xFFFFFFFF) keeps every group when there are no more than budget.
// scores: [rows, stride] f32 read; sel: [rows, 2] u32 write; state: u32 state block read; rows: row count; groupSize: positions per group; stride: groups per row of scores; budget: groups kept; seqPos: [rows] i32 positions or null.
// Launch: 1D, one threadgroup per row, threadgroup size a multiple of 32 up to 1024.
kernel void qsa_select_kernel(
    device const float* scores [[buffer(0)]],
    device uint* sel [[buffer(1)]],
    device atomic_uint* state [[buffer(2)]],
    constant uint32_t& rows [[buffer(3)]],
    constant uint32_t& groupSize [[buffer(4)]],
    constant uint32_t& stride [[buffer(5)]],
    constant uint32_t& budget [[buffer(6)]],
    device const int* seqPos [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tId [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    threadgroup uint partials[32];
    if (r >= rows) return;
    int p = seqPos ? seqPos[r] : (int)atomic_load_explicit(state + 0, memory_order_relaxed);
    uint n = p < 0 ? 0u : min(((uint)p + 1u) / groupSize, stride);
    if (n <= budget) {
        if (tId == 0) { sel[2 * r] = 0u; sel[2 * r + 1] = 0xFFFFFFFFu; }
        return;
    }
    device const float* row = scores + (size_t)r * stride;
    uint thr = 0u;
    for (int bit = 31; bit >= 0; bit--) {
        uint cand = thr | (1u << (uint)bit);
        uint cnt;
        MG_QSA_COUNT(cnt, b >= cand)
        if (cnt >= budget) thr = cand;
    }
    uint greater;
    MG_QSA_COUNT(greater, b > thr)
    uint need = budget - greater;
    uint lo = 0u, hi = n - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) / 2u;
        uint cnt;
        MG_QSA_COUNT(cnt, g <= mid && b == thr)
        if (cnt >= need) hi = mid; else lo = mid + 1u;
    }
    if (tId == 0) { sel[2 * r] = thr; sel[2 * r + 1] = lo; }
}

// The key policy of mg_fd_walk (attention.metal) for a QSA row: a key in a complete group g < complete is seen only
// when g passes the row's selection (mg_qsa_taken), the tail after the last complete group always; no bias, and an
// unseen key's V is a real cache row, so it needs no zeroing.
struct MgFdQSAKeys {
    device const float* rowScores;
    int groupSize, complete;
    uint thr, tie;
    bool sees(int s) const {
        const int g = s / groupSize;
        return g >= complete || mg_qsa_taken(rowScores[g], (uint)g, thr, tie);
    }
    float bias(int s, uint lane) const { return 0.0f; }
    bool masks() const { return false; }
};

// Batched split-KV decode attention restricted to the keys the QSA indexer selected, partial pass: as flash_decode_partial_kernel, but a key in a complete group g < (pos + 1) / groupSize attends only when g passes the row's selection; the tail after the last complete group always attends. UNIT is 1 for fp32 rows (T = float) and 32 for quantized blocks.
// q: [B, nHeads, headDim] f32 read; kCache, vCache: K/V rows read; partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 write; state: u32 state block read; scores: [B, stride] f32 read; sel: [B, 2] u32 read; B, nHeads, nKVHeads, headDim: shape; windowSize: sliding window (0 = none); scale: score scale; circularWindow: ring length (0 = linear); stride: groups per row of scores; groupSize: positions per group; seqPos: [B] i32 per-row positions; tgId, simdId, simdLane, numTGs, tgSize: thread position.
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, head, split) grid-strided.
template <typename T, int UNIT>
inline void mg_fd_partial_qsa(
    device const float* q, device const T* kCache, device const T* vCache, device float* partials,
    device atomic_uint* state, device const float* scores, device const uint* sel,
    uint B, uint nHeads, uint nKVHeads, uint headDim, uint windowSize, float scale, uint circularWindow,
    uint stride, uint groupSize, device const int* seqPos,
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
        int complete = seqLen > 0 ? min(seqLen / (int)groupSize, (int)stride) : 0;
        device const float* rowScores = scores + (size_t)bt * stride;
        uint thr = sel[2 * bt], tie = sel[2 * bt + 1];

        device float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        size_t headStrideSlots = (circularWindow != 0) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvSeqBase = (size_t)b * perSeq + ((size_t)kvHead * headStrideSlots) * (size_t)unitsPerRow;

        float m, l;
        float4 o[4];
        const auto kv = mg_fd_kv(kCache + kvSeqBase, vCache + kvSeqBase, unitsPerRow);
        const MgFdQSAKeys keys = {rowScores, (int)groupSize, complete, thr, tie};
        mg_fd_walk<8>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, 0.0f, simdLane, m, l, o);
        if (l == 0.0f) m = -1e30f;
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// Defines a QSA-restricted partial kernel over mg_fd_partial_qsa for one KV row type.
// q, kCache, vCache, partials, state, scores, sel, B, nHeads, nKVHeads, headDim, windowSize, scale, softcap (unused), circularWindow, stride, groupSize, seqPos: as mg_fd_partial_qsa.
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; one simdgroup per (row, head, split) grid-strided.
#define MG_DEFINE_FD_PARTIAL_QSA(NAME, T, UNIT)                                                 \
kernel void NAME(                                                                               \
    device const float* q [[buffer(0)]],                                                        \
    device const T* kCache [[buffer(1)]],                                                       \
    device const T* vCache [[buffer(2)]],                                                       \
    device float* partials [[buffer(3)]],                                                       \
    device atomic_uint* state [[buffer(4)]],                                                    \
    device const float* scores [[buffer(5)]],                                                   \
    device const uint* sel [[buffer(6)]],                                                       \
    constant uint32_t& B [[buffer(7)]],                                                         \
    constant uint32_t& nHeads [[buffer(8)]],                                                    \
    constant uint32_t& nKVHeads [[buffer(9)]],                                                  \
    constant uint32_t& headDim [[buffer(10)]],                                                  \
    constant uint32_t& windowSize [[buffer(11)]],                                               \
    constant float& scale [[buffer(12)]],                                                       \
    constant float& softcap [[buffer(13)]],                                                     \
    constant uint32_t& circularWindow [[buffer(14)]],                                           \
    constant uint32_t& stride [[buffer(15)]],                                                   \
    constant uint32_t& groupSize [[buffer(16)]],                                                \
    device const int* seqPos [[buffer(17)]],                                                    \
    uint tgId [[threadgroup_position_in_grid]],                                                 \
    uint simdId [[simdgroup_index_in_threadgroup]],                                             \
    uint simdLane [[thread_index_in_simdgroup]],                                                \
    uint numTGs [[threadgroups_per_grid]],                                                      \
    uint tgSize [[threads_per_threadgroup]])                                                    \
{                                                                                               \
    mg_fd_partial_qsa<T, UNIT>(q, kCache, vCache, partials, state, scores, sel, B, nHeads,      \
        nKVHeads, headDim, windowSize, scale, circularWindow, stride, groupSize, seqPos,        \
        tgId, simdId, simdLane, numTGs, tgSize);                                                \
}

MG_DEFINE_FD_PARTIAL_QSA(flash_decode_partial_qsa_kernel, float, 1)
MG_DEFINE_FD_PARTIAL_QSA(flash_decode_partial_qsa_q8_0_kernel, mg_attn_blk_q8_0, 32)
MG_DEFINE_FD_PARTIAL_QSA(flash_decode_partial_qsa_q4_1_kernel, mg_attn_blk_q4_1, 32)
