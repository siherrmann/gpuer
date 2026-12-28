#ifndef QSA_CU
#define QSA_CU

#include "common.cu"
#include "attention.cu"
#include "rope.cu"

// Loads four consecutive fp32 values of one index-plane row.
// row: first float of the row read; d4: float4 index.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_qsa_load4(const float* row, int d4) {
    return ((const float4*)row)[d4];
}

// Loads four consecutive values of one quantized index-plane row.
// row: first block of the row read; d4: float4 index.
// Per-thread helper, no launch geometry.
template <typename BLK>
__device__ __forceinline__ float4 mg_qsa_load4(const BLK* row, int d4) {
    return mg_attn_dequant4(row + (d4 >> 3), (d4 * 4) & 31);
}

// Stores one 32-float block of an fp32 index-plane row: every lane its own element.
// val: this lane's element; lane: lane 0..31 of the group; out: first float of the block write.
// Helper for one 32-lane group, no launch geometry.
__device__ __forceinline__ void mg_qsa_store_block(float val, unsigned int lane, float* out) {
    out[lane] = val;
}

// Stores one 32-float block of a quantized index-plane row through the KV quantizer of attention.
// val: this lane's element; lane: lane 0..31 of the group; out: block write.
// Helper for one 32-lane group, no launch geometry.
template <typename BLK>
__device__ __forceinline__ void mg_qsa_store_block(float val, unsigned int lane, BLK* out) {
    mg_attn_store_block(val, lane, out);
}

// Units (floats or blocks) per sequence of the KV pool: state[12] / UNIT, or maxSeqLen rows of one head when unset.
// state: u32 state block read; unitsPerRow: units per head row.
// Per-thread helper, no launch geometry.
template <int UNIT>
__device__ __forceinline__ size_t mg_qsa_per_seq(const unsigned int* state, int unitsPerRow) {
    size_t perSeq = (size_t)state[12] / (size_t)UNIT;
    if (perSeq == 0) perSeq = (size_t)state[1] * (size_t)unitsPerRow;
    return perSeq;
}

// Whether a group of score sc and index g passes a row's selection (thr, tie): a score above thr, or equal with an index no later than tie (scores are non-negative, so their bits order like their values).
// sc: group score; g: group index; thr, tie: the row's selection.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ bool mg_qsa_taken(float sc, unsigned int g, unsigned int thr, unsigned int tie) {
    unsigned int b = __float_as_uint(sc);
    return b > thr || (b == thr && g <= tie);
}

// Writes the key of the group a row completes (Qwen4 QSA indexer): mean of the group's raw keys, RMS-normalised with (1 + gain) (normType 0) or gain, rotated over the leading rotaryDim dims (dim i with dim i + rotaryDim/2) at the group's first position, stored at the row's own slot of the V plane. UNIT is 1 for fp32 rows (T = float) and 32 for quantized blocks.
// raw: index K plane read; out: index V plane write; gain: [headDim] f32 read; state: u32 state block read; pRows, pHeadDim (multiple of 32, <= 256), pGroupSize, pRotaryDim: shape; pTheta: rope base; pEps: norm epsilon; pNormType: gain mode; pAxisStride: 0 = the first slot is the position, else the entries between the T, H and W positions of blockPos; pPairsH, pPairsW: as mg_rope_axis; seqPos: [rows] i32 positions or null; blockPos: [3, pAxisStride] i32 read, the position of the first token of every row's group (not read when pAxisStride is 0).
// Launch: 1D, one block of 32 threads per row.
template <typename T, int UNIT>
__device__ __forceinline__ void mg_qsa_group_key(
    const T* raw, T* out, const float* gain, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeadDim, const unsigned int* pGroupSize, const unsigned int* pRotaryDim,
    const float* pTheta, const float* pEps, const unsigned int* pNormType, const unsigned int* pAxisStride, const unsigned int* pPairsH, const unsigned int* pPairsW,
    const int* seqPos, const int* blockPos
) {
    __shared__ float x[256];
    unsigned int row = blockIdx.x, lane = threadIdx.x & 31u;
    unsigned int rows = *pRows, headDim = *pHeadDim, groupSize = *pGroupSize, rotaryDim = *pRotaryDim, normType = *pNormType, stride = *pAxisStride;
    float theta = *pTheta, eps = *pEps;
    if (row >= rows) return;
    int p = seqPos ? seqPos[row] : (int)state[0];
    if (p < 0 || ((unsigned int)p + 1u) % groupSize != 0u) return;
    unsigned int Tt = mg_attn_umax(state[13], 1u);
    int hd = (int)headDim;
    int unitsPerRow = hd / UNIT;
    size_t base = (size_t)(row / Tt) * mg_qsa_per_seq<UNIT>(state, unitsPerRow);
    int first = p + 1 - (int)groupSize;

    float part = 0.0f;
    for (int d4 = (int)lane; d4 < hd / 4; d4 += 32) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int j = 0; j < (int)groupSize; j++) {
            float4 k = mg_qsa_load4(raw + base + (size_t)(first + j) * (size_t)unitsPerRow, d4);
            acc.x += k.x; acc.y += k.y; acc.z += k.z; acc.w += k.w;
        }
        float inv = 1.0f / (float)groupSize;
        acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
        part += mg_attn_dot4(acc, acc);
        x[4 * d4 + 0] = acc.x; x[4 * d4 + 1] = acc.y; x[4 * d4 + 2] = acc.z; x[4 * d4 + 3] = acc.w;
    }
    float inv = rsqrtf(mg_attn_simd_sum(part) / (float)hd + eps);
    for (int d = (int)lane; d < hd; d += 32) {
        float g = gain[d];
        x[d] *= inv * (normType == 0u ? 1.0f + g : g);
    }
    __syncthreads();
    int halfRot = (int)rotaryDim / 2;
    T* dst = out + base + (size_t)p * (size_t)unitsPerRow;
    for (int bk = 0; bk < hd / 32; bk++) {
        int d = bk * 32 + (int)lane;
        float v = x[d];
        if (d < (int)rotaryDim) {
            int i = d < halfRot ? d : d - halfRot;
            int pos = stride == 0u ? first : blockPos[mg_rope_axis((unsigned int)i, *pPairsH, *pPairsW) * stride + row];
            float freq = (float)pos / powf(theta, (float)(2 * i) / (float)rotaryDim);
            float c = cosf(freq), s = sinf(freq);
            v = d < halfRot ? x[d] * c - x[d + halfRot] * s : x[d] * c + x[i] * s;
        }
        mg_qsa_store_block(v, lane, dst + bk * (32 / UNIT));
    }
}

// QSA group keys over the fp32 KV pool; scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// raw, out, gain, state, pRows, pHeadDim, pGroupSize, pRotaryDim, pTheta, pEps, pNormType, pAxisStride, pPairsH, pPairsW, seqPos, blockPos: as mg_qsa_group_key.
// Launch: 1D, one block of 32 threads per row.
extern "C" __global__ void qsa_group_key_kernel(
    const float* raw, float* out, const float* gain, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeadDim, const unsigned int* pGroupSize, const unsigned int* pRotaryDim,
    const float* pTheta, const float* pEps, const unsigned int* pNormType, const unsigned int* pAxisStride, const unsigned int* pPairsH, const unsigned int* pPairsW,
    const int* seqPos, const int* blockPos
) {
    mg_qsa_group_key<float, 1>(raw, out, gain, state, pRows, pHeadDim, pGroupSize, pRotaryDim, pTheta, pEps, pNormType, pAxisStride, pPairsH, pPairsW, seqPos, blockPos);
}

// q8_0 twin of qsa_group_key_kernel: keys read from and written to quantized blocks.
// Arguments as qsa_group_key_kernel with q8_0 block planes.
// Launch: 1D, one block of 32 threads per row.
extern "C" __global__ void qsa_group_key_q8_0_kernel(
    const mg_attn_blk_q8_0* raw, mg_attn_blk_q8_0* out, const float* gain, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeadDim, const unsigned int* pGroupSize, const unsigned int* pRotaryDim,
    const float* pTheta, const float* pEps, const unsigned int* pNormType, const unsigned int* pAxisStride, const unsigned int* pPairsH, const unsigned int* pPairsW,
    const int* seqPos, const int* blockPos
) {
    mg_qsa_group_key<mg_attn_blk_q8_0, 32>(raw, out, gain, state, pRows, pHeadDim, pGroupSize, pRotaryDim, pTheta, pEps, pNormType, pAxisStride, pPairsH, pPairsW, seqPos, blockPos);
}

// q4_1 twin of qsa_group_key_kernel: keys read from and written to quantized blocks.
// Arguments as qsa_group_key_kernel with q4_1 block planes.
// Launch: 1D, one block of 32 threads per row.
extern "C" __global__ void qsa_group_key_q4_1_kernel(
    const mg_attn_blk_q4_1* raw, mg_attn_blk_q4_1* out, const float* gain, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeadDim, const unsigned int* pGroupSize, const unsigned int* pRotaryDim,
    const float* pTheta, const float* pEps, const unsigned int* pNormType, const unsigned int* pAxisStride, const unsigned int* pPairsH, const unsigned int* pPairsW,
    const int* seqPos, const int* blockPos
) {
    mg_qsa_group_key<mg_attn_blk_q4_1, 32>(raw, out, gain, state, pRows, pHeadDim, pGroupSize, pRotaryDim, pTheta, pEps, pNormType, pAxisStride, pPairsH, pPairsW, seqPos, blockPos);
}

// Scores the complete groups of every row (Qwen4 QSA indexer): scores[r][g] = scale * sum_h relu(<q[r][h], key_g>), key_g the V-plane row at the slot of g's last position. Entries past a row's complete groups are left as they are.
// q: [rows, heads, headDim] f32 read; keys: index V plane read; scores: [rows, stride] f32 write; state: u32 state block read; pRows, pHeads, pHeadDim (multiple of 4): shape; pGroupSize: positions per group; pStride: groups per row of scores; pScale: score scale; seqPos: [rows] i32 positions or null.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, group) grid-strided.
template <typename T, int UNIT>
__device__ __forceinline__ void mg_qsa_score(
    const float* q, const T* keys, float* scores, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeads, const unsigned int* pHeadDim, const unsigned int* pGroupSize,
    const unsigned int* pStride, const float* pScale, const int* seqPos
) {
    unsigned int rows = *pRows, heads = *pHeads, headDim = *pHeadDim, groupSize = *pGroupSize, stride = *pStride;
    float scale = *pScale;
    unsigned int tokenPos = state[0];
    unsigned int Tt = mg_attn_umax(state[13], 1u);
    int hd = (int)headDim;
    int unitsPerRow = hd / UNIT;
    size_t perSeq = mg_qsa_per_seq<UNIT>(state, unitsPerRow);
    unsigned int simdLane = threadIdx.x & 31u;
    unsigned int simdGroupsPerTG = mg_attn_umax(1u, blockDim.x / 32u);
    unsigned int globalSimdId = blockIdx.x * simdGroupsPerTG + (threadIdx.x >> 5);
    unsigned int totalSimdGroups = mg_attn_umax(1u, gridDim.x * simdGroupsPerTG);
    unsigned int items = rows * stride;

    for (unsigned int item = globalSimdId; item < items; item += totalSimdGroups) {
        unsigned int r = item / stride;
        unsigned int g = item % stride;
        int p = seqPos ? seqPos[r] : (int)tokenPos;
        if (p < 0 || g >= ((unsigned int)p + 1u) / groupSize) continue;
        const T* key = keys + (size_t)(r / Tt) * perSeq + (size_t)(g * groupSize + groupSize - 1u) * (size_t)unitsPerRow;
        float acc = 0.0f;
        for (unsigned int h = 0; h < heads; h++) {
            const float4* qh = (const float4*)(q + ((size_t)r * heads + h) * (size_t)hd);
            float part = 0.0f;
            for (int d4 = (int)simdLane; d4 < hd / 4; d4 += 32) {
                part += mg_attn_dot4(qh[d4], mg_qsa_load4(key, d4));
            }
            float d = mg_attn_simd_sum(part);
            acc += d > 0.0f ? d : 0.0f;
        }
        if (simdLane == 0) scores[(size_t)r * stride + g] = acc * scale;
    }
}

// QSA group scores over the fp32 KV pool; scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// q, keys, scores, state, pRows, pHeads, pHeadDim, pGroupSize, pStride, pScale, seqPos: as mg_qsa_score.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, group) grid-strided.
extern "C" __global__ void qsa_score_kernel(
    const float* q, const float* keys, float* scores, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeads, const unsigned int* pHeadDim, const unsigned int* pGroupSize,
    const unsigned int* pStride, const float* pScale, const int* seqPos
) {
    mg_qsa_score<float, 1>(q, keys, scores, state, pRows, pHeads, pHeadDim, pGroupSize, pStride, pScale, seqPos);
}

// q8_0 twin of qsa_score_kernel: group keys read from quantized blocks.
// Arguments as qsa_score_kernel with a q8_0 block plane.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, group) grid-strided.
extern "C" __global__ void qsa_score_q8_0_kernel(
    const float* q, const mg_attn_blk_q8_0* keys, float* scores, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeads, const unsigned int* pHeadDim, const unsigned int* pGroupSize,
    const unsigned int* pStride, const float* pScale, const int* seqPos
) {
    mg_qsa_score<mg_attn_blk_q8_0, 32>(q, keys, scores, state, pRows, pHeads, pHeadDim, pGroupSize, pStride, pScale, seqPos);
}

// q4_1 twin of qsa_score_kernel: group keys read from quantized blocks.
// Arguments as qsa_score_kernel with a q4_1 block plane.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, group) grid-strided.
extern "C" __global__ void qsa_score_q4_1_kernel(
    const float* q, const mg_attn_blk_q4_1* keys, float* scores, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pHeads, const unsigned int* pHeadDim, const unsigned int* pGroupSize,
    const unsigned int* pStride, const float* pScale, const int* seqPos
) {
    mg_qsa_score<mg_attn_blk_q4_1, 32>(q, keys, scores, state, pRows, pHeads, pHeadDim, pGroupSize, pStride, pScale, seqPos);
}

// Counts the groups g < n of one row (scores at row) for which pred holds, over the block; every thread receives the total.
// row: the row's scores read; n: complete groups; cand, thr, mid: the predicate's operands; mode: 0 = bits >= cand, 1 = bits > thr, 2 = g <= mid and bits == thr; total: block-shared counter.
// Helper for one whole block, no launch geometry.
__device__ __forceinline__ unsigned int mg_qsa_count(const float* row, unsigned int n, unsigned int cand, unsigned int thr, unsigned int mid,
    int mode, unsigned int* total) {
    if (threadIdx.x == 0) *total = 0u;
    __syncthreads();
    unsigned int c = 0;
    for (unsigned int g = threadIdx.x; g < n; g += blockDim.x) {
        unsigned int b = __float_as_uint(row[g]);
        bool hit = mode == 0 ? b >= cand : (mode == 1 ? b > thr : (g <= mid && b == thr));
        if (hit) c++;
    }
    if (c) atomicAdd(total, c);
    __syncthreads();
    unsigned int t = *total;
    __syncthreads();
    return t;
}

// Selects the budget highest-scoring complete groups of each row (Qwen4 QSA indexer) as a threshold: sel[r] = (bits of the budget-th largest score, index of the last group equal to it that is still taken, ties towards the lower index); (0, 0xFFFFFFFF) keeps every group when there are no more than budget. Scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// scores: [rows, stride] f32 read; sel: [rows, 2] u32 write; state: u32 state block read; pRows: row count; pGroupSize: positions per group; pStride: groups per row of scores; pBudget: groups kept; seqPos: [rows] i32 positions or null.
// Launch: 1D, one block per row, any block size.
extern "C" __global__ void qsa_select_kernel(
    const float* scores, unsigned int* sel, const unsigned int* state,
    const unsigned int* pRows, const unsigned int* pGroupSize, const unsigned int* pStride, const unsigned int* pBudget,
    const int* seqPos
) {
    __shared__ unsigned int total;
    unsigned int r = blockIdx.x;
    unsigned int rows = *pRows, groupSize = *pGroupSize, stride = *pStride, budget = *pBudget;
    if (r >= rows) return;
    int p = seqPos ? seqPos[r] : (int)state[0];
    unsigned int n = p < 0 ? 0u : min(((unsigned int)p + 1u) / groupSize, stride);
    if (n <= budget) {
        if (threadIdx.x == 0) { sel[2 * r] = 0u; sel[2 * r + 1] = 0xFFFFFFFFu; }
        return;
    }
    const float* row = scores + (size_t)r * stride;
    unsigned int thr = 0u;
    for (int bit = 31; bit >= 0; bit--) {
        unsigned int cand = thr | (1u << (unsigned int)bit);
        if (mg_qsa_count(row, n, cand, 0u, 0u, 0, &total) >= budget) thr = cand;
    }
    unsigned int need = budget - mg_qsa_count(row, n, 0u, thr, 0u, 1, &total);
    unsigned int lo = 0u, hi = n - 1u;
    while (lo < hi) {
        unsigned int mid = (lo + hi) / 2u;
        if (mg_qsa_count(row, n, 0u, thr, mid, 2, &total) >= need) hi = mid; else lo = mid + 1u;
    }
    if (threadIdx.x == 0) { sel[2 * r] = thr; sel[2 * r + 1] = lo; }
}

// The key policy of mg_fd_walk (attention) for the QSA selection: a key in a complete group g < complete attends only
// when g passes the row's selection (thr, tie); the tail after the last complete group always attends.
// rowScores: [stride] f32 the row's group scores; groupSize: positions per group; complete: complete groups; thr, tie: the row's selection.
struct MgFdQSAKeys {
    const float* rowScores;
    int groupSize, complete;
    unsigned int thr, tie;
    __device__ __forceinline__ bool sees(int s) const {
        const int g = s / groupSize;
        return g >= complete || mg_qsa_taken(rowScores[g], (unsigned int)g, thr, tie);
    }
    __device__ __forceinline__ float bias(int s, unsigned int lane) const { return 0.0f; }
    __device__ __forceinline__ bool masks() const { return false; }
};

// Batched split-KV decode attention restricted to the keys the QSA indexer selected, partial pass: as flash_decode_partial_kernel, but a key in a complete group g < (pos + 1) / groupSize attends only when g passes the row's selection; the tail after the last complete group always attends. UNIT is 1 for fp32 rows (T = float) and 32 for quantized blocks.
// q: [B, nHeads, headDim] f32 read; kCache, vCache: K/V rows read; partials: [B * nHeads * MG_FA_MAX_SPLITS, headDim + 2] f32 write; state: u32 state block read; scores: [B, stride] f32 read; sel: [B, 2] u32 read; pB, pNHeads, pNKVHeads, pHeadDim: shape; pWindowSize: sliding window (0 = none); pScale: score scale; pSoftcap: unused (0); pCircularWindow: ring length (0 = linear); pStride: groups per row of scores; pGroupSize: positions per group; seqPos: [B] i32 per-row positions.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
template <typename T, int UNIT>
__device__ __forceinline__ void mg_fd_partial_qsa(
    const float* q, const T* kCache, const T* vCache, float* partials,
    const unsigned int* state, const float* scores, const unsigned int* sel,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pStride, const unsigned int* pGroupSize,
    const int* seqPos
) {
    unsigned int B = *pB, nHeads = *pNHeads, nKVHeads = *pNKVHeads, headDim = *pHeadDim, windowSize = *pWindowSize;
    float scale = *pScale;
    unsigned int circularWindow = *pCircularWindow, stride = *pStride, groupSize = *pGroupSize;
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
        int complete = seqLen > 0 ? min(seqLen / (int)groupSize, (int)stride) : 0;
        const float* rowScores = scores + (size_t)bt * stride;
        unsigned int thr = sel[2 * bt], tie = sel[2 * bt + 1];

        float* pOut = partials + (size_t)(bh * nSplits + sp) * (size_t)pstride;
        size_t kvHeadStride = (circularWindow != 0u) ? (size_t)circularWindow : (size_t)maxSeqLen;
        size_t kvSeqBase = (size_t)b * perSeq + ((size_t)kvHead * kvHeadStride) * (size_t)unitsPerRow;

        float m, l;
        float4 o[4];
        const auto kv = mg_fd_kv(kCache + kvSeqBase, vCache + kvSeqBase, unitsPerRow);
        const MgFdQSAKeys keys = {rowScores, (int)groupSize, complete, thr, tie};
        mg_fd_walk<8>(kv, keys, q + (size_t)bh * (size_t)hd, hd4, s0, s1, (int)circularWindow, scale, 0.0f, simdLane, m, l, o);
        // A split whose keys are all unselected keeps l = 0; its m must read as empty for the merge.
        if (l == 0.0f) m = -1e30f;
        mg_fd_store_record(pOut, hd4, s0, s1, m, l, o, simdLane);
    }
}

// QSA-restricted partial pass over the fp32 KV pool; scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// q, kCache, vCache, partials, state, scores, sel, pB, pNHeads, pNKVHeads, pHeadDim, pWindowSize, pScale, pSoftcap, pCircularWindow, pStride, pGroupSize, seqPos: as mg_fd_partial_qsa.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_qsa_kernel(
    const float* q, const float* kCache, const float* vCache, float* partials,
    const unsigned int* state, const float* scores, const unsigned int* sel,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pStride, const unsigned int* pGroupSize,
    const int* seqPos
) {
    mg_fd_partial_qsa<float, 1>(q, kCache, vCache, partials, state, scores, sel, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, pStride, pGroupSize, seqPos);
}

// q8_0 twin of flash_decode_partial_qsa_kernel: K/V read from quantized blocks.
// Arguments as flash_decode_partial_qsa_kernel with q8_0 block caches.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_qsa_q8_0_kernel(
    const float* q, const mg_attn_blk_q8_0* kCache, const mg_attn_blk_q8_0* vCache, float* partials,
    const unsigned int* state, const float* scores, const unsigned int* sel,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pStride, const unsigned int* pGroupSize,
    const int* seqPos
) {
    mg_fd_partial_qsa<mg_attn_blk_q8_0, 32>(q, kCache, vCache, partials, state, scores, sel, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, pStride, pGroupSize, seqPos);
}

// q4_1 twin of flash_decode_partial_qsa_kernel: K/V read from quantized blocks.
// Arguments as flash_decode_partial_qsa_kernel with q4_1 block caches.
// Launch: 1D, any block count, block size a multiple of 32; one 32-lane group per (row, head, split) grid-strided.
extern "C" __global__ void flash_decode_partial_qsa_q4_1_kernel(
    const float* q, const mg_attn_blk_q4_1* kCache, const mg_attn_blk_q4_1* vCache, float* partials,
    const unsigned int* state, const float* scores, const unsigned int* sel,
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim,
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircularWindow,
    const unsigned int* pStride, const unsigned int* pGroupSize,
    const int* seqPos
) {
    mg_fd_partial_qsa<mg_attn_blk_q4_1, 32>(q, kCache, vCache, partials, state, scores, sel, pB, pNHeads, pNKVHeads, pHeadDim,
        pWindowSize, pScale, pSoftcap, pCircularWindow, pStride, pGroupSize, seqPos);
}

#endif // QSA_CU
