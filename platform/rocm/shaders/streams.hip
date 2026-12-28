#ifndef STREAMS_HIP
#define STREAMS_HIP

#include "common.hip"
#include "attention.hip"
#include "deltanet.hip"

// The ops of core/engine/program/streams.go: residual streams read and written with one learned weight per stream, the squared ReLU behind a soft bound, the
// recurrent delta product, and attention that keeps single tokens of the KV pool. Scalars are device pointers (compiled-plan binding), so the kernels are their own ICB entries.

// Squared positive part behind a soft bound, in place: x = max(cap * tanh(x / cap), 0)^2.
// x: [n] f32 read/write; pN: values; pCap: bound.
// Launch: 1D, at least n threads.
extern "C" __global__ void clamped_square_relu_kernel(float* x, const unsigned* pN, const float* pCap) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *pN) return;
    const float p = fmaxf(*pCap * tanhf(x[i] / *pCap), 0.0f);
    x[i] = p * p;
}

#define MG_STREAM_THREADS 256

// Input of a block: out[r,:] = RMSNorm(sum_s w[s] * res[r,s,:]) * norm.
// res: [rows, S, H] f32 read; w: [S] f32 read; norm: [H] f32 read; out: [rows, H] f32 write; pRows, pS, pH, pEps: shape and epsilon.
// Launch: rows blocks of 256 threads.
extern "C" __global__ void stream_read_kernel(
    const float* res, const float* w, const float* norm, float* out, const unsigned* pRows, const unsigned* pS, const unsigned* pH, const float* pEps
) {
    __shared__ float sh[MG_STREAM_THREADS];
    __shared__ float red[8];
    const unsigned S = *pS, H = *pH, r = blockIdx.x, tid = threadIdx.x;
    if (r >= *pRows) return;
    const float* x = res + (size_t)r * S * H;
    float* o = out + (size_t)r * H;
    float ss = 0.0f;
    for (unsigned i = tid; i < H; i += MG_STREAM_THREADS) {
        float v = 0.0f;
        for (unsigned s = 0; s < S; s++) v += w[s] * x[(size_t)s * H + i];
        o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(mg_dn_tg_sum(ss, tid, MG_STREAM_THREADS, sh, red) / (float)H + *pEps);
    for (unsigned i = tid; i < H; i += MG_STREAM_THREADS) o[i] *= inv * norm[i];
}

#define MG_STREAM_WRITE_MAX 4

// Output of a block: res[r,i,:] = sum_j mix[i][j] * res[r,j,:] + w[i] * u[r,:].
// res: [rows, S, H] f32 read/write (S <= 4); mix: [S, S] f32 read; w: [S] f32 read; u: [rows, H] f32 read; pRows, pS, pH: shape.
// Launch: 1D, at least rows*H threads.
extern "C" __global__ void stream_write_kernel(
    float* res, const float* mix, const float* w, const float* u, const unsigned* pRows, const unsigned* pS, const unsigned* pH
) {
    const unsigned S = *pS, H = *pH;
    const size_t gid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (size_t)*pRows * H || S > MG_STREAM_WRITE_MAX) return;
    float* x = res + gid / H * S * H + gid % H;
    float old[MG_STREAM_WRITE_MAX];
    for (unsigned j = 0; j < S; j++) old[j] = x[(size_t)j * H];
    for (unsigned i = 0; i < S; i++) {
        float v = w[i] * u[gid];
        for (unsigned j = 0; j < S; j++) v += mix[i * S + j] * old[j];
        x[(size_t)i * H] = v;
    }
}

#define MG_DP_KEY 128u
#define MG_DP_VALUE 64u

// Sum of v over the 64 threads of a block.
// v: per-thread value; red: [2] f32 shared scratch.
// block-wide helper, every thread must call it.
__device__ __forceinline__ float mg_dp_sum(float v, float* red) {
    v = mg_sum32(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return red[0] + red[1];
}

// Copies the 128 values at src to shared memory, scaled to unit length: x / sqrt(sum(x^2) + 1e-6).
// src: [128] f32 read; dst: [128] f32 shared write; red: [2] f32 shared scratch.
// block-wide helper of 64 threads, every thread must call it; ends with a barrier.
__device__ __forceinline__ void mg_dp_unit(const float* src, float* dst, float* red) {
    const unsigned tid = threadIdx.x;
    const float a = src[tid], b = src[tid + MG_DP_VALUE];
    const float inv = 1.0f / sqrtf(mg_dp_sum(a * a + b * b, red) + 1e-6f);
    dst[tid] = a * inv;
    dst[tid + MG_DP_VALUE] = b * inv;
    __syncthreads();
}

// Gated delta product: a recurrent layer whose state S [128 keys, 64 values] per head decays once and takes U updates per token,
// S *= decay, then U times S += k_u (x) beta_u * (v_u - S^T k_u). The output S^T q / sqrt(128) is gated by silu(gate), then normalised per head.
// state: [seqs, heads, 128, 64] f32 read/write; mixed: [rows, heads * (128 + U * (128 + 64))] f32 read = queries [heads, 128] | keys [U, heads, 128] | values [U, heads, 64];
// ctrl: [rows, heads * (1 + U + 64)] f32 read = decay logits [heads] | update-rate logits [U, heads] | gate [heads, 64]; dtBias, ssmA: [heads] f32 read, decay = exp(softplus(logit + dtBias) * ssmA);
// norm: [heads, 64] f32 read; out: [rows, heads, 64] f32 write; seqPos: [rows] i32 read (negative = padding, a repeated position = padding; those rows leave the state alone);
// pRowsPerSeq, pSeqs, pHeads, pU, pDecayMin, pEps: rows of a sequence, sequences, heads, updates, lower bound of the log decay (0 = none), epsilon of the output norm.
// Launch: seqs*heads blocks of 64 threads, one thread per state column, which stays in registers for all rows of the sequence.
extern "C" __global__ __launch_bounds__(64) void delta_product_kernel(
    float* state, const float* mixed, const float* ctrl, const float* dtBias, const float* ssmA, const float* norm, float* out, const int* seqPos,
    const unsigned* pRowsPerSeq, const unsigned* pSeqs, const unsigned* pHeads, const unsigned* pU, const float* pDecayMin, const float* pEps
) {
    __shared__ float key[MG_DP_KEY];
    __shared__ float red[2];
    const unsigned T = *pRowsPerSeq, heads = *pHeads, U = *pU, tid = threadIdx.x;
    if (blockIdx.x >= *pSeqs * heads) return;
    const unsigned seq = blockIdx.x / heads, h = blockIdx.x % heads;
    const size_t mixedDim = (size_t)heads * (MG_DP_KEY + U * (MG_DP_KEY + MG_DP_VALUE)), ctrlDim = (size_t)heads * (1u + U + MG_DP_VALUE);
    float* const column = state + (size_t)blockIdx.x * MG_DP_KEY * MG_DP_VALUE + tid;
    float s[MG_DP_KEY];
#pragma unroll
    for (unsigned i = 0; i < MG_DP_KEY; i++) s[i] = column[i * MG_DP_VALUE];

    float last = 0.0f;
    for (unsigned t = 0; t < T; t++) {
        const size_t row = (size_t)seq * T + t;
        float* o = out + (row * heads + h) * MG_DP_VALUE + tid;
        if (seqPos[row] < 0) {
            *o = 0.0f;
            continue;
        }
        if (t > 0u && seqPos[row] == seqPos[row - 1u]) {
            *o = last;
            continue;
        }
        const float* m = mixed + row * mixedDim;
        const float* c = ctrl + row * ctrlDim;
        const float a = c[h] + dtBias[h];
        float logDecay = (a > 20.0f ? a : logf(1.0f + expf(a))) * ssmA[h];
        if (*pDecayMin < 0.0f) logDecay = fminf(fmaxf(logDecay, *pDecayMin), 0.0f);
        float decay = expf(logDecay);
        for (unsigned u = 0; u < U; u++) {
            mg_dp_unit(m + (size_t)(heads * (1u + u) + h) * MG_DP_KEY, key, red);
            float mem = 0.0f;
            // 8 entries at a time: without the fences the compiler loads all of the key first and has no registers left for s
#pragma unroll
            for (unsigned j = 0; j < MG_DP_KEY; j += 8u) {
#pragma unroll
                for (unsigned i = j; i < j + 8u; i++) mem += s[i] * key[i];
                __asm__ __volatile__("" ::: "memory");
            }
            const float v = m[(size_t)heads * (1u + U) * MG_DP_KEY + (size_t)(heads * u + h) * MG_DP_VALUE + tid];
            const float delta = (v - mem * decay) / (1.0f + expf(-c[heads * (1u + u) + h]));
#pragma unroll
            for (unsigned j = 0; j < MG_DP_KEY; j += 8u) {
#pragma unroll
                for (unsigned i = j; i < j + 8u; i++) s[i] = s[i] * decay + key[i] * delta;
                __asm__ __volatile__("" ::: "memory");
            }
            decay = 1.0f;
            __syncthreads();
        }
        mg_dp_unit(m + (size_t)h * MG_DP_KEY, key, red);
        float y = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < MG_DP_KEY; j += 8u) {
#pragma unroll
            for (unsigned i = j; i < j + 8u; i++) y += s[i] * key[i];
            __asm__ __volatile__("" ::: "memory");
        }
        const float g = c[heads * (1u + U) + h * MG_DP_VALUE + tid];
        y *= g / (1.0f + expf(-g)) * 0.08838834764831845f; // 1 / sqrt(128)
        last = y / sqrtf(mg_dp_sum(y * y, red) / (float)MG_DP_VALUE + *pEps) * norm[h * MG_DP_VALUE + tid];
        *o = last;
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < MG_DP_KEY; i++) column[i * MG_DP_VALUE] = s[i];
}

// Loads value i of a row of a KV plane in one of the pool formats.
// row: f32 values or 32-value blocks read; i: index of the value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_kv_ld(const float* row, unsigned i) { return row[i]; }
__device__ __forceinline__ float mg_kv_ld(const mg_attn_blk_q8_0* row, unsigned i) {
    const mg_attn_blk_q8_0* b = row + (i >> 5);
    return (float)b->qs[i & 31u] * b->scale;
}
__device__ __forceinline__ float mg_kv_ld(const mg_attn_blk_q4_1* row, unsigned i) {
    const mg_attn_blk_q4_1* b = row + (i >> 5);
    return (float)((b->qs[(i & 31u) >> 1] >> ((i & 1u) * 4u)) & 0xFu) * b->d + b->m;
}

// Offset in values of the sequence that row r belongs to: state[13] rows share one, state[12] values lie between two, or whole when that is 0.
// state: state block read; r: row; whole: values of one sequence of the plane.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ size_t mg_kv_sequence(const unsigned* state, unsigned r, size_t whole) {
    return (size_t)(r / (state[13] > 1u ? state[13] : 1u)) * (state[12] ? (size_t)state[12] : whole);
}

#define MG_TOKEN_BATCH 4   // keys a wave loads at once
#define MG_TOKEN_HEADS 8u  // most query heads
#define MG_TOKEN_QUERY 1024u // most query values of a row, all heads together

// Scores n index keys: sc[p] = sum_h relu(<q_h, key_p>) * w[h].
// qs: [heads, D] f32 shared read; w: [heads] f32 read; keys: [n, D] read in a pool format; sc: [n] f32 write; heads: <= 8; D: a multiple of 32.
// block-wide helper of 256 threads, every thread must call it; ends with a barrier.
template <typename KV>
__device__ __forceinline__ void mg_token_scores(const float* qs, const float* w, const KV* keys, float* sc, unsigned n, unsigned heads, unsigned D) {
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    // several keys at once: the wave issues their loads together instead of waiting for memory once per key
    for (unsigned first = wid; first < n; first += 8u * MG_TOKEN_BATCH) {
        float dots[MG_TOKEN_BATCH][MG_TOKEN_HEADS];
#pragma unroll
        for (unsigned g = 0; g < MG_TOKEN_BATCH; g++)
#pragma unroll
            for (unsigned h = 0; h < MG_TOKEN_HEADS; h++) dots[g][h] = 0.0f;
        for (unsigned i = lane; i < D; i += 32u) {
            float kv[MG_TOKEN_BATCH];
#pragma unroll
            for (unsigned g = 0; g < MG_TOKEN_BATCH; g++) kv[g] = mg_kv_ld(mg_kv_at(keys, (size_t)min(first + g * 8u, n - 1u) * D), i);
#pragma unroll
            for (unsigned h = 0; h < MG_TOKEN_HEADS; h++)
                if (h < heads) {
                    const float qi = qs[h * D + i];
#pragma unroll
                    for (unsigned g = 0; g < MG_TOKEN_BATCH; g++) dots[g][h] += kv[g] * qi;
                }
        }
#pragma unroll
        for (unsigned g = 0; g < MG_TOKEN_BATCH; g++) {
            float s = 0.0f;
#pragma unroll
            for (unsigned h = 0; h < MG_TOKEN_HEADS; h++)
                if (h < heads) s += fmaxf(mg_sum32(dots[g][h]), 0.0f) * w[h];
            if (lane == 0u && first + g * 8u < n) sc[first + g * 8u] = s;
        }
    }
    __syncthreads();
}

// Bits of a score that order as unsigned integers like the scores do, negative ones included (-0 counts as 0).
// s: score.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned mg_token_order(float s) {
    const unsigned b = __float_as_uint(s + 0.0f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Marks the K largest of n > K scores, the first ones on ties.
// sc: [n] f32 read; m: [words] u32 write (bit b%32 of word b/32 = score b is kept); hist: [256], pick: [2] u32 shared scratch.
// block-wide helper of 256 threads, every thread must call it.
__device__ __forceinline__ void mg_token_mark_top(
    const float* sc, unsigned n, unsigned K, unsigned* m, unsigned words, unsigned* hist, unsigned* pick
) {
    const unsigned tid = threadIdx.x;
    // radix selection: after the four passes `prefix` holds the bits of the K-th largest score and `need` how many scores equal to it are kept
    unsigned prefix = 0u, need = K;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        for (unsigned b = tid; b < n; b += blockDim.x) {
            const unsigned bits = mg_token_order(sc[b]);
            if (shift == 24 || (bits >> (shift + 8)) == prefix) atomicAdd(&hist[(bits >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            unsigned left = need;
            int d = 255;
            for (; d > 0 && hist[d] < left; d--) left -= hist[d];
            pick[0] = (unsigned)d;
            pick[1] = left;
        }
        __syncthreads();
        prefix = (prefix << 8) | pick[0];
        need = pick[1];
        __syncthreads();
    }
    const unsigned surplus = hist[pick[0]] - need; // the last pass counted the scores equal to the K-th one
    for (unsigned i = tid; i < words; i += blockDim.x) {
        unsigned keep = 0u;
        for (unsigned j = 0; j < 32u && i * 32u + j < n; j++)
            if (mg_token_order(sc[i * 32u + j]) >= prefix) keep |= 1u << j;
        m[i] = keep;
    }
    __syncthreads();
    if (surplus == 0u) return;
    // Too many ties: every thread takes a range of words, counts the ties in it, and keeps those that are among the first `need`.
    const unsigned per = (words + blockDim.x - 1u) / blockDim.x, end = min((tid + 1u) * per * 32u, n);
    unsigned ties = 0u;
    for (unsigned b = tid * per * 32u; b < end; b++) ties += mg_token_order(sc[b]) == prefix ? 1u : 0u;
    hist[tid] = ties;
    __syncthreads();
    if (tid == 0u)
        for (unsigned i = 0, before = 0u; i < blockDim.x; i++) {
            const unsigned c = hist[i];
            hist[i] = before;
            before += c;
        }
    __syncthreads();
    unsigned rank = hist[tid];
    for (unsigned b = tid * per * 32u; b < end; b++)
        if (mg_token_order(sc[b]) == prefix && rank++ >= need) m[b >> 5] &= ~(1u << (b & 31u));
}

// Picks the tokens a row attends to: score = sum_h relu(<q_h, key>) * w_h over the index keys up to the row's position, the K best ones (ties: the first), all while there are no more than K.
// q: [rows, heads, D] f32 read (heads <= 8, D a multiple of 32, heads*D <= 1024); w: [rows, heads] f32 read, any sign; index: K plane of the index layer, sequence 0, [slots, D] a sequence, in the format of the KV pool; scores: [pRows, slots] f32 scratch; mask: [rows, ceil(slots/32)] u32 write (bit p%32 of word p/32 = position p is kept); state: state block, [12] = values between two sequences, [13] = rows per sequence; seqPos: [rows] i32 read (negative = padding: nothing kept); pFirst, pRows: the rows of this launch, which only share the scores with other launches; pHeads, pD, pK, pSlots: shape, tokens to keep and positions of the cache.
// Launch: *pRows blocks of 256 threads.
template <typename KV>
__device__ __forceinline__ void mg_token_select(
    const float* q, const float* w, const KV* index, float* scores, unsigned* mask, const unsigned* state, const int* seqPos,
    const unsigned* pFirst, const unsigned* pRows, const unsigned* pHeads, const unsigned* pD, const unsigned* pK, const unsigned* pSlots
) {
    __shared__ float qs[MG_TOKEN_QUERY];
    __shared__ unsigned hist[256];
    __shared__ unsigned pick[2]; // chosen digit, remaining count
    const unsigned heads = *pHeads, D = *pD, r = *pFirst + blockIdx.x, tid = threadIdx.x;
    const unsigned slots = *pSlots, words = (slots + 31u) / 32u;
    if (blockIdx.x >= *pRows || heads * D > MG_TOKEN_QUERY || heads > MG_TOKEN_HEADS) return;
    unsigned* m = mask + (size_t)r * words;
    const unsigned n = seqPos[r] < 0 ? 0u : min((unsigned)seqPos[r] + 1u, slots);
    if (n <= *pK) {
        for (unsigned i = tid; i < words; i += blockDim.x) {
            const unsigned lo = i * 32u;
            m[i] = lo >= n ? 0u : (n - lo >= 32u ? 0xFFFFFFFFu : (1u << (n - lo)) - 1u);
        }
        return;
    }
    for (unsigned i = tid; i < heads * D; i += blockDim.x) qs[i] = q[(size_t)r * heads * D + i];
    __syncthreads();
    float* sc = scores + (size_t)blockIdx.x * slots;
    mg_token_scores(qs, w + (size_t)r * heads, mg_kv_at(index, mg_kv_sequence(state, r, (size_t)slots * D)), sc, n, heads, D);
    mg_token_mark_top(sc, n, *pK, m, words, hist, pick);
}

// Token selection over the index keys of an fp32 KV pool.
// Arguments: as mg_token_select.
// Launch: *pRows blocks of 256 threads.
extern "C" __global__ __launch_bounds__(256) void token_select_kernel(
    const float* q, const float* w, const float* index, float* scores, unsigned* mask, const unsigned* state, const int* seqPos,
    const unsigned* pFirst, const unsigned* pRows, const unsigned* pHeads, const unsigned* pD, const unsigned* pK, const unsigned* pSlots
) {
    mg_token_select<float>(q, w, index, scores, mask, state, seqPos, pFirst, pRows, pHeads, pD, pK, pSlots);
}

// q8_0 twin of token_select_kernel: index keys read from quantized blocks.
// Arguments: as mg_token_select.
// Launch: *pRows blocks of 256 threads.
extern "C" __global__ __launch_bounds__(256) void token_select_q8_0_kernel(
    const float* q, const float* w, const mg_attn_blk_q8_0* index, float* scores, unsigned* mask, const unsigned* state, const int* seqPos,
    const unsigned* pFirst, const unsigned* pRows, const unsigned* pHeads, const unsigned* pD, const unsigned* pK, const unsigned* pSlots
) {
    mg_token_select<mg_attn_blk_q8_0>(q, w, index, scores, mask, state, seqPos, pFirst, pRows, pHeads, pD, pK, pSlots);
}

// q4_1 twin of token_select_kernel: index keys read from quantized blocks.
// Arguments: as mg_token_select.
// Launch: *pRows blocks of 256 threads.
extern "C" __global__ __launch_bounds__(256) void token_select_q4_1_kernel(
    const float* q, const float* w, const mg_attn_blk_q4_1* index, float* scores, unsigned* mask, const unsigned* state, const int* seqPos,
    const unsigned* pFirst, const unsigned* pRows, const unsigned* pHeads, const unsigned* pD, const unsigned* pK, const unsigned* pSlots
) {
    mg_token_select<mg_attn_blk_q4_1>(q, w, index, scores, mask, state, seqPos, pFirst, pRows, pHeads, pD, pK, pSlots);
}

#define MG_MASKED_QHEADS 8     // most query heads of a K/V head that share a block
#define MG_MASKED_LANE_DIMS 8  // head dims of one lane: 256 / 32

// Softmax attention of one row over the positions its mask marks, for one query head (HEADS = 1) or up to 8 that share a K/V head.
// q: [rows, nHeads, D] f32 read (D a multiple of 32, <= 256; nHeads/nKV <= 8 or a multiple of 8); kCache, vCache: [nKV, slots, D] a sequence, sequence 0, read in the format of the KV pool; mask: [rows, ceil(slots/32)] u32 read; out: [rows, nHeads, D] f32 write; state, seqPos: as mg_token_select (padding rows give zeros); pRows, pHeads, pKV, pD, pSlots, pScale: shape and score scale.
// Launch: 2D, blocks of 256 threads: (nHeads / min(nHeads/nKV, HEADS), rows). Each wave walks every eighth marked position with a running (max-rescaled) softmax; the eight partial results are merged in shared memory.
template <typename KV, unsigned HEADS>
__device__ __forceinline__ void mg_flash_masked(
    const float* q, const KV* kCache, const KV* vCache, const unsigned* mask, float* out, const unsigned* state, const int* seqPos,
    const unsigned* pRows, const unsigned* pHeads, const unsigned* pKV, const unsigned* pD, const unsigned* pSlots, const float* pScale
) {
    __shared__ float part[8 * 256];
    __shared__ float pMax[8][HEADS];
    __shared__ float pSum[8][HEADS];
    const unsigned nHeads = *pHeads, nKV = *pKV, D = *pD, slots = *pSlots, r = blockIdx.y;
    const unsigned rep = min(nHeads / nKV, HEADS), kv = blockIdx.x / (nHeads / nKV / rep), tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    if (r >= *pRows || kv >= nKV || blockIdx.x * rep >= nHeads || D > 256u || blockDim.x != 256u) return;
    float* o = out + ((size_t)r * nHeads + (size_t)blockIdx.x * rep) * D;
    if (seqPos[r] < 0) {
        for (unsigned i = tid; i < rep * D; i += 256u) o[i] = 0.0f;
        return;
    }
    const unsigned total = min((unsigned)seqPos[r] + 1u, slots), words = (slots + 31u) / 32u, perLane = D / 32u;
    const size_t region = mg_kv_sequence(state, r, (size_t)nKV * slots * D) + (size_t)kv * slots * D;
    const KV* K = mg_kv_at(kCache, region);
    const KV* V = mg_kv_at(vCache, region);
    const unsigned* m = mask + (size_t)r * words;

    float qv[HEADS][MG_MASKED_LANE_DIMS], acc[HEADS][MG_MASKED_LANE_DIMS], mx[HEADS], sum[HEADS];
#pragma unroll
    for (unsigned h = 0; h < HEADS; h++) {
        mx[h] = -INFINITY;
        sum[h] = 0.0f;
#pragma unroll
        for (unsigned j = 0; j < MG_MASKED_LANE_DIMS; j++) {
            acc[h][j] = 0.0f;
            qv[h][j] = (h < rep && j < perLane) ? q[((size_t)r * nHeads + blockIdx.x * rep + h) * D + j * 32u + lane] * *pScale : 0.0f;
        }
    }
    unsigned rank = 0u;
    for (unsigned wi = 0; wi * 32u < total; wi++) {
        unsigned bits = m[wi];
        if (total - wi * 32u < 32u) bits &= (1u << (total - wi * 32u)) - 1u;
        while (bits != 0u) {
            const unsigned p = wi * 32u + (unsigned)__ffs((int)bits) - 1u;
            bits &= bits - 1u;
            if ((rank++ & 7u) != wid) continue;
            const KV* kr = mg_kv_at(K, (size_t)p * D);
            const KV* vr = mg_kv_at(V, (size_t)p * D);
            float s[HEADS] = {};
            float vv[MG_MASKED_LANE_DIMS];
#pragma unroll
            for (unsigned j = 0; j < MG_MASKED_LANE_DIMS; j++) {
                const float x = j < perLane ? mg_kv_ld(kr, j * 32u + lane) : 0.0f;
                vv[j] = j < perLane ? mg_kv_ld(vr, j * 32u + lane) : 0.0f;
#pragma unroll
                for (unsigned h = 0; h < HEADS; h++) s[h] += x * qv[h][j];
            }
#pragma unroll
            for (unsigned h = 0; h < HEADS; h++) {
                const float d = mg_sum32(s[h]);
                const float top = fmaxf(mx[h], d);
                const float keep = expf(mx[h] - top), wgt = expf(d - top); // exp(-inf) = 0 on the first key
                mx[h] = top;
                sum[h] = sum[h] * keep + wgt;
#pragma unroll
                for (unsigned j = 0; j < MG_MASKED_LANE_DIMS; j++) acc[h][j] = acc[h][j] * keep + wgt * vv[j];
            }
        }
    }
    // constant indices only: an array indexed by a variable lives in scratch memory instead of registers
#pragma unroll
    for (unsigned h = 0; h < HEADS; h++)
        if (lane == 0u) {
            pMax[wid][h] = mx[h];
            pSum[wid][h] = sum[h];
        }
#pragma unroll
    for (unsigned h = 0; h < HEADS; h++)
        if (h < rep) {
#pragma unroll
            for (unsigned j = 0; j < MG_MASKED_LANE_DIMS; j++)
                if (j < perLane) part[wid * 256u + j * 32u + lane] = acc[h][j];
            __syncthreads();
            float top = pMax[0][h], tot = 0.0f, a = 0.0f;
#pragma unroll
            for (unsigned g = 1; g < 8u; g++) top = fmaxf(top, pMax[g][h]);
#pragma unroll
            for (unsigned g = 0; g < 8u; g++) {
                const float share = pSum[g][h] > 0.0f ? expf(pMax[g][h] - top) : 0.0f; // a wave without keys has no share
                tot += pSum[g][h] * share;
                if (tid < D) a += part[g * 256u + tid] * share;
            }
            if (tid < D) o[(size_t)h * D + tid] = tot > 0.0f ? a / tot : 0.0f; // nothing marked: zeros
            __syncthreads();
        }
}

// Attention over marked positions of an fp32 KV pool.
// Arguments: as mg_flash_masked.
// Launch: 2D, blocks of 256 threads: (nHeads / min(nHeads/nKV, 8), rows), one block for up to 8 query heads of a K/V head, or (nHeads, rows), one per query head, which reads the keys more often and is faster when there are few rows.
extern "C" __global__ __launch_bounds__(256) void flash_attention_masked_kernel(
    const float* q, const float* kCache, const float* vCache, const unsigned* mask, float* out, const unsigned* state, const int* seqPos,
    const unsigned* pRows, const unsigned* pHeads, const unsigned* pKV, const unsigned* pD, const unsigned* pSlots, const float* pScale
) {
    if (gridDim.x == *pHeads) mg_flash_masked<float, 1u>(q, kCache, vCache, mask, out, state, seqPos, pRows, pHeads, pKV, pD, pSlots, pScale);
    else mg_flash_masked<float, MG_MASKED_QHEADS>(q, kCache, vCache, mask, out, state, seqPos, pRows, pHeads, pKV, pD, pSlots, pScale);
}

// q8_0 twin of flash_attention_masked_kernel: K and V read from quantized blocks.
// Arguments: as mg_flash_masked.
// Launch: 2D, blocks of 256 threads: (nHeads / min(nHeads/nKV, 8), rows), one block for up to 8 query heads of a K/V head, or (nHeads, rows), one per query head, which reads the keys more often and is faster when there are few rows.
extern "C" __global__ __launch_bounds__(256) void flash_attention_masked_q8_0_kernel(
    const float* q, const mg_attn_blk_q8_0* kCache, const mg_attn_blk_q8_0* vCache, const unsigned* mask, float* out, const unsigned* state, const int* seqPos,
    const unsigned* pRows, const unsigned* pHeads, const unsigned* pKV, const unsigned* pD, const unsigned* pSlots, const float* pScale
) {
    if (gridDim.x == *pHeads) mg_flash_masked<mg_attn_blk_q8_0, 1u>(q, kCache, vCache, mask, out, state, seqPos, pRows, pHeads, pKV, pD, pSlots, pScale);
    else mg_flash_masked<mg_attn_blk_q8_0, MG_MASKED_QHEADS>(q, kCache, vCache, mask, out, state, seqPos, pRows, pHeads, pKV, pD, pSlots, pScale);
}

// q4_1 twin of flash_attention_masked_kernel: K and V read from quantized blocks.
// Arguments: as mg_flash_masked.
// Launch: 2D, blocks of 256 threads: (nHeads / min(nHeads/nKV, 8), rows), one block for up to 8 query heads of a K/V head, or (nHeads, rows), one per query head, which reads the keys more often and is faster when there are few rows.
extern "C" __global__ __launch_bounds__(256) void flash_attention_masked_q4_1_kernel(
    const float* q, const mg_attn_blk_q4_1* kCache, const mg_attn_blk_q4_1* vCache, const unsigned* mask, float* out, const unsigned* state, const int* seqPos,
    const unsigned* pRows, const unsigned* pHeads, const unsigned* pKV, const unsigned* pD, const unsigned* pSlots, const float* pScale
) {
    if (gridDim.x == *pHeads) mg_flash_masked<mg_attn_blk_q4_1, 1u>(q, kCache, vCache, mask, out, state, seqPos, pRows, pHeads, pKV, pD, pSlots, pScale);
    else mg_flash_masked<mg_attn_blk_q4_1, MG_MASKED_QHEADS>(q, kCache, vCache, mask, out, state, seqPos, pRows, pHeads, pKV, pD, pSlots, pScale);
}

#endif // STREAMS_HIP
