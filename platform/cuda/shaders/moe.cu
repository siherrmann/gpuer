#ifndef MOE_CU
#define MOE_CU

#include "common.cu"
#include "kquant.cu"
#include "matmul.cu"

// Lane-group width of the router and GEMV reductions.
#define MG_MOE_GROUP 32

// Gate/up activation of one expert row: SwiGLU up * silu(gate) when beta <= 0, else SiTU beta tanh(gate / beta) sigmoid(gate) * (linBeta > 0 ? linBeta tanh(up / linBeta) : up) (Inkling 2).
// g: gate value; u: up value; beta: gate cap (<= 0 selects SwiGLU); linBeta: up cap (<= 0 = none).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_moe_gate_act(float g, float u, float beta, float linBeta) {
    if (beta <= 0.0f) return u * (g / (1.0f + expf(-g)));
    const float a = beta * tanhf(g / beta) / (1.0f + expf(-g));
    return a * ((linBeta > 0.0f) ? linBeta * tanhf(u / linBeta) : u);
}

// The lowest finite float: a router candidate that is NaN or -inf ranks as MG_MOE_ROUTE_LOWEST, below every finite
// logit and above the knocked-out and padding candidates (-inf), so every token selects topK distinct experts.
#define MG_MOE_ROUTE_LOWEST (-3.402823466e+38f)

// MoE router: per-token top-K expert selection (sigmoid or softmax scores) plus the inverse mapping expert -> pairs and the compacted active-expert list. Pair p = token * topK + slot.
// logits: [nTok, nExperts] f32 read; ids: [nTok*topK] i32 write (expert per pair); wts: [nTok*topK] f32 write (weight per pair); counts: [EXPERTS] i32 write (pairs per expert); pairs: [EXPERTS, nTok] i32 write (pair ids per expert); active: [EXPERTS] i32 write (experts with pairs, ascending); nActiveOut: [1] i32 write (active expert count); usage: [EXPERTS] u32 incremented per selected expert or null; bias: [nExperts] f32 read, or null: selection by sigmoid(logit) + bias (needs bit0), the weights stay the unbiased sigmoids; nTok: token count; nExperts: <= EXPERTS; topK: <= 16; flags: bit0 sigmoid scores (else softmax), bit1 renormalise the selected scores to sum 1; scale: final weight multiplier.
// EXPERTS: most experts a layer may have, a power of two.
// Launch: one block of EXPERTS threads; 32-lane groups walk the tokens. Selection runs on raw logits (sigmoid saturates in fp32).
template <int EXPERTS>
__device__ __forceinline__ void mg_moe_route_op(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActiveOut,
    unsigned* usage, const float* bias, unsigned nTok, unsigned nExperts, unsigned topK, unsigned flags, float scale
) {
    __shared__ int sCnt[EXPERTS];
    __shared__ int sScan[EXPERTS];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % MG_MOE_GROUP;
    const unsigned grp = tid / MG_MOE_GROUP;
    const unsigned nGrp = blockDim.x / MG_MOE_GROUP;
    if (tid < EXPERTS) sCnt[tid] = 0;
    __syncthreads();

    for (unsigned t = grp; t < nTok; t += nGrp) {
        float sc[EXPERTS / MG_MOE_GROUP];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < EXPERTS / MG_MOE_GROUP; ++j) {
            unsigned e = lane + MG_MOE_GROUP * (unsigned)j;
            float v = (e < nExperts) ? logits[(size_t)t * nExperts + e] : -INFINITY;
            if (bias && e < nExperts) v = 1.0f / (1.0f + expf(-v)) + bias[e];
            // NaN and -inf rank as the lowest real value: a NaN compares false both ways, so the lanes' butterfly would
            // disagree on the winner and select an expert twice, overflowing its pair list into its neighbours'.
            if (e < nExperts && !(v >= MG_MOE_ROUTE_LOWEST)) v = MG_MOE_ROUTE_LOWEST;
            sc[j] = v;
            mx = fmaxf(mx, v);
        }
        // Selection runs on the raw logits (sigmoid and softmax are monotonic): fp32 sigmoid saturates to exactly 1.0 for
        // logits above ~17, which would turn the top of the ranking into index-order ties.
        float sum = 1.0f;
        if (!(flags & 1u)) {
            for (int off = MG_MOE_GROUP / 2; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off, MG_MOE_GROUP));
            sum = 0.0f;
#pragma unroll
            for (int j = 0; j < EXPERTS / MG_MOE_GROUP; ++j) sum += expf(sc[j] - mx);
            for (int off = MG_MOE_GROUP / 2; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, MG_MOE_GROUP);
        }
        // Lane k keeps slot k's expert and score, so the topK slots are written by topK lanes at once rather than
        // one after another by lane 0 (each write waits on its pair-list atomic).
        float myV = 0.0f;
        int myE = 0;
        float total = 0.0f;
        for (unsigned k = 0; k < topK; ++k) {
            float bv = sc[0];
            int be = (int)lane;
#pragma unroll
            for (int j = 1; j < EXPERTS / MG_MOE_GROUP; ++j) {
                if (sc[j] > bv) { bv = sc[j]; be = (int)(lane + MG_MOE_GROUP * (unsigned)j); }
            }
            for (int off = MG_MOE_GROUP / 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off, MG_MOE_GROUP);
                int oe = __shfl_xor_sync(0xffffffffu, be, off, MG_MOE_GROUP);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            const float raw = bias ? logits[(size_t)t * nExperts + (unsigned)be] : bv;
            const float score = (flags & 1u) ? 1.0f / (1.0f + expf(-raw)) : expf(bv - mx) / sum;
            if (lane == k) { myV = score; myE = be; }
            total += score;
            if ((unsigned)be % MG_MOE_GROUP == lane) {
                // knock the winner out of its owner lane's candidates
#pragma unroll
                for (int j = 0; j < EXPERTS / MG_MOE_GROUP; ++j) if ((int)(lane + MG_MOE_GROUP * (unsigned)j) == be) sc[j] = -INFINITY;
            }
        }
        const float norm = (flags & 2u) ? (1.0f / total) : 1.0f;
        if (lane < topK) {
            const int pos = atomicAdd(&sCnt[myE], 1);
            const int pair = (int)(t * topK + lane);
            pairs[(size_t)myE * nTok + pos] = pair;
            ids[pair] = myE;
            wts[pair] = myV * norm * scale;
            if (usage) atomicAdd(&usage[myE], 1u);
        }
    }
    __syncthreads();

    int c = 0;
    if (tid < EXPERTS) {
        c = sCnt[tid];
        counts[tid] = c;
        sScan[tid] = c > 0 ? 1 : 0;
    }
    __syncthreads();
    // inclusive scan over the "active" flags (Hillis-Steele), then compact
    for (int off = 1; off < EXPERTS; off <<= 1) {
        int v = 0;
        if (tid < EXPERTS && (int)tid >= off) v = sScan[tid - off];
        __syncthreads();
        if (tid < EXPERTS) sScan[tid] += v;
        __syncthreads();
    }
    if (tid < EXPERTS) {
        if (c > 0) active[sScan[tid] - 1] = (int)tid;
        if (tid == EXPERTS - 1) *nActiveOut = sScan[tid];
    }
}

// MoE router (eager launch); see mg_moe_route_op.
// logits: [nTok, nExperts] f32 read; ids: [nTok*topK] i32 write (expert per pair); wts: [nTok*topK] f32 write (weight per pair); counts: [256] i32 write (pairs per expert); pairs: [256, nTok] i32 write (pair ids per expert); active: [256] i32 write (experts with pairs, ascending); nActive: [1] i32 write (active expert count); usage: [256] u32 incremented per selected expert or null; nTok: token count; nExperts: <= 256; topK: <= 16; flags: bit0 sigmoid scores (else softmax), bit1 renormalise the selected scores to sum 1; scale: final weight multiplier.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage,
    unsigned nTok, unsigned nExperts, unsigned topK, unsigned flags, float scale
) {
    mg_moe_route_op<256>(logits, ids, wts, counts, pairs, active, nActive, usage, nullptr, nTok, nExperts, topK, flags, scale);
}

// ICB twin of moe_route_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// logits, ids, wts, counts, pairs, active, nActive, usage: as moe_route_kernel; pNTok, pNExperts, pTopK, pFlags, pScale: nTok, nExperts, topK, flags, scale.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_icb_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage,
    const unsigned* pNTok, const unsigned* pNExperts, const unsigned* pTopK, const unsigned* pFlags, const float* pScale
) {
    mg_moe_route_op<256>(logits, ids, wts, counts, pairs, active, nActive, usage, nullptr, *pNTok, *pNExperts, *pTopK, *pFlags, *pScale);
}

// MoE router selecting by sigmoid(logit) + bias[e] (Inkling 2 score correction, eager launch); the pair weights stay the unbiased sigmoid scores. See mg_moe_route_op.
// logits, ids, wts, counts, pairs, active, nActive, usage: as moe_route_kernel; bias: [nExperts] f32 read; nTok, nExperts, topK, flags (bit0 must be set), scale: as moe_route_kernel.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_bias_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage, const float* bias,
    unsigned nTok, unsigned nExperts, unsigned topK, unsigned flags, float scale
) {
    mg_moe_route_op<256>(logits, ids, wts, counts, pairs, active, nActive, usage, bias, nTok, nExperts, topK, flags, scale);
}

// ICB twin of moe_route_bias_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// logits, ids, wts, counts, pairs, active, nActive, usage, bias: as moe_route_bias_kernel; pNTok, pNExperts, pTopK, pFlags, pScale: nTok, nExperts, topK, flags, scale.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_bias_icb_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage, const float* bias,
    const unsigned* pNTok, const unsigned* pNExperts, const unsigned* pTopK, const unsigned* pFlags, const float* pScale
) {
    mg_moe_route_op<256>(logits, ids, wts, counts, pairs, active, nActive, usage, bias, *pNTok, *pNExperts, *pTopK, *pFlags, *pScale);
}

// moe_route_icb_kernel for layers of 257 to 512 experts; counts, pairs, active and usage have room for 512.
// logits, ids, wts, counts, pairs, active, nActive, usage, pNTok, pNExperts, pTopK, pFlags, pScale: as moe_route_icb_kernel.
// Launch: one block of 512 threads.
extern "C" __global__ void moe_route_wide_icb_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage,
    const unsigned* pNTok, const unsigned* pNExperts, const unsigned* pTopK, const unsigned* pFlags, const float* pScale
) {
    mg_moe_route_op<512>(logits, ids, wts, counts, pairs, active, nActive, usage, nullptr, *pNTok, *pNExperts, *pTopK, *pFlags, *pScale);
}

// moe_route_bias_icb_kernel for layers of 257 to 512 experts; counts, pairs, active and usage have room for 512.
// logits, ids, wts, counts, pairs, active, nActive, usage, bias, pNTok, pNExperts, pTopK, pFlags, pScale: as moe_route_bias_icb_kernel.
// Launch: one block of 512 threads.
extern "C" __global__ void moe_route_bias_wide_icb_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage, const float* bias,
    const unsigned* pNTok, const unsigned* pNExperts, const unsigned* pTopK, const unsigned* pFlags, const float* pScale
) {
    mg_moe_route_op<512>(logits, ids, wts, counts, pairs, active, nActive, usage, bias, *pNTok, *pNExperts, *pTopK, *pFlags, *pScale);
}

// Tokens covered per router-logits block.
#define MG_MOE_RL_TOK 16

// mg_moe_rl_dot4 is a lane's share of one k-step of a router logit; every path of mg_moe_router_logits_op sums it in the
// same order, so a token's logits do not depend on its tile.
__device__ __forceinline__ float mg_moe_rl_dot4(float4 w, float4 x) {
    return w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
}

// Router logits of one full 16-token tile with NSG 32-lane groups: group s takes all NSG experts of the block for tokens
// t0 + s * 16 / NSG .. + 16 / NSG, so a weight float4 serves 16 / NSG tokens and an activation float4 NSG experts (one
// expert per group re-read every activation for each expert: 17 loads per 16 dot products).
// x, w, out, K, nExperts: as mg_moe_router_logits_op; e0: first expert of the block; t0: first token; s, lane: group and lane.
// Launch: called by every 32-lane group of a moe_router_logits_kernel block of NSG groups.
template <int NSG>
__device__ __forceinline__ void mg_moe_router_logits_tile(
    const float* x, const float* w, float* out, unsigned K, unsigned nExperts, unsigned e0, unsigned t0, unsigned s, unsigned lane
) {
    constexpr int TPS = MG_MOE_RL_TOK / NSG;
    float acc[NSG][TPS];
    const float* wr[NSG];
    const float* xr[TPS];
#pragma unroll
    for (int j = 0; j < NSG; ++j) {
        wr[j] = w + (size_t)min(e0 + (unsigned)j, nExperts - 1u) * K;
#pragma unroll
        for (int i = 0; i < TPS; ++i) acc[j][i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < TPS; ++i) xr[i] = x + (size_t)(t0 + s * (unsigned)TPS + (unsigned)i) * K;
    for (unsigned k = lane * 4u; k < K; k += MG_MOE_GROUP * 4u) {
        float4 xv[TPS];
#pragma unroll
        for (int i = 0; i < TPS; ++i) xv[i] = *(const float4*)(xr[i] + k);
#pragma unroll
        for (int j = 0; j < NSG; ++j) {
            const float4 wv = *(const float4*)(wr[j] + k);
#pragma unroll
            for (int i = 0; i < TPS; ++i) acc[j][i] += mg_moe_rl_dot4(wv, xv[i]);
        }
    }
#pragma unroll
    for (int j = 0; j < NSG; ++j) {
#pragma unroll
        for (int i = 0; i < TPS; ++i) {
            const float v = mg_kq_sum32(acc[j][i]);
            if (lane == 0 && e0 + (unsigned)j < nExperts) out[(size_t)(t0 + s * (unsigned)TPS + (unsigned)i) * nExperts + e0 + (unsigned)j] = v;
        }
    }
}

// Exact fp32 router logits out[t,e] = sum_k w[e,k] * x[t,k] (the tiled GEMM multiplies in fp16 and flips near-tied
// experts between prefill and decode). A block of blockDim.x / 32 groups covers as many experts and 16 tokens: a full
// tile with 4 or 8 groups through mg_moe_router_logits_tile, otherwise (the last tile, a decode step) one group per
// expert over the tile's tokens.
// x: [nTok, K] f32 read; w: [nExperts, K] f32 read; out: [nTok, nExperts] f32 write; nTok: token count; K: hidden width; nExperts: expert count.
// Launch: 2D, (ceil(nExperts / (blockDim.x / 32)), ceil(nTok / 16)), one expert per 32-lane group of the block.
__device__ __forceinline__ void mg_moe_router_logits_op(
    const float* x, const float* w, float* out, unsigned nTok, unsigned K, unsigned nExperts
) {
    const unsigned lane = threadIdx.x % MG_MOE_GROUP;
    const unsigned grp = threadIdx.x / MG_MOE_GROUP;
    const unsigned nGrp = blockDim.x / MG_MOE_GROUP;
    const unsigned e0 = blockIdx.x * nGrp;
    const unsigned t0 = blockIdx.y * MG_MOE_RL_TOK;
    if (t0 + MG_MOE_RL_TOK <= nTok && e0 < nExperts) {
        if (nGrp == 4u) { mg_moe_router_logits_tile<4>(x, w, out, K, nExperts, e0, t0, grp, lane); return; }
        if (nGrp == 8u) { mg_moe_router_logits_tile<8>(x, w, out, K, nExperts, e0, t0, grp, lane); return; }
    }
    const unsigned e = e0 + grp;
    if (e >= nExperts) return; // uniform per group
    const unsigned nt = min(nTok - t0, (unsigned)MG_MOE_RL_TOK);
    const float* wr = w + (size_t)e * K;
    if (nt == 1u) {
        // a decode step: the loads of four k-steps in flight instead of one
        float acc = 0.0f;
        const float* xr = x + (size_t)t0 * K;
#pragma unroll 4
        for (unsigned k = lane * 4u; k < K; k += MG_MOE_GROUP * 4u) {
            acc += mg_moe_rl_dot4(*(const float4*)(wr + k), *(const float4*)(xr + k));
        }
        const float v = mg_kq_sum32(acc);
        if (lane == 0) out[(size_t)t0 * nExperts + e] = v;
        return;
    }
    float acc[MG_MOE_RL_TOK];
#pragma unroll
    for (int i = 0; i < MG_MOE_RL_TOK; ++i) acc[i] = 0.0f;
    for (unsigned k = lane * 4u; k < K; k += MG_MOE_GROUP * 4u) {
        const float4 wv = *(const float4*)(wr + k);
#pragma unroll
        for (int i = 0; i < MG_MOE_RL_TOK; ++i) {
            const unsigned t = t0 + (unsigned)i;
            if (t < nTok) acc[i] += mg_moe_rl_dot4(wv, *(const float4*)(x + (size_t)t * K + k));
        }
    }
#pragma unroll
    for (int i = 0; i < MG_MOE_RL_TOK; ++i) {
        const float v = mg_kq_sum32(acc[i]);
        if (lane == 0 && t0 + (unsigned)i < nTok) out[(size_t)(t0 + i) * nExperts + e] = v;
    }
}

// Exact fp32 router logits (eager launch); see mg_moe_router_logits_op.
// x: [nTok, K] f32 read; w: [nExperts, K] f32 read; out: [nTok, nExperts] f32 write; nTok: token count; K: hidden width; nExperts: expert count.
// Launch: 2D, (ceil(nExperts / (blockDim.x / 32)), ceil(nTok / 16)).
extern "C" __global__ void moe_router_logits_kernel(
    const float* x, const float* w, float* out, unsigned nTok, unsigned K, unsigned nExperts
) {
    mg_moe_router_logits_op(x, w, out, nTok, K, nExperts);
}

// ICB twin of moe_router_logits_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// x, w, out: as the eager kernel; pNTok, pK, pNExperts: nTok, K, nExperts.
// Launch: as moe_router_logits_kernel.
extern "C" __global__ void moe_router_logits_icb_kernel(
    const float* x, const float* w, float* out, const unsigned* pNTok, const unsigned* pK, const unsigned* pNExperts
) {
    mg_moe_router_logits_op(x, w, out, *pNTok, *pK, *pNExperts);
}

#define MG_MOE_CHUNK 16

// Products of an expert: DOWN reads the pair's own activation row, GATE_UP the token's row through two matrices, UP the token's row through one matrix.
enum mg_moe_kind { MG_MOE_DOWN = 0, MG_MOE_GATE_UP = 1, MG_MOE_UP = 2 };

// Activation of an expert without a gate: the square of the positive part of bound * tanh(v / bound).
// v: up product; bound: > 0.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_moe_act_up(float v, float bound) {
    const float p = fmaxf(bound * tanhf(v / bound), 0.0f);
    return p * p;
}

// Sum across the 32 lanes of a group, the same bits in every lane and those mg_kq_sum32 leaves in lane 0.
// v: per-lane partial value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_moe_sum32(float v) {
#pragma unroll
    for (int off = MG_MOE_GROUP / 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, MG_MOE_GROUP);
    return v;
}

// Expert GEMV for up to MROWS pairs of one expert: NR output rows per 32-lane group, each weight block decoded once and applied to all MROWS pair columns; GATE_UP fuses gate and up with mg_moe_gate_act.
// x: f32 activations; w0: gate (or down) matrix bytes; w1: up matrix bytes (GATE_UP only); out: [nTok*topK, outDim] f32 write; myPairs: pair ids of this expert; nPairs: pairs of this expert; c0: first pair of this chunk; inDim, outDim, topK: shapes; firstRow: first output row; lane: lane 0..31; beta, linBeta: as mg_moe_gate_act, beta is the bound of mg_moe_act_up for UP.
// Launch: called by one 32-lane group; Q supplies the quant block traits (ELEMS, BYTES, LANES, Frag, Stage).
template <typename Q, int NR, int MROWS, mg_moe_kind KIND>
__device__ __forceinline__ void mg_moe_chunk_op(
    const float* x, const unsigned char* w0, const unsigned char* w1, float* out,
    const int* myPairs, int nPairs, int c0, int inDim, int outDim, int topK, int firstRow, unsigned lane, float beta, float linBeta
) {
    constexpr bool GATEUP = KIND == MG_MOE_GATE_UP;
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const unsigned ix = lane / (unsigned)Q::LANES;
    const unsigned il = lane % (unsigned)Q::LANES;
    const int step = MG_KQUANT_SG / Q::LANES;

    const unsigned char* wr0[NR];
    const unsigned char* wr1[NR];
    float acc0[NR][MROWS];
    float acc1[NR][MROWS];
    size_t xRow[MROWS];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = firstRow + r;
        if (row > outDim - 1) row = outDim - 1;
        wr0[r] = w0 + (size_t)row * rowStride;
        wr1[r] = GATEUP ? (w1 + (size_t)row * rowStride) : nullptr;
#pragma unroll
        for (int m = 0; m < MROWS; ++m) { acc0[r][m] = 0.0f; acc1[r][m] = 0.0f; }
    }
#pragma unroll
    for (int m = 0; m < MROWS; ++m) {
        int mc = c0 + m;
        if (mc > nPairs - 1) mc = nPairs - 1;
        const int pair = myPairs[mc];
        // gate/up and up read the token's hidden row; down reads the pair's own activation row
        xRow[m] = KIND != MG_MOE_DOWN ? (size_t)(pair / topK) * (size_t)inDim : (size_t)pair * (size_t)inDim;
    }

    for (int ib = (int)ix; ib < nb; ib += step) {
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
        typename Q::Frag f0[NR];
        typename Q::Frag f1[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            f0[r] = Q::frag(wr0[r] + blkOff, il);
            if (GATEUP) f1[r] = Q::frag(wr1[r] + blkOff, il);
        }
#pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            typename Q::Stage st;
            Q::stage(x + xRow[m] + (size_t)ib * (size_t)Q::ELEMS, il, st);
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                acc0[r][m] += Q::apply(f0[r], st);
                if (GATEUP) acc1[r][m] += Q::apply(f1[r], st);
            }
        }
    }

    // After the reduction every lane holds every sum, so lane l applies and stores the one of row l / MROWS and pair
    // l % MROWS instead of lane 0 all of them in turn.
    float a = 0.0f, b = 0.0f;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            const float g = mg_moe_sum32(acc0[r][m]);
            const float u = GATEUP ? mg_moe_sum32(acc1[r][m]) : 0.0f;
            if (lane == (unsigned)(r * MROWS + m)) { a = g; b = u; }
        }
    }
    const int row = firstRow + (int)lane / MROWS, mc = c0 + (int)lane % MROWS;
    if (lane < (unsigned)(NR * MROWS) && row < outDim && mc < nPairs) {
        out[(size_t)myPairs[mc] * (size_t)outDim + row] = GATEUP ? mg_moe_gate_act(a, b, beta, linBeta) : KIND == MG_MOE_UP ? mg_moe_act_up(a, beta) : a;
    }
}

// Shared body of the decode-form expert kernels: block (x, y) handles the y-th active expert and two 32-lane groups of NR rows each, looping over the expert's pairs in chunks of up to 16.
// x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] u64 device addresses of expert units (gate | up | down matrices back to back, gate and up of matBytes each; UP: up | down); counts: [EXPERTS] i32 pairs per expert; pairs: [EXPERTS, nTok] (the router's) i32 pair ids per expert; active: [EXPERTS] i32 active expert list; nActive: [1] i32 active expert count; out: f32 [nTok*topK, outDim] write; nTok: token count; inDim: input width; outDim: output width; topK: experts per token; matBytes: bytes of one gate or up matrix; beta, linBeta: as mg_moe_chunk_op.
// Launch: 2D, (ceil(outDim / (2*NR)), maxActive), 64 threads; blocks past nActive exit.
template <typename Q, int NR, mg_moe_kind KIND>
__device__ __forceinline__ void mg_moe_expert_entry(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK, unsigned matBytes,
    float beta, float linBeta
) {
    const int ae = (int)blockIdx.y;
    if (ae >= *nActive) return;
    const int e = active[ae];
    const int n = counts[e];
    if (n <= 0) return;
    const unsigned simdGroupId = threadIdx.x / MG_KQUANT_SG;
    const unsigned lane = threadIdx.x % MG_KQUANT_SG;
    const int firstRow = (int)(blockIdx.x * (2u * (unsigned)NR) + simdGroupId * (unsigned)NR);
    if (firstRow >= (int)outDim) return;
    const unsigned char* unit = (const unsigned char*)table[e];
    const unsigned char* w0 = KIND != MG_MOE_DOWN ? unit : (unit + 2ull * matBytes);
    const unsigned char* w1 = KIND == MG_MOE_GATE_UP ? (unit + matBytes) : nullptr;
    const int* myPairs = pairs + (size_t)e * nTok;
    for (int c0 = 0; c0 < n; c0 += MG_MOE_CHUNK) {
        const int cnt = min(MG_MOE_CHUNK, n - c0);
        if (cnt <= 1)      mg_moe_chunk_op<Q, NR, 1, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 2) mg_moe_chunk_op<Q, NR, 2, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 4) mg_moe_chunk_op<Q, NR, 4, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 8) mg_moe_chunk_op<Q, NR, 8, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else               mg_moe_chunk_op<Q, NR, 16, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
    }
}

// Gate and up products of every active expert fused with SwiGLU, q4_1 weights (eager launch); see mg_moe_expert_entry.
// x: [nTok, inDim] f32 read, a row per token; table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes: as mg_moe_expert_entry.
// Launch: 2D, (ceil(outDim / 4), maxActive), 64 threads.
extern "C" __global__ void moe_gate_up_q4_1_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, const int* nActive, float* out,
    unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK, unsigned matBytes
) {
    mg_moe_expert_entry<mg_gemv_q4_1, 2, MG_MOE_GATE_UP>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes, 0.0f, 0.0f);
}

// Gate and up products of every active expert fused with the SiTU activation, q4_1 weights (eager launch); see mg_moe_expert_entry.
// x: [nTok, inDim] f32 read, a row per token; table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes: as mg_moe_expert_entry; beta, linBeta: as mg_moe_gate_act.
// Launch: 2D, (ceil(outDim / 4), maxActive), 64 threads.
extern "C" __global__ void moe_gate_up_situ_q4_1_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, const int* nActive, float* out,
    unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK, unsigned matBytes, float beta, float linBeta
) {
    mg_moe_expert_entry<mg_gemv_q4_1, 2, MG_MOE_GATE_UP>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes, beta, linBeta);
}

// Down product of every active expert, q4_1 weights (eager launch); see mg_moe_expert_entry.
// x: [nTok*topK, inDim] f32 read, a row per pair; table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes: as mg_moe_expert_entry.
// Launch: 2D, (ceil(outDim / 4), maxActive), 64 threads.
extern "C" __global__ void moe_down_q4_1_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, const int* nActive, float* out,
    unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK, unsigned matBytes
) {
    mg_moe_expert_entry<mg_gemv_q4_1, 2, MG_MOE_DOWN>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes, 0.0f, 0.0f);
}

// T3_2 scale of every grid code: 0 for code 0, else fp32(2^((k - 328) / 32)) (backend.T3_2Grid).
__constant__ float mg_t3_2_grid[256] = {
    0.0f, 0.000839169603f, 0.000857545005f, 0.000876322796f, 0.000895511766f, 0.000915120938f, 0.000935159449f, 0.000955636788f,
    0.0009765625f, 0.000997946481f, 0.00101979857f, 0.00104212936f, 0.00106494897f, 0.00108826836f, 0.00111209822f, 0.0011364501f,
    0.00116133504f, 0.00118676503f, 0.00121275173f, 0.00123930757f, 0.00126644492f, 0.00129417644f, 0.00132251519f, 0.00135147455f,
    0.00138106791f, 0.00141130935f, 0.00144221308f, 0.00147379341f, 0.00150606525f, 0.00153904385f, 0.00157274446f, 0.00160718313f,
    0.00164237584f, 0.00167833921f, 0.00171509001f, 0.00175264559f, 0.00179102353f, 0.00183024188f, 0.0018703189f, 0.00191127358f,
    0.001953125f, 0.00199589296f, 0.00203959714f, 0.00208425871f, 0.00212989794f, 0.00217653671f, 0.00222419645f, 0.00227290019f,
    0.00232267007f, 0.00237353006f, 0.00242550345f, 0.00247861515f, 0.00253288983f, 0.00258835289f, 0.00264503038f, 0.0027029491f,
    0.00276213582f, 0.0028226187f, 0.00288442615f, 0.00294758682f, 0.0030121305f, 0.0030780877f, 0.00314548891f, 0.00321436627f,
    0.00328475167f, 0.00335667841f, 0.00343018002f, 0.00350529118f, 0.00358204707f, 0.00366048375f, 0.0037406378f, 0.00382254715f,
    0.00390625f, 0.00399178592f, 0.00407919427f, 0.00416851742f, 0.00425979588f, 0.00435307343f, 0.00444839289f, 0.00454580039f,
    0.00464534014f, 0.00474706013f, 0.0048510069f, 0.0049572303f, 0.00506577967f, 0.00517670577f, 0.00529006077f, 0.00540589821f,
    0.00552427163f, 0.0056452374f, 0.00576885231f, 0.00589517364f, 0.00602426101f, 0.0061561754f, 0.00629097782f, 0.00642873254f,
    0.00656950334f, 0.00671335682f, 0.00686036004f, 0.00701058237f, 0.00716409413f, 0.0073209675f, 0.00748127559f, 0.0076450943f,
    0.0078125f, 0.00798357185f, 0.00815838855f, 0.00833703484f, 0.00851959176f, 0.00870614685f, 0.00889678579f, 0.00909160078f,
    0.00929068029f, 0.00949412026f, 0.00970201381f, 0.00991446059f, 0.0101315593f, 0.0103534115f, 0.0105801215f, 0.0108117964f,
    0.0110485433f, 0.0112904748f, 0.0115377046f, 0.0117903473f, 0.012048522f, 0.0123123508f, 0.0125819556f, 0.0128574651f,
    0.0131390067f, 0.0134267136f, 0.0137207201f, 0.0140211647f, 0.0143281883f, 0.014641935f, 0.0149625512f, 0.0152901886f,
    0.015625f, 0.0159671437f, 0.0163167771f, 0.0166740697f, 0.0170391835f, 0.0174122937f, 0.0177935716f, 0.0181832016f,
    0.0185813606f, 0.0189882405f, 0.0194040276f, 0.0198289212f, 0.0202631187f, 0.0207068231f, 0.0211602431f, 0.0216235928f,
    0.0220970865f, 0.0225809496f, 0.0230754092f, 0.0235806946f, 0.024097044f, 0.0246247016f, 0.0251639113f, 0.0257149301f,
    0.0262780134f, 0.0268534273f, 0.0274414402f, 0.0280423295f, 0.0286563765f, 0.02928387f, 0.0299251024f, 0.0305803772f,
    0.03125f, 0.0319342874f, 0.0326335542f, 0.0333481394f, 0.0340783671f, 0.0348245874f, 0.0355871432f, 0.0363664031f,
    0.0371627212f, 0.037976481f, 0.0388080552f, 0.0396578424f, 0.0405262373f, 0.0414136462f, 0.0423204862f, 0.0432471856f,
    0.0441941731f, 0.0451618992f, 0.0461508185f, 0.0471613891f, 0.048194088f, 0.0492494032f, 0.0503278226f, 0.0514298603f,
    0.0525560267f, 0.0537068546f, 0.0548828803f, 0.056084659f, 0.0573127531f, 0.05856774f, 0.0598502047f, 0.0611607544f,
    0.0625f, 0.0638685748f, 0.0652671084f, 0.0666962788f, 0.0681567341f, 0.0696491748f, 0.0711742863f, 0.0727328062f,
    0.0743254423f, 0.075952962f, 0.0776161104f, 0.0793156847f, 0.0810524747f, 0.0828272924f, 0.0846409723f, 0.0864943713f,
    0.0883883461f, 0.0903237984f, 0.0923016369f, 0.0943227783f, 0.0963881761f, 0.0984988064f, 0.100655645f, 0.102859721f,
    0.105112053f, 0.107413709f, 0.109765761f, 0.112169318f, 0.114625506f, 0.11713548f, 0.119700409f, 0.122321509f,
    0.125f, 0.12773715f, 0.130534217f, 0.133392558f, 0.136313468f, 0.13929835f, 0.142348573f, 0.145465612f,
    0.148650885f, 0.151905924f, 0.155232221f, 0.158631369f, 0.162104949f, 0.165654585f, 0.169281945f, 0.172988743f,
    0.176776692f, 0.180647597f, 0.184603274f, 0.188645557f, 0.192776352f, 0.196997613f, 0.20131129f, 0.205719441f,
};

// The five trits of a T3_2 code byte b, which holds them as ceil(256 q / 3^5): digit n (0 most significant),
// ((b * 3^n) & 255) * 3 >> 8, in bits 2n..2n+1. Constant multipliers, so no runtime-indexed 3^n array (scratch memory) and
// no table read per byte (a divergent load per lane).
// b: the code byte.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned mg_t3_2_trits(unsigned b) {
    return ((((b * 1u) & 0xFFu) * 3u) >> 8) | (((((b * 3u) & 0xFFu) * 3u) >> 8) << 2) |
           (((((b * 9u) & 0xFFu) * 3u) >> 8) << 4) | (((((b * 27u) & 0xFFu) * 3u) >> 8) << 6) |
           (((((b * 81u) & 0xFFu) * 3u) >> 8) << 8);
}

// T3_2 GEMV traits for mg_moe_chunk_op: a 512-weight block of four 128-weight sub-blocks; lane il decodes chunk il % 4 of
// sub-block il / 4 (32 weights). Weight 4i + l of a chunk is digit i of qs[4c + l] for i < 5, weights 20..23 and 28 are
// the digits of qs[16 + 2c], 24..27 and 29 those of qs[17 + 2c], 30 and 31 digits 2(c % 2) and 2(c % 2) + 1 of the qh
// byte. frag packs the chunk's trits byte by byte (mg_t3_2_trits) once per block, reused by every pair of a chunk;
// stage puts the activations in the same byte order and keeps their sum, so the dot is sum(t * y) - sum(y).
// Per-thread helpers, no launch geometry.
struct mg_gemv_t3_2 {
    static constexpr int ELEMS = 512;
    static constexpr int BYTES = 108;
    static constexpr int LANES = 16;
    struct Stage { float y[32]; float sumy; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float4* yb = (const float4*)(xb + 128u * (il / 4u) + 32u * (il % 4u));
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = yb[i];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            s.y[i] = v[i].x;
            s.y[5 + i] = v[i].y;
            s.y[10 + i] = v[i].z;
            s.y[15 + i] = v[i].w;
        }
        s.y[20] = v[5].x; s.y[21] = v[5].y; s.y[22] = v[5].z; s.y[23] = v[5].w;
        s.y[25] = v[6].x; s.y[26] = v[6].y; s.y[27] = v[6].z; s.y[28] = v[6].w;
        s.y[24] = v[7].x;
        s.y[29] = v[7].y;
        s.y[30] = v[7].z;
        s.y[31] = v[7].w;
        float4 t = v[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            t.x += v[i].x;
            t.y += v[i].y;
            t.z += v[i].z;
            t.w += v[i].w;
        }
        s.sumy = (t.x + t.y) + (t.z + t.w);
    }
    struct Frag { float d; unsigned t0; unsigned t1; unsigned t2; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        const unsigned s = il / 4u, c = il % 4u;
        const unsigned char* qs = blk + 12u + 24u * s;
        Frag f;
        f.d = mg_t3_2_grid[blk[s]];
        f.t0 = mg_t3_2_trits(qs[4u * c]) | (mg_t3_2_trits(qs[4u * c + 1u]) << 10) | (mg_t3_2_trits(qs[4u * c + 2u]) << 20);
        f.t1 = mg_t3_2_trits(qs[4u * c + 3u]) | (mg_t3_2_trits(qs[16u + 2u * c]) << 10) | (mg_t3_2_trits(qs[17u + 2u * c]) << 20);
        f.t2 = (mg_t3_2_trits(blk[4u + 2u * s + (c >> 1)]) >> (4u * (c & 1u))) & 0xFu;
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 15; ++j) {
            a0 += (float)((f.t0 >> (2u * (unsigned)j)) & 3u) * s.y[j];
            a1 += (float)((f.t1 >> (2u * (unsigned)j)) & 3u) * s.y[15 + j];
        }
        a0 += (float)(f.t2 & 3u) * s.y[30];
        a1 += (float)(f.t2 >> 2) * s.y[31];
        return f.d * ((a0 + a1) - s.sumy);
    }
};

// P5_1 GEMV traits for mg_moe_chunk_op: a 128-weight block; lane il decodes chunk il (32 weights) from its code bytes A,
// B and its 12 bits of the pair field, each byte a base-5 fraction read digit by digit.
// Per-thread helpers, no launch geometry.
struct mg_gemv_p5_1 {
    static constexpr int ELEMS = 128;
    static constexpr int BYTES = 40;
    static constexpr int LANES = 4;
    struct Stage { float y[32]; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float* yb = xb + 32u * il;
#pragma unroll
        for (int r = 0; r < 32; ++r) s.y[r] = yb[r];
    }
    struct Frag { float d; unsigned a[4]; unsigned b[4]; unsigned h; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        Frag f;
        f.d = mg_half_to_float((unsigned short)(blk[38] | ((unsigned short)blk[39] << 8)));
#pragma unroll
        for (int j = 0; j < 4; ++j) { f.a[j] = blk[8u * il + (unsigned)j]; f.b[j] = blk[8u * il + 4u + (unsigned)j]; }
        unsigned long long h = 0;
#pragma unroll
        for (int i = 0; i < 6; ++i) h |= (unsigned long long)blk[32 + i] << (8 * i);
        f.h = (unsigned)((h >> (12u * il)) & 0xFFFu);
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned g = f.a[j] & 0xFEu;
#pragma unroll
            for (int n = 0; n < 3; ++n) { const unsigned t = 5u * g; acc += (float)((int)(t >> 8) - 2) * s.y[4 * n + j]; g = t & 0xFFu; }
            g = f.b[j] & 0xFEu;
#pragma unroll
            for (int n = 0; n < 3; ++n) { const unsigned t = 5u * g; acc += (float)((int)(t >> 8) - 2) * s.y[12 + 4 * n + j]; g = t & 0xFFu; }
            g = ((f.a[j] & 1u) | ((f.b[j] & 1u) << 1) | (((f.h >> (3u * (unsigned)j)) & 7u) << 2)) << 3;
#pragma unroll
            for (int n = 0; n < 2; ++n) { const unsigned t = 5u * g; acc += (float)((int)(t >> 8) - 2) * s.y[24 + 4 * n + j]; g = t & 0xFFu; }
        }
        return f.d * acc;
    }
};

// Shared body of the moe_gate_up_<FMT> / moe_down_<FMT> kernels over tiered units (backend.MoETierUnit): as
// mg_moe_expert_entry, but the unit header places the matrices and an expert whose projection is not stored in format
// FMTID is left to the kernel of its format.
// x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK: as mg_moe_expert_entry.
// Launch: 2D, (ceil(outDim / (2*NR)), maxActive), 64 threads; blocks past nActive exit.
template <typename Q, int NR, bool GATEUP, unsigned FMTID>
__device__ __forceinline__ void mg_moe_tier_entry(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK
) {
    const int ae = (int)blockIdx.y;
    if (ae >= *nActive) return;
    const int e = active[ae];
    const int n = counts[e];
    if (n <= 0) return;
    const unsigned char* unit = (const unsigned char*)table[e];
    const unsigned* hdr = (const unsigned*)unit;
    if (hdr[GATEUP ? 0 : 1] != FMTID) return;
    const unsigned simdGroupId = threadIdx.x / MG_KQUANT_SG;
    const unsigned lane = threadIdx.x % MG_KQUANT_SG;
    const int firstRow = (int)(blockIdx.x * (2u * (unsigned)NR) + simdGroupId * (unsigned)NR);
    if (firstRow >= (int)outDim) return;
    constexpr mg_moe_kind KIND = GATEUP ? MG_MOE_GATE_UP : MG_MOE_DOWN;
    const unsigned char* w0 = GATEUP ? (unit + 16) : (unit + hdr[3]);
    const unsigned char* w1 = GATEUP ? (unit + hdr[2]) : nullptr;
    const int* myPairs = pairs + (size_t)e * nTok;
    for (int c0 = 0; c0 < n; c0 += MG_MOE_CHUNK) {
        const int cnt = min(MG_MOE_CHUNK, n - c0);
        if (cnt <= 1)      mg_moe_chunk_op<Q, NR, 1, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
        else if (cnt <= 4) mg_moe_chunk_op<Q, NR, 4, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
        else               mg_moe_chunk_op<Q, NR, 16, KIND>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
    }
}

// Instantiates moe_gate_up_<FMT>_kernel and moe_down_<FMT>_kernel over tiered units for the matrices of format FMTID
// (its backend.QuantType) with quant traits TRAITS, plus their _icb_kernel twins.
// Arguments of each kernel: x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK: as moe_gate_up_q4_1_kernel without matBytes.
// Launch: 2D, (ceil(outDim / 4), maxActive), 64 threads.
#define MG_MOE_DEFINE_TIER_KERNELS(FMT, TRAITS, FMTID)                                                        \
extern "C" __global__ void moe_gate_up_##FMT##_kernel(                                                      \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK) {         \
    mg_moe_tier_entry<TRAITS, 2, true, FMTID>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK); \
}                                                                                                            \
extern "C" __global__ void moe_gate_up_##FMT##_icb_kernel(                                                  \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,       \
    const unsigned* pTopK) {                                                                                 \
    mg_moe_tier_entry<TRAITS, 2, true, FMTID>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK); \
}                                                                                                            \
extern "C" __global__ void moe_down_##FMT##_kernel(                                                         \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK) {         \
    mg_moe_tier_entry<TRAITS, 2, false, FMTID>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK); \
}                                                                                                            \
extern "C" __global__ void moe_down_##FMT##_icb_kernel(                                                     \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,       \
    const unsigned* pTopK) {                                                                                 \
    mg_moe_tier_entry<TRAITS, 2, false, FMTID>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK); \
}

MG_MOE_DEFINE_TIER_KERNELS(t3_2, mg_gemv_t3_2, 67u)
MG_MOE_DEFINE_TIER_KERNELS(p5_1, mg_gemv_p5_1, 64u)

// FP8 expert weights with block scales ("FP8B", 132 B per 128 values: fp32 scale | 128 E4M3 codes, value = scale * code). Lane il owns values 8*il..8*il+7.
// An E4M3 code shifted by 7 is the half with the same mantissa and an exponent bias of 15 instead of 7, subnormals included: 2^-8 of the value.
struct mg_gemv_fp8b {
    static constexpr int ELEMS = 128;
    static constexpr int BYTES = 132;
    static constexpr int LANES = 16;
    struct Stage { float x[8]; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) s.x[i] = xb[8u * il + i];
    }
    struct Frag { float d; unsigned q[2]; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        const unsigned* w = (const unsigned*)blk + 1u + 2u * il;
        Frag f;
        f.d = *(const float*)blk * 256.0f;
        f.q[0] = w[0];
        f.q[1] = w[1];
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned v = f.q[i >> 2] >> (8 * (i & 3));
            acc += mg_half_to_float((unsigned short)(((v & 0x7Fu) << 7) | ((v & 0x80u) << 8))) * s.x[i];
        }
        return f.d * acc;
    }
};

// The 8 bytes at p, whatever its alignment.
// p: read, only the words that hold those bytes are touched; lo, hi: bytes 0..3 and 4..7 write.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_moe_load8(const unsigned char* p, unsigned& lo, unsigned& hi) {
    const unsigned* a = (const unsigned*)((size_t)p & ~(size_t)3);
    const unsigned sh = 8u * (unsigned)((size_t)p & 3u);
    const unsigned w1 = a[1], w2 = *(const unsigned*)(((size_t)p + 7u) & ~(size_t)3);
    lo = (unsigned)((((unsigned long long)w1 << 32) | a[0]) >> sh);
    hi = (unsigned)((((unsigned long long)w2 << 32) | w1) >> sh);
}

// Scale of an MXFP4 block for codes read as integers: 2^(e - 128), e = the block's shared exponent.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_moe_mx_scale(unsigned e) { return __uint_as_float(e < 2u ? 0x00200000u << e : (e - 1u) << 23); }

// Value of an MXFP4 code (sign, 2 exponent bits, 1 mantissa bit) times 2: 0 1 2 3 4 6 8 12.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_moe_mx_value(unsigned q) {
    const float v = (float)((0xC8643210u >> (4u * (q & 7u))) & 0xFu);
    return (q & 8u) ? -v : v;
}

// MXFP4 expert weights (17 B per 32 values: exponent byte | 16 bytes, low nibbles = values 0..15, high nibbles = 16..31). Lane il owns 8 values: bytes
// 8*(il/2).. of the low (il even) or high nibbles.
struct mg_gemv_mxfp4 {
    static constexpr int ELEMS = 32;
    static constexpr int BYTES = 17;
    static constexpr int LANES = 4;
    struct Stage { float x[8]; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float* xl = xb + 16u * (il & 1u) + 8u * (il >> 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) s.x[i] = xl[i];
    }
    struct Frag { float d; unsigned q[2]; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        Frag f;
        f.d = mg_moe_mx_scale(blk[0]);
        mg_moe_load8(blk + 1u + 8u * (il >> 1), f.q[0], f.q[1]);
        f.q[0] >>= 4u * (il & 1u);
        f.q[1] >>= 4u * (il & 1u);
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += mg_moe_mx_value(f.q[i >> 2] >> (8 * (i & 3))) * s.x[i];
        return f.d * acc;
    }
};

// Half (BF = false) and bfloat16 (BF = true) expert weights in groups of 32 values. Lane il owns values 8*il..8*il+7.
template <bool BF>
struct mg_gemv_f16 {
    static constexpr int ELEMS = 32;
    static constexpr int BYTES = 64;
    static constexpr int LANES = 4;
    struct Stage { float x[8]; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) s.x[i] = xb[8u * il + i];
    }
    struct Frag { float w[8]; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        const unsigned short* h = (const unsigned short*)blk + 8u * il;
        Frag f;
#pragma unroll
        for (int i = 0; i < 8; ++i) f.w[i] = BF ? __uint_as_float((unsigned)h[i] << 16) : mg_half_to_float(h[i]);
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc += f.w[i] * s.x[i];
        return acc;
    }
};

// Prefill reads expert weights in slabs: the values of a row that are staged together. A slab trait per format names
// ELEMS, BYTES: values and bytes of a slab (at most 272 bytes, 64 rows of two matrices have to fit the shared memory); read8(s, k, w): decodes values k..k+7 (k a multiple of 8) of the slab staged at s.
// No launch geometry.
struct mg_moe_slab_q4_1 {
    static constexpr int ELEMS = 256, BYTES = 160;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const unsigned char* b = s + (k >> 5) * 20;
        const unsigned dm = *(const unsigned*)b;
        const float d = mg_half_to_float((unsigned short)(dm & 0xFFFFu)), m = mg_half_to_float((unsigned short)(dm >> 16));
        const unsigned* q = (const unsigned*)(b + 4 + (k & 15));
        const int hi = (k & 16) >> 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = (float)((q[i >> 2] >> (8 * (i & 3) + hi)) & 0xFu) * d + m;
    }
};

struct mg_moe_slab_q4_0 {
    static constexpr int ELEMS = 256, BYTES = 144;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const unsigned short* b = (const unsigned short*)(s + (k >> 5) * 18);
        const float d = mg_half_to_float(b[0]);
        const unsigned short* q = b + 1 + ((k & 15) >> 1);
        const int hi = (k & 16) >> 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = (float)((int)(((unsigned)q[i >> 1] >> (8 * (i & 1) + hi)) & 0xFu) - 8) * d;
    }
};

struct mg_moe_slab_q8_0 {
    static constexpr int ELEMS = 256, BYTES = 272;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const unsigned short* b = (const unsigned short*)(s + (k >> 5) * 34);
        const float d = mg_half_to_float(b[0]);
        const unsigned short* q = b + 1 + ((k & 31) >> 1);
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = (float)(signed char)((unsigned)q[i >> 1] >> (8 * (i & 1))) * d;
    }
};

// Scale and offset of 32-value group g of a Q4_K or Q5_K block (12 bytes of 6-bit pairs behind two halves).
// b: block; g: group 0..7; scale, base: value = scale * code - base.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_moe_k_scales(const unsigned char* b, int g, float& scale, float& base) {
    const unsigned dm = *(const unsigned*)b;
    const unsigned* sc = (const unsigned*)(b + 4);
    const int at = 8 * (g & 3);
    const unsigned a = sc[0] >> at, m = sc[1] >> at, h = sc[2] >> at;
    const unsigned ds = g < 4 ? (a & 63u) : ((h & 15u) | ((a >> 2) & 48u));
    const unsigned ms = g < 4 ? (m & 63u) : (((h >> 4) & 15u) | ((m >> 2) & 48u));
    scale = mg_half_to_float((unsigned short)(dm & 0xFFFFu)) * (float)ds;
    base = mg_half_to_float((unsigned short)(dm >> 16)) * (float)ms;
}

struct mg_moe_slab_q4_K {
    static constexpr int ELEMS = 256, BYTES = 144;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const int g = k >> 5;
        float d, m;
        mg_moe_k_scales(s, g, d, m);
        const unsigned* q = (const unsigned*)(s + 16 + (g >> 1) * 32 + (k & 31));
        const int hi = (g & 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = (float)((q[i >> 2] >> (8 * (i & 3) + hi)) & 0xFu) * d - m;
    }
};

struct mg_moe_slab_q5_K {
    static constexpr int ELEMS = 256, BYTES = 176;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const int g = k >> 5;
        float d, m;
        mg_moe_k_scales(s, g, d, m);
        const unsigned* q = (const unsigned*)(s + 48 + (g >> 1) * 32 + (k & 31));
        const unsigned* h = (const unsigned*)(s + 16 + (k & 31));
        const int hi = (g & 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int at = 8 * (i & 3);
            w[i] = (float)(((q[i >> 2] >> (at + hi)) & 0xFu) | (((h[i >> 2] >> (at + g)) & 1u) << 4)) * d - m;
        }
    }
};

struct mg_moe_slab_q6_K {
    static constexpr int ELEMS = 256, BYTES = 210;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const int n = k >> 7, g = (k >> 5) & 3, l = k & 31;
        const unsigned* q = (const unsigned*)(s + n * 64 + (g & 1) * 32 + l);
        const unsigned* h = (const unsigned*)(s + 128 + n * 32 + l);
        const float d = mg_half_to_float(*(const unsigned short*)(s + 208)) * (float)(signed char)s[192 + (k >> 4)];
        const int hi = (g >> 1) * 4;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int at = 8 * (i & 3);
            w[i] = (float)((int)(((q[i >> 2] >> (at + hi)) & 0xFu) | (((h[i >> 2] >> (at + 2 * g)) & 3u) << 4)) - 32) * d;
        }
    }
};

struct mg_moe_slab_pq2_0 {
    static constexpr int ELEMS = 256, BYTES = 68;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const unsigned short* b = (const unsigned short*)(s + (k >> 7) * 34);
        const float d = mg_half_to_float(b[0]);
        const unsigned q = b[1 + ((k & 127) >> 3)];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = (float)((int)((q >> (2 * i)) & 3u) - 1) * d;
    }
};

struct mg_moe_slab_p5_1 {
    static constexpr int ELEMS = 256, BYTES = 80;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const unsigned* b = (const unsigned*)(s + (k >> 7) * 40);
        const int c = (k >> 5) & 3, i0 = (k & 31) >> 2;
        const float d = mg_half_to_float((unsigned short)(b[9] >> 16));
        const unsigned long long high = (unsigned long long)b[8] | ((unsigned long long)b[9] << 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i & 3, n = i0 + (i >> 2), part = n / 3;
            const unsigned lo = (b[2 * c] >> (8 * j)) & 0xFFu, hi = (b[2 * c + 1] >> (8 * j)) & 0xFFu;
            unsigned t = part == 0 ? (lo & 0xFEu) : part == 1 ? (hi & 0xFEu) : (((lo & 1u) | ((hi & 1u) << 1) | (((unsigned)(high >> (12 * c + 3 * j)) & 7u) << 2)) << 3);
            for (int r = n - 3 * part; r > 0; --r) t = (5u * t) & 0xFFu;
            w[i] = (float)((int)((5u * t) >> 8) - 2) * d;
        }
    }
};

struct mg_moe_slab_fp8b {
    static constexpr int ELEMS = 256, BYTES = 264;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const unsigned* b = (const unsigned*)(s + (k >> 7) * 132);
        const float d = *(const float*)b * 256.0f;
        const unsigned* q = b + 1 + ((k & 127) >> 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned v = q[i >> 2] >> (8 * (i & 3));
            w[i] = mg_half_to_float((unsigned short)(((v & 0x7Fu) << 7) | ((v & 0x80u) << 8))) * d;
        }
    }
};

struct mg_moe_slab_mxfp4 {
    static constexpr int ELEMS = 256, BYTES = 136;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
        const unsigned char* b = s + (k >> 5) * 17;
        const float d = mg_moe_mx_scale(b[0]);
        unsigned q[2];
        mg_moe_load8(b + 1 + (k & 15), q[0], q[1]);
        const int hi = (k & 16) >> 2;
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = mg_moe_mx_value(q[i >> 2] >> (8 * (i & 3) + hi)) * d;
    }
};

struct mg_moe_slab_f16 {
    static constexpr int ELEMS = 128, BYTES = 256;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = mg_half_to_float(((const unsigned short*)s)[k + i]);
    }
};

struct mg_moe_slab_bf16 {
    static constexpr int ELEMS = 128, BYTES = 256;
    __device__ __forceinline__ static void read8(const unsigned char* s, int k, float* w) {
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = __uint_as_float((unsigned)((const unsigned short*)s)[k + i] << 16);
    }
};

// 16 bytes of a weight row whose format only promises 2-byte alignment.
struct mg_moe_bytes16 { unsigned short v[8]; };

// Piece i (16 bytes) of the BYTES bytes at p; the bytes behind the end of the slab are zero and not read.
// Per-thread helper, no launch geometry.
template <int BYTES>
__device__ __forceinline__ uint4 mg_moe_piece(const unsigned char* p, int i) {
    if (BYTES % 16 == 0) return ((const uint4*)p)[i];
    if (i < BYTES / 16) {
        const mg_moe_bytes16 b = ((const mg_moe_bytes16*)p)[i];
        return make_uint4(b.v[0] | (unsigned)b.v[1] << 16, b.v[2] | (unsigned)b.v[3] << 16, b.v[4] | (unsigned)b.v[5] << 16, b.v[6] | (unsigned)b.v[7] << 16);
    }
    unsigned v[4] = {0u, 0u, 0u, 0u};
    const unsigned short* tail = (const unsigned short*)(p + 16 * i);
#pragma unroll
    for (int j = 0; j < (BYTES % 16) / 2; ++j) v[j >> 1] |= (unsigned)tail[j] << (16 * (j & 1));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

// Piece i (16 bytes) of slab `slab` of a weight row of rowBytes bytes that ends within a slab (whole = false); the bytes behind the row are zero and not read.
// ODD: rows of the format may have an odd number of bytes, so the pieces of a row lie at any address.
// Per-thread helper, no launch geometry.
template <int BYTES, bool ODD>
__device__ __forceinline__ uint4 mg_moe_row_piece(const unsigned char* row, int slab, int i, int rowBytes, bool whole) {
    const unsigned char* p = row + (size_t)slab * BYTES;
    if (whole) return mg_moe_piece<BYTES>(p, i);
    const int left = rowBytes - slab * BYTES - 16 * i;
    if (ODD) {
        unsigned b[4] = {0u, 0u, 0u, 0u};
        for (int j = 0; j < min(left, 16); ++j) b[j >> 2] |= (unsigned)p[16 * i + j] << (8 * (j & 3));
        return make_uint4(b[0], b[1], b[2], b[3]);
    }
    if (left >= 16) {
        const mg_moe_bytes16 b = ((const mg_moe_bytes16*)p)[i];
        return make_uint4(b.v[0] | (unsigned)b.v[1] << 16, b.v[2] | (unsigned)b.v[3] << 16, b.v[4] | (unsigned)b.v[5] << 16, b.v[6] | (unsigned)b.v[7] << 16);
    }
    unsigned v[4] = {0u, 0u, 0u, 0u};
    const unsigned short* tail = (const unsigned short*)(p + 16 * i);
    for (int j = 0; j < left / 2; ++j) v[j >> 1] |= (unsigned)tail[j] << (16 * (j & 1));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

#ifdef MG_WMMA_ENABLED
#define MG_MOE_TILE_PAIRS 128
#define MG_MOE_TILE_LD 24      // bf16 row stride of a per-warp 16x16 operand tile (multiple of 8)
typedef wm::fragment<wm::matrix_a, 16, 16, 16, __nv_bfloat16, wm::row_major> mg_fragAb;
typedef wm::fragment<wm::matrix_b, 16, 16, 16, __nv_bfloat16, wm::col_major> mg_fragBb;
typedef wm::fragment<wm::accumulator, 16, 16, 16, float> mg_fragCf;

// Fills the A operand (16 rows x 16 k) from this lane's 8 activations at p.
// a: fragment write; p: source pointer; lane: lane 0..31; tile: per-warp bf16 shared tile.
// Per-warp helper, no launch geometry.
__device__ __forceinline__ void mg_moe_load_a(mg_fragAb& a, const float* p, int lane, __nv_bfloat16* tile) {
    __nv_bfloat16* dst = tile + (lane & 15) * MG_MOE_TILE_LD + (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = __float2bfloat16(p[i]);
    __syncwarp();
    wm::load_matrix_sync(a, tile, MG_MOE_TILE_LD);
    __syncwarp();
}

// Fills the B operand (16 k x 16 n) with weights k..k+7 of this lane's row of the slabs staged at rows.
// b: fragment write; rows: staged rows, stride bytes apart; k: first value; lane: lane 0..31; tile: per-warp bf16 shared tile.
// Per-warp helper, no launch geometry.
template <typename S>
__device__ __forceinline__ void mg_moe_load_b(mg_fragBb& b, const unsigned char* rows, int stride, int k, int lane, __nv_bfloat16* tile) {
    float w[8];
    S::read8(rows + (lane & 15) * stride, k, w);
    __nv_bfloat16* dst = tile + (lane & 15) * MG_MOE_TILE_LD + (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = __float2bfloat16(w[i]);
    __syncwarp();
    wm::load_matrix_sync(b, tile, MG_MOE_TILE_LD);
    __syncwarp();
}

// Prefill expert GEMM: one block = one active expert x 64 weight rows x up to 128 of its pairs, so the expert's weights stream from their home exactly once per block. The activation tile is read straight into the A fragments; both operands pass through a bf16 tile per warp. Activations and weights are multiplied as bf16 (it keeps the range of fp32; fp16 overflows on real expert activations) and accumulated in fp32; GATE_UP fuses mg_moe_gate_act.
// S: slab trait of the weight format. x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] u64 device addresses of expert units (gate | up | down matrices back to back, gate and up of matBytes each; UP: up | down); counts: [EXPERTS] i32 pairs per expert; pairs: [EXPERTS, nTok] i32 pair ids per expert; active: [EXPERTS] i32 active expert list; nActive: [1] i32 active expert count; out: f32 [nTok*topK, outDim] write; nTok: token count; inDim: input width, whole blocks of the format; outDim: output width; topK: experts per token; matBytes: bytes of one gate or up matrix; beta, linBeta: as mg_moe_chunk_op.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 128), maxActive), 256 threads; sm_80+ only.
template <typename S, mg_moe_kind KIND>
__device__ __forceinline__ void mg_moe_tile_op(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK, unsigned matBytes, float beta, float linBeta
) {
    constexpr bool GATEUP = KIND == MG_MOE_GATE_UP;
    constexpr int PIECES = (S::BYTES + 15) / 16;  // 16-byte pieces of a staged row
    constexpr int STRIDE = (PIECES | 1) * 16;     // bytes between staged rows, an odd number of pieces against bank conflicts
    const int ae = (int)blockIdx.z;
    if (ae >= *nActive) return;
    const int e = active[ae];
    const int n = counts[e];
    const int m0 = (int)blockIdx.y * MG_MOE_TILE_PAIRS;
    if (m0 >= n) return;
    const int n0 = (int)blockIdx.x * 64;
    __shared__ __align__(32) uint4 rawG[64 * STRIDE / 16];
    __shared__ __align__(32) uint4 rawU[GATEUP ? 64 * STRIDE / 16 : 1];
    __shared__ __align__(32) __nv_bfloat16 sTile[8 * 2 * 16 * MG_MOE_TILE_LD];
    const unsigned lid = threadIdx.x;
    const int lane = (int)(lid & 31u);
    const int wave = (int)(lid >> 5);
    const unsigned char* unit = (const unsigned char*)table[e];
    const unsigned char* wg = KIND != MG_MOE_DOWN ? unit : (unit + 2ull * matBytes);
    const unsigned char* wu = GATEUP ? (unit + matBytes) : nullptr;
    const int nSlabs = ((int)inDim + S::ELEMS - 1) / S::ELEMS;
    const size_t rowStride = (size_t)inDim * S::BYTES / S::ELEMS;
    const bool whole = (int)inDim % S::ELEMS == 0;  // the last slab of a row may be shorter
    const int* myPairs = pairs + (size_t)e * nTok;
    __nv_bfloat16* tileA = sTile + wave * 2 * 16 * MG_MOE_TILE_LD;
    __nv_bfloat16* tileB = tileA + 16 * MG_MOE_TILE_LD;

    // this lane's A-fragment row (rows past the expert's pair count reuse its last pair: finite data, never stored)
    const int rA = m0 + wave * 16 + (lane & 15);
    const int pA = myPairs[rA < n ? rA : n - 1];
    const float* xr = x + (KIND != MG_MOE_DOWN ? (size_t)(pA / (int)topK) : (size_t)pA) * (size_t)inDim;

    mg_fragCf accG[4], accU[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        wm::fill_fragment(accG[i], 0.0f);
        wm::fill_fragment(accU[i], 0.0f);
    }
    for (int slab = 0; slab < nSlabs; slab++) {
        __syncthreads();
        for (int c = (int)lid; c < 64 * PIECES; c += 256) {
            const int row = c / PIECES, w = c - row * PIECES;
            uint4 vg = make_uint4(0u, 0u, 0u, 0u), vu = vg;
            if (n0 + row < (int)outDim) {
                const size_t off = (size_t)(n0 + row) * rowStride;
                vg = mg_moe_row_piece<S::BYTES, S::BYTES * 32 / S::ELEMS % 2 != 0>(wg + off, slab, w, (int)rowStride, whole);
                if (GATEUP) vu = mg_moe_row_piece<S::BYTES, S::BYTES * 32 / S::ELEMS % 2 != 0>(wu + off, slab, w, (int)rowStride, whole);
            }
            rawG[row * (STRIDE / 16) + w] = vg;
            if (GATEUP) rawU[row * (STRIDE / 16) + w] = vu;
        }
        __syncthreads();
#pragma unroll 1
        for (int k0 = 0; k0 < S::ELEMS && slab * S::ELEMS + k0 < (int)inDim; k0 += 16) {
            const int k = k0 + (lane >> 4) * 8;
            mg_fragAb a;
            mg_moe_load_a(a, xr + (size_t)slab * S::ELEMS + (size_t)k, lane, tileA);
#pragma unroll
            for (int nf = 0; nf < 4; nf++) {
                mg_fragBb b;
                mg_moe_load_b<S>(b, (const unsigned char*)rawG + nf * 16 * STRIDE, STRIDE, k, lane, tileB);
                wm::mma_sync(accG[nf], a, b, accG[nf]);
                if (GATEUP) {
                    mg_moe_load_b<S>(b, (const unsigned char*)rawU + nf * 16 * STRIDE, STRIDE, k, lane, tileB);
                    wm::mma_sync(accU[nf], a, b, accU[nf]);
                }
            }
        }
    }
    // Epilogue: the operand tiles are free and hold one 16x16 fp32 result per warp.
    float* stg = (float*)tileA + (lane >> 4) * 8 * 16 + (lane & 15);
#pragma unroll
    for (int nf = 0; nf < 4; nf++) {
        float g[8];
        __syncwarp();
        wm::store_matrix_sync((float*)tileA, accG[nf], 16, wm::mem_row_major);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 8; i++) g[i] = stg[16 * i];
        if (GATEUP) {
            __syncwarp();
            wm::store_matrix_sync((float*)tileA, accU[nf], 16, wm::mem_row_major);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 8; i++) g[i] = mg_moe_gate_act(g[i], stg[16 * i], beta, linBeta);
        }
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (KIND == MG_MOE_UP) g[i] = mg_moe_act_up(g[i], beta);
        const int col = n0 + nf * 16 + (lane & 15);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int r = m0 + wave * 16 + (lane >> 4) * 8 + i;
            if (r < n && col < (int)outDim) out[(size_t)myPairs[r] * (size_t)outDim + (size_t)col] = g[i];
        }
    }
}
#endif

// Runs its argument where the matrix units exist; elsewhere the wmma kernels are empty (the driver does not report MoEWMMA there).
#ifdef MG_WMMA_ENABLED
#define MG_MOE_WMMA_RUN(...) __VA_ARGS__;
#else
#define MG_MOE_WMMA_RUN(...)
#endif

// Buffers and scalars every ICB expert kernel starts with. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
#define MG_MOE_ICB_ARGS                                                                                      \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,        \
    const unsigned* pTopK, const unsigned* pMat

// Instantiates the ICB expert kernels of weight format FMT (GEMV traits TRAITS, slab trait SLAB): moe_gate_up_<FMT> (SwiGLU), moe_gate_up_situ_<FMT> (SiTU), moe_up_<FMT> (experts without a gate) and moe_down_<FMT>, and their prefill forms moe_*_wmma_<FMT>, see mg_moe_expert_entry and mg_moe_tile_op.
// Arguments of each kernel: x, table, counts, pairs, active, nActive, out: as mg_moe_expert_entry; pNTok, pIn, pOut, pTopK, pMat: nTok, inDim, outDim, topK, matBytes (up: not read); situ: pBeta, pLinBeta, as mg_moe_gate_act; up: pBound, as mg_moe_act_up.
// Launch: 2D, (ceil(outDim / 4), maxActive), 64 threads; wmma: 3D, (ceil(outDim / 64), ceil(maxPairs / 128), maxActive), 256 threads.
#define MG_MOE_DEFINE_EXPERT_KERNELS(FMT, TRAITS, SLAB)                                                        \
extern "C" __global__ void moe_gate_up_##FMT##_icb_kernel(MG_MOE_ICB_ARGS) {                                   \
    mg_moe_expert_entry<TRAITS, 2, MG_MOE_GATE_UP>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f); \
}                                                                                                              \
extern "C" __global__ void moe_gate_up_situ_##FMT##_icb_kernel(MG_MOE_ICB_ARGS, const float* pBeta, const float* pLinBeta) { \
    mg_moe_expert_entry<TRAITS, 2, MG_MOE_GATE_UP>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, *pBeta, *pLinBeta); \
}                                                                                                              \
extern "C" __global__ void moe_up_##FMT##_icb_kernel(MG_MOE_ICB_ARGS, const float* pBound) {                   \
    mg_moe_expert_entry<TRAITS, 2, MG_MOE_UP>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, *pBound, 0.0f); \
}                                                                                                              \
extern "C" __global__ void moe_down_##FMT##_icb_kernel(MG_MOE_ICB_ARGS) {                                      \
    mg_moe_expert_entry<TRAITS, 2, MG_MOE_DOWN>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f); \
}                                                                                                              \
extern "C" __global__ void moe_gate_up_wmma_##FMT##_icb_kernel(MG_MOE_ICB_ARGS) {                              \
    MG_MOE_WMMA_RUN(mg_moe_tile_op<SLAB, MG_MOE_GATE_UP>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f)) \
}                                                                                                              \
extern "C" __global__ void moe_gate_up_situ_wmma_##FMT##_icb_kernel(MG_MOE_ICB_ARGS, const float* pBeta, const float* pLinBeta) { \
    MG_MOE_WMMA_RUN(mg_moe_tile_op<SLAB, MG_MOE_GATE_UP>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, *pBeta, *pLinBeta)) \
}                                                                                                              \
extern "C" __global__ void moe_up_wmma_##FMT##_icb_kernel(MG_MOE_ICB_ARGS, const float* pBound) {              \
    MG_MOE_WMMA_RUN(mg_moe_tile_op<SLAB, MG_MOE_UP>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, *pBound, 0.0f)) \
}                                                                                                              \
extern "C" __global__ void moe_down_wmma_##FMT##_icb_kernel(MG_MOE_ICB_ARGS) {                                 \
    MG_MOE_WMMA_RUN(mg_moe_tile_op<SLAB, MG_MOE_DOWN>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f)) \
}

MG_MOE_DEFINE_EXPERT_KERNELS(q4_0, mg_gemv_q4_0, mg_moe_slab_q4_0)
MG_MOE_DEFINE_EXPERT_KERNELS(q4_1, mg_gemv_q4_1, mg_moe_slab_q4_1)
MG_MOE_DEFINE_EXPERT_KERNELS(q8_0, mg_gemv_q8_0, mg_moe_slab_q8_0)
MG_MOE_DEFINE_EXPERT_KERNELS(q4_K, mg_gemv_q4_K, mg_moe_slab_q4_K)
MG_MOE_DEFINE_EXPERT_KERNELS(q5_K, mg_gemv_q5_K, mg_moe_slab_q5_K)
MG_MOE_DEFINE_EXPERT_KERNELS(q6_K, mg_gemv_q6_K, mg_moe_slab_q6_K)
MG_MOE_DEFINE_EXPERT_KERNELS(pq2_0, mg_gemv_pq2_0, mg_moe_slab_pq2_0)
MG_MOE_DEFINE_EXPERT_KERNELS(plain_p5_1, mg_gemv_p5_1, mg_moe_slab_p5_1)
MG_MOE_DEFINE_EXPERT_KERNELS(fp8b, mg_gemv_fp8b, mg_moe_slab_fp8b)
MG_MOE_DEFINE_EXPERT_KERNELS(mxfp4, mg_gemv_mxfp4, mg_moe_slab_mxfp4)
MG_MOE_DEFINE_EXPERT_KERNELS(f16, mg_gemv_f16<false>, mg_moe_slab_f16)
MG_MOE_DEFINE_EXPERT_KERNELS(bf16, mg_gemv_f16<true>, mg_moe_slab_bf16)

// Combines expert outputs: out[t,h] = hidden[t,h] + (hasShared ? shared[t,h] : 0) + sum_k wts[t*topK+k] * y[(t*topK+k)*H + h].
// y: [nTok*topK, H] f32 read; wts: [nTok*topK] f32 read; shared: [nTok, H] f32 read (used when hasShared); hidden: [nTok, H] f32 read; out: [nTok, H] f32 write; nTok: token count; H: hidden width; topK: experts per token; hasShared: nonzero adds the shared-expert output.
// Launch: 2D, (ceil(H / blockDim.x), nTok), one thread per output element.
__device__ __forceinline__ void mg_moe_combine_op(
    const float* y, const float* wts, const float* shared, const float* hidden, float* out,
    unsigned nTok, unsigned H, unsigned topK, unsigned hasShared
) {
    const unsigned t = blockIdx.y;
    const unsigned h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nTok || h >= H) return;
    float acc = hidden[(size_t)t * H + h];
    if (hasShared) acc += shared[(size_t)t * H + h];
    for (unsigned k = 0; k < topK; ++k) {
        acc += wts[t * topK + k] * y[(size_t)(t * topK + k) * H + h];
    }
    out[(size_t)t * H + h] = acc;
}

// Expert-output combine (eager launch); see mg_moe_combine_op.
// y: [nTok*topK, H] f32 read; wts: [nTok*topK] f32 read; shared: [nTok, H] f32 read; hidden: [nTok, H] f32 read; out: [nTok, H] f32 write; nTok: token count; H: hidden width; topK: experts per token; hasShared: nonzero adds shared.
// Launch: 2D, (ceil(H / blockDim.x), nTok), one thread per output element.
extern "C" __global__ void moe_combine_kernel(
    const float* y, const float* wts, const float* shared, const float* hidden, float* out,
    unsigned nTok, unsigned H, unsigned topK, unsigned hasShared
) {
    mg_moe_combine_op(y, wts, shared, hidden, out, nTok, H, topK, hasShared);
}

// ICB twin of moe_combine_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// y, wts, shared, hidden, out: as the eager kernel; pNTok, pH, pTopK, pHasShared: nTok, H, topK, hasShared.
// Launch: as moe_combine_kernel.
extern "C" __global__ void moe_combine_icb_kernel(
    const float* y, const float* wts, const float* shared, const float* hidden, float* out,
    const unsigned* pNTok, const unsigned* pH, const unsigned* pTopK, const unsigned* pHasShared
) {
    mg_moe_combine_op(y, wts, shared, hidden, out, *pNTok, *pH, *pTopK, *pHasShared);
}

#endif // MOE_CU
