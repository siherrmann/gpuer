#ifndef MOE_CU
#define MOE_CU

#include "common.cu"
#include "kquant.cu"
#include "matmul.cu"

// MoE limits: MAX_EXPERTS experts per layer, ROUTE_THREADS router block size, GROUP lane-group width of the router and GEMV reductions.
#define MG_MOE_MAX_EXPERTS 256
#define MG_MOE_ROUTE_THREADS 256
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
// logits: [nTok, nExperts] f32 read; ids: [nTok*topK] i32 write (expert per pair); wts: [nTok*topK] f32 write (weight per pair); counts: [256] i32 write (pairs per expert); pairs: [256, nTok] i32 write (pair ids per expert); active: [256] i32 write (experts with pairs, ascending); nActiveOut: [1] i32 write (active expert count); usage: [256] u32 incremented per selected expert or null; nTok: token count; nExperts: <= 256; topK: <= 16; flags: bit0 sigmoid scores (else softmax), bit1 renormalise the selected scores to sum 1; scale: final weight multiplier.
// Launch: one block of 256 threads; 32-lane groups walk the tokens. Selection runs on raw logits (sigmoid saturates in fp32).
__device__ __forceinline__ void mg_moe_route_op(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActiveOut,
    unsigned* usage, const float* bias, unsigned nTok, unsigned nExperts, unsigned topK, unsigned flags, float scale
) {
    __shared__ int sCnt[MG_MOE_MAX_EXPERTS];
    __shared__ int sScan[MG_MOE_MAX_EXPERTS];
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid % MG_MOE_GROUP;
    const unsigned grp = tid / MG_MOE_GROUP;
    const unsigned nGrp = blockDim.x / MG_MOE_GROUP;
    if (tid < MG_MOE_MAX_EXPERTS) sCnt[tid] = 0;
    __syncthreads();

    for (unsigned t = grp; t < nTok; t += nGrp) {
        float sc[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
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
            for (int j = 0; j < 8; ++j) sum += expf(sc[j] - mx);
            for (int off = MG_MOE_GROUP / 2; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, MG_MOE_GROUP);
        }
        float selV[16];
        int selE[16];
        float total = 0.0f;
        for (unsigned k = 0; k < topK; ++k) {
            float bv = sc[0];
            int be = (int)lane;
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (sc[j] > bv) { bv = sc[j]; be = (int)(lane + MG_MOE_GROUP * (unsigned)j); }
            }
            for (int off = MG_MOE_GROUP / 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off, MG_MOE_GROUP);
                int oe = __shfl_xor_sync(0xffffffffu, be, off, MG_MOE_GROUP);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            const float raw = bias ? logits[(size_t)t * nExperts + (unsigned)be] : bv;
            const float score = (flags & 1u) ? 1.0f / (1.0f + expf(-raw)) : expf(bv - mx) / sum;
            selV[k] = score;
            selE[k] = be;
            total += score;
            if ((unsigned)be % MG_MOE_GROUP == lane) {
                // knock the winner out of its owner lane's candidates
#pragma unroll
                for (int j = 0; j < 8; ++j) if ((int)(lane + MG_MOE_GROUP * (unsigned)j) == be) sc[j] = -INFINITY;
            }
        }
        const float norm = (flags & 2u) ? (1.0f / total) : 1.0f;
        if (lane == 0) {
            for (unsigned k = 0; k < topK; ++k) {
                const int e = selE[k];
                const int pos = atomicAdd(&sCnt[e], 1);
                const int pair = (int)(t * topK + k);
                pairs[(size_t)e * nTok + pos] = pair;
                ids[pair] = e;
                wts[pair] = selV[k] * norm * scale;
                if (usage) atomicAdd(&usage[e], 1u);
            }
        }
    }
    __syncthreads();

    int c = 0;
    if (tid < MG_MOE_MAX_EXPERTS) {
        c = sCnt[tid];
        counts[tid] = c;
        sScan[tid] = c > 0 ? 1 : 0;
    }
    __syncthreads();
    // inclusive scan over the 256 "active" flags (Hillis-Steele), then compact
    for (int off = 1; off < MG_MOE_MAX_EXPERTS; off <<= 1) {
        int v = 0;
        if (tid < MG_MOE_MAX_EXPERTS && (int)tid >= off) v = sScan[tid - off];
        __syncthreads();
        if (tid < MG_MOE_MAX_EXPERTS) sScan[tid] += v;
        __syncthreads();
    }
    if (tid < MG_MOE_MAX_EXPERTS) {
        if (c > 0) active[sScan[tid] - 1] = (int)tid;
        if (tid == MG_MOE_MAX_EXPERTS - 1) *nActiveOut = sScan[tid];
    }
}

// MoE router (eager launch); see mg_moe_route_op.
// logits: [nTok, nExperts] f32 read; ids: [nTok*topK] i32 write (expert per pair); wts: [nTok*topK] f32 write (weight per pair); counts: [256] i32 write (pairs per expert); pairs: [256, nTok] i32 write (pair ids per expert); active: [256] i32 write (experts with pairs, ascending); nActive: [1] i32 write (active expert count); usage: [256] u32 incremented per selected expert or null; nTok: token count; nExperts: <= 256; topK: <= 16; flags: bit0 sigmoid scores (else softmax), bit1 renormalise the selected scores to sum 1; scale: final weight multiplier.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage,
    unsigned nTok, unsigned nExperts, unsigned topK, unsigned flags, float scale
) {
    mg_moe_route_op(logits, ids, wts, counts, pairs, active, nActive, usage, nullptr, nTok, nExperts, topK, flags, scale);
}

// ICB twin of moe_route_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// logits, ids, wts, counts, pairs, active, nActive, usage: as moe_route_kernel; pNTok, pNExperts, pTopK, pFlags, pScale: nTok, nExperts, topK, flags, scale.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_icb_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage,
    const unsigned* pNTok, const unsigned* pNExperts, const unsigned* pTopK, const unsigned* pFlags, const float* pScale
) {
    mg_moe_route_op(logits, ids, wts, counts, pairs, active, nActive, usage, nullptr, *pNTok, *pNExperts, *pTopK, *pFlags, *pScale);
}

// MoE router selecting by sigmoid(logit) + bias[e] (Inkling 2 score correction, eager launch); the pair weights stay the unbiased sigmoid scores. See mg_moe_route_op.
// logits, ids, wts, counts, pairs, active, nActive, usage: as moe_route_kernel; bias: [nExperts] f32 read; nTok, nExperts, topK, flags (bit0 must be set), scale: as moe_route_kernel.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_bias_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage, const float* bias,
    unsigned nTok, unsigned nExperts, unsigned topK, unsigned flags, float scale
) {
    mg_moe_route_op(logits, ids, wts, counts, pairs, active, nActive, usage, bias, nTok, nExperts, topK, flags, scale);
}

// ICB twin of moe_route_bias_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// logits, ids, wts, counts, pairs, active, nActive, usage, bias: as moe_route_bias_kernel; pNTok, pNExperts, pTopK, pFlags, pScale: nTok, nExperts, topK, flags, scale.
// Launch: one block of 256 threads.
extern "C" __global__ void moe_route_bias_icb_kernel(
    const float* logits, int* ids, float* wts, int* counts, int* pairs, int* active, int* nActive, unsigned* usage, const float* bias,
    const unsigned* pNTok, const unsigned* pNExperts, const unsigned* pTopK, const unsigned* pFlags, const float* pScale
) {
    mg_moe_route_op(logits, ids, wts, counts, pairs, active, nActive, usage, bias, *pNTok, *pNExperts, *pTopK, *pFlags, *pScale);
}

// Tokens covered per router-logits block.
#define MG_MOE_RL_TOK 16
// Exact fp32 router logits out[t,e] = sum_k w[e,k] * x[t,k] (the tiled GEMM multiplies in fp16 and flips near-tied experts between prefill and decode). Each 32-lane group handles one expert for 16 tokens, reusing every weight float4 for all 16.
// x: [nTok, K] f32 read; w: [nExperts, K] f32 read; out: [nTok, nExperts] f32 write; nTok: token count; K: hidden width; nExperts: expert count.
// Launch: 2D, (ceil(nExperts / (blockDim.x / 32)), ceil(nTok / 16)), one expert per 32-lane group of the block.
__device__ __forceinline__ void mg_moe_router_logits_op(
    const float* x, const float* w, float* out, unsigned nTok, unsigned K, unsigned nExperts
) {
    const unsigned lane = threadIdx.x % MG_MOE_GROUP;
    const unsigned e = blockIdx.x * (blockDim.x / MG_MOE_GROUP) + threadIdx.x / MG_MOE_GROUP;
    const unsigned t0 = blockIdx.y * MG_MOE_RL_TOK;
    if (e >= nExperts) return;
    float acc[MG_MOE_RL_TOK];
#pragma unroll
    for (int i = 0; i < MG_MOE_RL_TOK; ++i) acc[i] = 0.0f;
    const float* wr = w + (size_t)e * K;
    for (unsigned k = lane * 4u; k < K; k += MG_MOE_GROUP * 4u) {
        const float4 wv = *(const float4*)(wr + k);
#pragma unroll
        for (int i = 0; i < MG_MOE_RL_TOK; ++i) {
            const unsigned t = t0 + (unsigned)i;
            if (t < nTok) {
                const float4 xv = *(const float4*)(x + (size_t)t * K + k);
                acc[i] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MG_MOE_RL_TOK; ++i) {
        float v = acc[i];
        for (int off = MG_MOE_GROUP / 2; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, MG_MOE_GROUP);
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

// Expert GEMV for up to MROWS pairs of one expert: NR output rows per 32-lane group, each weight block decoded once and applied to all MROWS pair columns; GATEUP fuses gate and up with SwiGLU (up * silu(gate)).
// x: f32 activations; w0: gate (or down) matrix bytes; w1: up matrix bytes (GATEUP only); out: [nTok*topK, outDim] f32 write; myPairs: pair ids of this expert; nPairs: pairs of this expert; c0: first pair of this chunk; inDim, outDim, topK: shapes; firstRow: first output row; lane: lane 0..31.
// Launch: called by one 32-lane group; Q supplies the quant block traits (ELEMS, BYTES, LANES, Frag, Stage).
template <typename Q, int NR, int MROWS, bool GATEUP>
__device__ __forceinline__ void mg_moe_chunk_op(
    const float* x, const unsigned char* w0, const unsigned char* w1, float* out,
    const int* myPairs, int nPairs, int c0, int inDim, int outDim, int topK, int firstRow, unsigned lane, float beta, float linBeta
) {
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
    int pairOf[MROWS];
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
        pairOf[m] = pair;
        // gate/up read the token's hidden row; down reads the pair's own activation row
        xRow[m] = GATEUP ? (size_t)(pair / topK) * (size_t)inDim : (size_t)pair * (size_t)inDim;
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

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int row = firstRow + r;
#pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            float a = mg_kq_sum32(acc0[r][m]);
            float b = GATEUP ? mg_kq_sum32(acc1[r][m]) : 0.0f;
            if (lane == 0u && row < outDim && c0 + m < nPairs) {
                out[(size_t)pairOf[m] * (size_t)outDim + row] = GATEUP ? mg_moe_gate_act(a, b, beta, linBeta) : a;
            }
        }
    }
}

// Shared body of the moe_gate_up / moe_down kernels: block (x, y) handles the y-th active expert and two 32-lane groups of NR rows each, looping over the expert's pairs in chunks of up to 16.
// x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] u64 device addresses of expert units (gate | up | down matrices back to back, matBytes each); counts: [256] i32 pairs per expert; pairs: [256, nTok] i32 pair ids per expert; active: [256] i32 active expert list; nActive: [1] i32 active expert count; out: f32 [nTok*topK, outDim] write; nTok: token count; inDim: input width; outDim: output width; topK: experts per token; matBytes: bytes of one expert matrix.
// Launch: 2D, (ceil(outDim / (2*NR)), maxActive), 64 threads; blocks past nActive exit.
template <typename Q, int NR, bool GATEUP>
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
    const unsigned char* w0 = GATEUP ? unit : (unit + 2ull * matBytes);
    const unsigned char* w1 = GATEUP ? (unit + matBytes) : nullptr;
    const int* myPairs = pairs + (size_t)e * nTok;
    for (int c0 = 0; c0 < n; c0 += MG_MOE_CHUNK) {
        const int cnt = min(MG_MOE_CHUNK, n - c0);
        if (cnt <= 1)      mg_moe_chunk_op<Q, NR, 1, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 2) mg_moe_chunk_op<Q, NR, 2, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 4) mg_moe_chunk_op<Q, NR, 4, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 8) mg_moe_chunk_op<Q, NR, 8, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else               mg_moe_chunk_op<Q, NR, 16, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
    }
}

// Instantiates moe_gate_up_<FMT>_kernel, moe_down_<FMT>_kernel and moe_gate_up_situ_<FMT>_kernel (SiTU activation, beta and linBeta after matBytes) plus their _icb_kernel twins for quant traits TRAITS with NR rows per group. Gate/up: x [nTok, inDim=hidden] -> out [nTok*topK, outDim=interm]; down: x = that activation -> out y [nTok*topK, outDim=hidden].
// Arguments of each kernel: x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] u64 device addresses of expert units (gate | up | down matrices back to back, matBytes each); counts: [256] i32 pairs per expert; pairs: [256, nTok] i32 pair ids per expert; active: [256] i32 active expert list; nActive: [1] i32 active expert count; out: f32 [nTok*topK, outDim] write; nTok: token count; inDim: input width; outDim: output width; topK: experts per token; matBytes: bytes of one expert matrix.
// Launch: 2D, (ceil(outDim / (2*NR)), maxActive), 64 threads.
#define MG_MOE_DEFINE_EXPERT_KERNELS(FMT, TRAITS, NR)                                                         \
extern "C" __global__ void moe_gate_up_##FMT##_kernel(                                                      \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK,           \
    unsigned matBytes) {                                                                                     \
    mg_moe_expert_entry<TRAITS, NR, true>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes, 0.0f, 0.0f); \
}                                                                                                            \
extern "C" __global__ void moe_gate_up_##FMT##_icb_kernel(                                                  \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,       \
    const unsigned* pTopK, const unsigned* pMat) {                                                           \
    mg_moe_expert_entry<TRAITS, NR, true>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f); \
}                                                                                                            \
extern "C" __global__ void moe_down_##FMT##_kernel(                                                         \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK,           \
    unsigned matBytes) {                                                                                     \
    mg_moe_expert_entry<TRAITS, NR, false>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes, 0.0f, 0.0f); \
}                                                                                                            \
extern "C" __global__ void moe_down_##FMT##_icb_kernel(                                                     \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,       \
    const unsigned* pTopK, const unsigned* pMat) {                                                           \
    mg_moe_expert_entry<TRAITS, NR, false>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f); \
}                                                                                                            \
extern "C" __global__ void moe_gate_up_situ_##FMT##_kernel(                                                 \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK,           \
    unsigned matBytes, float beta, float linBeta) {                                                          \
    mg_moe_expert_entry<TRAITS, NR, true>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes, beta, linBeta); \
}                                                                                                            \
extern "C" __global__ void moe_gate_up_situ_##FMT##_icb_kernel(                                             \
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active, \
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,       \
    const unsigned* pTopK, const unsigned* pMat, const float* pBeta, const float* pLinBeta) {                \
    mg_moe_expert_entry<TRAITS, NR, true>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, *pBeta, *pLinBeta); \
}

MG_MOE_DEFINE_EXPERT_KERNELS(q4_1, mg_gemv_q4_1, 2)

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

// Digit n (0 most significant) of a byte holding trits as ceil(256 q / 3^m).
// b: the byte; n: digit index 0..4.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_trit_digit(unsigned b, int n) {
    const unsigned pw[5] = {1u, 3u, 9u, 27u, 81u};
    return (int)((((b * pw[n]) & 0xFFu) * 3u) >> 8);
}

// T3_2 GEMV traits for mg_moe_chunk_op: a 512-weight block of four 128-weight sub-blocks; lane il decodes chunk il % 4 of
// sub-block il / 4 (32 weights).
// Per-thread helpers, no launch geometry.
struct mg_gemv_t3_2 {
    static constexpr int ELEMS = 512;
    static constexpr int BYTES = 108;
    static constexpr int LANES = 16;
    struct Stage { float y[32]; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float* yb = xb + 128u * (il / 4u) + 32u * (il % 4u);
#pragma unroll
        for (int r = 0; r < 32; ++r) s.y[r] = yb[r];
    }
    struct Frag { float d; unsigned w[4]; unsigned x0, x1, sh; int p; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        const unsigned s = il / 4u, c = il % 4u;
        const unsigned char* qs = blk + 12u + 24u * s;
        Frag f;
        f.d = mg_t3_2_grid[blk[s]];
#pragma unroll
        for (int l = 0; l < 4; ++l) f.w[l] = qs[4u * c + (unsigned)l];
        f.x0 = qs[16u + 2u * c];
        f.x1 = qs[17u + 2u * c];
        f.sh = blk[4u + 2u * s + (c >> 1)];
        f.p = 2 * (int)(c & 1u);
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < 5; ++i) {
#pragma unroll
            for (int l = 0; l < 4; ++l) a += (float)(mg_trit_digit(f.w[l], i) - 1) * s.y[4 * i + l];
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            a += (float)(mg_trit_digit(f.x0, l) - 1) * s.y[20 + l];
            a += (float)(mg_trit_digit(f.x1, l) - 1) * s.y[24 + l];
        }
        a += (float)(mg_trit_digit(f.x0, 4) - 1) * s.y[28];
        a += (float)(mg_trit_digit(f.x1, 4) - 1) * s.y[29];
        a += (float)(mg_trit_digit(f.sh, f.p) - 1) * s.y[30];
        a += (float)(mg_trit_digit(f.sh, f.p + 1) - 1) * s.y[31];
        return f.d * a;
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
    const unsigned char* w0 = GATEUP ? (unit + 16) : (unit + hdr[3]);
    const unsigned char* w1 = GATEUP ? (unit + hdr[2]) : nullptr;
    const int* myPairs = pairs + (size_t)e * nTok;
    for (int c0 = 0; c0 < n; c0 += MG_MOE_CHUNK) {
        const int cnt = min(MG_MOE_CHUNK, n - c0);
        if (cnt <= 1)      mg_moe_chunk_op<Q, NR, 1, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
        else if (cnt <= 4) mg_moe_chunk_op<Q, NR, 4, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
        else               mg_moe_chunk_op<Q, NR, 16, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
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


#define MG_MOE_RAW_STRIDE 11   // uint4 per staged weight row: 8 Q4_1 blocks = 160 B, padded to 176 B (16 B aligned)
#define MG_MOE_XS_STRIDE 264   // bf16 per staged activation row (256 + 8 pad)
#define MG_MOE_TILE_LD 24      // bf16 row stride of a per-warp 16x16 operand tile (multiple of 8)

#ifdef MG_WMMA_ENABLED
typedef wm::fragment<wm::matrix_a, 16, 16, 16, __nv_bfloat16, wm::row_major> mg_fragAb;
typedef wm::fragment<wm::matrix_b, 16, 16, 16, __nv_bfloat16, wm::col_major> mg_fragBb;
typedef wm::fragment<wm::accumulator, 16, 16, 16, float> mg_fragCf;

// Dequantises 8 consecutive Q4_1 elements of a staged block (value = d*q + m, element k = low nibble of byte k for k < 16, high nibble of byte k-16 above), rounded to bf16 (bf16 keeps fp32 range; fp16 overflows on real expert activations).
// blk: Q4_1 block bytes (d, m halves then 16 packed bytes); kOff: first element 0..31 (multiple of 8); dst: [8] bf16 write.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_moe_dequant8(const unsigned char* blk, int kOff, __nv_bfloat16* dst) {
    const unsigned dm = *(const unsigned*)blk;
    const float d = mg_half_to_float((unsigned short)(dm & 0xFFFFu));
    const float m = mg_half_to_float((unsigned short)(dm >> 16));
    const unsigned char* qb = blk + 4 + (kOff & 15);   // 4-byte aligned (block stride 20, offset 4 + 0|8)
    const unsigned q0 = *(const unsigned*)qb;
    const unsigned q1 = *(const unsigned*)(qb + 4);
    const bool hi = kOff >= 16;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const unsigned w = (i < 4) ? q0 : q1;
        const unsigned byte = (w >> (8 * (i & 3))) & 0xFFu;
        const unsigned nib = hi ? (byte >> 4) : (byte & 0xFu);
        dst[i] = __float2bfloat16((float)nib * d + m);
    }
}

// Fills the B operand (16 k x 16 n) of step (blk, ks) for 16 staged weight rows through a per-warp bf16 tile.
// b: fragment write; rawRows: staged Q4_1 rows (LDS); blk: 32-element block index; ks: 16-element half of the block; lane: lane 0..31; tile: per-warp bf16 shared tile.
// Per-warp helper, no launch geometry.
__device__ __forceinline__ void mg_moe_load_b(
    mg_fragBb& b, const unsigned char* rawRows, int blk, int ks, int lane, __nv_bfloat16* tile
) {
    const int kOff = ks * 16 + (lane >> 4) * 8;
    mg_moe_dequant8(rawRows + (size_t)(lane & 15) * (MG_MOE_RAW_STRIDE * 16) + blk * 20, kOff, tile + (lane & 15) * MG_MOE_TILE_LD + (lane >> 4) * 8);
    __syncwarp();
    wm::load_matrix_sync(b, tile, MG_MOE_TILE_LD);
    __syncwarp();
}

// Prefill expert GEMM on matrix units: one block = one active expert x 64 weight rows x up to 32 of its pairs. Activations are gathered through the pair list and staged as bf16, Q4_1 weights are staged raw and dequantised per fragment, accumulation is fp32; GATEUP fuses SwiGLU.
// x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] u64 device addresses of expert units (gate | up | down matrices back to back, matBytes each); counts: [256] i32 pairs per expert; pairs: [256, nTok] i32 pair ids per expert; active: [256] i32 active expert list; nActive: [1] i32 active expert count; out: f32 [nTok*topK, outDim] write; nTok: token count; inDim: input width; outDim: output width; topK: experts per token; matBytes: bytes of one expert matrix.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 32), maxActive), 256 threads; gfx12 only.
template <bool GATEUP>
__device__ __forceinline__ void mg_moe_wmma_op(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK, unsigned matBytes,
    float beta, float linBeta
) {
    const int ae = (int)blockIdx.z;
    if (ae >= *nActive) return;
    const int e = active[ae];
    const int n = counts[e];
    const int m0 = (int)blockIdx.y * 32;
    if (m0 >= n) return;
    const int n0 = (int)blockIdx.x * 64;
    __shared__ __align__(32) uint4 rawG[64 * MG_MOE_RAW_STRIDE];
    __shared__ __align__(32) uint4 rawU[GATEUP ? 64 * MG_MOE_RAW_STRIDE : 1];
    __shared__ __align__(32) __nv_bfloat16 sxs[32 * MG_MOE_XS_STRIDE];
    __shared__ __align__(32) __nv_bfloat16 sTile[8 * 16 * MG_MOE_TILE_LD];
    __shared__ int sPair[32];
    const unsigned lid = threadIdx.x;
    const int lane = (int)(lid & 31u);
    const int wave = (int)(lid >> 5);
    const int mf = wave & 1, nf = wave >> 1;
    __nv_bfloat16* tile = sTile + wave * 16 * MG_MOE_TILE_LD;
    const unsigned char* unit = (const unsigned char*)table[e];
    const unsigned char* wg = GATEUP ? unit : (unit + 2ull * matBytes);
    const unsigned char* wu = GATEUP ? (unit + matBytes) : nullptr;
    const size_t rowStride = (size_t)(inDim / 32) * 20;
    const int* myPairs = pairs + (size_t)e * nTok;
    if (lid < 32) sPair[lid] = (m0 + (int)lid < n) ? myPairs[m0 + (int)lid] : -1;
    __syncthreads();

    mg_fragCf accG, accU;
    wm::fill_fragment(accG, 0.0f);
    wm::fill_fragment(accU, 0.0f);
    // Slabs of 256 elements (8 Q4_1 blocks each) plus a TAIL slab of whatever whole blocks are left over, so what
    // this needs of inDim is a whole number of 32-element blocks and not a whole number of 256-element slabs. Kept
    // in step with the ROCm kernel of the same name, which carries the reasoning; core/engine/compile asks the driver
    // (MoEWMMABlockK) before relying on it.
    const int nBlocks = (int)inDim / 32;
    const int nSlabs = (nBlocks + 7) / 8;
    for (int slab = 0; slab < nSlabs; slab++) {
        const int nb = min(8, nBlocks - slab * 8); // blocks in this slab: 8 except possibly the last
        const int kThis = nb * 32;                 // its elements
        if (nb < 8) {
            // A tail is not a whole number of 16-byte loads (nb * 20 bytes), so it is staged a word at a time. 20
            // is a multiple of 4 and a row stride is a whole number of blocks, so the addresses stay 4-byte
            // aligned, and the last word of the last row ends exactly on the end of the matrix.
            const int wordsPerRow = nb * 5;
            for (int c = (int)lid; c < 64 * wordsPerRow; c += 256) {
                const int row = c / wordsPerRow, u = c - row * wordsPerRow;
                unsigned vg = 0u, vu = 0u;
                if (n0 + row < (int)outDim) {
                    const size_t off = (size_t)(n0 + row) * rowStride + (size_t)slab * 160 + (size_t)u * 4;
                    vg = *(const unsigned*)(wg + off);
                    if (GATEUP) vu = *(const unsigned*)(wu + off);
                }
                ((unsigned*)rawG)[row * (MG_MOE_RAW_STRIDE * 4) + u] = vg;
                if (GATEUP) ((unsigned*)rawU)[row * (MG_MOE_RAW_STRIDE * 4) + u] = vu;
            }
        } else {
            // weights: 64 rows x 160 B per matrix, 16-byte loads (contiguous per row: friendly to PCIe-mapped host memory)
            for (int c = (int)lid; c < 640; c += 256) {
                const int row = c / 10, w = c - row * 10;
                uint4 vg = make_uint4(0u, 0u, 0u, 0u), vu = vg;
                if (n0 + row < (int)outDim) {
                    const size_t off = (size_t)(n0 + row) * rowStride + (size_t)slab * 160 + (size_t)w * 16;
                    vg = *(const uint4*)(wg + off);
                    if (GATEUP) vu = *(const uint4*)(wu + off);
                }
                rawG[row * MG_MOE_RAW_STRIDE + w] = vg;
                if (GATEUP) rawU[row * MG_MOE_RAW_STRIDE + w] = vu;
            }
        }
        // activations: 32 pair rows x this slab's floats, gathered through the pair list. A tail slab writes only
        // the first kThis of each staged row and the fragment loop below reads only those, so whatever an earlier
        // slab left past them is never read.
        const int f4PerRow = kThis / 4;
        for (int idx = (int)lid; idx < 32 * f4PerRow; idx += 256) {
            const int r = idx / f4PerRow, k4 = (idx - r * f4PerRow) * 4;
            const int p = sPair[r];
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (p >= 0) {
                const size_t row = GATEUP ? (size_t)(p / (int)topK) : (size_t)p;
                v = *(const float4*)(x + row * (size_t)inDim + (size_t)slab * 256 + (size_t)k4);
            }
            __nv_bfloat16* dst = sxs + r * MG_MOE_XS_STRIDE + k4;
            dst[0] = __float2bfloat16(v.x); dst[1] = __float2bfloat16(v.y); dst[2] = __float2bfloat16(v.z); dst[3] = __float2bfloat16(v.w);
        }
        __syncthreads();
        const unsigned char* bG = (const unsigned char*)rawG + (size_t)(nf * 16) * (MG_MOE_RAW_STRIDE * 16);
        const unsigned char* bU = GATEUP ? ((const unsigned char*)rawU + (size_t)(nf * 16) * (MG_MOE_RAW_STRIDE * 16)) : nullptr;
#pragma unroll 1
        for (int blk = 0; blk < nb; blk++) {
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                mg_fragAb a;
                wm::load_matrix_sync(a, sxs + (mf * 16) * MG_MOE_XS_STRIDE + blk * 32 + ks * 16, MG_MOE_XS_STRIDE);
                mg_fragBb b;
                mg_moe_load_b(b, bG, blk, ks, lane, tile);
                wm::mma_sync(accG, a, b, accG);
                if (GATEUP) {
                    mg_moe_load_b(b, bU, blk, ks, lane, tile);
                    wm::mma_sync(accU, a, b, accU);
                }
            }
        }
        __syncthreads();
    }
    // Epilogue: rawG / rawU are free after the last barrier; one 16x16 float staging tile per warp in each.
    float* stgG = (float*)rawG + wave * (16 * MG_WMMA_STG);
    float* stgU = GATEUP ? ((float*)rawU + wave * (16 * MG_WMMA_STG)) : nullptr;
    wm::store_matrix_sync(stgG, accG, MG_WMMA_STG, wm::mem_row_major);
    if (GATEUP) wm::store_matrix_sync(stgU, accU, MG_WMMA_STG, wm::mem_row_major);
    __syncwarp();
    const int col = n0 + nf * 16 + (lane & 15);
    if (col < (int)outDim) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int p = sPair[mf * 16 + (lane >> 4) * 8 + i];
            if (p < 0) continue;
            const float g = stgG[((lane >> 4) * 8 + i) * MG_WMMA_STG + (lane & 15)];
            out[(size_t)p * (size_t)outDim + col] = GATEUP ? mg_moe_gate_act(g, stgU[((lane >> 4) * 8 + i) * MG_WMMA_STG + (lane & 15)], beta, linBeta) : g;
        }
    }
}
#endif // MG_WMMA_ENABLED

// Prefill gate/up expert GEMM on matrix units, SwiGLU fused (ICB only); see mg_moe_wmma_op.
// x, table, counts, pairs, active, nActive, out: as the eager kernel; pNTok, pIn, pOut, pTopK, pMat: nTok, inDim, outDim, topK, matBytes.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 32), maxActive), 256 threads.
extern "C" __global__ void moe_gate_up_wmma_q4_1_icb_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,
    const unsigned* pTopK, const unsigned* pMat) {
#ifdef MG_WMMA_ENABLED
    mg_moe_wmma_op<true>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f);
#endif
}

// Prefill gate/up expert GEMM on matrix units with the SiTU activation (ICB only); see mg_moe_wmma_op.
// x, table, counts, pairs, active, nActive, out: as moe_gate_up_wmma_q4_1_icb_kernel; pNTok, pIn, pOut, pTopK, pMat: nTok, inDim, outDim, topK, matBytes; pBeta, pLinBeta: SiTU caps.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 32), maxActive), 256 threads.
extern "C" __global__ void moe_gate_up_situ_wmma_q4_1_icb_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,
    const unsigned* pTopK, const unsigned* pMat, const float* pBeta, const float* pLinBeta) {
#ifdef MG_WMMA_ENABLED
    mg_moe_wmma_op<true>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, *pBeta, *pLinBeta);
#endif
}

// Prefill down expert GEMM on matrix units, down projection (ICB only); see mg_moe_wmma_op.
// x, table, counts, pairs, active, nActive, out: as the eager kernel; pNTok, pIn, pOut, pTopK, pMat: nTok, inDim, outDim, topK, matBytes.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 32), maxActive), 256 threads.
extern "C" __global__ void moe_down_wmma_q4_1_icb_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,
    const unsigned* pTopK, const unsigned* pMat) {
#ifdef MG_WMMA_ENABLED
    mg_moe_wmma_op<false>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f);
#endif
}

#define MG_MOE2_BM 128

#ifdef MG_WMMA_ENABLED
// Loads 8 consecutive activation elements as a bf16 A fragment; fp32 sources are converted.
// p: source pointer; dst: [8] bf16 write.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_moe2_loadA(const float* p, __nv_bfloat16* dst) {
    const float4 a = *(const float4*)p;
    const float4 b = *(const float4*)(p + 4);
    dst[0] = __float2bfloat16(a.x); dst[1] = __float2bfloat16(a.y); dst[2] = __float2bfloat16(a.z); dst[3] = __float2bfloat16(a.w);
    dst[4] = __float2bfloat16(b.x); dst[5] = __float2bfloat16(b.y); dst[6] = __float2bfloat16(b.z); dst[7] = __float2bfloat16(b.w);
}
// Loads 8 consecutive activation elements as a bf16 A fragment; bf16 sources load directly.
// p: source pointer; dst: [8] bf16 write.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_moe2_loadA(const __nv_bfloat16* p, __nv_bfloat16* dst) {
#pragma unroll
    for (int i = 0; i < 8; i++) dst[i] = p[i];
}

// Stores one result element, converting to the output type (fp32 or bf16).
// out: destination array; i: element index; v: value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_moe2_store(float* out, size_t i, float v) { out[i] = v; }
// Stores one result element, converting to the output type (fp32 or bf16).
// out: destination array; i: element index; v: value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_moe2_store(__nv_bfloat16* out, size_t i, float v) { out[i] = __float2bfloat16(v); }

// Prefill v2 expert GEMM: one block = one active expert x 64 weight rows x up to 128 of its pairs, so the expert's weight slab streams from its home exactly once per block. The activation tile is read straight into the A fragments (fp32 hidden rows for gate/up, bf16 activations for down); the next weight slab is loaded into registers while the current one is multiplied. gate/up writes bf16 activations, down writes fp32.
// x: XT activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] u64 device addresses of expert units (gate | up | down matrices back to back, matBytes each); counts: [256] i32 pairs per expert; pairs: [256, nTok] i32 pair ids per expert; active: [256] i32 active expert list; nActive: [1] i32 active expert count; out: OT [nTok*topK, outDim] write; nTok: token count; inDim: input width; outDim: output width; topK: experts per token; matBytes: bytes of one expert matrix.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 128), maxActive), 256 threads; gfx12 only.
template <bool GATEUP, typename XT, typename OT>
__device__ __forceinline__ void mg_moe_wmma2_op(
    const XT* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, OT* out, unsigned nTok, unsigned inDim, unsigned outDim, unsigned topK, unsigned matBytes,
    float beta, float linBeta
) {
    const int ae = (int)blockIdx.z;
    if (ae >= *nActive) return;
    const int e = active[ae];
    const int n = counts[e];
    const int m0 = (int)blockIdx.y * MG_MOE2_BM;
    if (m0 >= n) return;
    const int n0 = (int)blockIdx.x * 64;
    __shared__ __align__(32) uint4 rawG[64 * MG_MOE_RAW_STRIDE];
    __shared__ __align__(32) uint4 rawU[GATEUP ? 64 * MG_MOE_RAW_STRIDE : 1];
    __shared__ __align__(32) __nv_bfloat16 sTileA[8 * 16 * MG_MOE_TILE_LD];
    __shared__ __align__(32) __nv_bfloat16 sTileB[8 * 16 * MG_MOE_TILE_LD];
    const unsigned lid = threadIdx.x;
    const int lane = (int)(lid & 31u);
    const int wave = (int)(lid >> 5);
    __nv_bfloat16* tileA = sTileA + wave * 16 * MG_MOE_TILE_LD;
    __nv_bfloat16* tileB = sTileB + wave * 16 * MG_MOE_TILE_LD;
    const unsigned char* unit = (const unsigned char*)table[e];
    const unsigned char* wg = GATEUP ? unit : (unit + 2ull * matBytes);
    const unsigned char* wu = GATEUP ? (unit + matBytes) : nullptr;
    const size_t rowStride = (size_t)(inDim / 32) * 20;
    const int* myPairs = pairs + (size_t)e * nTok;

    // this lane's A-fragment row (rows past the expert's pair count reuse its last pair: finite data, never stored)
    const int rA = m0 + wave * 16 + (lane & 15);
    const int pA = myPairs[rA < n ? rA : n - 1];
    const XT* xr = x + (GATEUP ? (size_t)(pA / (int)topK) : (size_t)pA) * (size_t)inDim;

    mg_fragCf accG[4], accU[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        wm::fill_fragment(accG[i], 0.0f);
        wm::fill_fragment(accU[i], 0.0f);
    }
    const int nSlabs = (int)inDim / 256;
    for (int slab = 0; slab < nSlabs; slab++) {
        __syncthreads();
        for (int c = (int)lid; c < 640; c += 256) {
            const int row = c / 10, w = c - row * 10;
            uint4 vg = make_uint4(0u, 0u, 0u, 0u), vu = vg;
            if (n0 + row < (int)outDim) {
                const size_t off = (size_t)(n0 + row) * rowStride + (size_t)slab * 160 + (size_t)w * 16;
                vg = *(const uint4*)(wg + off);
                if (GATEUP) vu = *(const uint4*)(wu + off);
            }
            rawG[row * MG_MOE_RAW_STRIDE + w] = vg;
            if (GATEUP) rawU[row * MG_MOE_RAW_STRIDE + w] = vu;
        }
        __syncthreads();
#pragma unroll 1
        for (int blk = 0; blk < 8; blk++) {
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                const int kOff = ks * 16 + (lane >> 4) * 8;
                mg_moe2_loadA(xr + (size_t)slab * 256 + (size_t)blk * 32 + (size_t)kOff, tileA + (lane & 15) * MG_MOE_TILE_LD + (lane >> 4) * 8);
                __syncwarp();
                mg_fragAb a;
                wm::load_matrix_sync(a, tileA, MG_MOE_TILE_LD);
                __syncwarp();
#pragma unroll
                for (int nf = 0; nf < 4; nf++) {
                    mg_fragBb b;
                    mg_moe_load_b(b, (const unsigned char*)rawG + (size_t)(nf * 16) * (MG_MOE_RAW_STRIDE * 16), blk, ks, lane, tileB);
                    wm::mma_sync(accG[nf], a, b, accG[nf]);
                    if (GATEUP) {
                        mg_moe_load_b(b, (const unsigned char*)rawU + (size_t)(nf * 16) * (MG_MOE_RAW_STRIDE * 16), blk, ks, lane, tileB);
                        wm::mma_sync(accU[nf], a, b, accU[nf]);
                    }
                }
            }
        }
    }
    __syncthreads();
    // Epilogue: rawG / rawU are free; one 16x16 float staging tile per warp in each (reused for the four column fragments).
    float* stgG = (float*)rawG + wave * (16 * MG_WMMA_STG);
    float* stgU = GATEUP ? ((float*)rawU + wave * (16 * MG_WMMA_STG)) : nullptr;
#pragma unroll
    for (int nf = 0; nf < 4; nf++) {
        wm::store_matrix_sync(stgG, accG[nf], MG_WMMA_STG, wm::mem_row_major);
        if (GATEUP) wm::store_matrix_sync(stgU, accU[nf], MG_WMMA_STG, wm::mem_row_major);
        __syncwarp();
        const int col = n0 + nf * 16 + (lane & 15);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int r = m0 + wave * 16 + (lane >> 4) * 8 + i;
            if (r >= n || col >= (int)outDim) continue;
            const int p = myPairs[r];
            const float g = stgG[((lane >> 4) * 8 + i) * MG_WMMA_STG + (lane & 15)];
            mg_moe2_store(out, (size_t)p * (size_t)outDim + (size_t)col,
                GATEUP ? mg_moe_gate_act(g, stgU[((lane >> 4) * 8 + i) * MG_WMMA_STG + (lane & 15)], beta, linBeta) : g);
        }
        __syncwarp();
    }
}
#endif // MG_WMMA_ENABLED

// Prefill v2 gate/up expert GEMM (ICB only); fp32 hidden rows in, bf16 activations out; see mg_moe_wmma2_op.
// x: [nTok, inDim] f32 read; table, counts, pairs, active, nActive: as moe_gate_up_q4_1_kernel; out: [nTok*topK, outDim] bf16 write; pNTok, pIn, pOut, pTopK, pMat: nTok, inDim, outDim, topK, matBytes.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 128), maxActive), 256 threads.
extern "C" __global__ void moe_gate_up_wmma_bf16_q4_1_icb_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, __nv_bfloat16* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,
    const unsigned* pTopK, const unsigned* pMat) {
#ifdef MG_WMMA_ENABLED
    mg_moe_wmma2_op<true, float, __nv_bfloat16>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f);
#endif
}

// Prefill v2 gate/up expert GEMM with the SiTU activation (ICB only); fp32 hidden rows in, bf16 activations out; see mg_moe_wmma2_op.
// x, table, counts, pairs, active, nActive, out: as moe_gate_up_wmma_bf16_q4_1_icb_kernel; pNTok, pIn, pOut, pTopK, pMat: nTok, inDim, outDim, topK, matBytes; pBeta, pLinBeta: SiTU caps.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 128), maxActive), 256 threads.
extern "C" __global__ void moe_gate_up_situ_wmma_bf16_q4_1_icb_kernel(
    const float* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, __nv_bfloat16* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,
    const unsigned* pTopK, const unsigned* pMat, const float* pBeta, const float* pLinBeta) {
#ifdef MG_WMMA_ENABLED
    mg_moe_wmma2_op<true, float, __nv_bfloat16>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, *pBeta, *pLinBeta);
#endif
}

// Prefill v2 down expert GEMM (ICB only); bf16 activations in, fp32 output; see mg_moe_wmma2_op.
// x: [nTok*topK, inDim] bf16 read; table, counts, pairs, active, nActive: as moe_down_q4_1_kernel; out: [nTok*topK, outDim] f32 write; pNTok, pIn, pOut, pTopK, pMat: nTok, inDim, outDim, topK, matBytes.
// Launch: 3D, (ceil(outDim / 64), ceil(maxPairs / 128), maxActive), 256 threads.
extern "C" __global__ void moe_down_wmma_bf16_q4_1_icb_kernel(
    const __nv_bfloat16* x, const unsigned long long* table, const int* counts, const int* pairs, const int* active,
    const int* nActive, float* out, const unsigned* pNTok, const unsigned* pIn, const unsigned* pOut,
    const unsigned* pTopK, const unsigned* pMat) {
#ifdef MG_WMMA_ENABLED
    mg_moe_wmma2_op<false, __nv_bfloat16, float>(x, table, counts, pairs, active, nActive, out, *pNTok, *pIn, *pOut, *pTopK, *pMat, 0.0f, 0.0f);
#endif
}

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
