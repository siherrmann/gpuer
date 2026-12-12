#include <metal_stdlib>
using namespace metal;

// One 8-byte expert-table entry: the GPU virtual address of an expert unit (gate | up | down matrices back to back). The host writes MTLBuffer.gpuAddress + offset; the driver must keep the buffer resident (useResource / residency set).
struct mg_moe_unit { device const uchar* p; };

// MoE limits: MAX_EXPERTS experts per layer, GROUP simdgroup width of the router and GEMV reductions.
#define MG_MOE_MAX_EXPERTS 256
#define MG_MOE_GROUP 32

// Gate/up activation of one expert row: SwiGLU up * silu(gate) when beta <= 0, else SiTU beta tanh(gate / beta) sigmoid(gate) * (linBeta > 0 ? linBeta tanh(up / linBeta) : up) (Inkling 2).
// g: gate value; u: up value; beta: gate cap (<= 0 selects SwiGLU); linBeta: up cap (<= 0 = none).
// Per-thread helper, no launch geometry.
inline float mg_moe_gate_act(float g, float u, float beta, float linBeta) {
    if (beta <= 0.0f) return u * (g / (1.0f + exp(-g)));
    const float a = beta * tanh(g / beta) / (1.0f + exp(-g));
    return a * ((linBeta > 0.0f) ? linBeta * tanh(u / linBeta) : u);
}

// The lowest finite float: a router candidate that is NaN or -inf ranks as MG_MOE_ROUTE_LOWEST, below every finite
// logit and above the knocked-out and padding candidates (-inf), so every token selects topK distinct experts.
#define MG_MOE_ROUTE_LOWEST (-3.402823466e+38f)

// MoE router: per-token top-K expert selection (sigmoid or softmax scores) plus the inverse mapping expert -> pairs and the compacted active-expert list. Pair p = token * topK + slot. With a bias the top-K is chosen by sigmoid(logit) + bias[e] (Inkling 2) and the weights stay the unbiased sigmoid scores.
// logits: [nTok, nExperts] f32 read; ids: [nTok*topK] i32 write (expert per pair); wts: [nTok*topK] f32 write (weight per pair); counts: [256] i32 write (pairs per expert); pairs: [256, nTok] i32 write (pair ids per expert); active: [256] i32 write (experts with pairs, ascending); nActiveOut: [1] i32 write (active expert count); usage: [256] u32 incremented per selected expert or null; bias: [nExperts] f32 selection bias or null; nTok: token count; nExperts: <= 256; topK: <= 16; flags: bit0 sigmoid scores (else softmax), bit1 renormalise the selected scores to sum 1; scale: final weight multiplier; sCnt, sScan: [256] threadgroup scratch; tid, tgSize: thread index and threadgroup size.
// Launch: one threadgroup of 256 threads; eight 32-lane groups walk the tokens. Selection runs on raw logits (sigmoid saturates in fp32) unless a bias is bound.
inline void mg_moe_route_op(
    device const float* logits, device int* ids, device float* wts, device int* counts, device int* pairs,
    device int* active, device int* nActiveOut, device atomic_uint* usage, device const float* bias,
    uint nTok, uint nExperts, uint topK, uint flags, float scale,
    threadgroup atomic_int* sCnt, threadgroup int* sScan, uint tid, uint tgSize
) {
    const uint lane = tid % MG_MOE_GROUP;
    const uint grp = tid / MG_MOE_GROUP;
    const uint nGrp = tgSize / MG_MOE_GROUP;
    if (tid < MG_MOE_MAX_EXPERTS) atomic_store_explicit(&sCnt[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = grp; t < nTok; t += nGrp) {
        float sc[8];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint e = lane + MG_MOE_GROUP * (uint)j;
            float v = (e < nExperts) ? logits[(size_t)t * nExperts + e] : -INFINITY;
            if (bias && e < nExperts) v = 1.0f / (1.0f + exp(-v)) + bias[e];
            // NaN and -inf rank as the lowest real value: a NaN compares false both ways, so the lanes' butterfly would
            // disagree on the winner and select an expert twice, overflowing its pair list into its neighbours'.
            if (e < nExperts && !(v >= MG_MOE_ROUTE_LOWEST)) v = MG_MOE_ROUTE_LOWEST;
            sc[j] = v;
            mx = max(mx, v);
        }
        // Selection runs on the raw logits (sigmoid and softmax are monotonic): fp32 sigmoid saturates to exactly 1.0 for
        // logits above ~17, which would turn the top of the ranking into index-order ties.
        float sum = 1.0f;
        if (!(flags & 1u)) {
            mx = simd_max(mx);
            sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += exp(sc[j] - mx);
            sum = simd_sum(sum);
        }
        // Lane k keeps slot k's expert and score, so the topK slots are written by topK lanes at once rather than
        // one after another by lane 0 (each write waits on its pair-list atomic).
        float myV = 0.0f;
        int myE = 0;
        float total = 0.0f;
        for (uint k = 0; k < topK; ++k) {
            float bv = sc[0];
            int be = (int)lane;
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (sc[j] > bv) { bv = sc[j]; be = (int)(lane + MG_MOE_GROUP * (uint)j); }
            }
            for (ushort off = MG_MOE_GROUP / 2; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(bv, off);
                int oe = simd_shuffle_xor(be, off);
                if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
            }
            const float raw = bias ? logits[(size_t)t * nExperts + (uint)be] : bv;
            const float score = (flags & 1u) ? 1.0f / (1.0f + exp(-raw)) : exp(bv - mx) / sum;
            if (lane == k) { myV = score; myE = be; }
            total += score;
            if ((uint)be % MG_MOE_GROUP == lane) {
                // knock the winner out of its owner lane's candidates
#pragma unroll
                for (int j = 0; j < 8; ++j) if ((int)(lane + MG_MOE_GROUP * (uint)j) == be) sc[j] = -INFINITY;
            }
        }
        const float norm = (flags & 2u) ? (1.0f / total) : 1.0f;
        if (lane < topK) {
            const int pos = atomic_fetch_add_explicit(&sCnt[myE], 1, memory_order_relaxed);
            const int pair = (int)(t * topK + lane);
            pairs[(size_t)myE * nTok + pos] = pair;
            ids[pair] = myE;
            wts[pair] = myV * norm * scale;
            if (usage) atomic_fetch_add_explicit(usage + myE, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int c = 0;
    if (tid < MG_MOE_MAX_EXPERTS) {
        c = atomic_load_explicit(&sCnt[tid], memory_order_relaxed);
        counts[tid] = c;
        sScan[tid] = c > 0 ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // inclusive scan over the 256 "active" flags (Hillis-Steele), then compact
    for (int off = 1; off < MG_MOE_MAX_EXPERTS; off <<= 1) {
        int v = 0;
        if (tid < MG_MOE_MAX_EXPERTS && (int)tid >= off) v = sScan[tid - off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MG_MOE_MAX_EXPERTS) sScan[tid] += v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < MG_MOE_MAX_EXPERTS) {
        if (c > 0) active[sScan[tid] - 1] = (int)tid;
        if (tid == MG_MOE_MAX_EXPERTS - 1) *nActiveOut = sScan[tid];
    }
}

// MoE router (eager launch); see mg_moe_route_op.
// logits, ids, wts, counts, pairs, active, nActiveOut, usage: as mg_moe_route_op; nTok, nExperts, topK, flags, scale: as mg_moe_route_op.
// Launch: one threadgroup of 256 threads.
kernel void moe_route_kernel(
    device const float* logits [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    device int* counts [[buffer(3)]],
    device int* pairs [[buffer(4)]],
    device int* active [[buffer(5)]],
    device int* nActiveOut [[buffer(6)]],
    device atomic_uint* usage [[buffer(7)]],
    constant uint32_t& nTok [[buffer(8)]],
    constant uint32_t& nExperts [[buffer(9)]],
    constant uint32_t& topK [[buffer(10)]],
    constant uint32_t& flags [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    threadgroup atomic_int sCnt[MG_MOE_MAX_EXPERTS];
    threadgroup int sScan[MG_MOE_MAX_EXPERTS];
    mg_moe_route_op(logits, ids, wts, counts, pairs, active, nActiveOut, usage, nullptr, nTok, nExperts, topK, flags, scale, sCnt, sScan, tid, tgSize);
}

// MoE router selecting by sigmoid(logit) + bias[e] (Inkling 2 score correction, eager launch); see mg_moe_route_op.
// logits, ids, wts, counts, pairs, active, nActiveOut, usage: as moe_route_kernel; bias: [nExperts] f32 read; nTok, nExperts, topK, flags (bit0 must be set), scale: as moe_route_kernel.
// Launch: one threadgroup of 256 threads.
kernel void moe_route_bias_kernel(
    device const float* logits [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device float* wts [[buffer(2)]],
    device int* counts [[buffer(3)]],
    device int* pairs [[buffer(4)]],
    device int* active [[buffer(5)]],
    device int* nActiveOut [[buffer(6)]],
    device atomic_uint* usage [[buffer(7)]],
    device const float* bias [[buffer(8)]],
    constant uint32_t& nTok [[buffer(9)]],
    constant uint32_t& nExperts [[buffer(10)]],
    constant uint32_t& topK [[buffer(11)]],
    constant uint32_t& flags [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    threadgroup atomic_int sCnt[MG_MOE_MAX_EXPERTS];
    threadgroup int sScan[MG_MOE_MAX_EXPERTS];
    mg_moe_route_op(logits, ids, wts, counts, pairs, active, nActiveOut, usage, bias, nTok, nExperts, topK, flags, scale, sCnt, sScan, tid, tgSize);
}

// Tokens covered per router-logits threadgroup.
#define MG_MOE_RL_TOK 16

// Router logits of one full 16-token tile with NSG simdgroups: simdgroup s takes all NSG experts of the threadgroup for
// tokens t0 + s * 16 / NSG .. + 16 / NSG, so a weight float4 serves 16 / NSG tokens and an activation float4 NSG experts
// (one expert per simdgroup re-read every activation for each expert: 17 loads per 16 dot products). A lane sums its
// k in the same order with the same expression as the partial-tile path, so a token's logits do not depend on the tile.
// x, w, out, K, nExperts: as moe_router_logits_kernel; e0: first expert of the threadgroup; t0: first token; s, lane:
// simdgroup and lane.
// Launch: called by every simdgroup of a moe_router_logits_kernel threadgroup of NSG simdgroups.
template <int NSG>
inline void mg_moe_router_logits_tile(
    device const float* x, device const float* w, device float* out, uint K, uint nExperts, uint e0, uint t0, uint s, uint lane
) {
    constexpr int TPS = MG_MOE_RL_TOK / NSG;
    float acc[NSG][TPS];
    device const float* wr[NSG];
    device const float* xr[TPS];
#pragma unroll
    for (int j = 0; j < NSG; ++j) {
        wr[j] = w + (size_t)min(e0 + (uint)j, nExperts - 1u) * K;
#pragma unroll
        for (int i = 0; i < TPS; ++i) acc[j][i] = 0.0f;
    }
#pragma unroll
    for (int i = 0; i < TPS; ++i) xr[i] = x + (size_t)(t0 + s * (uint)TPS + (uint)i) * K;
    for (uint k = lane * 4u; k < K; k += MG_MOE_GROUP * 4u) {
        float4 xv[TPS];
#pragma unroll
        for (int i = 0; i < TPS; ++i) xv[i] = *((device const float4*)(xr[i] + k));
#pragma unroll
        for (int j = 0; j < NSG; ++j) {
            const float4 wv = *((device const float4*)(wr[j] + k));
#pragma unroll
            for (int i = 0; i < TPS; ++i) acc[j][i] += wv.x * xv[i].x + wv.y * xv[i].y + wv.z * xv[i].z + wv.w * xv[i].w;
        }
    }
#pragma unroll
    for (int j = 0; j < NSG; ++j) {
#pragma unroll
        for (int i = 0; i < TPS; ++i) {
            const float v = simd_sum(acc[j][i]);
            if (lane == 0 && e0 + (uint)j < nExperts) out[(size_t)(t0 + s * (uint)TPS + (uint)i) * nExperts + e0 + (uint)j] = v;
        }
    }
}

// Exact fp32 router logits out[t,e] = sum_k w[e,k] * x[t,k] (the tiled GEMM multiplies in fp16 and flips near-tied
// experts). A threadgroup of tgSize / 32 simdgroups covers as many experts and 16 tokens: a full tile with 4 or 8
// simdgroups through mg_moe_router_logits_tile, otherwise (the last tile, a decode step) one simdgroup per expert over
// the tile's tokens.
// x: [nTok, K] f32 read; w: [nExperts, K] f32 read; out: [nTok, nExperts] f32 write; nTok: token count; K: hidden width; nExperts: expert count.
// Launch: 2D, (ceil(nExperts / (tgSize / 32)), ceil(nTok / 16)) threadgroups.
kernel void moe_router_logits_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& nTok [[buffer(3)]],
    constant uint32_t& K [[buffer(4)]],
    constant uint32_t& nExperts [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgSize__v [[threads_per_threadgroup]]
) { const uint tgSize = tgSize__v.x;
    const uint nSg = tgSize / MG_MOE_GROUP;
    const uint e0 = tgp.x * nSg;
    const uint t0 = tgp.y * MG_MOE_RL_TOK;
    if (t0 + MG_MOE_RL_TOK <= nTok && e0 < nExperts) {
        if (nSg == 4u) { mg_moe_router_logits_tile<4>(x, w, out, K, nExperts, e0, t0, simdGroupId, lane); return; }
        if (nSg == 8u) { mg_moe_router_logits_tile<8>(x, w, out, K, nExperts, e0, t0, simdGroupId, lane); return; }
    }
    const uint e = e0 + simdGroupId;
    if (e >= nExperts) return; // uniform per simdgroup
    const uint nt = min(nTok - t0, (uint)MG_MOE_RL_TOK);
    device const float* wr = w + (size_t)e * K;
    if (nt == 1u) {
        // a decode step: the loads of four k-steps in flight instead of one
        float acc = 0.0f;
        device const float* xr = x + (size_t)t0 * K;
#pragma unroll(4)
        for (uint k = lane * 4u; k < K; k += MG_MOE_GROUP * 4u) {
            const float4 wv = *((device const float4*)(wr + k));
            const float4 xv = *((device const float4*)(xr + k));
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        const float v = simd_sum(acc);
        if (lane == 0) out[(size_t)t0 * nExperts + e] = v;
        return;
    }
    float acc[MG_MOE_RL_TOK];
#pragma unroll
    for (int i = 0; i < MG_MOE_RL_TOK; ++i) acc[i] = 0.0f;
    for (uint k = lane * 4u; k < K; k += MG_MOE_GROUP * 4u) {
        const float4 wv = *((device const float4*)(wr + k));
#pragma unroll
        for (int i = 0; i < MG_MOE_RL_TOK; ++i) {
            const uint t = t0 + (uint)i;
            if (t < nTok) {
                const float4 xv = *((device const float4*)(x + (size_t)t * K + k));
                acc[i] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MG_MOE_RL_TOK; ++i) {
        float v = simd_sum(acc[i]);
        if (lane == 0 && t0 + (uint)i < nTok) out[(size_t)(t0 + i) * nExperts + e] = v;
    }
}

// Pairs per GEMV chunk: each weight block is decoded once per chunk.
#define MG_MOE_CHUNK 16

// Expert GEMV for up to MROWS pairs of one expert: NR output rows per simdgroup, each weight block decoded once and applied to all MROWS pair columns; GATEUP fuses gate and up with SwiGLU (up * silu(gate)).
// x: f32 activations; w0: gate (or down) matrix bytes; w1: up matrix bytes (GATEUP only); out: [nTok*topK, outDim] f32 write; myPairs: pair ids of this expert; nPairs: pairs of this expert; c0: first pair of this chunk; inDim, outDim, topK: shapes; firstRow: first output row; lane: lane 0..31.
// Launch: called by one simdgroup; Q supplies the quant block traits (ELEMS, BYTES, LANES, Frag, Stage).
template <typename Q, int NR, int MROWS, bool GATEUP>
inline void mg_moe_chunk_op(
    device const float* x, device const uchar* w0, device const uchar* w1, device float* out,
    device const int* myPairs, int nPairs, int c0, int inDim, int outDim, int topK, int firstRow, uint lane, float beta, float linBeta
) {
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const uint ix = lane / (uint)Q::LANES;
    const uint il = lane % (uint)Q::LANES;
    const int step = 32 / Q::LANES;

    device const uchar* wr0[NR];
    device const uchar* wr1[NR];
    float acc0[NR][MROWS];
    float acc1[NR][MROWS];
    size_t xRow[MROWS];
    int pairOf[MROWS];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = min(firstRow + r, outDim - 1);
        wr0[r] = w0 + (size_t)row * rowStride;
        if (GATEUP) wr1[r] = w1 + (size_t)row * rowStride; else wr1[r] = wr0[r];
#pragma unroll
        for (int m = 0; m < MROWS; ++m) { acc0[r][m] = 0.0f; acc1[r][m] = 0.0f; }
    }
#pragma unroll
    for (int m = 0; m < MROWS; ++m) {
        int mc = min(c0 + m, nPairs - 1);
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
            if (GATEUP) f1[r] = Q::frag(wr1[r] + blkOff, il); else f1[r] = f0[r];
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
            float a = simd_sum(acc0[r][m]);
            float b = GATEUP ? simd_sum(acc1[r][m]) : 0.0f;
            if (lane == 0u && row < outDim && c0 + m < nPairs) {
                out[(size_t)pairOf[m] * (size_t)outDim + row] = GATEUP ? mg_moe_gate_act(a, b, beta, linBeta) : a;
            }
        }
    }
}

// Shared body of the moe_gate_up / moe_down kernels: threadgroup (x, y) handles the y-th active expert and two simdgroups of NR rows each, looping over the expert's pairs in chunks of up to 16.
// x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] mg_moe_unit device addresses of expert units (gate | up | down matrices back to back, matBytes each); counts: [256] i32 pairs per expert; pairs: [256, nTok] i32 pair ids per expert; active: [256] i32 active expert list; nActive: [1] i32 active expert count; out: f32 [nTok*topK, outDim] write; nTok: token count; inDim: input width; outDim: output width; topK: experts per token; matBytes: bytes of one expert matrix; tgp, simdGroupId, lane: threadgroup position, simdgroup index, lane.
// Launch: 2D, (ceil(outDim / (2*NR)), maxActive) threadgroups of 64 threads; threadgroups past nActive exit.
template <typename Q, int NR, bool GATEUP>
inline void mg_moe_expert_entry(
    device const float* x, device const mg_moe_unit* table, device const int* counts, device const int* pairs,
    device const int* active, device const int* nActive, device float* out,
    uint nTok, uint inDim, uint outDim, uint topK, uint matBytes,
    uint2 tgp, uint simdGroupId, uint lane, float beta, float linBeta
) {
    const int ae = (int)tgp.y;
    if (ae >= *nActive) return;
    const int e = active[ae];
    const int n = counts[e];
    if (n <= 0) return;
    const int firstRow = (int)(tgp.x * (2u * (uint)NR) + simdGroupId * (uint)NR);
    if (firstRow >= (int)outDim) return;
    device const uchar* unit = table[e].p;
    device const uchar* w0 = GATEUP ? unit : (unit + 2ul * (ulong)matBytes);
    device const uchar* w1 = GATEUP ? (unit + (ulong)matBytes) : unit;
    device const int* myPairs = pairs + (size_t)e * nTok;
    for (int c0 = 0; c0 < n; c0 += MG_MOE_CHUNK) {
        const int cnt = min(MG_MOE_CHUNK, n - c0);
        if (cnt <= 1)      mg_moe_chunk_op<Q, NR, 1, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 2) mg_moe_chunk_op<Q, NR, 2, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 4) mg_moe_chunk_op<Q, NR, 4, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else if (cnt <= 8) mg_moe_chunk_op<Q, NR, 8, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
        else               mg_moe_chunk_op<Q, NR, 16, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, beta, linBeta);
    }
}

// Instantiates moe_gate_up_<FMT>_kernel, moe_down_<FMT>_kernel and moe_gate_up_situ_<FMT>_kernel (SiTU activation, beta and linBeta after matBytes) for quant traits TRAITS with NR rows per simdgroup. Gate/up: x [nTok, inDim=hidden] -> out [nTok*topK, outDim=interm]; down: x = that activation -> out y [nTok*topK, outDim=hidden].
// Arguments of each kernel: x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok*topK, inDim] activations); table: [units] mg_moe_unit device addresses of expert units (gate | up | down matrices back to back, matBytes each); counts: [256] i32 pairs per expert; pairs: [256, nTok] i32 pair ids per expert; active: [256] i32 active expert list; nActive: [1] i32 active expert count; out: f32 [nTok*topK, outDim] write; nTok: token count; inDim: input width; outDim: output width; topK: experts per token; matBytes: bytes of one expert matrix.
// Launch: 2D, (ceil(outDim / (2*NR)), maxActive) threadgroups of 64 threads.
#define MG_MOE_DEFINE_EXPERT_KERNELS(FMT, TRAITS, NR)                                                  \
kernel void moe_gate_up_##FMT##_kernel(                                                             \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],                   \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    constant uint32_t& matBytes [[buffer(11)]],                                                     \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                                            \
    uint lane [[thread_index_in_simdgroup]]                                                         \
) {                                                                                                 \
    mg_moe_expert_entry<TRAITS, NR, true>(x, table, counts, pairs, active, nActive, out,            \
        nTok, inDim, outDim, topK, matBytes, tgp, simdGroupId, lane, 0.0f, 0.0f);                   \
}                                                                                                   \
kernel void moe_down_##FMT##_kernel(                                                                \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],                   \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    constant uint32_t& matBytes [[buffer(11)]],                                                     \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                                            \
    uint lane [[thread_index_in_simdgroup]]                                                         \
) {                                                                                                 \
    mg_moe_expert_entry<TRAITS, NR, false>(x, table, counts, pairs, active, nActive, out,           \
        nTok, inDim, outDim, topK, matBytes, tgp, simdGroupId, lane, 0.0f, 0.0f);                   \
}                                                                                                   \
kernel void moe_gate_up_situ_##FMT##_kernel(                                                        \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],             \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    constant uint32_t& matBytes [[buffer(11)]],                                                     \
    constant float& beta [[buffer(12)]], constant float& linBeta [[buffer(13)]],                    \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                                            \
    uint lane [[thread_index_in_simdgroup]]                                                         \
) {                                                                                                 \
    mg_moe_expert_entry<TRAITS, NR, true>(x, table, counts, pairs, active, nActive, out,            \
        nTok, inDim, outDim, topK, matBytes, tgp, simdGroupId, lane, beta, linBeta);                \
}

MG_MOE_DEFINE_EXPERT_KERNELS(q4_1, mg_gemv_q4_1, 2)

// T3_2 scale of every grid code: 0 for code 0, else fp32(2^((k - 328) / 32)) (backend.T3_2Grid).
constant float mg_t3_2_grid[256] = {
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

// The five trits of every T3_2 code byte b, which holds them as ceil(256 q / 3^5): digit n (0 most significant),
// ((b * 3^n) & 255) * 3 >> 8, in bits 2n..2n+1. One table read replaces five multiply-and-shift digit extractions,
// which made the T3_2 kernels ALU bound.
constant ushort mg_t3_2_trits[256] = {
    0x000, 0x000, 0x100, 0x200, 0x040, 0x140, 0x240, 0x080, 0x180, 0x280, 0x010, 0x110, 0x210, 0x050, 0x150, 0x250,
    0x090, 0x190, 0x290, 0x020, 0x020, 0x120, 0x220, 0x060, 0x160, 0x260, 0x0A0, 0x1A0, 0x2A0, 0x004, 0x104, 0x204,
    0x044, 0x144, 0x244, 0x084, 0x184, 0x284, 0x014, 0x114, 0x114, 0x214, 0x054, 0x154, 0x254, 0x094, 0x194, 0x294,
    0x024, 0x124, 0x224, 0x064, 0x164, 0x264, 0x0A4, 0x1A4, 0x2A4, 0x008, 0x108, 0x208, 0x208, 0x048, 0x148, 0x248,
    0x088, 0x188, 0x288, 0x018, 0x118, 0x218, 0x058, 0x158, 0x258, 0x098, 0x198, 0x298, 0x028, 0x128, 0x228, 0x228,
    0x068, 0x168, 0x268, 0x0A8, 0x1A8, 0x2A8, 0x001, 0x101, 0x201, 0x041, 0x141, 0x241, 0x081, 0x181, 0x281, 0x011,
    0x111, 0x211, 0x051, 0x051, 0x151, 0x251, 0x091, 0x191, 0x291, 0x021, 0x121, 0x221, 0x061, 0x161, 0x261, 0x0A1,
    0x1A1, 0x2A1, 0x005, 0x105, 0x205, 0x045, 0x145, 0x145, 0x245, 0x085, 0x185, 0x285, 0x015, 0x115, 0x215, 0x055,
    0x155, 0x255, 0x095, 0x195, 0x295, 0x025, 0x125, 0x225, 0x065, 0x165, 0x165, 0x265, 0x0A5, 0x1A5, 0x2A5, 0x009,
    0x109, 0x209, 0x049, 0x149, 0x249, 0x089, 0x189, 0x289, 0x019, 0x119, 0x219, 0x059, 0x159, 0x259, 0x259, 0x099,
    0x199, 0x299, 0x029, 0x129, 0x229, 0x069, 0x169, 0x269, 0x0A9, 0x1A9, 0x2A9, 0x002, 0x102, 0x202, 0x042, 0x142,
    0x242, 0x082, 0x082, 0x182, 0x282, 0x012, 0x112, 0x212, 0x052, 0x152, 0x252, 0x092, 0x192, 0x292, 0x022, 0x122,
    0x222, 0x062, 0x162, 0x262, 0x0A2, 0x0A2, 0x1A2, 0x2A2, 0x006, 0x106, 0x206, 0x046, 0x146, 0x246, 0x086, 0x186,
    0x286, 0x016, 0x116, 0x216, 0x056, 0x156, 0x256, 0x096, 0x196, 0x196, 0x296, 0x026, 0x126, 0x226, 0x066, 0x166,
    0x266, 0x0A6, 0x1A6, 0x2A6, 0x00A, 0x10A, 0x20A, 0x04A, 0x14A, 0x24A, 0x08A, 0x18A, 0x28A, 0x28A, 0x01A, 0x11A,
    0x21A, 0x05A, 0x15A, 0x25A, 0x09A, 0x19A, 0x29A, 0x02A, 0x12A, 0x22A, 0x06A, 0x16A, 0x26A, 0x0AA, 0x1AA, 0x2AA,
};

// T3_2 GEMV traits for mg_moe_chunk_op: a 512-weight block of four 128-weight sub-blocks; lane il decodes chunk il % 4 of
// sub-block il / 4 (32 weights). Weight 4i + l of a chunk is digit i of qs[4c + l] for i < 5, weights 20..23 and 28 are
// the digits of qs[16 + 2c], 24..27 and 29 those of qs[17 + 2c], 30 and 31 digits 2(c % 2) and 2(c % 2) + 1 of the qh
// byte. frag packs the chunk's trits byte by byte (mg_t3_2_trits) once per block, reused by every pair of a chunk;
// stage puts the activations in the same byte order and keeps their sum, so the dot is sum(t * y) - sum(y).
// Per-thread helpers, no launch geometry.
struct mg_gemv_t3_2 {
    constant static constexpr int ELEMS = 512;
    constant static constexpr int BYTES = 108;
    constant static constexpr int LANES = 16;
    struct Stage { float y[32]; float sumy; };
    static void stage(device const float* xb, uint il, thread Stage& s) {
        device const float4* yb = (device const float4*)(xb + 128u * (il / 4u) + 32u * (il % 4u));
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = yb[i];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
#pragma unroll
            for (int i = 0; i < 5; ++i) s.y[5 * l + i] = v[i][l];
            s.y[20 + l] = v[5][l];
            s.y[25 + l] = v[6][l];
        }
        s.y[24] = v[7][0];
        s.y[29] = v[7][1];
        s.y[30] = v[7][2];
        s.y[31] = v[7][3];
        float4 t = v[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) t += v[i];
        s.sumy = (t.x + t.y) + (t.z + t.w);
    }
    struct Frag { float d; uint t0; uint t1; uint t2; };
    static Frag frag(device const uchar* blk, uint il) {
        const uint s = il / 4u, c = il % 4u;
        device const uchar* qs = blk + 12u + 24u * s;
        Frag f;
        f.d = mg_t3_2_grid[blk[s]];
        f.t0 = (uint)mg_t3_2_trits[qs[4u * c]] | ((uint)mg_t3_2_trits[qs[4u * c + 1u]] << 10) | ((uint)mg_t3_2_trits[qs[4u * c + 2u]] << 20);
        f.t1 = (uint)mg_t3_2_trits[qs[4u * c + 3u]] | ((uint)mg_t3_2_trits[qs[16u + 2u * c]] << 10) | ((uint)mg_t3_2_trits[qs[17u + 2u * c]] << 20);
        f.t2 = ((uint)mg_t3_2_trits[blk[4u + 2u * s + (c >> 1)]] >> (4u * (c & 1u))) & 0xFu;
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 15; ++j) {
            a0 += (float)((f.t0 >> (2u * (uint)j)) & 3u) * s.y[j];
            a1 += (float)((f.t1 >> (2u * (uint)j)) & 3u) * s.y[15 + j];
        }
        a0 += (float)(f.t2 & 3u) * s.y[30];
        a1 += (float)(f.t2 >> 2) * s.y[31];
        return f.d * ((a0 + a1) - s.sumy);
    }
};

// The first three base-5 digits of a P5_1 code byte g (t = 5g, digit = t >> 8, g = t & 255), digit n in bits 3n..3n+2:
// one table read replaces three multiply-and-shift steps, which made the grouped P5_1 weight-tile loader ALU bound.
constant ushort mg_p5_1_digits[256] = {
    0x000, 0x000, 0x000, 0x040, 0x040, 0x080, 0x080, 0x0C0, 0x0C0, 0x100, 0x100, 0x008, 0x008, 0x048, 0x048, 0x088,
    0x088, 0x0C8, 0x0C8, 0x108, 0x108, 0x010, 0x010, 0x050, 0x050, 0x090, 0x090, 0x0D0, 0x0D0, 0x110, 0x110, 0x018,
    0x018, 0x058, 0x058, 0x098, 0x098, 0x0D8, 0x0D8, 0x118, 0x118, 0x020, 0x020, 0x020, 0x060, 0x060, 0x0A0, 0x0A0,
    0x0E0, 0x0E0, 0x120, 0x120, 0x001, 0x001, 0x041, 0x041, 0x081, 0x081, 0x0C1, 0x0C1, 0x101, 0x101, 0x009, 0x009,
    0x049, 0x049, 0x089, 0x089, 0x0C9, 0x0C9, 0x109, 0x109, 0x011, 0x011, 0x051, 0x051, 0x091, 0x091, 0x0D1, 0x0D1,
    0x111, 0x111, 0x019, 0x019, 0x059, 0x059, 0x059, 0x099, 0x099, 0x0D9, 0x0D9, 0x119, 0x119, 0x021, 0x021, 0x061,
    0x061, 0x0A1, 0x0A1, 0x0E1, 0x0E1, 0x121, 0x121, 0x002, 0x002, 0x042, 0x042, 0x082, 0x082, 0x0C2, 0x0C2, 0x102,
    0x102, 0x00A, 0x00A, 0x04A, 0x04A, 0x08A, 0x08A, 0x0CA, 0x0CA, 0x10A, 0x10A, 0x012, 0x012, 0x052, 0x052, 0x092,
    0x092, 0x092, 0x0D2, 0x0D2, 0x112, 0x112, 0x01A, 0x01A, 0x05A, 0x05A, 0x09A, 0x09A, 0x0DA, 0x0DA, 0x11A, 0x11A,
    0x022, 0x022, 0x062, 0x062, 0x0A2, 0x0A2, 0x0E2, 0x0E2, 0x122, 0x122, 0x003, 0x003, 0x043, 0x043, 0x083, 0x083,
    0x0C3, 0x0C3, 0x103, 0x103, 0x00B, 0x00B, 0x04B, 0x04B, 0x08B, 0x08B, 0x0CB, 0x0CB, 0x0CB, 0x10B, 0x10B, 0x013,
    0x013, 0x053, 0x053, 0x093, 0x093, 0x0D3, 0x0D3, 0x113, 0x113, 0x01B, 0x01B, 0x05B, 0x05B, 0x09B, 0x09B, 0x0DB,
    0x0DB, 0x11B, 0x11B, 0x023, 0x023, 0x063, 0x063, 0x0A3, 0x0A3, 0x0E3, 0x0E3, 0x123, 0x123, 0x004, 0x004, 0x044,
    0x044, 0x084, 0x084, 0x0C4, 0x0C4, 0x104, 0x104, 0x104, 0x00C, 0x00C, 0x04C, 0x04C, 0x08C, 0x08C, 0x0CC, 0x0CC,
    0x10C, 0x10C, 0x014, 0x014, 0x054, 0x054, 0x094, 0x094, 0x0D4, 0x0D4, 0x114, 0x114, 0x01C, 0x01C, 0x05C, 0x05C,
    0x09C, 0x09C, 0x0DC, 0x0DC, 0x11C, 0x11C, 0x024, 0x024, 0x064, 0x064, 0x0A4, 0x0A4, 0x0E4, 0x0E4, 0x124, 0x124,
};

// P5_1 GEMV traits for mg_moe_chunk_op: a 128-weight block; lane il decodes chunk il (32 weights) from its code bytes A,
// B and its 12 bits of the pair field, each byte a base-5 fraction read digit by digit.
// Per-thread helpers, no launch geometry.
struct mg_gemv_p5_1 {
    constant static constexpr int ELEMS = 128;
    constant static constexpr int BYTES = 40;
    constant static constexpr int LANES = 4;
    struct Stage { float y[32]; };
    static void stage(device const float* xb, uint il, thread Stage& s) {
        device const float* yb = xb + 32u * il;
#pragma unroll
        for (int r = 0; r < 32; ++r) s.y[r] = yb[r];
    }
    struct Frag { float d; uint a[4]; uint b[4]; uint h; };
    static Frag frag(device const uchar* blk, uint il) {
        Frag f;
        f.d = mg_half_to_float((ushort)(blk[38] | ((ushort)blk[39] << 8)));
#pragma unroll
        for (int j = 0; j < 4; ++j) { f.a[j] = blk[8u * il + (uint)j]; f.b[j] = blk[8u * il + 4u + (uint)j]; }
        ulong h = 0;
#pragma unroll
        for (int i = 0; i < 6; ++i) h |= (ulong)blk[32 + i] << (8 * i);
        f.h = (uint)((h >> (12u * il)) & 0xFFFu);
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint g = f.a[j] & 0xFEu;
#pragma unroll
            for (int n = 0; n < 3; ++n) { const uint t = 5u * g; acc += (float)((int)(t >> 8) - 2) * s.y[4 * n + j]; g = t & 0xFFu; }
            g = f.b[j] & 0xFEu;
#pragma unroll
            for (int n = 0; n < 3; ++n) { const uint t = 5u * g; acc += (float)((int)(t >> 8) - 2) * s.y[12 + 4 * n + j]; g = t & 0xFFu; }
            g = ((f.a[j] & 1u) | ((f.b[j] & 1u) << 1) | (((f.h >> (3u * (uint)j)) & 7u) << 2)) << 3;
#pragma unroll
            for (int n = 0; n < 2; ++n) { const uint t = 5u * g; acc += (float)((int)(t >> 8) - 2) * s.y[24 + 4 * n + j]; g = t & 0xFFu; }
        }
        return f.d * acc;
    }
};

// Shared body of the moe_gate_up_<FMT> / moe_down_<FMT> kernels over tiered units (backend.MoETierUnit): as
// mg_moe_expert_entry, but the unit header places the matrices and an expert whose projection is not stored in format
// FMTID is left to the kernel of its format.
// x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK: as mg_moe_expert_entry; tgp, simdGroupId, lane: threadgroup position, simdgroup index, lane.
// Launch: 2D, (ceil(outDim / (2*NR)), maxActive) threadgroups of 64 threads; threadgroups past nActive exit.
template <typename Q, int NR, bool GATEUP, uint FMTID>
inline void mg_moe_tier_entry(
    device const float* x, device const mg_moe_unit* table, device const int* counts, device const int* pairs,
    device const int* active, device const int* nActive, device float* out,
    uint nTok, uint inDim, uint outDim, uint topK, uint2 tgp, uint simdGroupId, uint lane
) {
    const int ae = (int)tgp.y;
    if (ae >= *nActive) return;
    const int e = active[ae];
    const int n = counts[e];
    if (n <= 0) return;
    device const uchar* unit = table[e].p;
    device const uint* hdr = (device const uint*)unit;
    if (hdr[GATEUP ? 0 : 1] != FMTID) return;
    const int firstRow = (int)(tgp.x * (2u * (uint)NR) + simdGroupId * (uint)NR);
    if (firstRow >= (int)outDim) return;
    device const uchar* w0 = GATEUP ? (unit + 16) : (unit + hdr[3]);
    device const uchar* w1 = GATEUP ? (unit + hdr[2]) : w0;
    device const int* myPairs = pairs + (size_t)e * nTok;
    for (int c0 = 0; c0 < n; c0 += MG_MOE_CHUNK) {
        const int cnt = min(MG_MOE_CHUNK, n - c0);
        if (cnt <= 1)      mg_moe_chunk_op<Q, NR, 1, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
        else if (cnt <= 4) mg_moe_chunk_op<Q, NR, 4, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
        else               mg_moe_chunk_op<Q, NR, 16, GATEUP>(x, w0, w1, out, myPairs, n, c0, (int)inDim, (int)outDim, (int)topK, firstRow, lane, 0.0f, 0.0f);
    }
}

// Instantiates moe_gate_up_<FMT>_kernel and moe_down_<FMT>_kernel over tiered units for the matrices of format FMTID
// (its backend.QuantType) with quant traits TRAITS.
// Arguments of each kernel: x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK: as moe_gate_up_q4_1_kernel without matBytes.
// Launch: 2D, (ceil(outDim / 4), maxActive) threadgroups of 64 threads.
#define MG_MOE_DEFINE_TIER_KERNELS(FMT, TRAITS, FMTID)                                                \
kernel void moe_gate_up_##FMT##_kernel(                                                             \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],             \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                                            \
    uint lane [[thread_index_in_simdgroup]]                                                         \
) {                                                                                                 \
    mg_moe_tier_entry<TRAITS, 2, true, FMTID>(x, table, counts, pairs, active, nActive, out,       \
        nTok, inDim, outDim, topK, tgp, simdGroupId, lane);                                         \
}                                                                                                   \
kernel void moe_down_##FMT##_kernel(                                                                \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],             \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                                            \
    uint lane [[thread_index_in_simdgroup]]                                                         \
) {                                                                                                 \
    mg_moe_tier_entry<TRAITS, 2, false, FMTID>(x, table, counts, pairs, active, nActive, out,      \
        nTok, inDim, outDim, topK, tgp, simdGroupId, lane);                                         \
}

MG_MOE_DEFINE_TIER_KERNELS(t3_2, mg_gemv_t3_2, 67u)
MG_MOE_DEFINE_TIER_KERNELS(p5_1, mg_gemv_p5_1, 64u)

// Combines expert outputs: out[t,h] = hidden[t,h] + (hasShared ? shared[t,h] : 0) + sum_k wts[t*topK+k] * y[(t*topK+k)*H + h].
// y: [nTok*topK, H] f32 read; wts: [nTok*topK] f32 read; shared: [nTok, H] f32 read (used when hasShared); hidden: [nTok, H] f32 read; out: [nTok, H] f32 write; nTok: token count; H: hidden width; topK: experts per token; hasShared: nonzero adds the shared-expert output.
// Launch: 2D, (ceil(H / tgSize), nTok), one thread per output element.
kernel void moe_combine_kernel(
    device const float* y [[buffer(0)]],
    device const float* wts [[buffer(1)]],
    device const float* shared [[buffer(2)]],
    device const float* hidden [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint32_t& nTok [[buffer(5)]],
    constant uint32_t& H [[buffer(6)]],
    constant uint32_t& topK [[buffer(7)]],
    constant uint32_t& hasShared [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint h = gid.x;
    const uint t = gid.y;
    if (t >= nTok || h >= H) return;
    float acc = hidden[(size_t)t * H + h];
    if (hasShared) acc += shared[(size_t)t * H + h];
    for (uint k = 0; k < topK; ++k) {
        acc += wts[t * topK + k] * y[(size_t)(t * topK + k) * H + h];
    }
    out[(size_t)t * H + h] = acc;
}
