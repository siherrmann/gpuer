#include <metal_stdlib>
using namespace metal;

// Grouped-GEMM form of the routed-expert projections, for a prefill tile.
//
// quantization_moe.metal's moe_gate_up / moe_down are the DECODE form: one thread owns one output row and
// dot-products it against up to MG_MOE_CHUNK pairs at a time, re-reading that row's weights once per chunk. That is
// the right shape for one token, and platform/metal/driverCaps.go used to report no grouped-GEMM family at all, so
// core/engine/compile emitted the decode form for prefill tiles too -- correct, but measured on Inkling 2 Mini
// (hidden 2304, expert intermediate 576, 128 experts, top-8) at a 128-row tile: moe_gate_up 11.9 ms and
// moe_down 13.4 ms, 25.3 ms per layer visit, which over 48 visits and 17 tiles was about 45% of a 46 s prefill --
// at ~8 GB/s and ~200 GFLOP/s, roughly 3% of what the device can do on either axis.
//
// This form instead gives a threadgroup one expert and 64 of its output rows, and walks that expert's OWN pair list
// in tiles of M. Per (output-row tile, pair tile) the weights are staged once into threadgroup memory and the math
// runs on the simdgroup matrix units, so the pair tile sets the arithmetic intensity: the decode form re-reads a
// row's weights ceil(n / 16) times for an expert with n pairs, this one ceil(n / M).
//
// RANGE: the tiles are fp16 (MG_GEMM_T), so an individual activation over 65504 reaches the matrix units as inf.
// The products accumulate in fp32, so only a single element that large breaks it, not a long dot product -- but it
// is a real limit and the ROCm kernel next door chose bf16 over fp16 for exactly this ("bf16 keeps fp32 range;
// fp16 overflows on real expert activations", platform/rocm/shaders/moe.hip). It is kept here because fp16 buys
// three more mantissa bits, because Inkling 2's SiTU bounds the down projection's input by beta * linBeta by
// construction, and because the one real checkpoint available generated the same tokens through this form as
// through the decode form. A model whose gate/up output is unbounded (plain SwiGLU) and genuinely large is the
// case to watch; moeGroupedLargeActivations in tests/shaders pins the range that does work.
//
// It deliberately reuses quantization.metal's mg_gemm_load_wtile for the q4_1 weight tile -- the same dequantiser the
// prefill GEMM is validated against -- and stores it in the same blocked 8x8 layout (mg_gemm_store_wtile_blk), so the
// only new addressing here is the GATHER on both other sides: activation rows come through the pair list (a gate/up
// pair reads its token's hidden row, a down pair its own activation row) and outputs scatter back to out[pair, row].
// Hence the fragments cannot be stored straight to device memory the way mg_gemm_mma_k does; they go through a
// per-simdgroup scratch tile and are written element-wise with the pair's own row.
//
// The tiered expert units of quantization_moe.metal (t3_2, p5_1) take the same body with their own weight-tile
// loader (mg_moeg_w_t3_2, mg_moeg_w_p5_1): only the dequantiser and where the unit header puts the matrices differ.
// Their pair-count crossovers against the decode form are backend.MoETierGroupedMinPairs.
//
// The tile is MG_MMA_NR0 (64) output rows x M pairs x MG_MMA_NK (32) k, one threadgroup of 256 threads = 8
// simdgroups. Simdgroup s owns NF 8-row weight fragments and M / 8 / NF pair fragments (mg_moeg_expert): gate/up
// (NF 1, M 16) keeps 2 + 2 accumulators, one per pair fragment and matrix, down (NF 2, M 32) 4.

// Threads per threadgroup, a constant rather than a [[threads_per_threadgroup]] input: MSL wants every
// grid-dimension input of a kernel to have the same width, and the launch is 2D (expert, output-row tile), so
// asking for the count as a scalar next to a uint2 threadgroup position does not compile. The weight-tile loaders
// need exactly this many threads to cover their tile, which is why the launch contract fixes it.
#define MG_MOEG_THREADS 256

// Activations per thread of one M x MG_MMA_NK activation tile, and threads per pair row.
#define MG_MOEG_AV(M) ((M) * MG_MMA_NK / MG_MOEG_THREADS)
#define MG_MOEG_TPR(M) (MG_MMA_NK / MG_MOEG_AV(M))

// Row of pair row ml of the tile at p0 (gate/up: the token's hidden row, which topK pairs share; down: the pair's own
// row), or null past the expert's count. Resolved once per pair tile, so the k loop does not re-read the pair list.
// x: f32 activations (gate/up: [nTok, inDim] hidden rows; down: [nTok * topK, inDim] pair rows); myPairs: this
// expert's pair ids; p0: first pair of the tile; ml: pair row in the tile; nPairs: pairs of this expert; inDim: input
// width; topK: experts per token.
// Per-thread helper, no launch geometry.
template <bool GATEUP>
inline device const float* mg_moeg_arow(device const float* x, device const int* myPairs, int p0, int ml, int nPairs, int inDim, int topK) {
    if (p0 + ml >= nPairs) return nullptr;
    const int pair = myPairs[p0 + ml];
    const size_t row = GATEUP ? (size_t)(pair / topK) : (size_t)pair;
    return x + row * (size_t)inDim;
}

// Loads thread lid's MG_MOEG_AV(M) consecutive activations of one M x MG_MMA_NK tile: pair row lid / MG_MOEG_TPR(M),
// k from kBase + (lid % MG_MOEG_TPR(M)) * MG_MOEG_AV(M), zero for a pair past the expert's count (xr null) or a k
// past inDim, so the fragment stays valid.
// xr: the thread's pair row (mg_moeg_arow); av: the activations; kBase: first k; inDim: input width; lid: thread index.
// Per-thread helper of the 256 threads of a threadgroup.
template <int M>
inline void mg_moeg_load_atile(device const float* xr, thread MG_GEMM_T* av, int kBase, int inDim, uint lid) {
    constexpr int AV = MG_MOEG_AV(M);
    const int k0 = kBase + (int)(lid % (uint)MG_MOEG_TPR(M)) * AV;
    if (xr != nullptr && k0 + AV <= inDim) {
#pragma unroll
        for (int t = 0; t < AV; t++) av[t] = (MG_GEMM_T)xr[k0 + t];
    } else {
#pragma unroll
        for (int t = 0; t < AV; t++) av[t] = (MG_GEMM_T)((xr != nullptr && k0 + t < inDim) ? xr[k0 + t] : 0.0f);
    }
}

// Stores the activations mg_moeg_load_atile gave thread lid into the blocked activation tile sb: 8x8 blocks of 64
// contiguous elements, block (m / 8, k / 8) at (m / 8 * NK / 8 + k / 8) * 64, row-major inside (as
// mg_gemm_store_atile_blk), so a fragment load reads 128 contiguous bytes.
// av: the thread's activations; sb: threadgroup tile; lid: thread index.
// Per-thread helper of the 256 threads of a threadgroup.
template <int M>
inline void mg_moeg_store_atile(thread const MG_GEMM_T* av, threadgroup MG_GEMM_T* sb, uint lid) {
    constexpr int AV = MG_MOEG_AV(M);
    const uint m = lid / (uint)MG_MOEG_TPR(M);
    const uint k = (lid % (uint)MG_MOEG_TPR(M)) * (uint)AV;
    threadgroup MG_GEMM_T* dst = sb + (size_t)(((m >> 3) * (MG_MMA_NK / 8) + (k >> 3)) * 64u + (m & 7u) * 8u + (k & 7u));
#pragma unroll
    for (int t = 0; t < AV; t++) dst[t] = av[t];
}

// One k-step of the tile: accumulates sa (weights) x sb (activations), both blocked (mg_gemm_store_wtile_blk,
// mg_moeg_store_atile), into this simdgroup's MF * NF fragments: NF weight fragments (8 output rows each) reused by MF
// pair fragments, so a k-step is MF * NF MMAs over MF + NF threadgroup loads (twice the weight loads and MMAs for TWO).
// acc, acc2: this simdgroup's fragments of each matrix, [mm * NF + nn] (acc2 unread unless TWO); sa, sa2, sb: the
// staged weight tiles and the activation tile; nIdx, mIdx: this simdgroup's block (weight fragments nIdx * NF + nn,
// pair fragments mIdx * MF + mm); nf: how many of its MF pair fragments hold a pair of the expert. A simdgroup whose
// fragments are all padding past the expert's count (never stored) skips its MMAs: an expert with few pairs would
// otherwise spend most of the matrix-unit time on zeros.
// Launch: called by every lane of one simdgroup.
template <int MF, int NF, bool TWO>
inline void mg_moeg_mma(
    thread simdgroup_float8x8* acc, thread simdgroup_float8x8* acc2,
    threadgroup const MG_GEMM_T* sa, threadgroup const MG_GEMM_T* sa2, threadgroup const MG_GEMM_T* sb,
    uint nIdx, uint mIdx, int nf
) {
    if (nf <= 0) return;
    threadgroup const MG_GEMM_T* saN = sa + (size_t)nIdx * NF * 64;
    threadgroup const MG_GEMM_T* sa2N = sa2 + (size_t)nIdx * NF * 64;
    threadgroup const MG_GEMM_T* sbM = sb + (size_t)mIdx * (size_t)MF * (MG_MMA_NK / 8) * 64;
#pragma unroll
    for (int ik = 0; ik < MG_MMA_NK / 8; ik++) {
        MG_GEMM_F8 fW[NF], fV[NF];
#pragma unroll
        for (int nn = 0; nn < NF; nn++) {
            simdgroup_load(fW[nn], saN + (size_t)ik * (MG_MMA_NR0 / 8) * 64 + nn * 64, 8, ulong2(0, 0), true);
            if (TWO) simdgroup_load(fV[nn], sa2N + (size_t)ik * (MG_MMA_NR0 / 8) * 64 + nn * 64, 8, ulong2(0, 0), true);
        }
#pragma unroll
        for (int mm = 0; mm < MF; mm++) {
            // One activation fragment feeds both matrices, which is the point of staging them together.
            MG_GEMM_F8 fA;
            simdgroup_load(fA, sbM + (size_t)(mm * (MG_MMA_NK / 8) + ik) * 64, 8);
#pragma unroll
            for (int nn = 0; nn < NF; nn++) {
                simdgroup_multiply_accumulate(acc[mm * NF + nn], fA, fW[nn], acc[mm * NF + nn]);
                if (TWO) simdgroup_multiply_accumulate(acc2[mm * NF + nn], fA, fV[nn], acc2[mm * NF + nn]);
            }
        }
    }
}

// Weight-tile loader of the q4_1 units: quantization.metal's prefill dequantiser, so the tile matches the one the
// prefill GEMM is validated against. numSB only matters to its K-quant branches; the q4_1 branch takes its row stride
// from inDim.
// w: the matrix; wv: thread lid's eight weights, row nBase + lid / 4, k from kBase + (lid % 4) * 8 (the layout
// mg_gemm_store_wtile_blk stores); nBase: first output row; kBase: first k; inDim, outDim: matrix shape; lid: thread
// index.
// Per-thread helper of the 256 threads of a threadgroup.
struct mg_moeg_w_q4_1 {
    static void load(device const uchar* w, thread MG_GEMM_T* wv, int nBase, int kBase, int inDim, int outDim, uint lid) {
        mg_gemm_load_wtile(9, w, wv, nBase, 0, 0, kBase, (inDim + 255) / 256, inDim, outDim, lid);
    }
};

// Weight-tile loader of T3_2 matrices: thread lid decodes weights kk..kk+7 of row nBase + lid / 4 (kk = 8 * (lid % 4)).
// kBase is a multiple of 32, so the eight weights lie in one 32-weight chunk c. The layout is tritChunk's in
// platform/cpu/math/kernels_moe_tier.go -- weight 4i + l is qs[4c + l] digit i for i < 5, qs[16 + 2c + i - 5] digit l
// for i = 5, 6, and for i = 7 qs[16 + 2c + l] digit 4 (l < 2) or qh digit 2(c % 2) + l - 2 -- so column l's eight
// trits (weights l, 4 + l, ..., 28 + l) are packed into col[l] from the byte table mg_t3_2_trits, and every thread
// reads its weights out of them with the same code, whichever quarter of the chunk it has.
// Arguments as mg_moeg_w_q4_1::load.
// Per-thread helper of the 256 threads of a threadgroup.
struct mg_moeg_w_t3_2 {
    static void load(device const uchar* w, thread MG_GEMM_T* wv, int nBase, int kBase, int inDim, int outDim, uint lid) {
        const int n = nBase + (int)(lid >> 2);
        const int kk = (int)((lid & 3u) * 8u);
        if (n >= outDim) {
            for (int t = 0; t < 8; t++) wv[t] = (MG_GEMM_T)0.0f;
        } else {
            const int k = kBase + kk;
            device const uchar* blk = w + (size_t)n * (size_t)(inDim / 512 * 108) + (size_t)(k / 512) * 108;
            const uint s = (uint)(k % 512) / 128u, c = (uint)(k % 128) / 32u;
            const float d = mg_t3_2_grid[blk[s]];
            device const uchar* qs = blk + 12u + 24u * s;
            const uint lx0 = mg_t3_2_trits[qs[16u + 2u * c]], lx1 = mg_t3_2_trits[qs[17u + 2u * c]];
            const uint lsh = (uint)mg_t3_2_trits[blk[4u + 2u * s + (c >> 1)]] >> (4u * (c & 1u));
            uint col[4];
#pragma unroll
            for (int l = 0; l < 4; l++) {
                const uint t7 = (l == 0) ? (lx0 >> 8) : (l == 1) ? (lx1 >> 8) : (lsh >> (2 * (l - 2)));
                col[l] = (uint)mg_t3_2_trits[qs[4u * c + (uint)l]] | (((lx0 >> (2 * l)) & 3u) << 10) |
                         (((lx1 >> (2 * l)) & 3u) << 12) | ((t7 & 3u) << 14);
            }
            const uint i0 = (uint)kk / 4u;
#pragma unroll
            for (int t = 0; t < 8; t++) {
                const uint q = (col[t & 3] >> (2u * (i0 + (uint)(t >> 2)))) & 3u;
                wv[t] = (MG_GEMM_T)((float)((int)q - 1) * d);
            }
        }
    }
};

// Weight-tile loader of P5_1 matrices, laid out as mg_moeg_w_t3_2's. Weight 4i + j of chunk c is digit i of A = qs[8c + j]
// (i < 3), digit i - 3 of B = qs[8c + 4 + j] (i < 6), or digit i - 6 of the field built from both low bits and bits
// 12c + 3j of qs[32..37] (dequantP5_1 in platform/cpu/math/kernels_moe_tier.go), each byte a base-5 fraction; column j's
// eight digits are packed into col[j] from the byte table mg_p5_1_digits.
// Arguments as mg_moeg_w_q4_1::load.
// Per-thread helper of the 256 threads of a threadgroup.
struct mg_moeg_w_p5_1 {
    static void load(device const uchar* w, thread MG_GEMM_T* wv, int nBase, int kBase, int inDim, int outDim, uint lid) {
        const int n = nBase + (int)(lid >> 2);
        const int kk = (int)((lid & 3u) * 8u);
        if (n >= outDim) {
            for (int t = 0; t < 8; t++) wv[t] = (MG_GEMM_T)0.0f;
        } else {
            const int k = kBase + kk;
            device const uchar* blk = w + (size_t)n * (size_t)(inDim / 128 * 40) + (size_t)(k / 128) * 40;
            const uint c = (uint)(k % 128) / 32u;
            const float d = mg_half_to_float((ushort)(blk[38] | ((ushort)blk[39] << 8)));
            ulong h = 0;
            for (int i = 0; i < 6; ++i) h |= (ulong)blk[32 + i] << (8 * i);
            const uint hf = (uint)((h >> (12u * c)) & 0xFFFu);
            uint col[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const uint a = blk[8u * c + (uint)j], b = blk[8u * c + 4u + (uint)j];
                const uint g = ((a & 1u) | ((b & 1u) << 1) | (((hf >> (3u * (uint)j)) & 7u) << 2)) << 3;
                col[j] = (uint)mg_p5_1_digits[a & 0xFEu] | ((uint)mg_p5_1_digits[b & 0xFEu] << 9) | (((uint)mg_p5_1_digits[g] & 0x3Fu) << 18);
            }
            const uint i0 = (uint)kk / 4u;
#pragma unroll
            for (int t = 0; t < 8; t++) {
                const uint q = (col[t & 3] >> (3u * (i0 + (uint)(t >> 2)))) & 7u;
                wv[t] = (MG_GEMM_T)((float)((int)q - 2) * d);
            }
        }
    }
};

// Grouped-GEMM body of one expert's projection: threadgroup x takes output rows [x * MG_MMA_NR0, +MG_MMA_NR0) of
// expert e, and walks that expert's pairs in tiles of M. The caller has resolved the expert and its matrices.
// x, pairs, out, nTok, inDim, outDim, topK: as the decode kernels; e, n: the expert and its pair count; w0, w1: the gate
// and up matrices (gate/up) or the down matrix twice; W: the weight-tile loader of their format;
// NF: weight fragments per simdgroup, 1 for gate/up (one pair tile of 16 makes 2 pair fragments, so 8 simdgroups x 1
// row fragment cover the tile and each keeps 2 + 2 accumulators; NF 2 measured 4-6% slower) and 2 for down (NF 1
// measured within 3%); tgx, simdId, lane, lid: launch ids; sa, sa2, sb: the gate (or down) weight tile, the up weight
// tile (unread unless GATEUP) and the activation tile; beta, linBeta: SiTU caps. The store scratch (2 * 64 floats per simdgroup: the gate
// fragment and the up fragment) is sa itself, free once a pair tile's k loop is done.
// Launch: see MG_MOEG_DEFINE_KERNELS.
template <int M, int NF, bool GATEUP, typename W>
inline void mg_moeg_expert(
    device const float* x, device const int* pairs, device float* out,
    uint nTok, uint inDim, uint outDim, uint topK, int e, int n,
    device const uchar* w0, device const uchar* w1,
    uint tgx, uint simdId, uint lane, uint lid,
    threadgroup MG_GEMM_T* sa, threadgroup MG_GEMM_T* sa2, threadgroup MG_GEMM_T* sb,
    float beta, float linBeta
) {
    const int nBase = (int)(tgx * (uint)MG_MMA_NR0);
    if (nBase >= (int)outDim) return;
    device const int* myPairs = pairs + (size_t)e * (size_t)nTok;

    // 8 simdgroups: (MG_MMA_NR0 / 8) / NF blocks of output rows times NF blocks of pairs
    constexpr int NB = MG_MMA_NR0 / 8 / NF;
    constexpr int MF = M / 8 / NF;
    const uint nIdx = simdId % (uint)NB;
    const uint mIdx = simdId / (uint)NB;
    threadgroup float* myG = (threadgroup float*)sa + (size_t)simdId * 128;
    threadgroup float* myU = myG + 64;

    for (int p0 = 0; p0 < n; p0 += M) {
        // accU exists only for gate/up: giving `down` a second set it never reads would double the
        // fragments this kernel keeps in registers.
        constexpr int UF = GATEUP ? MF * NF : 1;
        simdgroup_float8x8 accG[MF * NF];
        simdgroup_float8x8 accU[UF];
#pragma unroll
        for (int i = 0; i < MF * NF; i++) accG[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
        for (int i = 0; i < UF; i++) accU[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // The next k-step's weights and activations are loaded into registers while this step's MMAs run (as
        // mg_gemm_mma_k does), so the device-memory latency of a step overlaps the work of the one before instead of
        // stalling the threadgroup at the barrier.
        device const float* xr = mg_moeg_arow<GATEUP>(x, myPairs, p0, (int)(lid / (uint)MG_MOEG_TPR(M)), n, (int)inDim, (int)topK);
        MG_GEMM_T wv0[8], wv1[8], av[MG_MOEG_AV(M)];
        W::load(w0, wv0, nBase, 0, (int)inDim, (int)outDim, lid);
        if (GATEUP) W::load(w1, wv1, nBase, 0, (int)inDim, (int)outDim, lid);
        mg_moeg_load_atile<M>(xr, av, 0, (int)inDim, lid);
        const int nf = (n - p0 - (int)mIdx * MF * 8 + 7) / 8;
        for (int kBase = 0; kBase < (int)inDim; kBase += MG_MMA_NK) {
            // Both weight tiles are staged before the barrier rather than one after the other, so gate/up's shared
            // activation tile is staged once, a k-step costs two barriers instead of four, and one activation
            // fragment feeds both MMAs.
            mg_gemm_store_wtile_blk(wv0, sa, lid);
            if (GATEUP) mg_gemm_store_wtile_blk(wv1, sa2, lid);
            mg_moeg_store_atile<M>(av, sb, lid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int next = kBase + MG_MMA_NK;
            if (next < (int)inDim) {
                W::load(w0, wv0, nBase, next, (int)inDim, (int)outDim, lid);
                if (GATEUP) W::load(w1, wv1, nBase, next, (int)inDim, (int)outDim, lid);
                mg_moeg_load_atile<M>(xr, av, next, (int)inDim, lid);
            }
            // A pair tile with a single fragment of pairs takes the one-fragment MMA: a runtime test per fragment
            // inside the loop measured slower than computing the padding.
            if (MF > 1 && nf == 1) mg_moeg_mma<1, NF, GATEUP>(accG, accU, sa, sa2, sb, nIdx, mIdx * MF, nf);
            else mg_moeg_mma<MF, NF, GATEUP>(accG, accU, sa, sa2, sb, nIdx, mIdx, nf);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Scatter: every output element goes to its pair's own row, so the fragments cannot be stored straight to
        // device memory. One fragment at a time through the simdgroup's scratch, then 32 lanes write its 64 values.
        // Guarded rather than `continue`d past, so no simdgroup can skip the next tile's threadgroup barriers.
#pragma unroll
        for (int mm = 0; mm < MF && simdId < 8u; mm++) {
#pragma unroll
            for (int nn = 0; nn < NF; nn++) {
                simdgroup_store(accG[mm * NF + nn], myG, 8);
                if (GATEUP) simdgroup_store(accU[mm * NF + nn], myU, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint t = lane; t < 64u; t += 32u) {
                    const int mr = (int)(t >> 3);   // pair row inside the fragment
                    const int nc = (int)(t & 7u);   // output row inside the fragment
                    const int pIdx = p0 + ((int)mIdx * MF + mm) * 8 + mr;
                    const int row = nBase + ((int)nIdx * NF + nn) * 8 + nc;
                    if (pIdx < n && row < (int)outDim) {
                        const float g = myG[t];
                        out[(size_t)myPairs[pIdx] * (size_t)outDim + (size_t)row] =
                            GATEUP ? mg_moe_gate_act(g, myU[t], beta, linBeta) : g;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        // the next pair tile's first k-step overwrites the scratch
        if (p0 + M < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Grouped body over q4_1 units: a unit is gate | up | down, matBytes each.
// Arguments as mg_moeg_expert, with table, counts, active, nActive, matBytes as the decode kernels and tgp the
// threadgroup position (x: output-row tile, y: active expert).
// Launch: see MG_MOEG_DEFINE_KERNELS.
template <int M, bool GATEUP>
inline void mg_moeg_q4_1_entry(
    device const float* x, device const mg_moe_unit* table, device const int* counts, device const int* pairs,
    device const int* active, device const int* nActive, device float* out,
    uint nTok, uint inDim, uint outDim, uint topK, uint matBytes,
    uint2 tgp, uint simdId, uint lane, uint lid,
    threadgroup MG_GEMM_T* sa, threadgroup MG_GEMM_T* sa2, threadgroup MG_GEMM_T* sb,
    float beta, float linBeta
) {
    const int ae = (int)tgp.y;
    if (ae >= *nActive) return; // uniform per threadgroup
    const int e = active[ae];
    const int n = counts[e];
    if (n <= 0) return;
    device const uchar* unit = table[e].p;
    device const uchar* w0 = GATEUP ? unit : (unit + 2ul * (ulong)matBytes);
    device const uchar* w1 = GATEUP ? (unit + (ulong)matBytes) : w0;
    mg_moeg_expert<M, GATEUP ? 1 : 2, GATEUP, mg_moeg_w_q4_1>(x, pairs, out, nTok, inDim, outDim, topK, e, n, w0, w1,
        tgp.x, simdId, lane, lid, sa, sa2, sb, beta, linBeta);
}

// Grouped body over tiered units (backend.MoETierUnit): the header places the matrices, and an expert whose projection
// is not stored in format FMTID is left to the kernel of its format, as mg_moe_tier_entry does.
// Arguments as mg_moeg_q4_1_entry without matBytes and SiTU caps.
// Launch: see MG_MOEG_DEFINE_TIER_KERNELS.
template <int M, bool GATEUP, typename W, uint FMTID>
inline void mg_moeg_tier_entry(
    device const float* x, device const mg_moe_unit* table, device const int* counts, device const int* pairs,
    device const int* active, device const int* nActive, device float* out,
    uint nTok, uint inDim, uint outDim, uint topK,
    uint2 tgp, uint simdId, uint lane, uint lid,
    threadgroup MG_GEMM_T* sa, threadgroup MG_GEMM_T* sa2, threadgroup MG_GEMM_T* sb
) {
    const int ae = (int)tgp.y;
    if (ae >= *nActive) return; // uniform per threadgroup
    const int e = active[ae];
    const int n = counts[e];
    if (n <= 0) return;
    device const uchar* unit = table[e].p;
    device const uint* hdr = (device const uint*)unit;
    if (hdr[GATEUP ? 0 : 1] != FMTID) return;
    device const uchar* w0 = GATEUP ? (unit + 16) : (unit + hdr[3]);
    device const uchar* w1 = GATEUP ? (unit + hdr[2]) : w0;
    mg_moeg_expert<M, GATEUP ? 1 : 2, GATEUP, W>(x, pairs, out, nTok, inDim, outDim, topK, e, n, w0, w1,
        tgp.x, simdId, lane, lid, sa, sa2, sb, 0.0f, 0.0f);
}

// Threadgroup tiles of the grouped kernels for pair tile M, with the up weight tile when TWO: sa doubles as the store
// scratch, so it is declared as floats for their alignment. Sized per kernel, not for the widest one, because
// threadgroup memory limits how many threadgroups a core keeps resident (9 KB for gate/up, 6 KB for down).
#define MG_MOEG_TILES(M, TWO)                                                                        \
    threadgroup float saF[MG_MMA_NR0 * MG_MMA_NK / 2];                                              \
    threadgroup MG_GEMM_T sa2[(TWO) ? MG_MMA_NR0 * MG_MMA_NK : 1];                                  \
    threadgroup MG_GEMM_T sb[(M) * MG_MMA_NK];                                                      \
    threadgroup MG_GEMM_T* sa = (threadgroup MG_GEMM_T*)saF;

// Instantiates the grouped-GEMM expert kernels for one quantisation: same buffer and scalar contract as the decode
// moe_gate_up / moe_down / moe_gate_up_situ kernels, so core/engine/compile only changes the name and the launch.
//
// The pair tile M is 16 for gate/up and 32 for down, both measured rather than reasoned out, and the reasoning
// that picked the first draft's 32 and 64 was wrong in both directions. Timings on Inkling 2 Mini's expert shape,
// interleaved, per dispatch:
//
//	pairs/expert       16      32      68
//	down   M=64      8.52    9.64   16.88 ms
//	down   M=32      4.74    6.95   12.97
//	down   M=16      5.20    7.62   14.93
//	gate/up M=32    15.12   22.03   41.21
//	gate/up M=16     7.97   13.48   26.34
//
// Two effects pull against each other. A bigger M spends more of each MMA on empty pair slots (an expert with n
// pairs fills only n of them) while a smaller one pays more passes over the expert's weights, ceil(n / M) of them
// -- which is why down bottoms out in the middle at 32 rather than at 16. But gate/up keeps accumulators for TWO
// matrices, 8 fragments at M=32 against 4 at M=16, and there the register pressure dominates everything else: the
// narrower tile wins by 1.6-1.9x at every width, far more than the slot arithmetic can explain. Occupancy, not
// waste, is what sets its optimum.
// Launch: 2D, (ceil(outDim / MG_MMA_NR0), maxActive) threadgroups of 256 threads.
#define MG_MOEG_DEFINE_KERNELS(FMT)                                                                 \
kernel void moe_gate_up_grouped_##FMT##_kernel(                                                     \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],              \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    constant uint32_t& matBytes [[buffer(11)]],                                                     \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdId [[simdgroup_index_in_threadgroup]],                                                 \
    uint lane [[thread_index_in_simdgroup]],                                                        \
    uint lid [[thread_index_in_threadgroup]]                                                        \
) {                                                                                                 \
    MG_MOEG_TILES(16, true)                                                                         \
    mg_moeg_q4_1_entry<16, true>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, \
        topK, matBytes, tgp, simdId, lane, lid, sa, sa2, sb, 0.0f, 0.0f);                           \
}                                                                                                   \
kernel void moe_down_grouped_##FMT##_kernel(                                                        \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],              \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    constant uint32_t& matBytes [[buffer(11)]],                                                     \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdId [[simdgroup_index_in_threadgroup]],                                                 \
    uint lane [[thread_index_in_simdgroup]],                                                        \
    uint lid [[thread_index_in_threadgroup]]                                                        \
) {                                                                                                 \
    MG_MOEG_TILES(32, false)                                                                        \
    mg_moeg_q4_1_entry<32, false>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim,\
        topK, matBytes, tgp, simdId, lane, lid, sa, sa2, sb, 0.0f, 0.0f);                           \
}                                                                                                   \
kernel void moe_gate_up_situ_grouped_##FMT##_kernel(                                                \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],              \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    constant uint32_t& matBytes [[buffer(11)]],                                                     \
    constant float& beta [[buffer(12)]], constant float& linBeta [[buffer(13)]],                    \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdId [[simdgroup_index_in_threadgroup]],                                                 \
    uint lane [[thread_index_in_simdgroup]],                                                        \
    uint lid [[thread_index_in_threadgroup]]                                                        \
) {                                                                                                 \
    MG_MOEG_TILES(16, true)                                                                         \
    mg_moeg_q4_1_entry<16, true>(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, \
        topK, matBytes, tgp, simdId, lane, lid, sa, sa2, sb, beta, linBeta);                        \
}

MG_MOEG_DEFINE_KERNELS(q4_1)

// Instantiates moe_gate_up_grouped_<FMT>_kernel and moe_down_grouped_<FMT>_kernel over tiered units for the matrices of
// format FMTID (its backend.QuantType) with weight-tile loader TRAITS: the buffer and scalar contract of the decode
// moe_gate_up_<FMT> / moe_down_<FMT> kernels, the pair tiles and launch of the q4_1 grouped kernels.
// Launch: 2D, (ceil(outDim / MG_MMA_NR0), maxActive) threadgroups of 256 threads.
#define MG_MOEG_DEFINE_TIER_KERNELS(FMT, TRAITS, FMTID)                                             \
kernel void moe_gate_up_grouped_##FMT##_kernel(                                                     \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],              \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdId [[simdgroup_index_in_threadgroup]],                                                 \
    uint lane [[thread_index_in_simdgroup]],                                                        \
    uint lid [[thread_index_in_threadgroup]]                                                        \
) {                                                                                                 \
    MG_MOEG_TILES(16, true)                                                                         \
    mg_moeg_tier_entry<16, true, TRAITS, FMTID>(x, table, counts, pairs, active, nActive, out,      \
        nTok, inDim, outDim, topK, tgp, simdId, lane, lid, sa, sa2, sb);                        \
}                                                                                                   \
kernel void moe_down_grouped_##FMT##_kernel(                                                        \
    device const float* x [[buffer(0)]], device const mg_moe_unit* table [[buffer(1)]],              \
    device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],                  \
    device const int* active [[buffer(4)]], device const int* nActive [[buffer(5)]],                \
    device float* out [[buffer(6)]],                                                                \
    constant uint32_t& nTok [[buffer(7)]], constant uint32_t& inDim [[buffer(8)]],                  \
    constant uint32_t& outDim [[buffer(9)]], constant uint32_t& topK [[buffer(10)]],                \
    uint2 tgp [[threadgroup_position_in_grid]],                                                     \
    uint simdId [[simdgroup_index_in_threadgroup]],                                                 \
    uint lane [[thread_index_in_simdgroup]],                                                        \
    uint lid [[thread_index_in_threadgroup]]                                                        \
) {                                                                                                 \
    MG_MOEG_TILES(32, false)                                                                        \
    mg_moeg_tier_entry<32, false, TRAITS, FMTID>(x, table, counts, pairs, active, nActive, out,     \
        nTok, inDim, outDim, topK, tgp, simdId, lane, lid, sa, sa2, sb);                        \
}

MG_MOEG_DEFINE_TIER_KERNELS(t3_2, mg_moeg_w_t3_2, 67u)
MG_MOEG_DEFINE_TIER_KERNELS(p5_1, mg_moeg_w_p5_1, 64u)
