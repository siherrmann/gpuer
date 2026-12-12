#ifndef TRAINING_FLASH_BWD_HIP
#define TRAINING_FLASH_BWD_HIP

#include "training_flash.hip"

// Maximum of |x| into stats[0] as f32 bits (non-negative floats order like their bit patterns, so an integer atomic max is exact and order independent); stats[0] must be zeroed beforehand.
// x: [n] f32 read; out: [1] u32 atomic max target (stats[0]); n: element count.
// Launch: 1D, any grid size, 256 threads per block; grid-stride loop.
extern "C" __global__ void flash_absmax_kernel(const float* __restrict__ x, unsigned int* __restrict__ out, long long n) {
    float m = 0.0f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) m = fmaxf(m, fabsf(x[i]));
    m = mg_warp_reduce_max(m);
    if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}

// Chooses the gradient scale dsc, the power of two that maps max|dO| to about 64 (1 for an all-zero gradient): stats[1] = dsc, stats[2] = 1 / dsc. dO is multiplied by dsc before the f16 conversion so small gradients do not underflow; the outputs are divided by it again.
// stats: [3] f32; stats[0] holds the absmax bits written by flash_absmax_kernel (read), stats[1], stats[2] written.
// Launch: 1 block, 1 thread does the work.
extern "C" __global__ void flash_dsc_kernel(float* stats) {
    if (threadIdx.x != 0) return;
    const float mx = __uint_as_float(((const unsigned int*)stats)[0]);
    float dsc = 1.0f;
    if (mx > 0.0f && isfinite(mx)) dsc = exp2f(floorf(log2f(64.0f / mx)));
    stats[1] = dsc;
    stats[2] = 1.0f / dsc;
}

// Transposes the per-row statistics so they are contiguous along the row index: lseT[h][q] = lse[q*nH + h], dT[h][q] = dsc * delta[q*nH + h]; zero for T <= q < TP.
// lse: [T, nH] f32 read; delta: [T, nH] f32 read (Di = rowsum(dO * O)); stats: [3] f32 read; lseT, dT: [nH, TP] f32 write; T: rows; TP: padded length; nH: heads.
// Launch: 1D over nH * TP, any grid size, 256 threads per block.
extern "C" __global__ void flash_rowstats_kernel(const float* __restrict__ lse, const float* __restrict__ delta, const float* __restrict__ stats,
                                                 float* __restrict__ lseT, float* __restrict__ dT, int T, int TP, int nH) {
    const long long total = (long long)nH * TP;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int q = (int)(i % TP), h = (int)(i / TP);
        lseT[i] = q < T ? lse[(size_t)q * nH + h] : 0.0f;
        dT[i] = q < T ? stats[1] * delta[(size_t)q * nH + h] : 0.0f;
    }
}

// Half-open key range [lo, hi) visible to query row i: mgt_att_span plus the packed-batch segment start seg[i].
// i: query row; T: rows; window: sliding window (0 = all); bidir: bidirectional; useSeg: nonzero to honour seg; seg: [T] f32 segment start per row; lo, hi: outputs.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mgt_flash_span(int i, int T, int window, int bidir, int useSeg, const float* seg, int* lo, int* hi) {
    MgtAttShape sh = {T, 1, 1, 1, window, bidir, 1.0f, 0.0f};
    mgt_att_span(sh, i, lo, hi);
    if (useSeg && !bidir) *lo = max(*lo, (int)seg[i]);
}

// Score gradient dS before the f16 conversion for one element: dS = p * (dp - d) * (cap ? 1 - (sc/cap)^2 : 1) * scale.
// p: probability exp(s - lse); dp: dsc * dP; d: dsc * D; sc: capped score; scale: score scale; cap: soft-cap (<= 0 off).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_flash_ds(float p, float dp, float d, float sc, float scale, float cap) {
    float g = p * (dp - d);
    if (cap > 0.0f && p != 0.0f) {
        const float r = sc / cap;
        g *= 1.0f - r * r;
    }
    return g * scale;
}

#if MGT_GEMM_WMMA
// Flash-attention backward for dQ, recomputing scores from the f16 operands (P = exp(s - lse), dP = dO.V^T, dS = P * (dP - D) * scale * cap term, dQ = dS.K). One wave owns 16 query rows of one head and walks the keys in steps of 16 * NK (S^T layout, like the forward); DSPLIT waves share a row tile and split the output columns.
// Q, K, V, dO: [T, heads*HD] f16 read; Kt: [nKV, HD, TP] f16 read (K transposed); lseT, dT: [nH, TP] f32 read (flash_rowstats_kernel); stats: [3] f32 read; dQ: [T, nH*HD] f32 write; seg: [T] f32 segment start per row; T: rows; TP: padded length; nH, nKV: heads; window: sliding window (0 = all); bidir: bidirectional; scale: score scale; cap: soft-cap (<= 0 off); useSeg: nonzero to honour seg.
// Per-block helper: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads (4 waves).
template <int HD, int DSPLIT, int NK>
__device__ __forceinline__ void mgt_flash_dq(const _Float16* __restrict__ Q, const _Float16* __restrict__ K, const _Float16* __restrict__ V,
                                             const _Float16* __restrict__ dO, const _Float16* __restrict__ Kt, const float* __restrict__ lseT,
                                             const float* __restrict__ dT, const float* __restrict__ stats, float* __restrict__ dQ,
                                             const float* __restrict__ seg, int T, int TP, int nH, int nKV, int window, int bidir, float scale,
                                             float cap, int useSeg) {
    constexpr int DW = HD / DSPLIT;
    constexpr int NDC = DW / 16;
    constexpr int NC = HD / 16;
    const int lane = (int)(threadIdx.x & 31), wave = (int)(threadIdx.x >> 5);
    const int rowTile = wave / DSPLIT, dHalf = wave % DSPLIT;
    const int h = (int)blockIdx.y;
    const int kvh = h / (nH / nKV);
    const int qw = nH * HD, kw = nKV * HD;
    const int r0 = (int)blockIdx.x * (64 / DSPLIT) + rowTile * 16;
    if (r0 >= T) return;
    const int myRow = r0 + (lane & 15);
    const bool rowOk = myRow < T;
    int lo = 0, hi = 0;
    if (rowOk) mgt_flash_span(myRow, T, window, bidir, useSeg, seg, &lo, &hi);
    int tlo, thi, l1, h0;
    mgt_flash_span(r0, T, window, bidir, useSeg, seg, &tlo, &h0);
    mgt_flash_span(min(r0 + 15, T - 1), T, window, bidir, useSeg, seg, &l1, &thi);
    const float lseRow = rowOk ? lseT[(size_t)h * TP + myRow] : 0.0f;
    const float dRow = rowOk ? dT[(size_t)h * TP + myRow] : 0.0f;
    const float inv = stats[2];

    const _Float16* qRow = Q + (size_t)(rowOk ? myRow : 0) * qw + (size_t)h * HD + (lane >> 4) * 8;
    const _Float16* oRow = dO + (size_t)(rowOk ? myRow : 0) * qw + (size_t)h * HD + (lane >> 4) * 8;
    const _Float16* kBase = K + (size_t)kvh * HD + (lane >> 4) * 8;
    const _Float16* vBase = V + (size_t)kvh * HD + (lane >> 4) * 8;
    const _Float16* ktBase = Kt + ((size_t)kvh * HD + dHalf * DW + (lane & 15)) * (size_t)TP + (lane >> 4) * 8;
    const mgt_v8h zero8 = (mgt_v8h){(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};

    mgt_v8f acc[NDC];
    for (int t = 0; t < NDC; t++) acc[t] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kb = tlo & ~(16 * NK - 1); kb < thi; kb += 16 * NK) {
        mgt_v8f S[NK], DP[NK];
        const _Float16 *kp[NK], *vp[NK];
        bool kOk[NK];
        for (int j = 0; j < NK; j++) {
            S[j] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            DP[j] = S[j];
            const int krow = kb + j * 16 + (lane & 15);
            kOk[j] = krow < T && kb + j * 16 < thi;
            kp[j] = kBase + (size_t)(krow < T ? krow : 0) * kw;
            vp[j] = vBase + (size_t)(krow < T ? krow : 0) * kw;
        }
        #pragma unroll 2
        for (int c = 0; c < NC; c++) {
            const mgt_v8h b = rowOk ? mgt_ld8h(qRow + c * 16) : zero8;
            const mgt_v8h bo = rowOk ? mgt_ld8h(oRow + c * 16) : zero8;
            for (int j = 0; j < NK; j++) {
                const mgt_v8h a = kOk[j] ? mgt_ld8h(kp[j] + c * 16) : zero8;
                const mgt_v8h av = kOk[j] ? mgt_ld8h(vp[j] + c * 16) : zero8;
                S[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, S[j]);
                DP[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bo, DP[j]);
            }
        }
        mgt_v8h da[NK];
        for (int j = 0; j < NK; j++) {
            for (int i = 0; i < 8; i++) {
                const int key = kb + j * 16 + (lane >> 4) * 8 + i;
                float sc = S[j][i] * scale;
                if (cap > 0.0f) sc = cap * tanhf(sc / cap);
                const bool ok = key >= lo && key < hi;
                const float p = ok ? __expf(sc - lseRow) : 0.0f;
                da[j][i] = mgt_to_h(mgt_flash_ds(p, DP[j][i], dRow, sc, scale, cap));
            }
        }
        for (int t = 0; t < NDC; t++) {
            for (int j = 0; j < NK; j++) {
                const mgt_v8h kb8 = mgt_ld8h(ktBase + (size_t)(t * 16) * TP + kb + j * 16);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(da[j], kb8, acc[t]);
            }
        }
    }
    for (int i = 0; i < 8; i++) {
        const int row = r0 + (lane >> 4) * 8 + i;
        if (row >= T) continue;
        float* orow = dQ + (size_t)row * qw + (size_t)h * HD + dHalf * DW + (lane & 15);
        for (int t = 0; t < NDC; t++) orow[t * 16] = acc[t][i] * inv;
    }
}

// Flash-attention backward for dK / dV: dV = P^T.dO, dK = dS^T.Q. One wave owns 16 keys of one kv head and walks the query rows of every head in the group (S layout: rows q, columns keys, the B-operand layout of dV^T = dO^T.P and dK^T = Q^T.dS). MODE 1 = dV only, 2 = dK only, 3 = both (accumulators for both must fit: HD <= 128).
// Q, K, V, dO: [T, heads*HD] f16 read; Qt, dOt: [nH, HD, TP] f16 read (transposed); lseT, dT: [nH, TP] f32 read; stats: [3] f32 read; dK, dV: [T, nKV*HD] f32 write; seg, segEnd: [T] f32 segment start / end per row; T: rows; TP: padded length; nH, nKV: heads; window: sliding window (0 = all); bidir: bidirectional; scale: score scale; cap: soft-cap (<= 0 off); useSeg: nonzero to honour seg.
// Per-block helper: grid (ceil(T / (64 / DSPLIT)), nKV), 128 threads (4 waves).
template <int HD, int DSPLIT, int MODE, int NQ>
__device__ __forceinline__ void mgt_flash_dkv(const _Float16* __restrict__ Q, const _Float16* __restrict__ K, const _Float16* __restrict__ V,
                                              const _Float16* __restrict__ dO, const _Float16* __restrict__ Qt, const _Float16* __restrict__ dOt,
                                              const float* __restrict__ lseT, const float* __restrict__ dT, const float* __restrict__ stats,
                                              float* __restrict__ dK, float* __restrict__ dV, const float* __restrict__ seg,
                                              const float* __restrict__ segEnd, int T, int TP, int nH, int nKV, int window, int bidir, float scale,
                                              float cap, int useSeg) {
    constexpr int DW = HD / DSPLIT;
    constexpr int NDC = DW / 16;
    constexpr int NC = HD / 16;
    constexpr bool WV = (MODE & 1) != 0, WK = (MODE & 2) != 0;
    const int lane = (int)(threadIdx.x & 31), wave = (int)(threadIdx.x >> 5);
    const int keyTile = wave / DSPLIT, dHalf = wave % DSPLIT;
    const int kvh = (int)blockIdx.y;
    const int group = nH / nKV;
    const int qw = nH * HD, kw = nKV * HD;
    const int k0 = (int)blockIdx.x * (64 / DSPLIT) + keyTile * 16;
    if (k0 >= T) return;
    const int k1 = min(k0 + 15, T - 1);
    const int myKey = k0 + (lane & 15);
    const bool keyOk = myKey < T;
    // query rows that can see any of these keys
    int qlo = bidir ? 0 : k0;
    int qhi = T;
    if (!bidir) {
        if (window > 0) qhi = min(T, k1 + window);
        if (useSeg) qhi = min(qhi, (int)segEnd[k1]);
    }
    const float inv = stats[2];
    const mgt_v8h zero8 = (mgt_v8h){(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};

    mgt_v8f accV[WV ? NDC : 1], accK[WK ? NDC : 1];
    for (int t = 0; t < (WV ? NDC : 1); t++) accV[t] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < (WK ? NDC : 1); t++) accK[t] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const _Float16* kRow = K + (size_t)(keyOk ? myKey : 0) * kw + (size_t)kvh * HD + (lane >> 4) * 8;
    const _Float16* vRow = V + (size_t)(keyOk ? myKey : 0) * kw + (size_t)kvh * HD + (lane >> 4) * 8;

    for (int hg = 0; hg < group; hg++) {
        const int h = kvh * group + hg;
        const float* lseH = lseT + (size_t)h * TP;
        const float* dH = dT + (size_t)h * TP;
        for (int qb = qlo & ~(16 * NQ - 1); qb < qhi; qb += 16 * NQ) {
            mgt_v8f S[NQ], DP[NQ];
            for (int j = 0; j < NQ; j++) {
                S[j] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                DP[j] = S[j];
            }
            #pragma unroll 2
            for (int c = 0; c < NC; c++) {
                const mgt_v8h bk = keyOk ? mgt_ld8h(kRow + c * 16) : zero8;
                mgt_v8h bv = zero8;
                if (WK) bv = keyOk ? mgt_ld8h(vRow + c * 16) : zero8;
                for (int j = 0; j < NQ; j++) {
                    const int qrow = qb + j * 16 + (lane & 15);
                    const bool qOk = qrow < T;
                    const mgt_v8h aq = qOk ? mgt_ld8h(Q + (size_t)qrow * qw + (size_t)h * HD + c * 16 + (lane >> 4) * 8) : zero8;
                    S[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aq, bk, S[j]);
                    if (WK) {
                        const mgt_v8h ao = qOk ? mgt_ld8h(dO + (size_t)qrow * qw + (size_t)h * HD + c * 16 + (lane >> 4) * 8) : zero8;
                        DP[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ao, bv, DP[j]);
                    }
                }
            }
            // element i of S[j]: query row qb + 16 j + (lane>>4)*8 + i, key myKey. The per-row statistics of the eight rows this lane touches are
            // read with 16-byte loads (lseT/dT/segment starts are contiguous along the row index).
            mgt_v8h pb[NQ], sb[NQ];
            for (int j = 0; j < NQ; j++) {
                const int qbase = qb + j * 16 + (lane >> 4) * 8;
                float lv[8], dv[8], sv[8];
                {
                    const float4 a0 = *(const float4*)(lseH + qbase), a1 = *(const float4*)(lseH + qbase + 4);
                    lv[0] = a0.x; lv[1] = a0.y; lv[2] = a0.z; lv[3] = a0.w; lv[4] = a1.x; lv[5] = a1.y; lv[6] = a1.z; lv[7] = a1.w;
                    if (WK) {
                        const float4 b0 = *(const float4*)(dH + qbase), b1 = *(const float4*)(dH + qbase + 4);
                        dv[0] = b0.x; dv[1] = b0.y; dv[2] = b0.z; dv[3] = b0.w; dv[4] = b1.x; dv[5] = b1.y; dv[6] = b1.z; dv[7] = b1.w;
                    } else {
                        for (int i = 0; i < 8; i++) dv[i] = 0.0f;
                    }
                    for (int i = 0; i < 8; i++) sv[i] = 0.0f;
                    if (useSeg && !bidir && qbase < T) {
                        for (int i = 0; i < 8; i++) sv[i] = qbase + i < T ? seg[qbase + i] : 0.0f;
                    }
                }
                for (int i = 0; i < 8; i++) {
                    const int q = qbase + i;
                    float p = 0.0f, ds = 0.0f;
                    // keys visible to row q: [lo, hi) as in mgt_att_span
                    int lo = 0, hi = q + 1;
                    if (bidir) hi = T;
                    else {
                        if (window > 0) lo = max(lo, q - window + 1);
                        if (useSeg) lo = max(lo, (int)sv[i]);
                    }
                    if (q < T && keyOk && myKey >= lo && myKey < hi) {
                        float sc = S[j][i] * scale;
                        if (cap > 0.0f) sc = cap * tanhf(sc / cap);
                        p = __expf(sc - lv[i]);
                        if (WK) ds = mgt_flash_ds(p, DP[j][i], dv[i], sc, scale, cap);
                    }
                    pb[j][i] = (_Float16)p;
                    sb[j][i] = mgt_to_h(ds);
                }
            }
            for (int t = 0; t < NDC; t++) {
                for (int j = 0; j < NQ; j++) {
                    const int d = dHalf * DW + t * 16 + (lane & 15); // A rows are output columns d
                    const size_t off = ((size_t)h * HD + d) * (size_t)TP + qb + j * 16 + (lane >> 4) * 8;
                    if (WV) accV[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(mgt_ld8h(dOt + off), pb[j], accV[t]);
                    if (WK) accK[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(mgt_ld8h(Qt + off), sb[j], accK[t]);
                }
            }
        }
    }
    // accumulator element i of fragment t: output column d = dHalf*DW + 16 t + (lane>>4)*8 + i of key myKey (A rows are d, B columns are keys)
    if (keyOk) {
        for (int t = 0; t < NDC; t++) {
            const int d0 = dHalf * DW + t * 16 + (lane >> 4) * 8;
            if (WV) {
                float4 v0 = make_float4(accV[t][0] * inv, accV[t][1] * inv, accV[t][2] * inv, accV[t][3] * inv);
                float4 v1 = make_float4(accV[t][4] * inv, accV[t][5] * inv, accV[t][6] * inv, accV[t][7] * inv);
                float* p = dV + (size_t)myKey * kw + (size_t)kvh * HD + d0;
                *(float4*)p = v0;
                *(float4*)(p + 4) = v1;
            }
            if (WK) {
                float4 v0 = make_float4(accK[t][0] * inv, accK[t][1] * inv, accK[t][2] * inv, accK[t][3] * inv);
                float4 v1 = make_float4(accK[t][4] * inv, accK[t][5] * inv, accK[t][6] * inv, accK[t][7] * inv);
                float* p = dK + (size_t)myKey * kw + (size_t)kvh * HD + d0;
                *(float4*)p = v0;
                *(float4*)(p + 4) = v1;
            }
        }
    }
}

// Defines flash_attention_bwd_dq_h<HD>_kernel, the eager entry point of mgt_flash_dq<HD, DSPLIT, NK>.
// Arguments as mgt_flash_dq.
// Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads per block.
#define MGT_FLASH_DQ_KERNEL(HD, DSPLIT, NK)                                                                                                      \
    extern "C" __global__ __launch_bounds__(128) void flash_attention_bwd_dq_h##HD##_kernel(                                                       \
        const _Float16* Q, const _Float16* K, const _Float16* V, const _Float16* dO, const _Float16* Kt, const float* lseT, const float* dT,   \
        const float* stats, float* dQ, const float* seg, int T, int TP, int nH, int nKV, int window, int bidir, float scale, float cap,       \
        int useSeg, int hd) {                                                                                                                 \
        mgt_flash_dq<HD, DSPLIT, NK>(Q, K, V, dO, Kt, lseT, dT, stats, dQ, seg, T, TP, nH, nKV, window, bidir, scale, cap, useSeg);                \
    }

// Defines the eager kernel NAME (flash_attention_bwd_dkv_h*, flash_attention_bwd_dv_h*, flash_attention_bwd_dk_h*) running mgt_flash_dkv<HD, DSPLIT, MODE, NQ>.
// Arguments as mgt_flash_dkv.
// Launch: grid (ceil(T / (64 / DSPLIT)), nKV), 128 threads per block.
#define MGT_FLASH_DKV_KERNEL(NAME, HD, DSPLIT, MODE, NQ)                                                                                          \
    extern "C" __global__ __launch_bounds__(128) void NAME(                                                                                   \
        const _Float16* Q, const _Float16* K, const _Float16* V, const _Float16* dO, const _Float16* Qt, const _Float16* dOt, const float* lseT,   \
        const float* dT, const float* stats, float* dK, float* dV, const float* seg, const float* segEnd, int T, int TP, int nH, int nKV,       \
        int window, int bidir, float scale, float cap, int useSeg, int hd) {                                                                  \
        mgt_flash_dkv<HD, DSPLIT, MODE, NQ>(Q, K, V, dO, Qt, dOt, lseT, dT, stats, dK, dV, seg, segEnd, T, TP, nH, nKV, window, bidir, scale, cap,   \
                                         useSeg);                                                                                             \
    }
#else
// The backward kernels on targets without WMMA (and, in training_flash_bwd.cu, on CUDA), with the WMMA kernels' grids: one thread per
// (query row, 1 / (2 * DSPLIT) of the output columns) for dQ and per (key, column share) for dK / dV; scores, P and dS are recomputed per pair
// in f32. Any head size up to the bucket HDMAX runs; hd is the actual head size. The transposed operand copies (Kt, Qt, dOt) are unused here.

// dQ = sum over visible keys of dS * K. Arguments as mgt_flash_dq plus hd.
// Per-block helper: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads.
template <int HDMAX, int DSPLIT>
__device__ __forceinline__ void mgt_flp_dq(const MGT_HALF* __restrict__ Q, const MGT_HALF* __restrict__ K, const MGT_HALF* __restrict__ V, const MGT_HALF* __restrict__ dO,
                                           const float* __restrict__ lseT, const float* __restrict__ dT, const float* __restrict__ stats, float* __restrict__ dQ,
                                           const float* __restrict__ seg, int T, int TP, int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg,
                                           int hd) {
    constexpr int TPR = 2 * DSPLIT, DMAX = (HDMAX + TPR - 1) / TPR;
    const int row = (int)blockIdx.x * (64 / DSPLIT) + (int)threadIdx.x / TPR, part = (int)threadIdx.x % TPR;
    if (row >= T) return;
    const int h = (int)blockIdx.y, kvh = h / (nH / nKV), qw = nH * hd, kw = nKV * hd;
    const int dw = (hd + TPR - 1) / TPR, d0 = part * dw, nd = max(0, min(hd, d0 + dw) - d0);
    int lo, hi;
    mgt_flash_span(row, T, window, bidir, useSeg, seg, &lo, &hi);
    const float lseRow = lseT[(size_t)h * TP + row], dRow = dT[(size_t)h * TP + row], inv = stats[2];
    const MGT_HALF* q = Q + (size_t)row * qw + (size_t)h * hd;
    const MGT_HALF* o = dO + (size_t)row * qw + (size_t)h * hd;
    float acc[DMAX];
    for (int d = 0; d < DMAX; d++) acc[d] = 0.0f;
    for (int key = lo; key < hi; key++) {
        const MGT_HALF* k = K + (size_t)key * kw + (size_t)kvh * hd;
        const float sc = mgt_flp_score(mgt_flp_dot(q, k, hd), scale, cap);
        const float p = expf(sc - lseRow);
        const float ds = mgt_flash_ds(p, mgt_flp_dot(o, V + (size_t)key * kw + (size_t)kvh * hd, hd), dRow, sc, scale, cap);
        for (int d = 0; d < nd; d++) acc[d] += ds * MGT_H2F(k[d0 + d]);
    }
    float* out = dQ + (size_t)row * qw + (size_t)h * hd + d0;
    for (int d = 0; d < nd; d++) out[d] = acc[d] * inv;
}

// dV = sum over the query rows that see this key of P * dO, dK = sum of dS * Q, over every head of the kv group. MODE 1 = dV, 2 = dK, 3 = both.
// Arguments as mgt_flash_dkv plus hd.
// Per-block helper: grid (ceil(T / (64 / DSPLIT)), nKV), 128 threads.
template <int HDMAX, int DSPLIT, int MODE>
__device__ __forceinline__ void mgt_flp_dkv(const MGT_HALF* __restrict__ Q, const MGT_HALF* __restrict__ K, const MGT_HALF* __restrict__ V, const MGT_HALF* __restrict__ dO,
                                            const float* __restrict__ lseT, const float* __restrict__ dT, const float* __restrict__ stats, float* __restrict__ dK,
                                            float* __restrict__ dV, const float* __restrict__ seg, const float* __restrict__ segEnd, int T, int TP, int nH, int nKV,
                                            int window, int bidir, float scale, float cap, int useSeg, int hd) {
    constexpr int TPR = 2 * DSPLIT, DMAX = (HDMAX + TPR - 1) / TPR;
    constexpr bool WV = (MODE & 1) != 0, WK = (MODE & 2) != 0;
    const int key = (int)blockIdx.x * (64 / DSPLIT) + (int)threadIdx.x / TPR, part = (int)threadIdx.x % TPR;
    if (key >= T) return;
    const int kvh = (int)blockIdx.y, group = nH / nKV, qw = nH * hd, kw = nKV * hd;
    const int dw = (hd + TPR - 1) / TPR, d0 = part * dw, nd = max(0, min(hd, d0 + dw) - d0);
    int qlo = bidir ? 0 : key, qhi = T;
    if (!bidir) {
        if (window > 0) qhi = min(T, key + window);
        if (useSeg) qhi = min(qhi, (int)segEnd[key]);
    }
    const float inv = stats[2];
    const MGT_HALF* k = K + (size_t)key * kw + (size_t)kvh * hd;
    const MGT_HALF* v = V + (size_t)key * kw + (size_t)kvh * hd;
    float accV[WV ? DMAX : 1], accK[WK ? DMAX : 1];
    for (int d = 0; d < (WV ? DMAX : 1); d++) accV[d] = 0.0f;
    for (int d = 0; d < (WK ? DMAX : 1); d++) accK[d] = 0.0f;
    for (int hg = 0; hg < group; hg++) {
        const int h = kvh * group + hg;
        for (int q = qlo; q < qhi; q++) {
            int lo = 0, hi = q + 1;
            if (bidir) hi = T;
            else {
                if (window > 0) lo = max(lo, q - window + 1);
                if (useSeg) lo = max(lo, (int)seg[q]);
            }
            if (key < lo || key >= hi) continue;
            const MGT_HALF* qq = Q + (size_t)q * qw + (size_t)h * hd;
            const MGT_HALF* o = dO + (size_t)q * qw + (size_t)h * hd;
            const float sc = mgt_flp_score(mgt_flp_dot(qq, k, hd), scale, cap);
            const float p = expf(sc - lseT[(size_t)h * TP + q]);
            if (WV)
                for (int d = 0; d < nd; d++) accV[d] += p * MGT_H2F(o[d0 + d]);
            if (WK) {
                const float ds = mgt_flash_ds(p, mgt_flp_dot(o, v, hd), dT[(size_t)h * TP + q], sc, scale, cap);
                for (int d = 0; d < nd; d++) accK[d] += ds * MGT_H2F(qq[d0 + d]);
            }
        }
    }
    const size_t base = (size_t)key * kw + (size_t)kvh * hd + d0;
    if (WV)
        for (int d = 0; d < nd; d++) dV[base + d] = accV[d] * inv;
    if (WK)
        for (int d = 0; d < nd; d++) dK[base + d] = accK[d] * inv;
}

// Defines flash_attention_bwd_dq_h<HD>_kernel on targets without WMMA: mgt_flp_dq<HD, DSPLIT> (NK unused).
// Arguments as mgt_flp_dq.
// Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads per block.
#define MGT_FLASH_DQ_KERNEL(HD, DSPLIT, NK)                                                                                                      \
    extern "C" __global__ __launch_bounds__(128) void flash_attention_bwd_dq_h##HD##_kernel(                                                       \
        const MGT_HALF* Q, const MGT_HALF* K, const MGT_HALF* V, const MGT_HALF* dO, const MGT_HALF* Kt, const float* lseT, const float* dT,   \
        const float* stats, float* dQ, const float* seg, int T, int TP, int nH, int nKV, int window, int bidir, float scale, float cap,       \
        int useSeg, int hd) {                                                                                                                 \
        mgt_flp_dq<HD, DSPLIT>(Q, K, V, dO, lseT, dT, stats, dQ, seg, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hd);                   \
    }

// Defines the eager kernel NAME (flash_attention_bwd_dkv_h*, flash_attention_bwd_dv_h*, flash_attention_bwd_dk_h*) on targets without WMMA (NQ unused).
// Arguments as mgt_flp_dkv.
// Launch: grid (ceil(T / (64 / DSPLIT)), nKV), 128 threads per block.
#define MGT_FLASH_DKV_KERNEL(NAME, HD, DSPLIT, MODE, NQ)                                                                                          \
    extern "C" __global__ __launch_bounds__(128) void NAME(                                                                                   \
        const MGT_HALF* Q, const MGT_HALF* K, const MGT_HALF* V, const MGT_HALF* dO, const MGT_HALF* Qt, const MGT_HALF* dOt, const float* lseT,   \
        const float* dT, const float* stats, float* dK, float* dV, const float* seg, const float* segEnd, int T, int TP, int nH, int nKV,       \
        int window, int bidir, float scale, float cap, int useSeg, int hd) {                                                                  \
        mgt_flp_dkv<HD, DSPLIT, MODE>(Q, K, V, dO, lseT, dT, stats, dK, dV, seg, segEnd, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hd);   \
    }
#endif

MGT_FLASH_DQ_KERNEL(64, 1, 4)
MGT_FLASH_DQ_KERNEL(128, 1, 2)
MGT_FLASH_DQ_KERNEL(256, 1, 2)
MGT_FLASH_DQ_KERNEL(512, 2, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dkv_h64_kernel, 64, 1, 3, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dkv_h128_kernel, 128, 1, 3, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dv_h256_kernel, 256, 1, 1, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dk_h256_kernel, 256, 1, 2, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dv_h512_kernel, 512, 2, 1, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dk_h512_kernel, 512, 2, 2, 2)

#endif // TRAINING_FLASH_BWD_HIP
