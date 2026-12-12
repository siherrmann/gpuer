#ifndef TRAINING_FLASH_BWD_CU
#define TRAINING_FLASH_BWD_CU

#include "training_flash.cu"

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

// The backward kernels (CUDA; generated from the HIP source of targets without WMMA), with the WMMA kernels' grids: one thread per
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

#endif // TRAINING_FLASH_BWD_CU
