#ifndef TRAINING_FLASH_CU
#define TRAINING_FLASH_CU

#include "common.cu"
#include "training_gemm.cu"
#include "training_attention.cu"

// f16 storage type and conversions (CUDA spelling of training_flash.hip; the kernels below are the same source).
#include <cuda_fp16.h>
#define MGT_HALF __half
#define MGT_F2H(x) __float2half(x)
#define MGT_H2F(x) __half2float(x)

// Converts f32 to f16, saturating to +-65504.
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ MGT_HALF mgt_to_h(float x) { return MGT_F2H(fminf(fmaxf(x, -65504.0f), 65504.0f)); }

// Converts f32 to f16 (saturating) with an optional device-side multiplier: dst[i] = fp16(src[i] * mul).
// src: [n] f32 read; dst: [n] f16 write; mulp: [1] f32 multiplier read, or null for 1; n: element count.
// Launch: 1D, any grid size, 256 threads per block; grid-stride loop.
extern "C" __global__ void cast_f32_f16_device_scale_kernel(const float* __restrict__ src, MGT_HALF* __restrict__ dst, const float* __restrict__ mulp, long long n) {
    const float mul = mulp ? mulp[0] : 1.0f;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) dst[i] = mgt_to_h(src[i] * mul);
}

// Transposes V per kv head into the layout the P.V product reads: vt[h][d][t] = fp16(mul * v[t][h*hd + d]) for t < T, zero for T <= t < TP, through a 64x64 shared tile so reads (along c) and writes (along t) are coalesced.
// v: [T, nKV*hd] f32 read; vt: [nKV*hd, TP] f16 write; mulp: [1] f32 multiplier read, or null for 1; T: rows; TP: T rounded up to 64 (padded length); nKV: kv heads; hd: head width.
// Launch: grid (TP / 64, ceil(nKV * hd / 64)), 256 threads per block.
extern "C" __global__ void flash_prep_t_kernel(const float* __restrict__ v, MGT_HALF* __restrict__ vt, const float* __restrict__ mulp, int T, int TP, int nKV, int hd) {
    __shared__ float tile[64][65];
    const float mul = mulp ? mulp[0] : 1.0f;
    const int C = nKV * hd;
    const int t0 = (int)blockIdx.x * 64, c0 = (int)blockIdx.y * 64;
    const int tid = (int)threadIdx.x;
    for (int i = 0; i < 16; i++) {
        const int e = tid + 256 * i, r = e >> 6, c = e & 63;
        const int t = t0 + r, cc = c0 + c;
        tile[r][c] = (t < T && cc < C) ? v[(size_t)t * C + cc] * mul : 0.0f;
    }
    __syncthreads();
    for (int i = 0; i < 16; i++) {
        const int e = tid + 256 * i, c = e >> 6, r = e & 63;
        const int cc = c0 + c;
        if (cc < C) vt[(size_t)cc * TP + t0 + r] = mgt_to_h(tile[r][c]);
    }
}

// Score of a query/key dot product: scale, then the optional soft-cap cap * tanh(s / cap).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_flp_score(float s, float scale, float cap) {
    s *= scale;
    return cap > 0.0f ? cap * tanhf(s / cap) : s;
}

// f32 dot product of two f16 vectors of length n.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_flp_dot(const MGT_HALF* __restrict__ a, const MGT_HALF* __restrict__ b, int n) {
    float s = 0.0f;
    for (int d = 0; d < n; d++) s += MGT_H2F(a[d]) * MGT_H2F(b[d]);
    return s;
}

// The same kernels (CUDA; generated from the HIP source of targets without WMMA): every thread owns one query row and 1 / (2 * DSPLIT) of its
// output columns (64 / DSPLIT rows per 128-thread block, as the WMMA grid), walks the visible keys with an online softmax and accumulates
// its columns of P.V in f32. Any head size up to the bucket HDMAX (the kernel name) runs; hd is the actual head size.
// Arguments as mgt_flash_fwd plus hd.
// Per-block helper: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads.
template <int HDMAX, int DSPLIT>
__device__ __forceinline__ void mgt_flp_fwd(const MGT_HALF* __restrict__ Q, const MGT_HALF* __restrict__ K, const MGT_HALF* __restrict__ Vt, float* __restrict__ O,
                                            float* __restrict__ lse, const float* __restrict__ seg, const float* __restrict__ sinks, int T, int TP, int nH, int nKV,
                                            int window, int bidir, float scale, float cap, int useSeg, int hasSink, int hd) {
    constexpr int TPR = 2 * DSPLIT, DMAX = (HDMAX + TPR - 1) / TPR;
    const int row = (int)blockIdx.x * (64 / DSPLIT) + (int)threadIdx.x / TPR, part = (int)threadIdx.x % TPR;
    if (row >= T) return;
    const int h = (int)blockIdx.y, kvh = h / (nH / nKV), qw = nH * hd, kw = nKV * hd;
    const int dw = (hd + TPR - 1) / TPR, d0 = part * dw, nd = max(0, min(hd, d0 + dw) - d0);
    MgtAttShape sh = {T, nH, nKV, hd, window, bidir, scale, cap};
    int lo, hi;
    mgt_att_span(sh, row, &lo, &hi);
    if (useSeg && !bidir) lo = max(lo, (int)seg[row]);
    const MGT_HALF* q = Q + (size_t)row * qw + (size_t)h * hd;
    float acc[DMAX];
    for (int d = 0; d < DMAX; d++) acc[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int key = lo; key < hi; key++) {
        const float s = mgt_flp_score(mgt_flp_dot(q, K + (size_t)key * kw + (size_t)kvh * hd, hd), scale, cap);
        const float mn = fmaxf(m, s);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - mn);
        const float p = expf(s - mn);
        l = l * a + p;
        const MGT_HALF* v = Vt + ((size_t)kvh * hd + d0) * (size_t)TP + key;
        for (int d = 0; d < nd; d++) acc[d] = acc[d] * a + p * MGT_H2F(v[(size_t)d * TP]);
        m = mn;
    }
    float keep = 1.0f;
    if (hasSink) {
        const float z = sinks[h];
        const float mm = fmaxf(m, z);
        keep = (m == -INFINITY) ? 0.0f : expf(m - mm);
        l = l * keep + expf(z - mm);
        m = mm;
    }
    const float inv = (l > 0.0f) ? keep / l : 0.0f;
    if (part == 0) lse[(size_t)row * nH + h] = (l > 0.0f) ? m + logf(l) : -INFINITY;
    float* o = O + (size_t)row * qw + (size_t)h * hd + d0;
    for (int d = 0; d < nd; d++) o[d] = acc[d] * inv;
}

// Defines flash_attention_fwd_h<HD>_kernel on targets without WMMA: mgt_flp_fwd<HD, DSPLIT> (NK is the WMMA key step, unused here).
// Arguments as mgt_flp_fwd.
// Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads per block.
#define MGT_FLASH_FWD_KERNEL(HD, DSPLIT, NK)                                                                                                    \
    extern "C" __global__ __launch_bounds__(128) void flash_attention_fwd_h##HD##_kernel(                                                          \
        const MGT_HALF* Q, const MGT_HALF* K, const MGT_HALF* Vt, float* O, float* lse, const float* seg, const float* sinks, int T, int TP,   \
        int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg, int hasSink, int hd) {                                    \
        mgt_flp_fwd<HD, DSPLIT>(Q, K, Vt, O, lse, seg, sinks, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hasSink, hd);                  \
    }

MGT_FLASH_FWD_KERNEL(64, 1, 4)
MGT_FLASH_FWD_KERNEL(128, 1, 4)
MGT_FLASH_FWD_KERNEL(256, 1, 2)
MGT_FLASH_FWD_KERNEL(512, 2, 2)

#endif // TRAINING_FLASH_CU
