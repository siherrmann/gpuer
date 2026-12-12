#ifndef TRAINING_FLASH_HIP
#define TRAINING_FLASH_HIP

#include "common.hip"
#include "training_gemm.hip"
#include "training_attention.hip"

// f16 storage type and conversions (the same names in training_flash.cu, which shares the portable kernels below).
#define MGT_HALF _Float16
#define MGT_F2H(x) ((_Float16)(x))
#define MGT_H2F(x) ((float)(x))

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

#if MGT_GEMM_WMMA
// Eight f16 values, the WMMA f16 operand vector.
typedef _Float16 mgt_v8h __attribute__((ext_vector_type(8)));

// Loads eight consecutive f16 values (16-byte read).
// p: 16-byte aligned f16 pointer.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ mgt_v8h mgt_ld8h(const _Float16* p) { return *(const mgt_v8h*)p; }

// Fused flash-attention forward without materialising scores (gfx12 WMMA; the head size is the template HD, the kernel's trailing hd argument equals it): score(i,j) = scale * q_i.k_j (optionally cap * tanh(score / cap)) over the keys visible to row i (mgt_att_span, window, packed-batch segment start seg[i]); an optional learned sink logit joins the softmax denominator and has no value. Operands are f16 with f32 accumulation. No LDS or barriers: every wave owns 16 query rows of one head and walks the keys in steps of 16 * NK in the S^T = K.Q^T layout, so P stays in registers for the following P.V product. DSPLIT waves share one 16-row tile and split the output columns (hd = 512 does not fit one wave's accumulators); each recomputes the scores.
// Q: [T, nH*HD] f16 read; K: [T, nKV*HD] f16 read; Vt: [nKV, HD, TP] f16 read (flash_prep_t_kernel); O: [T, nH*HD] f32 write; lse: [T, nH] f32 write; seg: [T] f32 segment start per row (read when useSeg); sinks: [nH] f32 read (when hasSink); T: rows; TP: padded length; nH, nKV: heads; window: sliding window (0 = all); bidir: bidirectional; scale: score scale; cap: soft-cap (<= 0 off); useSeg, hasSink: flags.
// Per-block helper: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads (4 waves).
template <int HD, int DSPLIT, int NK>
__device__ __forceinline__ void mgt_flash_fwd(const _Float16* __restrict__ Q, const _Float16* __restrict__ K, const _Float16* __restrict__ Vt,
                                              float* __restrict__ O, float* __restrict__ lse, const float* __restrict__ seg, const float* __restrict__ sinks,
                                              int T, int TP, int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg, int hasSink) {
    constexpr int DW = HD / DSPLIT;  // output columns per wave
    constexpr int NDC = DW / 16;     // accumulator fragments per wave
    constexpr int NC = HD / 16;      // 16-wide steps of the score contraction
    const int lane = (int)(threadIdx.x & 31), wave = (int)(threadIdx.x >> 5);
    const int rowTile = wave / DSPLIT, dHalf = wave % DSPLIT;
    const int h = (int)blockIdx.y;
    const int kvh = h / (nH / nKV);
    const int qw = nH * HD, kw = nKV * HD;
    const int r0 = (int)blockIdx.x * (64 / DSPLIT) + rowTile * 16;
    if (r0 >= T) return;
    const int myRow = r0 + (lane & 15); // the query row this lane holds in the score layout
    const bool rowOk = myRow < T;

    // visible key range of this lane's row, and of the whole 16-row tile
    int lo = 0, hi = 0;
    if (rowOk) {
        MgtAttShape sh = {T, nH, nKV, HD, window, bidir, scale, cap};
        mgt_att_span(sh, myRow, &lo, &hi);
        if (useSeg && !bidir) lo = max(lo, (int)seg[myRow]);
    }
    int tlo, thi;
    {
        MgtAttShape sh = {T, nH, nKV, HD, window, bidir, scale, cap};
        int l0, h0, l1, h1;
        mgt_att_span(sh, r0, &l0, &h0);
        mgt_att_span(sh, min(r0 + 15, T - 1), &l1, &h1);
        if (useSeg && !bidir) l0 = max(l0, (int)seg[r0]);
        tlo = l0;
        thi = h1;
        (void)h0; (void)l1;
    }

    const _Float16* qRow = Q + (size_t)(rowOk ? myRow : 0) * qw + (size_t)h * HD + (lane >> 4) * 8;
    const _Float16* kBase = K + (size_t)kvh * HD + (lane >> 4) * 8;
    const _Float16* vBase = Vt + ((size_t)kvh * HD + dHalf * DW + (lane & 15)) * (size_t)TP + (lane >> 4) * 8;

    mgt_v8f acc[NDC];
    for (int t = 0; t < NDC; t++) acc[t] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.0f;
    const mgt_v8h zero8 = (mgt_v8h){(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};

    // 64 keys per step: four independent score accumulators keep the matrix pipe busy (one S chain would serialise on the WMMA latency)
    for (int kb = tlo & ~(16 * NK - 1); kb < thi; kb += 16 * NK) {
        mgt_v8f S[NK];
        const _Float16* kp[NK];
        bool kOk[NK];
        for (int j = 0; j < NK; j++) {
            S[j] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int krow = kb + j * 16 + (lane & 15);
            kOk[j] = krow < T && kb + j * 16 < thi;
            kp[j] = kBase + (size_t)(krow < T ? krow : 0) * kw;
        }
        #pragma unroll 2
        for (int c = 0; c < NC; c++) {
            const mgt_v8h b = rowOk ? mgt_ld8h(qRow + c * 16) : zero8;
            for (int j = 0; j < NK; j++) {
                const mgt_v8h a = kOk[j] ? mgt_ld8h(kp[j] + c * 16) : zero8;
                S[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, S[j]);
            }
        }
        // scores -> online softmax; element i of S[j] is key kb + 16 j + (lane>>4)*8 + i of row myRow
        float x[NK][8];
        float tmax = -INFINITY;
        for (int j = 0; j < NK; j++) {
            for (int i = 0; i < 8; i++) {
                const int key = kb + j * 16 + (lane >> 4) * 8 + i;
                float s = S[j][i] * scale;
                if (cap > 0.0f) s = cap * tanhf(s / cap);
                if (key < lo || key >= hi) s = -INFINITY;
                x[j][i] = s;
                tmax = fmaxf(tmax, s);
            }
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16));
        const float mn = fmaxf(m, tmax);
        const float alpha = (mn == -INFINITY) ? 1.0f : __expf(m - mn);
        m = mn;
        mgt_v8h pa[NK];
        float psum = 0.0f;
        for (int j = 0; j < NK; j++) {
            for (int i = 0; i < 8; i++) {
                const float p = (x[j][i] == -INFINITY) ? 0.0f : __expf(x[j][i] - mn);
                psum += p;
                pa[j][i] = (_Float16)p;
            }
        }
        l = l * alpha + psum;
        if (__any(alpha != 1.0f)) {
            for (int i = 0; i < 8; i++) {
                const float a = __shfl(alpha, (lane >> 4) * 8 + i);
                for (int t = 0; t < NDC; t++) acc[t][i] *= a;
            }
        }
        for (int t = 0; t < NDC; t++) {
            for (int j = 0; j < NK; j++) {
                const mgt_v8h vb = mgt_ld8h(vBase + (size_t)(t * 16) * TP + kb + j * 16);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa[j], vb, acc[t]);
            }
        }
    }

    // finalise: l over both halves of the row, optional sink in the denominator
    float lsum = l + __shfl_xor(l, 16);
    float keep = 1.0f;
    if (hasSink) {
        const float z = sinks[h];
        const float mm = fmaxf(m, z);
        keep = (m == -INFINITY) ? 0.0f : __expf(m - mm);
        lsum = lsum * keep + __expf(z - mm);
        m = mm;
    }
    const float invRow = (lsum > 0.0f) ? keep / lsum : 0.0f;
    if (rowOk && (lane >> 4) == 0 && dHalf == 0) lse[(size_t)myRow * nH + h] = (lsum > 0.0f) ? m + logf(lsum) : -INFINITY;
    for (int i = 0; i < 8; i++) {
        const int q = (lane >> 4) * 8 + i;
        const float inv = __shfl(invRow, q);
        const int row = r0 + q;
        if (row >= T) continue;
        float* orow = O + (size_t)row * qw + (size_t)h * HD + dHalf * DW + (lane & 15);
        for (int t = 0; t < NDC; t++) orow[t * 16] = acc[t][i] * inv;
    }
}

// Defines flash_attention_fwd_h<HD>_kernel, the eager entry point of mgt_flash_fwd<HD, DSPLIT, NK> (HD in {64, 128, 256, 512}).
// Arguments as mgt_flash_fwd.
// Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads per block.
#define MGT_FLASH_FWD_KERNEL(HD, DSPLIT, NK)                                                                                                    \
    extern "C" __global__ __launch_bounds__(128) void flash_attention_fwd_h##HD##_kernel(                                                          \
        const _Float16* Q, const _Float16* K, const _Float16* Vt, float* O, float* lse, const float* seg, const float* sinks, int T, int TP,   \
        int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg, int hasSink, int hd) {                                    \
        mgt_flash_fwd<HD, DSPLIT, NK>(Q, K, Vt, O, lse, seg, sinks, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hasSink);                  \
    }
#else
// The same kernels on targets without WMMA (and, in training_flash.cu, on CUDA): every thread owns one query row and 1 / (2 * DSPLIT) of its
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
#endif

MGT_FLASH_FWD_KERNEL(64, 1, 4)
MGT_FLASH_FWD_KERNEL(128, 1, 4)
MGT_FLASH_FWD_KERNEL(256, 1, 2)
MGT_FLASH_FWD_KERNEL(512, 2, 2)

#endif // TRAINING_FLASH_HIP
