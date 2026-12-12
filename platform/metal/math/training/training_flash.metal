#include <metal_stdlib>
using namespace metal;

// Fused (flash) attention for training (port of platform/rocm/shaders/training_flash.hip + training_flash_bwd.hip: same kernel names, arguments,
// grids and operand layouts; the trainer's flash.go drives all platforms the same way). No score matrix is materialised: the forward keeps an
// online softmax per row, the backward recomputes P = exp(s - lse) from the f16 operand copies. Matrix units: simdgroup 8x8 MMA with f32
// fragments (operands widened from f16 on load, P and dS kept in f32 - more exact than the f16 fragments of the ROCm kernels). A simdgroup owns
// 16 query rows (forward, dQ) or 16 keys (dK/dV) of one head, as a ROCm wave does, and processes them as two 8-row fragments one after the other
// so the accumulators of a 256-wide head stay in registers; DSPLIT simdgroups share a tile and split the output columns (head size 512).
// Head size: the kernel names are size buckets (h64 = up to 64, ..., h512 = up to 512) and the actual head size hd is the last argument; any
// multiple of 8 runs (a multiple of 16 in the h512 bucket, whose two simdgroups split the columns).
// Rows of a fragment: lane (fm, fn) holds elements (fm, fn), (fm, fn + 1); the 4 lanes of one row differ in lane bits 0 and 3.

inline void mgt_fl_coord(uint lane, thread int& fm, thread int& fn) {
    const int q = (int)(lane >> 2);
    fm = (q & 4) + (int)((lane >> 1) & 3);
    fn = ((q & 2) << 1) + (int)((lane & 1) << 1);
}
inline thread float2& mgt_fl_e(thread simdgroup_float8x8& f) { return reinterpret_cast<thread float2&>(f.thread_elements()); }
inline float mgt_fl_rowmax(float v) { v = max(v, simd_shuffle_xor(v, 1)); return max(v, simd_shuffle_xor(v, 8)); }
inline float mgt_fl_rowsum(float v) { v += simd_shuffle_xor(v, 1); return v + simd_shuffle_xor(v, 8); }
inline float mgt_fl_h(device const half* p, bool ok) { return ok ? (float)p[0] : 0.0f; }
inline float2 mgt_fl_h2(device const half* p, bool ok) { return ok ? float2(*(device const half2*)p) : float2(0.0f); }
// f32 -> f16 saturating to +-65504.
inline half mgt_fl_to_h(float x) { return (half)clamp(x, -65504.0f, 65504.0f); }

// Visible key range [lo, hi) of query row i: mgt_att_span plus the packed-batch segment start seg[i].
inline void mgt_fl_span(int i, int T, int window, int bidir, int useSeg, device const float* seg, thread int& lo, thread int& hi) {
    MgtAttShape sh = {T, 1, 1, 1, window, bidir, 1.0f, 0.0f};
    mgt_att_span(sh, i, &lo, &hi);
    if (useSeg && !bidir) lo = max(lo, (int)seg[i]);
}

// Score gradient dS = p * (dp - d) * (cap ? 1 - (sc / cap)^2 : 1) * scale (p = exp(s - lse), dp = dsc * dP, d = dsc * D, sc = capped score).
inline float mgt_fl_ds(float p, float dp, float d, float sc, float scale, float cap) {
    float g = p * (dp - d);
    if (cap > 0.0f && p != 0.0f) {
        const float r = sc / cap;
        g *= 1.0f - r * r;
    }
    return g * scale;
}

inline float mgt_fl_score(float s, float scale, float cap) {
    s *= scale;
    return cap > 0.0f ? cap * precise::tanh(s / cap) : s;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// operand preparation and gradient statistics

// dst[i] = f16(src[i] * mul) (saturating), mul = mulp[0].
// src: [n] f32 read; dst: [n] f16 write; mulp: [1] f32 read, or null for 1; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
kernel void cast_f32_f16_device_scale_kernel(CF src [[buffer(0)]], device half* dst [[buffer(1)]], CF mulp [[buffer(2)]], constant ulong& n [[buffer(3)]], MGT_IDS) {
    const float mul = mulp ? mulp[0] : 1.0f; // null: no multiplier (as the HIP kernels)
    MGT_GRID_STRIDE(i, n) { dst[i] = mgt_fl_to_h(src[i] * mul); }
}

// Per-head transpose: vt[h][d][t] = f16(mul * v[t][h*hd + d]) for t < T, zero for T <= t < TP, through a 64 x 64 threadgroup tile.
// v: [T, nKV*hd] f32 read; vt: [nKV*hd, TP] f16 write; mulp: [1] f32 read; T: rows; TP: padded length (multiple of 64); nKV: heads; hd: head width.
// Launch: grid (TP / 64, ceil(nKV * hd / 64)), 256 threads per threadgroup.
kernel void flash_prep_t_kernel(CF v [[buffer(0)]], device half* vt [[buffer(1)]], CF mulp [[buffer(2)]], KI T [[buffer(3)]], KI TP [[buffer(4)]],
                                KI nKV [[buffer(5)]], KI hd [[buffer(6)]], MGT_IDS) {
    threadgroup float tile[64][65];
    const float mul = mulp ? mulp[0] : 1.0f; // null: no multiplier (as the HIP kernels)
    const int C = nKV * hd;
    const int t0 = (int)blockIdx.x * 64, c0 = (int)blockIdx.y * 64;
    const int tid = (int)threadIdx.x;
    for (int i = 0; i < 16; i++) {
        const int e = tid + 256 * i, r = e >> 6, c = e & 63;
        const int t = t0 + r, cc = c0 + c;
        tile[r][c] = (t < T && cc < C) ? v[(ulong)t * (ulong)C + (ulong)cc] * mul : 0.0f;
    }
    MGT_BARRIER();
    for (int i = 0; i < 16; i++) {
        const int e = tid + 256 * i, c = e >> 6, r = e & 63;
        const int cc = c0 + c;
        if (cc < C) vt[(ulong)cc * (ulong)TP + (ulong)(t0 + r)] = mgt_fl_to_h(tile[r][c]);
    }
}

// max |x| into out[0] as f32 bits (non-negative floats order like their bits: an integer atomic max is exact); out[0] must be zero beforehand.
// x: [n] f32 read; out: [1] u32 atomic max; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
kernel void flash_absmax_kernel(CF x [[buffer(0)]], device atomic_uint* out [[buffer(1)]], constant ulong& n [[buffer(2)]], MGT_IDS) {
    float m = 0.0f;
    MGT_GRID_STRIDE(i, n) { m = max(m, fabs(x[i])); }
    m = simd_max(m);
    if (simdLane == 0) atomic_fetch_max_explicit(out, as_type<uint>(m), memory_order_relaxed);
}

// The power-of-two gradient scale mapping max|dO| to about 64 (1 for a zero gradient): stats[1] = dsc, stats[2] = 1 / dsc.
// stats: [3] f32; stats[0] holds the absmax bits (read), stats[1..2] written.
// Launch: 1 threadgroup; thread 0 does the work.
kernel void flash_dsc_kernel(DF stats [[buffer(0)]], MGT_IDS) {
    if (threadIdx.x != 0) return;
    const float mx = as_type<float>(((device const uint*)stats)[0]);
    float dsc = 1.0f;
    if (mx > 0.0f && isfinite(mx)) dsc = exp2(floor(log2(64.0f / mx)));
    stats[1] = dsc;
    stats[2] = 1.0f / dsc;
}

// Row statistics contiguous along the row index: lseT[h][q] = lse[q*nH + h], dT[h][q] = dsc * delta[q*nH + h]; zero for T <= q < TP.
// lse, delta: [T, nH] f32 read; stats: [3] f32 read; lseT, dT: [nH, TP] f32 write; T: rows; TP: padded length; nH: heads.
// Launch: 1D over nH * TP, any grid size, 256 threads per threadgroup.
kernel void flash_rowstats_kernel(CF lse [[buffer(0)]], CF delta [[buffer(1)]], CF stats [[buffer(2)]], DF lseT [[buffer(3)]], DF dT [[buffer(4)]],
                                  KI T [[buffer(5)]], KI TP [[buffer(6)]], KI nH [[buffer(7)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)nH * (ulong)TP) {
        const int q = (int)(i % (ulong)TP), h = (int)(i / (ulong)TP);
        lseT[i] = q < T ? lse[(ulong)q * (ulong)nH + (ulong)h] : 0.0f;
        dT[i] = q < T ? stats[1] * delta[(ulong)q * (ulong)nH + (ulong)h] : 0.0f;
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// forward

// 8-row fragments per step of the key (forward, dQ) or query (dK/dV) loop: 64 keys or queries, 32 in dQ (measured best on M2 Pro).
#define MGT_FL_NK_FWD 8
#define MGT_FL_NK_DQ 4
#define MGT_FL_NK_DKV 8

// O = softmax(scale * Q K^T [soft-capped, masked, + sink]) V and lse per row. Q, K: [T, heads*hd] f16; Vt: [nKV, hd, TP] f16 (flash_prep_t_kernel).
// Arguments as the HIP mgt_flash_fwd. Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads.
// Computed transposed, S^T = K Q^T and O^T = V^T P^T (fragment rows are keys or dims, columns the 8 query rows of a pass), so every operand
// fragment the inner loops read is a contiguous half2 of a row of K or Vt; the Q^T fragments do not depend on the key block and are kept in
// registers up to head size 128. A query's softmax statistics live in the 8 lanes of its column (lane bits 1, 2 and 4).
inline float mgt_fl_colmax(float v) {
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 4));
    return max(v, simd_shuffle_xor(v, 16));
}
inline float mgt_fl_colsum(float v) {
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 4);
    return v + simd_shuffle_xor(v, 16);
}

template <int HDMAX, int DSPLIT>
inline void mgt_fl_fwd(device const half* Q, device const half* K, device const half* Vt, device float* O, device float* lse, device const float* seg,
                       device const float* sinks, int T, int TP, int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg, int hasSink,
                       int hd, uint3 blockIdx, uint sg, uint lane) {
    constexpr int NDCMAX = HDMAX / DSPLIT / 8;
    constexpr bool QREG = false; // Q^T fragments held in registers
    const int DW = hd / DSPLIT, NDC = DW / 8, NC = hd / 8;
    const int rowTile = (int)sg / DSPLIT, dHalf = (int)sg % DSPLIT;
    const int h = (int)blockIdx.y, kvh = h / (nH / nKV);
    const int qw = nH * hd, kw = nKV * hd;
    const int r0 = (int)blockIdx.x * (64 / DSPLIT) + rowTile * 16;
    if (r0 >= T) return;
    int fm, fn;
    mgt_fl_coord(lane, fm, fn);
    for (int pass = 0; pass < 2; pass++) {
        const int R = r0 + pass * 8;
        if (R >= T) break;
        const int q0 = R + fn, q1 = q0 + 1; // the two query columns of this lane
        const bool ok0 = q0 < T, ok1 = q1 < T;
        int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        if (ok0) mgt_fl_span(q0, T, window, bidir, useSeg, seg, lo0, hi0);
        if (ok1) mgt_fl_span(q1, T, window, bidir, useSeg, seg, lo1, hi1);
        int tlo, thi, l1, h0;
        mgt_fl_span(R, T, window, bidir, useSeg, seg, tlo, h0);
        mgt_fl_span(min(R + 7, T - 1), T, window, bidir, useSeg, seg, l1, thi);
        // Q^T fragment c: element (dim c*8 + fm, query fn / fn + 1)
        device const half* qc0 = Q + (ulong)(ok0 ? q0 : 0) * (ulong)qw + (ulong)(h * hd + fm);
        device const half* qc1 = Q + (ulong)(ok1 ? q1 : 0) * (ulong)qw + (ulong)(h * hd + fm);
        simdgroup_float8x8 qt[QREG ? HDMAX / 8 : 1];
        if (QREG)
            for (int c = 0; c < NC; c++) mgt_fl_e(qt[c]) = float2(mgt_fl_h(qc0 + c * 8, ok0), mgt_fl_h(qc1 + c * 8, ok1));
        simdgroup_float8x8 acc[NDCMAX];
        for (int t = 0; t < NDCMAX && t < NDC; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1s = 0.0f;
        for (int kb = tlo & ~(8 * MGT_FL_NK_FWD - 1); kb < thi; kb += 8 * MGT_FL_NK_FWD) {
            simdgroup_float8x8 S[MGT_FL_NK_FWD]; // S^T: element (key kb + j*8 + fm, query fn / fn + 1)
            for (int j = 0; j < MGT_FL_NK_FWD; j++) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const half* kp[MGT_FL_NK_FWD];
            bool kok[MGT_FL_NK_FWD];
            for (int j = 0; j < MGT_FL_NK_FWD; j++) {
                const int key = kb + j * 8 + fm;
                kok[j] = key < T;
                kp[j] = K + (ulong)(kok[j] ? key : 0) * (ulong)kw + (ulong)(kvh * hd + fn);
            }
            for (int c = 0; c < NC; c++) {
                simdgroup_float8x8 b;
                if (QREG) b = qt[c];
                else mgt_fl_e(b) = float2(mgt_fl_h(qc0 + c * 8, ok0), mgt_fl_h(qc1 + c * 8, ok1));
                for (int j = 0; j < MGT_FL_NK_FWD; j++) {
                    simdgroup_float8x8 a;
                    mgt_fl_e(a) = mgt_fl_h2(kp[j] + c * 8, kok[j]);
                    simdgroup_multiply_accumulate(S[j], a, b, S[j]);
                }
            }
            float tm0 = -INFINITY, tm1 = -INFINITY;
            for (int j = 0; j < MGT_FL_NK_FWD; j++) {
                thread float2& e = mgt_fl_e(S[j]);
                const int key = kb + j * 8 + fm;
                float s0 = mgt_fl_score(e[0], scale, cap), s1 = mgt_fl_score(e[1], scale, cap);
                if (!ok0 || key < lo0 || key >= hi0) s0 = -INFINITY;
                if (!ok1 || key < lo1 || key >= hi1) s1 = -INFINITY;
                e = float2(s0, s1);
                tm0 = max(tm0, s0);
                tm1 = max(tm1, s1);
            }
            const float mn0 = max(m0, mgt_fl_colmax(tm0)), mn1 = max(m1, mgt_fl_colmax(tm1));
            const float a0 = (mn0 == -INFINITY) ? 1.0f : precise::exp(m0 - mn0), a1 = (mn1 == -INFINITY) ? 1.0f : precise::exp(m1 - mn1);
            m0 = mn0;
            m1 = mn1;
            float ps0 = 0.0f, ps1 = 0.0f;
            for (int j = 0; j < MGT_FL_NK_FWD; j++) {
                thread float2& e = mgt_fl_e(S[j]); // S^T[j] becomes P^T[j]
                const float p0 = (e[0] == -INFINITY) ? 0.0f : precise::exp(e[0] - mn0);
                const float p1 = (e[1] == -INFINITY) ? 0.0f : precise::exp(e[1] - mn1);
                e = float2(p0, p1);
                ps0 += p0;
                ps1 += p1;
            }
            l0 = l0 * a0 + ps0;
            l1s = l1s * a1 + ps1;
            if (a0 != 1.0f || a1 != 1.0f)
                for (int t = 0; t < NDCMAX && t < NDC; t++) mgt_fl_e(acc[t]) *= float2(a0, a1);
            for (int t = 0; t < NDCMAX && t < NDC; t++) {
                // V^T fragment: element (dim fm, key fn / fn + 1); TP is a multiple of 64 >= T: padded zeros
                device const half* vp = Vt + ((ulong)kvh * hd + (ulong)(dHalf * DW + t * 8 + fm)) * (ulong)TP + (ulong)(kb + fn);
                for (int j = 0; j < MGT_FL_NK_FWD; j++) {
                    simdgroup_float8x8 a;
                    mgt_fl_e(a) = float2(*(device const half2*)(vp + j * 8));
                    simdgroup_multiply_accumulate(acc[t], a, S[j], acc[t]);
                }
            }
        }
        float ls0 = mgt_fl_colsum(l0), ls1 = mgt_fl_colsum(l1s);
        float keep0 = 1.0f, keep1 = 1.0f;
        if (hasSink) {
            const float z = sinks[h];
            const float mm0 = max(m0, z), mm1 = max(m1, z);
            keep0 = (m0 == -INFINITY) ? 0.0f : precise::exp(m0 - mm0);
            keep1 = (m1 == -INFINITY) ? 0.0f : precise::exp(m1 - mm1);
            ls0 = ls0 * keep0 + precise::exp(z - mm0);
            ls1 = ls1 * keep1 + precise::exp(z - mm1);
            m0 = mm0;
            m1 = mm1;
        }
        const float inv0 = (ls0 > 0.0f) ? keep0 / ls0 : 0.0f, inv1 = (ls1 > 0.0f) ? keep1 / ls1 : 0.0f;
        if (fm == 0 && dHalf == 0) {
            if (ok0) lse[(ulong)q0 * (ulong)nH + (ulong)h] = (ls0 > 0.0f) ? m0 + precise::log(ls0) : -INFINITY;
            if (ok1) lse[(ulong)q1 * (ulong)nH + (ulong)h] = (ls1 > 0.0f) ? m1 + precise::log(ls1) : -INFINITY;
        }
        device float* o0 = O + (ulong)q0 * (ulong)qw + (ulong)(h * hd + dHalf * DW + fm);
        device float* o1 = O + (ulong)q1 * (ulong)qw + (ulong)(h * hd + dHalf * DW + fm);
        for (int t = 0; t < NDCMAX && t < NDC; t++) {
            const float2 e = mgt_fl_e(acc[t]);
            if (ok0) o0[t * 8] = e[0] * inv0;
            if (ok1) o1[t * 8] = e[1] * inv1;
        }
    }
}

#define MGT_FLASH_FWD_KERNEL(HD, DSPLIT)                                                                                                      \
    kernel void flash_attention_fwd_h##HD##_kernel(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],                       \
                                              device const half* Vt [[buffer(2)]], DF O [[buffer(3)]], DF lse [[buffer(4)]], CF seg [[buffer(5)]], \
                                              CF sinks [[buffer(6)]], KI T [[buffer(7)]], KI TP [[buffer(8)]], KI nH [[buffer(9)]],          \
                                              KI nKV [[buffer(10)]], KI window [[buffer(11)]], KI bidir [[buffer(12)]], KF scale [[buffer(13)]], \
                                              KF cap [[buffer(14)]], KI useSeg [[buffer(15)]], KI hasSink [[buffer(16)]], KI hd [[buffer(17)]], MGT_IDS) {         \
        mgt_fl_fwd<HD, DSPLIT>(Q, K, Vt, O, lse, seg, sinks, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hasSink, hd, blockIdx, simdId, simdLane); \
    }
MGT_FLASH_FWD_KERNEL(64, 1)
MGT_FLASH_FWD_KERNEL(128, 1)
MGT_FLASH_FWD_KERNEL(256, 1)
MGT_FLASH_FWD_KERNEL(512, 2)

// ---------------------------------------------------------------------------------------------------------------------------------
// backward

// dQ = dS K with dS = P * (dP - D) * scale (* cap term), P = exp(s - lse), dP = dO V^T; recomputed per 8-row fragment.
// Q, K, V, dO: [T, heads*hd] f16 (dO pre-scaled by dsc); Kt: [nKV, hd, TP] f16 (K transposed, zero padded); lseT, dT: [nH, TP] f32; stats: [3] f32; dQ: [T, nH*hd] f32 write.
// Arguments as the HIP mgt_flash_dq. Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads.
// Computed transposed like the forward: S^T = K Q^T, dP^T = V dO^T and dQ^T = K^T dS^T, so the fragments of the key loop are contiguous
// half2 of K, V and Kt rows; the query columns of a lane are R + fn and R + fn + 1.
template <int HDMAX, int DSPLIT>
inline void mgt_fl_dq(device const half* Q, device const half* K, device const half* V, device const half* dO, device const half* Kt,
                      device const float* lseT, device const float* dT, device const float* stats, device float* dQ, device const float* seg, int T,
                      int TP, int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg, int hd, uint3 blockIdx, uint sg, uint lane) {
    constexpr int NDCMAX = HDMAX / DSPLIT / 8;
    const int DW = hd / DSPLIT, NDC = DW / 8, NC = hd / 8;
    const int rowTile = (int)sg / DSPLIT, dHalf = (int)sg % DSPLIT;
    const int h = (int)blockIdx.y, kvh = h / (nH / nKV);
    const int qw = nH * hd, kw = nKV * hd;
    const int r0 = (int)blockIdx.x * (64 / DSPLIT) + rowTile * 16;
    if (r0 >= T) return;
    const float inv = stats[2];
    int fm, fn;
    mgt_fl_coord(lane, fm, fn);
    for (int pass = 0; pass < 2; pass++) {
        const int R = r0 + pass * 8;
        if (R >= T) break;
        const int q0 = R + fn, q1 = q0 + 1;
        const bool ok0 = q0 < T, ok1 = q1 < T;
        int lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
        if (ok0) mgt_fl_span(q0, T, window, bidir, useSeg, seg, lo0, hi0);
        if (ok1) mgt_fl_span(q1, T, window, bidir, useSeg, seg, lo1, hi1);
        int tlo, thi, l1, h0;
        mgt_fl_span(R, T, window, bidir, useSeg, seg, tlo, h0);
        mgt_fl_span(min(R + 7, T - 1), T, window, bidir, useSeg, seg, l1, thi);
        const float lse0 = ok0 ? lseT[(ulong)h * (ulong)TP + (ulong)q0] : 0.0f, lse1 = ok1 ? lseT[(ulong)h * (ulong)TP + (ulong)q1] : 0.0f;
        const float d0 = ok0 ? dT[(ulong)h * (ulong)TP + (ulong)q0] : 0.0f, d1 = ok1 ? dT[(ulong)h * (ulong)TP + (ulong)q1] : 0.0f;
        // Q^T and dO^T fragment c: element (dim c*8 + fm, query fn / fn + 1)
        const ulong qo0 = (ulong)(ok0 ? q0 : 0) * (ulong)qw + (ulong)(h * hd + fm), qo1 = (ulong)(ok1 ? q1 : 0) * (ulong)qw + (ulong)(h * hd + fm);
        simdgroup_float8x8 acc[NDCMAX];
        for (int t = 0; t < NDCMAX && t < NDC; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kb = tlo & ~(8 * MGT_FL_NK_DQ - 1); kb < thi; kb += 8 * MGT_FL_NK_DQ) {
            simdgroup_float8x8 S[MGT_FL_NK_DQ], DP[MGT_FL_NK_DQ]; // S^T, dP^T: element (key kb + j*8 + fm, query fn / fn + 1)
            for (int j = 0; j < MGT_FL_NK_DQ; j++) {
                S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                DP[j] = S[j];
            }
            ulong ko[MGT_FL_NK_DQ];
            bool kok[MGT_FL_NK_DQ];
            for (int j = 0; j < MGT_FL_NK_DQ; j++) {
                const int key = kb + j * 8 + fm;
                kok[j] = key < T;
                ko[j] = (ulong)(kok[j] ? key : 0) * (ulong)kw + (ulong)(kvh * hd + fn);
            }
            for (int c = 0; c < NC; c++) {
                simdgroup_float8x8 bq, bo;
                mgt_fl_e(bq) = float2(mgt_fl_h(Q + qo0 + c * 8, ok0), mgt_fl_h(Q + qo1 + c * 8, ok1));
                mgt_fl_e(bo) = float2(mgt_fl_h(dO + qo0 + c * 8, ok0), mgt_fl_h(dO + qo1 + c * 8, ok1));
                for (int j = 0; j < MGT_FL_NK_DQ; j++) {
                    simdgroup_float8x8 a, av;
                    mgt_fl_e(a) = mgt_fl_h2(K + ko[j] + c * 8, kok[j]);
                    mgt_fl_e(av) = mgt_fl_h2(V + ko[j] + c * 8, kok[j]);
                    simdgroup_multiply_accumulate(S[j], a, bq, S[j]);
                    simdgroup_multiply_accumulate(DP[j], av, bo, DP[j]);
                }
            }
            for (int j = 0; j < MGT_FL_NK_DQ; j++) { // S^T[j] becomes dS^T[j]
                thread float2& e = mgt_fl_e(S[j]);
                thread float2& dp = mgt_fl_e(DP[j]);
                const int key = kb + j * 8 + fm;
                const float sc0 = mgt_fl_score(e[0], scale, cap), sc1 = mgt_fl_score(e[1], scale, cap);
                const float p0 = (ok0 && key >= lo0 && key < hi0) ? precise::exp(sc0 - lse0) : 0.0f;
                const float p1 = (ok1 && key >= lo1 && key < hi1) ? precise::exp(sc1 - lse1) : 0.0f;
                e = float2(mgt_fl_ds(p0, dp[0], d0, sc0, scale, cap), mgt_fl_ds(p1, dp[1], d1, sc1, scale, cap));
            }
            for (int t = 0; t < NDCMAX && t < NDC; t++) { // K^T fragment: element (dim fm, key fn / fn + 1), a half2 of Kt
                device const half* kt = Kt + ((ulong)kvh * hd + (ulong)(dHalf * DW + t * 8 + fm)) * (ulong)TP + (ulong)(kb + fn);
                for (int j = 0; j < MGT_FL_NK_DQ; j++) {
                    simdgroup_float8x8 a;
                    mgt_fl_e(a) = float2(*(device const half2*)(kt + j * 8));
                    simdgroup_multiply_accumulate(acc[t], a, S[j], acc[t]);
                }
            }
        }
        device float* o0 = dQ + (ulong)q0 * (ulong)qw + (ulong)(h * hd + dHalf * DW + fm);
        device float* o1 = dQ + (ulong)q1 * (ulong)qw + (ulong)(h * hd + dHalf * DW + fm);
        for (int t = 0; t < NDCMAX && t < NDC; t++) {
            const float2 e = mgt_fl_e(acc[t]) * inv;
            if (ok0) o0[t * 8] = e[0];
            if (ok1) o1[t * 8] = e[1];
        }
    }
}

#define MGT_FLASH_DQ_KERNEL(HD, DSPLIT)                                                                                                       \
    kernel void flash_attention_bwd_dq_h##HD##_kernel(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],                    \
                                                 device const half* V [[buffer(2)]], device const half* dO [[buffer(3)]],                    \
                                                 device const half* Kt [[buffer(4)]], CF lseT [[buffer(5)]], CF dT [[buffer(6)]],            \
                                                 CF stats [[buffer(7)]], DF dQ [[buffer(8)]], CF seg [[buffer(9)]], KI T [[buffer(10)]],     \
                                                 KI TP [[buffer(11)]], KI nH [[buffer(12)]], KI nKV [[buffer(13)]], KI window [[buffer(14)]],  \
                                                 KI bidir [[buffer(15)]], KF scale [[buffer(16)]], KF cap [[buffer(17)]], KI useSeg [[buffer(18)]], \
                                                 KI hd [[buffer(19)]], MGT_IDS) {                                                                                \
        mgt_fl_dq<HD, DSPLIT>(Q, K, V, dO, Kt, lseT, dT, stats, dQ, seg, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hd, blockIdx, simdId, simdLane); \
    }
MGT_FLASH_DQ_KERNEL(64, 1)
MGT_FLASH_DQ_KERNEL(128, 1)
MGT_FLASH_DQ_KERNEL(256, 1)
MGT_FLASH_DQ_KERNEL(512, 2)

// dV = P^T dO and dK = dS^T Q per 8-key fragment, walking the query rows of every head of the kv group. The transposed scores S^T = K Q^T are
// formed directly (fragment rows are keys): the Q^T and dO^T operands of S^T and dP^T are contiguous half2 reads of the transposed, zero
// padded copies Qt and dOt, and the dS^T Q and P^T dO products read Q and dO row-major. MODE 1 = dV, 2 = dK, 3 = both.
// Arguments as the HIP mgt_flash_dkv. Launch: grid (ceil(T / (64 / DSPLIT)), nKV), 128 threads.
template <int HDMAX, int DSPLIT, int MODE>
inline void mgt_fl_dkv(device const half* Q, device const half* K, device const half* V, device const half* dO, device const half* Qt,
                       device const half* dOt, device const float* lseT,
                       device const float* dT, device const float* stats, device float* dK, device float* dV, device const float* seg,
                       device const float* segEnd, int T, int TP, int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg,
                       int hd, uint3 blockIdx, uint sg, uint lane) {
    constexpr int NDCMAX = HDMAX / DSPLIT / 8;
    const int DW = hd / DSPLIT, NDC = DW / 8, NC = hd / 8;
    constexpr bool WV = (MODE & 1) != 0, WK = (MODE & 2) != 0;
    const int keyTile = (int)sg / DSPLIT, dHalf = (int)sg % DSPLIT;
    const int kvh = (int)blockIdx.y, group = nH / nKV;
    const int qw = nH * hd, kw = nKV * hd;
    const int k0 = (int)blockIdx.x * (64 / DSPLIT) + keyTile * 16;
    if (k0 >= T) return;
    const float inv = stats[2];
    int fm, fn;
    mgt_fl_coord(lane, fm, fn);
    for (int pass = 0; pass < 2; pass++) {
        const int K0 = k0 + pass * 8;
        if (K0 >= T) break;
        const int k1 = min(K0 + 7, T - 1);
        const int key = K0 + fm;
        const bool keyOk = key < T;
        int qlo = bidir ? 0 : K0, qhi = T;
        if (!bidir) {
            if (window > 0) qhi = min(T, k1 + window);
            if (useSeg) qhi = min(qhi, (int)segEnd[k1]);
        }
        device const half* kRow = K + (ulong)(keyOk ? key : 0) * (ulong)kw + (ulong)(kvh * hd + fn);
        device const half* vRow = V + (ulong)(keyOk ? key : 0) * (ulong)kw + (ulong)(kvh * hd + fn);
        simdgroup_float8x8 accV[WV ? NDCMAX : 1], accK[WK ? NDCMAX : 1];
        for (int t = 0; t < (WV ? NDCMAX : 1); t++) accV[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int t = 0; t < (WK ? NDCMAX : 1); t++) accK[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int hg = 0; hg < group; hg++) {
            const int h = kvh * group + hg;
            for (int qb = qlo & ~(8 * MGT_FL_NK_DKV - 1); qb < qhi; qb += 8 * MGT_FL_NK_DKV) {
                simdgroup_float8x8 ST[MGT_FL_NK_DKV], DPT[MGT_FL_NK_DKV];
                for (int j = 0; j < MGT_FL_NK_DKV; j++) {
                    ST[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    DPT[j] = ST[j];
                }
                for (int c = 0; c < NC; c++) {
                    simdgroup_float8x8 a, av;
                    mgt_fl_e(a) = mgt_fl_h2(kRow + c * 8, keyOk);
                    if (WK) mgt_fl_e(av) = mgt_fl_h2(vRow + c * 8, keyOk);
                    // Q^T and dO^T fragments: element (dim fm, query fn / fn + 1), a half2 of the transposed copies (zero padded to TP)
                    const ulong toff = ((ulong)h * hd + (ulong)(c * 8 + fm)) * (ulong)TP + (ulong)(qb + fn);
                    for (int j = 0; j < MGT_FL_NK_DKV; j++) {
                        simdgroup_float8x8 b;
                        mgt_fl_e(b) = float2(*(device const half2*)(Qt + toff + j * 8));
                        simdgroup_multiply_accumulate(ST[j], a, b, ST[j]);
                        if (WK) {
                            simdgroup_float8x8 bo;
                            mgt_fl_e(bo) = float2(*(device const half2*)(dOt + toff + j * 8));
                            simdgroup_multiply_accumulate(DPT[j], av, bo, DPT[j]);
                        }
                    }
                }
                simdgroup_float8x8 PT[MGT_FL_NK_DKV];
                for (int j = 0; j < MGT_FL_NK_DKV; j++) { // ST[j] becomes dS^T[j], PT[j] = P^T[j]
                    thread float2& e = mgt_fl_e(ST[j]);
                    thread float2& dp = mgt_fl_e(DPT[j]);
                    thread float2& pe = mgt_fl_e(PT[j]);
                    for (int c = 0; c < 2; c++) {
                        const int q = qb + j * 8 + fn + c;
                        float p = 0.0f, ds = 0.0f;
                        if (q < T && keyOk) {
                            int lo = 0, hi = q + 1;
                            if (bidir) hi = T;
                            else {
                                if (window > 0) lo = max(lo, q - window + 1);
                                if (useSeg) lo = max(lo, (int)seg[q]);
                            }
                            if (key >= lo && key < hi) {
                                const float sc = mgt_fl_score(e[c], scale, cap);
                                p = precise::exp(sc - lseT[(ulong)h * (ulong)TP + (ulong)q]);
                                if (WK) ds = mgt_fl_ds(p, dp[c], dT[(ulong)h * (ulong)TP + (ulong)q], sc, scale, cap);
                            }
                        }
                        pe[c] = p;
                        e[c] = ds;
                    }
                }
                for (int t = 0; t < NDCMAX && t < NDC; t++) { // dO and Q fragments: element (query fm, dim fn)
                    const ulong doff = (ulong)h * hd + (ulong)(dHalf * DW + t * 8 + fn);
                    for (int j = 0; j < MGT_FL_NK_DKV; j++) {
                        const int q = qb + j * 8 + fm;
                        if (WV) {
                            simdgroup_float8x8 b;
                            mgt_fl_e(b) = mgt_fl_h2(dO + (ulong)q * (ulong)qw + doff, q < T);
                            simdgroup_multiply_accumulate(accV[t], PT[j], b, accV[t]);
                        }
                        if (WK) {
                            simdgroup_float8x8 b;
                            mgt_fl_e(b) = mgt_fl_h2(Q + (ulong)q * (ulong)qw + doff, q < T);
                            simdgroup_multiply_accumulate(accK[t], ST[j], b, accK[t]);
                        }
                    }
                }
            }
        }
        if (keyOk) {
            const ulong base = (ulong)key * (ulong)kw + (ulong)(kvh * hd + dHalf * DW + fn);
            for (int t = 0; t < NDCMAX && t < NDC; t++) {
                if (WV) {
                    const float2 e = mgt_fl_e(accV[t]) * inv;
                    dV[base + t * 8] = e[0];
                    dV[base + t * 8 + 1] = e[1];
                }
                if (WK) {
                    const float2 e = mgt_fl_e(accK[t]) * inv;
                    dK[base + t * 8] = e[0];
                    dK[base + t * 8 + 1] = e[1];
                }
            }
        }
    }
}

#define MGT_FLASH_DKV_KERNEL(NAME, HD, DSPLIT, MODE)                                                                                          \
    kernel void NAME(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]], device const half* V [[buffer(2)]],             \
                     device const half* dO [[buffer(3)]], device const half* Qt [[buffer(4)]], device const half* dOt [[buffer(5)]],          \
                     CF lseT [[buffer(6)]], CF dT [[buffer(7)]], CF stats [[buffer(8)]], DF dK [[buffer(9)]], DF dV [[buffer(10)]],           \
                     CF seg [[buffer(11)]], CF segEnd [[buffer(12)]], KI T [[buffer(13)]], KI TP [[buffer(14)]], KI nH [[buffer(15)]],        \
                     KI nKV [[buffer(16)]], KI window [[buffer(17)]], KI bidir [[buffer(18)]], KF scale [[buffer(19)]], KF cap [[buffer(20)]], \
                     KI useSeg [[buffer(21)]], KI hd [[buffer(22)]], MGT_IDS) {                                                                                \
        mgt_fl_dkv<HD, DSPLIT, MODE>(Q, K, V, dO, Qt, dOt, lseT, dT, stats, dK, dV, seg, segEnd, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hd, blockIdx, \
                                     simdId, simdLane);                                                                                  \
    }
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dkv_h64_kernel, 64, 1, 3)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dkv_h128_kernel, 128, 1, 3)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dv_h256_kernel, 256, 1, 1)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dk_h256_kernel, 256, 1, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dv_h512_kernel, 512, 2, 1)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dk_h512_kernel, 512, 2, 2)
