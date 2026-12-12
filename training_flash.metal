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

#define MGT_FL_NK 4 // 8-key fragments per step (32 keys)

// O = softmax(scale * Q K^T [soft-capped, masked, + sink]) V and lse per row. Q, K: [T, heads*hd] f16; Vt: [nKV, hd, TP] f16 (flash_prep_t_kernel).
// Arguments as the HIP mgt_flash_fwd. Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads.
template <int HDMAX, int DSPLIT>
inline void mgt_fl_fwd(device const half* Q, device const half* K, device const half* Vt, device float* O, device float* lse, device const float* seg,
                       device const float* sinks, int T, int TP, int nH, int nKV, int window, int bidir, float scale, float cap, int useSeg, int hasSink,
                       int hd, uint3 blockIdx, uint sg, uint lane) {
    constexpr int NDCMAX = HDMAX / DSPLIT / 8;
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
        const int row = R + fm;
        const bool rowOk = row < T;
        int lo = 0, hi = 0;
        if (rowOk) mgt_fl_span(row, T, window, bidir, useSeg, seg, lo, hi);
        int tlo, thi, l1, h0;
        mgt_fl_span(R, T, window, bidir, useSeg, seg, tlo, h0);
        mgt_fl_span(min(R + 7, T - 1), T, window, bidir, useSeg, seg, l1, thi);
        device const half* qRow = Q + (ulong)(rowOk ? row : 0) * (ulong)qw + (ulong)(h * hd + fn);
        simdgroup_float8x8 acc[NDCMAX];
        for (int t = 0; t < NDCMAX && t < NDC; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float m = -INFINITY, l = 0.0f;
        for (int kb = tlo & ~(8 * MGT_FL_NK - 1); kb < thi; kb += 8 * MGT_FL_NK) {
            simdgroup_float8x8 S[MGT_FL_NK];
            for (int j = 0; j < MGT_FL_NK; j++) S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int c = 0; c < NC; c++) {
                simdgroup_float8x8 a;
                mgt_fl_e(a) = mgt_fl_h2(qRow + c * 8, rowOk);
                for (int j = 0; j < MGT_FL_NK; j++) { // K^T fragment: element (dim fm, key fn)
                    const int key = kb + j * 8 + fn;
                    device const half* kp = K + (ulong)(h / (nH / nKV)) * hd + (ulong)(c * 8 + fm);
                    simdgroup_float8x8 b;
                    mgt_fl_e(b) = float2(mgt_fl_h(kp + (ulong)key * (ulong)kw, key < T), mgt_fl_h(kp + (ulong)(key + 1) * (ulong)kw, key + 1 < T));
                    simdgroup_multiply_accumulate(S[j], a, b, S[j]);
                }
            }
            float x[MGT_FL_NK][2];
            float tmax = -INFINITY;
            for (int j = 0; j < MGT_FL_NK; j++) {
                thread float2& e = mgt_fl_e(S[j]);
                for (int c = 0; c < 2; c++) {
                    const int key = kb + j * 8 + fn + c;
                    float s = mgt_fl_score(e[c], scale, cap);
                    if (!rowOk || key < lo || key >= hi) s = -INFINITY;
                    x[j][c] = s;
                    tmax = max(tmax, s);
                }
            }
            tmax = mgt_fl_rowmax(tmax);
            const float mn = max(m, tmax);
            const float alpha = (mn == -INFINITY) ? 1.0f : precise::exp(m - mn);
            m = mn;
            float psum = 0.0f;
            for (int j = 0; j < MGT_FL_NK; j++) {
                thread float2& e = mgt_fl_e(S[j]); // S[j] becomes P[j]
                for (int c = 0; c < 2; c++) {
                    const float p = (x[j][c] == -INFINITY) ? 0.0f : precise::exp(x[j][c] - mn);
                    e[c] = p;
                    psum += p;
                }
            }
            l = l * alpha + psum;
            if (alpha != 1.0f)
                for (int t = 0; t < NDCMAX && t < NDC; t++) mgt_fl_e(acc[t]) *= alpha;
            for (int t = 0; t < NDCMAX && t < NDC; t++) {
                device const half* vp = Vt + ((ulong)kvh * hd + (ulong)(dHalf * DW + t * 8 + fn)) * (ulong)TP; // V fragment: element (key fm, dim fn)
                for (int j = 0; j < MGT_FL_NK; j++) {
                    const int key = kb + j * 8 + fm;
                    simdgroup_float8x8 b;
                    mgt_fl_e(b) = float2((float)vp[key], (float)vp[(ulong)TP + (ulong)key]); // TP is a multiple of 64 >= T: padded zeros
                    simdgroup_multiply_accumulate(acc[t], S[j], b, acc[t]);
                }
            }
        }
        float lsum = mgt_fl_rowsum(l);
        float keep = 1.0f;
        if (hasSink) {
            const float z = sinks[h];
            const float mm = max(m, z);
            keep = (m == -INFINITY) ? 0.0f : precise::exp(m - mm);
            lsum = lsum * keep + precise::exp(z - mm);
            m = mm;
        }
        const float inv = (lsum > 0.0f) ? keep / lsum : 0.0f;
        if (rowOk && fn == 0 && dHalf == 0) lse[(ulong)row * (ulong)nH + (ulong)h] = (lsum > 0.0f) ? m + precise::log(lsum) : -INFINITY;
        if (rowOk) {
            device float* orow = O + (ulong)row * (ulong)qw + (ulong)(h * hd + dHalf * DW + fn);
            for (int t = 0; t < NDCMAX && t < NDC; t++) {
                const float2 e = mgt_fl_e(acc[t]) * inv;
                orow[t * 8] = e[0];
                orow[t * 8 + 1] = e[1];
            }
        }
    }
}

#define MGT_FLASH_FWD_KERNEL(HD, DSPLIT)                                                                                                      \
    kernel void flash_attention_fwd_h##HD##_kernel(device const half* Q [[buffer(0)]], device const half* K [[buffer(1)]],                       \
                                              device const half* Vt [[buffer(2)]], DF O [[buffer(3)]], DF lse [[buffer(4)]], CF seg [[buffer(5)]], \
                                              CF sinks [[buffer(6)]], KI T [[buffer(7)]], KI TP [[buffer(8)]], KI nH [[buffer(9)]],          \
                                              KI nKV [[buffer(10)]], KI window [[buffer(11)]], KI bidir [[buffer(12)]], KF scale [[buffer(13)]], \
                                              KF cap [[buffer(14)]], KI useSeg [[buffer(15)]], KI hasSink [[buffer(16)]], KI hd [[buffer(17)]], MGT_IDS) {         \
        if (hd == HD) mgt_fl_fwd<HD, DSPLIT>(Q, K, Vt, O, lse, seg, sinks, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hasSink, HD, blockIdx, simdId, simdLane); \
        else mgt_fl_fwd<HD, DSPLIT>(Q, K, Vt, O, lse, seg, sinks, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hasSink, hd, blockIdx, simdId, simdLane); \
    }
MGT_FLASH_FWD_KERNEL(64, 1)
MGT_FLASH_FWD_KERNEL(128, 1)
MGT_FLASH_FWD_KERNEL(256, 1)
MGT_FLASH_FWD_KERNEL(512, 2)

// ---------------------------------------------------------------------------------------------------------------------------------
// backward

// dQ = dS K with dS = P * (dP - D) * scale (* cap term), P = exp(s - lse), dP = dO V^T; recomputed per 8-row fragment.
// Q, K, V, dO: [T, heads*hd] f16 (dO pre-scaled by dsc); Kt: unused here (ROCm's layout; the fragments read K row-major); lseT, dT: [nH, TP] f32; stats: [3] f32; dQ: [T, nH*hd] f32 write.
// Arguments as the HIP mgt_flash_dq. Launch: grid (ceil(T / (64 / DSPLIT)), nH), 128 threads.
template <int HDMAX, int DSPLIT>
inline void mgt_fl_dq(device const half* Q, device const half* K, device const half* V, device const half* dO, device const float* lseT,
                      device const float* dT, device const float* stats, device float* dQ, device const float* seg, int T, int TP, int nH, int nKV,
                      int window, int bidir, float scale, float cap, int useSeg, int hd, uint3 blockIdx, uint sg, uint lane) {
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
        const int row = R + fm;
        const bool rowOk = row < T;
        int lo = 0, hi = 0;
        if (rowOk) mgt_fl_span(row, T, window, bidir, useSeg, seg, lo, hi);
        int tlo, thi, l1, h0;
        mgt_fl_span(R, T, window, bidir, useSeg, seg, tlo, h0);
        mgt_fl_span(min(R + 7, T - 1), T, window, bidir, useSeg, seg, l1, thi);
        const float lseRow = rowOk ? lseT[(ulong)h * (ulong)TP + (ulong)row] : 0.0f;
        const float dRow = rowOk ? dT[(ulong)h * (ulong)TP + (ulong)row] : 0.0f;
        device const half* qRow = Q + (ulong)(rowOk ? row : 0) * (ulong)qw + (ulong)(h * hd + fn);
        device const half* oRow = dO + (ulong)(rowOk ? row : 0) * (ulong)qw + (ulong)(h * hd + fn);
        simdgroup_float8x8 acc[NDCMAX];
        for (int t = 0; t < NDCMAX && t < NDC; t++) acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kb = tlo & ~(8 * MGT_FL_NK - 1); kb < thi; kb += 8 * MGT_FL_NK) {
            simdgroup_float8x8 S[MGT_FL_NK], DP[MGT_FL_NK];
            for (int j = 0; j < MGT_FL_NK; j++) {
                S[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                DP[j] = S[j];
            }
            for (int c = 0; c < NC; c++) {
                simdgroup_float8x8 a, ao;
                mgt_fl_e(a) = mgt_fl_h2(qRow + c * 8, rowOk);
                mgt_fl_e(ao) = mgt_fl_h2(oRow + c * 8, rowOk);
                for (int j = 0; j < MGT_FL_NK; j++) { // K^T and V^T fragments: element (dim fm, key fn)
                    const int key = kb + j * 8 + fn;
                    const ulong off = (ulong)kvh * hd + (ulong)(c * 8 + fm);
                    simdgroup_float8x8 b, bv;
                    mgt_fl_e(b) = float2(mgt_fl_h(K + off + (ulong)key * (ulong)kw, key < T), mgt_fl_h(K + off + (ulong)(key + 1) * (ulong)kw, key + 1 < T));
                    mgt_fl_e(bv) = float2(mgt_fl_h(V + off + (ulong)key * (ulong)kw, key < T), mgt_fl_h(V + off + (ulong)(key + 1) * (ulong)kw, key + 1 < T));
                    simdgroup_multiply_accumulate(S[j], a, b, S[j]);
                    simdgroup_multiply_accumulate(DP[j], ao, bv, DP[j]);
                }
            }
            for (int j = 0; j < MGT_FL_NK; j++) { // S[j] becomes dS[j]
                thread float2& e = mgt_fl_e(S[j]);
                thread float2& dp = mgt_fl_e(DP[j]);
                for (int c = 0; c < 2; c++) {
                    const int key = kb + j * 8 + fn + c;
                    const float sc = mgt_fl_score(e[c], scale, cap);
                    const bool ok = rowOk && key >= lo && key < hi;
                    const float p = ok ? precise::exp(sc - lseRow) : 0.0f;
                    e[c] = mgt_fl_ds(p, dp[c], dRow, sc, scale, cap);
                }
            }
            for (int t = 0; t < NDCMAX && t < NDC; t++) { // K fragment: element (key fm, dim fn)
                for (int j = 0; j < MGT_FL_NK; j++) {
                    const int key = kb + j * 8 + fm;
                    simdgroup_float8x8 b;
                    mgt_fl_e(b) = mgt_fl_h2(K + (ulong)key * (ulong)kw + (ulong)(kvh * hd + dHalf * DW + t * 8 + fn), key < T);
                    simdgroup_multiply_accumulate(acc[t], S[j], b, acc[t]);
                }
            }
        }
        if (rowOk) {
            device float* orow = dQ + (ulong)row * (ulong)qw + (ulong)(h * hd + dHalf * DW + fn);
            for (int t = 0; t < NDCMAX && t < NDC; t++) {
                const float2 e = mgt_fl_e(acc[t]) * inv;
                orow[t * 8] = e[0];
                orow[t * 8 + 1] = e[1];
            }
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
        mgt_fl_dq<HD, DSPLIT>(Q, K, V, dO, lseT, dT, stats, dQ, seg, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hd, blockIdx, simdId, simdLane); \
    }
MGT_FLASH_DQ_KERNEL(64, 1)
MGT_FLASH_DQ_KERNEL(128, 1)
MGT_FLASH_DQ_KERNEL(256, 1)
MGT_FLASH_DQ_KERNEL(512, 2)

// dV = P^T dO and dK = dS^T Q per 8-key fragment, walking the query rows of every head of the kv group. The transposed scores S^T = K Q^T are
// formed directly (fragment rows are keys), so dO and Q are read row-major; Qt and dOt (ROCm's layouts) are unused. MODE 1 = dV, 2 = dK, 3 = both.
// Arguments as the HIP mgt_flash_dkv. Launch: grid (ceil(T / (64 / DSPLIT)), nKV), 128 threads.
template <int HDMAX, int DSPLIT, int MODE>
inline void mgt_fl_dkv(device const half* Q, device const half* K, device const half* V, device const half* dO, device const float* lseT,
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
            for (int qb = qlo & ~(8 * MGT_FL_NK - 1); qb < qhi; qb += 8 * MGT_FL_NK) {
                simdgroup_float8x8 ST[MGT_FL_NK], DPT[MGT_FL_NK];
                for (int j = 0; j < MGT_FL_NK; j++) {
                    ST[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    DPT[j] = ST[j];
                }
                for (int c = 0; c < NC; c++) {
                    simdgroup_float8x8 a, av;
                    mgt_fl_e(a) = mgt_fl_h2(kRow + c * 8, keyOk);
                    if (WK) mgt_fl_e(av) = mgt_fl_h2(vRow + c * 8, keyOk);
                    for (int j = 0; j < MGT_FL_NK; j++) { // Q^T and dO^T fragments: element (dim fm, query fn)
                        const int q = qb + j * 8 + fn;
                        const ulong off = (ulong)h * hd + (ulong)(c * 8 + fm);
                        simdgroup_float8x8 b;
                        mgt_fl_e(b) = float2(mgt_fl_h(Q + off + (ulong)q * (ulong)qw, q < T), mgt_fl_h(Q + off + (ulong)(q + 1) * (ulong)qw, q + 1 < T));
                        simdgroup_multiply_accumulate(ST[j], a, b, ST[j]);
                        if (WK) {
                            simdgroup_float8x8 bo;
                            mgt_fl_e(bo) = float2(mgt_fl_h(dO + off + (ulong)q * (ulong)qw, q < T), mgt_fl_h(dO + off + (ulong)(q + 1) * (ulong)qw, q + 1 < T));
                            simdgroup_multiply_accumulate(DPT[j], av, bo, DPT[j]);
                        }
                    }
                }
                simdgroup_float8x8 PT[MGT_FL_NK];
                for (int j = 0; j < MGT_FL_NK; j++) { // ST[j] becomes dS^T[j], PT[j] = P^T[j]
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
                    for (int j = 0; j < MGT_FL_NK; j++) {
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
        mgt_fl_dkv<HD, DSPLIT, MODE>(Q, K, V, dO, lseT, dT, stats, dK, dV, seg, segEnd, T, TP, nH, nKV, window, bidir, scale, cap, useSeg, hd, blockIdx, \
                                     simdId, simdLane);                                                                                  \
    }
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dkv_h64_kernel, 64, 1, 3)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dkv_h128_kernel, 128, 1, 3)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dv_h256_kernel, 256, 1, 1)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dk_h256_kernel, 256, 1, 2)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dv_h512_kernel, 512, 2, 1)
MGT_FLASH_DKV_KERNEL(flash_attention_bwd_dk_h512_kernel, 512, 2, 2)
