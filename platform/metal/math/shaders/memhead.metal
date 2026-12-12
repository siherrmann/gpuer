#include <metal_stdlib>
using namespace metal;

#define MG_MEMHEAD_THREADS 512

// Adds v to the float stored in *p with a compare-exchange loop on its bit pattern (MSL without atomic<float>).
// p: float accumulator viewed as atomic_uint; v: value to add.
// Per-thread helper, no launch geometry; the sums commute so order only changes fp32 rounding.
inline void mg_memhead_atomic_add(device atomic_uint* p, float v) {
    uint old = atomic_load_explicit(p, memory_order_relaxed);
    while (true) {
        uint nw = as_type<uint>(as_type<float>(old) + v);
        if (atomic_compare_exchange_weak_explicit(p, &old, nw, memory_order_relaxed, memory_order_relaxed)) break;
    }
}

// Sum of v over a threadgroup of up to 1024 threads; every thread must call and every thread receives the result.
// v: per-thread value; red: threadgroup scratch of at least 32 floats; tid: thread in threadgroup; tgSize: threads per threadgroup.
// Helper for a whole threadgroup, no launch geometry.
inline float mg_memhead_block_sum(float v, threadgroup float* red, uint tid, uint tgSize) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) red[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    const uint nSg = (tgSize + 31u) / 32u;
    for (uint i = 0; i < nSg; ++i) t += red[i];
    return t;
}

// Maximum of v over a threadgroup of up to 1024 threads; every thread must call and every thread receives the result.
// v: per-thread value; red: threadgroup scratch of at least 32 floats; tid: thread in threadgroup; tgSize: threads per threadgroup.
// Helper for a whole threadgroup, no launch geometry.
inline float mg_memhead_block_max(float v, threadgroup float* red, uint tid, uint tgSize) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) red[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = -3.0e38f;
    const uint nSg = (tgSize + 31u) / 32u;
    for (uint i = 0; i < nSg; ++i) t = max(t, red[i]);
    return t;
}

// Exact scale of the memory head: scatters key weights w_i = wt_i * exp(kb * (scores - 1)) into the dense numerators R and the mass Ze.
// scores: [m, n] f32 read; tok: [n] i32 read; wt: [n] f32 read; R: [m, V] f32 accumulate; Ze: [m] f32 accumulate; m: rows; n: stored places; V: vocab size; kb: kernel sharpness.
// Launch: (ceil(n/256), m) threadgroups of 256 threads; x = place index, y = row; float atomics accumulate (sums commute, rounding order is not fixed).
kernel void memhead_scatter_kernel(
    device const float* scores [[buffer(0)]],
    device const int* tok [[buffer(1)]],
    device const float* wt [[buffer(2)]],
    device atomic_uint* R [[buffer(3)]],
    device atomic_uint* Ze [[buffer(4)]],
    constant int32_t& m [[buffer(5)]],
    constant int32_t& n [[buffer(6)]],
    constant int32_t& V [[buffer(7)]],
    constant float& kb [[buffer(8)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]],
    uint2 tgSize__v [[threads_per_threadgroup]]
) { const uint tid = tid__v.x; const uint tgSize = tgSize__v.x;
    threadgroup float red[32];
    const int r = (int)tgp.y;
    const int i = (int)(tgp.x * tgSize + tid);
    float w = 0.0f;
    if (i < n) {
        const int t = tok[i];
        const float wi = wt[i];
        if (t >= 0 && t < V && wi > 0.0f) {
            w = wi * exp(kb * (scores[(size_t)r * n + i] - 1.0f));
            if (w > 1.0e-30f) mg_memhead_atomic_add(R + (size_t)r * V + t, w); else w = 0.0f;
        }
    }
    w = mg_memhead_block_sum(w, red, tid, tgSize);
    if (tid == 0 && w > 0.0f) mg_memhead_atomic_add(Ze + r, w);
}

// Coarse scale write: S[dict(tok_i)] += signVal * phi_i and S[0] += signVal * phi_i.
// S: [dictCap, Dp] f32 accumulate; phi: [n, Dp] f32 read; didx: [n] i32 read (dictionary id, < 1 = skip); signVal: +1 add / -1 remove; n: places; Dp: feature width.
// Launch: (ceil(Dp/256), n) threadgroups of 256 threads; x = feature, y = place; float atomics accumulate.
kernel void memhead_dict_add_kernel(
    device atomic_uint* S [[buffer(0)]],
    device const float* phi [[buffer(1)]],
    device const int* didx [[buffer(2)]],
    constant float& signVal [[buffer(3)]],
    constant int32_t& n [[buffer(4)]],
    constant int32_t& Dp [[buffer(5)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]],
    uint2 tgSize__v [[threads_per_threadgroup]]
) { const uint tid = tid__v.x; const uint tgSize = tgSize__v.x;
    const int i = (int)tgp.y;
    const int j = (int)(tgp.x * tgSize + tid);
    if (i >= n || j >= Dp) return;
    const int d = didx[i];
    if (d < 1) return;
    const float v = signVal * phi[(size_t)i * Dp + j];
    mg_memhead_atomic_add(S + (size_t)d * Dp + j, v);
    mg_memhead_atomic_add(S + j, v);
}

// Combines model and memory per row, p' = (c0 p + gE R + gC/n N(dict)) / (c0 + gE Ze + gC N(0)/n) with c0 = kappa / (1 - max p + eps); writes log p' in place over the logits and clears R and Ze.
// logits: [m, V] f32 read/write; R: [m, V] f32 read/clear; Ze: [m] f32 read/clear; N: [m, dictCap] f32 read; dictIdx: [V] i32 read; params: [8] f32 (softcap, kappa, eps, gE, gC, n live, 0, 0); stats: [m, 8] f32 write or null (Ze, N0/n, max p, c0, mixture weight, log-sum-exp, 0, 0); m: rows; V: vocab; dictCap: dictionary stride.
// Launch: m threadgroups of MG_MEMHEAD_THREADS (512) threads; one threadgroup per row. Rows with negligible evidence keep their logits.
kernel void memhead_mix_kernel(
    device float* logits [[buffer(0)]],
    device float* R [[buffer(1)]],
    device float* Ze [[buffer(2)]],
    device const float* N [[buffer(3)]],
    device const int* dictIdx [[buffer(4)]],
    device const float* params [[buffer(5)]],
    device float* stats [[buffer(6)]],
    constant int32_t& m [[buffer(7)]],
    constant int32_t& V [[buffer(8)]],
    constant int32_t& dictCap [[buffer(9)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    threadgroup float red[32];
    const float cap = params[0], kappa = params[1], eps = params[2], gE = params[3], gC = params[4], nLive = max(params[5], 1.0f);
    device float* row = logits + (size_t)r * V;
    device float* rr = R + (size_t)r * V;
    device const float* nr = N + (size_t)r * dictCap;
    const float ze = Ze[r];
    const float zc = max(nr[0], 0.0f);
    const float wE = gE * ze, wC = gC * zc / nLive;
    // max and log-sum-exp of the (softcapped) model logits
    float mx = -3.0e38f;
    for (int v = (int)tid; v < V; v += MG_MEMHEAD_THREADS) {
        float x = row[v];
        if (cap > 0.0f) x = cap * tanh(x / cap);
        mx = max(mx, x);
    }
    mx = mg_memhead_block_max(mx, red, tid, tgSize);
    float sum = 0.0f;
    for (int v = (int)tid; v < V; v += MG_MEMHEAD_THREADS) {
        float x = row[v];
        if (cap > 0.0f) x = cap * tanh(x / cap);
        sum += exp(x - mx);
    }
    sum = mg_memhead_block_sum(sum, red, tid, tgSize);
    const float lse = mx + log(sum);
    const float pmax = 1.0f / sum;  // exp(mx - lse)
    const float c0 = kappa / max(1.0f - pmax + eps, 1.0e-6f);
    const bool act = (wE + wC) > 1.0e-9f * c0;
    if (act) {
        const float inv = 1.0f / (c0 + wE + wC);
        for (int v = (int)tid; v < V; v += MG_MEMHEAD_THREADS) {
            float x = row[v];
            if (cap > 0.0f) x = cap * tanh(x / cap);
            const float p = exp(x - lse);
            float cn = 0.0f;
            const int dj = dictIdx[v];
            if (dj >= 1) cn = max(nr[dj], 0.0f);
            const float num = c0 * p + gE * rr[v] + (gC / nLive) * cn;
            row[v] = log(max(num * inv, 1.0e-30f));
        }
    }
    for (int v = (int)tid; v < V; v += MG_MEMHEAD_THREADS) rr[v] = 0.0f;
    if (tid == 0) {
        Ze[r] = 0.0f;
        if (stats != nullptr) {
            stats[r * 8 + 0] = ze;
            stats[r * 8 + 1] = zc / nLive;
            stats[r * 8 + 2] = pmax;
            stats[r * 8 + 3] = c0;
            stats[r * 8 + 4] = act ? (wE + wC) / (c0 + wE + wC) : 0.0f;
            stats[r * 8 + 5] = lse;
            stats[r * 8 + 6] = 0.0f;
            stats[r * 8 + 7] = 0.0f;
        }
    }
}
