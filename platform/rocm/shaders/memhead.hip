#ifndef MEMHEAD_HIP
#define MEMHEAD_HIP

#include "common.hip"

#define MG_MEMHEAD_THREADS 512

// Exact scale of the memory head: scatters key weights w_i = wt_i * exp(kb * (scores - 1)) into the dense numerators R and the mass Ze.
// scores: [m, n] f32 read; tok: [n] i32 read; wt: [n] f32 read; R: [m, V] f32 accumulate; Ze: [m] f32 accumulate; m: rows; n: stored places; V: vocab size; kb: kernel sharpness.
// Launch: (ceil(n/256), m) blocks of 256 threads; x = place index, y = row; float atomics accumulate (sums commute, rounding order is not fixed).
extern "C" __global__ void memhead_scatter_kernel(
    const float* scores, const int* tok, const float* wt, float* R, float* Ze, int m, int n, int V, float kb
) {
    const int r = (int)blockIdx.y;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    float w = 0.0f;
    if (i < n) {
        const int t = tok[i];
        const float wi = wt[i];
        if (t >= 0 && t < V && wi > 0.0f) {
            w = wi * expf(kb * (scores[(size_t)r * n + i] - 1.0f));
            if (w > 1.0e-30f) atomicAdd(&R[(size_t)r * V + t], w); else w = 0.0f;
        }
    }
    w = mg_block_reduce_sum(w);
    if (threadIdx.x == 0 && w > 0.0f) atomicAdd(&Ze[r], w);
}

// Coarse scale write: S[dict(tok_i)] += signVal * phi_i and S[0] += signVal * phi_i.
// S: [dictCap, Dp] f32 accumulate; phi: [n, Dp] f32 read; didx: [n] i32 read (dictionary id, < 1 = skip); signVal: +1 add / -1 remove; n: places; Dp: feature width.
// Launch: (ceil(Dp/256), n) blocks of 256 threads; x = feature, y = place; float atomics accumulate.
extern "C" __global__ void memhead_dict_add_kernel(
    float* S, const float* phi, const int* didx, float signVal, int n, int Dp
) {
    const int i = (int)blockIdx.y;
    const int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n || j >= Dp) return;
    const int d = didx[i];
    if (d < 1) return;
    const float v = signVal * phi[(size_t)i * Dp + j];
    atomicAdd(&S[(size_t)d * Dp + j], v);
    atomicAdd(&S[j], v);
}

// Combines model and memory per row, p' = (c0 p + gE R + gC/n N(dict)) / (c0 + gE Ze + gC N(0)/n) with c0 = kappa / (1 - max p + eps); writes log p' in place over the logits and clears R and Ze.
// logits: [m, V] f32 read/write; R: [m, V] f32 read/clear; Ze: [m] f32 read/clear; N: [m, dictCap] f32 read; dictIdx: [V] i32 read; params: [8] f32 (softcap, kappa, eps, gE, gC, n live, 0, 0); stats: [m, 8] f32 write or null (Ze, N0/n, max p, c0, mixture weight, log-sum-exp, 0, 0); m: rows; V: vocab; dictCap: dictionary stride.
// Launch: m blocks of MG_MEMHEAD_THREADS (512) threads; one block per row. Rows with negligible evidence keep their logits.
extern "C" __global__ void memhead_mix_kernel(
    float* logits, float* R, float* Ze, const float* N, const int* dictIdx, const float* params, float* stats, int m, int V, int dictCap
) {
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    const float cap = params[0], kappa = params[1], eps = params[2], gE = params[3], gC = params[4], nLive = fmaxf(params[5], 1.0f);
    float* row = logits + (size_t)r * V;
    float* rr = R + (size_t)r * V;
    const float* nr = N + (size_t)r * dictCap;
    const float ze = Ze[r];
    const float zc = fmaxf(nr[0], 0.0f);
    const float wE = gE * ze, wC = gC * zc / nLive;
    // max and log-sum-exp of the (softcapped) model logits
    float mx = -3.0e38f;
    for (int v = tid; v < V; v += MG_MEMHEAD_THREADS) {
        float x = row[v];
        if (cap > 0.0f) x = cap * tanhf(x / cap);
        mx = fmaxf(mx, x);
    }
    mx = mg_block_reduce_max(mx);
    float sum = 0.0f;
    for (int v = tid; v < V; v += MG_MEMHEAD_THREADS) {
        float x = row[v];
        if (cap > 0.0f) x = cap * tanhf(x / cap);
        sum += expf(x - mx);
    }
    sum = mg_block_reduce_sum(sum);
    const float lse = mx + logf(sum);
    const float pmax = 1.0f / sum;  // exp(mx - lse)
    const float c0 = kappa / fmaxf(1.0f - pmax + eps, 1.0e-6f);
    const bool active = (wE + wC) > 1.0e-9f * c0;
    if (active) {
        const float inv = 1.0f / (c0 + wE + wC);
        for (int v = tid; v < V; v += MG_MEMHEAD_THREADS) {
            float x = row[v];
            if (cap > 0.0f) x = cap * tanhf(x / cap);
            const float p = expf(x - lse);
            float cn = 0.0f;
            const int dj = dictIdx[v];
            if (dj >= 1) cn = fmaxf(nr[dj], 0.0f);
            const float num = c0 * p + gE * rr[v] + (gC / nLive) * cn;
            row[v] = logf(fmaxf(num * inv, 1.0e-30f));
        }
    }
    for (int v = tid; v < V; v += MG_MEMHEAD_THREADS) rr[v] = 0.0f;
    if (tid == 0) {
        Ze[r] = 0.0f;
        if (stats != nullptr) {
            stats[r * 8 + 0] = ze;
            stats[r * 8 + 1] = zc / nLive;
            stats[r * 8 + 2] = pmax;
            stats[r * 8 + 3] = c0;
            stats[r * 8 + 4] = active ? (wE + wC) / (c0 + wE + wC) : 0.0f;
            stats[r * 8 + 5] = lse;
            stats[r * 8 + 6] = 0.0f;
            stats[r * 8 + 7] = 0.0f;
        }
    }
}

#endif // MEMHEAD_HIP
