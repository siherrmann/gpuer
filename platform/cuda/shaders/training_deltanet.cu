#ifndef TRAINING_DELTANET_CU
#define TRAINING_DELTANET_CU

#include "common.cu"
#include "training_elementwise.cu"
#include "training_norm.cu"

// Depthwise causal conv pre-activation: pre[t,c] = sum_k w[c,k] * x[t-(K-1)+k, c], zero left padding.
// x: [T, C] f32 read; w: [C, K] f32 read; t: time step; c: channel; C: channels; K: kernel width.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_conv_pre(const float* x, const float* w, int t, int c, int C, int K) {
    float s = 0.0f;
    for (int k = 0; k < K; k++) {
        int tt = t - (K - 1) + k;
        if (tt >= 0) s += w[(size_t)c * K + k] * x[(size_t)tt * C + c];
    }
    return s;
}

// Depthwise causal conv forward (training starts from an empty conv history): y = act(pre), act = MGT_ACT_* kind or -1 for none.
// x: [T, C] f32 read; w: [C, K] f32 read; y: [T, C] f32 write; T: steps; C: channels; K: kernel width; act: activation kind, -1 = none.
// Launch: 1D over T * C, any grid size, 256 threads per block.
extern "C" __global__ void causal_conv1d_fwd_kernel(const float* x, const float* w, float* y, int T, int C, int K, int act) {
    MGT_GRID_STRIDE(i, (size_t)T * C) {
        int t = (int)(i / C), c = (int)(i % C);
        float p = mgt_conv_pre(x, w, t, c, C, K);
        y[i] = act >= 0 ? mgt_act_fwd(p, act) : p;
    }
}

// Depthwise causal conv backward w.r.t. x: dx[t',c] = sum_k w[c,k] * dpre[t'+(K-1)-k, c], dpre = dy * act'(pre).
// x: [T, C] f32 read; w: [C, K] f32 read; dy: [T, C] f32 read; dx: [T, C] f32 write; T: steps; C: channels; K: kernel width; act: activation kind, -1 = none.
// Launch: 1D over T * C, any grid size, 256 threads per block.
extern "C" __global__ void causal_conv1d_bwd_dx_kernel(const float* x, const float* w, const float* dy, float* dx,
                                                             int T, int C, int K, int act) {
    MGT_GRID_STRIDE(i, (size_t)T * C) {
        int tp = (int)(i / C), c = (int)(i % C);
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            int t = tp + (K - 1) - k;
            if (t >= T) continue;
            float d = dy[(size_t)t * C + c];
            if (act >= 0) d *= mgt_act_grad(mgt_conv_pre(x, w, t, c, C, K), act);
            acc += w[(size_t)c * K + k] * d;
        }
        dx[i] = acc;
    }
}

// Depthwise causal conv weight gradient: dw[c,k] += sum_t dpre[t,c] * x[t-(K-1)+k, c] (accumulates into dw).
// x: [T, C] f32 read; w: [C, K] f32 read; dy: [T, C] f32 read; dw: [C, K] f32 read-modify-write; T: steps; C: channels; K: kernel width; act: activation kind, -1 = none.
// Launch: 1D over C * K, any grid size, 256 threads per block.
extern "C" __global__ void causal_conv1d_bwd_dw_kernel(const float* x, const float* w, const float* dy, float* dw,
                                                            int T, int C, int K, int act) {
    MGT_GRID_STRIDE(i, (size_t)C * K) {
        int c = (int)(i / K), k = (int)(i % K);
        float acc = 0.0f;
        for (int t = 0; t < T; t++) {
            int tt = t - (K - 1) + k;
            if (tt < 0) continue;
            float d = dy[(size_t)t * C + c];
            if (act >= 0) d *= mgt_act_grad(mgt_conv_pre(x, w, t, c, C, K), act);
            acc += d * x[(size_t)tt * C + c];
        }
        dw[i] += acc;
    }
}

// Softplus log(1 + exp(x)), returning x for x > 20.
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
// Logistic sigmoid 1 / (1 + exp(-x)).
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Gated delta-rule forward for one value head vh (key head kh = vh % NK), state S[i][c] in R^{DxD}, S_0 = 0: g = exp(softplus(alpha + dt[vh]) * A[vh]), beta = sigmoid(betaRaw), m_c = g * sum_i S_{t-1}[i][c] k_i, delta = beta * (v - m), S_t = g * S_{t-1} + k (x) delta, o_c = sum_i S_t[i][c] q_i. Thread c owns column c of the state in registers (no cross-thread reduction). The state is checkpointed every `every` steps.
// q, k: [T, NK, D] f32 read; v: [T, NV, D] f32 read; br: [T, NV] f32 read (beta raw); ar: [T, NV] f32 read (alpha raw); A, dt: [NV] f32 read; o: [T, NV, D] f32 write; ckpt: [NV, ceil(T / every), D, D] f32 write (state before each chunk); T: steps; NV: value heads; NK: key heads; every: checkpoint interval.
// Per-block helper: one block per value head (blockIdx.x), D threads.
template <int D>
__device__ __forceinline__ void mgt_delta_fwd(const float* q, const float* k, const float* v, const float* br, const float* ar,
                                              const float* A, const float* dt, float* o, float* ckpt,
                                              int T, int NV, int NK, int every) {
    int vh = blockIdx.x, c = threadIdx.x, kh = vh % NK;
    int nck = (T + every - 1) / every;
    __shared__ float ks[D], qs[D];
    float S[D];
#pragma unroll
    for (int i = 0; i < D; i++) S[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        if (t % every == 0) {
            size_t cb = ((size_t)vh * nck + t / every) * D * D;
#pragma unroll
            for (int i = 0; i < D; i++) ckpt[cb + (size_t)i * D + c] = S[i];
        }
        ks[c] = k[((size_t)t * NK + kh) * D + c];
        qs[c] = q[((size_t)t * NK + kh) * D + c];
        float vc = v[((size_t)t * NV + vh) * D + c];
        __syncthreads();
        float sp = mgt_softplus(ar[t * NV + vh] + dt[vh]);
        float dec = expf(sp * A[vh]);
        float beta = mgt_sigmoid(br[t * NV + vh]);
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < D; i++) m += S[i] * ks[i];
        m *= dec;
        float delta = beta * (vc - m);
        float oc = 0.0f;
#pragma unroll
        for (int i = 0; i < D; i++) {
            S[i] = S[i] * dec + ks[i] * delta;
            oc += S[i] * qs[i];
        }
        o[((size_t)t * NV + vh) * D + c] = oc;
        __syncthreads();
    }
}

// Gated delta-rule backward for one value head. Replays one chunk at a time from its checkpoint into scratch, then walks it in reverse; dq_i and dk_i are sums over c, reduced with wave shuffles and a small shared array (fixed order, deterministic). dq and dk are written per VALUE head; delta_rule_reduce_heads_kernel folds them onto the key heads.
// q, k: [T, NK, D] f32 read; v: [T, NV, D] f32 read; br, ar: [T, NV] f32 read; A, dt: [NV] f32 read; dO: [T, NV, D] f32 read; ckpt: [NV, ceil(T / every), D, D] f32 read; scratch: [NV, every + 1, D, D] f32 read-write workspace; dqh, dkh: [NV, T, D] f32 write; dv: [T, NV, D] f32 write; dbr, dar: [T, NV] f32 write; dA, dDt: [NV] f32 write (summed over T); T: steps; NV: value heads; NK: key heads; every: checkpoint interval.
// Per-block helper: one block per value head (blockIdx.x), D threads.
template <int D>
__device__ __forceinline__ void mgt_delta_bwd(const float* q, const float* k, const float* v, const float* br, const float* ar,
                                              const float* A, const float* dt, const float* dO, const float* ckpt,
                                              float* scratch, float* dqh, float* dkh, float* dv, float* dbr, float* dar,
                                              float* dA, float* dDt, int T, int NV, int NK, int every) {
    int vh = blockIdx.x, c = threadIdx.x, kh = vh % NK;
    int nck = (T + every - 1) / every;
    const int NW = D / 32 > 0 ? (D + 31) / 32 : 1; // upper bound on waves per block (wave32 or wave64)
    __shared__ float ks[D], qs[D];
    __shared__ float redq[NW][D], redk[NW][D];
    __shared__ float sred[2][NW];
    float dS[D];
#pragma unroll
    for (int i = 0; i < D; i++) dS[i] = 0.0f;
    float* sc = scratch + (size_t)vh * (every + 1) * D * D; // [every+1][i][c]
    float accA = 0.0f, accDt = 0.0f;                         // meaningful on thread 0 only
    int nwaves = (D + 32 - 1) / 32;
    int lane = c % 32, wave = c / 32;

    for (int ci = nck - 1; ci >= 0; ci--) {
        int c0 = ci * every, c1 = min(T, c0 + every);
        // replay the chunk forward, recording the state before every step
        {
            float S[D];
            size_t cb = ((size_t)vh * nck + ci) * D * D;
#pragma unroll
            for (int i = 0; i < D; i++) {
                S[i] = ckpt[cb + (size_t)i * D + c];
                sc[(size_t)i * D + c] = S[i];
            }
            for (int t = c0; t < c1; t++) {
                int j = t - c0;
                ks[c] = k[((size_t)t * NK + kh) * D + c];
                float vc = v[((size_t)t * NV + vh) * D + c];
                __syncthreads();
                float spv = mgt_softplus(ar[t * NV + vh] + dt[vh]);
                float dec = expf(spv * A[vh]);
                float beta = mgt_sigmoid(br[t * NV + vh]);
                float m = 0.0f;
#pragma unroll
                for (int i = 0; i < D; i++) m += S[i] * ks[i];
                m *= dec;
                float delta = beta * (vc - m);
                float* dst = sc + (size_t)(j + 1) * D * D;
#pragma unroll
                for (int i = 0; i < D; i++) {
                    S[i] = S[i] * dec + ks[i] * delta;
                    dst[(size_t)i * D + c] = S[i];
                }
                __syncthreads();
            }
        }
        // walk the chunk backwards
        for (int t = c1 - 1; t >= c0; t--) {
            int j = t - c0;
            const float* Sprev = sc + (size_t)j * D * D;
            ks[c] = k[((size_t)t * NK + kh) * D + c];
            qs[c] = q[((size_t)t * NK + kh) * D + c];
            float vc = v[((size_t)t * NV + vh) * D + c];
            float doc = dO[((size_t)t * NV + vh) * D + c];
            __syncthreads();
            float araw = ar[t * NV + vh] + dt[vh];
            float spv = mgt_softplus(araw);
            float Avh = A[vh];
            float dec = expf(spv * Avh);
            float beta = mgt_sigmoid(br[t * NV + vh]);

            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < D; i++) m += Sprev[(size_t)i * D + c] * ks[i];
            m *= dec;
            float e = vc - m;
            float delta = beta * e;

            // pass 1: output contribution, dq partials, ddelta
            float ddelta = 0.0f;
#pragma unroll
            for (int i = 0; i < D; i++) {
                float sp = Sprev[(size_t)i * D + c];
                float spo = dec * sp + ks[i] * delta;
                dS[i] += qs[i] * doc;
                ddelta += dS[i] * ks[i];
                float part = mg_warp_reduce_sum(spo * doc);
                if (lane == 0) redq[wave][i] = part;
            }
            float dm = -beta * ddelta;
            dv[((size_t)t * NV + vh) * D + c] = beta * ddelta;

            // pass 2: dk partials, dg, and the state gradient handed to step t-1
            float dgp = 0.0f;
#pragma unroll
            for (int i = 0; i < D; i++) {
                float sp = Sprev[(size_t)i * D + c];
                float kpart = dS[i] * delta + dec * sp * dm;
                float dSd = dS[i] + ks[i] * dm;
                dgp += dSd * sp;
                dS[i] = dec * dSd;
                float part = mg_warp_reduce_sum(kpart);
                if (lane == 0) redk[wave][i] = part;
            }
            // scalars: dbeta = sum_c ddelta*e, dg = sum_c dgp
            float pb = mg_warp_reduce_sum(ddelta * e);
            float pg = mg_warp_reduce_sum(dgp);
            if (lane == 0) { sred[0][wave] = pb; sred[1][wave] = pg; }
            __syncthreads();
            {
                float sq = 0.0f, sk = 0.0f;
                for (int w = 0; w < nwaves; w++) { sq += redq[w][c]; sk += redk[w][c]; }
                dqh[((size_t)vh * T + t) * D + c] = sq;
                dkh[((size_t)vh * T + t) * D + c] = sk;
            }
            if (c == 0) {
                float dbeta = 0.0f, dg = 0.0f;
                for (int w = 0; w < nwaves; w++) { dbeta += sred[0][w]; dg += sred[1][w]; }
                dbr[t * NV + vh] = dbeta * beta * (1.0f - beta);
                float dal = dg * dec * Avh * mgt_sigmoid(araw);
                dar[t * NV + vh] = dal;
                accA += dg * dec * spv;
                accDt += dal;
            }
            __syncthreads(); // red*/sred/ks/qs are reused by the next step
        }
    }
    if (c == 0) {
        dA[vh] = accA;
        dDt[vh] = accDt;
    }
}

// Sums the per-value-head dq/dk onto the shared key heads, in value-head order: dq[t,kh,c] = sum over vh = kh, kh + NK, ... of dqh[vh,t,c] (same for dk).
// dqh, dkh: [NV, T, D] f32 read; dq, dk: [T, NK, D] f32 write; T: steps; NV: value heads; NK: key heads; D: head width.
// Launch: 1D over T * NK * D, any grid size, 256 threads per block.
extern "C" __global__ void delta_rule_reduce_heads_kernel(const float* dqh, const float* dkh, float* dq, float* dk,
                                                     int T, int NV, int NK, int D) {
    MGT_GRID_STRIDE(i, (size_t)T * NK * D) {
        int c = (int)(i % D);
        int kh = (int)((i / D) % NK);
        int t = (int)(i / ((size_t)D * NK));
        float sq = 0.0f, sk = 0.0f;
        for (int vh = kh; vh < NV; vh += NK) {
            sq += dqh[((size_t)vh * T + t) * D + c];
            sk += dkh[((size_t)vh * T + t) * D + c];
        }
        dq[i] = sq;
        dk[i] = sk;
    }
}

// Defines delta_fwd_d<D>_kernel and delta_bwd_d<D>_kernel, the eager entry points of mgt_delta_fwd<D> / mgt_delta_bwd<D> (D = 64 or 128).
// Arguments as mgt_delta_fwd / mgt_delta_bwd (the eager kernels take the same lists).
// Launch: NV blocks (one per value head), D threads per block.
#define MGT_DELTA_INSTANCE(D)                                                                                                \
    extern "C" __global__ void delta_rule_fwd_d##D##_kernel(const float* q, const float* k, const float* v, const float* br,      \
                                                       const float* ar, const float* A, const float* dt, float* o,           \
                                                       float* ckpt, int T, int NV, int NK, int every) {                      \
        mgt_delta_fwd<D>(q, k, v, br, ar, A, dt, o, ckpt, T, NV, NK, every);                                                 \
    }                                                                                                                        \
    extern "C" __global__ void delta_rule_bwd_d##D##_kernel(                                                                      \
        const float* q, const float* k, const float* v, const float* br, const float* ar, const float* A, const float* dt,   \
        const float* dO, const float* ckpt, float* scratch, float* dqh, float* dkh, float* dv, float* dbr, float* dar,       \
        float* dA, float* dDt, int T, int NV, int NK, int every) {                                                           \
        mgt_delta_bwd<D>(q, k, v, br, ar, A, dt, dO, ckpt, scratch, dqh, dkh, dv, dbr, dar, dA, dDt, T, NV, NK, every);      \
    }

MGT_DELTA_INSTANCE(64)
MGT_DELTA_INSTANCE(128)

#endif // TRAINING_DELTANET_CU
