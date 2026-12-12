#include <metal_stdlib>
using namespace metal;

// Depthwise causal conv pre-activation at (t, c): sum_k w[c,k] * x[t-(K-1)+k, c], zero for
// t-(K-1)+k < 0. First of this file's two sections (Gated DeltaNet / Qwen3.5-Qwen3-Next linear
// attention training: this causal conv, then the delta-rule recurrence further down). Port of
// platform/rocm/shaders/training_deltanet.hip (see its header for the maths and ckpt layout).
// Reference: trainer/ops/conv.go; PyTorch autograd in trainer/ops/torch_test.go.
inline float mgt_conv_pre(device const float* x, device const float* w, int t, int c, int C, int K) {
    float s = 0.0f;
    for (int k = 0; k < K; k++) {
        int tt = t - (K - 1) + k;
        if (tt >= 0) s += w[(ulong)c * K + k] * x[(ulong)tt * C + c];
    }
    return s;
}

// Grid-stride loop over the T * C elements of a [T, C] tensor, with the row t and column c of element i stepped by addition: the
// launch size fits 32 bits, so the only divisions are two 32-bit ones per thread (a 64-bit division per element cost 4x the kernel).
#define MGT_CONV_GRID_STRIDE(i, t, c, T, C)                                                                            \
    const uint mgt_cs_step = gridDim.x * blockDim.x, mgt_cs_i0 = blockIdx.x * blockDim.x + threadIdx.x;                \
    const int mgt_cs_dt = (int)(mgt_cs_step / (uint)(C)), mgt_cs_dc = (int)(mgt_cs_step % (uint)(C));                 \
    int t = (int)(mgt_cs_i0 / (uint)(C)), c = (int)(mgt_cs_i0 % (uint)(C));                                            \
    for (ulong i = mgt_cs_i0; i < (ulong)(T) * (ulong)(C); i += mgt_cs_step, t += mgt_cs_dt + (c + mgt_cs_dc >= (C) ? 1 : 0), \
                                                       c = c + mgt_cs_dc >= (C) ? c + mgt_cs_dc - (C) : c + mgt_cs_dc)

// Depthwise causal conv forward (training starts from an empty conv history): y = act(pre), act = MGT_ACT_* kind or -1 for none.
// x: [T, C] f32 read; w: [C, K] f32 read; y: [T, C] f32 write; T: steps; C: channels; K: kernel width; act: activation kind, -1 = none.
// Launch: 1D over T * C, any grid size, 256 threads per threadgroup.
kernel void causal_conv1d_fwd_kernel(CF x [[buffer(0)]], CF w [[buffer(1)]], DF y [[buffer(2)]], KI T [[buffer(3)]],
                                           KI C [[buffer(4)]], KI K [[buffer(5)]], KI act [[buffer(6)]], MGT_IDS) {
    MGT_CONV_GRID_STRIDE(i, t, c, T, C) {
        float p = mgt_conv_pre(x, w, t, c, C, K);
        y[i] = act >= 0 ? mgt_act_fwd(p, act) : p;
    }
}

// dx[t', c] = sum_k w[c,k] * dpre[t'+(K-1)-k, c],  dpre = dy * act'(pre)
kernel void causal_conv1d_bwd_dx_kernel(CF x [[buffer(0)]], CF w [[buffer(1)]], CF dy [[buffer(2)]], DF dx [[buffer(3)]],
                                              KI T [[buffer(4)]], KI C [[buffer(5)]], KI K [[buffer(6)]], KI act [[buffer(7)]],
                                              MGT_IDS) {
    MGT_CONV_GRID_STRIDE(i, tp, c, T, C) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            int t = tp + (K - 1) - k;
            if (t >= T) continue;
            float d = dy[(ulong)t * C + c];
            if (act >= 0) d *= mgt_act_grad(mgt_conv_pre(x, w, t, c, C, K), act);
            acc += w[(ulong)c * K + k] * d;
        }
        dx[i] = acc;
    }
}

// dw[c,k] += sum_t dpre[t,c] * x[t-(K-1)+k, c]   (parameter gradient, ACCUMULATES)
kernel void causal_conv1d_bwd_dw_kernel(CF x [[buffer(0)]], CF w [[buffer(1)]], CF dy [[buffer(2)]], DF dw [[buffer(3)]],
                                              KI T [[buffer(4)]], KI C [[buffer(5)]], KI K [[buffer(6)]], KI act [[buffer(7)]],
                                              MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)C * K) {
        int c = (int)(i / K), k = (int)(i % K);
        float acc = 0.0f;
        for (int t = 0; t < T; t++) {
            int tt = t - (K - 1) + k;
            if (tt < 0) continue;
            float d = dy[(ulong)t * C + c];
            if (act >= 0) d *= mgt_act_grad(mgt_conv_pre(x, w, t, c, C, K), act);
            acc += d * x[(ulong)tt * C + c];
        }
        dw[i] += acc;
    }
}

// Softplus log(1 + exp(x)), returning x for x > 20.
// x: input value.
// Per-thread helper, no launch geometry.
inline float mgt_softplus(float x) { return x > 20.0f ? x : precise::log(1.0f + precise::exp(x)); }

// Logistic sigmoid 1 / (1 + exp(-x)).
// x: input value.
// Per-thread helper, no launch geometry.
inline float mgt_sigmoid(float x) { return 1.0f / (1.0f + precise::exp(-x)); }

// Delta-rule recurrence (second section of this file, see mgt_conv_pre above). Training always
// starts from the zero state / empty conv history. One threadgroup per value head with D threads;
// thread c owns column c of the recurrent state S in registers. ckpt saves S every `every` steps
// so the backward can replay a chunk forward from a checkpoint instead of redoing the whole
// sequence.
// Reference: trainer/ops/delta.go; PyTorch autograd in trainer/ops/torch_test.go.
template <int D>
inline void mgt_delta_fwd(device const float* q, device const float* k, device const float* v, device const float* br,
                          device const float* ar, device const float* A, device const float* dt, device float* o,
                          device float* ckpt, int T, int NV, int NK, int every, uint vh, uint c, threadgroup float* ks,
                          threadgroup float* qs) {
    int kh = (int)vh % NK;
    int nck = (T + every - 1) / every;
    float S[D];
    for (int i = 0; i < D; i++) S[i] = 0.0f;
    for (int t = 0; t < T; t++) {
        if (t % every == 0) {
            ulong cb = ((ulong)vh * nck + t / every) * D * D;
            for (int i = 0; i < D; i++) ckpt[cb + (ulong)i * D + c] = S[i];
        }
        ks[c] = k[((ulong)t * NK + kh) * D + c];
        qs[c] = q[((ulong)t * NK + kh) * D + c];
        float vc = v[((ulong)t * NV + vh) * D + c];
        MGT_BARRIER();
        float sp = mgt_softplus(ar[t * NV + vh] + dt[vh]);
        float dec = precise::exp(sp * A[vh]);
        float beta = mgt_sigmoid(br[t * NV + vh]);
        float m = 0.0f;
        for (int i = 0; i < D; i++) m += S[i] * ks[i];
        m *= dec;
        float delta = beta * (vc - m);
        float oc = 0.0f;
        for (int i = 0; i < D; i++) {
            S[i] = S[i] * dec + ks[i] * delta;
            oc += S[i] * qs[i];
        }
        o[((ulong)t * NV + vh) * D + c] = oc;
        MGT_BARRIER();
    }
}

// Walks one chunk of the checkpointed state backward, replaying it forward first to recover S at each
// step. One threadgroup per value head with D threads, thread c owns column c of the state; Apple
// simdgroups are 32 wide (D/32 per head), reductions use simd_sum plus this threadgroup array combined in
// a fixed order (deterministic).
// redq / redk are [NW][D] (NW = D / 32), sred is [2][NW]; all threadgroup memory of the calling kernel.
// Reference: trainer/ops/delta.go; PyTorch autograd in trainer/ops/torch_test.go.
template <int D>
inline void mgt_delta_bwd(device const float* q, device const float* k, device const float* v, device const float* br,
                          device const float* ar, device const float* A, device const float* dt, device const float* dO,
                          device const float* ckpt, device float* scratch, device float* dqh, device float* dkh, device float* dv,
                          device float* dbr, device float* dar, device float* dA, device float* dDt, int T, int NV, int NK,
                          int every, uint vh, uint c, uint lane, uint wave, threadgroup float* ks, threadgroup float* qs,
                          threadgroup float* redq, threadgroup float* redk, threadgroup float* sred) {
    int kh = (int)vh % NK;
    int nck = (T + every - 1) / every;
    const int NW = D / 32;
    float dS[D];
    for (int i = 0; i < D; i++) dS[i] = 0.0f;
    device float* sc = scratch + (ulong)vh * (every + 1) * D * D; // [every+1][i][c]
    float accA = 0.0f, accDt = 0.0f;                              // meaningful on thread 0 only

    for (int ci = nck - 1; ci >= 0; ci--) {
        int c0 = ci * every, c1 = min(T, c0 + every);
        // Replay the chunk forward, recording the state before every step.
        {
            float S[D];
            ulong cb = ((ulong)vh * nck + ci) * D * D;
            for (int i = 0; i < D; i++) {
                S[i] = ckpt[cb + (ulong)i * D + c];
                sc[(ulong)i * D + c] = S[i];
            }
            for (int t = c0; t < c1; t++) {
                int j = t - c0;
                ks[c] = k[((ulong)t * NK + kh) * D + c];
                float vc = v[((ulong)t * NV + vh) * D + c];
                MGT_BARRIER();
                float spv = mgt_softplus(ar[t * NV + vh] + dt[vh]);
                float dec = precise::exp(spv * A[vh]);
                float beta = mgt_sigmoid(br[t * NV + vh]);
                float m = 0.0f;
                for (int i = 0; i < D; i++) m += S[i] * ks[i];
                m *= dec;
                float delta = beta * (vc - m);
                device float* dst = sc + (ulong)(j + 1) * D * D;
                for (int i = 0; i < D; i++) {
                    S[i] = S[i] * dec + ks[i] * delta;
                    dst[(ulong)i * D + c] = S[i];
                }
                MGT_BARRIER();
            }
        }
        // Walk the chunk backwards.
        for (int t = c1 - 1; t >= c0; t--) {
            int j = t - c0;
            device const float* Sprev = sc + (ulong)j * D * D;
            ks[c] = k[((ulong)t * NK + kh) * D + c];
            qs[c] = q[((ulong)t * NK + kh) * D + c];
            float vc = v[((ulong)t * NV + vh) * D + c];
            float doc = dO[((ulong)t * NV + vh) * D + c];
            MGT_BARRIER();
            float araw = ar[t * NV + vh] + dt[vh];
            float spv = mgt_softplus(araw);
            float Avh = A[vh];
            float dec = precise::exp(spv * Avh);
            float beta = mgt_sigmoid(br[t * NV + vh]);

            float m = 0.0f;
            for (int i = 0; i < D; i++) m += Sprev[(ulong)i * D + c] * ks[i];
            m *= dec;
            float e = vc - m;
            float delta = beta * e;

            // pass 1: output contribution, dq partials, ddelta
            float ddelta = 0.0f;
            for (int i = 0; i < D; i++) {
                float sp = Sprev[(ulong)i * D + c];
                float spo = dec * sp + ks[i] * delta;
                dS[i] += qs[i] * doc;
                ddelta += dS[i] * ks[i];
                float part = simd_sum(spo * doc);
                if (lane == 0) redq[wave * D + i] = part;
            }
            float dm = -beta * ddelta;
            dv[((ulong)t * NV + vh) * D + c] = beta * ddelta;

            // pass 2: dk partials, dg, and the state gradient handed to step t-1
            float dgp = 0.0f;
            for (int i = 0; i < D; i++) {
                float sp = Sprev[(ulong)i * D + c];
                float kpart = dS[i] * delta + dec * sp * dm;
                float dSd = dS[i] + ks[i] * dm;
                dgp += dSd * sp;
                dS[i] = dec * dSd;
                float part = simd_sum(kpart);
                if (lane == 0) redk[wave * D + i] = part;
            }
            // scalars: dbeta = sum_c ddelta*e, dg = sum_c dgp
            float pb = simd_sum(ddelta * e);
            float pg = simd_sum(dgp);
            if (lane == 0) { sred[wave] = pb; sred[NW + wave] = pg; }
            MGT_BARRIER();
            {
                float sq = 0.0f, sk = 0.0f;
                for (int w = 0; w < NW; w++) { sq += redq[w * D + c]; sk += redk[w * D + c]; }
                dqh[((ulong)vh * T + t) * D + c] = sq;
                dkh[((ulong)vh * T + t) * D + c] = sk;
            }
            if (c == 0) {
                float dbeta = 0.0f, dg = 0.0f;
                for (int w = 0; w < NW; w++) { dbeta += sred[w]; dg += sred[NW + w]; }
                dbr[t * NV + vh] = dbeta * beta * (1.0f - beta);
                float dal = dg * dec * Avh * mgt_sigmoid(araw);
                dar[t * NV + vh] = dal;
                accA += dg * dec * spv;
                accDt += dal;
            }
            MGT_BARRIER(); // red*/sred/ks/qs are reused by the next step
        }
    }
    if (c == 0) {
        dA[vh] = accA;
        dDt[vh] = accDt;
    }
}

// sum the per-value-head dq/dk into the shared key heads, in value-head order
kernel void delta_rule_reduce_heads_kernel(CF dqh [[buffer(0)]], CF dkh [[buffer(1)]], DF dq [[buffer(2)]], DF dk [[buffer(3)]],
                                      KI T [[buffer(4)]], KI NV [[buffer(5)]], KI NK [[buffer(6)]], KI D [[buffer(7)]],
                                      MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)T * NK * D) {
        int c = (int)(i % D);
        int kh = (int)((i / D) % NK);
        int t = (int)(i / ((ulong)D * NK));
        float sq = 0.0f, sk = 0.0f;
        for (int vh = kh; vh < NV; vh += NK) {
            sq += dqh[((ulong)vh * T + t) * D + c];
            sk += dkh[((ulong)vh * T + t) * D + c];
        }
        dq[i] = sq;
        dk[i] = sk;
    }
}

// Instantiates the forward/backward kernel pair for one head dim D (must be 64 or 128, the only
// registered sizes).
#define MGT_DELTA_INSTANCE(D)                                                                                           \
    kernel void delta_rule_fwd_d##D##_kernel(CF q [[buffer(0)]], CF k [[buffer(1)]], CF v [[buffer(2)]], CF br [[buffer(3)]], \
                                        CF ar [[buffer(4)]], CF A [[buffer(5)]], CF dt [[buffer(6)]], DF o [[buffer(7)]], \
                                        DF ckpt [[buffer(8)]], KI T [[buffer(9)]], KI NV [[buffer(10)]],               \
                                        KI NK [[buffer(11)]], KI every [[buffer(12)]], MGT_IDS) {                       \
        threadgroup float ks[D], qs[D];                                                                                 \
        mgt_delta_fwd<D>(q, k, v, br, ar, A, dt, o, ckpt, T, NV, NK, every, blockIdx.x, threadIdx.x, ks, qs);          \
    }                                                                                                                   \
    kernel void delta_rule_bwd_d##D##_kernel(                                                                                \
        CF q [[buffer(0)]], CF k [[buffer(1)]], CF v [[buffer(2)]], CF br [[buffer(3)]], CF ar [[buffer(4)]],          \
        CF A [[buffer(5)]], CF dt [[buffer(6)]], CF dO [[buffer(7)]], CF ckpt [[buffer(8)]], DF scratch [[buffer(9)]],  \
        DF dqh [[buffer(10)]], DF dkh [[buffer(11)]], DF dv [[buffer(12)]], DF dbr [[buffer(13)]], DF dar [[buffer(14)]], \
        DF dA [[buffer(15)]], DF dDt [[buffer(16)]], KI T [[buffer(17)]], KI NV [[buffer(18)]], KI NK [[buffer(19)]],   \
        KI every [[buffer(20)]], MGT_IDS) {                                                                             \
        threadgroup float ks[D], qs[D];                                                                                 \
        threadgroup float redq[(D / 32) * D], redk[(D / 32) * D];                                                                           \
        threadgroup float sred[2 * (D / 32)];                                                                           \
        mgt_delta_bwd<D>(q, k, v, br, ar, A, dt, dO, ckpt, scratch, dqh, dkh, dv, dbr, dar, dA, dDt, T, NV, NK, every, \
                         blockIdx.x, threadIdx.x, simdLane, simdId, ks, qs, redq, redk, sred);                         \
    }

MGT_DELTA_INSTANCE(64)
MGT_DELTA_INSTANCE(128)
