#ifndef RMSNORM_HIP
#define RMSNORM_HIP

#include "common.hip"
#include "kv_cache.hip"

// Block width of the wide norm kernels; must equal addNormThreads in core/engine/compile/compileNorm.go.
// MG_RMSNORM_WIDE_SIMDS bounds the waves per block (256 / wave32) and sizes the partials array.
#define MG_RMSNORM_WIDE_TG    256
#define MG_RMSNORM_WIDE_SIMDS 8

// Sum of v across a 32-lane group via XOR shuffles; every lane receives the total.
// v: per-lane partial value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_norm_sum32(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, 32);
    }
    return v;
}

// Inverse RMS scale rsqrt(mean(in^2) + eps) of one row, summed over a 32-lane group (4 floats per step, then the tail).
// in: [hiddenDim] f32 read; hiddenDim: row length; eps: epsilon (<= 0 or NaN becomes 1e-6); lane: lane index 0..31.
// Helper for one 32-lane group, no launch geometry; every lane receives the result.
__device__ __forceinline__ float mg_rmsnorm_inv_scale(
    const float* in,
    int hiddenDim,
    float eps,
    int lane
) {
    if (eps <= 0.0f || isnan(eps)) eps = 1e-6f;
    float sumSq = 0.0f;
    int hiddenDim4 = hiddenDim / 4;
    for (int i = lane; i < hiddenDim4; i += 32) {
        float x = in[i * 4 + 0];
        float y = in[i * 4 + 1];
        float z = in[i * 4 + 2];
        float w = in[i * 4 + 3];
        sumSq += x * x + y * y + z * z + w * w;
    }
    for (int i = hiddenDim4 * 4 + lane; i < hiddenDim; i += 32) {
        float v = in[i];
        sumSq += v * v;
    }
    sumSq = mg_norm_sum32(sumSq);
    return rsqrtf(sumSq / (float)hiddenDim + eps);
}

// RMSNorm of one row reduced across MG_RMSNORM_WIDE_TG threads, out = residual + in * invScale * gamma (residual optional).
// in: [hiddenDim] f32 read; out: [hiddenDim] f32 write; hiddenDim: row length; gamma: [hiddenDim] f32 or null; normType: 0 = (1 + gamma), else gamma; eps: epsilon; tId: thread in block; residual: [hiddenDim] f32 read or null.
// Launch: one block of exactly MG_RMSNORM_WIDE_TG threads per row.
__device__ __forceinline__ void mg_rmsnorm_wide_op(
    const float* in,
    float* out,
    int hiddenDim,
    const float* gamma,
    int normType,
    float eps,
    int tId,
    const float* residual
) {
    if (eps <= 0.0f || isnan(eps)) eps = 1e-6f;
    int dim4 = hiddenDim / 4;

    float sumSq = 0.0f;
    for (int p = tId; p < dim4; p += MG_RMSNORM_WIDE_TG) {
        float x = in[p * 4 + 0];
        float y = in[p * 4 + 1];
        float z = in[p * 4 + 2];
        float w = in[p * 4 + 3];
        sumSq += x * x + y * y + z * z + w * w;
    }
    for (int p = dim4 * 4 + tId; p < hiddenDim; p += MG_RMSNORM_WIDE_TG) {
        float v = in[p];
        sumSq += v * v;
    }

    __shared__ float partials[MG_RMSNORM_WIDE_SIMDS];
    sumSq = mg_warp_reduce_sum(sumSq);
    if ((tId % warpSize) == 0) {
        partials[tId / warpSize] = sumSq;
    }
    __syncthreads();
    float total = 0.0f;
    int numWaves = MG_RMSNORM_WIDE_TG / warpSize;
    for (int i = 0; i < numWaves; ++i) {
        total += partials[i];
    }
    float invScale = rsqrtf(total / (float)hiddenDim + eps);
    if (isnan(invScale) || isinf(invScale)) {
        invScale = 1.0f;
    }

    bool hasRes = (residual != nullptr);
    bool gemma = ((normType & 0xFF) == 0);
    for (int p = tId; p < hiddenDim; p += MG_RMSNORM_WIDE_TG) {
        float g = gamma ? gamma[p] : (gemma ? 0.0f : 1.0f);
        float scale = gemma ? (1.0f + g) : g;
        float v = in[p] * invScale * scale;
        out[p] = hasRes ? (residual[p] + v) : v;
    }
}

// Row-offsets in/out/residual by blockIdx.x * dimM and runs mg_rmsnorm_wide_op.
// in: [rows, dimM] f32 read; weight: [dimM] f32; out: [rows, dimM] f32 write; residual: [rows, dimM] f32 read or null; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
__device__ __forceinline__ void mg_rmsnorm_wide_row_op(
    const float* in, const float* weight, float* out, const float* residual,
    unsigned int dimM, unsigned int normType, float eps
) {
    size_t base = (size_t)blockIdx.x * (size_t)dimM;
    mg_rmsnorm_wide_op(in + base, out + base, (int)dimM, weight, (int)normType, eps, (int)threadIdx.x,
                    residual ? residual + base : nullptr);
}

// Wide RMSNorm of each row (eager launch).
// in: [rows, dimM] f32 read; weight: [dimM] f32; out: [rows, dimM] f32 write; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
extern "C" __global__ void rmsnorm_kernel(
    const float* in,
    const float* weight,
    float* out,
    unsigned int dimM,
    unsigned int normType,
    float eps
) {
    mg_rmsnorm_wide_row_op(in, weight, out, nullptr, dimM, normType, eps);
}

// ICB twin of rmsnorm_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [rows, dimM] f32 read; weight: [dimM] f32; out: [rows, dimM] f32 write; pDimM: row length; pNormType: 0 = (1 + gamma), else gamma; pEps: epsilon.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
extern "C" __global__ void rmsnorm_icb_kernel(
    const float* in,
    const float* weight,
    float* out,
    const unsigned int* pDimM,
    const unsigned int* pNormType,
    const float* pEps
) {
    mg_rmsnorm_wide_row_op(in, weight, out, nullptr, *pDimM, *pNormType, *pEps);
}

// Wide RMSNorm of each group of each row (eager launch): a row of groups*dimM floats is normalised group by group, group g scaled by weight[g*dimM ...].
// in: [rows, groups*dimM] f32 read; weight: [groups*dimM] f32; out: [rows, groups*dimM] f32 write; dimM: group length (multiple of 4); groups: groups per row; normType: 0 = (1 + gamma), else gamma; eps: epsilon.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per group (rows*groups blocks); blockIdx.x = row*groups + group.
extern "C" __global__ void rmsnorm_grouped_kernel(
    const float* in,
    const float* weight,
    float* out,
    unsigned int dimM,
    unsigned int groups,
    unsigned int normType,
    float eps
) {
    mg_rmsnorm_wide_row_op(in, weight + (size_t)(blockIdx.x % groups) * dimM, out, nullptr, dimM, normType, eps);
}

// ICB twin of rmsnorm_grouped_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [rows, groups*dimM] f32 read; weight: [groups*dimM] f32; out: [rows, groups*dimM] f32 write; pDimM: group length; pGroups: groups per row; pNormType: 0 = (1 + gamma), else gamma; pEps: epsilon.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per group (rows*groups blocks).
extern "C" __global__ void rmsnorm_grouped_icb_kernel(
    const float* in,
    const float* weight,
    float* out,
    const unsigned int* pDimM,
    const unsigned int* pGroups,
    const unsigned int* pNormType,
    const float* pEps
) {
    mg_rmsnorm_wide_row_op(in, weight + (size_t)(blockIdx.x % *pGroups) * *pDimM, out, nullptr, *pDimM, *pNormType, *pEps);
}

// Wide RMSNorm of each row with a fused residual add (eager launch): out = residual + normed(in).
// in: [rows, dimM] f32 read; weight: [dimM] f32; out: [rows, dimM] f32 write; residual: [rows, dimM] f32 read; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
extern "C" __global__ void rmsnorm_add_kernel(
    const float* in,
    const float* weight,
    float* out,
    const float* residual,
    unsigned int dimM,
    unsigned int normType,
    float eps
) {
    mg_rmsnorm_wide_row_op(in, weight, out, residual, dimM, normType, eps);
}

// ICB twin of rmsnorm_add_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [rows, dimM] f32 read; weight: [dimM] f32; out: [rows, dimM] f32 write; residual: [rows, dimM] f32 read; pDimM: row length; pNormType: 0 = (1 + gamma), else gamma; pEps: epsilon.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
extern "C" __global__ void rmsnorm_add_icb_kernel(
    const float* in,
    const float* weight,
    float* out,
    const float* residual,
    const unsigned int* pDimM,
    const unsigned int* pNormType,
    const float* pEps
) {
    mg_rmsnorm_wide_row_op(in, weight, out, residual, *pDimM, *pNormType, *pEps);
}

// Fused add-then-norm of one row: hidden = addA + addScale * addB (persisted), out = normed(hidden) * gamma.
// addA, addB: [rows, dimM] f32 read; hidden: [rows, dimM] f32 write; weight: [dimM] f32 or null; out: [rows, dimM] f32 write; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon; addScale: scale of addB.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
__device__ __forceinline__ void mg_residual_rmsnorm_op(
    const float* addA,
    const float* addB,
    float* hidden,
    const float* weight,
    float* out,
    unsigned int dimM,
    unsigned int normType,
    float eps,
    float addScale
) {
    int tId = (int)threadIdx.x;
    size_t base = (size_t)blockIdx.x * (size_t)dimM;
    const float* aRow = addA + base;
    const float* bRow = addB + base;
    float* hRow = hidden + base;
    float* outRow = out + base;

    int dim = (int)dimM;
    int dim4 = dim / 4;

    float sumSq = 0.0f;
    for (int p = tId; p < dim4; p += MG_RMSNORM_WIDE_TG) {
        float v0 = aRow[p * 4 + 0] + addScale * bRow[p * 4 + 0];
        float v1 = aRow[p * 4 + 1] + addScale * bRow[p * 4 + 1];
        float v2 = aRow[p * 4 + 2] + addScale * bRow[p * 4 + 2];
        float v3 = aRow[p * 4 + 3] + addScale * bRow[p * 4 + 3];
        hRow[p * 4 + 0] = v0;
        hRow[p * 4 + 1] = v1;
        hRow[p * 4 + 2] = v2;
        hRow[p * 4 + 3] = v3;
        sumSq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    for (int p = dim4 * 4 + tId; p < dim; p += MG_RMSNORM_WIDE_TG) {
        float v = aRow[p] + addScale * bRow[p];
        hRow[p] = v;
        sumSq += v * v;
    }

    __shared__ float partials[MG_RMSNORM_WIDE_SIMDS];
    sumSq = mg_warp_reduce_sum(sumSq);
    if ((tId % warpSize) == 0) {
        partials[tId / warpSize] = sumSq;
    }
    __syncthreads();
    float total = 0.0f;
    int numWaves = MG_RMSNORM_WIDE_TG / warpSize;
    for (int i = 0; i < numWaves; ++i) {
        total += partials[i];
    }
    float safeEps = (eps <= 0.0f || isnan(eps)) ? 1e-6f : eps;
    float invScale = rsqrtf(total / (float)dim + safeEps);
    if (isnan(invScale) || isinf(invScale)) {
        invScale = 1.0f;
    }

    bool gemma = ((normType & 0xFF) == 0);
    for (int p = tId; p < dim4; p += MG_RMSNORM_WIDE_TG) {
        for (int j = 0; j < 4; ++j) {
            int i = p * 4 + j;
            float g = weight ? weight[i] : 0.0f;
            float scale = gemma ? (1.0f + g) : g;
            outRow[i] = hRow[i] * invScale * scale;
        }
    }
    for (int p = dim4 * 4 + tId; p < dim; p += MG_RMSNORM_WIDE_TG) {
        float g = weight ? weight[p] : 0.0f;
        float scale = gemma ? (1.0f + g) : g;
        outRow[p] = hRow[p] * invScale * scale;
    }
}

// Fused residual add and RMSNorm (eager launch); see mg_residual_rmsnorm_op.
// addA, addB: [rows, dimM] f32 read; hidden: [rows, dimM] f32 write; weight: [dimM] f32 or null; out: [rows, dimM] f32 write; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon; addScale: scale of addB.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
extern "C" __global__ void add_rmsnorm_kernel(
    const float* addA,
    const float* addB,
    float* hidden,
    const float* weight,
    float* out,
    unsigned int dimM,
    unsigned int normType,
    float eps,
    float addScale
) {
    mg_residual_rmsnorm_op(addA, addB, hidden, weight, out, dimM, normType, eps, addScale);
}

// ICB twin of add_rmsnorm_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// addA, addB: [rows, dimM] f32 read; hidden: [rows, dimM] f32 write; weight: [dimM] f32 or null; out: [rows, dimM] f32 write; pDimM: row length; pNormType: 0 = (1 + gamma), else gamma; pEps: epsilon; pAddScale: scale of addB.
// Launch: 1D, one block of MG_RMSNORM_WIDE_TG (256) threads per row (rows blocks); blockIdx.x = row.
extern "C" __global__ void add_rmsnorm_icb_kernel(
    const float* addA,
    const float* addB,
    float* hidden,
    const float* weight,
    float* out,
    const unsigned int* pDimM,
    const unsigned int* pNormType,
    const float* pEps,
    const float* pAddScale
) {
    mg_residual_rmsnorm_op(addA, addB, hidden, weight, out, *pDimM, *pNormType, *pEps, *pAddScale);
}

// Per-head RMSNorm of Q, K and V by 32-lane groups; group simdGroupId handles heads simdGroupId, simdGroupId + numGroups, ...
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout (actV may be null); wQNorm, wKNorm: [headDim] f32 or null; normType: 0 = (1 + gamma), else gamma; eps: epsilon; simdGroupId: group index; lane: lane 0..31; numGroups: launched groups (must match the grid); vCacheOut: V cache or null (V is then written to its slot instead of actV); vCache*: slot parameters.
// Launch: 1D, one 32-lane group per block, numGroups blocks; headDim must be a multiple of 4.
__device__ __forceinline__ void mg_qknorm_op(
    float* actQ,
    float* actK,
    float* actV,
    const float* wQNorm,
    const float* wKNorm,
    int nHeads,
    int nKVHeads,
    int headDim,
    int normType,
    float eps,
    int simdGroupId,
    int lane,
    int numGroups,
    float* vCacheOut,
    int vCacheMaxSeqLen,
    int vCacheTokenPos,
    int vCacheWindowSize,
    bool vCacheCircular
) {
    if (numGroups <= 0) numGroups = 1;
    int headDim4 = headDim / 4;
    bool gemma = ((normType & 0xFF) == 0);
    if (wQNorm != nullptr) {
        for (int h = simdGroupId; h < nHeads; h += numGroups) {
            float* q = actQ + (size_t)h * (size_t)headDim;
            float invQ = mg_rmsnorm_inv_scale(q, headDim, eps, lane);
            for (int p = lane; p < headDim4; p += 32) {
                for (int j = 0; j < 4; ++j) {
                    int i = p * 4 + j;
                    float gamma = wQNorm[i];
                    float v = q[i];
                    q[i] = gemma ? (v * invQ * (1.0f + gamma)) : (v * invQ * gamma);
                }
            }
        }
    }
    if (wKNorm != nullptr) {
        for (int h = simdGroupId; h < nKVHeads; h += numGroups) {
            float* k = actK + (size_t)h * (size_t)headDim;
            float invK = mg_rmsnorm_inv_scale(k, headDim, eps, lane);
            for (int p = lane; p < headDim4; p += 32) {
                for (int j = 0; j < 4; ++j) {
                    int i = p * 4 + j;
                    float gamma = wKNorm[i];
                    float v = k[i];
                    k[i] = gemma ? (v * invK * (1.0f + gamma)) : (v * invK * gamma);
                }
            }
        }
    }
    if (actV != nullptr) {
        for (int h = simdGroupId; h < nKVHeads; h += numGroups) {
            float* vv = actV + (size_t)h * (size_t)headDim;
            float invV = mg_rmsnorm_inv_scale(vv, headDim, eps, lane);
            for (int p4 = lane; p4 < headDim4; p4 += 32) {
                if (vCacheOut != nullptr) {
                    long long off = mg_kv_cache_slot_offset(h, p4 * 4, headDim, vCacheTokenPos, vCacheMaxSeqLen, vCacheWindowSize, vCacheCircular);
                    if (off >= 0) {
                        for (int j = 0; j < 4; ++j) {
                            vCacheOut[off + j] = vv[p4 * 4 + j] * invV;
                        }
                    }
                } else {
                    for (int j = 0; j < 4; ++j) {
                        vv[p4 * 4 + j] = vv[p4 * 4 + j] * invV;
                    }
                }
            }
        }
    }
}

// Per-head QK(V) RMSNorm (eager launch); see mg_qknorm_op.
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout; wQNorm, wKNorm: [headDim] f32 or null; nHeads, nKVHeads, headDim: shape; eps: epsilon; normType: 0 = (1 + gamma), else gamma.
// Launch: 1D, any number of blocks of 32 threads (threads >= 32 exit).
extern "C" __global__ void qknorm_kernel(
    float* actQ,
    float* actK,
    const float* wQNorm,
    const float* wKNorm,
    float* actV,
    unsigned int nHeads,
    unsigned int nKVHeads,
    unsigned int headDim,
    float eps,
    unsigned int normType
) {
    if (threadIdx.x >= 32) return;
    mg_qknorm_op(actQ, actK, actV, wQNorm, wKNorm, (int)nHeads, (int)nKVHeads, (int)headDim, (int)normType, eps,
                      (int)blockIdx.x, (int)threadIdx.x, (int)gridDim.x, nullptr, 0, 0, 0, false);
}

// ICB twin of qknorm_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout; wQNorm, wKNorm: [headDim] f32 or null; pNHeads, pNKVHeads, pHeadDim: shape; pEps: epsilon; pNormType: 0 = (1 + gamma), else gamma.
// Launch: 1D, any number of blocks of 32 threads (threads >= 32 exit).
extern "C" __global__ void qknorm_icb_kernel(
    float* actQ,
    float* actK,
    const float* wQNorm,
    const float* wKNorm,
    float* actV,
    const unsigned int* pNHeads,
    const unsigned int* pNKVHeads,
    const unsigned int* pHeadDim,
    const float* pEps,
    const unsigned int* pNormType
) {
    if (threadIdx.x >= 32) return;
    mg_qknorm_op(actQ, actK, actV, wQNorm, wKNorm, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, (int)*pNormType, *pEps,
                      (int)blockIdx.x, (int)threadIdx.x, (int)gridDim.x, nullptr, 0, 0, 0, false);
}

// Per-head QK(V) RMSNorm that writes V's normalized value straight into the KV cache (eager launch); state[0]/state[1] = tokenPos/maxSeqLen.
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout; wQNorm, wKNorm: [headDim] f32 or null; vCache: [nKVHeads, maxSeqLen, headDim] f32 write; state: u32[2] or null; nHeads, nKVHeads, headDim: shape; eps: epsilon; normType: 0 = (1 + gamma), else gamma; windowSize: ring length; circular: ring mode.
// Launch: 1D, any number of blocks of 32 threads (threads >= 32 exit).
extern "C" __global__ void qknorm_kvstore_kernel(
    float* actQ,
    float* actK,
    const float* wQNorm,
    const float* wKNorm,
    float* actV,
    float* vCache,
    const unsigned int* state,
    unsigned int nHeads,
    unsigned int nKVHeads,
    unsigned int headDim,
    float eps,
    unsigned int normType,
    unsigned int windowSize,
    unsigned int circular
) {
    if (threadIdx.x >= 32) return;
    int tokenPos = state ? (int)state[0] : 0;
    int maxSeqLen = state ? (int)state[1] : 4096;
    mg_qknorm_op(actQ, actK, actV, wQNorm, wKNorm, (int)nHeads, (int)nKVHeads, (int)headDim, (int)normType, eps,
                      (int)blockIdx.x, (int)threadIdx.x, (int)gridDim.x,
                      vCache, maxSeqLen, tokenPos, (int)windowSize, circular != 0);
}

// ICB twin of qknorm_kvstore_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout; wQNorm, wKNorm: [headDim] f32 or null; vCache: [nKVHeads, maxSeqLen, headDim] f32 write; state: u32[2] or null; pNHeads, pNKVHeads, pHeadDim: shape; pEps: epsilon; pNormType: 0 = (1 + gamma), else gamma; pWindowSize: ring length; pCircular: ring mode.
// Launch: 1D, any number of blocks of 32 threads (threads >= 32 exit).
extern "C" __global__ void qknorm_kvstore_icb_kernel(
    float* actQ,
    float* actK,
    const float* wQNorm,
    const float* wKNorm,
    float* actV,
    float* vCache,
    const unsigned int* state,
    const unsigned int* pNHeads,
    const unsigned int* pNKVHeads,
    const unsigned int* pHeadDim,
    const float* pEps,
    const unsigned int* pNormType,
    const unsigned int* pWindowSize,
    const unsigned int* pCircular
) {
    if (threadIdx.x >= 32) return;
    int tokenPos = state ? (int)state[0] : 0;
    int maxSeqLen = state ? (int)state[1] : 4096;
    mg_qknorm_op(actQ, actK, actV, wQNorm, wKNorm, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, (int)*pNormType, *pEps,
                      (int)blockIdx.x, (int)threadIdx.x, (int)gridDim.x,
                      vCache, maxSeqLen, tokenPos, (int)*pWindowSize, *pCircular != 0);
}

// LayerNorm of one row with optional gamma/beta, block-wide reductions: out = (in - mean) * invStd * gamma + beta.
// in: [rows, hiddenDim] f32 read; gamma, beta: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon; b: row; tId: thread in block; blockDimX: threads per block.
// Launch: 1D, one block per row, block size any multiple of 32.
__device__ __forceinline__ void mg_layernorm_op(
    const float* in,
    const float* gamma,
    const float* beta,
    float* out,
    int hiddenDim,
    float eps,
    int b,
    int tId,
    int blockDimX
) {
    size_t offset = (size_t)b * (size_t)hiddenDim;
    const float* inRow = in + offset;
    float* outRow = out + offset;

    float sum = 0.0f;
    for (int i = tId; i < hiddenDim; i += blockDimX) {
        sum += inRow[i];
    }
    sum = mg_block_reduce_sum(sum);

    __shared__ float mean;
    if (tId == 0) {
        mean = sum / (float)hiddenDim;
    }
    __syncthreads();
    float meanV = mean;

    float varSum = 0.0f;
    for (int i = tId; i < hiddenDim; i += blockDimX) {
        float diff = inRow[i] - meanV;
        varSum += diff * diff;
    }
    varSum = mg_block_reduce_sum(varSum);

    __shared__ float invStd;
    if (tId == 0) {
        float variance = varSum / (float)hiddenDim;
        invStd = 1.0f / sqrtf(fmaxf(0.0f, variance) + eps);
    }
    __syncthreads();
    float invStdV = invStd;

    for (int i = tId; i < hiddenDim; i += blockDimX) {
        float val = (inRow[i] - meanV) * invStdV;
        if (gamma) val *= gamma[i];
        if (beta) val += beta[i];
        outRow[i] = val;
    }
}

// LayerNorm of each row (eager launch).
// in: [rows, hiddenDim] f32 read; gamma, beta: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon.
// Launch: 1D, one block per row, block size any multiple of 32.
extern "C" __global__ void layernorm_kernel(
    const float* in,
    const float* gamma,
    const float* beta,
    float* out,
    int hiddenDim,
    float eps
) {
    mg_layernorm_op(in, gamma, beta, out, hiddenDim, eps, blockIdx.x, threadIdx.x, blockDim.x);
}

// ICB twin of layernorm_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [rows, hiddenDim] f32 read; gamma, beta: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; pHiddenDim: row length; pEps: epsilon.
// Launch: 1D, one block per row, block size any multiple of 32.
extern "C" __global__ void layernorm_icb_kernel(
    const float* in,
    const float* gamma,
    const float* beta,
    float* out,
    const int* pHiddenDim,
    const float* pEps
) {
    mg_layernorm_op(in, gamma, beta, out, *pHiddenDim, *pEps, blockIdx.x, threadIdx.x, blockDim.x);
}

// GroupNorm over NCHW for one (group, batch) block; hasGamma/hasBeta select whether gamma/beta are read (callers bind dummy pointers when absent).
// in, out: [batch, channels, height, width] f32; gamma, beta: [channels] f32; batch, channels, height, width: shape; numGroups: groups; eps: epsilon; groupId, b: group and batch; tId: thread in block; blockDimX: threads per block.
// Launch: 2D, grid (numGroups, batch), block size any multiple of 32.
__device__ __forceinline__ void mg_group_norm(
    const float* in,
    const float* gamma,
    const float* beta,
    float* out,
    int batch,
    int channels,
    int height,
    int width,
    int numGroups,
    float eps,
    int hasGamma,
    int hasBeta,
    int groupId,
    int b,
    int tId,
    int blockDimX
) {
    if (b >= batch || groupId >= numGroups) return;
    int channelsPerGroup = channels / numGroups;
    if (channelsPerGroup < 1) channelsPerGroup = 1;
    int spatialSize = height * width;
    int elementsPerGroup = channelsPerGroup * spatialSize;

    int groupStartChannel = groupId * channelsPerGroup;
    int baseOffset = (b * channels + groupStartChannel) * spatialSize;

    float sum = 0.0f;
    for (int i = tId; i < elementsPerGroup; i += blockDimX) {
        sum += in[baseOffset + i];
    }
    sum = mg_block_reduce_sum(sum);

    __shared__ float mean;
    if (tId == 0) {
        mean = sum / (float)elementsPerGroup;
    }
    __syncthreads();
    float meanV = mean;

    float varSum = 0.0f;
    for (int i = tId; i < elementsPerGroup; i += blockDimX) {
        float diff = in[baseOffset + i] - meanV;
        varSum += diff * diff;
    }
    varSum = mg_block_reduce_sum(varSum);

    __shared__ float invStd;
    if (tId == 0) {
        float variance = varSum / (float)elementsPerGroup;
        invStd = 1.0f / sqrtf(fmaxf(0.0f, variance) + eps);
    }
    __syncthreads();
    float invStdV = invStd;

    for (int i = tId; i < elementsPerGroup; i += blockDimX) {
        int cGlobal = groupStartChannel + i / spatialSize;
        float gVal = (hasGamma != 0) ? gamma[cGlobal] : 1.0f;
        float bVal = (hasBeta != 0) ? beta[cGlobal] : 0.0f;
        out[baseOffset + i] = (in[baseOffset + i] - meanV) * invStdV * gVal + bVal;
    }
}

// GroupNorm over NCHW (eager launch); see mg_group_norm.
// in, out: [batch, channels, height, width] f32; gamma, beta: [channels] f32; batch, channels, height, width: shape; numGroups: groups; eps: epsilon; hasGamma, hasBeta: read gamma/beta.
// Launch: 2D, grid (numGroups, batch), block size any multiple of 32.
extern "C" __global__ void groupnorm_kernel(
    const float* in,
    const float* gamma,
    const float* beta,
    float* out,
    int batch,
    int channels,
    int height,
    int width,
    int numGroups,
    float eps,
    int hasGamma,
    int hasBeta
) {
    mg_group_norm(in, gamma, beta, out, batch, channels, height, width, numGroups, eps, hasGamma, hasBeta,
                  blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

// ICB twin of groupnorm_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, out: [batch, channels, height, width] f32; gamma, beta: [channels] f32; pBatch, pChannels, pHeight, pWidth: shape; pNumGroups: groups; pEps: epsilon; pHasGamma, pHasBeta: read gamma/beta.
// Launch: 2D, grid (numGroups, batch), block size any multiple of 32.
extern "C" __global__ void groupnorm_icb_kernel(
    const float* in,
    const float* gamma,
    const float* beta,
    float* out,
    const int* pBatch,
    const int* pChannels,
    const int* pHeight,
    const int* pWidth,
    const int* pNumGroups,
    const float* pEps,
    const int* pHasGamma,
    const int* pHasBeta
) {
    mg_group_norm(in, gamma, beta, out, *pBatch, *pChannels, *pHeight, *pWidth, *pNumGroups, *pEps, *pHasGamma, *pHasBeta,
                  blockIdx.x, blockIdx.y, threadIdx.x, blockDim.x);
}

// Threads per row in mg_variance_norm_op.
#ifndef MG_VARIANCE_NORM_LANES
#define MG_VARIANCE_NORM_LANES 32
#endif

// Variance norm of one row: out = in * alpha * rsqrt(eps + var(in)) with the unbiased (n-1) variance; the input is not mean-subtracted. Not an RMSNorm and not a LayerNorm.
// in: [rows, hiddenDim] f32 read; alpha: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon added to the variance; rowIdx: row; tId: thread in block.
// Launch: 1D, one block of MG_VARIANCE_NORM_LANES (32) threads per row; shared-memory reduction, independent of wave width.
__device__ __forceinline__ void mg_variance_norm_op(
    const float* in,
    const float* alpha,
    float* out,
    int hiddenDim,
    float eps,
    unsigned int rowIdx,
    unsigned int tId
) {
    if (tId >= MG_VARIANCE_NORM_LANES) return;
    unsigned int offset = rowIdx * (unsigned int)hiddenDim;

    __shared__ float sdata[MG_VARIANCE_NORM_LANES];

    float sum = 0.0f;
    for (int i = (int)tId; i < hiddenDim; i += MG_VARIANCE_NORM_LANES) {
        sum += in[offset + i];
    }
    sdata[tId] = sum;
    __syncthreads();
    for (int s = MG_VARIANCE_NORM_LANES / 2; s > 0; s >>= 1) {
        if ((int)tId < s) sdata[tId] += sdata[tId + s];
        __syncthreads();
    }
    float mean = sdata[0] / (float)hiddenDim;
    __syncthreads();

    float varSum = 0.0f;
    for (int i = (int)tId; i < hiddenDim; i += MG_VARIANCE_NORM_LANES) {
        float diff = in[offset + i] - mean;
        varSum += diff * diff;
    }
    sdata[tId] = varSum;
    __syncthreads();
    for (int s = MG_VARIANCE_NORM_LANES / 2; s > 0; s >>= 1) {
        if ((int)tId < s) sdata[tId] += sdata[tId + s];
        __syncthreads();
    }
    float denom = (hiddenDim > 1) ? (float)(hiddenDim - 1) : 1.0f;
    float variance = sdata[0] / denom;
    float invStd = rsqrtf(eps + fmaxf(0.0f, variance));
    __syncthreads();

    for (int i = (int)tId; i < hiddenDim; i += MG_VARIANCE_NORM_LANES) {
        float sc = alpha ? alpha[i] : 1.0f;
        out[offset + i] = in[offset + i] * sc * invStd;
    }
}

// Variance norm of each row (eager launch); see mg_variance_norm_op.
// in: [rows, hiddenDim] f32 read; alpha: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon.
// Launch: 1D, one block of 32 threads per row (rows blocks).
extern "C" __global__ void variancenorm_kernel(
    const float* in,
    const float* alpha,
    float* out,
    int hiddenDim,
    float eps
) {
    mg_variance_norm_op(in, alpha, out, hiddenDim, eps, blockIdx.x, threadIdx.x);
}

#endif // RMSNORM_HIP
