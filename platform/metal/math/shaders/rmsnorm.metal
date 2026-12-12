#include <metal_stdlib>
using namespace metal;

// Block width of the wide norm kernels; must equal addNormThreads in core/engine/compile/compileNorm.go.
// MG_RMSNORM_WIDE_SIMDS must equal MG_RMSNORM_WIDE_TG / 32 and sizes the cross-SIMD partials array.
#define MG_RMSNORM_WIDE_TG    256
#define MG_RMSNORM_WIDE_SIMDS 8

// Inverse RMS scale rsqrt(mean(in^2) + eps) of one row, summed over a 32-lane SIMD group (float4 per step, then the tail).
// in: [hiddenDim] f32 read; hiddenDim: row length; eps: epsilon (<= 0 or NaN becomes 1e-6); tId: thread in threadgroup.
// Helper for one 32-lane SIMD group, no launch geometry; every lane receives the result.
inline float mg_rmsnorm_inv_scale(device const float* in, int hiddenDim, float eps, uint tId) {
    if (eps <= 0.0f || isnan(eps)) eps = 1e-6f;
    float sumSq = 0.0f;
    uint laneId = tId % 32;
    int hiddenDim4 = hiddenDim / 4;
    device const float4* in4 = (device const float4*)in;
    for (int i = (int)laneId; i < hiddenDim4; i += 32) {
        float4 val4 = in4[i];
        sumSq += dot(val4, val4);
    }
    for (int i = hiddenDim4 * 4 + (int)laneId; i < hiddenDim; i += 32) {
        float val = in[i];
        sumSq += val * val;
    }
    sumSq = simd_sum(sumSq);

    return rsqrt(sumSq / float(hiddenDim) + eps);
}

// RMSNorm of one row by a single 32-lane SIMD group: out = in * invScale * gamma, or residualBase + that when residualBase is set.
// in: [hiddenDim] f32 read; out: [hiddenDim] f32 write; hiddenDim: row length; wNorm: [hiddenDim] f32 or null; normType: 0 = (1 + gamma), else gamma; eps: epsilon; tId: lane; residualBase: [hiddenDim] f32 read or null (may equal out).
// Launch: one 32-thread SIMD group per row; the residual add is fused into the output write. No kernel uses it yet.
inline void mg_rmsnorm_op(
    device const float* in,
    device float* out,
    int hiddenDim,
    device const float4* wNorm,
    int normType,
    float eps,
    uint tId,
    device const float* residualBase = nullptr
) {
    float invScale = mg_rmsnorm_inv_scale(in, hiddenDim, eps, tId);
    if (isnan(invScale) || isinf(invScale)) {
        invScale = 1.0f;
    }
    int hiddenDim4 = hiddenDim / 4;
    device const float4* in4 = (device const float4*)in;
    device float4* out4 = (device float4*)out;
    device const float4* gamma4 = wNorm;
    device const float* gammaPtr = (device const float*)wNorm;

    // Branch on the loop-invariant once so the no-residual path stays as cheap as before the fusion.
    bool hasResidual = (residualBase != nullptr);
    device const float4* res4 = hasResidual ? (device const float4*)residualBase : nullptr;

    if ((normType & 0xFF) == 0) { // GemmaRMSNorm: (1 + gamma)
        if (hasResidual) {
            for (int p = (int)tId; p < hiddenDim4; p += 32) {
                float4 g = gamma4 ? gamma4[p] : float4(0.0f);
                out4[p] = res4[p] + in4[p] * invScale * (float4(1.0f) + g);
            }
            for (int p = hiddenDim4 * 4 + (int)tId; p < hiddenDim; p += 32) {
                float g = gammaPtr ? gammaPtr[p] : 0.0f;
                out[p] = residualBase[p] + in[p] * invScale * (1.0f + g);
            }
        } else {
            for (int p = (int)tId; p < hiddenDim4; p += 32) {
                float4 g = gamma4 ? gamma4[p] : float4(0.0f);
                out4[p] = in4[p] * invScale * (float4(1.0f) + g);
            }
            for (int p = hiddenDim4 * 4 + (int)tId; p < hiddenDim; p += 32) {
                float g = gammaPtr ? gammaPtr[p] : 0.0f;
                out[p] = in[p] * invScale * (1.0f + g);
            }
        }
    } else { // Standard RMSNorm: gamma
        if (hasResidual) {
            for (int p = (int)tId; p < hiddenDim4; p += 32) {
                float4 g = gamma4 ? gamma4[p] : float4(1.0f);
                out4[p] = res4[p] + in4[p] * invScale * g;
            }
            for (int p = hiddenDim4 * 4 + (int)tId; p < hiddenDim; p += 32) {
                float g = gammaPtr ? gammaPtr[p] : 1.0f;
                out[p] = residualBase[p] + in[p] * invScale * g;
            }
        } else {
            for (int p = (int)tId; p < hiddenDim4; p += 32) {
                float4 g = gamma4 ? gamma4[p] : float4(1.0f);
                out4[p] = in4[p] * invScale * g;
            }
            for (int p = hiddenDim4 * 4 + (int)tId; p < hiddenDim; p += 32) {
                float g = gammaPtr ? gammaPtr[p] : 1.0f;
                out[p] = in[p] * invScale * g;
            }
        }
    }
}

// RMSNorm of one row reduced across MG_RMSNORM_WIDE_TG threads (simd_sum, then threadgroup partials), same semantics as mg_rmsnorm_op including the residual fusion.
// in: [hiddenDim] f32 read; out: [hiddenDim] f32 write; hiddenDim: row length; wNorm: [hiddenDim] f32 or null; normType: 0 = (1 + gamma), else gamma; eps: epsilon; tId: thread in threadgroup; simdLane, simdId: lane and SIMD group; partials: [MG_RMSNORM_WIDE_SIMDS] f32 threadgroup scratch; residualBase: [hiddenDim] f32 read or null.
// Launch: one threadgroup of exactly MG_RMSNORM_WIDE_TG threads per row.
inline void mg_rmsnorm_wide_op(
    device const float* in,
    device float* out,
    int hiddenDim,
    device const float4* wNorm,
    int normType,
    float eps,
    uint tId,
    uint simdLane,
    uint simdId,
    threadgroup float* partials,
    device const float* residualBase = nullptr
) {
    if (eps <= 0.0f || isnan(eps)) eps = 1e-6f;
    int dim4 = hiddenDim / 4;
    device const float4* in4 = (device const float4*)in;

    float sumSq = 0.0f;
    for (int p = (int)tId; p < dim4; p += MG_RMSNORM_WIDE_TG) {
        float4 v = in4[p];
        sumSq += dot(v, v);
    }
    for (int p = dim4 * 4 + (int)tId; p < hiddenDim; p += MG_RMSNORM_WIDE_TG) {
        float v = in[p];
        sumSq += v * v;
    }
    sumSq = simd_sum(sumSq);
    if (simdLane == 0u) {
        partials[simdId] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < MG_RMSNORM_WIDE_SIMDS; ++i) {
        total += partials[i];
    }
    float invScale = rsqrt(total / float(hiddenDim) + eps);
    if (isnan(invScale) || isinf(invScale)) {
        invScale = 1.0f;
    }

    device float4* out4 = (device float4*)out;
    device const float4* gamma4 = wNorm;
    device const float* gammaPtr = (device const float*)wNorm;
    bool hasResidual = (residualBase != nullptr);
    device const float4* res4 = hasResidual ? (device const float4*)residualBase : nullptr;
    bool gemmaNorm = ((normType & 0xFF) == 0);

    for (int p = (int)tId; p < dim4; p += MG_RMSNORM_WIDE_TG) {
        float4 g = gamma4 ? gamma4[p] : (gemmaNorm ? float4(0.0f) : float4(1.0f));
        float4 scale = gemmaNorm ? (float4(1.0f) + g) : g;
        float4 v = in4[p] * invScale * scale;
        out4[p] = hasResidual ? (res4[p] + v) : v;
    }
    for (int p = dim4 * 4 + (int)tId; p < hiddenDim; p += MG_RMSNORM_WIDE_TG) {
        float g = gammaPtr ? gammaPtr[p] : (gemmaNorm ? 0.0f : 1.0f);
        float scale = gemmaNorm ? (1.0f + g) : g;
        float v = in[p] * invScale * scale;
        out[p] = hasResidual ? (residualBase[p] + v) : v;
    }
}

// Wide RMSNorm of each row (eager launch).
// in: [rows, dimM] f32 read; weight: [dimM] f32; out: [rows, dimM] f32 write; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon.
// Launch: 1D, one threadgroup of MG_RMSNORM_WIDE_TG (256) threads per row (rows threadgroups).
kernel void rmsnorm_kernel(
    device const float* in [[buffer(0)]],
    device const float4* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& dimM [[buffer(3)]],
    constant uint32_t& normType [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[MG_RMSNORM_WIDE_SIMDS];
    device const float* inRow = in + (size_t)groupIdx * (size_t)dimM;
    device float* outRow = out + (size_t)groupIdx * (size_t)dimM;
    mg_rmsnorm_wide_op(inRow, outRow, (int)dimM, weight, (int)normType, eps, tId, simdLane, simdId, partials);
}

// Wide RMSNorm of each group of each row (eager launch): a row of groups*dimM floats is normalised group by group, group g scaled by weight[g*dimM ...].
// in: [rows, groups*dimM] f32 read; weight: [groups*dimM] f32; out: [rows, groups*dimM] f32 write; dimM: group length (multiple of 4); groups: groups per row; normType: 0 = (1 + gamma), else gamma; eps: epsilon.
// Launch: 1D, one threadgroup of MG_RMSNORM_WIDE_TG (256) threads per group (rows*groups threadgroups).
kernel void rmsnorm_grouped_kernel(
    device const float* in [[buffer(0)]],
    device const float4* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& dimM [[buffer(3)]],
    constant uint32_t& groups [[buffer(4)]],
    constant uint32_t& normType [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[MG_RMSNORM_WIDE_SIMDS];
    device const float* inRow = in + (size_t)groupIdx * (size_t)dimM;
    device float* outRow = out + (size_t)groupIdx * (size_t)dimM;
    device const float4* w = weight + (size_t)(groupIdx % groups) * (size_t)(dimM / 4);
    mg_rmsnorm_wide_op(inRow, outRow, (int)dimM, w, (int)normType, eps, tId, simdLane, simdId, partials);
}

// Wide RMSNorm of each row with a fused residual add (eager launch): out = residual + normed(in).
// in: [rows, dimM] f32 read; weight: [dimM] f32; out: [rows, dimM] f32 write; residual: [rows, dimM] f32 read; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon.
// Launch: 1D, one threadgroup of MG_RMSNORM_WIDE_TG (256) threads per row (rows threadgroups).
kernel void rmsnorm_add_kernel(
    device const float* in [[buffer(0)]],
    device const float4* weight [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    constant uint32_t& dimM [[buffer(4)]],
    constant uint32_t& normType [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[MG_RMSNORM_WIDE_SIMDS];
    device const float* inRow = in + (size_t)groupIdx * (size_t)dimM;
    device float* outRow = out + (size_t)groupIdx * (size_t)dimM;
    device const float* resRow = residual + (size_t)groupIdx * (size_t)dimM;
    mg_rmsnorm_wide_op(inRow, outRow, (int)dimM, weight, (int)normType, eps, tId, simdLane, simdId, partials, resRow);
}

// Fused add-then-norm per row (eager launch): hidden = addA + addScale * addB (persisted), out = normed(hidden) * gamma. Unlike rmsnorm_add_kernel the norm sees the post-add values.
// addA, addB: [rows, dimM] f32 read; hidden: [rows, dimM] f32 write; weight: [dimM] f32 or null; out: [rows, dimM] f32 write; dimM: row length; normType: 0 = (1 + gamma), else gamma; eps: epsilon; addScale: scale of addB.
// Launch: 1D, one threadgroup of MG_RMSNORM_WIDE_TG (256) threads per row (rows threadgroups); the wide threadgroup keeps the add parallel and makes the fusion a net win.
kernel void add_rmsnorm_kernel(
    device const float* addA [[buffer(0)]],
    device const float* addB [[buffer(1)]],
    device float* hidden [[buffer(2)]],
    device const float4* weight [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint32_t& dimM [[buffer(5)]],
    constant uint32_t& normType [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant float& addScale [[buffer(8)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[MG_RMSNORM_WIDE_SIMDS];

    size_t base = (size_t)groupIdx * (size_t)dimM;
    device const float* aRow = addA + base;
    device const float* bRow = addB + base;
    device float* hRow = hidden + base;
    device float* outRow = out + base;

    int dim = (int)dimM;
    int dim4 = dim / 4;
    device const float4* a4 = (device const float4*)aRow;
    device const float4* b4 = (device const float4*)bRow;
    device float4* h4 = (device float4*)hRow;

    // Phase 1: the residual add and its sum of squares in one pass.
    float sumSq = 0.0f;
    for (int p = (int)tId; p < dim4; p += MG_RMSNORM_WIDE_TG) {
        float4 v = a4[p] + addScale * b4[p];
        h4[p] = v;
        sumSq += dot(v, v);
    }
    for (int p = dim4 * 4 + (int)tId; p < dim; p += MG_RMSNORM_WIDE_TG) {
        float v = aRow[p] + addScale * bRow[p];
        hRow[p] = v;
        sumSq += v * v;
    }

    // Phase 2: reduce sumSq across the threadgroup.
    sumSq = simd_sum(sumSq);
    if (simdLane == 0u) {
        partials[simdId] = sumSq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < MG_RMSNORM_WIDE_SIMDS; ++i) {
        total += partials[i];
    }
    float safeEps = (eps <= 0.0f || isnan(eps)) ? 1e-6f : eps;
    float invScale = rsqrt(total / float(dim) + safeEps);
    if (isnan(invScale) || isinf(invScale)) {
        invScale = 1.0f;
    }

    // Phase 3: scale and gamma; each thread re-reads only elements it wrote, so no extra barrier.
    device const float4* h4c = (device const float4*)hRow;
    device float4* out4 = (device float4*)outRow;
    bool gemmaNorm = ((normType & 0xFF) == 0);
    device const float* gammaPtr = (device const float*)weight;
    for (int p = (int)tId; p < dim4; p += MG_RMSNORM_WIDE_TG) {
        float4 g = weight ? weight[p] : float4(0.0f);
        float4 scale = gemmaNorm ? (float4(1.0f) + g) : g;
        out4[p] = h4c[p] * invScale * scale;
    }
    for (int p = dim4 * 4 + (int)tId; p < dim; p += MG_RMSNORM_WIDE_TG) {
        float g = gammaPtr ? gammaPtr[p] : 0.0f;
        float scale = gemmaNorm ? (1.0f + g) : g;
        outRow[p] = hRow[p] * invScale * scale;
    }
}

// Per-head RMSNorm of Q, K and V by 32-lane SIMD groups; group simdGroupId handles heads simdGroupId, simdGroupId + numGroups, ...
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout (actV may be null); wQNorm, wKNorm: [headDim] f32 or null; normType: 0 = (1 + gamma), else gamma; eps: epsilon; simdGroupId, simdLaneId: group and lane; numGroups: launched groups, must match the grid or heads are skipped; vCacheOut: V cache or null (V is then written to its slot instead of actV); vCache*: slot parameters.
// Launch: 1D, one 32-thread group per threadgroup, numGroups threadgroups; headDim must be a multiple of 4.
inline void mg_qknorm_op(
    device float* actQ,
    device float* actK,
    device float* actV,
    device const float* wQNorm,
    device const float* wKNorm,
    int nHeads,
    int nKVHeads,
    int headDim,
    int normType,
    float eps,
    uint simdGroupId,
    uint simdLaneId,
    uint numGroups = 16,
    device float* vCacheOut = nullptr,
    int vCacheMaxSeqLen = 0,
    int vCacheTokenPos = 0,
    int vCacheWindowSize = 0,
    bool vCacheCircular = false
) {
    if (numGroups == 0) numGroups = 1;
    int headDim4 = headDim / 4;
    if (wQNorm != nullptr) {
        device const float4* wQNorm4 = (device const float4*)wQNorm;
        for (int h = (int)simdGroupId; h < nHeads; h += (int)numGroups) {
            float invQ = mg_rmsnorm_inv_scale(actQ + h * headDim, headDim, eps, simdLaneId);
            device float4* actQ4 = (device float4*)(actQ + h * headDim);
            for (int p = (int)simdLaneId; p < headDim4; p += 32) {
                float4 gamma = wQNorm4[p];
                float4 v = actQ4[p];
                actQ4[p] = ((normType & 0xFF) == 0) ? (v * invQ * (float4(1.0f) + gamma)) : (v * invQ * gamma);
            }
        }
    }
    if (wKNorm != nullptr) {
        device const float4* wKNorm4 = (device const float4*)wKNorm;
        for (int h = (int)simdGroupId; h < nKVHeads; h += (int)numGroups) {
            float invK = mg_rmsnorm_inv_scale(actK + h * headDim, headDim, eps, simdLaneId);
            device float4* actK4 = (device float4*)(actK + h * headDim);
            for (int p = (int)simdLaneId; p < headDim4; p += 32) {
                float4 gamma = wKNorm4[p];
                float4 v = actK4[p];
                actK4[p] = ((normType & 0xFF) == 0) ? (v * invK * (float4(1.0f) + gamma)) : (v * invK * gamma);
            }
        }
    }
    if (actV != nullptr) {
        for (int h = (int)simdGroupId; h < nKVHeads; h += (int)numGroups) {
            float invV = mg_rmsnorm_inv_scale(actV + h * headDim, headDim, eps, simdLaneId);
            device float4* actV4 = (device float4*)(actV + h * headDim);
            for (int p4 = (int)simdLaneId; p4 < headDim4; p4 += 32) {
                float4 vOut = actV4[p4] * invV;
                if (vCacheOut != nullptr) {
                    // 4 consecutive dims map to 4 consecutive cache offsets, so one bounds check covers the group.
                    long off = mg_kv_cache_slot_offset(h, p4 * 4, headDim, vCacheTokenPos, vCacheMaxSeqLen, vCacheWindowSize, vCacheCircular);
                    if (off >= 0) *(device float4*)(vCacheOut + off) = vOut;
                } else {
                    actV4[p4] = vOut;
                }
            }
        }
    }
}

// Per-head QK(V) RMSNorm (eager launch); numGroups is read from the grid so prefill can scale it past 16.
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout; wQNorm, wKNorm: [headDim] f32 or null; nHeads, nKVHeads, headDim: shape; eps: epsilon; normType: 0 = (1 + gamma), else gamma.
// Launch: 1D, one 32-thread group per threadgroup, any number of threadgroups.
kernel void qknorm_kernel(
    device float* actQ [[buffer(0)]],
    device float* actK [[buffer(1)]],
    device const float* wQNorm [[buffer(2)]],
    device const float* wKNorm [[buffer(3)]],
    device float* actV [[buffer(4)]],
    constant uint32_t& nHeads [[buffer(5)]],
    constant uint32_t& nKVHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint32_t& normType [[buffer(9)]],
    uint threadGroupId [[threadgroup_position_in_grid]],
    uint threadIdInGroup [[thread_position_in_threadgroup]],
    uint numGroups [[threadgroups_per_grid]]
) {
    mg_qknorm_op(actQ, actK, actV, wQNorm, wKNorm, (int)nHeads, (int)nKVHeads, (int)headDim, (int)normType, eps, threadGroupId, threadIdInGroup, numGroups);
}

// Per-head QK(V) RMSNorm that writes V's normalized value straight into the KV cache (eager launch); state[0]/state[1] = tokenPos/maxSeqLen as in kv_store_kernel.
// actQ: [nHeads, headDim] f32 inout; actK, actV: [nKVHeads, headDim] f32 inout; wQNorm, wKNorm: [headDim] f32 or null; vCache: [nKVHeads, maxSeqLen, headDim] f32 write; state: u32[2] or null; nHeads, nKVHeads, headDim: shape; eps: epsilon; normType: 0 = (1 + gamma), else gamma; windowSize: ring length; circular: ring mode.
// Launch: 1D, one 32-thread group per threadgroup, 16 threadgroups.
kernel void qknorm_kvstore_kernel(
    device float* actQ [[buffer(0)]],
    device float* actK [[buffer(1)]],
    device const float* wQNorm [[buffer(2)]],
    device const float* wKNorm [[buffer(3)]],
    device float* actV [[buffer(4)]],
    device float* vCache [[buffer(5)]],
    device const uint32_t* state [[buffer(6)]],
    constant uint32_t& nHeads [[buffer(7)]],
    constant uint32_t& nKVHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    constant uint32_t& normType [[buffer(11)]],
    constant uint32_t& windowSize [[buffer(12)]],
    constant uint32_t& circular [[buffer(13)]],
    uint threadGroupId [[threadgroup_position_in_grid]],
    uint threadIdInGroup [[thread_position_in_threadgroup]]
) {
    int tokenPos = state ? (int)state[0] : 0;
    int maxSeqLen = state ? (int)state[1] : 4096;
    mg_qknorm_op(actQ, actK, actV, wQNorm, wKNorm, (int)nHeads, (int)nKVHeads, (int)headDim,
        (int)normType, eps, threadGroupId, threadIdInGroup, 16,
        vCache, maxSeqLen, tokenPos, (int)windowSize, circular != 0);
}

// LayerNorm of one row by a single 32-lane SIMD group: out = (in - mean) * invStd * gamma + beta.
// in: [rows, hiddenDim] f32 read; gamma, beta: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon; rowIdx: row; tId: thread in threadgroup (lanes >= 32 exit).
// Launch: 1D, one threadgroup per row (rows threadgroups), SIMD width 32.
inline void mg_layernorm_op(
    device const float* in,
    device const float* gamma,
    device const float* beta,
    device float* out,
    int hiddenDim,
    float eps,
    uint rowIdx,
    uint tId
) {
    if (tId >= 32) return;
    uint offset = rowIdx * hiddenDim;

    float sum = 0.0;
    for (int i = tId; i < hiddenDim; i += 32) {
        sum += in[offset + i];
    }
    float totalSum = simd_sum(sum);
    float mean = totalSum / (float)hiddenDim;

    float varSum = 0.0;
    for (int i = tId; i < hiddenDim; i += 32) {
        float diff = in[offset + i] - mean;
        varSum += diff * diff;
    }
    float totalVarSum = simd_sum(varSum);
    float variance = totalVarSum / (float)hiddenDim;
    float invStd = 1.0 / sqrt(max(0.0f, variance) + eps);

    for (int i = tId; i < hiddenDim; i += 32) {
        float val = (in[offset + i] - mean) * invStd;
        if (gamma) {
            val *= gamma[i];
        }
        if (beta) {
            val += beta[i];
        }
        out[offset + i] = val;
    }
}

// LayerNorm of each row (eager launch).
// in: [rows, hiddenDim] f32 read; gamma, beta: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon.
// Launch: 1D, one threadgroup per row (rows threadgroups), threads beyond the first 32 exit.
kernel void layernorm_kernel(
    device const float* in [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& hiddenDim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]]
) {
    mg_layernorm_op(in, gamma, beta, out, (int)hiddenDim, eps, groupIdx, tId);
}

// Variance norm of one row: out = in * alpha * rsqrt(eps + var(in)) with the unbiased (n-1) variance; the input is not mean-subtracted. Not an RMSNorm and not a LayerNorm.
// in: [rows, hiddenDim] f32 read; alpha: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon added to the variance; rowIdx: row; tId: thread in threadgroup (lanes >= 32 exit).
// Launch: 1D, one threadgroup per row (rows threadgroups), SIMD width 32; hiddenDim == 1 falls back to the uncorrected variance.
inline void mg_variance_norm_op(
    device const float* in,
    device const float* alpha,
    device float* out,
    int hiddenDim,
    float eps,
    uint rowIdx,
    uint tId
) {
    if (tId >= 32) return;
    uint offset = rowIdx * hiddenDim;

    float sum = 0.0f;
    for (int i = tId; i < hiddenDim; i += 32) {
        sum += in[offset + i];
    }
    float mean = simd_sum(sum) / (float)hiddenDim;

    float varSum = 0.0f;
    for (int i = tId; i < hiddenDim; i += 32) {
        float diff = in[offset + i] - mean;
        varSum += diff * diff;
    }
    float denom = (hiddenDim > 1) ? (float)(hiddenDim - 1) : 1.0f;
    float variance = simd_sum(varSum) / denom;
    float invStd = rsqrt(eps + max(0.0f, variance));

    for (int i = tId; i < hiddenDim; i += 32) {
        float scale = alpha ? alpha[i] : 1.0f;
        out[offset + i] = in[offset + i] * scale * invStd;
    }
}

// Variance norm of each row (eager launch); see mg_variance_norm_op.
// in: [rows, hiddenDim] f32 read; alpha: [hiddenDim] f32 or null; out: [rows, hiddenDim] f32 write; hiddenDim: row length; eps: epsilon.
// Launch: 1D, one threadgroup per row (rows threadgroups), threads beyond the first 32 exit.
kernel void variancenorm_kernel(
    device const float* in [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& hiddenDim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]]
) {
    mg_variance_norm_op(in, alpha, out, (int)hiddenDim, eps, groupIdx, tId);
}
