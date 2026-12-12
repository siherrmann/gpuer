#include <metal_stdlib>
using namespace metal;

// Flash-decode merge with a learned attention sink (gpt-oss / Flint "softmax_type: learnable"): one extra per-head logit joins the softmax denominator and carries no value, out = sum_i p_i v_i / (sum_i p_i + exp(sink - m)).
// partials: split records from flash_decode_partial_kernel read; out: [B, nHeads, headDim] f32 write; state: u32 state block (0 = tokenPos) read; sinks: [nHeads] f32 per-head sink logit read; B, nHeads, headDim: shape; windowSize: sliding window (0 = none).
// Launch: 1D, one simdgroup per (row, head) grid-strided over the threadgroups; threadgroup size a multiple of 32. Needs MG_FA_MAX_SPLITS (attention.metal), so it must follow attention.metal in the concatenated library.
kernel void flash_decode_merge_sink_kernel(
    device const float* partials [[buffer(0)]],
    device float* out [[buffer(1)]],
    device atomic_uint* state [[buffer(2)]],
    device const float* sinks [[buffer(3)]],
    constant uint32_t& B [[buffer(4)]],
    constant uint32_t& nHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant uint32_t& windowSize [[buffer(7)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint numTGs [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint pstride = headDim + 2u;
    uint simdGroupsPerTG = max(1u, tgSize / 32u);
    uint globalSimdId = tgId * simdGroupsPerTG + simdId;
    uint totalSimdGroups = max(1u, numTGs * simdGroupsPerTG);
    const uint nSplits = MG_FA_MAX_SPLITS;
    uint totalBH = B * max(1u, nHeads);

    for (uint bh = globalSimdId; bh < totalBH; bh += totalSimdGroups) {
        device const float* base = partials + (size_t)(bh * nSplits) * (size_t)pstride;
        const float sinkV = sinks[bh % max(1u, nHeads)];
        mg_fd_merge(base, pstride, (int)headDim, simdLane, out + (size_t)bh * (size_t)headDim, true, sinkV);
    }
}
