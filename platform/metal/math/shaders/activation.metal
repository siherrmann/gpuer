#include <metal_stdlib>
using namespace metal;

// Gated tanh-GELU of one value pair: up * gelu_tanh(gate), saturated outside [-10, 10].
// gate: gate value; up: up-projection value.
// Per-thread helper, no launch geometry.
inline float mg_geglu(float gate, float up) {
    float x = gate;
    if (x > 10.0f) return up * x;
    if (x < -10.0f) return 0.0f;
    float y = 0.7978845608f * (x + 0.044715f * x * x * x);
    return up * (0.5f * x * (1.0f + tanh(clamp(y, -10.0f, 10.0f))));
}

// GeGLU over n floats: out[i] = mg_geglu(gate[i], up[i]), a scalar grid-stride loop (one coalesced element per thread
// and step; float4 steps left three quarters of the compiler's one-thread-per-element grid idle).
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_geglu_op(
    device const float* gate,
    device const float* up,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    for (uint i = id; i < (uint)n; i += totalThreads) {
        out[i] = mg_geglu(gate[i], up[i]);
    }
}

// GeGLU over n floats (eager launch): out = up * gelu_tanh(gate).
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void geglu_kernel(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& n [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_geglu_op(gate, up, out, (int)n, id, total);
}

// Gated SiLU of one value pair: up * silu(gate).
// gate: gate value; up: up-projection value.
// Per-thread helper, no launch geometry.
inline float mg_swiglu(float gate, float up) {
    return up * (gate / (1.0f + exp(-gate)));
}

// SwiGLU over n floats: out[i] = mg_swiglu(gate[i], up[i]), a scalar grid-stride loop (one coalesced element per thread
// and step; float4 steps left three quarters of the compiler's one-thread-per-element grid idle).
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_swiglu_op(
    device const float* gate,
    device const float* up,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    for (uint i = id; i < (uint)n; i += totalThreads) {
        out[i] = mg_swiglu(gate[i], up[i]);
    }
}

// SwiGLU over n floats (eager launch): out = up * silu(gate).
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void swiglu_kernel(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& n [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_swiglu_op(gate, up, out, (int)n, id, total);
}

// Gated quick-GELU of one value pair: up * gate * sigmoid(1.702 gate).
// gate: gate value; up: up-projection value.
// Per-thread helper, no launch geometry.
inline float mg_quick_gelu_gated(float gate, float up) {
    float sigmoidVal = 1.0f / (1.0f + exp(-1.702f * gate));
    return up * (gate * sigmoidVal);
}

// Quick-GELU of n floats, one thread per 4 consecutive elements (scalar tail for the last group).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, ceil(n/4) threads, 256 threads per threadgroup; id = global thread index.
inline void mg_quick_gelu_op(
    device const float* in,
    device float* out,
    int n,
    uint id
) {
    uint idx = id * 4;
    if (idx + 3 < (uint)n) {
        device const float4* in_v = (device const float4*)(in + idx);
        device float4* out_v = (device float4*)(out + idx);
        float4 x = *in_v;
        *out_v = float4(x.x / (1.0f + exp(-1.702f * x.x)),
                        x.y / (1.0f + exp(-1.702f * x.y)),
                        x.z / (1.0f + exp(-1.702f * x.z)),
                        x.w / (1.0f + exp(-1.702f * x.w)));
    } else {
        for (uint i = idx; i < (uint)n; i++) {
            out[i] = in[i] / (1.0f + exp(-1.702f * in[i]));
        }
    }
}

// Gated quick-GELU over n floats: out[i] = mg_quick_gelu_gated(gate[i], up[i]). No kernel uses it yet.
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_quick_gelu_gated_op(
    device const float* gate,
    device const float* up,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    uint numVec4 = (uint)n / 4;
    device const float4* gate4 = (device const float4*)gate;
    device const float4* up4 = (device const float4*)up;
    device float4* out4 = (device float4*)out;
    for (uint i = id; i < numVec4; i += totalThreads) {
        float4 g = gate4[i];
        float4 u = up4[i];
        out4[i] = float4(mg_quick_gelu_gated(g.x, u.x), mg_quick_gelu_gated(g.y, u.y),
                          mg_quick_gelu_gated(g.z, u.z), mg_quick_gelu_gated(g.w, u.w));
    }
    uint remainderStart = numVec4 * 4;
    for (uint i = remainderStart + id; i < (uint)n; i += totalThreads) {
        out[i] = mg_quick_gelu_gated(gate[i], up[i]);
    }
}

// Quick-GELU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, ceil(n/4) threads (one thread per 4 elements), 256 threads per threadgroup.
kernel void quick_gelu_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    mg_quick_gelu_op(in, out, (int)n, id);
}

// ReGLU of one value pair: up * relu(gate)^2.
// gate: gate value; up: up-projection value.
// Per-thread helper, no launch geometry.
inline float mg_reglu(float gate, float up) {
    float r = max(0.0f, gate);
    return up * (r * r);
}

// ReGLU over n floats: out[i] = mg_reglu(gate[i], up[i]). No kernel uses it yet.
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_reglu_op(
    device const float* gate,
    device const float* up,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    uint numVec4 = (uint)n / 4;
    device const float4* gate4 = (device const float4*)gate;
    device const float4* up4 = (device const float4*)up;
    device float4* out4 = (device float4*)out;
    for (uint i = id; i < numVec4; i += totalThreads) {
        float4 g = gate4[i];
        float4 u = up4[i];
        out4[i] = float4(mg_reglu(g.x, u.x), mg_reglu(g.y, u.y),
                          mg_reglu(g.z, u.z), mg_reglu(g.w, u.w));
    }
    uint remainderStart = numVec4 * 4;
    for (uint i = remainderStart + id; i < (uint)n; i += totalThreads) {
        out[i] = mg_reglu(gate[i], up[i]);
    }
}

// Error function, Abramowitz & Stegun 7.1.26 (max abs error ~1.5e-7); MSL has no builtin erf.
// x: input value.
// Per-thread helper, no launch geometry.
inline float mg_erf_approx(float x) {
    float p = 0.3275911f;
    float a1 = 0.254829592f;
    float a2 = -0.284496736f;
    float a3 = 1.421413741f;
    float a4 = -1.453152027f;
    float a5 = 1.061405429f;

    float absX = fabs(x);
    float t = 1.0f / (1.0f + p * absX);
    float y = 1.0f - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * exp(-absX * absX);
    return x >= 0.0f ? y : -y;
}

// Exact GELU of one value: 0.5 * x * (1 + mgt_erf(x / sqrt(2))).
// x: input value.
// Per-thread helper, no launch geometry.
inline float mg_gelu_erf(float x) {
    return 0.5f * x * (1.0f + mg_erf_approx(x * 0.7071067811865476f));
}

// Tanh-approximation GELU of one value, saturated outside [-10, 10] (matches HF gelu_pytorch_tanh for Gemma).
// x: input value.
// Per-thread helper, no launch geometry.
inline float mg_gelu_tanh(float x) {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    float y = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(y, -10.0f, 10.0f)));
}

// Tanh-GELU over n floats: out[i] = mg_gelu_tanh(in[i]), float4 body plus scalar tail. Also the PLE input-gate activation, keep it tanh.
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_gelu_tanh_op(
    device const float* in,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    uint numVec4 = (uint)n / 4;
    device const float4* in4 = (device const float4*)in;
    device float4* out4 = (device float4*)out;

    for (uint i = id; i < numVec4; i += totalThreads) {
        float4 x = in4[i];
        out4[i] = float4(
            mg_gelu_tanh(x.x),
            mg_gelu_tanh(x.y),
            mg_gelu_tanh(x.z),
            mg_gelu_tanh(x.w)
        );
    }

    uint remainderStart = numVec4 * 4;
    for (uint i = remainderStart + id; i < (uint)n; i += totalThreads) {
        out[i] = mg_gelu_tanh(in[i]);
    }
}

// Exact GELU over n floats: out[i] = mg_gelu_erf(in[i]), float4 body plus scalar tail.
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_gelu_erf_op(
    device const float* in,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    uint numVec4 = (uint)n / 4;
    device const float4* in4 = (device const float4*)in;
    device float4* out4 = (device float4*)out;

    for (uint i = id; i < numVec4; i += totalThreads) {
        float4 x = in4[i];
        out4[i] = float4(
            mg_gelu_erf(x.x),
            mg_gelu_erf(x.y),
            mg_gelu_erf(x.z),
            mg_gelu_erf(x.w)
        );
    }

    uint remainderStart = numVec4 * 4;
    for (uint i = remainderStart + id; i < (uint)n; i += totalThreads) {
        out[i] = mg_gelu_erf(in[i]);
    }
}

// Exact (erf) GELU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void gelu_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_gelu_erf_op(in, out, (int)n, id, total);
}

// Tanh-approximation GELU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void gelu_tanh_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_gelu_tanh_op(in, out, (int)n, id, total);
}

// SiLU over n floats with a grid-stride loop: out[i] = in[i] / (1 + exp(-in[i])).
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_silu_op(
    device const float* in,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    for (uint i = id; i < (uint)n; i += totalThreads) {
        float x = in[i];
        out[i] = x / (1.0f + exp(-x));
    }
}

// SiLU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void silu_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint32_t& n [[buffer(2)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_silu_op(in, out, (int)n, id, total);
}

// ReLU over n floats, one thread per 4 consecutive elements (scalar tail for the last group).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, ceil(n/4) threads, 256 threads per threadgroup; id = global thread index.
inline void mg_relu_op(
    device const float* in,
    device float* out,
    int n,
    uint id
) {
    uint idx = id * 4;
    if (idx + 3 < (uint)n) {
        device const float4* in_v = (device const float4*)(in + idx);
        device float4* out_v = (device float4*)(out + idx);
        float4 x = *in_v;
        *out_v = float4(x.x < 0.0f ? 0.0f : x.x,
                        x.y < 0.0f ? 0.0f : x.y,
                        x.z < 0.0f ? 0.0f : x.z,
                        x.w < 0.0f ? 0.0f : x.w);
    } else {
        for (uint i = idx; i < (uint)n; i++) {
            out[i] = in[i] < 0.0f ? 0.0f : in[i];
        }
    }
}

// ReLU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, ceil(n/4) threads (one thread per 4 elements), 256 threads per threadgroup.
kernel void relu_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    mg_relu_op(in, out, (int)n, id);
}

// Sigmoid over n floats with a grid-stride loop: out[i] = 1 / (1 + exp(-in[i])).
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_sigmoid_op(
    device const float* in,
    device float* out,
    int n,
    uint id,
    uint totalThreads
) {
    for (uint i = id; i < (uint)n; i += totalThreads) {
        out[i] = 1.0f / (1.0f + exp(-in[i]));
    }
}

// Sigmoid over n floats (eager launch). The stride must be the real grid width: callers run it in place and sigmoid is not idempotent.
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void sigmoid_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_sigmoid_op(in, out, (int)n, id, total);
}

// Row softmax over a strided matrix: one 32-lane SIMD group per row, out = softmax(in * scale).
// in: [rows, stride] f32 read; out: [rows, stride] f32 write; rows, cols: shape; stride: row pitch in floats; scale: pre-multiplier; rowIdx: row; tId: lane.
// Launch: 1D, one 32-thread threadgroup per row (rows threadgroups); rowIdx = threadgroup index, tId = thread in threadgroup.
inline void mg_softmax_strided_op(
    device const float* in,
    device float* out,
    int rows,
    int cols,
    int stride,
    float scale,
    uint rowIdx,
    uint tId
) {
    if (rowIdx >= (uint)rows) return;
    uint offset = rowIdx * (uint)stride;

    float maxVal = -1e30f;
    for (int c = (int)tId; c < cols; c += 32) {
        float val = in[offset + c] * scale;
        if (val > maxVal) maxVal = val;
    }
    maxVal = simd_max(maxVal);

    // The exponentials are computed twice instead of stored and re-read: two reads of in and one write of out instead
    // of two reads, two writes and a read; the same values, so the same bits.
    float sum = 0.0f;
    for (int c = (int)tId; c < cols; c += 32) {
        sum += exp(in[offset + c] * scale - maxVal);
    }
    sum = simd_sum(sum);
    float invSum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    for (int c = (int)tId; c < cols; c += 32) {
        out[offset + c] = exp(in[offset + c] * scale - maxVal) * invSum;
    }
}

// Row softmax over a dense [rows, cols] matrix: mg_softmax_strided_op with stride = cols.
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; rows, cols: shape; scale: pre-multiplier; rowIdx: row; tId: lane.
// Launch: 1D, one 32-thread threadgroup per row (rows threadgroups); rowIdx = threadgroup index, tId = thread in threadgroup.
inline void mg_softmax_op(
    device const float* in,
    device float* out,
    int rows,
    int cols,
    float scale,
    uint rowIdx,
    uint tId
) {
    mg_softmax_strided_op(in, out, rows, cols, cols, scale, rowIdx, tId);
}

// Causal row softmax: key c is visible to row r only when c <= rowOffset + r; masked entries are written as 0.
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; rows, cols: shape; scale: pre-multiplier; rowOffset: absolute position of row 0.
// Launch: 1D, one 32-thread threadgroup per row (rows threadgroups).
kernel void softmax_causal_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& rows [[buffer(2)]],
    constant int32_t& cols [[buffer(3)]],
    constant float& scale [[buffer(4)]],
    constant int32_t& rowOffset [[buffer(5)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]]
) {
    if ((int)groupIdx >= rows) {
        return;
    }
    uint offset = groupIdx * (uint)cols;
    int last = rowOffset + (int)groupIdx;

    float maxVal = -1e30f;
    for (int c = (int)tId; c < cols; c += 32) {
        if (c > last) {
            continue;
        }
        float val = in[offset + c] * scale;
        if (val > maxVal) maxVal = val;
    }
    maxVal = simd_max(maxVal);

    float sum = 0.0f;
    for (int c = (int)tId; c < cols; c += 32) {
        if (c > last) {
            out[offset + c] = 0.0f;
            continue;
        }
        float val = exp(in[offset + c] * scale - maxVal);
        out[offset + c] = val;
        sum += val;
    }
    sum = simd_sum(sum);
    float invSum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    for (int c = (int)tId; c < cols; c += 32) {
        if (c > last) {
            continue;
        }
        out[offset + c] *= invSum;
    }
}

// Row softmax (eager launch).
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; rows, cols: shape; scale: pre-multiplier.
// Launch: 1D, one 32-thread threadgroup per row (rows threadgroups).
kernel void softmax_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& rows [[buffer(2)]],
    constant int32_t& cols [[buffer(3)]],
    constant float& scale [[buffer(4)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]]
) {
    mg_softmax_op(in, out, (int)rows, (int)cols, scale, (int)groupIdx, tId);
}

// Soft-caps n floats: out = capVal * tanh(in / capVal). totalThreads == 0 means one element per thread, otherwise grid-stride.
// in: [n] f32 read; out: [n] f32 write (may alias in); capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_softcap_op(
    device const float* in,
    device float* out,
    float capVal,
    int n,
    uint id,
    uint totalThreads = 0
) {
    if (totalThreads == 0) {
        if (id < (uint)n) {
            out[id] = capVal * tanh(in[id] / capVal);
        }
    } else {
        for (uint i = id; i < (uint)n; i += totalThreads) {
            out[i] = capVal * tanh(in[i] / capVal);
        }
    }
}

// Soft-caps n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void softcap_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant float& capVal [[buffer(2)]],
    constant int32_t& n [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_softcap_op(in, out, capVal, (int)n, id, total);
}

// ELU over n floats with a grid-stride loop: x for x > 0, alpha * (exp(x) - 1) otherwise.
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count; alpha: negative-side scale.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_elu_op(
    device const float* in,
    device float* out,
    int n,
    float alpha,
    uint id,
    uint totalThreads
) {
    for (uint i = id; i < (uint)n; i += totalThreads) {
        float x = in[i];
        out[i] = x > 0.0f ? x : alpha * (exp(x) - 1.0f);
    }
}

// ELU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count; alpha: negative-side scale.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void elu_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& n [[buffer(2)]],
    constant float& alpha [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_elu_op(in, out, (int)n, alpha, id, total);
}
