#include <metal_stdlib>
using namespace metal;

// Threads of the row-reducing hyper-connection kernels; MG_HC_SIMDS = MG_HC_TG / 32 sizes their partials array.
#define MG_HC_TG    256
#define MG_HC_SIMDS 8

// Mixes the residual streams of one element into a block input: out = (1/streams) * sum_s sigmoid(mixLogit[s]) * normed[s].
// normed, mixLogit: [rows, streams, dim] f32 read; out: [rows, dim] f32 write; rows, streams, dim: shape; id: global thread index (row * dim + element); total: grid width.
// Launch: 1D, any grid size, 256 threads per threadgroup.
inline void mg_hc_mix_op(
    device const float* normed,
    device const float* mixLogit,
    device float* out,
    uint rows,
    uint streams,
    uint dim,
    uint id,
    uint total
) {
    for (uint i = id; i < rows * dim; i += total) {
        uint r = i / dim, c = i % dim;
        float sum = 0.0f;
        for (uint s = 0; s < streams; s++) {
            size_t j = ((size_t)r * streams + s) * dim + c;
            sum += normed[j] / (1.0f + exp(-mixLogit[j]));
        }
        out[i] = sum / (float)streams;
    }
}

// Mixes the residual streams into a block input (eager launch), see mg_hc_mix_op.
// normed, mixLogit: [rows, streams, dim] f32 read; out: [rows, dim] f32 write; rows, streams, dim: shape.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void hc_mix_kernel(
    device const float* normed [[buffer(0)]],
    device const float* mixLogit [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& rows [[buffer(3)]],
    constant uint32_t& streams [[buffer(4)]],
    constant uint32_t& dim [[buffer(5)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_hc_mix_op(normed, mixLogit, out, rows, streams, dim, id, total);
}

// Adds a row to every stream, each stream gated by its own logit: acc[r, s, c] += y[r, c] * scale * sigmoid(logit[r, s]).
// y: [rows, dim] f32 read; logit: [rows, streams] f32 read; acc: [rows, streams, dim] f32 read/write; rows, streams, dim: shape; scale: gate scale; id: global thread index; total: grid width.
// Launch: 1D, any grid size, 256 threads per threadgroup.
inline void mg_sigmoid_gated_add_op(
    device const float* y,
    device const float* logit,
    device float* acc,
    uint rows,
    uint streams,
    uint dim,
    float scale,
    uint id,
    uint total
) {
    for (uint i = id; i < rows * streams * dim; i += total) {
        uint c = i % dim;
        uint rs = i / dim;
        uint r = rs / streams;
        float g = scale * (1.0f / (1.0f + exp(-logit[rs])));
        acc[i] = acc[i] + y[(size_t)r * dim + c] * g;
    }
}

// Adds a row to every stream gated by a per-stream sigmoid (eager launch), see mg_sigmoid_gated_add_op.
// y: [rows, dim] f32 read; logit: [rows, streams] f32 read; acc: [rows, streams, dim] f32 read/write; rows, streams, dim: shape; scale: gate scale.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void sigmoid_gated_add_kernel(
    device const float* y [[buffer(0)]],
    device const float* logit [[buffer(1)]],
    device float* acc [[buffer(2)]],
    constant uint32_t& rows [[buffer(3)]],
    constant uint32_t& streams [[buffer(4)]],
    constant uint32_t& dim [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_sigmoid_gated_add_op(y, logit, acc, rows, streams, dim, scale, id, total);
}

// Gates the n-gram value of one (row, stream) by how well its key matches the stream: d = key . query / sqrt(dim),
// g = sign(d) * sqrt(max(|d|, 1e-6)), out[r, s, c] = sigmoid(g) * value[r, c].
// key, query: [rows, streams, dim] f32 read (normalised); value: [rows, dim] f32 read; out: [rows, streams, dim] f32 write; streams, dim: shape; rs: the (row, stream) index; tId, simdLane, simdId: thread, lane and SIMD group in the threadgroup; partials: [MG_HC_SIMDS] threadgroup scratch.
// Launch: one threadgroup of MG_HC_TG threads per (row, stream).
inline void mg_ple_ngram_gate_op(
    device const float* key,
    device const float* query,
    device const float* value,
    device float* out,
    uint streams,
    uint dim,
    uint rs,
    uint tId,
    uint simdLane,
    uint simdId,
    threadgroup float* partials
) {
    device const float* k = key + (size_t)rs * dim;
    device const float* q = query + (size_t)rs * dim;
    float part = 0.0f;
    for (uint c = tId; c < dim; c += MG_HC_TG) part += k[c] * q[c];
    part = simd_sum(part);
    if (simdLane == 0) partials[simdId] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float d = 0.0f;
    for (uint i = 0; i < MG_HC_SIMDS; i++) d += partials[i];
    d /= sqrt((float)dim);
    float g = sqrt(max(fabs(d), 1e-6f)) * (d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f));
    float gate = 1.0f / (1.0f + exp(-g));
    device const float* v = value + (size_t)(rs / streams) * dim;
    device float* o = out + (size_t)rs * dim;
    for (uint c = tId; c < dim; c += MG_HC_TG) o[c] = gate * v[c];
}

// Gates the n-gram value per stream (eager launch), see mg_ple_ngram_gate_op.
// key, query: [rows, streams, dim] f32 read; value: [rows, dim] f32 read; out: [rows, streams, dim] f32 write; streams, dim: shape.
// Launch: 1D, one threadgroup of MG_HC_TG (256) threads per (row, stream): rows*streams threadgroups.
kernel void ple_ngram_gate_kernel(
    device const float* key [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device const float* value [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint32_t& streams [[buffer(4)]],
    constant uint32_t& dim [[buffer(5)]],
    uint rs [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float partials[MG_HC_SIMDS];
    mg_ple_ngram_gate_op(key, query, value, out, streams, dim, rs, tId, simdLane, simdId, partials);
}
