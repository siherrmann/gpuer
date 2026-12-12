#include <metal_stdlib>
using namespace metal;

// Adds two float arrays: C[i] = A[i] + B[i]; totalThreads == 0 means one element per thread, otherwise a grid-stride loop.
// A, B: [numElements] f32 read; C: [numElements] f32 write; numElements: element count; id: global thread index; totalThreads: grid width or 0.
// Launch: 1D, any grid size, 256 threads per threadgroup.
inline void mg_elementwise_add_op(
    device const float* A,
    device const float* B,
    device float* C,
    int numElements,
    uint id,
    uint totalThreads = 0
) {
    if (totalThreads == 0) {
        if (id < (uint)numElements) {
            C[id] = A[id] + B[id];
        }
    } else {
        for (uint i = id; i < (uint)numElements; i += totalThreads) {
            C[i] = A[i] + B[i];
        }
    }
}

// Adds two float arrays element-wise (eager launch).
// inA, inB: [numElements] f32 read; out: [numElements] f32 write; numElements: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
kernel void add_kernel(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& numElements [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint totalThreads [[threads_per_grid]]
) {
    mg_elementwise_add_op(inA, inB, out, (int)numElements, id, totalThreads);
}

// Multiplies two float arrays: C[i] = A[i] * B[i] over a scalar grid-stride loop (one coalesced element per thread
// and step: faster than float4 steps here, which left three quarters of a one-thread-per-element grid idle, and asks
// no alignment of the buffers).
// A, B: [numElements] f32 read; C: [numElements] f32 write; numElements: element count; id: global thread index; totalThreads: grid width.
// Launch: 1D, any grid size, 256 threads per threadgroup.
inline void mg_elementwise_mul_op(
    device const float* A,
    device const float* B,
    device float* C,
    int numElements,
    uint id,
    uint totalThreads
) {
    for (uint i = id; i < (uint)numElements; i += totalThreads) {
        C[i] = A[i] * B[i];
    }
}

// Multiplies two float arrays element-wise (eager launch).
// inA, inB: [numElements] f32 read; out: [numElements] f32 write; numElements: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
kernel void mul_kernel(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& numElements [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint totalThreads [[threads_per_grid]]
) {
    mg_elementwise_mul_op(inA, inB, out, (int)numElements, id, totalThreads);
}

// Scales a float array: out[i] = in[i] * scale; totalThreads == 0 means one element per thread, otherwise a float4 grid-stride loop plus scalar tail.
// in: [dim] f32 read; out: [dim] f32 write; dim: element count; scale: factor; globalId: global thread index; totalThreads: grid width or 0.
// Launch: 1D, any grid size, 256 threads per threadgroup.
inline void mg_scale_op(
    device const float* in,
    device float* out,
    int dim,
    float scale,
    uint globalId,
    uint totalThreads = 0
) {
    if (totalThreads == 0) {
        if (globalId < (uint)dim) {
            out[globalId] = in[globalId] * scale;
        }
    } else {
        uint numVec4 = (uint)dim / 4;
        device const float4* in4 = (device const float4*)in;
        device float4* out4 = (device float4*)out;
        for (uint i = globalId; i < numVec4; i += totalThreads) {
            out4[i] = in4[i] * scale;
        }
        uint remainderStart = numVec4 * 4;
        for (uint i = remainderStart + globalId; i < (uint)dim; i += totalThreads) {
            out[i] = in[i] * scale;
        }
    }
}

// Scales a float array by a constant (eager launch); out may alias in.
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; factor: multiplier.
// Launch: 1D, any grid size, 256 threads per threadgroup (scalar grid-stride: no alignment asked of the buffers).
kernel void scale_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint32_t& numElements [[buffer(2)]],
    constant float& factor [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint totalThreads [[threads_per_grid]]
) {
    for (uint i = id; i < numElements; i += totalThreads) {
        mg_scale_op(in, out, (int)numElements, factor, i);
    }
}

// Residual add with a scaled second operand: out[i] = inA[i] + inB[i] * scaleB; stride == 0 means one element per thread, otherwise a float4 strided loop plus scalar tail.
// inA, inB: [dim] f32 read; out: [dim] f32 write; dim: element count; scaleB: factor on inB; id: global thread index; stride: grid width or 0.
// Launch: 1D, any grid size, 256 threads per threadgroup.
inline void mg_add_residual_op(
    device const float* inA,
    device const float* inB,
    device float* out,
    int dim,
    float scaleB,
    uint id,
    uint stride = 0
) {
    if (stride == 0) {
        if (id < (uint)dim) {
            out[id] = inA[id] + inB[id] * scaleB;
        }
    } else {
        uint numVec4 = (uint)dim / 4;
        device const float4* inA4 = (device const float4*)inA;
        device const float4* inB4 = (device const float4*)inB;
        device float4* out4 = (device float4*)out;
        for (uint i = id; i < numVec4; i += stride) {
            out4[i] = inA4[i] + inB4[i] * scaleB;
        }
        uint remainderStart = numVec4 * 4;
        for (uint i = remainderStart + id; i < (uint)dim; i += stride) {
            out[i] = inA[i] + inB[i] * scaleB;
        }
    }
}

// Scaled add out = inA + inB * scaleB (eager launch); out may alias inA, which makes it the in-place accumulation dst += alpha * src.
// inA, inB: [dim] f32 read; out: [dim] f32 write; dim: element count; scaleB: factor on inB.
// Launch: 1D, any grid size, 256 threads per threadgroup (scalar grid-stride: no alignment asked of the buffers).
kernel void add_scaled_kernel(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& dim [[buffer(3)]],
    constant float& scaleB [[buffer(4)]],
    uint id [[thread_position_in_grid]],
    uint totalThreads [[threads_per_grid]]
) {
    for (uint i = id; i < dim; i += totalThreads) {
        mg_add_residual_op(inA, inB, out, (int)dim, scaleB, i);
    }
}

// Adds a per-column bias to a row-major matrix: out[r][c] = in[r][c] + bias[c].
// in: [numRows, numCols] f32 read; bias: [numCols] f32 read; out: [numRows, numCols] f32 write; numRows, numCols: shape; id: (row, col) thread index.
// Launch: 2D, x covers rows and y covers columns, 256 threads per threadgroup.
inline void mg_bias_add_op(
    device const float* in,
    device const float* bias,
    device float* out,
    int numRows,
    int numCols,
    uint2 id
) {
    uint r = id.x;
    uint c = id.y;
    if (r >= (uint)numRows || c >= (uint)numCols) return;
    uint idx = r * numCols + c;
    out[idx] = in[idx] + bias[c];
}

// Adds a per-column bias to a row-major matrix (eager launch).
// in: [numRows, numCols] f32 read; bias: [numCols] f32 read; out: [numRows, numCols] f32 write; numRows, numCols: shape.
// Launch: 2D, x = row, y = column, 256 threads per threadgroup.
kernel void bias_add_kernel(
    device const float* in [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& numRows [[buffer(3)]],
    constant int32_t& numCols [[buffer(4)]],
    uint2 id [[thread_position_in_grid]]
) {
    mg_bias_add_op(in, bias, out, (int)numRows, (int)numCols, id);
}

// Adds a per-channel bias to an NCHW tensor: out[i] = in[i] + bias[(i / spatial) % channels].
// in: [batch, channels, spatial] f32 read; bias: [channels] f32 read; out: same shape f32 write; batch, channels, spatial: shape; id: global thread index.
// Launch: 1D, at least batch*channels*spatial threads, 256 threads per threadgroup.
inline void mg_bias_add_nchw_op(
    device const float* in,
    device const float* bias,
    device float* out,
    int batch,
    int channels,
    int spatial,
    uint id
) {
    int total = batch * channels * spatial;
    if ((int)id < total) {
        int c = (id / spatial) % channels;
        out[id] = in[id] + bias[c];
    }
}

// Adds a per-channel bias to an NCHW tensor (eager launch).
// in: [batch, channels, spatial] f32 read; bias: [channels] f32 read; out: same shape f32 write; batch, channels, spatial: shape.
// Launch: 1D, at least batch*channels*spatial threads, 256 threads per threadgroup.
kernel void bias_add_nchw_kernel(
    device const float* in [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& batch [[buffer(3)]],
    constant int32_t& channels [[buffer(4)]],
    constant int32_t& spatial [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    mg_bias_add_nchw_op(in, bias, out, (int)batch, (int)channels, (int)spatial, id);
}

// Element-wise square root: out[i] = sqrt(in[i]).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
inline void mg_sqrt_op(
    device const float* in,
    device float* out,
    int numElements,
    uint id
) {
    if (id >= (uint)numElements) return;
    out[id] = sqrt(in[id]);
}

// Element-wise square root (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
kernel void sqrt_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& numElements [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    mg_sqrt_op(in, out, (int)numElements, id);
}

// Element-wise exponential: out[i] = exp(in[i]).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
inline void mg_exp_op(
    device const float* in,
    device float* out,
    int numElements,
    uint id
) {
    if (id >= (uint)numElements) return;
    out[id] = exp(in[id]);
}

// Element-wise exponential (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
kernel void exp_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& numElements [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    mg_exp_op(in, out, (int)numElements, id);
}

// Log with an additive floor, the log-mel step of the audio front ends: out[i] = log(in[i] + floorVal).
// in: [numElements] f32 read; out: [numElements] f32 write; floorVal: value added before the log; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
inline void mg_log_epsilon_op(
    device const float* in,
    device float* out,
    float floorVal,
    int numElements,
    uint id
) {
    if (id >= (uint)numElements) return;
    out[id] = log(in[id] + floorVal);
}

// Element-wise log(x + floorVal) (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; floorVal: value added before the log; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
kernel void log_epsilon_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant float& floorVal [[buffer(2)]],
    constant int32_t& numElements [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    mg_log_epsilon_op(in, out, floorVal, (int)numElements, id);
}

// Clamps each element: out[i] = clamp(in[i], minVal, maxVal).
// in: [numElements] f32 read; out: [numElements] f32 write; minVal, maxVal: bounds; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
inline void mg_clamp_op(
    device const float* in,
    device float* out,
    float minVal,
    float maxVal,
    int numElements,
    uint id
) {
    if (id >= (uint)numElements) return;
    float v = in[id];
    out[id] = clamp(v, minVal, maxVal);
}

// Clamps each element to [minVal, maxVal] (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; minVal, maxVal: bounds; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
kernel void clamp_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant float& minVal [[buffer(2)]],
    constant float& maxVal [[buffer(3)]],
    constant int32_t& numElements [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    mg_clamp_op(in, out, minVal, maxVal, (int)numElements, id);
}

// Scales each row of a matrix by its own factor: out[r][c] = in[r][c] * scale[r]; folds a per-channel LayerScale into the producing weight.
// in: [rows, cols] f32 read; scale: [rows] f32 read; out: [rows, cols] f32 write; rows, cols: shape; id: global thread index; stride: grid width.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
inline void mg_row_scale_op(
    device const float* in,
    device const float* scale,
    device float* out,
    int rows,
    int cols,
    uint id,
    uint stride
) {
    uint total = (uint)rows * (uint)cols;
    for (uint i = id; i < total; i += stride) {
        out[i] = in[i] * scale[i / (uint)cols];
    }
}

// Scales each row of a matrix by its own factor (eager launch).
// in: [rows, cols] f32 read; scale: [rows] f32 read; out: [rows, cols] f32 write; rows, cols: shape.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
kernel void row_scale_kernel(
    device const float* in [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& cols [[buffer(4)]],
    uint id [[thread_position_in_grid]],
    uint threadsPerGrid [[threads_per_grid]]
) {
    mg_row_scale_op(in, scale, out, (int)rows, (int)cols, id, threadsPerGrid);
}
