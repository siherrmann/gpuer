#ifndef ACTIVATION_HIP
#define ACTIVATION_HIP

#include "common.hip"

// SiLU of one value: x / (1 + exp(-x)).
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_silu(float x) {
    return x / (1.0f + expf(-x));
}

// Gated tanh-GELU of one value pair: up * gelu_tanh(gate), saturated outside [-10, 10].
// gate: gate value; up: up-projection value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_geglu(float gate, float up) {
    float x = gate;
    if (x > 10.0f) return up * x;
    if (x < -10.0f) return 0.0f;
    float y = 0.7978845608f * (x + 0.044715f * x * x * x);
    return up * (0.5f * x * (1.0f + tanhf(fminf(fmaxf(y, -10.0f), 10.0f))));
}

// Gated SiLU of one value pair: up * silu(gate).
// gate: gate value; up: up-projection value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_swiglu(float gate, float up) {
    return up * (gate / (1.0f + expf(-gate)));
}

struct MgOpGeluErf   { __device__ __forceinline__ float operator()(float x) const { return mg_gelu_erf(x); } };
struct MgOpGeluTanh  { __device__ __forceinline__ float operator()(float x) const { return mg_gelu_tanh(x); } };
struct MgOpSilu      { __device__ __forceinline__ float operator()(float x) const { return mg_silu(x); } };
struct MgOpSigmoid   { __device__ __forceinline__ float operator()(float x) const { return 1.0f / (1.0f + expf(-x)); } };
struct MgOpQuickGelu { __device__ __forceinline__ float operator()(float x) const { return x / (1.0f + expf(-1.702f * x)); } };
struct MgOpRelu      { __device__ __forceinline__ float operator()(float x) const { return x < 0.0f ? 0.0f : x; } };

struct MgOpGeglu  { __device__ __forceinline__ float operator()(float g, float u) const { return mg_geglu(g, u); } };
struct MgOpSwiglu { __device__ __forceinline__ float operator()(float g, float u) const { return mg_swiglu(g, u); } };

// Applies Op to n floats; threads walk groups of 4 elements, then the tail. Scalar accesses keep unaligned offsets safe.
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count.
// Launch: 1D, any grid size, 256 threads per block; id = global thread index, totalThreads = grid width.
template <typename Op>
__device__ __forceinline__ void mg_map_vec4_stride_op(
    const float* in, float* out, int n, unsigned int id, unsigned int totalThreads
) {
    Op op;
    unsigned int numVec4 = (unsigned int)n / 4;
    for (unsigned int i = id; i < numVec4; i += totalThreads) {
        unsigned int b = i * 4;
        float x0 = in[b + 0], x1 = in[b + 1], x2 = in[b + 2], x3 = in[b + 3];
        out[b + 0] = op(x0);
        out[b + 1] = op(x1);
        out[b + 2] = op(x2);
        out[b + 3] = op(x3);
    }
    unsigned int remainderStart = numVec4 * 4;
    for (unsigned int i = remainderStart + id; i < (unsigned int)n; i += totalThreads) {
        out[i] = op(in[i]);
    }
}

// Applies a binary Op to n float pairs; same traversal as mg_map_vec4_stride_op.
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block; id = global thread index, totalThreads = grid width.
template <typename Op>
__device__ __forceinline__ void mg_map2_vec4_stride_op(
    const float* gate, const float* up, float* out, int n, unsigned int id, unsigned int totalThreads
) {
    Op op;
    unsigned int numVec4 = (unsigned int)n / 4;
    for (unsigned int i = id; i < numVec4; i += totalThreads) {
        unsigned int b = i * 4;
        float g0 = gate[b + 0], g1 = gate[b + 1], g2 = gate[b + 2], g3 = gate[b + 3];
        float u0 = up[b + 0], u1 = up[b + 1], u2 = up[b + 2], u3 = up[b + 3];
        out[b + 0] = op(g0, u0);
        out[b + 1] = op(g1, u1);
        out[b + 2] = op(g2, u2);
        out[b + 3] = op(g3, u3);
    }
    unsigned int remainderStart = numVec4 * 4;
    for (unsigned int i = remainderStart + id; i < (unsigned int)n; i += totalThreads) {
        out[i] = op(gate[i], up[i]);
    }
}

// Applies Op with one thread per 4 consecutive elements (thread id -> elements 4id..4id+3).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, at least ceil(n/4) threads, 256 threads per block; id = global thread index.
template <typename Op>
__device__ __forceinline__ void mg_map_vec4_once_op(
    const float* in, float* out, int n, unsigned int id
) {
    Op op;
    unsigned int idx = id * 4;
    if (idx + 3 < (unsigned int)n) {
        float x0 = in[idx + 0], x1 = in[idx + 1], x2 = in[idx + 2], x3 = in[idx + 3];
        out[idx + 0] = op(x0);
        out[idx + 1] = op(x1);
        out[idx + 2] = op(x2);
        out[idx + 3] = op(x3);
    } else {
        for (unsigned int i = idx; i < (unsigned int)n; i++) {
            out[i] = op(in[i]);
        }
    }
}

// Applies Op to n floats with a scalar grid-stride loop (silu, sigmoid).
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count.
// Launch: 1D, any grid size, 256 threads per block; id = global thread index, totalThreads = grid width.
template <typename Op>
__device__ __forceinline__ void mg_map_scalar_stride_op(
    const float* in, float* out, int n, unsigned int id, unsigned int totalThreads
) {
    Op op;
    for (unsigned int i = id; i < (unsigned int)n; i += totalThreads) {
        out[i] = op(in[i]);
    }
}

// Row softmax: out = softmax(in * scale) for row rowIdx, with block-wide reductions.
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; rows, cols: shape; scale: pre-multiplier; rowIdx: row; tId: thread in block; blockDimX: threads per block.
// Launch: 1D, one block per row (rows blocks), block size any multiple of 32.
__device__ __forceinline__ void mg_softmax_op(
    const float* in,
    float* out,
    int rows,
    int cols,
    float scale,
    int rowIdx,
    int tId,
    int blockDimX
) {
    if (rowIdx >= rows) return;
    size_t offset = (size_t)rowIdx * (size_t)cols;

    float maxVal = -1e30f;
    for (int c = tId; c < cols; c += blockDimX) {
        float val = in[offset + c] * scale;
        if (val > maxVal) maxVal = val;
    }
    maxVal = mg_block_reduce_max(maxVal);

    float sum = 0.0f;
    for (int c = tId; c < cols; c += blockDimX) {
        float val = expf(in[offset + c] * scale - maxVal);
        out[offset + c] = val;
        sum += val;
    }
    sum = mg_block_reduce_sum(sum);

    float invSum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int c = tId; c < cols; c += blockDimX) {
        out[offset + c] *= invSum;
    }
}

// Causal row softmax: key c is visible to row rowIdx only when c <= rowOffset + rowIdx; masked entries are written as 0.
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; rows, cols: shape; scale: pre-multiplier; rowOffset: absolute position of row 0; rowIdx: row; tId: thread in block; blockDimX: threads per block.
// Launch: 1D, one block per row (rows blocks), block size any multiple of 32.
__device__ __forceinline__ void mg_softmax_causal_op(
    const float* in,
    float* out,
    int rows,
    int cols,
    float scale,
    int rowOffset,
    int rowIdx,
    int tId,
    int blockDimX
) {
    if (rowIdx >= rows) return;
    size_t offset = (size_t)rowIdx * (size_t)cols;
    int last = rowOffset + rowIdx;

    float maxVal = -1e30f;
    for (int c = tId; c < cols; c += blockDimX) {
        if (c > last) continue;
        float val = in[offset + c] * scale;
        if (val > maxVal) maxVal = val;
    }
    maxVal = mg_block_reduce_max(maxVal);

    float sum = 0.0f;
    for (int c = tId; c < cols; c += blockDimX) {
        if (c > last) {
            out[offset + c] = 0.0f;
            continue;
        }
        float val = expf(in[offset + c] * scale - maxVal);
        out[offset + c] = val;
        sum += val;
    }
    sum = mg_block_reduce_sum(sum);

    float invSum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (int c = tId; c < cols; c += blockDimX) {
        if (c > last) continue;
        out[offset + c] *= invSum;
    }
}

// ELU over n floats with a grid-stride loop: x for x > 0, alpha * (exp(x) - 1) otherwise.
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count; alpha: negative-side scale.
// Launch: 1D, any grid size, 256 threads per block; id = global thread index, totalThreads = grid width.
__device__ __forceinline__ void mg_elu_op(
    const float* in,
    float* out,
    int n,
    float alpha,
    unsigned int id,
    unsigned int totalThreads
) {
    for (unsigned int i = id; i < (unsigned int)n; i += totalThreads) {
        float x = in[i];
        out[i] = x > 0.0f ? x : alpha * (expf(x) - 1.0f);
    }
}

// Soft-caps n floats with a grid-stride loop: out[i] = mg_softcap(in[i], capVal).
// in: [n] f32 read; out: [n] f32 write (may alias in); capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per block; id = global thread index, totalThreads = grid width.
__device__ __forceinline__ void mg_softcap_op(
    const float* in,
    float* out,
    float capVal,
    int n,
    unsigned int id,
    unsigned int totalThreads
) {
    for (unsigned int i = id; i < (unsigned int)n; i += totalThreads) {
        out[i] = mg_softcap(in[i], capVal);
    }
}

// Row softmax (eager launch).
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; rows, cols: shape; scale: pre-multiplier.
// Launch: 1D, rows blocks, any multiple of 32 threads per block.
extern "C" __global__ void softmax_kernel(
    const float* in,
    float* out,
    int rows,
    int cols,
    float scale
) {
    mg_softmax_op(in, out, rows, cols, scale, blockIdx.x, threadIdx.x, blockDim.x);
}

// ICB twin of softmax_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; pRows, pCols: shape; pScale: pre-multiplier.
// Launch: 1D, rows blocks, any multiple of 32 threads per block.
extern "C" __global__ void softmax_icb_kernel(
    const float* in,
    float* out,
    const int* pRows,
    const int* pCols,
    const float* pScale
) {
    mg_softmax_op(in, out, *pRows, *pCols, *pScale, blockIdx.x, threadIdx.x, blockDim.x);
}

// Causal row softmax (eager launch).
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; rows, cols: shape; scale: pre-multiplier; rowOffset: absolute position of row 0.
// Launch: 1D, rows blocks, any multiple of 32 threads per block.
extern "C" __global__ void softmax_causal_kernel(
    const float* in,
    float* out,
    int rows,
    int cols,
    float scale,
    int rowOffset
) {
    mg_softmax_causal_op(in, out, rows, cols, scale, rowOffset, blockIdx.x, threadIdx.x, blockDim.x);
}

// ICB twin of softmax_causal_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [rows, cols] f32 read; out: [rows, cols] f32 write; pRows, pCols: shape; pScale: pre-multiplier; pRowOffset: absolute position of row 0.
// Launch: 1D, rows blocks, any multiple of 32 threads per block.
extern "C" __global__ void softmax_causal_icb_kernel(
    const float* in,
    float* out,
    const int* pRows,
    const int* pCols,
    const float* pScale,
    const int* pRowOffset
) {
    mg_softmax_causal_op(in, out, *pRows, *pCols, *pScale, *pRowOffset, blockIdx.x, threadIdx.x, blockDim.x);
}

// SwiGLU over n floats (eager launch): out = up * silu(gate).
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void swiglu_kernel(
    const float* gate,
    const float* up,
    float* out,
    unsigned int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map2_vec4_stride_op<MgOpSwiglu>(gate, up, out, (int)n, id, gridDim.x * blockDim.x);
}

// ICB twin of swiglu_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void swiglu_icb_kernel(
    const float* gate,
    const float* up,
    float* out,
    const unsigned int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map2_vec4_stride_op<MgOpSwiglu>(gate, up, out, (int)*pN, id, gridDim.x * blockDim.x);
}

// GeGLU over n floats (eager launch): out = up * gelu_tanh(gate).
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void geglu_kernel(
    const float* gate,
    const float* up,
    float* out,
    unsigned int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map2_vec4_stride_op<MgOpGeglu>(gate, up, out, (int)n, id, gridDim.x * blockDim.x);
}

// ICB twin of geglu_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// gate: [n] f32 read; up: [n] f32 read; out: [n] f32 write; pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void geglu_icb_kernel(
    const float* gate,
    const float* up,
    float* out,
    const unsigned int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map2_vec4_stride_op<MgOpGeglu>(gate, up, out, (int)*pN, id, gridDim.x * blockDim.x);
}

// Exact (erf) GELU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void gelu_kernel(
    const float* in,
    float* out,
    int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_vec4_stride_op<MgOpGeluErf>(in, out, n, id, gridDim.x * blockDim.x);
}

// ICB twin of gelu_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [n] f32 read; out: [n] f32 write; pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void gelu_icb_kernel(
    const float* in,
    float* out,
    const int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_vec4_stride_op<MgOpGeluErf>(in, out, *pN, id, gridDim.x * blockDim.x);
}

// Tanh-approximation GELU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void gelu_tanh_kernel(
    const float* in,
    float* out,
    int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_vec4_stride_op<MgOpGeluTanh>(in, out, n, id, gridDim.x * blockDim.x);
}

// Quick GELU (x * sigmoid(1.702 x)) over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, ceil(n/4) threads (one thread per 4 elements), 256 threads per block.
extern "C" __global__ void quick_gelu_kernel(
    const float* in,
    float* out,
    int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_vec4_once_op<MgOpQuickGelu>(in, out, n, id);
}

// ICB twin of quick_gelu_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [n] f32 read; out: [n] f32 write; pN: element count.
// Launch: 1D, ceil(n/4) threads (one thread per 4 elements), 256 threads per block.
extern "C" __global__ void quick_gelu_icb_kernel(
    const float* in,
    float* out,
    const int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_vec4_once_op<MgOpQuickGelu>(in, out, *pN, id);
}

// ReLU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, ceil(n/4) threads (one thread per 4 elements), 256 threads per block.
extern "C" __global__ void relu_kernel(
    const float* in,
    float* out,
    int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_vec4_once_op<MgOpRelu>(in, out, n, id);
}

// SiLU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void silu_kernel(
    const float* in,
    float* out,
    unsigned int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_scalar_stride_op<MgOpSilu>(in, out, (int)n, id, gridDim.x * blockDim.x);
}

// ICB twin of silu_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [n] f32 read; out: [n] f32 write; pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void silu_icb_kernel(
    const float* in,
    float* out,
    const unsigned int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_scalar_stride_op<MgOpSilu>(in, out, (int)*pN, id, gridDim.x * blockDim.x);
}

// Sigmoid over n floats (eager launch). The stride is the real grid width because callers run it in place.
// in: [n] f32 read; out: [n] f32 write (may alias in); n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void sigmoid_kernel(
    const float* in,
    float* out,
    int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_scalar_stride_op<MgOpSigmoid>(in, out, n, id, gridDim.x * blockDim.x);
}

// ICB twin of sigmoid_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [n] f32 read; out: [n] f32 write (may alias in); pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void sigmoid_icb_kernel(
    const float* in,
    float* out,
    const int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_map_scalar_stride_op<MgOpSigmoid>(in, out, *pN, id, gridDim.x * blockDim.x);
}

// ELU over n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; n: element count; alpha: negative-side scale.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void elu_kernel(
    const float* in,
    float* out,
    int n,
    float alpha
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_elu_op(in, out, n, alpha, id, gridDim.x * blockDim.x);
}

// Soft-caps n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void softcap_kernel(
    const float* in,
    float* out,
    float capVal,
    int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_softcap_op(in, out, capVal, n, id, gridDim.x * blockDim.x);
}

// ICB twin of softcap_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [n] f32 read; out: [n] f32 write; pCapVal: cap > 0; pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void softcap_icb_kernel(
    const float* in,
    float* out,
    const float* pCapVal,
    const int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_softcap_op(in, out, *pCapVal, *pN, id, gridDim.x * blockDim.x);
}

#endif // ACTIVATION_HIP
