#ifndef HYPERCONN_HIP
#define HYPERCONN_HIP

#include "common.hip"

// Threads of the row-reducing hyper-connection kernels.
#define MG_HC_TG 256

// Mixes the residual streams of one element into a block input: out = (1/streams) * sum_s sigmoid(mixLogit[s]) * normed[s].
// normed, mixLogit: [rows, streams, dim] f32 read; out: [rows, dim] f32 write; rows, streams, dim: shape; id: global thread index (row * dim + element); totalThreads: grid width.
// Launch: 1D, any grid size, 256 threads per block.
__device__ __forceinline__ void mg_hc_mix_op(
    const float* normed,
    const float* mixLogit,
    float* out,
    unsigned int rows,
    unsigned int streams,
    unsigned int dim,
    unsigned int id,
    unsigned int totalThreads
) {
    for (unsigned int i = id; i < rows * dim; i += totalThreads) {
        unsigned int r = i / dim, c = i % dim;
        float sum = 0.0f;
        for (unsigned int s = 0; s < streams; s++) {
            size_t j = ((size_t)r * streams + s) * dim + c;
            sum += normed[j] / (1.0f + expf(-mixLogit[j]));
        }
        out[i] = sum / (float)streams;
    }
}

// Mixes the residual streams into a block input (eager launch), see mg_hc_mix_op.
// normed, mixLogit: [rows, streams, dim] f32 read; out: [rows, dim] f32 write; rows, streams, dim: shape.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void hc_mix_kernel(
    const float* normed,
    const float* mixLogit,
    float* out,
    unsigned int rows,
    unsigned int streams,
    unsigned int dim
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_hc_mix_op(normed, mixLogit, out, rows, streams, dim, id, gridDim.x * blockDim.x);
}

// ICB twin of hc_mix_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// normed, mixLogit: [rows, streams, dim] f32 read; out: [rows, dim] f32 write; pRows, pStreams, pDim: shape.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void hc_mix_icb_kernel(
    const float* normed,
    const float* mixLogit,
    float* out,
    const unsigned int* pRows,
    const unsigned int* pStreams,
    const unsigned int* pDim
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_hc_mix_op(normed, mixLogit, out, *pRows, *pStreams, *pDim, id, gridDim.x * blockDim.x);
}

// Adds a row to every stream, each stream gated by its own logit: acc[r, s, c] += y[r, c] * scale * sigmoid(logit[r, s]).
// y: [rows, dim] f32 read; logit: [rows, streams] f32 read; acc: [rows, streams, dim] f32 read/write; rows, streams, dim: shape; scale: gate scale; id: global thread index; totalThreads: grid width.
// Launch: 1D, any grid size, 256 threads per block.
__device__ __forceinline__ void mg_sigmoid_gated_add_op(
    const float* y,
    const float* logit,
    float* acc,
    unsigned int rows,
    unsigned int streams,
    unsigned int dim,
    float scale,
    unsigned int id,
    unsigned int totalThreads
) {
    for (unsigned int i = id; i < rows * streams * dim; i += totalThreads) {
        unsigned int c = i % dim;
        unsigned int rs = i / dim;
        unsigned int r = rs / streams;
        float g = scale * (1.0f / (1.0f + expf(-logit[rs])));
        acc[i] = acc[i] + y[(size_t)r * dim + c] * g;
    }
}

// Adds a row to every stream gated by a per-stream sigmoid (eager launch), see mg_sigmoid_gated_add_op.
// y: [rows, dim] f32 read; logit: [rows, streams] f32 read; acc: [rows, streams, dim] f32 read/write; rows, streams, dim: shape; scale: gate scale.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void sigmoid_gated_add_kernel(
    const float* y,
    const float* logit,
    float* acc,
    unsigned int rows,
    unsigned int streams,
    unsigned int dim,
    float scale
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_sigmoid_gated_add_op(y, logit, acc, rows, streams, dim, scale, id, gridDim.x * blockDim.x);
}

// ICB twin of sigmoid_gated_add_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// y: [rows, dim] f32 read; logit: [rows, streams] f32 read; acc: [rows, streams, dim] f32 read/write; pRows, pStreams, pDim: shape; pScale: gate scale.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void sigmoid_gated_add_icb_kernel(
    const float* y,
    const float* logit,
    float* acc,
    const unsigned int* pRows,
    const unsigned int* pStreams,
    const unsigned int* pDim,
    const float* pScale
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_sigmoid_gated_add_op(y, logit, acc, *pRows, *pStreams, *pDim, *pScale, id, gridDim.x * blockDim.x);
}

// Gates the n-gram value of one (row, stream) by how well its key matches the stream: d = key . query / sqrt(dim), g = sign(d) * sqrt(max(|d|, 1e-6)), out[r, s, c] = sigmoid(g) * value[r, c].
// key, query: [rows, streams, dim] f32 read (normalised); value: [rows, dim] f32 read; out: [rows, streams, dim] f32 write; streams, dim: shape.
// Launch: one block of MG_HC_TG threads per (row, stream); blockIdx.x = row * streams + stream.
__device__ __forceinline__ void mg_ple_ngram_gate_op(
    const float* key,
    const float* query,
    const float* value,
    float* out,
    unsigned int streams,
    unsigned int dim
) {
    __shared__ float red[MG_HC_TG];
    unsigned int rs = blockIdx.x, tid = threadIdx.x;
    const float* k = key + (size_t)rs * dim;
    const float* q = query + (size_t)rs * dim;
    float part = 0.0f;
    for (unsigned int c = tid; c < dim; c += MG_HC_TG) part += k[c] * q[c];
    red[tid] = part;
    __syncthreads();
    for (unsigned int w = MG_HC_TG / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] += red[tid + w];
        __syncthreads();
    }
    float d = red[0] / sqrtf((float)dim);
    float g = sqrtf(fmaxf(fabsf(d), 1e-6f)) * (d > 0.0f ? 1.0f : (d < 0.0f ? -1.0f : 0.0f));
    float gate = 1.0f / (1.0f + expf(-g));
    const float* v = value + (size_t)(rs / streams) * dim;
    float* o = out + (size_t)rs * dim;
    for (unsigned int c = tid; c < dim; c += MG_HC_TG) o[c] = gate * v[c];
}

// Gates the n-gram value per stream (eager launch), see mg_ple_ngram_gate_op.
// key, query: [rows, streams, dim] f32 read; value: [rows, dim] f32 read; out: [rows, streams, dim] f32 write; streams, dim: shape.
// Launch: 1D, one block of MG_HC_TG (256) threads per (row, stream): rows*streams blocks.
extern "C" __global__ void ple_ngram_gate_kernel(
    const float* key,
    const float* query,
    const float* value,
    float* out,
    unsigned int streams,
    unsigned int dim
) {
    mg_ple_ngram_gate_op(key, query, value, out, streams, dim);
}

// ICB twin of ple_ngram_gate_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// key, query: [rows, streams, dim] f32 read; value: [rows, dim] f32 read; out: [rows, streams, dim] f32 write; pStreams, pDim: shape.
// Launch: 1D, one block of MG_HC_TG (256) threads per (row, stream).
extern "C" __global__ void ple_ngram_gate_icb_kernel(
    const float* key,
    const float* query,
    const float* value,
    float* out,
    const unsigned int* pStreams,
    const unsigned int* pDim
) {
    mg_ple_ngram_gate_op(key, query, value, out, *pStreams, *pDim);
}

#endif // HYPERCONN_HIP
