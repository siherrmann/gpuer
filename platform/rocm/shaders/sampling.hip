#ifndef SAMPLING_HIP
#define SAMPLING_HIP

#include "nn.hip"

// Gathers n named vocabulary entries per row: out[b*n + j] = logits[b*vocabSize + indices[b*n + j]], -inf for negative or out-of-range ids.
// logits: [batchTokens, vocabSize] f32 read; indices: [batchTokens, n] i32 read; out: [batchTokens, n] f32 write; n: entries per row; vocabSize: row width; batchTokens: row count; id: global thread index.
// Launch: 1D, one thread per output element, grid covers batchTokens * n.
__device__ __forceinline__ void mg_gather_logits_op(
    const float* logits,
    const int* indices,
    float* out,
    int n,
    int vocabSize,
    int batchTokens,
    int id
) {
    int total = batchTokens * n;
    if (n <= 0 || total <= 0 || id >= total) return;

    int b = id / n;
    int token = indices[id];

    if (token < 0 || token >= vocabSize || b >= batchTokens) {
        out[id] = -INFINITY;
        return;
    }
    out[id] = logits[(long long)b * (long long)vocabSize + (long long)token];
}

// Gathers n named vocabulary entries per row (eager launch).
// logits: [batchTokens, vocabSize] f32 read; indices: [batchTokens, n] i32 read; out: [batchTokens, n] f32 write; n: entries per row; vocabSize: row width; batchTokens: row count.
// Launch: 1D, one thread per output element, grid covers batchTokens * n, 256 threads per block.
extern "C" __global__ void gather_logits_kernel(
    const float* logits,
    const int* indices,
    float* out,
    int n,
    int vocabSize,
    int batchTokens
) {
    mg_gather_logits_op(logits, indices, out, n, vocabSize, batchTokens,
                     blockIdx.x * blockDim.x + threadIdx.x);
}

#endif // SAMPLING_HIP
