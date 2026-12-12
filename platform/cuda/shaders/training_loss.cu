#ifndef TRAINING_LOSS_CU
#define TRAINING_LOSS_CU

#include "common.cu"
#include "training_norm.cu"

// Fused LM-head loss: optional softcap, log-softmax cross-entropy against a target id and the gradient w.r.t. the raw (pre-softcap) logits in one pass per row. The logits buffer is OVERWRITTEN with the gradient (CUDA has no forward-only skip: seed == 0 writes zeros).
// z = cap > 0 ? cap * tanh(x / cap) : x; loss = w * (logsumexp(z) - z[target]); dx_j = w * seed * (softmax(z)_j - [j == target]) * (cap > 0 ? 1 - (z_j/cap)^2 : 1). Argmax ties resolve to the lowest index; the host sums loss_rows / correct_rows.
// logits: [n, V] f32 read-modify-write; tgt: [n] f32 target id per row; w: [n] f32 row weight; loss_rows: [n] f32 write, weighted loss; correct_rows: [n] f32 write, w if the argmax equals the target else 0; V: vocabulary size; cap: softcap (<= 0 off); seed: gradient scale.
// Launch: n blocks (one per active row), 1024 threads per block at most (shared arrays hold 1024); strided over V.
extern "C" __global__ void ce_rows_kernel(float* logits, const float* tgt, const float* w, float* loss_rows,
                                          float* correct_rows, int V, float cap, float seed) {
    size_t base = (size_t)blockIdx.x * V;
    int target = (int)tgt[blockIdx.x];
    float wi = w[blockIdx.x];
    __shared__ float argv[1024];
    __shared__ int argi[1024];

    // pass 1: max and argmax of z
    float best = -INFINITY;
    int bestIdx = 0;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float x = logits[base + j];
        float z = cap > 0.0f ? cap * tanhf(x / cap) : x;
        if (z > best) { best = z; bestIdx = j; }
    }
    argv[threadIdx.x] = best;
    argi[threadIdx.x] = bestIdx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = argv[threadIdx.x + s];
            int oi = argi[threadIdx.x + s];
            if (ov > argv[threadIdx.x] || (ov == argv[threadIdx.x] && oi < argi[threadIdx.x])) {
                argv[threadIdx.x] = ov;
                argi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    float mx = argv[0];
    int arg = argi[0];
    __syncthreads();

    // pass 2: sum of exp(z - max)
    float sum = 0.0f;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float x = logits[base + j];
        float z = cap > 0.0f ? cap * tanhf(x / cap) : x;
        sum += expf(z - mx);
    }
    sum = mgt_block_sum(sum);
    float lse = mx + logf(sum);

    float xt = logits[base + target];
    float zt = cap > 0.0f ? cap * tanhf(xt / cap) : xt;
    if (threadIdx.x == 0) {
        loss_rows[blockIdx.x] = wi * (lse - zt);
        correct_rows[blockIdx.x] = (arg == target) ? wi : 0.0f;
    }
    __syncthreads(); // every thread has read logits[target] before pass 3 overwrites it

    // pass 3: gradient into the logits buffer
    float ws = wi * seed;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float x = logits[base + j];
        float z = cap > 0.0f ? cap * tanhf(x / cap) : x;
        float p = expf(z - lse);
        if (j == target) p -= 1.0f;
        float g = ws * p;
        if (cap > 0.0f) {
            float r = z / cap;
            g *= 1.0f - r * r;
        }
        logits[base + j] = g;
    }
}

#endif // TRAINING_LOSS_CU
