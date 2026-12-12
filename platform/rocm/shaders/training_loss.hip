#ifndef TRAINING_LOSS_HIP
#define TRAINING_LOSS_HIP

#include "common.hip"
#include "training_norm.hip"

// Fused LM-head loss: optional softcap, log-softmax cross-entropy against a target id and the gradient w.r.t. the raw (pre-softcap) logits in one pass per row. The logits buffer is OVERWRITTEN with the gradient unless seed == 0 (forward only, logits left unchanged).
// z = cap > 0 ? cap * tanh(x / cap) : x; loss = w * (logsumexp(z) - z[target]); dx_j = w * seed * (softmax(z)_j - [j == target]) * (cap > 0 ? 1 - (z_j/cap)^2 : 1). Argmax ties resolve to the lowest index; the host sums loss_rows / correct_rows.
// logits: [n, V] f32 read-modify-write; tgt: [n] f32 target id per row; w: [n] f32 row weight; loss_rows: [n] f32 write, weighted loss; correct_rows: [n] f32 write, w if the argmax equals the target else 0; V: vocabulary size; cap: softcap (<= 0 off); seed: gradient scale, 0 = forward only.
// Launch: n blocks (one per active row), 1024 threads per block at most (shared arrays hold 1024); strided over V.
extern "C" __global__ void ce_rows_kernel(float* logits, const float* tgt, const float* w, float* loss_rows,
                                          float* correct_rows, int V, float cap, float seed) {
    size_t base = (size_t)blockIdx.x * V;
    int target = (int)tgt[blockIdx.x];
    float wi = w[blockIdx.x];
    __shared__ float sm[1024];
    __shared__ float ss[1024];
    __shared__ int si[1024];

    // pass 1 (the only pass of a forward-only call): per thread the running max, its index and the sum of exp(z - max) (online
    // softmax), combined over the block. Ties of the argmax resolve to the lowest index.
    float best = -INFINITY, sum = 0.0f;
    int bestIdx = 0;
    for (int j = threadIdx.x; j < V; j += blockDim.x) {
        float x = logits[base + j];
        float z = cap > 0.0f ? cap * tanhf(x / cap) : x;
        if (z > best) {
            sum = sum * expf(best - z) + 1.0f;
            best = z;
            bestIdx = j;
        } else {
            sum += expf(z - best);
        }
    }
    sm[threadIdx.x] = best;
    ss[threadIdx.x] = sum;
    si[threadIdx.x] = bestIdx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float m1 = sm[threadIdx.x], m2 = sm[threadIdx.x + s];
            float s1 = ss[threadIdx.x], s2 = ss[threadIdx.x + s];
            int i1 = si[threadIdx.x], i2 = si[threadIdx.x + s];
            float m = fmaxf(m1, m2);
            float ns = 0.0f;
            if (m != -INFINITY) ns = s1 * expf(m1 - m) + s2 * expf(m2 - m);
            if (m2 > m1 || (m2 == m1 && i2 < i1)) i1 = i2;
            sm[threadIdx.x] = m;
            ss[threadIdx.x] = ns;
            si[threadIdx.x] = i1;
        }
        __syncthreads();
    }
    float mx = sm[0];
    int arg = si[0];
    float lse = mx + logf(ss[0]);

    float xt = logits[base + target];
    float zt = cap > 0.0f ? cap * tanhf(xt / cap) : xt;
    if (threadIdx.x == 0) {
        loss_rows[blockIdx.x] = wi * (lse - zt);
        correct_rows[blockIdx.x] = (arg == target) ? wi : 0.0f;
    }
    if (seed == 0.0f) return; // forward only: the logits are left as they are
    __syncthreads(); // every thread has read logits[target] before pass 2 overwrites it

    // pass 2: gradient into the logits buffer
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

#endif // TRAINING_LOSS_HIP
