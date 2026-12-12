#ifndef TRAINING_OPTIM_HIP
#define TRAINING_OPTIM_HIP

#include "common.hip"
#include "training_norm.hip"

// Per-block partial sums of squares for the gradient norm: partial[b] = sum of x[i]^2 over elements [b*1024, (b+1)*1024) in fixed order; the host adds the partials in float64.
// x: [n] f32 read; partial: [ceil(n / 1024)] f32 write; n: element count.
// Launch: ceil(n / 1024) blocks, 256 threads per block; blockIdx.x = partial index.
extern "C" __global__ void sumsq_partial_kernel(const float* x, float* partial, int n) {
    size_t base = (size_t)blockIdx.x * 1024;
    float s = 0.0f;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        size_t j = base + i;
        if (j < (size_t)n) s += x[j] * x[j];
    }
    s = mgt_block_sum(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// Decoupled-weight-decay Adam step: w -= lr * (mhat / (sqrt(vhat) + eps) + wd * w), moments kept in fp32.
// w: [n] f32 read-modify-write; g: [n] f32 read (gradient); m, v: [n] f32 read-modify-write (first and second moment); n: element count; lr: learning rate; beta1, beta2: moment decays; eps: epsilon; wd: weight decay; bc1, bc2: bias corrections 1 - beta^step.
// Launch: 1D, any grid size, 256 threads per block; grid-stride loop.
extern "C" __global__ void adamw_step_kernel(float* w, const float* g, float* m, float* v, int n, float lr, float beta1,
                                             float beta2, float eps, float wd, float bc1, float bc2) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (size_t)n; i += (size_t)gridDim.x * blockDim.x) {
        float gi = g[i];
        float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float upd = (mi / bc1) / (sqrtf(vi / bc2) + eps);
        w[i] -= lr * (upd + wd * w[i]);
    }
}

#endif // TRAINING_OPTIM_HIP
