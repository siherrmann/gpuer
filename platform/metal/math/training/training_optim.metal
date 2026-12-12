#include <metal_stdlib>
using namespace metal;

// Optimizer kernels of the trainer: gradient norm, and the AdamW update, so a LoRA adapter never leaves
// the device between steps. Port of platform/rocm/shaders/training_optim.hip.
// partial[b] = sum of x[i]^2 over the elements block b covers (one threadgroup per 1024 elements, fixed
// order). The host adds the partials of every parameter in float64.
kernel void sumsq_partial_kernel(CF x [[buffer(0)]], DF partial [[buffer(1)]], KI n [[buffer(2)]], MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * 1024;
    float s = 0.0f;
    for (uint i = threadIdx.x; i < 1024; i += blockDim.x) {
        ulong j = base + i;
        if (j < (ulong)n) s += x[j] * x[j];
    }
    s = MGT_BLOCK_SUM(s);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
}

// decoupled-weight-decay Adam:  w -= lr * (mhat / (sqrt(vhat) + eps) + wd * w)
// Reference: trainer/optim/adamw.go (host keeps moments in float64); this kernel keeps m/v in fp32 — the
// parity test bounds the difference after many steps.
kernel void adamw_step_kernel(DF w [[buffer(0)]], CF g [[buffer(1)]], DF m [[buffer(2)]], DF v [[buffer(3)]], KI n [[buffer(4)]],
                              KF lr [[buffer(5)]], KF beta1 [[buffer(6)]], KF beta2 [[buffer(7)]], KF eps [[buffer(8)]],
                              KF wd [[buffer(9)]], KF bc1 [[buffer(10)]], KF bc2 [[buffer(11)]], MGT_IDS) {
    for (ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x; i < (ulong)n; i += (ulong)gridDim.x * blockDim.x) {
        float gi = g[i];
        float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float upd = (mi / bc1) / (precise::sqrt(vi / bc2) + eps);
        w[i] -= lr * (upd + wd * w[i]);
    }
}
