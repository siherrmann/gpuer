#include <metal_stdlib>
using namespace metal;

// y = x * rsqrt(mean(x^2) + eps) * (w + offset); w may be a dummy buffer when hasW == 0.
// Normalisation kernels of this file (port of platform/rocm/shaders/training_norm.hip) all use one
// threadgroup per group of `dim` contiguous elements (a row, or one head when dim == headDim),
// strided over the threadgroup; reductions use a fixed order (reproducible run to run).
// Reference: trainer/ops/norm.go, trainer/ops/delta.go; PyTorch autograd in trainer/ops/torch_test.go.
kernel void rmsnorm_fwd_kernel(CF x [[buffer(0)]], CF w [[buffer(1)]], DF y [[buffer(2)]], DF inv [[buffer(3)]],
                               KI dim [[buffer(4)]], KF eps [[buffer(5)]], KF offset [[buffer(6)]], KI hasW [[buffer(7)]],
                               MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * dim;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = x[base + j];
        ss += v * v;
    }
    ss = MGT_BLOCK_SUM(ss);
    float r = precise::rsqrt(ss / (float)dim + eps);
    if (threadIdx.x == 0) inv[blockIdx.x] = r;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float sc = hasW ? (w[j] + offset) : 1.0f;
        y[base + j] = x[base + j] * r * sc;
    }
}

// dx = r*g - r^3/N * x * sum(g*x),  g = dy * (w + offset)
kernel void rmsnorm_bwd_kernel(CF x [[buffer(0)]], CF w [[buffer(1)]], CF inv [[buffer(2)]], CF dy [[buffer(3)]],
                               DF dx [[buffer(4)]], KI dim [[buffer(5)]], KF offset [[buffer(6)]], KI hasW [[buffer(7)]],
                               MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * dim;
    float r = inv[blockIdx.x];
    float s = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float sc = hasW ? (w[j] + offset) : 1.0f;
        s += dy[base + j] * sc * x[base + j];
    }
    s = MGT_BLOCK_SUM(s);
    float coef = s * r * r * r / (float)dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float sc = hasW ? (w[j] + offset) : 1.0f;
        dx[base + j] = dy[base + j] * sc * r - coef * x[base + j];
    }
}

// dw[j] += sum_g dy[g,j] * x[g,j] * inv[g]   (parameter gradient, ACCUMULATES)
kernel void rmsnorm_dw_kernel(CF x [[buffer(0)]], CF inv [[buffer(1)]], CF dy [[buffer(2)]], DF dw [[buffer(3)]],
                              KI groups [[buffer(4)]], KI dim [[buffer(5)]], MGT_IDS) {
    threadgroup float part[256];
    const MgtColSplit cs = mgt_colsplit(groups, dim, blockIdx.x, threadIdx.x, blockDim.x);
    const int j = cs.j;
    float s = 0.0f;
    if (cs.active)
        _Pragma("clang loop unroll_count(8)") for (int g = cs.lo; g < cs.hi; g++) s += dy[(ulong)g * dim + j] * x[(ulong)g * dim + j] * inv[g];
    mgt_colsplit_add(cs, s, part, threadIdx.x, dim, blockIdx.x, blockDim.x, dw);
}

// y = x * rsqrt(sum(x^2) + eps)
kernel void l2norm_fwd_kernel(CF x [[buffer(0)]], DF y [[buffer(1)]], DF inv [[buffer(2)]], KI dim [[buffer(3)]],
                              KF eps [[buffer(4)]], MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * dim;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = x[base + j];
        ss += v * v;
    }
    ss = MGT_BLOCK_SUM(ss);
    float r = precise::rsqrt(ss + eps);
    if (threadIdx.x == 0) inv[blockIdx.x] = r;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) y[base + j] = x[base + j] * r;
}

// dx = r * (dy - xhat * sum(dy * xhat)),  xhat = x * r
kernel void l2norm_bwd_kernel(CF x [[buffer(0)]], CF inv [[buffer(1)]], CF dy [[buffer(2)]], DF dx [[buffer(3)]],
                              KI dim [[buffer(4)]], MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * dim;
    float r = inv[blockIdx.x];
    float s = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) s += dy[base + j] * x[base + j] * r;
    s = MGT_BLOCK_SUM(s);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) dx[base + j] = r * (dy[base + j] - x[base + j] * r * s);
}

// y = rmsnorm(o) * w * silu(z), per group of dim; w shared by every group.
kernel void gated_rmsnorm_fwd_kernel(CF o [[buffer(0)]], CF z [[buffer(1)]], CF w [[buffer(2)]], DF y [[buffer(3)]],
                                     DF inv [[buffer(4)]], KI dim [[buffer(5)]], KF eps [[buffer(6)]], MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * dim;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = o[base + j];
        ss += v * v;
    }
    ss = MGT_BLOCK_SUM(ss);
    float r = precise::rsqrt(ss / (float)dim + eps);
    if (threadIdx.x == 0) inv[blockIdx.x] = r;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float zz = z[base + j];
        float sz = zz / (1.0f + precise::exp(-zz));
        y[base + j] = o[base + j] * r * w[j] * sz;
    }
}

// Gated RMSNorm backward w.r.t. o and z.
// o: [groups, dim] f32 read; z: [groups, dim] f32 read; w: [dim] f32 read; inv: [groups] f32 read; dy: [groups, dim] f32 read; dO: [groups, dim] f32 write; dz: [groups, dim] f32 write; dim: group length.
// Launch: groups threadgroups, 256 threads per threadgroup.
kernel void gated_rmsnorm_bwd_kernel(CF o [[buffer(0)]], CF z [[buffer(1)]], CF w [[buffer(2)]], CF inv [[buffer(3)]],
                                     CF dy [[buffer(4)]], DF dO [[buffer(5)]], DF dz [[buffer(6)]], KI dim [[buffer(7)]],
                                     MGT_IDS) {
    MGT_PART
    ulong base = (ulong)blockIdx.x * dim;
    float r = inv[blockIdx.x];
    float s = 0.0f; // sum(du * u), du = dy * w * silu(z), u = o * r
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float zz = z[base + j];
        float sg = 1.0f / (1.0f + precise::exp(-zz));
        float sz = zz * sg;
        s += dy[base + j] * w[j] * sz * (o[base + j] * r);
    }
    s = MGT_BLOCK_SUM(s);
    float mean = s / (float)dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float zz = z[base + j];
        float sg = 1.0f / (1.0f + precise::exp(-zz));
        float sz = zz * sg;
        float dsz = sg * (1.0f + zz * (1.0f - sg)); // silu'
        float u = o[base + j] * r;
        dz[base + j] = dy[base + j] * u * w[j] * dsz;
        float du = dy[base + j] * w[j] * sz;
        dO[base + j] = r * (du - u * mean);
    }
}

// dw[j] += sum_g dy[g,j] * (o[g,j]*inv[g]) * silu(z[g,j])   (ACCUMULATES)
kernel void gated_rmsnorm_dw_kernel(CF o [[buffer(0)]], CF z [[buffer(1)]], CF inv [[buffer(2)]], CF dy [[buffer(3)]],
                                    DF dw [[buffer(4)]], KI groups [[buffer(5)]], KI dim [[buffer(6)]], MGT_IDS) {
    threadgroup float part[256];
    const MgtColSplit cs = mgt_colsplit(groups, dim, blockIdx.x, threadIdx.x, blockDim.x);
    const int j = cs.j;
    float s = 0.0f;
    if (cs.active)
        for (int g = cs.lo; g < cs.hi; g++) {
            ulong i = (ulong)g * dim + j;
            float zz = z[i];
            s += dy[i] * (o[i] * inv[g]) * (zz / (1.0f + precise::exp(-zz)));
        }
    mgt_colsplit_add(cs, s, part, threadIdx.x, dim, blockIdx.x, blockDim.x, dw);
}
