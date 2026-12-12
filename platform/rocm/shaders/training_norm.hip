#ifndef TRAINING_NORM_HIP
#define TRAINING_NORM_HIP

#include "common.hip"
#include "training_elementwise.hip"

// Sum of v over the block; every thread receives the total. Fixed reduction order (bit-reproducible); safe to call repeatedly.
// v: per-thread partial value.
// Block helper (all threads of the block must call it), no launch geometry of its own.
__device__ __forceinline__ float mgt_block_sum(float v) {
    __shared__ float part[32];
    __shared__ float total;
    int lane = threadIdx.x % warpSize;
    int wave = threadIdx.x / warpSize;
    v = mg_warp_reduce_sum(v);
    __syncthreads(); // part[] may still be read by a previous call
    if (lane == 0) part[wave] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        int nwaves = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 0; i < nwaves; i++) s += part[i];
        total = s;
    }
    __syncthreads();
    return total;
}

// Maximum of v over the block; every thread receives it.
// v: per-thread partial value.
// Block helper (all threads of the block must call it), no launch geometry of its own.
__device__ __forceinline__ float mgt_block_max(float v) {
    __shared__ float part[32];
    __shared__ float result;
    int lane = threadIdx.x % warpSize;
    int wave = threadIdx.x / warpSize;
    v = mg_warp_reduce_max(v);
    __syncthreads();
    if (lane == 0) part[wave] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = part[0];
        int nwaves = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 1; i < nwaves; i++) m = fmaxf(m, part[i]);
        result = m;
    }
    __syncthreads();
    return result;
}

// RMSNorm of one group of dim elements: y = x * rsqrt(mean(x^2) + eps) * (w + offset); w may be null (unscaled norm).
// x: [groups, dim] f32 read; w: [dim] f32 read (unused when hasW == 0); y: [groups, dim] f32 write; inv: [groups] f32 write, saved rsqrt for the backward; dim: group length; eps: epsilon; offset: added to w (Gemma uses 1); hasW: nonzero if w is valid.
// Launch: one block per group (blockIdx.x = group), 256 threads per block.
__device__ __forceinline__ void mgt_rmsnorm_fwd(const float* x, const float* w, float* y, float* inv,
                                                 int dim, float eps, float offset, int hasW) {
    size_t base = (size_t)blockIdx.x * dim;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = x[base + j];
        ss += v * v;
    }
    ss = mgt_block_sum(ss);
    float r = rsqrtf(ss / (float)dim + eps);
    if (threadIdx.x == 0) inv[blockIdx.x] = r;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float sc = hasW ? (w[j] + offset) : 1.0f;
        y[base + j] = x[base + j] * r * sc;
    }
}

// RMSNorm forward (eager launch), see mgt_rmsnorm_fwd.
// x: [groups, dim] f32 read; w: [dim] f32 read; y: [groups, dim] f32 write; inv: [groups] f32 write; dim: group length; eps: epsilon; offset: added to w; hasW: nonzero if w is valid.
// Launch: groups blocks, 256 threads per block.
extern "C" __global__ void rmsnorm_fwd_kernel(const float* x, const float* w, float* y, float* inv,
                                              int dim, float eps, float offset, int hasW) {
    mgt_rmsnorm_fwd(x, w, y, inv, dim, eps, offset, hasW);
}

// RMSNorm backward w.r.t. x: dx = r*g - r^3/N * x * sum(g*x), with g = dy * (w + offset) and r = inv.
// x: [groups, dim] f32 read; w: [dim] f32 read; inv: [groups] f32 read (from the forward); dy: [groups, dim] f32 read; dx: [groups, dim] f32 write; dim: group length; offset: added to w; hasW: nonzero if w is valid.
// Launch: groups blocks, 256 threads per block.
extern "C" __global__ void rmsnorm_bwd_kernel(const float* x, const float* w, const float* inv, const float* dy,
                                              float* dx, int dim, float offset, int hasW) {
    size_t base = (size_t)blockIdx.x * dim;
    float r = inv[blockIdx.x];
    float s = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float sc = hasW ? (w[j] + offset) : 1.0f;
        s += dy[base + j] * sc * x[base + j];
    }
    s = mgt_block_sum(s);
    float coef = s * r * r * r / (float)dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float sc = hasW ? (w[j] + offset) : 1.0f;
        dx[base + j] = dy[base + j] * sc * r - coef * x[base + j];
    }
}

// RMSNorm weight gradient: dw[j] += sum_g dy[g,j] * x[g,j] * inv[g] (accumulates into dw).
// x: [groups, dim] f32 read; inv: [groups] f32 read; dy: [groups, dim] f32 read; dw: [dim] f32 read-modify-write; groups: group count; dim: group length.
// Launch: ceil(dim / 256) blocks, 256 threads per block; one thread per column j, spare threads split a column's rows (mgt_colsplit).
extern "C" __global__ void rmsnorm_dw_kernel(const float* x, const float* inv, const float* dy, float* dw,
                                             int groups, int dim) {
    __shared__ float part[256];
    const MgtColSplit cs = mgt_colsplit(groups, dim, blockIdx.x, threadIdx.x, blockDim.x);
    const int j = cs.j;
    float s = 0.0f;
    if (cs.active) {
#pragma unroll 8
        for (int g = cs.lo; g < cs.hi; g++) s += dy[(size_t)g * dim + j] * x[(size_t)g * dim + j] * inv[g];
    }
    mgt_colsplit_add(cs, s, part, threadIdx.x, dim, blockIdx.x, blockDim.x, dw);
}

// L2 normalisation forward: y = x * rsqrt(sum(x^2) + eps).
// x: [groups, dim] f32 read; y: [groups, dim] f32 write; inv: [groups] f32 write, saved scale for the backward; dim: group length; eps: epsilon.
// Launch: groups blocks, 256 threads per block.
extern "C" __global__ void l2norm_fwd_kernel(const float* x, float* y, float* inv, int dim, float eps) {
    size_t base = (size_t)blockIdx.x * dim;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = x[base + j];
        ss += v * v;
    }
    ss = mgt_block_sum(ss);
    float r = rsqrtf(ss + eps);
    if (threadIdx.x == 0) inv[blockIdx.x] = r;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) y[base + j] = x[base + j] * r;
}

// L2 normalisation backward: dx = r * (dy - xhat * sum(dy * xhat)), with xhat = x * r.
// x: [groups, dim] f32 read; inv: [groups] f32 read; dy: [groups, dim] f32 read; dx: [groups, dim] f32 write; dim: group length.
// Launch: groups blocks, 256 threads per block.
extern "C" __global__ void l2norm_bwd_kernel(const float* x, const float* inv, const float* dy, float* dx, int dim) {
    size_t base = (size_t)blockIdx.x * dim;
    float r = inv[blockIdx.x];
    float s = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) s += dy[base + j] * x[base + j] * r;
    s = mgt_block_sum(s);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) dx[base + j] = r * (dy[base + j] - x[base + j] * r * s);
}

// Gated RMSNorm forward: y = rmsnorm(o) * w * silu(z) per group; w is shared by every group.
// o: [groups, dim] f32 read; z: [groups, dim] f32 read (gate); w: [dim] f32 read; y: [groups, dim] f32 write; inv: [groups] f32 write; dim: group length; eps: epsilon.
// Launch: groups blocks, 256 threads per block.
extern "C" __global__ void gated_rmsnorm_fwd_kernel(const float* o, const float* z, const float* w, float* y,
                                                    float* inv, int dim, float eps) {
    size_t base = (size_t)blockIdx.x * dim;
    float ss = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = o[base + j];
        ss += v * v;
    }
    ss = mgt_block_sum(ss);
    float r = rsqrtf(ss / (float)dim + eps);
    if (threadIdx.x == 0) inv[blockIdx.x] = r;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float zz = z[base + j];
        float sz = zz / (1.0f + expf(-zz));
        y[base + j] = o[base + j] * r * w[j] * sz;
    }
}

// Gated RMSNorm backward w.r.t. o and z.
// o: [groups, dim] f32 read; z: [groups, dim] f32 read; w: [dim] f32 read; inv: [groups] f32 read; dy: [groups, dim] f32 read; dO: [groups, dim] f32 write; dz: [groups, dim] f32 write; dim: group length.
// Launch: groups blocks, 256 threads per block.
extern "C" __global__ void gated_rmsnorm_bwd_kernel(const float* o, const float* z, const float* w, const float* inv,
                                                    const float* dy, float* dO, float* dz, int dim) {
    size_t base = (size_t)blockIdx.x * dim;
    float r = inv[blockIdx.x];
    float s = 0.0f; // sum(du * u), du = dy * w * silu(z), u = o * r
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float zz = z[base + j];
        float sg = 1.0f / (1.0f + expf(-zz));
        float sz = zz * sg;
        s += dy[base + j] * w[j] * sz * (o[base + j] * r);
    }
    s = mgt_block_sum(s);
    float mean = s / (float)dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float zz = z[base + j];
        float sg = 1.0f / (1.0f + expf(-zz));
        float sz = zz * sg;
        float dsz = sg * (1.0f + zz * (1.0f - sg)); // silu'
        float u = o[base + j] * r;
        dz[base + j] = dy[base + j] * u * w[j] * dsz;
        float du = dy[base + j] * w[j] * sz;
        dO[base + j] = r * (du - u * mean);
    }
}

// Gated RMSNorm weight gradient: dw[j] += sum_g dy[g,j] * (o[g,j] * inv[g]) * silu(z[g,j]) (accumulates into dw).
// o: [groups, dim] f32 read; z: [groups, dim] f32 read; inv: [groups] f32 read; dy: [groups, dim] f32 read; dw: [dim] f32 read-modify-write; groups: group count; dim: group length.
// Launch: ceil(dim / 256) blocks, 256 threads per block; one thread per column j, spare threads split a column's rows (mgt_colsplit).
extern "C" __global__ void gated_rmsnorm_dw_kernel(const float* o, const float* z, const float* inv, const float* dy,
                                                   float* dw, int groups, int dim) {
    __shared__ float part[256];
    const MgtColSplit cs = mgt_colsplit(groups, dim, blockIdx.x, threadIdx.x, blockDim.x);
    const int j = cs.j;
    float s = 0.0f;
    if (cs.active) {
        for (int g = cs.lo; g < cs.hi; g++) {
            size_t i = (size_t)g * dim + j;
            float zz = z[i];
            s += dy[i] * (o[i] * inv[g]) * (zz / (1.0f + expf(-zz)));
        }
    }
    mgt_colsplit_add(cs, s, part, threadIdx.x, dim, blockIdx.x, blockDim.x, dw);
}

#endif // TRAINING_NORM_HIP
