#ifndef TRAINING_TRANSFORM_CU
#define TRAINING_TRANSFORM_CU

#include "common.cu"

// Source column of output column k under the packed delta-net value-head permutation; perm 0 is the identity. perm packs hd | nk << 12 | rep << 22 (grouped value heads).
// k: column index; perm: packed permutation, 0 = identity.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mgt_perm_src(int k, unsigned perm) {
    int hd = (int)(perm & 0xFFFu), nk = (int)((perm >> 12) & 0x3FFu), rep = (int)((perm >> 22) & 0x3FFu);
    if (perm == 0 || hd <= 0 || nk <= 0 || rep <= 1) return k;
    int r2 = k / hd;
    return k % hd + hd * (r2 / rep + nk * (r2 % rep));
}

// Normalised Walsh-Hadamard rotation of block-sized column groups (Hadamard-folded checkpoints) and its exact transpose; H is symmetric and orthogonal, so the backward is the transposed forward.
// Forward (bwd == 0): v = in[row, perm(k)]; if mode & 1: v *= s[k]; v = H v / sqrt(block); if mode & 2: v *= s[k]; out[row, k] = v. Backward (bwd != 0): g = in[row, k]; if mode & 2: g *= s[k]; g = H g / sqrt(block); if mode & 1: g *= s[k]; out[row, perm(k)] = g.
// in: [rows, width] f32 read; out: [rows, width] f32 write (in == out only valid when perm == 0); signs: [width] f32 read; width: row width, multiple of block; block: transform size, power of two <= 1024; mode: bit 0 = sign before, bit 1 = sign after; perm: packed permutation, 0 = identity; bwd: nonzero for the backward.
// Launch: rows * (width / block) blocks (blockIdx.x = row * (width / block) + segment), 256 threads per block.
extern "C" __global__ void hadamard_train_kernel(const float* in, float* out, const float* signs, int width, int block,
                                                 unsigned mode, unsigned perm, int bwd) {
    __shared__ float sh[1024];
    int nb = width / block;
    int row = blockIdx.x / nb, b = blockIdx.x % nb;
    size_t rowBase = (size_t)row * width;
    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        int k = b * block + i;
        float v;
        if (!bwd) {
            v = in[rowBase + mgt_perm_src(k, perm)];
            if (mode & 1u) v *= signs[k];
        } else {
            v = in[rowBase + k];
            if (mode & 2u) v *= signs[k];
        }
        sh[i] = v;
    }
    __syncthreads();
    for (int step = 1; step < block; step <<= 1) {
        for (int t = threadIdx.x; t < block / 2; t += blockDim.x) {
            int i = (t / step) * (step << 1) + (t % step);
            float a = sh[i], c = sh[i + step];
            sh[i] = a + c;
            sh[i + step] = a - c;
        }
        __syncthreads();
    }
    float scale = rsqrtf((float)block);
    for (int i = threadIdx.x; i < block; i += blockDim.x) {
        int k = b * block + i;
        float v = sh[i] * scale;
        if (!bwd) {
            if (mode & 2u) v *= signs[k];
            out[rowBase + k] = v;
        } else {
            if (mode & 1u) v *= signs[k];
            out[rowBase + mgt_perm_src(k, perm)] = v;
        }
    }
}

#endif // TRAINING_TRANSFORM_CU
