#ifndef TRAINING_TRANSFORM_HIP
#define TRAINING_TRANSFORM_HIP

#include "common.hip"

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

// Wave-per-segment Hadamard rotation (ROCm only): one 32-lane wave transforms one block of E * 32 columns, element i = 32 r + lane, so loads and stores are coalesced. Butterfly stages over the register index r run in registers, the five lane-bit stages are shuffles: no shared memory, no barriers.
// in, out, signs, width, block, mode, perm, bwd: as hadamard_train_kernel; total: number of segments (rows * width / block).
// Per-wave helper: segment = blockIdx.x * 8 + wave, 8 waves per 256-thread block.
template <int E>
__device__ __forceinline__ void mgt_hadamard_wave(const float* in, float* out, const float* signs, int width, int block, unsigned mode, unsigned perm,
                                                  int bwd, int total) {
    const int lane = threadIdx.x & 31;
    const int seg = (int)blockIdx.x * 8 + (int)(threadIdx.x >> 5);
    if (seg >= total) return;
    const int nb = width / block;
    const int row = seg / nb, b = seg % nb;
    const size_t rowBase = (size_t)row * width;
    float x[E];
#pragma unroll
    for (int r = 0; r < E; r++) {
        const int k = b * block + r * 32 + lane;
        float v;
        if (!bwd) {
            v = in[rowBase + mgt_perm_src(k, perm)];
            if (mode & 1u) v *= signs[k];
        } else {
            v = in[rowBase + k];
            if (mode & 2u) v *= signs[k];
        }
        x[r] = v;
    }
#pragma unroll
    for (int step = 1; step < E; step <<= 1) {
#pragma unroll
        for (int r = 0; r < E; r++) {
            if ((r & step) == 0) {
                const float a = x[r], c = x[r + step];
                x[r] = a + c;
                x[r + step] = a - c;
            }
        }
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int r = 0; r < E; r++) {
            const float p = __shfl_xor(x[r], mask);
            x[r] = hi ? p - x[r] : x[r] + p;
        }
    }
    const float scale = rsqrtf((float)block);
#pragma unroll
    for (int r = 0; r < E; r++) {
        const int k = b * block + r * 32 + lane;
        float v = x[r] * scale;
        if (!bwd) {
            if (mode & 2u) v *= signs[k];
            out[rowBase + k] = v;
        } else {
            if (mode & 1u) v *= signs[k];
            out[rowBase + mgt_perm_src(k, perm)] = v;
        }
    }
}

// Wave-per-segment Hadamard rotation (ROCm only), dispatching mgt_hadamard_wave on block / 32 (block in {32, 64, 128, 256, 512, 1024}); same semantics as hadamard_train_kernel.
// in: [rows, width] f32 read; out: [rows, width] f32 write; signs: [width] f32 read; width: row width, multiple of block; block: transform size, power of two in [32, 1024]; mode: bit 0 = sign before, bit 1 = sign after; perm: packed permutation, 0 = identity; bwd: nonzero for the backward; total: segment count.
// Launch: ceil(total / 8) blocks, 256 threads per block (8 segments per block).
extern "C" __global__ __launch_bounds__(256) void hadamard_train_wave_kernel(const float* in, float* out, const float* signs, int width, int block, unsigned mode,
                                                                      unsigned perm, int bwd, int total) {
    switch (block >> 5) {
    case 1: mgt_hadamard_wave<1>(in, out, signs, width, block, mode, perm, bwd, total); break;
    case 2: mgt_hadamard_wave<2>(in, out, signs, width, block, mode, perm, bwd, total); break;
    case 4: mgt_hadamard_wave<4>(in, out, signs, width, block, mode, perm, bwd, total); break;
    case 8: mgt_hadamard_wave<8>(in, out, signs, width, block, mode, perm, bwd, total); break;
    case 16: mgt_hadamard_wave<16>(in, out, signs, width, block, mode, perm, bwd, total); break;
    case 32: mgt_hadamard_wave<32>(in, out, signs, width, block, mode, perm, bwd, total); break;
    }
}

#endif // TRAINING_TRANSFORM_HIP
