#ifndef COMMON_CU
#define COMMON_CU

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>

#define M_PI_F 3.14159265358979323846f

// Decodes a raw IEEE-754 binary16 bit pattern (GGUF block scales) to f32 with the native half conversion.
// bits: binary16 bit pattern.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_half_to_float(unsigned short bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

// Abramowitz-Stegun polynomial approximation of erf(x), max abs error about 1.5e-7.
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_erf_approx(float x) {
    float p = 0.3275911f;
    float a1 = 0.254829592f;
    float a2 = -0.284496736f;
    float a3 = 1.421413741f;
    float a4 = -1.453152027f;
    float a5 = 1.061405429f;

    float absX = fabsf(x);
    float t = 1.0f / (1.0f + p * absX);
    float y = 1.0f - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * expf(-absX * absX);
    return x >= 0.0f ? y : -y;
}

// Exact (erf) GELU of one value: 0.5 x (1 + erf(x / sqrt(2))).
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_gelu_erf(float x) {
    return 0.5f * x * (1.0f + mg_erf_approx(x * 0.70710678118f));
}

// Tanh-approximation GELU of one value; the tanh argument is clamped to [-10, 10] and |x| > 10 is passed through or zeroed.
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_gelu_tanh(float x) {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    float y = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(fminf(fmaxf(y, -10.0f), 10.0f)));
}

// Soft-caps one value: capVal * tanh(x / capVal); capVal <= 0 returns x unchanged.
// x: input value; capVal: cap.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_softcap(float x, float capVal) {
    if (capVal <= 0.0f) return x;
    return capVal * tanhf(x / capVal);
}

// Sum of val across one wave (warpSize lanes) via shuffle-down; lane 0 receives the total.
// val: per-lane partial value.
// Wave-level helper, called by every lane of the wave; uses warpSize for wave32/wave64 portability.
__device__ __forceinline__ float mg_warp_reduce_sum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Maximum of val across one wave (warpSize lanes) via shuffle-down; lane 0 receives the maximum.
// val: per-lane value.
// Wave-level helper, called by every lane of the wave; uses warpSize for wave32/wave64 portability.
__device__ __forceinline__ float mg_warp_reduce_max(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        float tmp = __shfl_down_sync(0xffffffff, val, offset);
        if (tmp > val) val = tmp;
    }
    return val;
}

// Sum of val across one wave (warpSize lanes) via shuffle-xor; every lane receives the total.
// val: per-lane partial value.
// Wave-level helper, called by every lane of the wave; uses warpSize for wave32/wave64 portability.
__device__ __forceinline__ float mg_warp_reduce_sum_all(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

// Maximum of val across one wave (warpSize lanes) via shuffle-xor; every lane receives the maximum.
// val: per-lane value.
// Wave-level helper, called by every lane of the wave; uses warpSize for wave32/wave64 portability.
__device__ __forceinline__ float mg_warp_reduce_max_all(float val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    }
    return val;
}

// Sum of val across the whole block; every thread receives the total. Safe to call back to back (the shared slot is read into a register and re-synced).
// val: per-thread partial value.
// Block-level helper, called by every thread of the block; blockDim.x a multiple of the wave width and at most 1024.
__device__ __forceinline__ float mg_block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = mg_warp_reduce_sum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + 31) / 32) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = mg_warp_reduce_sum(val);
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    float result = shared[0];
    __syncthreads();
    return result;
}

// Maximum of val across the whole block; every thread receives the maximum. Safe to call back to back.
// val: per-thread value.
// Block-level helper, called by every thread of the block; blockDim.x a multiple of the wave width and at most 1024.
__device__ __forceinline__ float mg_block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = mg_warp_reduce_max(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + 31) / 32) ? shared[lane] : -1e30f;
    if (wid == 0) {
        val = mg_warp_reduce_max(val);
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    float result = shared[0];
    __syncthreads();
    return result;
}

#endif // COMMON_CU
