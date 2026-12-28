#ifndef COMMON_HIP
#define COMMON_HIP

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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

// The value of another lane of the same 16. CTRL is a DPP control of the ISA; the exchange is part of an ALU instruction, while __shfl_* goes
// through the LDS unit (ds_bpermute) and costs a memory round trip each time.
// v: per-lane value.
// Wave-level helper, called by every lane of the group.
#define MG_DPP_PAIRS 0xB1       // quad_perm [1,0,3,2]
#define MG_DPP_QUAD_HALVES 0x4E // quad_perm [2,3,0,1]
#define MG_DPP_MIRROR_8 0x141   // row_half_mirror
#define MG_DPP_MIRROR_16 0x140  // row_mirror
template <int CTRL>
__device__ __forceinline__ float mg_dpp(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), CTRL, 0xF, 0xF, true));
}

// The value of a lane of the other 16 of the same 32, 0 if they are idle (a block of 16 threads). Which lane is not specified, so the 16 must
// agree on the value.
// v: value, equal in every lane of a 16.
// Wave-level helper, called by every lane of the group.
__device__ __forceinline__ float mg_other_row(float v) {
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
    const unsigned x = (unsigned)__float_as_int(v);
    unsigned y = __builtin_amdgcn_permlanex16(x, x, 0u, 0u, false, true);
    __asm__ __volatile__("" : "+v"(y)); // else the compiler moves the exchange into a branch only some lanes take, and it reads idle ones
    return __int_as_float((int)y);
#else
    return __shfl_xor(v, 16, 32);
#endif
}

// Sum, maximum and minimum of v across a group of 32 lanes; every lane receives the result.
// v: per-lane value.
// Wave-level helpers, called by every lane of the group; a wave64 has two groups.
#define MG_REDUCE_32(NAME, OP) \
__device__ __forceinline__ float NAME(float v) { \
    v = OP(v, mg_dpp<MG_DPP_PAIRS>(v)); \
    v = OP(v, mg_dpp<MG_DPP_QUAD_HALVES>(v)); \
    v = OP(v, mg_dpp<MG_DPP_MIRROR_8>(v)); \
    v = OP(v, mg_dpp<MG_DPP_MIRROR_16>(v)); \
    return OP(v, mg_other_row(v)); \
}
#define MG_ADD(a, b) ((a) + (b))
MG_REDUCE_32(mg_sum32, MG_ADD)
MG_REDUCE_32(mg_max32, fmaxf)
MG_REDUCE_32(mg_min32, fminf)

// Sum of val across one wave (warpSize lanes); every lane receives the total.
// val: per-lane partial value.
// Wave-level helper, called by every lane of the wave; uses warpSize for wave32/wave64 portability.
__device__ __forceinline__ float mg_warp_reduce_sum(float val) {
    val = mg_sum32(val);
    return warpSize == 64 ? val + __shfl_xor(val, 32) : val;
}

// Maximum of val across one wave (warpSize lanes); every lane receives the maximum.
// val: per-lane value.
// Wave-level helper, called by every lane of the wave; uses warpSize for wave32/wave64 portability.
__device__ __forceinline__ float mg_warp_reduce_max(float val) {
    val = mg_max32(val);
    return warpSize == 64 ? fmaxf(val, __shfl_xor(val, 32)) : val;
}

// Sum of val across the whole block; every thread receives the total. Safe to call back to back (the shared slot is read into a register and re-synced).
// val: per-thread partial value.
// Block-level helper, called by every thread of the block; blockDim.x a multiple of the wave width and at most 1024.
__device__ __forceinline__ float mg_block_reduce_sum(float val) {
    __shared__ float shared[64];
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    val = mg_warp_reduce_sum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + warpSize - 1) / warpSize) ? shared[lane] : 0.0f;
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
    __shared__ float shared[64];
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    val = mg_warp_reduce_max(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + warpSize - 1) / warpSize) ? shared[lane] : -1e30f;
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

#endif // COMMON_HIP
