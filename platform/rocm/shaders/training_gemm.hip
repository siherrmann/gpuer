#ifndef TRAINING_GEMM_HIP
#define TRAINING_GEMM_HIP

#include "common.hip"


// MGT_GEMM_WMMA selects the tensor-core multiply (16x16x16 bf16 WMMA); MGT_GEMM_PORTABLE (a build flag, not shipped) forces the register-tiled gemm2 multiply to test it on such targets.
#if (defined(__gfx1200__) || defined(__gfx1201__)) && !defined(MGT_GEMM_PORTABLE)
#define MGT_GEMM_WMMA 1
typedef short mgt_v8s __attribute__((ext_vector_type(8)));
typedef float mgt_v8f __attribute__((ext_vector_type(8)));
#endif

// Rounds a finite f32 to bf16 (round to nearest even) and returns the 16 bits.
// f: finite input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned short mgt_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u); // round to nearest even (inputs are finite)
    return (unsigned short)(u >> 16);
}

// Widens bf16 bits to f32.
// v: bf16 bits.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_bf16_to_float(unsigned short v) { return __uint_as_float(((unsigned int)v) << 16); }

// bf16 plane of v: plane 0 is the bf16 value, plane 1 the bf16 rounding of what plane 0 left over (v = hi + lo to ~16 bits).
// v: f32 input value; plane: 0 high part, nonzero low part.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned short mgt_plane(float v, int plane) {
    unsigned short hi = mgt_bf16(v);
    return plane == 0 ? hi : mgt_bf16(v - mgt_bf16_to_float(hi));
}

// The trainer's dense GEMM is the gemm2 family (training_gemm2): this file keeps the bf16 helpers and the matrix-unit detection it
// shares with the MoE, LoRA and attention kernels.

#endif // TRAINING_GEMM_HIP
