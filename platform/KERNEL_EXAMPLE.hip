#ifndef SOFTCAP_HIP
#define SOFTCAP_HIP

#include "common.hip"

#define MG_SOFTCAP_EPS 1e-6f

// Soft-caps one value: capVal * tanh(x / capVal).
// x: input value; capVal: cap, must be > 0.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_softcap(float x, float capVal) {
    return capVal * tanhf(x / fmaxf(capVal, MG_SOFTCAP_EPS));
}

// Soft-caps n floats with a grid-stride loop: out[i] = mg_softcap(in[i], capVal).
// in: [n] f32 read; out: [n] f32 write (may alias in); capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per block; id = global thread index, totalThreads = grid width.
__device__ __forceinline__ void mg_softcap_op(
    const float* in,
    float* out,
    float capVal,
    int n,
    unsigned int id,
    unsigned int totalThreads
) {
    for (unsigned int i = id; i < (unsigned int)n; i += totalThreads) {
        out[i] = mg_softcap(in[i], capVal);
    }
}

// Soft-caps n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void softcap_kernel(
    const float* in,
    float* out,
    float capVal,
    int n
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_softcap_op(in, out, capVal, n, id, gridDim.x * blockDim.x);
}

// ICB twin of softcap_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [n] f32 read; out: [n] f32 write; pCapVal: cap > 0; pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void softcap_icb_kernel(
    const float* in,
    float* out,
    const float* pCapVal,
    const int* pN
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_softcap_op(in, out, *pCapVal, *pN, id, gridDim.x * blockDim.x);
}

#endif // SOFTCAP_HIP
