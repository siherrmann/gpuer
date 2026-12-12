#include <metal_stdlib>
using namespace metal;

#define MG_SOFTCAP_EPS 1e-6f

// Soft-caps one value: capVal * tanh(x / capVal).
// x: input value; capVal: cap, must be > 0.
// Per-thread helper, no launch geometry.
inline float mg_softcap(float x, float capVal) {
    return capVal * tanh(x / max(capVal, MG_SOFTCAP_EPS));
}

// Soft-caps n floats with a grid-stride loop: out[i] = mg_softcap(in[i], capVal).
// in: [n] f32 read; out: [n] f32 write (may alias in); capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, totalThreads = grid width.
inline void mg_softcap_op(
    device const float* in,
    device float* out,
    float capVal,
    int n,
    uint id,
    uint totalThreads
) {
    for (uint i = id; i < (uint)n; i += totalThreads) {
        out[i] = mg_softcap(in[i], capVal);
    }
}

// Soft-caps n floats (eager launch).
// in: [n] f32 read; out: [n] f32 write; capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void softcap_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant float& capVal [[buffer(2)]],
    constant int32_t& n [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_softcap_op(in, out, capVal, (int)n, id, total);
}

// ICB twin of softcap_kernel. Metal binds scalars as constant& in the ICB too, so the signature is identical.
// in: [n] f32 read; out: [n] f32 write; capVal: cap > 0; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void softcap_icb_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant float& capVal [[buffer(2)]],
    constant int32_t& n [[buffer(3)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    mg_softcap_op(in, out, capVal, (int)n, id, total);
}

/* Naming table (documentation only; this file is not shipped)

kind               pattern                          example
scalar helper      mg_<op>                          mg_softcap
loop helper        mg_<op>_op                       mg_softcap_op
eager kernel       <op>_kernel                      softcap_kernel
ICB twin           <op>_icb_kernel                  softcap_icb_kernel
macro/constant     MG_<OP>_<NAME> (upper snake)     MG_SOFTCAP_EPS
file guard         <STEM>_HIP / <STEM>_CU           SOFTCAP_HIP
parameters         camelCase; pointers first (in, out), then scalars, then n, then thread ids
thread ids         id = global thread index, total = grid width
terminology        "threadgroup" in Metal prose, "block" in HIP/CUDA; one doc line says "threadgroup" and the
                   HIP/CUDA twin says "block" for the same sentence; SIMD width 32 is written explicitly (never warpSize)
scalar passing     Metal: constant T& for eager and ICB. HIP/CUDA eager: by value. HIP/CUDA ICB: const T* p<Name>, deref once.
address spaces     Metal device const T* / device T*. HIP/CUDA const T* / T*. Extern "C" on HIP/CUDA kernels.
*/
