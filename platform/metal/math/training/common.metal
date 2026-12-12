#include <metal_stdlib>
using namespace metal;

// Trainer kernel prelude (gpuer/trainer): compiled lazily into its own library on first dispatch
// (math.go, trainingLibrary) so it can never affect the inference kernels. training_*.metal files
// are concatenated after this one in name order. They port platform/rocm/shaders/training_*.hip,
// keeping structure/names; dialect differences: buffers bind first ([[buffer(0..n-1)]]), scalars
// (constant T&) after, as MathEngine.DispatchKernel binds them; thread identity is the MGT_IDS
// parameters named like the HIP/CUDA built-ins; a grid is counted in threadgroups; Metal has no
// fp64 (the RoPE angle uses a compensated fp32 product instead); math uses precise:: variants.
// UNVERIFIED on Apple hardware; acceptance: trainer/gpu TestDevOps*, TestDeviceGraphMatchesHost.

#define MGT_IDS                                                                                                        \
    uint3 threadIdx [[thread_position_in_threadgroup]], uint3 blockIdx [[threadgroup_position_in_grid]],               \
        uint3 blockDim [[threads_per_threadgroup]], uint3 gridDim [[threadgroups_per_grid]],                           \
        uint simdLane [[thread_index_in_simdgroup]], uint simdId [[simdgroup_index_in_threadgroup]],                   \
        uint simdSize [[threads_per_simdgroup]]

#define CF device const float*
#define DF device float*
#define KI constant int&
#define KU constant uint&
#define KF constant float&

#define MGT_GRID_STRIDE(i, n) \
    for (ulong i = (ulong)blockIdx.x * blockDim.x + threadIdx.x; i < (ulong)(n); i += (ulong)gridDim.x * blockDim.x)

#define MGT_BARRIER() threadgroup_barrier(mem_flags::mem_threadgroup)

// Scratch for MGT_BLOCK_SUM / MGT_BLOCK_MAX: declare once at the top of a kernel that reduces.
#define MGT_PART threadgroup float mgt_part[32];

// Sum of v over the threadgroup; every thread receives the total. Fixed reduction order (bit-reproducible); safe to call repeatedly.
// v: per-thread partial value; part: 32-float threadgroup scratch (MGT_PART); tid: thread in threadgroup (unused); bdim: threads per threadgroup; lane: simd lane; sg: simdgroup index; ssz: simdgroup width.
// Threadgroup helper (all threads of the threadgroup must call it), no launch geometry of its own.
inline float mgt_block_sum(float v, threadgroup float* part, uint tid, uint bdim, uint lane, uint sg, uint ssz) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup); // part[] may still be read by a previous call
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
    uint nw = (bdim + ssz - 1) / ssz;
    for (uint i = 0; i < nw; i++) s += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// Maximum of v over the threadgroup; every thread receives it.
// v: per-thread partial value; part: 32-float threadgroup scratch (MGT_PART); tid: thread in threadgroup (unused); bdim: threads per threadgroup; lane: simd lane; sg: simdgroup index; ssz: simdgroup width.
// Threadgroup helper (all threads of the threadgroup must call it), no launch geometry of its own.
inline float mgt_block_max(float v, threadgroup float* part, uint tid, uint bdim, uint lane, uint sg, uint ssz) {
    v = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = part[0];
    uint nw = (bdim + ssz - 1) / ssz;
    for (uint i = 1; i < nw; i++) m = max(m, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

// Column sums (weight and bias gradients, out[j] += sum over rows): the launch gives one thread per column, ceil(cols / 256) threadgroups
// of 256. When a threadgroup has fewer columns than threads (a head-sized norm weight: one threadgroup, half of it idle) the spare
// threads take a contiguous slice of a column's rows, and the partial sums are added in slice order (fixed, reproducible).
// j: column; lo, hi: the rows [lo, hi) of this thread; slice, split: its slice and the slice count; active: thread has a column.
struct MgtColSplit {
    int j, lo, hi, slice, split;
    bool active;
};

// Column split of thread tid of threadgroup bx (blockDim bdim) over a [rows, cols] matrix.
// Per-thread helper of the threadgroup's column sum, no launch geometry of its own.
inline MgtColSplit mgt_colsplit(int rows, int cols, uint bx, uint tid, uint bdim) {
    const int c0 = (int)(bx * bdim), ncols = max(1, min((int)bdim, cols - c0));
    MgtColSplit cs;
    cs.split = (int)bdim / ncols;
    cs.j = c0 + (int)tid % ncols;
    cs.slice = (int)tid / ncols;
    cs.active = cs.slice < cs.split && cs.j < cols;
    const int per = (rows + cs.split - 1) / cs.split;
    cs.lo = min(rows, cs.slice * per);
    cs.hi = min(rows, cs.lo + per);
    return cs;
}

// Adds the partial sums s of the threads sharing a column into out[j], slice 0 first. part: blockDim floats of threadgroup memory.
// Threadgroup helper (all threads of the threadgroup must call it), no launch geometry of its own.
inline void mgt_colsplit_add(MgtColSplit cs, float s, threadgroup float* part, uint tid, int cols, uint bx, uint bdim, device float* out) {
    part[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!cs.active || cs.slice != 0) return;
    const int ncols = max(1, min((int)bdim, cols - (int)(bx * bdim)));
    float t = part[tid];
    for (int k = 1; k < cs.split; k++) t += part[k * ncols + (int)tid];
    out[cs.j] += t;
}

#define MGT_BLOCK_SUM(v) mgt_block_sum((v), mgt_part, threadIdx.x, blockDim.x, simdLane, simdId, simdSize)
#define MGT_BLOCK_MAX(v) mgt_block_max((v), mgt_part, threadIdx.x, blockDim.x, simdLane, simdId, simdSize)

// Error function mgt_erf(x) by Abramowitz-Stegun 7.1.26 (|error| < 1.5e-7); Metal has no erf.
// x: input value.
// Per-thread helper, no launch geometry.
inline float mgt_erf(float x) {
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t *
                         precise::exp(-a * a);
    return x < 0.0f ? -y : y;
}

// Rounds a finite f32 to bf16 (round to nearest even) and returns the 16 bits.
// f: finite input value.
// Per-thread helper, no launch geometry.
inline ushort mgt_bf16(float f) {
    uint u = as_type<uint>(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (ushort)(u >> 16);
}

// Widens bf16 bits to f32.
// v: bf16 bits.
// Per-thread helper, no launch geometry.
inline float mgt_bf16_to_float(ushort v) { return as_type<float>(((uint)v) << 16); }

// bf16 plane of v: plane 0 is the bf16 value, plane 1 the bf16 rounding of what plane 0 left over (v = hi + lo to ~16 bits).
// v: f32 input value; plane: 0 high part, nonzero low part.
// Per-thread helper, no launch geometry.
inline ushort mgt_plane(float v, int plane) {
    ushort hi = mgt_bf16(v);
    return plane == 0 ? hi : mgt_bf16(v - mgt_bf16_to_float(hi));
}
