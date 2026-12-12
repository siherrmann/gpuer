#ifndef HADAMARD_CU
#define HADAMARD_CU

#include "common.cu"

#define MG_HAD_MAXBLOCK 1024

// Threads per block the transform is written for (the launch of hadamard_transform_kernel).
#define MG_HAD_THREADS 256

// Exchanges v with the lane whose index differs in bit m within a 32-lane group (the butterfly partner).
// v: this lane's value; m: lane mask, < 32.
// Per-thread helper; the 32-lane groups keep the stage order the same on wave32 and wave64.
__device__ __forceinline__ float mg_had_shfl_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m, 32); }

// Source index of element k of a row under the delta-net value-head permutation: the row is stored tiled as
// [hd, nk, rep] and read as [hd, rep, nk].
// k: element of the row; doPerm: permutation on; hd, nk, rep: tile shape.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_had_src(int k, bool doPerm, int hd, int nk, int rep) {
    if (!doPerm) return k;
    const int hdI = k % hd;
    const int r2 = k / hd;
    const int repI = r2 % rep;
    const int nkI = r2 / rep;
    return hdI + hd * (nkI + nk * repI);
}

// Walsh-Hadamard transform of block b of one row, block width 1 << N, in registers.
// in, out, signs, base, b: row data and block; sBefore, sAfter, doPerm, hd, nk, rep: as in mg_hadamard_op; scale: 1 / sqrt(block); tid: thread in block; sh: [1 << N] shared scratch.
// Launch: one block of MG_HAD_THREADS threads per (block, row).
// Phase 1: thread t holds the E1 consecutive elements t * E1 ..; the stages over the low bits run in registers, the next
// five (the lane bits of a 32-lane group) by shuffle. Phase 2, only for blocks wider than 32 * E1: the block goes through
// shared memory once and thread u runs the remaining stages on the elements u + j * T2. Every stage computes the same
// x + y / x - y of the same pairs in the same order as the in-place loop, so the result is the same.
template <int N>
__device__ __forceinline__ void mg_hadamard_block(
    const float* in, float* out, const float* signs, size_t base, int b,
    bool sBefore, bool sAfter, bool doPerm, int hd, int nk, int rep, float scale, int tid, float* sh
) {
    constexpr int BLK = 1 << N;
    constexpr int LE1 = N > 8 ? N - 8 : 0;
    constexpr int E1 = 1 << LE1;
    constexpr int T1 = BLK / E1;
    constexpr int P1 = N < LE1 + 5 ? N : LE1 + 5;
    constexpr int R = N - P1;
    constexpr int E2 = 1 << R;
    constexpr int T2 = BLK / E2;
    const int lane = tid & 31;
    const int b0 = b * BLK;

    float v[E1];
    // Lanes of a partly used 32-lane group still take part in the shuffles; their values are never read back.
    if (tid < ((T1 + 31) & ~31)) {
        const bool active = tid < T1;
#pragma unroll
        for (int e = 0; e < E1; ++e) {
            const int k = b0 + tid * E1 + e;
            float x = active ? in[base + (size_t)mg_had_src(k, doPerm, hd, nk, rep)] : 0.0f;
            if (sBefore && active) x *= signs[k];
            v[e] = x;
        }
#pragma unroll
        for (int h = 1; h < E1; h <<= 1) {
#pragma unroll
            for (int e = 0; e < E1; ++e) {
                if ((e & h) == 0) {
                    const float x = v[e];
                    const float y = v[e + h];
                    v[e] = x + y;
                    v[e + h] = x - y;
                }
            }
        }
#pragma unroll
        for (int m = 1; m < 32 && m * E1 < BLK; m <<= 1) {
#pragma unroll
            for (int e = 0; e < E1; ++e) {
                const float p = mg_had_shfl_xor(v[e], m);
                v[e] = (lane & m) ? (p - v[e]) : (v[e] + p);
            }
        }
        if (R == 0) {
            if (active) {
#pragma unroll
                for (int e = 0; e < E1; ++e) {
                    const int k = b0 + tid * E1 + e;
                    float x = v[e] * scale;
                    if (sAfter) x *= signs[k];
                    out[base + (size_t)k] = x;
                }
            }
        } else if (active) {
#pragma unroll
            for (int e = 0; e < E1; ++e) sh[tid * E1 + e] = v[e];
        }
    }
    if (R == 0) return;
    __syncthreads();
    if (tid >= T2) return;
    float w[E2];
#pragma unroll
    for (int j = 0; j < E2; ++j) w[j] = sh[tid + j * T2];
#pragma unroll
    for (int h = 1; h < E2; h <<= 1) {
#pragma unroll
        for (int j = 0; j < E2; ++j) {
            if ((j & h) == 0) {
                const float x = w[j];
                const float y = w[j + h];
                w[j] = x + y;
                w[j + h] = x - y;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < E2; ++j) {
        const int k = b0 + tid + j * T2;
        float x = w[j] * scale;
        if (sAfter) x *= signs[k];
        out[base + (size_t)k] = x;
    }
}

// Block-wide normalized Walsh-Hadamard transform of one block of one row, with optional sign flips and value-head permutation.
// in, out: [rows, width] f32 (in may equal out only when perm == 0); signs: [width] f32; rows, width: matrix shape; block: transform width (power of two, <= MG_HAD_MAXBLOCK); mode: bit 0 = y = H(s*x), bit 1 = y = s*(H z); perm: hd | nk << 12 | rep << 22, 0 = none; reads blockIdx.x/y.
// Launch: (width / block, rows) blocks of MG_HAD_THREADS (256) threads; the block is transformed in registers (mg_hadamard_block).
// H[i][j] = (-1)^popcount(i & j) / sqrt(block). perm first reorders the row from the delta-net tiled layout [hd, nk, rep] to [hd, rep, nk].
__device__ __forceinline__ void mg_hadamard_op(
    const float* in, float* out, const float* signs,
    int rows, int width, int block, unsigned mode, unsigned perm
) {
    __shared__ float sh[MG_HAD_MAXBLOCK];
    const int b = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    // Block-uniform early exit, so the barrier in mg_hadamard_block is never reached by only part of the block.
    if (block <= 0 || block > MG_HAD_MAXBLOCK || (block & (block - 1)) != 0 || row >= rows || (b + 1) * block > width) return;
    const int tid = (int)threadIdx.x;
    const size_t base = (size_t)row * (size_t)width;
    const bool sBefore = (mode & 1u) != 0u;
    const bool sAfter = (mode & 2u) != 0u;
    const int hd = (int)(perm & 0xFFFu), nk = (int)((perm >> 12) & 0x3FFu), rep = (int)((perm >> 22) & 0x3FFu);
    const bool doPerm = perm != 0u && hd > 0 && nk > 0 && rep > 1;
    const float scale = rsqrtf((float)block);
    switch (block) {
        case 1:    mg_hadamard_block<0>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 2:    mg_hadamard_block<1>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 4:    mg_hadamard_block<2>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 8:    mg_hadamard_block<3>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 16:   mg_hadamard_block<4>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 32:   mg_hadamard_block<5>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 64:   mg_hadamard_block<6>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 128:  mg_hadamard_block<7>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 256:  mg_hadamard_block<8>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 512:  mg_hadamard_block<9>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        default:   mg_hadamard_block<10>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
    }
}

// Blockwise Walsh-Hadamard transform of activation rows (eager launch).
// in, out: [rows, width] f32; signs: [width] f32; rows, width, block, mode, perm: as in mg_hadamard_op.
// Launch: (width / block, rows) blocks of 256 threads.
extern "C" __global__ void hadamard_transform_kernel(
    const float* in, float* out, const float* signs,
    unsigned rows, unsigned width, unsigned block, unsigned mode, unsigned perm
) {
    mg_hadamard_op(in, out, signs, (int)rows, (int)width, (int)block, mode, perm);
}

// ICB twin of hadamard_transform_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, out: [rows, width] f32; signs: [width] f32; pRows, pWidth, pBlock, pMode, pPerm: as rows, width, block, mode, perm.
// Launch: (width / block, rows) blocks of 256 threads.
extern "C" __global__ void hadamard_transform_icb_kernel(
    const float* in, float* out, const float* signs,
    const unsigned* pRows, const unsigned* pWidth, const unsigned* pBlock, const unsigned* pMode, const unsigned* pPerm
) {
    mg_hadamard_op(in, out, signs, (int)*pRows, (int)*pWidth, (int)*pBlock, *pMode, *pPerm);
}

#endif // HADAMARD_CU
