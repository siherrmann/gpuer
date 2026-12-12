#ifndef HADAMARD_HIP
#define HADAMARD_HIP

#include "common.hip"

#define MG_HAD_MAXBLOCK 1024

// Block-wide normalized Walsh-Hadamard transform of one block of one row, with optional sign flips and value-head permutation.
// in, out: [rows, width] f32 (in may equal out only when perm == 0); signs: [width] f32; rows, width: matrix shape; block: transform width (power of two, <= MG_HAD_MAXBLOCK); mode: bit 0 = y = H(s*x), bit 1 = y = s*(H z); perm: hd | nk << 12 | rep << 22, 0 = none; reads blockIdx.x/y.
// Launch: (width / block, rows) blocks of 256 threads; the block lives in shared memory and runs log2(block) butterfly stages.
// H[i][j] = (-1)^popcount(i & j) / sqrt(block). perm first reorders the row from the delta-net tiled layout [hd, nk, rep] to [hd, rep, nk].
__device__ __forceinline__ void mg_hadamard_op(
    const float* in, float* out, const float* signs,
    int rows, int width, int block, unsigned mode, unsigned perm
) {
    __shared__ float sh[MG_HAD_MAXBLOCK];
    const int b = (int)blockIdx.x;
    const int row = (int)blockIdx.y;
    if (row >= rows || (b + 1) * block > width) return;
    const int tid = (int)threadIdx.x;
    const int nthr = (int)blockDim.x;
    const size_t base = (size_t)row * (size_t)width;
    const bool sBefore = (mode & 1u) != 0u;
    const bool sAfter = (mode & 2u) != 0u;
    const int hd = (int)(perm & 0xFFFu), nk = (int)((perm >> 12) & 0x3FFu), rep = (int)((perm >> 22) & 0x3FFu);
    const bool doPerm = perm != 0u && hd > 0 && nk > 0 && rep > 1;

    for (int i = tid; i < block; i += nthr) {
        const int k = b * block + i;
        int src = k;
        if (doPerm) {
            const int hdI = k % hd;
            const int r2 = k / hd;
            const int repI = r2 % rep;
            const int nkI = r2 / rep;
            src = hdI + hd * (nkI + nk * repI);
        }
        float v = in[base + (size_t)src];
        if (sBefore) v *= signs[k];
        sh[i] = v;
    }
    __syncthreads();
    for (int h = 1; h < block; h <<= 1) {
        for (int t = tid; t < (block >> 1); t += nthr) {
            const int i = ((t & ~(h - 1)) << 1) | (t & (h - 1));
            const float x = sh[i], y = sh[i + h];
            sh[i] = x + y;
            sh[i + h] = x - y;
        }
        __syncthreads();
    }
    const float scale = rsqrtf((float)block);
    for (int i = tid; i < block; i += nthr) {
        const int k = b * block + i;
        float v = sh[i] * scale;
        if (sAfter) v *= signs[k];
        out[base + (size_t)k] = v;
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

#endif // HADAMARD_HIP
