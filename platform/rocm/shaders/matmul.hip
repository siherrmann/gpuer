#ifndef MATMUL_HIP
#define MATMUL_HIP

#include "common.hip"
#include "quantization.hip"

#define MG_MATMUL_TILE 16

// Shared-memory tiled fp32 GEMM body: C[M,N] = op(A) . op(B) with arbitrary lda/ldb/ldc; each block stages TILE x TILE blocks of A and B per K tile.
// A: [M,K] (or [K,M] when transA) f32 read; B: [K,N] (or [N,K] when transB) f32 read; C: [M,N] f32 write; M, N, K: shape; transA, transB: transpose flags; lda, ldb, ldc: row strides; As, Bs: shared tiles of MG_MATMUL_TILE^2 floats.
// Launch: (ceil(M/16), ceil(N/16)) blocks of 16x16 threads (MG_MATMUL_TILE); x = row, y = column.
__device__ __forceinline__ void mg_matmul_tiled(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    int transA,
    int transB,
    int lda,
    int ldb,
    int ldc,
    float* As,
    float* Bs
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.x * MG_MATMUL_TILE + tx;
    int col = blockIdx.y * MG_MATMUL_TILE + ty;

    float sum = 0.0f;
    int numTiles = (K + MG_MATMUL_TILE - 1) / MG_MATMUL_TILE;
    for (int t = 0; t < numTiles; t++) {
        int aCol = t * MG_MATMUL_TILE + ty;
        int bRow = t * MG_MATMUL_TILE + tx;

        float aVal = 0.0f;
        if (row < M && aCol < K) {
            aVal = transA ? A[(size_t)aCol * lda + row] : A[(size_t)row * lda + aCol];
        }
        As[tx * MG_MATMUL_TILE + ty] = aVal;

        float bVal = 0.0f;
        if (col < N && bRow < K) {
            bVal = transB ? B[(size_t)col * ldb + bRow] : B[(size_t)bRow * ldb + col];
        }
        Bs[tx * MG_MATMUL_TILE + ty] = bVal;

        __syncthreads();

        for (int k = 0; k < MG_MATMUL_TILE; k++) {
            sum += As[tx * MG_MATMUL_TILE + k] * Bs[k * MG_MATMUL_TILE + ty];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[(size_t)row * ldc + col] = sum;
    }
}

// Epilogue of a split GEMM: C = alpha * tmp + beta * C (C is not read when beta == 0).
// tmp: [M, N] f32 read; C: [M, ldc] f32 read/write; M, N: shape; ldc: row stride of C; alpha, beta: scale factors.
// Launch: 2D grid covering M x N; x = row, y = column.
extern "C" __global__ void gemm_axpby_kernel(
    const float* tmp, float* C, int M, int N, int ldc, float alpha, float beta
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < M && c < N) {
        size_t ci = (size_t)r * ldc + c;
        C[ci] = alpha * tmp[(size_t)r * N + c] + (beta != 0.0f ? beta * C[ci] : 0.0f);
    }
}

// Tiled fp32 GEMM (eager launch).
// inA, inB: f32 read; out: [M,N] f32 write; M, N, K: shape; transA, transB: transpose flags; lda, ldb, ldc: row strides.
// Launch: (ceil(M/16), ceil(N/16)) blocks of 16x16 threads.
extern "C" __global__ void gemm_f32_kernel(
    const float* inA,
    const float* inB,
    float* out,
    int M,
    int N,
    int K,
    int transA,
    int transB,
    int lda,
    int ldb,
    int ldc
) {
    __shared__ float As[MG_MATMUL_TILE * MG_MATMUL_TILE];
    __shared__ float Bs[MG_MATMUL_TILE * MG_MATMUL_TILE];
    mg_matmul_tiled(inA, inB, out, M, N, K, transA, transB, lda, ldb, ldc, As, Bs);
}


// Dense fp32 GEMV body: out[row] = dot(W[row], inVec), one wave per row, rows split evenly across blocks.
// inVec: [inDim] f32 read; matrixW: [outDim, inDim] f32 read; outVec: [outDim] f32 write; inDim, outDim: shape.
// Launch: 1D grid of row groups, blocks of any multiple of the wave width; the waves of a block stride over the group's rows.
__device__ __forceinline__ void mg_dense_gemv(
    const float* inVec,
    const float* matrixW,
    float* outVec,
    int inDim,
    int outDim
) {
    unsigned int totalGroups = gridDim.x;
    unsigned int groupIdx = blockIdx.x;
    unsigned int simdGroupId = threadIdx.x / warpSize;
    unsigned int simdLaneId = threadIdx.x % warpSize;
    unsigned int simdGroupsPerTG = blockDim.x / warpSize;
    if (simdGroupsPerTG < 1u) simdGroupsPerTG = 1u;
    if (totalGroups == 0u) totalGroups = 1u;

    // Rows are float4-aligned only when inDim is a multiple of 4; otherwise
    // the whole row goes through the scalar loop below.
    int inDim4 = (inDim & 3) == 0 ? inDim / 4 : 0;
    const float4* in4 = (const float4*)inVec;
    int rowsPerGroup = (outDim + (int)totalGroups - 1) / (int)totalGroups;
    int groupStartRow = (int)groupIdx * rowsPerGroup;
    int groupEndRow = min((int)(groupIdx + 1) * rowsPerGroup, outDim);

    for (int row = groupStartRow + (int)simdGroupId; row < groupEndRow; row += (int)simdGroupsPerTG) {
        const float* wRow = matrixW + (size_t)row * (size_t)inDim;
        const float4* w4 = (const float4*)wRow;
        float dotSum = 0.0f;
        for (int p = (int)simdLaneId; p < inDim4; p += warpSize) {
            float4 a = in4[p];
            float4 w = w4[p];
            dotSum += a.x * w.x + a.y * w.y + a.z * w.z + a.w * w.w;
        }
        for (int p = inDim4 * 4 + (int)simdLaneId; p < inDim; p += warpSize) {
            dotSum += inVec[p] * wRow[p];
        }
        dotSum = mg_warp_reduce_sum(dotSum);
        if (simdLaneId == 0u) {
            outVec[row] = dotSum;
        }
    }
}

// Dense fp32 GEMV (eager launch).
// inA: [inDim] f32 read; inB_floats: [outDim, inDim] f32 read; out: [outDim] f32 write; inDim, outDim: shape.
// Launch: 1D grid of row groups, blocks of any multiple of the wave width.
extern "C" __global__ void gemv_f32_kernel(
    const float* inA,
    const float* inB_floats,
    float* out,
    unsigned int inDim,
    unsigned int outDim
) {
    mg_dense_gemv(inA, inB_floats, out, (int)inDim, (int)outDim);
}

// ICB twin of gemv_f32_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA: [inDim] f32 read; inB_floats: [outDim, inDim] f32 read; out: [outDim] f32 write; pInDim, pOutDim: shape.
// Launch: 1D grid of row groups, blocks of any multiple of the wave width.
extern "C" __global__ void gemv_f32_icb_kernel(
    const float* inA,
    const float* inB_floats,
    float* out,
    const unsigned int* pInDim,
    const unsigned int* pOutDim
) {
    mg_dense_gemv(inA, inB_floats, out, (int)*pInDim, (int)*pOutDim);
}

// One workgroup per output row (rows strided across the grid), the whole block splitting the row's
// K range. The compiled launch is one 1024-thread block per output row (Metal's 32-simdgroup
// launch, where a block covered 32 rows); giving each block a single row keeps every block busy
// for the small alpha/beta-style matrices (48 rows) that a per-wave row mapping left on 2 blocks.
// Weights are read as 16 B (8 bf16) per thread when the row is 16 B aligned, 4 B when 4 B
// aligned, else 2 B: packed layer blobs only guarantee 2-byte alignment for a tensor.

// Low bf16 of a packed pair as f32.
// v: two packed bf16 values.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_bf16_lo(unsigned int v) { return __uint_as_float(v << 16); }
// High bf16 of a packed pair as f32.
// v: two packed bf16 values.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_bf16_hi(unsigned int v) { return __uint_as_float(v & 0xFFFF0000u); }

// bf16 weight GEMV body: out[row] = dot(W[row], inVec) with fp32 accumulation.
// inVec: [inDim] f32 read; matrixW: [outDim, inDim] bf16 bytes read; outVec: [outDim] f32 write; inDim, outDim: shape.
// Launch: one block per output row (rows strided across the grid), the block splits the row's K range.
__device__ __forceinline__ void mg_bf16_gemv(
    const float* inVec,
    const unsigned char* matrixW,
    float* outVec,
    int inDim,
    int outDim
) {
    const unsigned long long base = (unsigned long long)(size_t)matrixW;
    const bool vec8 = ((base & 15ull) == 0ull) && ((inDim & 7) == 0);
    const bool vec2 = !vec8 && ((base & 3ull) == 0ull) && ((inDim & 1) == 0);
    for (int row = (int)blockIdx.x; row < outDim; row += (int)gridDim.x) {
        const unsigned short* wRow = (const unsigned short*)matrixW + (size_t)row * (size_t)inDim;
        float dotSum = 0.0f;
        if (vec8) {
            const uint4* w4 = (const uint4*)wRow;
            for (int p = (int)threadIdx.x; p < (inDim >> 3); p += (int)blockDim.x) {
                uint4 q = w4[p];
                const float* x = inVec + ((size_t)p << 3);
                dotSum += x[0] * mg_bf16_lo(q.x) + x[1] * mg_bf16_hi(q.x)
                        + x[2] * mg_bf16_lo(q.y) + x[3] * mg_bf16_hi(q.y)
                        + x[4] * mg_bf16_lo(q.z) + x[5] * mg_bf16_hi(q.z)
                        + x[6] * mg_bf16_lo(q.w) + x[7] * mg_bf16_hi(q.w);
            }
        } else if (vec2) {
            const unsigned int* w2 = (const unsigned int*)wRow;
            for (int p = (int)threadIdx.x; p < (inDim >> 1); p += (int)blockDim.x) {
                unsigned int q = w2[p];
                dotSum += inVec[2 * p] * mg_bf16_lo(q) + inVec[2 * p + 1] * mg_bf16_hi(q);
            }
        } else {
            for (int p = (int)threadIdx.x; p < inDim; p += (int)blockDim.x) {
                dotSum += inVec[p] * mg_bf16_lo((unsigned int)wRow[p]);
            }
        }
        dotSum = mg_block_reduce_sum(dotSum);
        if (threadIdx.x == 0u) outVec[row] = dotSum;
    }
}

// bf16 weight GEMV (eager launch).
// inA: [inDim] f32 read; inB_bytes: [outDim, inDim] bf16 read; out: [outDim] f32 write; inDim, outDim: shape.
// Launch: one 1024-thread block per output row.
extern "C" __global__ void gemv_bf16_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    unsigned int inDim,
    unsigned int outDim
) {
    mg_bf16_gemv(inA, inB_bytes, out, (int)inDim, (int)outDim);
}

// ICB twin of gemv_bf16_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA: [inDim] f32 read; inB_bytes: [outDim, inDim] bf16 read; out: [outDim] f32 write; pInDim, pOutDim: shape.
// Launch: one 1024-thread block per output row.
extern "C" __global__ void gemv_bf16_icb_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    const unsigned int* pInDim,
    const unsigned int* pOutDim
) {
    mg_bf16_gemv(inA, inB_bytes, out, (int)*pInDim, (int)*pOutDim);
}

// Same launch and structure as the bf16 GEMV above (one workgroup per output row, the block
// splitting the row's K range, fp32 accumulate); only the weight decode differs: IEEE binary16
// -> fp32 through mg_half_to_float instead of a 16-bit left shift. Same alignment ladder
// (16 B / 4 B / 2 B) because packed blobs only guarantee 2-byte alignment for a tensor.

// Low IEEE half of a packed pair as f32.
// v: two packed f16 values.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_fp16_lo(unsigned int v) { return mg_half_to_float((unsigned short)(v & 0xFFFFu)); }
// High IEEE half of a packed pair as f32.
// v: two packed f16 values.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_fp16_hi(unsigned int v) { return mg_half_to_float((unsigned short)(v >> 16)); }

// fp16 weight GEMV body: same structure as mg_bf16_gemv, weights decoded with mg_half_to_float.
// inVec: [inDim] f32 read; matrixW: [outDim, inDim] f16 bytes read; outVec: [outDim] f32 write; inDim, outDim: shape.
// Launch: one block per output row (rows strided across the grid), the block splits the row's K range.
__device__ __forceinline__ void mg_fp16_gemv(
    const float* inVec,
    const unsigned char* matrixW,
    float* outVec,
    int inDim,
    int outDim
) {
    const unsigned long long base = (unsigned long long)(size_t)matrixW;
    const bool vec8 = ((base & 15ull) == 0ull) && ((inDim & 7) == 0);
    const bool vec2 = !vec8 && ((base & 3ull) == 0ull) && ((inDim & 1) == 0);
    for (int row = (int)blockIdx.x; row < outDim; row += (int)gridDim.x) {
        const unsigned short* wRow = (const unsigned short*)matrixW + (size_t)row * (size_t)inDim;
        float dotSum = 0.0f;
        if (vec8) {
            const uint4* w4 = (const uint4*)wRow;
            for (int p = (int)threadIdx.x; p < (inDim >> 3); p += (int)blockDim.x) {
                uint4 q = w4[p];
                const float* x = inVec + ((size_t)p << 3);
                dotSum += x[0] * mg_fp16_lo(q.x) + x[1] * mg_fp16_hi(q.x)
                        + x[2] * mg_fp16_lo(q.y) + x[3] * mg_fp16_hi(q.y)
                        + x[4] * mg_fp16_lo(q.z) + x[5] * mg_fp16_hi(q.z)
                        + x[6] * mg_fp16_lo(q.w) + x[7] * mg_fp16_hi(q.w);
            }
        } else if (vec2) {
            const unsigned int* w2 = (const unsigned int*)wRow;
            for (int p = (int)threadIdx.x; p < (inDim >> 1); p += (int)blockDim.x) {
                unsigned int q = w2[p];
                dotSum += inVec[2 * p] * mg_fp16_lo(q) + inVec[2 * p + 1] * mg_fp16_hi(q);
            }
        } else {
            for (int p = (int)threadIdx.x; p < inDim; p += (int)blockDim.x) {
                dotSum += inVec[p] * mg_half_to_float(wRow[p]);
            }
        }
        dotSum = mg_block_reduce_sum(dotSum);
        if (threadIdx.x == 0u) outVec[row] = dotSum;
    }
}

// fp16 weight GEMV (eager launch).
// inA: [inDim] f32 read; inB_bytes: [outDim, inDim] f16 read; out: [outDim] f32 write; inDim, outDim: shape.
// Launch: one 1024-thread block per output row.
extern "C" __global__ void gemv_f16_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    unsigned int inDim,
    unsigned int outDim
) {
    mg_fp16_gemv(inA, inB_bytes, out, (int)inDim, (int)outDim);
}

// ICB twin of gemv_f16_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA: [inDim] f32 read; inB_bytes: [outDim, inDim] f16 read; out: [outDim] f32 write; pInDim, pOutDim: shape.
// Launch: one 1024-thread block per output row.
extern "C" __global__ void gemv_f16_icb_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    const unsigned int* pInDim,
    const unsigned int* pOutDim
) {
    mg_fp16_gemv(inA, inB_bytes, out, (int)*pInDim, (int)*pOutDim);
}

// Batched small-M GEMV body: outMat[M x outDim] = inMat[M x inDim] @ W^T for M <= MG_GEMV_BATCH_MAXM; each weight row is streamed once and fanned to all M rows (16-byte weight loads).
// inMat: [M, inDim] f32 read; matrixW: [outDim, inDim] weight bytes (FMT: 0 fp32, 1 bf16, 2 fp16) read; outMat: [M, outDim] f32 write; M, inDim, outDim: shape.
// Launch: outDim < 2048: grid = outDim, one row per block; otherwise grid = ceil(outDim / waves per block), one wave per row.
// A row result never depends on M or on which block computed it (the 48 x 5120 DeltaNet gate projections need the one-row-per-block shape to avoid walking K serially on a few waves).
template <int FMT>  // FMT: 0 fp32, 1 bf16, 2 fp16
__device__ __forceinline__ void mg_gemv_batched_op(
    const float* inMat,
    const unsigned char* matrixW,
    float* outMat,
    int M, int inDim, int outDim
) {
    if (M < 1) M = 1;
    if (M > MG_GEMV_BATCH_MAXM) M = MG_GEMV_BATCH_MAXM;
    const unsigned long long base = (unsigned long long)(size_t)matrixW;
    const bool oneRowPerBlock = outDim < 2048;
    const int wavesPerBlock = (int)blockDim.x / warpSize;
    const int rowsPerBlock = oneRowPerBlock ? 1 : wavesPerBlock;
    const int threadsPerRow = oneRowPerBlock ? (int)blockDim.x : warpSize;
    const int rowInBlock = oneRowPerBlock ? 0 : (int)threadIdx.x / warpSize;
    const int tr = oneRowPerBlock ? (int)threadIdx.x : (int)threadIdx.x % warpSize;
    const int lane = (int)threadIdx.x % warpSize;
    const int wave = (int)threadIdx.x / warpSize;
    __shared__ float red[MG_GEMV_BATCH_MAXM][32];
    for (int nb = (int)blockIdx.x * rowsPerBlock; nb < outDim; nb += (int)gridDim.x * rowsPerBlock) {
        const int n = nb + rowInBlock;
        const int nl = n < outDim ? n : outDim - 1;
        float acc[MG_GEMV_BATCH_MAXM];
#pragma unroll
        for (int m = 0; m < MG_GEMV_BATCH_MAXM; m++) acc[m] = 0.0f;
        if (FMT == 0) {
            const float* wr = (const float*)matrixW + (size_t)nl * (size_t)inDim;
            if (((base & 15ull) == 0ull) && ((inDim & 3) == 0)) {
                for (int k = tr * 4; k < inDim; k += threadsPerRow * 4) {
                    const float4 w = *(const float4*)(wr + k);
#pragma unroll
                    for (int m = 0; m < MG_GEMV_BATCH_MAXM; m++) {
                        if (m < M) {
                            const float4 x = *(const float4*)(inMat + (size_t)m * (size_t)inDim + k);
                            acc[m] += (w.x * x.x + w.y * x.y) + (w.z * x.z + w.w * x.w);
                        }
                    }
                }
            } else {
                for (int k = tr; k < inDim; k += threadsPerRow) {
                    const float w = wr[k];
#pragma unroll
                    for (int m = 0; m < MG_GEMV_BATCH_MAXM; m++) {
                        if (m < M) acc[m] += w * inMat[(size_t)m * (size_t)inDim + k];
                    }
                }
            }
        } else {
            const unsigned short* wr = (const unsigned short*)matrixW + (size_t)nl * (size_t)inDim;
            if (((base & 15ull) == 0ull) && ((inDim & 7) == 0)) {
                for (int k = tr * 8; k < inDim; k += threadsPerRow * 8) {
                    const uint4 q = *(const uint4*)(wr + k);
                    float w[8];
                    const unsigned qq[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const unsigned short lo = (unsigned short)(qq[i] & 0xFFFFu), hi = (unsigned short)(qq[i] >> 16);
                        w[2 * i] = FMT == 1 ? __uint_as_float(((unsigned)lo) << 16) : mg_half_to_float(lo);
                        w[2 * i + 1] = FMT == 1 ? __uint_as_float(((unsigned)hi) << 16) : mg_half_to_float(hi);
                    }
#pragma unroll
                    for (int m = 0; m < MG_GEMV_BATCH_MAXM; m++) {
                        if (m < M) {
                            const float4 xa = *(const float4*)(inMat + (size_t)m * (size_t)inDim + k);
                            const float4 xb = *(const float4*)(inMat + (size_t)m * (size_t)inDim + k + 4);
                            acc[m] += ((w[0] * xa.x + w[1] * xa.y) + (w[2] * xa.z + w[3] * xa.w))
                                    + ((w[4] * xb.x + w[5] * xb.y) + (w[6] * xb.z + w[7] * xb.w));
                        }
                    }
                }
            } else if (((base & 3ull) == 0ull) && ((inDim & 1) == 0)) {
                for (int k = tr * 2; k < inDim; k += threadsPerRow * 2) {
                    const unsigned q = *(const unsigned*)(wr + k);
                    const unsigned short lo = (unsigned short)(q & 0xFFFFu), hi = (unsigned short)(q >> 16);
                    const float w0 = FMT == 1 ? __uint_as_float(((unsigned)lo) << 16) : mg_half_to_float(lo);
                    const float w1 = FMT == 1 ? __uint_as_float(((unsigned)hi) << 16) : mg_half_to_float(hi);
#pragma unroll
                    for (int m = 0; m < MG_GEMV_BATCH_MAXM; m++) {
                        if (m < M) {
                            const float2 x = *(const float2*)(inMat + (size_t)m * (size_t)inDim + k);
                            acc[m] += w0 * x.x + w1 * x.y;
                        }
                    }
                }
            } else {
                for (int k = tr; k < inDim; k += threadsPerRow) {
                    const unsigned short h = wr[k];
                    const float w = FMT == 1 ? __uint_as_float(((unsigned)h) << 16) : mg_half_to_float(h);
#pragma unroll
                    for (int m = 0; m < MG_GEMV_BATCH_MAXM; m++) {
                        if (m < M) acc[m] += w * inMat[(size_t)m * (size_t)inDim + k];
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MG_GEMV_BATCH_MAXM; m++) {
            if (m < M) {
                const float s = mg_warp_reduce_sum(acc[m]);
                if (oneRowPerBlock) {
                    if (lane == 0) red[m][wave] = s;
                } else if (lane == 0 && n < outDim) {
                    outMat[(size_t)m * (size_t)outDim + n] = s;
                }
            }
        }
        if (oneRowPerBlock) {
            __syncthreads();
            if ((int)threadIdx.x < M) {
                float t = 0.0f;
                for (int w = 0; w < wavesPerBlock; w++) t += red[threadIdx.x][w];
                outMat[(size_t)threadIdx.x * (size_t)outDim + n] = t;
            }
            __syncthreads();
        }
    }
}


// Batched dense fp32 GEMV (eager launch).
// inA: [batchM, inDim] f32 read; inB_bytes: [outDim, inDim] f32 read; out: [batchM, outDim] f32 write; batchM, inDim, outDim: shape.
// Launch: see mg_gemv_batched_op.
extern "C" __global__ void gemv_batched_f32_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    unsigned int batchM,
    unsigned int inDim,
    unsigned int outDim
) {
    mg_gemv_batched_op<0>(inA, inB_bytes, out, (int)batchM, (int)inDim, (int)outDim);
}

// ICB twin of gemv_batched_f32_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA: [batchM, inDim] f32 read; inB_bytes: [outDim, inDim] f32 read; out: [batchM, outDim] f32 write; pBatchM, pInDim, pOutDim: shape.
// Launch: see mg_gemv_batched_op.
extern "C" __global__ void gemv_batched_f32_icb_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    const unsigned int* pBatchM,
    const unsigned int* pInDim,
    const unsigned int* pOutDim
) {
    mg_gemv_batched_op<0>(inA, inB_bytes, out, (int)*pBatchM, (int)*pInDim, (int)*pOutDim);
}

// Batched bf16 weight GEMV (eager launch).
// inA: [batchM, inDim] f32 read; inB_bytes: [outDim, inDim] bf16 read; out: [batchM, outDim] f32 write; batchM, inDim, outDim: shape.
// Launch: see mg_gemv_batched_op.
extern "C" __global__ void gemv_batched_bf16_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    unsigned int batchM,
    unsigned int inDim,
    unsigned int outDim
) {
    mg_gemv_batched_op<1>(inA, inB_bytes, out, (int)batchM, (int)inDim, (int)outDim);
}

// ICB twin of gemv_batched_bf16_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA: [batchM, inDim] f32 read; inB_bytes: [outDim, inDim] bf16 read; out: [batchM, outDim] f32 write; pBatchM, pInDim, pOutDim: shape.
// Launch: see mg_gemv_batched_op.
extern "C" __global__ void gemv_batched_bf16_icb_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    const unsigned int* pBatchM,
    const unsigned int* pInDim,
    const unsigned int* pOutDim
) {
    mg_gemv_batched_op<1>(inA, inB_bytes, out, (int)*pBatchM, (int)*pInDim, (int)*pOutDim);
}

// Batched fp16 weight GEMV (eager launch).
// inA: [batchM, inDim] f32 read; inB_bytes: [outDim, inDim] f16 read; out: [batchM, outDim] f32 write; batchM, inDim, outDim: shape.
// Launch: see mg_gemv_batched_op.
extern "C" __global__ void gemv_batched_f16_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    unsigned int batchM,
    unsigned int inDim,
    unsigned int outDim
) {
    mg_gemv_batched_op<2>(inA, inB_bytes, out, (int)batchM, (int)inDim, (int)outDim);
}

// ICB twin of gemv_batched_f16_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA: [batchM, inDim] f32 read; inB_bytes: [outDim, inDim] f16 read; out: [batchM, outDim] f32 write; pBatchM, pInDim, pOutDim: shape.
// Launch: see mg_gemv_batched_op.
extern "C" __global__ void gemv_batched_f16_icb_kernel(
    const float* inA,
    const unsigned char* inB_bytes,
    float* out,
    const unsigned int* pBatchM,
    const unsigned int* pInDim,
    const unsigned int* pOutDim
) {
    mg_gemv_batched_op<2>(inA, inB_bytes, out, (int)*pBatchM, (int)*pInDim, (int)*pOutDim);
}

// C[M,N] = inMat[M,K] @ W[N,K]^T. One 256-thread block owns a 64(N) x 64(M)
// tile of C; grid = (ceil(N/64), ceil(M/64)). K is walked 32 at a time -- one
// K-quant scale group -- so each lane decodes a block header once per group.
// Metal stages the tiles as half and multiplies on simdgroup MMA; here the
// tiles stay fp32 and each thread owns a 4x4 register micro-tile (a strict
// precision superset of Metal's fp16-tile path, same element/scale mapping).
//   quantType: 0 dense fp32, 1 FP16, 2 Q4_K, 3 Q8_0, 5 BF16, 7 Q4_0, 8 PQ2_0, 9 Q4_1, 13 Q5_K, 14 Q6_K.
#define MG_MMA_NR0 64
#define MG_MMA_NR1 64
#define MG_MMA_NK  32
#define MG_MMA_SB_STRIDE 33   // padded activation-tile row stride (avoids bank conflicts)

// Dequantises the 8 weight values a thread owns for one K group into wv (zero past outDim or inDim).
// quantType: weight format id (see mg_gemm_mma); matW: [outDim, inDim] quantised bytes read; wv: [8] f32 write; nBase: first weight row of the tile; sb_i: 256-wide super-block index; g: group (32 K) inside the super-block; kBase: first K of the group; numSB: super-blocks per row; inDim, outDim: shape; lid: thread in block.
// Block-cooperative helper (256 threads share a 64 x 32 weight tile), no launch geometry.
__device__ __forceinline__ void mg_gemm_load_wvals(
    int quantType, const unsigned char* matW, float* wv,
    int nBase, int sb_i, int g, int kBase, int numSB, int inDim, int outDim, unsigned int lid
) {
    int nl = (int)(lid >> 2);
    int kk = (int)((lid & 3u) * 8u);
    int n = nBase + nl;
#define MG_WT_PUT(t, v) wv[(t)] = (v)
    if (n >= outDim) {
        for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f);
    } else if (quantType == 2) {
        const unsigned char* p = matW + (size_t)n * (size_t)(numSB * 144) + (size_t)sb_i * 144;
        float d = mg_half_to_float((unsigned short)p[0] | ((unsigned short)p[1] << 8));
        float dmin = mg_half_to_float((unsigned short)p[2] | ((unsigned short)p[3] << 8));
        const unsigned char* s = p + 4;
        float sc_g, mn_g;
        if (g < 4) {
            sc_g = d * (float)(s[g] & 0x3F);
            mn_g = dmin * (float)(s[g + 4] & 0x3F);
        } else {
            sc_g = d * (float)((s[g + 4] & 0x0F) | ((s[g - 4] >> 2) & 0x30));
            mn_g = dmin * (float)((s[g + 4] >> 4) | ((s[g] >> 2) & 0x30));
        }
        const unsigned char* qs = p + 16 + (g >> 1) * 32 + kk;
        bool hi = (g & 1) != 0;
        for (int t = 0; t < 8; t++) {
            unsigned int nib = hi ? (unsigned int)(qs[t] >> 4) : (unsigned int)(qs[t] & 0x0F);
            MG_WT_PUT(t, (float)nib * sc_g - mn_g);
        }
    } else if (quantType == 14) {
        const unsigned char* p = matW + (size_t)n * (size_t)(numSB * 210) + (size_t)sb_i * 210;
        const unsigned char* ql = p;
        const unsigned char* qh = p + 128;
        const signed char* scales = (const signed char*)(p + 192);
        float d = mg_half_to_float((unsigned short)p[208] | ((unsigned short)p[209] << 8));
        int hlf = g >> 2;
        int gp = g & 3;
        int ql_off = hlf * 64;
        int qh_off = hlf * 32;
        int sc_off = hlf * 8;

        int sci = sc_off + (kk >> 4) + (gp << 1);
        float dscale = d * (float)scales[sci];
        int qlAdd = (gp & 1) ? 32 : 0;
        bool qlHi = (gp >= 2);
        int qhShift = gp << 1;
        const unsigned char* qlRow = ql + ql_off + kk + qlAdd;
        const unsigned char* qhRow = qh + qh_off + kk;
        for (int t = 0; t < 8; t++) {
            unsigned int lo = (unsigned int)qlRow[t];
            unsigned int qnib = qlHi ? (lo >> 4) : (lo & 0x0Fu);
            unsigned int qhi = ((unsigned int)qhRow[t] >> qhShift) & 3u;
            int q = (int)(qnib | (qhi << 4)) - 32;
            MG_WT_PUT(t, dscale * (float)q);
        }
    } else if (quantType == 3) {
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            const unsigned char* bp = matW + (size_t)n * ((size_t)((inDim + 31) / 32) * 34)
                                    + (size_t)(sb_i * 8 + g) * 34;
            float scale = mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            for (int t = 0; t < 8; t++) {
                int k = kBase + kk + t;
                MG_WT_PUT(t, (k < inDim) ? (float)((signed char)bp[2 + kk + t]) * scale : 0.0f);
            }
        }
    } else if (quantType == 7) {
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            const unsigned char* bp = matW + (size_t)n * ((size_t)((inDim + 31) / 32) * 18)
                                    + (size_t)(sb_i * 8 + g) * 18;
            float scale = mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            for (int t = 0; t < 8; t++) {
                int loc = kk + t;
                int k = kBase + loc;
                float v = 0.0f;
                if (k < inDim) {
                    unsigned char by = bp[2 + (loc & 15)];
                    int nib = (loc < 16) ? (by & 0x0F) : (by >> 4);
                    v = (float)(nib - 8) * scale;
                }
                MG_WT_PUT(t, v);
            }
        }
    } else if (quantType == 9) {
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            const unsigned char* bp = matW + (size_t)n * ((size_t)((inDim + 31) / 32) * 20)
                                    + (size_t)(sb_i * 8 + g) * 20;
            float scale = mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float mn = mg_half_to_float((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            for (int t = 0; t < 8; t++) {
                int loc = kk + t;
                int k = kBase + loc;
                float v = 0.0f;
                if (k < inDim) {
                    unsigned char by = bp[4 + (loc & 15)];
                    int nib = (loc < 16) ? (by & 0x0F) : (by >> 4);
                    v = (float)nib * scale + mn;
                }
                MG_WT_PUT(t, v);
            }
        }
    } else if (quantType == 8) {
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            const unsigned char* bp = matW + (size_t)n * ((size_t)((inDim + 127) / 128) * 34)
                                    + (size_t)(kBase / 128) * 34;
            float scale = mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            int e0 = (kBase & 127) + kk;
            unsigned int u = (unsigned int)bp[2 + (e0 >> 2)] | ((unsigned int)bp[3 + (e0 >> 2)] << 8);
            for (int t = 0; t < 8; t++) {
                int k = kBase + kk + t;
                MG_WT_PUT(t, (k < inDim) ? (float)((int)((u >> (2 * t)) & 3u) - 1) * scale : 0.0f);
            }
        }
    } else if (quantType == 13) {
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            const unsigned char* sbPtr = matW + (size_t)n * ((size_t)numSB * 176)
                                       + (size_t)sb_i * 176;
            for (int t = 0; t < 8; t++) {
                int loc = g * 32 + kk + t;
                int k = kBase + kk + t;
                MG_WT_PUT(t, (k < inDim) ? mg_q5k_weight(sbPtr, loc) : 0.0f);
            }
        }
    } else if (quantType == 1) {
        const unsigned short* wr = (const unsigned short*)matW + (size_t)n * (size_t)inDim;
        for (int t = 0; t < 8; t++) {
            int k = kBase + kk + t;
            MG_WT_PUT(t, (k < inDim) ? mg_half_to_float(wr[k]) : 0.0f);
        }
    } else if (quantType == 5) {
        const unsigned short* wr = (const unsigned short*)matW + (size_t)n * (size_t)inDim;
        for (int t = 0; t < 8; t++) {
            int k = kBase + kk + t;
            MG_WT_PUT(t, (k < inDim) ? __uint_as_float(((unsigned int)wr[k]) << 16) : 0.0f);
        }
    } else {
        const float* wr = (const float*)matW + (size_t)n * (size_t)inDim;
        for (int t = 0; t < 8; t++) {
            int k = kBase + kk + t;
            MG_WT_PUT(t, (k < inDim) ? wr[k] : 0.0f);
        }
    }
#undef MG_WT_PUT
}

// Stages the 64 x 32 activation tile into shared memory as f32 (zero outside batchM / inDim).
// inMat: [batchM, inDim] f32 read; sb: [MG_MMA_NR1 * MG_MMA_SB_STRIDE] f32 shared write; mBase, kBase: tile origin; batchM, inDim: shape; lid, nThreads: thread index and count.
// Block-cooperative helper, no launch geometry.
__device__ __forceinline__ void mg_gemm_stage_atile(
    const float* inMat, float* sb,
    int mBase, int kBase, int batchM, int inDim, unsigned int lid, unsigned int nThreads
) {
    for (unsigned int idx = lid; idx < (unsigned int)(MG_MMA_NR1 * MG_MMA_NK); idx += nThreads) {
        int ml = (int)(idx >> 5);
        int kk = (int)(idx & 31u);
        int m = mBase + ml;
        int k = kBase + kk;
        sb[ml * MG_MMA_SB_STRIDE + kk] = (m < batchM && k < inDim)
            ? inMat[(size_t)m * (size_t)inDim + (size_t)k]
            : 0.0f;
    }
}

// Tiled GEMM against dense/quantised weights on scalar FMA: out[M,N] = inMat[M,K] @ W[N,K]^T, 4x4 register micro-tile per thread, fp32 tiles.
// inMat: [batchM, inDim] f32 read; matW: [outDim, inDim] quantised bytes read; outMat: [batchM, outDim] f32 write; batchM, inDim, outDim: shape; quantType: weight format id.
// Launch: (ceil(outDim/64), ceil(batchM/64)) blocks of 256 threads; K walks 32 at a time (one K-quant scale group).
__device__ __forceinline__ void mg_gemm_mma_scalar(
    const float* inMat,
    const unsigned char* matW,
    float* outMat,
    int batchM, int inDim, int outDim, int quantType
) {
    __shared__ float sa[MG_MMA_NR0 * MG_MMA_NK] __attribute__((aligned(16)));
    __shared__ float sb[MG_MMA_NR1 * MG_MMA_SB_STRIDE];
    int numSB = (inDim + 255) / 256;
    int nBase = (int)blockIdx.x * MG_MMA_NR0;
    int mBase = (int)blockIdx.y * MG_MMA_NR1;
    unsigned int lid = threadIdx.x;
    unsigned int nThreads = 256u;
    int tx = (int)(lid & 15u);
    int ty = (int)(lid >> 4);

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    }

    for (int grp = 0, nGroups = numSB * 8; grp < nGroups; grp++) {
        int sb_i = grp >> 3;
        int g = grp & 7;
        int kBase = grp * MG_MMA_NK;

        {
            float wv[8];
            mg_gemm_load_wvals(quantType, matW, wv, nBase, sb_i, g, kBase, numSB, inDim, outDim, lid);
            int nl = (int)(lid >> 2), kk = (int)((lid & 3u) * 8u);
#pragma unroll
            for (int t = 0; t < 8; t++) sa[(size_t)(kk + t) * MG_MMA_NR0 + nl] = wv[t];
        }
        mg_gemm_stage_atile(inMat, sb, mBase, kBase, batchM, inDim, lid, nThreads);
        __syncthreads();

#pragma unroll
        for (int k = 0; k < MG_MMA_NK; k++) {
            float4 w = *(const float4*)(sa + k * MG_MMA_NR0 + tx * 4);
            float a0 = sb[(ty * 4 + 0) * MG_MMA_SB_STRIDE + k];
            float a1 = sb[(ty * 4 + 1) * MG_MMA_SB_STRIDE + k];
            float a2 = sb[(ty * 4 + 2) * MG_MMA_SB_STRIDE + k];
            float a3 = sb[(ty * 4 + 3) * MG_MMA_SB_STRIDE + k];
            acc[0][0] += a0 * w.x; acc[0][1] += a0 * w.y; acc[0][2] += a0 * w.z; acc[0][3] += a0 * w.w;
            acc[1][0] += a1 * w.x; acc[1][1] += a1 * w.y; acc[1][2] += a1 * w.z; acc[1][3] += a1 * w.w;
            acc[2][0] += a2 * w.x; acc[2][1] += a2 * w.y; acc[2][2] += a2 * w.z; acc[2][3] += a2 * w.w;
            acc[3][0] += a3 * w.x; acc[3][1] += a3 * w.y; acc[3][2] += a3 * w.z; acc[3][3] += a3 * w.w;
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; i++) {
        int m = mBase + ty * 4 + i;
        if (m >= batchM) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int n = nBase + tx * 4 + j;
            if (n < outDim) outMat[(size_t)m * (size_t)outDim + n] = acc[i][j];
        }
    }
}


#if defined(__gfx1200__) || defined(__gfx1201__)
// RDNA4 wave32 WMMA path: fp16 tiles, fp32 accumulate (same numerics as Metal's
// simdgroup MMA path). One 256-thread block owns a 256(M) x 64(N) output tile so
// each dequantised weight tile is reused for 256 activation rows (the scalar
// path's 64 made Q4_0/K-quant unpacking the bottleneck); the ROCm driver
// reports 256 via GEMMRowsPerBlock so the compiler sizes grid.y to match. Wave w
// owns rows [32w, 32w+32) (2 M-fragments) x all four N-fragments. Fragment layout
// (gfx12, wave32): A/B: lane l holds row/col (l&15), 8 consecutive K starting at
// (l>>4)*8; accumulator: lane l holds column (l&15), rows (l>>4)*8 + 0..7.
typedef _Float16 mg_v8h __attribute__((ext_vector_type(8)));
typedef float mg_v8f __attribute__((ext_vector_type(8)));
#define MG_WMMA_STRIDE 40   // K-tile row stride in halves (32 + pad; 80 B keeps 16 B alignment)
#define MG_WMMA_MROWS 256   // activation rows per block

// Prefetches one K group into registers: the thread's 8 dequantised weights (wv) and 32 activations (av).
// inMat: [batchM, inDim] f32 read; matW: quantised weights read; wv: [8] f32 write; av: [32] f32 write; grp: K group index; nBase, mBase: tile origin; batchM, inDim, outDim: shape; quantType: weight format id; numSB: super-blocks per row; lid: thread in block; vec4: inDim % 4 == 0 (float4 loads).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_wmma_fetch(
    const float* inMat, const unsigned char* matW, float* wv, float* av,
    int grp, int nBase, int mBase, int batchM, int inDim, int outDim, int quantType, int numSB,
    unsigned int lid, bool vec4
) {
    int sb_i = grp >> 3;
    int g = grp & 7;
    int kBase = grp * MG_MMA_NK;
    mg_gemm_load_wvals(quantType, matW, wv, nBase, sb_i, g, kBase, numSB, inDim, outDim, lid);
#pragma unroll
    for (int it = 0; it < 8; it++) {
        int idx = (int)lid + it * 256;
        int ml = idx >> 3;
        int k = kBase + (idx & 7) * 4;
        int m = mBase + ml;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        if (m < batchM) {
            const float* src = inMat + (size_t)m * (size_t)inDim + (size_t)k;
            if (vec4) {
                if (k < inDim) { float4 f4 = *(const float4*)src; v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w; }
            } else {
                if (k + 0 < inDim) v0 = src[0];
                if (k + 1 < inDim) v1 = src[1];
                if (k + 2 < inDim) v2 = src[2];
                if (k + 3 < inDim) v3 = src[3];
            }
        }
        av[it * 4 + 0] = v0; av[it * 4 + 1] = v1; av[it * 4 + 2] = v2; av[it * 4 + 3] = v3;
    }
}

// Writes the prefetched weight and activation values to the shared f16 tiles consumed by the WMMA step.
// sw: [MG_MMA_NR0 * MG_WMMA_STRIDE] f16 shared write; sx: [MG_WMMA_MROWS * MG_WMMA_STRIDE] f16 shared write; wv: [8] f32 read; av: [32] f32 read; lid: thread in block.
// Block-cooperative helper, no launch geometry.
__device__ __forceinline__ void mg_wmma_store_tiles(
    _Float16* sw, _Float16* sx, const float* wv, const float* av, unsigned int lid
) {
    int nl = (int)(lid >> 2), kk = (int)((lid & 3u) * 8u);
    mg_v8h pk;
#pragma unroll
    for (int t = 0; t < 8; t++) pk[t] = (_Float16)wv[t];
    *(mg_v8h*)(sw + nl * MG_WMMA_STRIDE + kk) = pk;
#pragma unroll
    for (int it = 0; it < 8; it++) {
        int idx = (int)lid + it * 256;
        int ml = idx >> 3;
        int kq = (idx & 7) * 4;
        _Float16* dst = sx + ml * MG_WMMA_STRIDE + kq;
        dst[0] = (_Float16)av[it * 4 + 0]; dst[1] = (_Float16)av[it * 4 + 1];
        dst[2] = (_Float16)av[it * 4 + 2]; dst[3] = (_Float16)av[it * 4 + 3];
    }
}

// RDNA4 wave32 WMMA GEMM: out[M,N] = inMat[M,K] @ W[N,K]^T with fp16 tiles and fp32 accumulate; one block owns a 256(M) x 64(N) output tile so each dequantised weight tile is reused for 256 activation rows.
// inMat: [batchM, inDim] f32 read; matW: [outDim, inDim] quantised bytes read; outMat: [batchM, outDim] f32 write; batchM, inDim, outDim: shape; quantType: weight format id.
// Launch: (ceil(outDim/64), ceil(batchM/256)) blocks of 256 threads; wave w owns rows [32w, 32w+32) x all four N fragments. The driver reports 256 via GEMMRowsPerBlock.
__device__ __forceinline__ void mg_gemm_mma_wmma(
    const float* inMat,
    const unsigned char* matW,
    float* outMat,
    int batchM, int inDim, int outDim, int quantType
) {
    int mBase = (int)blockIdx.y * MG_WMMA_MROWS;
    if (mBase >= batchM) return;
    __shared__ _Float16 sw[MG_MMA_NR0 * MG_WMMA_STRIDE] __attribute__((aligned(16)));
    __shared__ _Float16 sx[MG_WMMA_MROWS * MG_WMMA_STRIDE] __attribute__((aligned(16)));
    int numSB = (inDim + 255) / 256;
    int nBase = (int)blockIdx.x * MG_MMA_NR0;
    unsigned int lid = threadIdx.x;
    int lane = (int)(lid & 31u);
    int wave = (int)(lid >> 5);
    bool vec4 = ((inDim & 3) == 0);
    int nGroups = numSB * 8;

    mg_v8f acc[2][4];
#pragma unroll
    for (int a = 0; a < 2; a++) {
#pragma unroll
        for (int c = 0; c < 4; c++) acc[a][c] = (mg_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    float wv[8];
    float av[32];
    mg_wmma_fetch(inMat, matW, wv, av, 0, nBase, mBase, batchM, inDim, outDim, quantType, numSB, lid, vec4);
    mg_wmma_store_tiles(sw, sx, wv, av, lid);
    __syncthreads();

    for (int grp = 0; grp < nGroups; grp++) {
        bool more = (grp + 1) < nGroups;
        if (more) {
            mg_wmma_fetch(inMat, matW, wv, av, grp + 1, nBase, mBase, batchM, inDim, outDim, quantType, numSB, lid, vec4);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int kOff = ks * 16 + (lane >> 4) * 8;
            mg_v8h a0 = *(const mg_v8h*)(sx + (wave * 32 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
            mg_v8h a1 = *(const mg_v8h*)(sx + (wave * 32 + 16 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
#pragma unroll
            for (int nf = 0; nf < 4; nf++) {
                mg_v8h b = *(const mg_v8h*)(sw + (nf * 16 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
                acc[0][nf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0][nf]);
                acc[1][nf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1][nf]);
            }
        }
        __syncthreads();
        if (more) {
            mg_wmma_store_tiles(sw, sx, wv, av, lid);
        }
        __syncthreads();
    }

#pragma unroll
    for (int mf = 0; mf < 2; mf++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int m = mBase + wave * 32 + mf * 16 + (lane >> 4) * 8 + i;
            if (m >= batchM) continue;
#pragma unroll
            for (int nf = 0; nf < 4; nf++) {
                int n = nBase + nf * 16 + (lane & 15);
                if (n < outDim) outMat[(size_t)m * (size_t)outDim + n] = acc[mf][nf][i];
            }
        }
    }
}

// Prefetches the thread's im2col input values (8 columns of the patch matrix) for one K group.
// in: [batch, inChan, inH, inW] f32 read; wv: [8] f32 write; grp: K group index; nBase: first output position of the tile; P: output positions; K: inChan*kH*kW; b: batch index; inChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry (stride s, padding p); outW: output width; lid: thread in block.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_conv_fetch_cols(
    const float* in, float* wv, int grp, int nBase, int P, int K, int b,
    int inChan, int inH, int inW, int kH, int kW, int sH, int sW, int pH, int pW, int outW,
    unsigned int lid
) {
    int nl = (int)(lid >> 2), kk = (int)((lid & 3u) * 8u);
    int n = nBase + nl;
    int k = grp * MG_MMA_NK + kk;
    if (n >= P || k >= K) {
#pragma unroll
        for (int t = 0; t < 8; t++) wv[t] = 0.0f;
        return;
    }
    int kHW = kH * kW;
    int ic = k / kHW;
    int r = k - ic * kHW;
    int ky = r / kW;
    int kx = r - ky * kW;
    int oy = n / outW;
    int ox = n - oy * outW;
    int iy0 = oy * sH - pH, ix0 = ox * sW - pW;
    const float* inB = in + (size_t)b * (size_t)inChan * (size_t)inH * (size_t)inW;
#pragma unroll
    for (int t = 0; t < 8; t++) {
        float v = 0.0f;
        if (k + t < K) {
            int iy = iy0 + ky, ix = ix0 + kx;
            if (iy >= 0 && iy < inH && ix >= 0 && ix < inW)
                v = inB[((size_t)ic * (size_t)inH + (size_t)iy) * (size_t)inW + (size_t)ix];
        }
        wv[t] = v;
        if (++kx == kW) {
            kx = 0;
            if (++ky == kH) { ky = 0; ic++; }
        }
    }
}

// Prefetches the thread's 32 filter values (4 consecutive K for 8 output channels) for one K group.
// wMat: [OC, K] f32 read; av: [32] f32 write; grp: K group index; mBase: first output channel of the tile; OC: output channels; K: inChan*kH*kW; lid: thread in block; vec4: K % 4 == 0 (float4 loads).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_conv_fetch_rows(
    const float* wMat, float* av, int grp, int mBase, int OC, int K, unsigned int lid, bool vec4
) {
    int kBase = grp * MG_MMA_NK;
#pragma unroll
    for (int it = 0; it < 8; it++) {
        int idx = (int)lid + it * 256;
        int ml = idx >> 3;
        int k = kBase + (idx & 7) * 4;
        int m = mBase + ml;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        if (m < OC) {
            const float* src = wMat + (size_t)m * (size_t)K + (size_t)k;
            if (vec4) {
                if (k < K) { float4 f4 = *(const float4*)src; v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w; }
            } else {
                if (k + 0 < K) v0 = src[0];
                if (k + 1 < K) v1 = src[1];
                if (k + 2 < K) v2 = src[2];
                if (k + 3 < K) v3 = src[3];
            }
        }
        av[it * 4 + 0] = v0; av[it * 4 + 1] = v1; av[it * 4 + 2] = v2; av[it * 4 + 3] = v3;
    }
}

// 2D convolution as an implicit GEMM on WMMA (RDNA4): out[b, oc, p] = bias[oc] + sum_k weight[oc, k] * im2col(in)[k, p], fp16 tiles with fp32 accumulate.
// in: [batch, inChan, inH, inW] f32 read; weight: [outChan, inChan*kH*kW] f32 read; bias: [outChan] f32 read; out: [batch, outChan, outH, outW] f32 write; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry (stride s, padding p).
// Launch: (ceil(outH*outW/64), ceil(outChan/256), batch) blocks of 256 threads.
__device__ __forceinline__ void mg_conv2d_wmma(
    const float* in, const float* weight, const float* bias, float* out,
    int batch, int inChan, int outChan, int inH, int inW, int kH, int kW, int sH, int sW, int pH, int pW
) {
    int outH = (inH + 2 * pH - kH) / sH + 1;
    int outW = (inW + 2 * pW - kW) / sW + 1;
    int P = outH * outW;
    int K = inChan * kH * kW;
    int b = (int)blockIdx.z;
    int mBase = (int)blockIdx.y * MG_WMMA_MROWS;
    int nBase = (int)blockIdx.x * MG_MMA_NR0;
    if (b >= batch || mBase >= outChan || nBase >= P) return;

    __shared__ _Float16 sw[MG_MMA_NR0 * MG_WMMA_STRIDE] __attribute__((aligned(16)));
    __shared__ _Float16 sx[MG_WMMA_MROWS * MG_WMMA_STRIDE] __attribute__((aligned(16)));
    unsigned int lid = threadIdx.x;
    int lane = (int)(lid & 31u);
    int wave = (int)(lid >> 5);
    bool vec4 = ((K & 3) == 0);
    int nGroups = (K + MG_MMA_NK - 1) / MG_MMA_NK;

    mg_v8f acc[2][4];
#pragma unroll
    for (int a = 0; a < 2; a++) {
#pragma unroll
        for (int c = 0; c < 4; c++) acc[a][c] = (mg_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    float wv[8];
    float av[32];
    mg_conv_fetch_cols(in, wv, 0, nBase, P, K, b, inChan, inH, inW, kH, kW, sH, sW, pH, pW, outW, lid);
    mg_conv_fetch_rows(weight, av, 0, mBase, outChan, K, lid, vec4);
    mg_wmma_store_tiles(sw, sx, wv, av, lid);
    __syncthreads();

    for (int grp = 0; grp < nGroups; grp++) {
        bool more = (grp + 1) < nGroups;
        if (more) {
            mg_conv_fetch_cols(in, wv, grp + 1, nBase, P, K, b, inChan, inH, inW, kH, kW, sH, sW, pH, pW, outW, lid);
            mg_conv_fetch_rows(weight, av, grp + 1, mBase, outChan, K, lid, vec4);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            int kOff = ks * 16 + (lane >> 4) * 8;
            mg_v8h a0 = *(const mg_v8h*)(sx + (wave * 32 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
            mg_v8h a1 = *(const mg_v8h*)(sx + (wave * 32 + 16 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
#pragma unroll
            for (int nf = 0; nf < 4; nf++) {
                mg_v8h bb = *(const mg_v8h*)(sw + (nf * 16 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
                acc[0][nf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bb, acc[0][nf]);
                acc[1][nf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bb, acc[1][nf]);
            }
        }
        __syncthreads();
        if (more) mg_wmma_store_tiles(sw, sx, wv, av, lid);
        __syncthreads();
    }

    float* outB = out + (size_t)b * (size_t)outChan * (size_t)P;
#pragma unroll
    for (int mf = 0; mf < 2; mf++) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int m = mBase + wave * 32 + mf * 16 + (lane >> 4) * 8 + i;
            if (m >= outChan) continue;
            float bv = bias ? bias[m] : 0.0f;
#pragma unroll
            for (int nf = 0; nf < 4; nf++) {
                int n = nBase + nf * 16 + (lane & 15);
                if (n < P) outB[(size_t)m * (size_t)P + n] = acc[mf][nf][i] + bv;
            }
        }
    }
}

// Batched-prefill flash attention on WMMA (RDNA4), used instead of the flash_decode_partial/merge pair when the program's rows per sequence (state[13]) are a multiple of 16.
// One wave owns 16 consecutive query rows x one head and walks the keys 16 at a time with a 16 x hd fp32 accumulator, so every K/V row is fetched once per 16 queries.
// S = Q K^T and O += P V run on 16x16x16 fp16 WMMA with fp32 accumulate and an online softmax; K is read in the B-fragment layout, V goes through LDS (transposed). hd > 256 runs in 256-wide output passes.
// Same mask/window/softcap/circular-slot semantics as flash_decode_partial_kernel.
#define MG_FAW_OD 256
#define MG_FAW_VS 24      // LDS row stride (halves) of the transposed V tile and the P tile

// Attention tile parameters. Cache mode (dense == false): row r's keys come from per-row positions with window / circular-slot mapping. Dense mode: every row sees keys [0, seqKV); causal limits row (rowBase + r) to keys <= rowBase + r; segs/numSegs restrict rows to their own segment.
// hd need only be a multiple of 8 (SD's 40/80/160 heads): the reduction is zero-padded to hdPad (a multiple of 16).
struct MgAttnParams {
    int hd, hdPad;
    float scale, softcap;
    int windowSize;
    unsigned int ring; // KV ring length R in slots (0 = linear); slot = s % R, head stride R
    bool dense, causal;
    int seqKV;      // dense mode
    int rowBase;    // dense mode: absolute index of tile row 0 (causal / segments)
    const int* segs; // segmented mode (dense with per-row [segs[w], segs[w+1]) key ranges)
    int numSegs;
    bool hasSink = false; // learned attention sink: one extra per-head logit in the softmax denominator, no value
    float sinkVal = 0.0f;
};

// Key range of the segment containing a query row: *st = segment start, *len = segment end (the whole sequence when no segment matches).
// P: attention parameters (segs, numSegs, seqKV); row: query row; st, len: outputs.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_attn_seg_range(const MgAttnParams& P, int row, int* st, int* len) {
    int s0 = 0, e0 = P.seqKV;
    for (int w = 0; w < P.numSegs; w++) {
        if (row >= P.segs[w] && row < P.segs[w + 1]) { s0 = P.segs[w]; e0 = P.segs[w + 1]; break; }
    }
    *st = s0;
    *len = e0;
}

// Loads 4 consecutive floats of a KV plane, dequantising when the plane is stored as q8_0 or q4_1 blocks (overloaded per element type).
// base: KV plane (f32 or mg_attn_blk_* blocks, defined in the attention stem) read; idx: FLOAT index, 4-aligned and inside one 32-float block.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_kv_ld4(const float* base, size_t idx) { return *(const float4*)(base + idx); }

// q8_0 overload of mg_kv_ld4: dequantises 4 floats from the 32-float block holding idx.
// base: q8_0 KV plane read; idx: FLOAT index, 4-aligned and inside one 32-float block.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_kv_ld4(const mg_attn_blk_q8_0* base, size_t idx) { return mg_attn_dequant4(base + (idx >> 5), (int)(idx & 31)); }

// q4_1 overload of mg_kv_ld4: dequantises 4 floats from the 32-float block holding idx.
// base: q4_1 KV plane read; idx: FLOAT index, 4-aligned and inside one 32-float block.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_kv_ld4(const mg_attn_blk_q4_1* base, size_t idx) { return mg_attn_dequant4(base + (idx >> 5), (int)(idx & 31)); }

// Offsets a KV plane pointer by a float count, in units of the element type (overloaded per element type).
// p: KV plane base; floats: offset in floats (a multiple of 32 for block types).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ const float* mg_kv_at(const float* p, size_t floats) { return p + floats; }

// q8_0 overload of mg_kv_at: advances by floats / 32 blocks.
// p: q8_0 KV plane base; floats: offset in floats, a multiple of 32.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ const mg_attn_blk_q8_0* mg_kv_at(const mg_attn_blk_q8_0* p, size_t floats) { return p + (floats >> 5); }

// q4_1 overload of mg_kv_at: advances by floats / 32 blocks.
// p: q4_1 KV plane base; floats: offset in floats, a multiple of 32.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ const mg_attn_blk_q4_1* mg_kv_at(const mg_attn_blk_q4_1* p, size_t floats) { return p + (floats >> 5); }

// Flash attention core on WMMA for one wave: 16*RT query rows of one head, keys 16 at a time, online softmax, fp32 output accumulator.
// qTile: query rows (row r at qTile + r*qRowStride, hd floats) read; kBase, vBase: key/value planes (slot s at base + s*kStride) read; outTile: output rows at outRowStride write; nRows: valid rows; rowPos: per-row positions or null; P: mask/window/softcap/ring parameters; sQ, sV: shared f16 tiles.
// Launch: called by a 32-thread block; NT = V tiles in LDS, RT = row tiles per wave, KT = f32 or quantised KV block type.
template <int NT, int RT, typename KT>
__device__ __forceinline__ void mg_attn_tile_wmma_t(
    const float* qTile, int qRowStride, const KT* kBase, const KT* vBase, int kStride,
    float* outTile, int outRowStride, int nRows, const int* rowPos, const MgAttnParams& P,
    _Float16* sQ, _Float16* sV
) {
    const int lane = (int)threadIdx.x;
    const int hd = P.hd, hdPad = P.hdPad;
    const int QS = hdPad + 8;

    for (int idx = lane; idx < 16 * RT * (hdPad >> 2); idx += 32) {
        int r = idx / (hdPad >> 2), d4 = idx - r * (hdPad >> 2);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < nRows && d4 * 4 < hd) v = *(const float4*)(qTile + (size_t)r * (size_t)qRowStride + (size_t)d4 * 4);
        _Float16* dst = sQ + r * QS + d4 * 4;
        dst[0] = (_Float16)v.x; dst[1] = (_Float16)v.y; dst[2] = (_Float16)v.z; dst[3] = (_Float16)v.w;
    }

    int rowLen[RT], rowStart[RT];
    int kmin = 0x7fffffff, kmax = 0;
#pragma unroll
    for (int rt = 0; rt < RT; rt++) {
        int r = rt * 16 + (lane & 15);
        if (P.segs) {
            if (r < nRows) mg_attn_seg_range(P, P.rowBase + r, &rowStart[rt], &rowLen[rt]);
            else { rowStart[rt] = 0; rowLen[rt] = 0; }
        } else if (P.dense) {
            rowStart[rt] = 0;
            rowLen[rt] = (r < nRows) ? (P.causal ? min(P.seqKV, P.rowBase + r + 1) : P.seqKV) : 0;
        } else {
            int pos = (r < nRows) ? rowPos[r] : -1;
            rowLen[rt] = pos + 1;
            rowStart[rt] = (P.windowSize > 0 && rowLen[rt] > P.windowSize) ? (rowLen[rt] - P.windowSize) : 0;
        }
    }
    for (int r = 0; r < nRows; r++) {
        int len, st;
        if (P.segs) {
            mg_attn_seg_range(P, P.rowBase + r, &st, &len);
        } else if (P.dense) {
            st = 0;
            len = P.causal ? min(P.seqKV, P.rowBase + r + 1) : P.seqKV;
        } else {
            len = rowPos[r] + 1;
            st = (P.windowSize > 0 && len > P.windowSize) ? (len - P.windowSize) : 0;
        }
        kmin = min(kmin, st);
        kmax = max(kmax, len);
    }
    if (kmin > kmax) kmin = kmax;
    __syncthreads();

    const bool slotMap = (!P.dense) && P.ring > 0u;
    const int ringLen = (int)P.ring;
    for (int od0 = 0; od0 < hd; od0 += MG_FAW_OD) {
        const int odn = min(MG_FAW_OD, hd - od0);
        const int odnPad = (odn + 15) & ~15;
        mg_v8f acc[RT][NT];
#pragma unroll
        for (int rt = 0; rt < RT; rt++) {
#pragma unroll
            for (int t = 0; t < NT; t++) acc[rt][t] = (mg_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
        float m[RT], l[RT];
#pragma unroll
        for (int rt = 0; rt < RT; rt++) { m[rt] = -INFINITY; l[rt] = 0.f; }

        for (int s0 = kmin; s0 < kmax; s0 += 16) {
            const int ks = s0 + (lane & 15);
            const bool kvalid = ks < kmax;
            const int kslot = slotMap ? (ks % ringLen) : ks;
            const size_t kRowIdx = (size_t)kslot * (size_t)kStride + (size_t)(lane >> 4) * 8;
            mg_v8f S[RT];
#pragma unroll
            for (int rt = 0; rt < RT; rt++) S[rt] = (mg_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int dc = 0; dc < (hdPad >> 4); dc++) {
                mg_v8h kf = (mg_v8h){(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                if (kvalid && dc * 16 + (lane >> 4) * 8 < hd) {
                    float4 k0 = mg_kv_ld4(kBase, kRowIdx + (size_t)dc * 16);
                    float4 k1 = mg_kv_ld4(kBase, kRowIdx + (size_t)dc * 16 + 4);
                    kf[0] = (_Float16)k0.x; kf[1] = (_Float16)k0.y; kf[2] = (_Float16)k0.z; kf[3] = (_Float16)k0.w;
                    kf[4] = (_Float16)k1.x; kf[5] = (_Float16)k1.y; kf[6] = (_Float16)k1.z; kf[7] = (_Float16)k1.w;
                }
#pragma unroll
                for (int rt = 0; rt < RT; rt++) {
                    mg_v8h qb = *(const mg_v8h*)(sQ + (rt * 16 + (lane & 15)) * QS + dc * 16 + (lane >> 4) * 8);
                    S[rt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qb, S[rt]);
                }
            }
            mg_v8h pa[RT];
            float alphaR[RT];
            bool changed = false;
#pragma unroll
            for (int rt = 0; rt < RT; rt++) {
                float sc[8];
                float tmax = -INFINITY;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int key = s0 + (lane >> 4) * 8 + i;
                    float x = S[rt][i] * P.scale;
                    if (P.softcap > 0.0f) x = P.softcap * tanhf(x / P.softcap);
                    if (key < rowStart[rt] || key >= rowLen[rt]) x = -INFINITY;
                    sc[i] = x;
                    tmax = fmaxf(tmax, x);
                }
                tmax = fmaxf(tmax, __shfl_xor(tmax, 16));
                float mn = fmaxf(m[rt], tmax);
                float alpha = (mn == -INFINITY) ? 1.0f : __expf(m[rt] - mn);
                changed |= (alpha != 1.0f);
                alphaR[rt] = alpha;
                m[rt] = mn;
                float psum = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    float p = (sc[i] == -INFINITY) ? 0.0f : __expf(sc[i] - mn);
                    psum += p;
                    pa[rt][i] = (_Float16)p;
                }
                l[rt] = l[rt] * alpha + psum;
            }
            if (__any(changed)) {
#pragma unroll
                for (int rt = 0; rt < RT; rt++) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        float a = __shfl(alphaR[rt], (lane >> 4) * 8 + i);
#pragma unroll
                        for (int t = 0; t < NT; t++) acc[rt][t][i] *= a;
                    }
                }
            }
            for (int idx = lane; idx < 16 * (odnPad >> 2); idx += 32) {
                int key = idx / (odnPad >> 2), d4 = idx - key * (odnPad >> 2);
                int s = s0 + key;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (s < kmax && d4 * 4 < odn) {
                    int slot = slotMap ? (s % ringLen) : s;
                    v = mg_kv_ld4(vBase, (size_t)slot * (size_t)kStride + (size_t)od0 + (size_t)d4 * 4);
                }
                _Float16* dst = sV + (d4 * 4) * MG_FAW_VS + key;
                dst[0] = (_Float16)v.x; dst[MG_FAW_VS] = (_Float16)v.y;
                dst[2 * MG_FAW_VS] = (_Float16)v.z; dst[3 * MG_FAW_VS] = (_Float16)v.w;
            }
            __syncthreads();
#pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t * 16 < odn) {
                    mg_v8h vb = *(const mg_v8h*)(sV + (t * 16 + (lane & 15)) * MG_FAW_VS + (lane >> 4) * 8);
#pragma unroll
                    for (int rt = 0; rt < RT; rt++) acc[rt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa[rt], vb, acc[rt][t]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int rt = 0; rt < RT; rt++) {
            float lsum = l[rt] + __shfl_xor(l[rt], 16);
            float sinkScale = 1.0f;
            if (P.hasSink) {
                const float mrow = m[rt];
                const float mm = fmaxf(mrow, P.sinkVal);
                sinkScale = (mrow == -INFINITY) ? 0.0f : __expf(mrow - mm);
                lsum = lsum * sinkScale + __expf(P.sinkVal - mm);
            }
            float invQ = (lsum > 0.0f) ? (sinkScale / lsum) : 1.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float inv = __shfl(invQ, (lane >> 4) * 8 + i);
                int r = rt * 16 + (lane >> 4) * 8 + i;
                if (r >= nRows) continue;
                float* outRow = outTile + (size_t)r * (size_t)outRowStride + (size_t)od0;
#pragma unroll
                for (int t = 0; t < NT; t++) {
                    int d = t * 16 + (lane & 15);
                    if (d < odn) outRow[d] = acc[rt][t][i] * inv;
                }
            }
        }
    }
}

// Batched-prefill flash attention entry: one wave handles 16 consecutive query rows of one sequence and one head (cache mode, optional learned sink).
// q: query rows read; kCache, vCache: KV planes of type KT read; out: output rows write; state: runtime state words (maxSeqLen at 1, per-sequence KV size at 12); B: total rows; T: rows per sequence (multiple of 16); nHeads, nKVHeads, hd: head geometry; windowSize, scale, softcap, ring: mask parameters; seqPos: per-row positions; sQ, sV: shared f16 tiles; sinks: [nHeads] f32 or null.
// Launch: (B/16, nHeads) blocks of 32 threads.
template <int NT, typename KT>
__device__ __forceinline__ void mg_flash_prefill_wmma(
    const float* q, const KT* kCache, const KT* vCache, float* out,
    const unsigned int* state, int B, int T, int nHeads, int nKVHeads, int hd,
    int windowSize, float scale, float softcap, unsigned int ring, const int* seqPos,
    _Float16* sQ, _Float16* sV, const float* sinks = nullptr
) {
    const int bt0 = (int)blockIdx.x * 16;
    const int h = (int)blockIdx.y;
    if (bt0 >= B) return;
    const int gqa = (nKVHeads > 0) ? (nHeads / nKVHeads) : 1;
    const int kvHead = h / (gqa > 0 ? gqa : 1);
    const int b = bt0 / T;
    size_t perSeqKV = (size_t)state[12];
    const unsigned int maxSeqLen = state[1];
    if (perSeqKV == 0) perSeqKV = (size_t)nKVHeads * (size_t)maxSeqLen * (size_t)hd;
    const size_t headSlots = (ring != 0u) ? (size_t)ring : (size_t)maxSeqLen;
    const size_t kvBase = (size_t)b * perSeqKV + ((size_t)kvHead * headSlots) * (size_t)hd;

    __shared__ int sPos[16];
    const int nRows = min(16, B - bt0);
    if (threadIdx.x < 16) sPos[threadIdx.x] = (threadIdx.x < nRows) ? (seqPos ? seqPos[bt0 + threadIdx.x] : (int)state[0]) : -1;
    __syncthreads();

    MgAttnParams P;
    P.hd = hd; P.hdPad = (hd + 15) & ~15; P.scale = scale; P.softcap = softcap;
    P.windowSize = windowSize; P.ring = ring; P.dense = false; P.causal = false; P.seqKV = 0; P.rowBase = 0; P.segs = nullptr; P.numSegs = 0;
    P.hasSink = (sinks != nullptr);
    P.sinkVal = (sinks != nullptr) ? sinks[h] : 0.0f;
    mg_attn_tile_wmma_t<NT, 1>(q + ((size_t)bt0 * (size_t)nHeads + (size_t)h) * (size_t)hd, nHeads * hd,
        mg_kv_at(kCache, kvBase), mg_kv_at(vCache, kvBase), hd,
        out + ((size_t)bt0 * (size_t)nHeads + (size_t)h) * (size_t)hd, nHeads * hd, nRows, sPos, P, sQ, sV);
}


// Segmented dense attention (Qwen2.5-VL vision windows): rows queryStart.. attend to their own [segs[w], segs[w+1]) key range.
// q, k, v: [numTokens, nHeads*hd] f32 read; segs: [numSegs + 1] i32 read; out: [numTokens, nHeads*hd] f32 write; numSegs, numTokens, nHeads, hd: geometry; scale: softmax scale; queryStart, queryCount: query row range; sQ, sV: shared f16 tiles.
// Launch: (ceil(queryCount / (16*RT)), nHeads) blocks of 32 threads.
template <int NT, int RT>
__device__ __forceinline__ void mg_attn_segments_wmma(
    const float* q, const float* k, const float* v, const int* segs, float* out,
    int numSegs, int numTokens, int nHeads, int hd, float scale, int queryStart, int queryCount,
    _Float16* sQ, _Float16* sV
) {
    const int rel0 = (int)blockIdx.x * 16 * RT;
    const int h = (int)blockIdx.y;
    if (rel0 >= queryCount) return;
    const int r0 = queryStart + rel0;
    const int E = nHeads * hd;
    MgAttnParams P;
    P.hd = hd; P.hdPad = (hd + 15) & ~15; P.scale = scale; P.softcap = 0.f;
    P.windowSize = 0; P.ring = 0u; P.dense = true; P.causal = false; P.seqKV = numTokens; P.rowBase = r0;
    P.segs = segs; P.numSegs = numSegs;
    mg_attn_tile_wmma_t<NT, RT>(q + (size_t)r0 * (size_t)E + (size_t)h * (size_t)hd, E,
        k + (size_t)h * (size_t)hd, v + (size_t)h * (size_t)hd, E,
        out + (size_t)r0 * (size_t)E + (size_t)h * (size_t)hd, E, min(16 * RT, queryCount - rel0), nullptr, P, sQ, sV);
}

// Defines, for one head-width class SUF, windowed_attention_wmma_<SUF>_kernel and flash_prefill_wmma_<SUF>[_q8_0|_q4_1]_icb_kernel (f32, q8_0 and q4_1 KV caches).
// SUF: class suffix; HDMAX: widest head dim; NTV: V tiles in LDS; RTV: row tiles per wave. Windowed args: q, k, v, segs, out, numSegs, numTokens, nHeads, headDim, scale, queryStart, queryCount; prefill ICB args: q, kCache, vCache, out, state, scalars as const T* p<Name>, seqPos.
// Launch: 32-thread blocks; windowed grid = (ceil(queryCount/(16*RTV)), nHeads); prefill grid = (B/16, nHeads).
// One kernel per head-width class, each with exactly the LDS it needs (a single kernel sized
// for 512-wide heads left ~1 wave per compute unit resident). core/engine/compile picks the class
// from the head dim: backend.FlashPrefillWMMAKernel / WindowedAttentionWMMAKernel.
#define MG_ATTN_CLASS_KERNELS(SUF, HDMAX, NTV, RTV) \
extern "C" __global__ void windowed_attention_wmma_##SUF##_kernel( \
    const float* q, const float* k, const float* v, const int* segs, float* out, \
    int numSegs, int numTokens, int nHeads, int headDim, float scale, int queryStart, int queryCount \
) { \
    __shared__ _Float16 sQ[16 * (RTV) * ((HDMAX) + 8)]; \
    __shared__ _Float16 sV[(NTV) * 16 * MG_FAW_VS]; \
    mg_attn_segments_wmma<NTV, RTV>(q, k, v, segs, out, numSegs, numTokens, nHeads, headDim, scale, queryStart, queryCount, sQ, sV); \
} \
extern "C" __global__ void flash_prefill_wmma_##SUF##_icb_kernel( \
    const float* q, const float* kCache, const float* vCache, float* out, \
    const unsigned int* state, \
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim, \
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircular, \
    const unsigned int* pRowsPerSeq, const int* seqPos \
) { \
    __shared__ _Float16 sQ[16 * ((HDMAX) + 8)]; \
    __shared__ _Float16 sV[(NTV) * 16 * MG_FAW_VS]; \
    mg_flash_prefill_wmma<NTV, float>(q, kCache, vCache, out, state, (int)*pB, (int)*pRowsPerSeq, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, \
        (int)*pWindowSize, *pScale, *pSoftcap, *pCircular, seqPos, sQ, sV); \
} \
extern "C" __global__ void flash_prefill_wmma_##SUF##_q8_0_icb_kernel( \
    const float* q, const mg_attn_blk_q8_0* kCache, const mg_attn_blk_q8_0* vCache, float* out, \
    const unsigned int* state, \
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim, \
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircular, \
    const unsigned int* pRowsPerSeq, const int* seqPos \
) { \
    __shared__ _Float16 sQ[16 * ((HDMAX) + 8)]; \
    __shared__ _Float16 sV[(NTV) * 16 * MG_FAW_VS]; \
    mg_flash_prefill_wmma<NTV, mg_attn_blk_q8_0>(q, kCache, vCache, out, state, (int)*pB, (int)*pRowsPerSeq, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, \
        (int)*pWindowSize, *pScale, *pSoftcap, *pCircular, seqPos, sQ, sV); \
} \
extern "C" __global__ void flash_prefill_wmma_##SUF##_q4_1_icb_kernel( \
    const float* q, const mg_attn_blk_q4_1* kCache, const mg_attn_blk_q4_1* vCache, float* out, \
    const unsigned int* state, \
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim, \
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircular, \
    const unsigned int* pRowsPerSeq, const int* seqPos \
) { \
    __shared__ _Float16 sQ[16 * ((HDMAX) + 8)]; \
    __shared__ _Float16 sV[(NTV) * 16 * MG_FAW_VS]; \
    mg_flash_prefill_wmma<NTV, mg_attn_blk_q4_1>(q, kCache, vCache, out, state, (int)*pB, (int)*pRowsPerSeq, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, \
        (int)*pWindowSize, *pScale, *pSoftcap, *pCircular, seqPos, sQ, sV); \
}
#endif

// ICB twin of mg_conv2d_wmma. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>; a no-op on non-gfx12 targets.
// in: [batch, inChan, inH, inW] f32 read; weight: [outChan, inChan*kH*kW] f32 read; bias: [outChan] f32 read; out: [batch, outChan, outH, outW] f32 write; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry as scalar pointers.
// Launch: (ceil(outH*outW/64), ceil(outChan/256), batch) blocks of 256 threads.
extern "C" __global__ void conv2d_wmma_icb_kernel(
    const float* in, const float* weight, const float* bias, float* out,
    const int* pBatch, const int* pInChan, const int* pOutChan, const int* pInH, const int* pInW,
    const int* pKH, const int* pKW, const int* pSH, const int* pSW, const int* pH, const int* pW
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    mg_conv2d_wmma(in, weight, bias, out, *pBatch, *pInChan, *pOutChan, *pInH, *pInW, *pKH, *pKW, *pSH, *pSW, *pH, *pW);
#endif
}


// Tiled GEMM against dense or quantised weights: out[M,N] = inMat[M,K] @ W[N,K]^T; dispatches to the WMMA path on gfx12 and the scalar path elsewhere.
// inMat: [batchM, inDim] f32 read; matW: [outDim, inDim] quantised bytes read; outMat: [batchM, outDim] f32 write; batchM, inDim, outDim: shape; quantType: 0 fp32, 1 fp16, 2 Q4_K, 3 Q8_0, 5 BF16, 7 Q4_0, 8 PQ2_0, 9 Q4_1, 13 Q5_K, 14 Q6_K.
// Launch: see mg_gemm_mma_scalar / mg_gemm_mma_wmma.
__device__ __forceinline__ void mg_gemm_mma(
    const float* inMat,
    const unsigned char* matW,
    float* outMat,
    int batchM, int inDim, int outDim, int quantType
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    mg_gemm_mma_wmma(inMat, matW, outMat, batchM, inDim, outDim, quantType);
#else
    mg_gemm_mma_scalar(inMat, matW, outMat, batchM, inDim, outDim, quantType);
#endif
}

// Tiled GEMM against dense or quantised weight rows (eager launch).
// inMat: [batchM, inDim] f32 read; matW: quantised weights read; outMat: [batchM, outDim] f32 write; batchM, inDim, outDim: shape; quantType: weight format id.
// Launch: see mg_gemm_mma.
extern "C" __global__ void gemm_mma_kernel(
    const float* inMat,
    const unsigned char* matW,
    float* outMat,
    unsigned int batchM,
    unsigned int inDim,
    unsigned int outDim,
    unsigned int quantType
) {
    mg_gemm_mma(inMat, matW, outMat, (int)batchM, (int)inDim, (int)outDim, (int)quantType);
}

// ICB twin of gemm_mma_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inMat: [batchM, inDim] f32 read; matW: quantised weights read; outMat: [batchM, outDim] f32 write; pBatchM, pInDim, pOutDim, pQuantType: shape and weight format id.
// Launch: see mg_gemm_mma.
extern "C" __global__ void gemm_mma_icb_kernel(
    const float* inMat,
    const unsigned char* matW,
    float* outMat,
    const unsigned int* pBatchM,
    const unsigned int* pInDim,
    const unsigned int* pOutDim,
    const unsigned int* pQuantType
) {
    mg_gemm_mma(inMat, matW, outMat, (int)*pBatchM, (int)*pInDim, (int)*pOutDim, (int)*pQuantType);
}




// ple_update_batched_kernel computes, for every (position, layer), a pleDim-wide slice of
// hidden[pos] . W^T (W = [numLayers*pleDim, hiddenDim] fp32) with one dot product per output:
// during prefill that re-reads the 110 MB projection for every prompt token (14% of a Gemma-4
// prefill). As a GEMM the projection is read once per 256 positions. Two kernels replace it
// for programs that carry whole prefill tiles:
//   ple_proj_wmma_icb_kernel   raw projection (x projScale) straight into the final
//                              [layer][position][pleDim] layout, on the matrix units;
//   ple_finish_icb_kernel      per (layer, position): RMS-normalise the slice, scale by gamma,
//                              add the dequantised token-embedding slice, x 1/sqrt(2).
// Rows come from VMRuntimeState.ActiveBatchSize (word 3) exactly as in the original kernel.
#if defined(__gfx1200__) || defined(__gfx1201__)
// Gemma-4 per-layer-embedding projection as a WMMA GEMM: out[layer][position][pleDim] = projScale * (hidden[position] . W^T); the projection is read once per 256 positions instead of once per token. No-op on non-gfx12 targets.
// inA: [batch, dimK] f32 hidden rows read; projW: [dimM*dimN, dimK] f32 read; out: [dimM, batch, dimN] f32 write; dStatePtr: runtime state words (batch = word 3, 1 when null); pDimM, pDimN, pDimK: layers, pleDim, hidden size; pProjScale: scale on the projection.
// Launch: (ceil(dimM*dimN/64), row-tile blocks strided over grid.y) blocks of 256 threads.
extern "C" __global__ void ple_proj_wmma_icb_kernel(
    const float* inA, const float* projW, float* out, const unsigned int* dStatePtr,
    const unsigned int* pDimM, const unsigned int* pDimN, const unsigned int* pDimK, const float* pProjScale
) {
    const int dimM = (int)*pDimM, dimN = (int)*pDimN, dimK = (int)*pDimK;
    const float projScale = *pProjScale;
    const int batch = dStatePtr ? (int)(((const volatile unsigned int*)dStatePtr)[3]) : 1;
    const int totalN = dimM * dimN;
    __shared__ _Float16 sw[MG_MMA_NR0 * MG_WMMA_STRIDE] __attribute__((aligned(16)));
    __shared__ _Float16 sx[MG_WMMA_MROWS * MG_WMMA_STRIDE] __attribute__((aligned(16)));
    const int numSB = (dimK + 255) / 256;
    const int nBase = (int)blockIdx.x * MG_MMA_NR0;
    const unsigned int lid = threadIdx.x;
    const int lane = (int)(lid & 31u);
    const int wave = (int)(lid >> 5);
    const bool vec4 = ((dimK & 3) == 0);
    const int nGroups = numSB * 8;

    for (int mBase = (int)blockIdx.y * MG_WMMA_MROWS; mBase < batch; mBase += (int)gridDim.y * MG_WMMA_MROWS) {
        mg_v8f acc[2][4];
#pragma unroll
        for (int a = 0; a < 2; a++) {
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][c] = (mg_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
        float wv[8];
        float av[32];
        mg_wmma_fetch(inA, (const unsigned char*)projW, wv, av, 0, nBase, mBase, batch, dimK, totalN, 0, numSB, lid, vec4);
        mg_wmma_store_tiles(sw, sx, wv, av, lid);
        __syncthreads();
        for (int grp = 0; grp < nGroups; grp++) {
            bool more = (grp + 1) < nGroups;
            if (more) mg_wmma_fetch(inA, (const unsigned char*)projW, wv, av, grp + 1, nBase, mBase, batch, dimK, totalN, 0, numSB, lid, vec4);
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                int kOff = ks * 16 + (lane >> 4) * 8;
                mg_v8h a0 = *(const mg_v8h*)(sx + (wave * 32 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
                mg_v8h a1 = *(const mg_v8h*)(sx + (wave * 32 + 16 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
#pragma unroll
                for (int nf = 0; nf < 4; nf++) {
                    mg_v8h bb = *(const mg_v8h*)(sw + (nf * 16 + (lane & 15)) * MG_WMMA_STRIDE + kOff);
                    acc[0][nf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bb, acc[0][nf]);
                    acc[1][nf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bb, acc[1][nf]);
                }
            }
            __syncthreads();
            if (more) mg_wmma_store_tiles(sw, sx, wv, av, lid);
            __syncthreads();
        }
#pragma unroll
        for (int mf = 0; mf < 2; mf++) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                int m = mBase + wave * 32 + mf * 16 + (lane >> 4) * 8 + i;
                if (m >= batch) continue;
#pragma unroll
                for (int nf = 0; nf < 4; nf++) {
                    int n = nBase + nf * 16 + (lane & 15);
                    if (n < totalN) {
                        int layer = n / dimN, pe = n - layer * dimN;
                        out[((size_t)layer * (size_t)batch + (size_t)m) * (size_t)dimN + (size_t)pe] = acc[mf][nf][i] * projScale;
                    }
                }
            }
        }
        __syncthreads();
    }
}
#else
// Empty stub of ple_proj_wmma_icb_kernel for non-gfx12 targets, so the module symbol exists.
// Same parameters as the gfx12 build above; all unused.
// Launch: as the gfx12 build; does nothing.
extern "C" __global__ void ple_proj_wmma_icb_kernel(
    const float* inA, const float* projW, float* out, const unsigned int* dStatePtr,
    const unsigned int* pDimM, const unsigned int* pDimN, const unsigned int* pDimK, const float* pProjScale
) {}
#endif

// Gemma-4 per-layer-embedding finish: per (layer, position) RMS-normalises the projected slice, scales by gamma, adds the dequantised token-embedding slice times sqrt(pleDim) and multiplies by 1/sqrt(2).
// tokIds: [batch] i32 read; pleEmbdPtr: token-embedding rows (type in flags & 0xFF) read or null; pleProjNormPtr: [pleDim] f32 gamma or null; out: [dimM, batch, dimN] f32 read/write; dStatePtr: runtime state words (batch = word 3); pDimM, pDimN: layers, pleDim; pFlags: embedding quant type in the low byte.
// Launch: (layers, batch rows strided over grid.y) blocks of 256 threads.
extern "C" __global__ void ple_finish_icb_kernel(
    const int* tokIds, const unsigned char* pleEmbdPtr, const float* pleProjNormPtr, float* out,
    const unsigned int* dStatePtr,
    const unsigned int* pDimM, const unsigned int* pDimN, const unsigned int* pFlags
) {
    const int dimM = (int)*pDimM, dimN = (int)*pDimN;
    const unsigned int flags = *pFlags;
    const int batch = dStatePtr ? (int)(((const volatile unsigned int*)dStatePtr)[3]) : 1;
    const int totalElements = dimM * dimN;
    const float invSqrt2 = 0.7071067811865475f;
    const float tokScale = sqrtf((float)dimN);
    const int layer = (int)blockIdx.x;
    __shared__ float sRed[8];
    for (int tokIdx = (int)blockIdx.y; tokIdx < batch; tokIdx += (int)gridDim.y) {
        int curTok = (tokIds != nullptr) ? tokIds[tokIdx] : 0;
        if (curTok < 0 || curTok >= 262144) curTok = 0;
        float* slice = out + ((size_t)layer * (size_t)batch + (size_t)tokIdx) * (size_t)dimN;
        float sumSq = 0.0f;
        for (int pe = (int)threadIdx.x; pe < dimN; pe += (int)blockDim.x) {
            float v = slice[pe];
            sumSq += v * v;
        }
        sumSq = mg_nn_wave_sum_all(sumSq);
        if ((threadIdx.x & 31u) == 0u) sRed[threadIdx.x >> 5] = sumSq;
        __syncthreads();
        float total = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) total += sRed[w];
        const float invScale = rsqrtf(total / (float)dimN + 1e-6f);
        for (int pe = (int)threadIdx.x; pe < dimN; pe += (int)blockDim.x) {
            int globalElem = layer * dimN + pe;
            float gamma = (pleProjNormPtr != nullptr) ? pleProjNormPtr[pe] : 1.0f;
            float normedProj = slice[pe] * invScale * gamma;
            float tokVal = 0.0f;
            if (pleEmbdPtr != nullptr) {
                unsigned int qType = flags & 0xFF;
                if (qType == 2 || qType == 12) {
                    int numSB = (totalElements + 255) / 256;
                    const unsigned char* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 144);
                    tokVal = mg_ple_q4k_weight(rowPtr + (globalElem / 256) * 144, globalElem % 256);
                } else if (qType == 6 || qType == 13) {
                    int numSB = (totalElements + 255) / 256;
                    const unsigned char* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 176);
                    tokVal = mg_ple_q5k_weight(rowPtr + (globalElem / 256) * 176, globalElem % 256);
                } else if (qType == 4 || qType == 14) {
                    int numSB = (totalElements + 255) / 256;
                    const unsigned char* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 210);
                    tokVal = mg_ple_q6k_weight(rowPtr + (globalElem / 256) * 210, globalElem % 256);
                } else if (qType == 3 || qType == 8) { // Q8_0: rows of totalElements/32 blocks of 34 B (fp16 scale + 32 int8); totalElements is a multiple of 32
                    const unsigned char* bp = pleEmbdPtr + (size_t)curTok * (size_t)(totalElements / 32) * 34 + (size_t)(globalElem / 32) * 34;
                    tokVal = (float)(signed char)bp[2 + (globalElem % 32)] * mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
                } else if (qType == 5 || qType == 30) {
                    const unsigned short* rowPtr = (const unsigned short*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                    tokVal = __uint_as_float((unsigned int)rowPtr[globalElem] << 16);
                } else if (qType == 1) {
                    const unsigned short* rowPtr = (const unsigned short*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                    tokVal = mg_half_to_float(rowPtr[globalElem]);
                } else {
                    const float* rowPtr = (const float*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                    tokVal = rowPtr[globalElem];
                }
            }
            slice[pe] = (normedProj + tokVal * tokScale) * invSqrt2;
        }
        __syncthreads();
    }
}


// Defines flash_prefill_wmma_<SUF>_sink[_q8_0|_q4_1]_icb_kernel: the prefill kernels plus a `sinks` [nHeads] f32 buffer after `state`.
// SUF: class suffix; HDMAX: widest head dim; NTV: V tiles in LDS; arguments as the MG_ATTN_CLASS_KERNELS prefill kernels plus sinks.
// Launch: 32-thread blocks, grid = (B/16, nHeads).
#define MG_ATTN_SINK_KERNELS(SUF, HDMAX, NTV) \
extern "C" __global__ void flash_prefill_wmma_##SUF##_sink_icb_kernel( \
    const float* q, const float* kCache, const float* vCache, float* out, \
    const unsigned int* state, const float* sinks, \
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim, \
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircular, \
    const unsigned int* pRowsPerSeq, const int* seqPos \
) { \
    __shared__ _Float16 sQ[16 * ((HDMAX) + 8)]; \
    __shared__ _Float16 sV[(NTV) * 16 * MG_FAW_VS]; \
    mg_flash_prefill_wmma<NTV, float>(q, kCache, vCache, out, state, (int)*pB, (int)*pRowsPerSeq, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, \
        (int)*pWindowSize, *pScale, *pSoftcap, *pCircular, seqPos, sQ, sV, sinks); \
} \
extern "C" __global__ void flash_prefill_wmma_##SUF##_sink_q8_0_icb_kernel( \
    const float* q, const mg_attn_blk_q8_0* kCache, const mg_attn_blk_q8_0* vCache, float* out, \
    const unsigned int* state, const float* sinks, \
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim, \
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircular, \
    const unsigned int* pRowsPerSeq, const int* seqPos \
) { \
    __shared__ _Float16 sQ[16 * ((HDMAX) + 8)]; \
    __shared__ _Float16 sV[(NTV) * 16 * MG_FAW_VS]; \
    mg_flash_prefill_wmma<NTV, mg_attn_blk_q8_0>(q, kCache, vCache, out, state, (int)*pB, (int)*pRowsPerSeq, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, \
        (int)*pWindowSize, *pScale, *pSoftcap, *pCircular, seqPos, sQ, sV, sinks); \
} \
extern "C" __global__ void flash_prefill_wmma_##SUF##_sink_q4_1_icb_kernel( \
    const float* q, const mg_attn_blk_q4_1* kCache, const mg_attn_blk_q4_1* vCache, float* out, \
    const unsigned int* state, const float* sinks, \
    const unsigned int* pB, const unsigned int* pNHeads, const unsigned int* pNKVHeads, const unsigned int* pHeadDim, \
    const unsigned int* pWindowSize, const float* pScale, const float* pSoftcap, const unsigned int* pCircular, \
    const unsigned int* pRowsPerSeq, const int* seqPos \
) { \
    __shared__ _Float16 sQ[16 * ((HDMAX) + 8)]; \
    __shared__ _Float16 sV[(NTV) * 16 * MG_FAW_VS]; \
    mg_flash_prefill_wmma<NTV, mg_attn_blk_q4_1>(q, kCache, vCache, out, state, (int)*pB, (int)*pRowsPerSeq, (int)*pNHeads, (int)*pNKVHeads, (int)*pHeadDim, \
        (int)*pWindowSize, *pScale, *pSoftcap, *pCircular, seqPos, sQ, sV, sinks); \
}

#if defined(__gfx1200__) || defined(__gfx1201__)
MG_ATTN_CLASS_KERNELS(h48, 48, 3, 2)
MG_ATTN_CLASS_KERNELS(h80, 80, 5, 2)
MG_ATTN_CLASS_KERNELS(h128, 128, 8, 1)
MG_ATTN_CLASS_KERNELS(h256, 256, 16, 1)
MG_ATTN_CLASS_KERNELS(h512, 512, 16, 1)
MG_ATTN_SINK_KERNELS(h128, 128, 8)
#endif

#endif // MATMUL_HIP
