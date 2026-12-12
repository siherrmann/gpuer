#include <metal_stdlib>
using namespace metal;

// Alpha/beta epilogue of the Gemm fallback: C[r,c] = alpha * tmp[r,c] + beta * C[r,c]; with beta 0, C is not read, so a NaN
// there does not reach the result.
// tmp: [M, N] f32 read; C: [M, ldc] f32 read-write; M, N: shape; ldc: row stride of C; alpha, beta: scales.
// Launch: 2D grid covering M x N (x = row, y = column).
kernel void gemm_axpby_kernel(
    device const float* tmp [[buffer(0)]],
    device float* C [[buffer(1)]],
    constant int32_t& M [[buffer(2)]],
    constant int32_t& N [[buffer(3)]],
    constant int32_t& ldc [[buffer(4)]],
    constant float& alpha [[buffer(5)]],
    constant float& beta [[buffer(6)]],
    uint2 id [[thread_position_in_grid]]
) {
    if (id.x >= (uint)M || id.y >= (uint)N) return;
    size_t ci = (size_t)id.x * (size_t)ldc + id.y;
    C[ci] = alpha * tmp[(size_t)id.x * (size_t)N + id.y] + (beta != 0.0f ? beta * C[ci] : 0.0f);
}

// Tile edge (threads per side and elements per K tile) of mg_matmul_tiled; threadgroups are TILE x TILE.
constant int MG_MATMUL_TILE = 16;

// Threadgroup-tiled fp32 GEMM body (backs MatMulCustom, any transA/transB and strides): stages TILE x TILE blocks of A and B in threadgroup memory per K tile.
// A: [M,K] (or [K,M] when transA) f32 read; B: [K,N] (or [N,K] when transB) f32 read; C: [M,N] f32 write; M, N, K: shape; transA, transB: transpose flags; lda, ldb, ldc: row strides; tid: thread in threadgroup; tgId: threadgroup index; As, Bs: threadgroup tiles of MG_MATMUL_TILE^2 floats.
// Launch: (ceil(M/16), ceil(N/16)) threadgroups of 16x16 threads (MG_MATMUL_TILE); x = row, y = column.
inline void mg_matmul_tiled(
    device const float* A,
    device const float* B,
    device float* C,
    int M,
    int N,
    int K,
    int transA,
    int transB,
    int lda,
    int ldb,
    int ldc,
    uint2 tid,
    uint2 tgId,
    threadgroup float* As,
    threadgroup float* Bs
) {
    int row = tgId.x * MG_MATMUL_TILE + int(tid.x);
    int col = tgId.y * MG_MATMUL_TILE + int(tid.y);

    float sum = 0.0f;
    int numTiles = (K + MG_MATMUL_TILE - 1) / MG_MATMUL_TILE;
    for (int t = 0; t < numTiles; t++) {
        int aCol = t * MG_MATMUL_TILE + int(tid.y);
        int bRow = t * MG_MATMUL_TILE + int(tid.x);

        float aVal = 0.0f;
        if (row < M && aCol < K) {
            aVal = transA ? A[aCol * lda + row] : A[row * lda + aCol];
        }
        As[tid.x * MG_MATMUL_TILE + tid.y] = aVal;

        float bVal = 0.0f;
        if (col < N && bRow < K) {
            bVal = transB ? B[col * ldb + bRow] : B[bRow * ldb + col];
        }
        Bs[tid.x * MG_MATMUL_TILE + tid.y] = bVal;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int k = 0; k < MG_MATMUL_TILE; k++) {
            sum += As[tid.x * MG_MATMUL_TILE + k] * Bs[k * MG_MATMUL_TILE + tid.y];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row < M && col < N) {
        C[row * ldc + col] = sum;
    }
}

// Tiled fp32 GEMM (eager launch).
// inA, inB: f32 read; out: [M,N] f32 write; M, N, K: shape; transA, transB: transpose flags; lda, ldb, ldc: row strides.
// Launch: (ceil(M/16), ceil(N/16)) threadgroups of 16x16 threads.
kernel void gemm_f32_kernel(
    device const float* inA [[buffer(0)]],
    device const float* inB [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& M [[buffer(3)]],
    constant int32_t& N [[buffer(4)]],
    constant int32_t& K [[buffer(5)]],
    constant int32_t& transA [[buffer(6)]],
    constant int32_t& transB [[buffer(7)]],
    constant int32_t& lda [[buffer(8)]],
    constant int32_t& ldb [[buffer(9)]],
    constant int32_t& ldc [[buffer(10)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgId [[threadgroup_position_in_grid]]
) {
    threadgroup float As[MG_MATMUL_TILE * MG_MATMUL_TILE];
    threadgroup float Bs[MG_MATMUL_TILE * MG_MATMUL_TILE];
    mg_matmul_tiled(inA, inB, out, (int)M, (int)N, (int)K, (int)transA, (int)transB, (int)lda, (int)ldb, (int)ldc, tid, tgId, As, Bs);
}

// Dense fp32 GEMV body: out[row] = dot(W[row], inVec), one SIMD group per row, rows split evenly across threadgroups.
// inVec: [inDim] f32 read; matrixW: [outDim, inDim] f32 read; outVec: [outDim] f32 write; inDim, outDim: shape; groupIdx, totalGroups: threadgroup index and count; simdGroupId, simdLaneId: SIMD group and lane; simdGroupsPerTG: SIMD groups per threadgroup; tgScratch: unused.
// Launch: 1D grid of row groups, threadgroups of any multiple of 32 threads.
inline void mg_dense_gemv(
    device const float* inVec,
    device const float* matrixW,
    device float* outVec,
    int inDim,
    int outDim,
    uint groupIdx,
    uint simdGroupId,
    uint simdLaneId,
    uint totalGroups,
    uint simdGroupsPerTG,
    threadgroup float* tgScratch
) {
    if (totalGroups == 0) totalGroups = 1;
    // Rows are float4-aligned only when inDim is a multiple of 4; otherwise
    // the whole row goes through the scalar loop below.
    int inDim4 = (inDim & 3) == 0 ? inDim / 4 : 0;
    device const float4* in4 = (device const float4*)inVec;
    int rowsPerGroup = (outDim + (int)totalGroups - 1) / (int)totalGroups;
    int groupStartRow = (int)groupIdx * rowsPerGroup;
    int groupEndRow = min((int)(groupIdx + 1) * rowsPerGroup, outDim);

    for (int row = groupStartRow + (int)simdGroupId; row < groupEndRow; row += (int)simdGroupsPerTG) {
        device const float4* w4 = (device const float4*)(matrixW + (size_t)row * (size_t)inDim);
        float dotSum = 0.0f;
        for (int p = (int)simdLaneId; p < inDim4; p += 32) {
            dotSum += dot(in4[p], w4[p]);
        }
        device const float* wRow = matrixW + (size_t)row * (size_t)inDim;
        for (int p = inDim4 * 4 + (int)simdLaneId; p < inDim; p += 32) {
            dotSum += inVec[p] * wRow[p];
        }
        dotSum = simd_sum(dotSum);
        if (simdLaneId == 0) {
            outVec[row] = dotSum;
        }
    }
}

// Dense fp32 GEMV (eager launch).
// inA: [inDim] f32 read; inB_floats: [outDim, inDim] f32 read; out: [outDim] f32 write; inDim, outDim: shape.
// Launch: 1D grid of row groups, threadgroups of any multiple of 32 threads.
kernel void gemv_f32_kernel(
    device const float* inA [[buffer(0)]],
    device const float* inB_floats [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& inDim [[buffer(3)]],
    constant uint32_t& outDim [[buffer(4)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint totalGroups [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint simdGroupsPerTG = max(1u, tgSize / 32);
    mg_dense_gemv(inA, inB_floats, out, (int)inDim, (int)outDim, groupIdx, simdGroupId, simdLaneId, totalGroups, simdGroupsPerTG, nullptr);
}

// Fused SwiGLU + GEMV body: out[col] = dot(silu(gate) * up, B[col]), one SIMD group per output column.
// gate, up: [K/4] float4 read; B: [N, ldb/4] float4 weight rows read; C: [N] f32 write; M, N, K: shape (M unused); lda, ldb, ldc: row strides; groupIdx: output column; tId: lane.
// Launch: N threadgroups of 32 threads.
inline void mg_fused_swiglu_gemv(
    device const float4* gate,
    device const float4* up,
    device const float4* B,
    device float* C,
    int M,
    int N,
    int K,
    int lda,
    int ldb,
    int ldc,
    uint groupIdx,
    uint tId
) {
    uint colIdx = groupIdx;
    if (colIdx >= (uint)N) return;

    float sum = 0.0;
    uint bOffset = colIdx * (ldb / 4);
    for (int p = tId; p < K / 4; p += 32) {
        float4 g = gate[p];
        float4 u = up[p];
        
        float4 swigluVal;
        swigluVal.x = (g.x / (1.0f + exp(-g.x))) * u.x;
        swigluVal.y = (g.y / (1.0f + exp(-g.y))) * u.y;
        swigluVal.z = (g.z / (1.0f + exp(-g.z))) * u.z;
        swigluVal.w = (g.w / (1.0f + exp(-g.w))) * u.w;

        sum += dot(swigluVal, B[bOffset + p]);
    }

    sum = simd_sum(sum);

    if (tId == 0) {
        C[colIdx] = sum;
    }
}

