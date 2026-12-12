#ifndef DELTANET_CU
#define DELTANET_CU

#include "common.cu"

// Depthwise causal conv1d + SiLU over the concatenated Q/K/V projection of a Gated DeltaNet layer; taps before this tile come from the per-sequence history.
// mixedIn: [numRows, convDim] f32 read (pre-conv attn_qkv output, numRows = B*rowsPerSeq); convWeight: [convDim, kernelSize] f32 read; history: [B, convDim, kernelSize-1] f32 read; mixedOut: [numRows, convDim] f32 write (must not alias mixedIn when rowsPerSeq > 1); seqPos: [numRows] i32 read (absolute positions, from a runtime buffer because one compiled program is replayed for every tile); numRows, convDim, kernelSize, rowsPerSeq: shape; gid: global thread index (row * convDim + channel).
// Launch: 1D, at least numRows*convDim threads. Rows with a negative seqPos are padding: output 0.
__device__ __forceinline__ void mg_causal_conv1d_silu_op(
    const float* mixedIn,
    const float* convWeight,
    const float* history,
    float* mixedOut,
    const int* seqPos,
    int numRows,
    int convDim,
    int kernelSize,
    int rowsPerSeq,
    unsigned gid
) {
    int r = (int)(gid / (unsigned)convDim);
    int c = (int)(gid % (unsigned)convDim);
    if (r >= numRows) return;

    int b = r / rowsPerSeq;
    int tileStartRow = b * rowsPerSeq;
    int p0 = seqPos[tileStartRow];
    int p = seqPos[r];
    if (p < 0) { // a padding row (see PadRowSkip): no output, no state
        mixedOut[(size_t)r * (size_t)convDim + (size_t)c] = 0.0f;
        return;
    }
    const float* hist = history + (size_t)b * convDim * (kernelSize - 1);

    float sum = 0.0f;
    if (kernelSize == 4 && p - p0 >= 3 && p - p0 < rowsPerSeq) {
        // Every tap inside this tile (all but a tile's first rows, Qwen3.5's kernel of 4): no history, no branches,
        // the four loads issued together; the products are summed in the order of the loop below.
        size_t base = (size_t)(tileStartRow + (p - 3 - p0)) * (size_t)convDim + (size_t)c;
        float x0 = mixedIn[base];
        float x1 = mixedIn[base + (size_t)convDim];
        float x2 = mixedIn[base + 2 * (size_t)convDim];
        float x3 = mixedIn[base + 3 * (size_t)convDim];
        const float* w = convWeight + (size_t)c * 4;
        sum = x0 * w[0];
        sum += x1 * w[1];
        sum += x2 * w[2];
        sum += x3 * w[3];
        mixedOut[(size_t)r * (size_t)convDim + (size_t)c] = sum / (1.0f + expf(-sum));
        return;
    }
    for (int kk = 0; kk < kernelSize; kk++) {
        int pTap = p - (kernelSize - 1) + kk;
        int localOff = pTap - p0;
        float x;
        if (localOff >= 0 && localOff < rowsPerSeq) {
            x = mixedIn[(tileStartRow + localOff) * convDim + c];
        } else if (pTap >= 0) {
            int j = localOff + (kernelSize - 1);
            x = (j >= 0 && j < kernelSize - 1) ? hist[c * (kernelSize - 1) + j] : 0.0f;
        } else {
            x = 0.0f;
        }
        sum += x * convWeight[c * kernelSize + kk];
    }
    float silu = sum / (1.0f + expf(-sum));
    mixedOut[r * convDim + c] = silu;
}

// Causal depthwise conv1d + SiLU (eager launch); history is read only here, causal_conv1d_update_history_kernel updates it in a separate pass.
// mixedIn: [numRows, convDim] f32 read; convWeight: [convDim, kernelSize] f32 read; history: [B, convDim, kernelSize-1] f32 read; mixedOut: [numRows, convDim] f32 write; seqPos: [numRows] i32 read; numRows, convDim, kernelSize, rowsPerSeq: shape.
// Launch: 1D, at least numRows*convDim threads, 256 threads per block.
extern "C" __global__ void causal_conv1d_silu_kernel(
    const float* mixedIn,
    const float* convWeight,
    const float* history,
    float* mixedOut,
    const int* seqPos,
    unsigned numRows,
    unsigned convDim,
    unsigned kernelSize,
    unsigned rowsPerSeq
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_causal_conv1d_silu_op(mixedIn, convWeight, history, mixedOut, seqPos,
        (int)numRows, (int)convDim, (int)kernelSize, (int)rowsPerSeq, gid);
}

// ICB twin of causal_conv1d_silu_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// mixedIn, convWeight, history, mixedOut, seqPos: as the eager kernel; pNumRows, pConvDim, pKernelSize, pRowsPerSeq: shape.
// Launch: 1D, at least numRows*convDim threads, 256 threads per block.
extern "C" __global__ void causal_conv1d_silu_icb_kernel(
    const float* mixedIn,
    const float* convWeight,
    const float* history,
    float* mixedOut,
    const int* seqPos,
    const unsigned* pNumRows,
    const unsigned* pConvDim,
    const unsigned* pKernelSize,
    const unsigned* pRowsPerSeq
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_causal_conv1d_silu_op(mixedIn, convWeight, history, mixedOut, seqPos,
        (int)*pNumRows, (int)*pConvDim, (int)*pKernelSize, (int)*pRowsPerSeq, gid);
}

// Rolls the conv history forward after the compute pass: history keeps the last kernelSize-1 real inputs of this tile.
// mixedIn: [B*rowsPerSeq, convDim] f32 read; history: [B, convDim, kernelSize-1] f32 read/write; convDim, kernelSize (2..8), rowsPerSeq, batchB: shape; seqPos: [B*rowsPerSeq] i32 read or null (negative or repeated trailing positions mark padding rows); gid: global thread index (b * convDim + c).
// Launch: 1D, at least batchB*convDim threads; one writer per history slot, and a separate dispatch from the compute pass so no reader of the old value is in flight.
__device__ __forceinline__ void mg_causal_conv1d_update_history_op(
    const float* mixedIn,
    float* history,
    unsigned convDim,
    unsigned kernelSize,
    unsigned rowsPerSeq,
    unsigned batchB,
    const int* seqPos,
    unsigned gid
) {
    if (kernelSize <= 1 || kernelSize > 16) return;
    unsigned totalBC = batchB * convDim;
    if (gid >= totalBC) return;
    unsigned b = gid / convDim;
    unsigned c = gid % convDim;
    int tileStartRow = (int)(b * rowsPerSeq);
    float* hist = history + (size_t)b * (size_t)convDim * (size_t)(kernelSize - 1);

    int eff = (int)rowsPerSeq;
    if (seqPos != nullptr) {
        // Rows after the last real one are padding: a negative position, or a ragged tile
        // holding the last real row (a tail that repeats the position before it).
        int real = 0;
        while (real < eff && seqPos[tileStartRow + real] >= 0) real++;
        eff = real;
        while (eff > 1 && seqPos[tileStartRow + eff - 1] == seqPos[tileStartRow + eff - 2]) eff--;
    }

    float newHist[15];
    for (int j = 0; j < (int)kernelSize - 1; j++) {
        int lt = eff - ((int)kernelSize - 1) + j;
        if (lt >= 0) {
            newHist[j] = mixedIn[(size_t)(tileStartRow + lt) * (size_t)convDim + c];
        } else {
            int oldJ = lt + ((int)kernelSize - 1);
            newHist[j] = (oldJ >= 0 && oldJ < (int)kernelSize - 1) ? hist[c * (kernelSize - 1) + (unsigned)oldJ] : 0.0f;
        }
    }
    for (int j = 0; j < (int)kernelSize - 1; j++) {
        hist[c * (kernelSize - 1) + (unsigned)j] = newHist[j];
    }
}

// Conv history update (eager launch).
// mixedIn: [B*rowsPerSeq, convDim] f32 read; history: [B, convDim, kernelSize-1] f32 read/write; convDim, kernelSize, rowsPerSeq, batchB: shape; seqPos: [B*rowsPerSeq] i32 read, or null when no row is padding.
// Launch: 1D, at least batchB*convDim threads, 256 threads per block.
extern "C" __global__ void causal_conv1d_update_history_kernel(
    const float* mixedIn,
    float* history,
    unsigned convDim,
    unsigned kernelSize,
    unsigned rowsPerSeq,
    unsigned batchB,
    const int* seqPos
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_causal_conv1d_update_history_op(mixedIn, history, convDim, kernelSize, rowsPerSeq, batchB, seqPos, gid);
}

// ICB twin of causal_conv1d_update_history_kernel with padding-row handling via seqPos. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// mixedIn, history: as the eager kernel; pConvDim, pKernelSize, pRowsPerSeq, pBatchB: shape; seqPos: [B*rowsPerSeq] i32 read.
// Launch: 1D, at least batchB*convDim threads, 256 threads per block.
extern "C" __global__ void causal_conv1d_update_history_icb_kernel(
    const float* mixedIn,
    float* history,
    const unsigned* pConvDim,
    const unsigned* pKernelSize,
    const unsigned* pRowsPerSeq,
    const unsigned* pBatchB,
    const int* seqPos
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_causal_conv1d_update_history_op(mixedIn, history, *pConvDim, *pKernelSize, *pRowsPerSeq, *pBatchB, seqPos, gid);
}

// mg_dn_sum32 sums s over a 32-lane group with a butterfly, every lane gets the total.
__device__ __forceinline__ float mg_dn_sum32(float s) {
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, off, 32);
    }
    return s;
}

// Per-head L2 normalisation without a learnable weight: x *= 1/sqrt(sum(x^2) + eps) (not RMSNorm's mean); one 32-lane group per (token, head) row.
// qk: [seqLen, numHeads, headDim] f32 read/write (Q and K are separate calls); seqLen, numHeads, headDim: shape; eps: epsilon.
// Launch: any 1D grid of blocks (rows strided over the grid), a 32-lane group per row.
__device__ __forceinline__ void mg_l2norm_qk_op(
    float* qk,
    unsigned seqLen,
    unsigned numHeads,
    unsigned headDim,
    float eps
) {
    unsigned groupId = blockIdx.x;
    unsigned numGroups = gridDim.x;
    unsigned laneId = threadIdx.x & 31u;
    unsigned totalRows = seqLen * numHeads;
    if (headDim == 128u) {
        // Four rows per step with all their loads issued first (a group walks totalRows / numGroups rows, 8 at a
        // prefill tile); per row the same sums in the same order as the general loop below.
        unsigned row = groupId;
        size_t stride = (size_t)numGroups * 128u;
        for (; row + 3u * numGroups < totalRows; row += 4u * numGroups) {
            float* v0 = qk + (size_t)row * 128u + laneId;
            float* v1 = v0 + stride;
            float* v2 = v1 + stride;
            float* v3 = v2 + stride;
            float a0 = v0[0], a1 = v0[32], a2 = v0[64], a3 = v0[96];
            float b0 = v1[0], b1 = v1[32], b2 = v1[64], b3 = v1[96];
            float c0 = v2[0], c1 = v2[32], c2 = v2[64], c3 = v2[96];
            float d0 = v3[0], d1 = v3[32], d2 = v3[64], d3 = v3[96];
            float s0 = a0 * a0; s0 += a1 * a1; s0 += a2 * a2; s0 += a3 * a3;
            float s1 = b0 * b0; s1 += b1 * b1; s1 += b2 * b2; s1 += b3 * b3;
            float s2 = c0 * c0; s2 += c1 * c1; s2 += c2 * c2; s2 += c3 * c3;
            float s3 = d0 * d0; s3 += d1 * d1; s3 += d2 * d2; s3 += d3 * d3;
            float n0 = 1.0f / sqrtf(mg_dn_sum32(s0) + eps);
            float n1 = 1.0f / sqrtf(mg_dn_sum32(s1) + eps);
            float n2 = 1.0f / sqrtf(mg_dn_sum32(s2) + eps);
            float n3 = 1.0f / sqrtf(mg_dn_sum32(s3) + eps);
            v0[0] = a0 * n0; v0[32] = a1 * n0; v0[64] = a2 * n0; v0[96] = a3 * n0;
            v1[0] = b0 * n1; v1[32] = b1 * n1; v1[64] = b2 * n1; v1[96] = b3 * n1;
            v2[0] = c0 * n2; v2[32] = c1 * n2; v2[64] = c2 * n2; v2[96] = c3 * n2;
            v3[0] = d0 * n3; v3[32] = d1 * n3; v3[64] = d2 * n3; v3[96] = d3 * n3;
        }
        for (; row < totalRows; row += numGroups) {
            float* v0 = qk + (size_t)row * 128u + laneId;
            float a0 = v0[0], a1 = v0[32], a2 = v0[64], a3 = v0[96];
            float s0 = a0 * a0; s0 += a1 * a1; s0 += a2 * a2; s0 += a3 * a3;
            float n0 = 1.0f / sqrtf(mg_dn_sum32(s0) + eps);
            v0[0] = a0 * n0; v0[32] = a1 * n0; v0[64] = a2 * n0; v0[96] = a3 * n0;
        }
        return;
    }
    for (unsigned row = groupId; row < totalRows; row += numGroups) {
        float* v = qk + (size_t)row * (size_t)headDim;
        float sumSq = 0.0f;
        for (unsigned i = laneId; i < headDim; i += 32) {
            float x = v[i];
            sumSq += x * x;
        }
        float invNorm = 1.0f / sqrtf(mg_dn_sum32(sumSq) + eps);
        for (unsigned i = laneId; i < headDim; i += 32) {
            v[i] = v[i] * invNorm;
        }
    }
}

// Per-head L2 normalisation of Q or K (eager launch).
// qk: [seqLen, numHeads, headDim] f32 read/write; seqLen, numHeads, headDim: shape; eps: epsilon.
// Launch: any 1D grid of blocks with a 32-lane group per row; rows are strided over the grid.
extern "C" __global__ void l2norm_qk_kernel(
    float* qk,
    unsigned seqLen,
    unsigned numHeads,
    unsigned headDim,
    float eps
) {
    mg_l2norm_qk_op(qk, seqLen, numHeads, headDim, eps);
}

// ICB twin of l2norm_qk_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// qk: as the eager kernel; pSeqLen, pNumHeads, pHeadDim, pEps: shape and epsilon.
// Launch: any 1D grid of blocks with a 32-lane group per row.
extern "C" __global__ void l2norm_qk_icb_kernel(
    float* qk,
    const unsigned* pSeqLen,
    const unsigned* pNumHeads,
    const unsigned* pHeadDim,
    const float* pEps
) {
    mg_l2norm_qk_op(qk, *pSeqLen, *pNumHeads, *pHeadDim, *pEps);
}

// Launch bounds, mirroring the Metal threadgroup arrays: headDim <= MG_DN_MAX_HEAD_DIM and blockDim.x <= MG_DN_MAX_THREADS; a violating launch returns uniformly (before any barrier) and leaves outputs untouched.
#define MG_DN_MAX_HEAD_DIM 512
#define MG_DN_MAX_THREADS 1024

// Sum of one value across the whole block, broadcast to every thread; the leading barrier protects the reused scratch from a fast thread overwriting a slot still being summed (a race that made outputs differ run to run).
// v: per-thread value; tid: thread in block; tgSize: threads per block; sh: [tgSize] f32 scratch; red: [tgSize/32] f32 scratch.
// block-wide helper, every thread must call it.
__device__ __forceinline__ float mg_dn_tg_sum(float v, unsigned tid, unsigned tgSize, float* sh, float* red) {
    unsigned nsg = (tgSize + 31u) / 32u;
    __syncthreads();
    sh[tid] = v;
    __syncthreads();
    if (tid < nsg) {
        unsigned lo = tid * 32u;
        unsigned hi = lo + 32u < tgSize ? lo + 32u : tgSize;
        float s = 0.0f;
        for (unsigned i = lo; i < hi; i++) s += sh[i];
        red[tid] = s;
    }
    __syncthreads();
    float total = 0.0f;
    for (unsigned i = 0; i < nsg; i++) total += red[i];
    return total;
}

// Rows per chunk of the chunked gated delta rule (mg_gated_delta_rule_chunk) over multi-row tiles.
#define MG_DN_CHUNK 8
// Floats of the gated delta rule's shared scratch: the chunked form's staged rows and Gram matrices
// (2*C*(128+4) + 2*C*C + 6*C = 2288 at C = 8), or the per-row form's q, k (MG_DN_MAX_HEAD_DIM each), block sums
// (MG_DN_MAX_THREADS) and group partials (32) = 2080.
#define MG_DN_SCRATCH 2288

// mg_dn_dot4 is the dot product of two float4s.
__device__ __forceinline__ float mg_dn_dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// gated_delta_rule_kernel for headDim == HD == blockDim.x, C rows at a time (the chunked form of the recurrence): with
// G_t the product of the decays of chunk rows 0..t and S0 the state before the chunk,
//   kvMem_t = G_t S0^T k_t + sum_{j<t} (G_t/G_j)(k_j.k_t) delta_j,   delta_t = beta_t (v_t - kvMem_t),
//   out_t   = G_t S0^T q_t + sum_{j<=t} (G_t/G_j)(k_j.q_t) delta_j,  S = G_C S0 + sum_j (G_C/G_j) k_j (x) delta_j,
// so the state is read twice and written once per chunk instead of per row, and a column needs C accumulators instead
// of its HD state entries in registers (which spilled). Thread c owns state column c; the C x C decay-weighted Gram
// matrices are formed once per chunk by the 32-lane groups. G_t/G_j = exp(sum of the log decays of rows j+1..t), at
// most 1. Padding rows get beta 0 and log decay 0 (no effect on the state), their output follows the per-row form's
// rule. Same arithmetic as the per-row form up to rounding, in a fixed order (deterministic).
// Arguments as mg_gated_delta_rule_op; stateHead: this (sequence, head)'s state; dtB, aSsm: this head's dtBias and
// ssmA; rowBase: its first row; vHead, kHead: its heads; tid: thread in block; tg: MG_DN_SCRATCH floats of shared
// memory, 16-byte aligned.
// Launch: called by every thread of a block of HD threads.
template <unsigned HD, unsigned C>
__device__ __forceinline__ void mg_gated_delta_rule_chunk(
    float* stateHead, const float* q, const float* k, const float* v, const float* betaRaw, const float* alphaRaw,
    const float* z, const float* normWeight, float* out, unsigned rowsPerSeq, unsigned numVHeads, unsigned numKHeads,
    float normEps, unsigned gate, float dtB, float aSsm, const int* seqPos, unsigned rowBase, unsigned vHead,
    unsigned kHead, unsigned tid, float* tg
) {
    constexpr unsigned LD = HD + 4; // padded row: the Gram groups read different rows at the same column
    constexpr unsigned NSG = HD / 32;
    const unsigned sg = tid / 32u, lane = tid % 32u;
    float* kS = tg;              // [C][LD]
    float* qS = kS + C * LD;     // [C][LD]
    float* aKK = qS + C * LD;    // [j][t] (G_t/G_j) k_j.k_t, j < t
    float* aKQ = aKK + C * C;    // [j][t] (G_t/G_j) k_j.q_t, j <= t
    float* lgS = aKQ + C * C;    // [C] log decay of each row (0 for padding)
    float* betaS = lgS + C;      // [C] beta (0 for padding)
    float* redS = betaS + C;     // [C][NSG] RMS partials
    float* sCol = stateHead + tid;
    const float nw = normWeight[tid];
    float prevOut = 0.0f; // this column's output of the row before, for repeated-position padding rows

    for (unsigned t0 = 0; t0 < rowsPerSeq; t0 += C) {
        const unsigned cnt = min(C, rowsPerSeq - t0);
        // Stage the chunk's q and k, the per-row scalars, and this column's v and z.
        float vC[C], zC[C];
#pragma unroll
        for (unsigned t = 0; t < C; t++) {
            if (t < cnt) {
                unsigned row = rowBase + t0 + t;
                size_t kIdx = ((size_t)row * numKHeads + kHead) * HD + tid;
                size_t vIdx = ((size_t)row * numVHeads + vHead) * HD + tid;
                kS[t * LD + tid] = k[kIdx];
                qS[t * LD + tid] = q[kIdx];
                vC[t] = v[vIdx];
                zC[t] = z[vIdx];
            } else {
                kS[t * LD + tid] = 0.0f;
                qS[t * LD + tid] = 0.0f;
                vC[t] = 0.0f;
                zC[t] = 0.0f;
            }
        }
        if (tid < C) {
            unsigned t = tid;
            float lg = 0.0f, beta = 0.0f;
            if (t < cnt) {
                unsigned row = rowBase + t0 + t;
                bool pad = seqPos != nullptr && (seqPos[row] < 0 || (t0 + t > 0u && seqPos[row] == seqPos[row - 1]));
                if (!pad) {
                    beta = 1.0f / (1.0f + expf(-betaRaw[(size_t)row * numVHeads + vHead]));
                    float aVal = alphaRaw[(size_t)row * numVHeads + vHead] + dtB;
                    float softplusA = (aVal > 20.0f) ? aVal : logf(1.0f + expf(aVal));
                    lg = softplusA * aSsm;
                }
            }
            lgS[t] = lg;
            betaS[t] = beta;
        }
        __syncthreads();

        // Decay-weighted Gram matrices: one (j, t) pair per group step, a float4 of the head per lane.
        for (unsigned p = sg; p < C * C; p += NSG) {
            unsigned j = p / C, t = p % C;
            float kk = 0.0f, kq = 0.0f;
            for (unsigned i = lane * 4; i < HD; i += 128) {
                float4 kj = *(const float4*)(kS + j * LD + i);
                kk += mg_dn_dot4(kj, *(const float4*)(kS + t * LD + i));
                kq += mg_dn_dot4(kj, *(const float4*)(qS + t * LD + i));
            }
            kk = mg_dn_sum32(kk);
            kq = mg_dn_sum32(kq);
            if (lane == 0u) {
                float l = 0.0f;
                for (unsigned u = j + 1; u <= t; u++) l += lgS[u];
                float r = expf(l);
                aKK[p] = j < t ? r * kk : 0.0f;
                aKQ[p] = j <= t ? r * kq : 0.0f;
            }
        }

        // S0^T k_t and S0^T q_t for this column: one pass over the state.
        float kvS[C], aqS[C];
#pragma unroll
        for (unsigned t = 0; t < C; t++) { kvS[t] = 0.0f; aqS[t] = 0.0f; }
#pragma unroll 4
        for (unsigned i = 0; i < HD; i += 4) {
            float4 s4 = make_float4(sCol[i * HD], sCol[(i + 1) * HD], sCol[(i + 2) * HD], sCol[(i + 3) * HD]);
#pragma unroll
            for (unsigned t = 0; t < C; t++) {
                kvS[t] += mg_dn_dot4(s4, *(const float4*)(kS + t * LD + i));
                aqS[t] += mg_dn_dot4(s4, *(const float4*)(qS + t * LD + i));
            }
        }
        __syncthreads();

        // The chunk's deltas in row order, then its outputs.
        float delta[C], o[C];
        float lcum = 0.0f;
#pragma unroll
        for (unsigned t = 0; t < C; t++) {
            lcum += lgS[t];
            float gT = expf(lcum);
            float kv = gT * kvS[t];
            float ot = gT * aqS[t];
#pragma unroll
            for (unsigned j = 0; j < t; j++) {
                kv += aKK[j * C + t] * delta[j];
                ot += aKQ[j * C + t] * delta[j];
            }
            delta[t] = betaS[t] * (vC[t] - kv);
            o[t] = ot + aKQ[t * C + t] * delta[t];
            float part = mg_dn_sum32(o[t] * o[t]);
            if (lane == 0u) redS[t * NSG + sg] = part;
        }
        __syncthreads();
#pragma unroll
        for (unsigned t = 0; t < C; t++) {
            if (t < cnt) {
                unsigned row = rowBase + t0 + t;
                size_t vIdx = ((size_t)row * numVHeads + vHead) * HD + tid;
                float res;
                if (seqPos != nullptr && seqPos[row] < 0) {
                    res = 0.0f;
                } else if (seqPos != nullptr && t0 + t > 0u && seqPos[row] == seqPos[row - 1]) {
                    res = prevOut;
                } else {
                    float sumSq = 0.0f;
#pragma unroll
                    for (unsigned w = 0; w < NSG; w++) sumSq += redS[t * NSG + w];
                    float invRMS = 1.0f / sqrtf(sumSq / (float)HD + normEps);
                    float gateVal = zC[t];
                    float gateAct = gate == 1u ? 1.0f / (1.0f + expf(-gateVal)) : gateVal / (1.0f + expf(-gateVal));
                    res = o[t] * invRMS * nw * gateAct;
                }
                out[vIdx] = res;
                prevOut = res;
            }
        }

        // S = G_C S0 + sum_j (G_C/G_j) k_j (x) delta_j: the second pass over the state.
        float w[C];
        float lrest = 0.0f;
#pragma unroll
        for (unsigned t = C; t-- > 0;) {
            w[t] = expf(lrest) * delta[t];
            lrest += lgS[t];
        }
        float gC = expf(lrest);
#pragma unroll 4
        for (unsigned i = 0; i < HD; i += 4) {
            float s0 = sCol[i * HD] * gC, s1 = sCol[(i + 1) * HD] * gC;
            float s2 = sCol[(i + 2) * HD] * gC, s3 = sCol[(i + 3) * HD] * gC;
#pragma unroll
            for (unsigned t = 0; t < C; t++) {
                float4 k4 = *(const float4*)(kS + t * LD + i);
                s0 += k4.x * w[t];
                s1 += k4.y * w[t];
                s2 += k4.z * w[t];
                s3 += k4.w * w[t];
            }
            sCol[i * HD] = s0;
            sCol[(i + 1) * HD] = s1;
            sCol[(i + 2) * HD] = s2;
            sCol[(i + 3) * HD] = s3;
        }
        // The next chunk overwrites the staged rows and scalars.
        __syncthreads();
    }
}

// Gated delta rule recurrent scan plus fused RMSNormGated output: beta = sigmoid(betaRaw), decay = exp(softplus(alphaRaw + dtBias) * ssmA); S' = S*decay, delta_c = beta*(v_c - sum_i S'[i][c]*k[i]), S'' = S' + k (x) delta, out_c = sum_i S''[i][c]*q[i], then RMSNorm * normWeight * act(z), act = silu (gate 0, backend.DELTANET_GATE_SILU) or sigmoid (gate 1, backend.DELTANET_GATE_SIGMOID).
// state: [B, numVHeads, headDim, headDim] f32 read/write (persistent recurrent memory); q, k: [B*rowsPerSeq, numKHeads, headDim] f32 read (L2-normalised, q pre-scaled by 1/sqrt(headDim)); v, z, out: [B*rowsPerSeq, numVHeads, headDim] f32; betaRaw, alphaRaw: [B*rowsPerSeq, numVHeads] f32 raw projections; normWeight: [headDim] f32; dtBias, ssmA: [numVHeads] f32 (ssmA = -exp(A_log) precomputed, used as is); rowsPerSeq, numVHeads, numKHeads, headDim, batchB: shape; normEps: epsilon; gate: backend.DeltaNetGate of the output gate; seqPos: [B*rowsPerSeq] i32 read or null (negative = padding row, a repeated position = padding; those rows leave the state alone).
// Launch: batchB*numVHeads blocks of headDim threads (headDim <= MG_DN_MAX_HEAD_DIM, threads <= MG_DN_MAX_THREADS), one thread per state column; a block walks its sequence's rows in order. Head dim 128 runs the chunked form (mg_gated_delta_rule_chunk: two passes over S per 8 rows); other head dims run per row, where the out_c = A_c + delta_c*(k.q) identity gives one streaming pass over S for kvMem and A, a second for the update (coalesced, no spill).
__device__ __forceinline__ void mg_gated_delta_rule_op(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* betaRaw,
    const float* alphaRaw,
    const float* z,
    const float* normWeight,
    float* out,
    unsigned rowsPerSeq,
    unsigned numVHeads,
    unsigned numKHeads,
    unsigned headDim,
    float normEps,
    unsigned batchB,
    unsigned gate,
    const float* dtBias,
    const float* ssmA,
    const int* seqPos
) {
    // One scratch for both forms (MG_DN_SCRATCH).
    __shared__ float dnScratch[MG_DN_SCRATCH] __attribute__((aligned(16)));
    float* qShared = dnScratch;
    float* kShared = dnScratch + MG_DN_MAX_HEAD_DIM;
    float* sumBuf = dnScratch + 2 * MG_DN_MAX_HEAD_DIM;
    float* redBuf = sumBuf + MG_DN_MAX_THREADS;

    unsigned bh = blockIdx.x;
    unsigned tid = threadIdx.x;
    unsigned tgSize = blockDim.x;
    if (headDim > MG_DN_MAX_HEAD_DIM || tgSize > MG_DN_MAX_THREADS) return;
    if (bh >= batchB * numVHeads) return;
    unsigned b = bh / numVHeads;
    unsigned vHead = bh % numVHeads;
    unsigned kHead = vHead % numKHeads;
    unsigned rowBase = b * rowsPerSeq;

    float* stateHead = state + ((size_t)b * numVHeads + vHead) * headDim * headDim;

    // Head dim 128 (Qwen3.5) takes the chunked form; a decode step (one row per sequence) its one-row instance, which
    // does not carry a chunk's masked rows.
    if (headDim == 128u && tgSize == 128u) {
        if (rowsPerSeq == 1u) {
            mg_gated_delta_rule_chunk<128, 1>(stateHead, q, k, v, betaRaw, alphaRaw, z, normWeight, out, rowsPerSeq,
                numVHeads, numKHeads, normEps, gate, dtBias[vHead], ssmA[vHead], seqPos, rowBase, vHead, kHead, tid,
                dnScratch);
        } else {
            mg_gated_delta_rule_chunk<128, MG_DN_CHUNK>(stateHead, q, k, v, betaRaw, alphaRaw, z, normWeight, out,
                rowsPerSeq, numVHeads, numKHeads, normEps, gate, dtBias[vHead], ssmA[vHead], seqPos, rowBase, vHead,
                kHead, tid, dnScratch);
        }
        return;
    }

    for (unsigned t = 0; t < rowsPerSeq; t++) {
        unsigned row = rowBase + t;
        if (seqPos != nullptr && seqPos[row] < 0) { // a padding row: leave the state alone
            if (tid < headDim) out[((size_t)row * numVHeads + vHead) * headDim + tid] = 0.0f;
            continue;
        }
        if (seqPos != nullptr && t > 0 && seqPos[row] == seqPos[row - 1]) {
            if (tid < headDim) {
                out[((size_t)row * numVHeads + vHead) * headDim + tid] =
                    out[((size_t)(row - 1) * numVHeads + vHead) * headDim + tid];
            }
            continue;
        }
        const float* qRow = q + ((size_t)row * numKHeads + kHead) * headDim;
        const float* kRow = k + ((size_t)row * numKHeads + kHead) * headDim;
        const float* vRow = v + ((size_t)row * numVHeads + vHead) * headDim;

        for (unsigned i = tid; i < headDim; i += tgSize) {
            qShared[i] = qRow[i];
            kShared[i] = kRow[i];
        }
        __syncthreads();

        float betaT = 1.0f / (1.0f + expf(-betaRaw[(size_t)row * numVHeads + vHead]));
        float aVal = alphaRaw[(size_t)row * numVHeads + vHead] + dtBias[vHead];
        float softplusA = (aVal > 20.0f) ? aVal : logf(1.0f + expf(aVal));
        float decayT = expf(softplusA * ssmA[vHead]);

        float kqPart = 0.0f;
        for (unsigned i = tid; i < headDim; i += tgSize) kqPart += kShared[i] * qShared[i];
        float kq = mg_dn_tg_sum(kqPart, tid, tgSize, sumBuf, redBuf);

        float kvMem = 0.0f, aAcc = 0.0f;
        if (tid < headDim) {
            for (unsigned i = 0; i < headDim; i++) {
                float sdec = stateHead[(size_t)i * headDim + tid] * decayT;
                kvMem += sdec * kShared[i];
                aAcc += sdec * qShared[i];
            }
        }

        float outC = 0.0f, deltaC = 0.0f;
        if (tid < headDim) {
            deltaC = betaT * (vRow[tid] - kvMem);
            outC = aAcc + deltaC * kq;
        }

        if (tid < headDim) {
            for (unsigned i = 0; i < headDim; i++) {
                size_t idx = (size_t)i * headDim + tid;
                stateHead[idx] = stateHead[idx] * decayT + kShared[i] * deltaC;
            }
        }

        float sumSq = mg_dn_tg_sum((tid < headDim) ? outC * outC : 0.0f, tid, tgSize, sumBuf, redBuf);
        float invRMS = 1.0f / sqrtf(sumSq / (float)headDim + normEps);

        if (tid < headDim) {
            const float* zRow = z + ((size_t)row * numVHeads + vHead) * headDim;
            float* outRow = out + ((size_t)row * numVHeads + vHead) * headDim;
            float gateVal = zRow[tid];
            float gateAct = gate == 1u ? 1.0f / (1.0f + expf(-gateVal)) : gateVal / (1.0f + expf(-gateVal));
            outRow[tid] = outC * invRMS * normWeight[tid] * gateAct;
        }
        __syncthreads();
    }
}

// Gated delta rule scan with fused RMSNormGated output (eager launch).
// state, q, k, v, betaRaw, alphaRaw, z, normWeight, out, rowsPerSeq, numVHeads, numKHeads, headDim, normEps, batchB, gate, dtBias, ssmA, seqPos: as mg_gated_delta_rule_op (seqPos null when no row is padding).
// Launch: batchB*numVHeads blocks of headDim threads.
extern "C" __global__ void gated_delta_rule_kernel(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* betaRaw,
    const float* alphaRaw,
    const float* z,
    const float* normWeight,
    float* out,
    unsigned rowsPerSeq,
    unsigned numVHeads,
    unsigned numKHeads,
    unsigned headDim,
    float normEps,
    unsigned batchB,
    unsigned gate,
    const float* dtBias,
    const float* ssmA,
    const int* seqPos
) {
    mg_gated_delta_rule_op(state, q, k, v, betaRaw, alphaRaw, z, normWeight, out,
        rowsPerSeq, numVHeads, numKHeads, headDim, normEps, batchB, gate, dtBias, ssmA, seqPos);
}

// ICB twin of gated_delta_rule_kernel with padding-row handling via seqPos. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// state ... ssmA: as the eager kernel; pRowsPerSeq, pNumVHeads, pNumKHeads, pHeadDim, pNormEps, pBatchB, pGate: scalars; seqPos: [B*rowsPerSeq] i32 read.
// Launch: batchB*numVHeads blocks of headDim threads.
extern "C" __global__ void gated_delta_rule_icb_kernel(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* betaRaw,
    const float* alphaRaw,
    const float* z,
    const float* normWeight,
    float* out,
    const unsigned* pRowsPerSeq,
    const unsigned* pNumVHeads,
    const unsigned* pNumKHeads,
    const unsigned* pHeadDim,
    const float* pNormEps,
    const unsigned* pBatchB,
    const unsigned* pGate,
    const float* dtBias,
    const float* ssmA,
    const int* seqPos
) {
    mg_gated_delta_rule_op(state, q, k, v, betaRaw, alphaRaw, z, normWeight, out,
        *pRowsPerSeq, *pNumVHeads, *pNumKHeads, *pHeadDim, *pNormEps, *pBatchB, *pGate, dtBias, ssmA, seqPos);
}

// Splits a doubled-width per-head projection [query | gate] into two plain per-head buffers (qwen35 full-attention Q/gate).
// in: [seqLen, numHeads, 2*headDim] f32 read; outA, outB: [seqLen, numHeads, headDim] f32 write (first and second half per head); seqLen, numHeads, headDim: shape; gid: global thread index.
// Launch: 1D, at least seqLen*numHeads*headDim threads.
__device__ __forceinline__ void mg_deinterleave_halves_op(
    const float* in,
    float* outA,
    float* outB,
    unsigned seqLen,
    unsigned numHeads,
    unsigned headDim,
    unsigned gid
) {
    unsigned totalOut = seqLen * numHeads * headDim;
    if (gid >= totalOut) return;
    unsigned d = gid % headDim;
    unsigned rest = gid / headDim;
    unsigned h = rest % numHeads;
    unsigned row = rest / numHeads;

    size_t inBase = ((size_t)row * numHeads + h) * (2 * headDim);
    outA[gid] = in[inBase + d];
    outB[gid] = in[inBase + headDim + d];
}

// Splits a doubled-width per-head projection into two buffers (eager launch).
// in: [seqLen, numHeads, 2*headDim] f32 read; outA, outB: [seqLen, numHeads, headDim] f32 write; seqLen, numHeads, headDim: shape.
// Launch: 1D, at least seqLen*numHeads*headDim threads, 256 threads per block.
extern "C" __global__ void deinterleave_halves_kernel(
    const float* in,
    float* outA,
    float* outB,
    unsigned seqLen,
    unsigned numHeads,
    unsigned headDim
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_deinterleave_halves_op(in, outA, outB, seqLen, numHeads, headDim, gid);
}

// ICB twin of deinterleave_halves_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, outA, outB: as the eager kernel; pSeqLen, pNumHeads, pHeadDim: shape.
// Launch: 1D, at least seqLen*numHeads*headDim threads, 256 threads per block.
extern "C" __global__ void deinterleave_halves_icb_kernel(
    const float* in,
    float* outA,
    float* outB,
    const unsigned* pSeqLen,
    const unsigned* pNumHeads,
    const unsigned* pHeadDim
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_deinterleave_halves_op(in, outA, outB, *pSeqLen, *pNumHeads, *pHeadDim, gid);
}

// Reshapes the row-interleaved conv output [Q | K | V] per row into planar blocks (all rows' Q, then K, then V) for l2norm_qk_kernel and gated_delta_rule_kernel.
// in: [rows, convDim] f32 read, convDim = 2*keyDim + valueDim; out: [rows*keyDim | rows*keyDim | rows*valueDim] f32 write; rows, keyDim, valueDim: shape; gid: global thread index.
// Launch: 1D, at least rows*convDim threads.
__device__ __forceinline__ void mg_deinterleave_qkv_op(
    const float* in,
    float* out,
    unsigned rows,
    unsigned keyDim,
    unsigned valueDim,
    unsigned gid
) {
    unsigned convDim = 2 * keyDim + valueDim;
    unsigned totalOut = rows * convDim;
    if (gid >= totalOut) return;

    unsigned row = gid / convDim;
    unsigned c = gid % convDim;
    float val = in[(size_t)row * convDim + c];

    size_t qBase = 0;
    size_t kBase = (size_t)rows * keyDim;
    size_t vBase = kBase + (size_t)rows * keyDim;

    if (c < keyDim) {
        out[qBase + (size_t)row * keyDim + c] = val;
    } else if (c < 2 * keyDim) {
        out[kBase + (size_t)row * keyDim + (c - keyDim)] = val;
    } else {
        out[vBase + (size_t)row * valueDim + (c - 2 * keyDim)] = val;
    }
}

// Interleaved-QKV to planar-QKV reshape (eager launch).
// in: [rows, 2*keyDim + valueDim] f32 read; out: planar Q, K, V blocks f32 write; rows, keyDim, valueDim: shape.
// Launch: 1D, at least rows*convDim threads, 256 threads per block.
extern "C" __global__ void deinterleave_qkv_kernel(
    const float* in,
    float* out,
    unsigned rows,
    unsigned keyDim,
    unsigned valueDim
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_deinterleave_qkv_op(in, out, rows, keyDim, valueDim, gid);
}

// ICB twin of deinterleave_qkv_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, out: as the eager kernel; pRows, pKeyDim, pValueDim: shape.
// Launch: 1D, at least rows*convDim threads, 256 threads per block.
extern "C" __global__ void deinterleave_qkv_icb_kernel(
    const float* in,
    float* out,
    const unsigned* pRows,
    const unsigned* pKeyDim,
    const unsigned* pValueDim
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_deinterleave_qkv_op(in, out, *pRows, *pKeyDim, *pValueDim, gid);
}

#endif // DELTANET_CU

// Inkling short-conv history update (eager launch): causal_conv1d_update_history_kernel with the row positions always bound, so padding rows (negative positions) never enter a history.
// mixedIn: [B*rowsPerSeq, convDim] f32 read; history: [B, convDim, kernelSize-1] f32 read/write; seqPos: [B*rowsPerSeq] i32 read; convDim, kernelSize, rowsPerSeq, batchB: shape.
// Launch: 1D, at least batchB*convDim threads, 256 threads per block.
extern "C" __global__ void inkling_conv_history_kernel(
    const float* mixedIn,
    float* history,
    const int* seqPos,
    unsigned convDim,
    unsigned kernelSize,
    unsigned rowsPerSeq,
    unsigned batchB
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_causal_conv1d_update_history_op(mixedIn, history, convDim, kernelSize, rowsPerSeq, batchB, seqPos, gid);
}

// ICB twin of inkling_conv_history_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// mixedIn, history, seqPos: as the eager kernel; pConvDim, pKernelSize, pRowsPerSeq, pBatchB: shape.
// Launch: 1D, at least batchB*convDim threads, 256 threads per block.
extern "C" __global__ void inkling_conv_history_icb_kernel(
    const float* mixedIn,
    float* history,
    const int* seqPos,
    const unsigned* pConvDim,
    const unsigned* pKernelSize,
    const unsigned* pRowsPerSeq,
    const unsigned* pBatchB
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_causal_conv1d_update_history_op(mixedIn, history, *pConvDim, *pKernelSize, *pRowsPerSeq, *pBatchB, seqPos, gid);
}
