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
    for (unsigned row = groupId; row < totalRows; row += numGroups) {
        float* v = qk + (size_t)row * (size_t)headDim;
        float sumSq = 0.0f;
        for (unsigned i = laneId; i < headDim; i += 32) {
            float x = v[i];
            sumSq += x * x;
        }
        for (int off = 16; off > 0; off >>= 1) {
            sumSq += __shfl_xor_sync(0xffffffffu, sumSq, off, 32);
        }
        float invNorm = 1.0f / sqrtf(sumSq + eps);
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

// Gated delta rule scan for headDim == 128 == blockDim.x: thread tid owns state column tid and keeps its 128 entries in registers for every row of the tile (state loaded and stored once), bit-identical to mg_gated_delta_rule_op.
// Arguments as mg_gated_delta_rule_op (headDim fixed at 128).
// Launch: batchB*numVHeads blocks of 128 threads.
__device__ __forceinline__ void mg_gated_delta_rule_r128_op(
    float* state, const float* q, const float* k, const float* v, const float* betaRaw, const float* alphaRaw,
    const float* z, const float* normWeight, float* out, unsigned rowsPerSeq, unsigned numVHeads, unsigned numKHeads,
    float normEps, unsigned batchB, unsigned gate, const float* dtBias, const float* ssmA, const int* seqPos
) {
    __shared__ float qSh[128];
    __shared__ float kSh[128];
    __shared__ float sumBuf[128];
    __shared__ float redBuf[32];
    const unsigned headDim = 128u;
    unsigned bh = blockIdx.x;
    unsigned tid = threadIdx.x;
    if (bh >= batchB * numVHeads) return;
    unsigned b = bh / numVHeads;
    unsigned vHead = bh % numVHeads;
    unsigned kHead = vHead % numKHeads;
    unsigned rowBase = b * rowsPerSeq;
    float* stateHead = state + ((size_t)b * numVHeads + vHead) * headDim * headDim;

    float s[128];
#pragma unroll
    for (unsigned i = 0; i < 128u; i++) s[i] = stateHead[(size_t)i * headDim + tid];

    for (unsigned t = 0; t < rowsPerSeq; t++) {
        unsigned row = rowBase + t;
        if (seqPos != nullptr && seqPos[row] < 0) {
            out[((size_t)row * numVHeads + vHead) * headDim + tid] = 0.0f;
            continue;
        }
        if (seqPos != nullptr && t > 0 && seqPos[row] == seqPos[row - 1]) {
            out[((size_t)row * numVHeads + vHead) * headDim + tid] =
                out[((size_t)(row - 1) * numVHeads + vHead) * headDim + tid];
            continue;
        }
        const float* qRow = q + ((size_t)row * numKHeads + kHead) * headDim;
        const float* kRow = k + ((size_t)row * numKHeads + kHead) * headDim;
        const float* vRow = v + ((size_t)row * numVHeads + vHead) * headDim;
        qSh[tid] = qRow[tid];
        kSh[tid] = kRow[tid];
        __syncthreads();

        float betaT = 1.0f / (1.0f + expf(-betaRaw[(size_t)row * numVHeads + vHead]));
        float aVal = alphaRaw[(size_t)row * numVHeads + vHead] + dtBias[vHead];
        float softplusA = (aVal > 20.0f) ? aVal : logf(1.0f + expf(aVal));
        float decayT = expf(softplusA * ssmA[vHead]);

        float kqPart = kSh[tid] * qSh[tid];
        float kq = mg_dn_tg_sum(kqPart, tid, 128u, sumBuf, redBuf);

        float kvMem = 0.0f, aAcc = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 128u; i++) {
            float sdec = s[i] * decayT;
            kvMem += sdec * kSh[i];
            aAcc += sdec * qSh[i];
        }
        float deltaC = betaT * (vRow[tid] - kvMem);
        float outC = aAcc + deltaC * kq;
#pragma unroll
        for (unsigned i = 0; i < 128u; i++) s[i] = s[i] * decayT + kSh[i] * deltaC;

        float sumSq = mg_dn_tg_sum(outC * outC, tid, 128u, sumBuf, redBuf);
        float invRMS = 1.0f / sqrtf(sumSq / (float)headDim + normEps);
        const float* zRow = z + ((size_t)row * numVHeads + vHead) * headDim;
        float* outRow = out + ((size_t)row * numVHeads + vHead) * headDim;
        float gateVal = zRow[tid];
        float gateAct = gate == 1u ? 1.0f / (1.0f + expf(-gateVal)) : gateVal / (1.0f + expf(-gateVal));
        outRow[tid] = outC * invRMS * normWeight[tid] * gateAct;
        __syncthreads();
    }
#pragma unroll
    for (unsigned i = 0; i < 128u; i++) stateHead[(size_t)i * headDim + tid] = s[i];
}

// Gated delta rule recurrent scan plus fused RMSNormGated output: beta = sigmoid(betaRaw), decay = exp(softplus(alphaRaw + dtBias) * ssmA); S' = S*decay, delta_c = beta*(v_c - sum_i S'[i][c]*k[i]), S'' = S' + k (x) delta, out_c = sum_i S''[i][c]*q[i], then RMSNorm * normWeight * act(z), act = silu (gate 0, backend.DELTANET_GATE_SILU) or sigmoid (gate 1, backend.DELTANET_GATE_SIGMOID).
// state: [B, numVHeads, headDim, headDim] f32 read/write (persistent recurrent memory); q, k: [B*rowsPerSeq, numKHeads, headDim] f32 read (L2-normalised, q pre-scaled by 1/sqrt(headDim)); v, z, out: [B*rowsPerSeq, numVHeads, headDim] f32; betaRaw, alphaRaw: [B*rowsPerSeq, numVHeads] f32 raw projections; normWeight: [headDim] f32; dtBias, ssmA: [numVHeads] f32 (ssmA = -exp(A_log) precomputed, used as is); rowsPerSeq, numVHeads, numKHeads, headDim, batchB: shape; normEps: epsilon; gate: backend.DeltaNetGate of the output gate; seqPos: [B*rowsPerSeq] i32 read or null (negative = padding row, a repeated position = padding; those rows leave the state alone).
// Launch: batchB*numVHeads blocks of headDim threads (headDim <= MG_DN_MAX_HEAD_DIM, threads <= MG_DN_MAX_THREADS), one thread per state column; a block walks its sequence's rows in order. The out_c = A_c + delta_c*(k.q) identity gives one streaming pass over S for kvMem and A, a second for the update (coalesced, no spill).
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
    __shared__ float qShared[MG_DN_MAX_HEAD_DIM];
    __shared__ float kShared[MG_DN_MAX_HEAD_DIM];
    __shared__ float sumBuf[MG_DN_MAX_THREADS];
    __shared__ float redBuf[32];

    unsigned bh = blockIdx.x;
    unsigned tid = threadIdx.x;
    unsigned tgSize = blockDim.x;
    if (headDim == 128u && tgSize == 128u) {
        mg_gated_delta_rule_r128_op(state, q, k, v, betaRaw, alphaRaw, z, normWeight, out, rowsPerSeq, numVHeads,
            numKHeads, normEps, batchB, gate, dtBias, ssmA, seqPos);
        return;
    }
    if (headDim > MG_DN_MAX_HEAD_DIM || tgSize > MG_DN_MAX_THREADS) return;
    if (bh >= batchB * numVHeads) return;
    unsigned b = bh / numVHeads;
    unsigned vHead = bh % numVHeads;
    unsigned kHead = vHead % numKHeads;
    unsigned rowBase = b * rowsPerSeq;

    float* stateHead = state + ((size_t)b * numVHeads + vHead) * headDim * headDim;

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
