#ifndef ROPE_HIP
#define ROPE_HIP

#include "common.hip"
#include "kv_cache.hip"

// Adjacent-pair RoPE over `dims` axes of headDim/dims each; position = sequence index. Rotates q and, when non-null, k in place.
// q, k: [batchSize, seqLen, numHeads, headDim] f32 read/write (k may be null); batchSize, seqLen, numHeads, headDim: shape; dims: axis count; theta: frequency base; id: global thread index.
// Launch: 1D, one thread per (batch, seq, head); grid covers batchSize * seqLen * numHeads.
__device__ __forceinline__ void mg_rope2d3d_op(
    float* q,
    float* k,
    int batchSize,
    int seqLen,
    int numHeads,
    int headDim,
    int dims,
    float theta,
    unsigned int id
) {
    unsigned int totalHeads = (unsigned int)(batchSize * seqLen * numHeads);
    if (id >= totalHeads) return;

    unsigned int s = (id / (unsigned int)numHeads) % (unsigned int)seqLen;
    unsigned int offset = id * (unsigned int)headDim;

    int axisDim = headDim / dims;
    for (int d = 0; d < dims; d++) {
        float pos = (float)s;
        for (int i = 0; i < axisDim; i += 2) {
            float freq = pos / powf(theta, (float)i / (float)axisDim);
            float cosVal = cosf(freq);
            float sinVal = sinf(freq);

            unsigned int off1 = offset + d * axisDim + i;
            unsigned int off2 = offset + d * axisDim + i + 1;

            if (q) {
                float q0 = q[off1];
                float q1 = q[off2];
                q[off1] = q0 * cosVal - q1 * sinVal;
                q[off2] = q0 * sinVal + q1 * cosVal;
            }
            if (k) {
                float k0 = k[off1];
                float k1 = k[off2];
                k[off1] = k0 * cosVal - k1 * sinVal;
                k[off2] = k0 * sinVal + k1 * cosVal;
            }
        }
    }
}

// Adjacent-pair multi-axis RoPE (eager launch); see mg_rope2d3d_op.
// q, k: [batchSize, seqLen, numHeads, headDim] f32 read/write; batchSize, seqLen, numHeads, headDim: shape; dims: axis count; theta: frequency base.
// Launch: 1D, one thread per (batch, seq, head), grid covers batchSize * seqLen * numHeads.
extern "C" __global__ void rope2d3d_kernel(
    float* q,
    float* k,
    int batchSize,
    int seqLen,
    int numHeads,
    int headDim,
    int dims,
    float theta
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_rope2d3d_op(q, k, batchSize, seqLen, numHeads, headDim, dims, theta, id);
}

// Adjacent-pair RoPE of one token position: rotates q (all heads) and k (first nKVHeads heads) over the first rotaryDim dims of each head.
// q: [nHeads, headDim] f32 read/write; k: [nKVHeads, headDim] f32 read/write or null; nHeads, nKVHeads, headDim: shape; rotaryDim: rotated dims per head; pos: token position; theta: frequency base; threadId: global thread index; threadsPerGrid: grid width.
// Launch: 1D, one thread per (head, pair), grid-stride over nHeads * rotaryDim / 2.
__device__ __forceinline__ void mg_rope_pairwise_op(
    float* q,
    float* k,
    int nHeads,
    int nKVHeads,
    int headDim,
    int rotaryDim,
    int pos,
    float theta,
    unsigned int threadId,
    unsigned int threadsPerGrid
) {
    unsigned int totalThreads = (unsigned int)(nHeads * (rotaryDim / 2));
    float posVal = (float)pos;

    for (unsigned int id = threadId; id < totalThreads; id += threadsPerGrid) {
        unsigned int headIdx = id / (rotaryDim / 2);
        unsigned int i = id % (rotaryDim / 2);

        float freq = posVal / powf(theta, (float)(2 * i) / (float)rotaryDim);
        float cosVal = cosf(freq);
        float sinVal = sinf(freq);

        unsigned int qOffset = headIdx * headDim + 2 * i;
        float q0 = q[qOffset];
        float q1 = q[qOffset + 1];
        q[qOffset]     = q0 * cosVal - q1 * sinVal;
        q[qOffset + 1] = q0 * sinVal + q1 * cosVal;

        if (k != nullptr && nKVHeads > 0 && headIdx < (unsigned int)nKVHeads) {
            unsigned int kOffset = headIdx * headDim + 2 * i;
            float k0 = k[kOffset];
            float k1 = k[kOffset + 1];
            k[kOffset]     = k0 * cosVal - k1 * sinVal;
            k[kOffset + 1] = k0 * sinVal + k1 * cosVal;
        }
    }
}

// Split-half (NeoX) RoPE of one token position over the first rotaryDim dims of each head (rotaryDim <= 0 = headDim). With kCache != null, k's rotated values go to the KV-cache slot of (head, kCacheTokenPos) instead of back into k, and the unrotated dims [rotaryDim, headDim) are copied through to the cache.
// q: [nHeads, headDim] f32 read/write; k: [nKVHeads, headDim] f32 source (rewritten in place when kCache is null) or null; nHeads, nKVHeads, headDim: shape; rotaryDim: rotated dims; pos: token position; theta: frequency base; threadId: global thread index; threadsPerGrid: grid width; kCache: KV cache or null; kCacheMaxSeqLen, kCacheTokenPos, kCacheWindowSize, kCacheCircular: cache slot addressing.
// Launch: 1D, one thread per (head, pair), grid-stride over nHeads * rotaryDim / 2, then a grid-stride copy-through of the unrotated dims.
__device__ __forceinline__ void mg_rope_neox_op(
    float* q,
    float* k,
    int nHeads,
    int nKVHeads,
    int headDim,
    int rotaryDim,
    int pos,
    float theta,
    unsigned int threadId,
    unsigned int threadsPerGrid,
    float* kCache,
    int kCacheMaxSeqLen,
    int kCacheTokenPos,
    int kCacheWindowSize,
    bool kCacheCircular
) {
    if (rotaryDim <= 0) rotaryDim = headDim;
    unsigned int halfHead = (unsigned int)headDim / 2;
    unsigned int halfRot = (unsigned int)rotaryDim / 2;
    unsigned int totalThreads = (unsigned int)nHeads * halfRot;
    float posVal = (float)pos;

    for (unsigned int id = threadId; id < totalThreads; id += threadsPerGrid) {
        unsigned int headIdx = id / halfRot;
        unsigned int i = id % halfRot;

        float freq = posVal / powf(theta, (float)(2 * i) / (float)rotaryDim);
        float cosVal = cosf(freq);
        float sinVal = sinf(freq);

        unsigned int qOffset = headIdx * headDim;
        float q1 = q[qOffset + i];
        float q2 = q[qOffset + i + halfHead];
        q[qOffset + i]            = q1 * cosVal - q2 * sinVal;
        q[qOffset + i + halfHead] = q1 * sinVal + q2 * cosVal;

        if (k != nullptr && nKVHeads > 0 && headIdx < (unsigned int)nKVHeads) {
            unsigned int kOffset = headIdx * headDim;
            float k1 = k[kOffset + i];
            float k2 = k[kOffset + i + halfHead];
            float k1r = k1 * cosVal - k2 * sinVal;
            float k2r = k1 * sinVal + k2 * cosVal;
            if (kCache != nullptr) {
                long long off1 = mg_kv_cache_slot_offset((int)headIdx, (int)i, headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
                long long off2 = mg_kv_cache_slot_offset((int)headIdx, (int)(i + halfHead), headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
                if (off1 >= 0) kCache[off1] = k1r;
                if (off2 >= 0) kCache[off2] = k2r;
            } else {
                k[kOffset + i]            = k1r;
                k[kOffset + i + halfHead] = k2r;
            }
        }
    }

    if (kCache != nullptr && nKVHeads > 0 && halfRot < halfHead) {
        unsigned int remPerHead = halfHead - halfRot;
        unsigned int remTotal = (unsigned int)nKVHeads * remPerHead * 2u;
        unsigned int stride = threadsPerGrid;
        if (stride == 0) stride = 1;
        for (unsigned int rid = threadId; rid < remTotal; rid += stride) {
            unsigned int headIdx = rid / (remPerHead * 2u);
            unsigned int rr = rid % (remPerHead * 2u);
            unsigned int d = (rr < remPerHead) ? (halfRot + rr) : (halfHead + halfRot + (rr - remPerHead));
            long long off = mg_kv_cache_slot_offset((int)headIdx, (int)d, headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
            if (off >= 0) kCache[off] = k[headIdx * (unsigned int)headDim + d];
        }
    }
}

// Rows rotated per step by mg_rope_rows_op: their loads are all issued before the first sin/cos and store.
#define MG_ROPE_ROWS 4

// RoPE (adjacent pairs or neox) of the rows row0, row0 + rowStep, .. < rows by a grid-stride over the (head, pair) items:
// each item computes its frequency divisor once and rotates MG_ROPE_ROWS rows per step with all their loads issued first.
// q: [rows, nHeads, headDim] f32 read/write; k: [rows, nKVHeads, headDim] f32 read/write or null; nHeads, nKVHeads, headDim: shape; rotaryDim: rotated dims (neox: <= 0 = headDim); neox: split-half pairs instead of adjacent pairs; batchedDecode, seqPos, tokenPos: row bt's position is seqPos[bt] (or tokenPos without seqPos) in batched decode, else tokenPos + bt; row0, rowStep, rows: the rows of this thread; theta: frequency base; threadId, threadsPerGrid: grid-stride position and width.
// Launch: 1D grid-stride over (head, pair); the caller spreads the rows over grid.y.
// Same expressions as mg_rope_pairwise_op / mg_rope_neox_op, so a row gives the same bits alone and in a batch.
__device__ __forceinline__ void mg_rope_rows_op(
    float* q,
    float* k,
    int nHeads,
    int nKVHeads,
    int headDim,
    int rotaryDim,
    bool neox,
    bool batchedDecode,
    const int* seqPos,
    int tokenPos,
    unsigned int row0,
    unsigned int rowStep,
    unsigned int rows,
    float theta,
    unsigned int threadId,
    unsigned int threadsPerGrid
) {
    if (neox && rotaryDim <= 0) rotaryDim = headDim;
    unsigned int halfRot = (unsigned int)rotaryDim / 2;
    unsigned int totalThreads = (unsigned int)nHeads * halfRot;
    size_t qRow = (size_t)nHeads * (size_t)headDim;
    size_t kRow = (size_t)nKVHeads * (size_t)headDim;
    unsigned int second = neox ? (unsigned int)headDim / 2 : 1u;
    for (unsigned int id = threadId; id < totalThreads; id += threadsPerGrid) {
        unsigned int headIdx = id / halfRot;
        unsigned int i = id % halfRot;
        float denom = powf(theta, (float)(2 * i) / (float)rotaryDim);
        unsigned int off = headIdx * (unsigned int)headDim + (neox ? i : 2 * i);
        bool hasK = k != nullptr && nKVHeads > 0 && headIdx < (unsigned int)nKVHeads;
        unsigned int bt = row0;
        for (; bt + (MG_ROPE_ROWS - 1) * rowStep < rows; bt += MG_ROPE_ROWS * rowStep) {
            float c[MG_ROPE_ROWS], sn[MG_ROPE_ROWS], x1[MG_ROPE_ROWS], x2[MG_ROPE_ROWS], y1[MG_ROPE_ROWS], y2[MG_ROPE_ROWS];
#pragma unroll
            for (unsigned int r = 0; r < MG_ROPE_ROWS; ++r) {
                float* qr = q + (size_t)(bt + r * rowStep) * qRow + off;
                x1[r] = qr[0];
                x2[r] = qr[second];
                if (hasK) {
                    float* kr = k + (size_t)(bt + r * rowStep) * kRow + off;
                    y1[r] = kr[0];
                    y2[r] = kr[second];
                }
            }
#pragma unroll
            for (unsigned int r = 0; r < MG_ROPE_ROWS; ++r) {
                unsigned int row = bt + r * rowStep;
                int pos = batchedDecode ? (seqPos ? seqPos[row] : tokenPos) : tokenPos + (int)row;
                float freq = (float)pos / denom;
                c[r] = cosf(freq);
                sn[r] = sinf(freq);
            }
#pragma unroll
            for (unsigned int r = 0; r < MG_ROPE_ROWS; ++r) {
                float* qr = q + (size_t)(bt + r * rowStep) * qRow + off;
                qr[0]      = x1[r] * c[r] - x2[r] * sn[r];
                qr[second] = x1[r] * sn[r] + x2[r] * c[r];
                if (hasK) {
                    float* kr = k + (size_t)(bt + r * rowStep) * kRow + off;
                    kr[0]      = y1[r] * c[r] - y2[r] * sn[r];
                    kr[second] = y1[r] * sn[r] + y2[r] * c[r];
                }
            }
        }
        for (; bt < rows; bt += rowStep) {
            int pos = batchedDecode ? (seqPos ? seqPos[bt] : tokenPos) : tokenPos + (int)bt;
            float freq = (float)pos / denom;
            float cv = cosf(freq);
            float sv = sinf(freq);
            float* qr = q + (size_t)bt * qRow + off;
            float a = qr[0];
            float b = qr[second];
            qr[0]      = a * cv - b * sv;
            qr[second] = a * sv + b * cv;
            if (hasK) {
                float* kr = k + (size_t)bt * kRow + off;
                float ka = kr[0];
                float kb = kr[second];
                kr[0]      = ka * cv - kb * sv;
                kr[second] = ka * sv + kb * cv;
            }
        }
    }
}

// Shared body of rope_pairwise_kernel and its ICB twin: RoPE mode 0 (adjacent) or 1 (neox) for one token or a batch of rows.
// q, k: see rope_pairwise_kernel; tokenPosPtr: state block, [0] = token position, [3] = active rows (null = position 0, 1 row); numHeads, numKVHeads, headDim, theta, rotDim: rotation shape; mode: low byte 0 pairwise / 1 neox, bit 8 = batched decode; seqPos: [rows] i32 per-row positions or null.
// Launch: 1D grid-stride over (head, pair); grid.y strides the rows (row bt: seqPos[bt] when batched decode, else tokenPos + bt).
__device__ __forceinline__ void mg_rope_pairwise_entry(
    float* q,
    float* k,
    const unsigned int* tokenPosPtr,
    unsigned int numHeads,
    unsigned int numKVHeads,
    unsigned int headDim,
    float theta,
    float rotDim,
    unsigned int mode,
    const int* seqPos
) {
    unsigned int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int threadsPerGrid = gridDim.x * blockDim.x;

    unsigned int ropeMode = mode & 0xFFu;
    bool batchedDecode = (mode & 0x100u) != 0;
    unsigned int tokenPos = tokenPosPtr ? tokenPosPtr[0] : 0;
    unsigned int activeBatch = tokenPosPtr ? tokenPosPtr[3] : 1;
    if (activeBatch <= 1) {
        if (blockIdx.y != 0) return;
        if (ropeMode == 0) {
            mg_rope_pairwise_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, (int)tokenPos, theta, globalThreadId, threadsPerGrid);
        } else {
            mg_rope_neox_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, (int)tokenPos, theta, globalThreadId, threadsPerGrid,
                         nullptr, 0, 0, 0, false);
        }
    } else {
        mg_rope_rows_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, ropeMode != 0, batchedDecode, seqPos,
                        (int)tokenPos, blockIdx.y, gridDim.y, activeBatch, theta, globalThreadId, threadsPerGrid);
    }
}

// RoPE (adjacent pairs or neox, selected by mode) for one decode token, a batched-decode step or a prefill batch (eager launch).
// q: [rows, numHeads, headDim] f32 read/write; k: [rows, numKVHeads, headDim] f32 read/write or null; tokenPosPtr: state block, [0] = token position, [3] = active rows; numHeads, numKVHeads, headDim: shape; theta: frequency base; rotDim: rotated dims per head; mode: low byte 0 pairwise / 1 neox, bit 8 = batched decode (row bt uses seqPos[bt], else prefill with tokenPos + bt); seqPos: [rows] i32 or null.
// Launch: 1D grid-stride over numHeads * rotDim / 2 pairs; grid.y strides the rows.
extern "C" __global__ void rope_pairwise_kernel(
    float* q,
    float* k,
    const unsigned int* tokenPosPtr,
    unsigned int numHeads,
    unsigned int numKVHeads,
    unsigned int headDim,
    float theta,
    float rotDim,
    unsigned int mode,
    const int* seqPos
) {
    mg_rope_pairwise_entry(q, k, tokenPosPtr, numHeads, numKVHeads, headDim, theta, rotDim, mode, seqPos);
}

// ICB twin of rope_pairwise_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// q: [rows, numHeads, headDim] f32 read/write; k: [rows, numKVHeads, headDim] f32 read/write or null; tokenPosPtr: state block; pNumHeads, pNumKVHeads, pHeadDim: shape; pTheta: frequency base; pRotDim: rotated dims; pMode: as mode; seqPos: [rows] i32 or null.
// Launch: as rope_pairwise_kernel.
extern "C" __global__ void rope_pairwise_icb_kernel(
    float* q,
    float* k,
    const unsigned int* tokenPosPtr,
    const unsigned int* pNumHeads,
    const unsigned int* pNumKVHeads,
    const unsigned int* pHeadDim,
    const float* pTheta,
    const float* pRotDim,
    const unsigned int* pMode,
    const int* seqPos
) {
    mg_rope_pairwise_entry(q, k, tokenPosPtr, *pNumHeads, *pNumKVHeads, *pHeadDim, *pTheta, *pRotDim, *pMode, seqPos);
}

// Axis (0 T, 1 H, 2 W) that frequency i of a three-axis rotation takes its position from: T H W T H W ... until an axis has all its frequencies, then T.
// i: frequency index; pairsH, pairsW: frequencies of the H and the W axis (both 0 = everything on axis 0).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned int mg_rope_axis(unsigned int i, unsigned int pairsH, unsigned int pairsW) {
    const unsigned int m = i % 3u;
    return (m == 1u && i < 3u * pairsH) ? 1u : (m == 2u && i < 3u * pairsW) ? 2u : 0u;
}

// Rotates one pair (a, b) by the angle whose cosine and sine are c and s.
// a, b: the pair, read and written.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_rope_turn(float& a, float& b, float c, float s) {
    const float x = a, y = b;
    a = x * c - y * s;
    b = x * s + y * c;
}

// RoPE inside the leading rotary dims of every head: dim i pairs with dim i + rotDim/2, dims from rotDim on stay (neox mode of rope_pairwise pairs i with i + headDim/2 whatever rotDim is). Scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// q: [rows, numHeads, headDim] f32 read/write; k: [rows, numKVHeads, headDim] f32 read/write or null; state: state block, [0] = token position, [3] = active rows; pNumHeads, pNumKVHeads, pHeadDim, pRotDim (even), pTheta: shape and frequency base; pBatchedDecode: 1 = positions[row], 0 = token position + row; pAxisStride: 0, or the entries between the T, H and W positions of a row, which positions then holds; pPairsH, pPairsW: as mg_rope_axis; positions: i32 read or null, negative = padding row, left alone.
// Launch: 1D grid-stride over numHeads * rotDim / 2 pairs; grid.y strides the rows.
extern "C" __global__ void rope_leading_kernel(
    float* q, float* k, const unsigned int* state,
    const unsigned int* pNumHeads, const unsigned int* pNumKVHeads, const unsigned int* pHeadDim, const unsigned int* pRotDim, const float* pTheta,
    const unsigned int* pBatchedDecode, const unsigned int* pAxisStride, const unsigned int* pPairsH, const unsigned int* pPairsW, const int* positions
) {
    const unsigned int heads = *pNumHeads, kvHeads = k ? *pNumKVHeads : 0u, headDim = *pHeadDim, half = *pRotDim / 2u, stride = *pAxisStride;
    const unsigned int rows = state[3] > 1u ? state[3] : 1u;
    const bool own = positions && (stride > 0u || *pBatchedDecode != 0u);
    for (unsigned int id = blockIdx.x * blockDim.x + threadIdx.x; id < heads * half; id += gridDim.x * blockDim.x) {
        const unsigned int head = id / half, i = id % half;
        const float denom = powf(*pTheta, (float)(2u * i) / (float)(2u * half));
        const unsigned int axis = mg_rope_axis(i, *pPairsH, *pPairsW) * stride;
        for (unsigned int row = blockIdx.y; row < rows; row += gridDim.y) {
            if (own && positions[row] < 0) continue;
            const int pos = own ? positions[axis + row] : (int)state[0] + (*pBatchedDecode != 0u ? 0 : (int)row);
            const float ang = (float)pos / denom, c = cosf(ang), s = sinf(ang);
            float* qh = q + ((size_t)row * heads + head) * headDim + i;
            mg_rope_turn(qh[0], qh[half], c, s);
            if (head < kvHeads) {
                float* kh = k + ((size_t)row * kvHeads + head) * headDim + i;
                mg_rope_turn(kh[0], kh[half], c, s);
            }
        }
    }
}

// Shared body of rope_neox_kvstore_kernel and its ICB twin: neox RoPE whose rotated k goes straight into the KV cache.
// q, k, kCache: see rope_neox_kvstore_kernel; state: state block, [0] = token position, [1] = cache length (null = 0 and 4096); numHeads, numKVHeads, headDim, theta, rotDim: rotation shape; windowSize: ring length (0 = linear cache); circular: nonzero = ring mode.
// Launch: 1D grid-stride over (head, pair).
__device__ __forceinline__ void mg_rope_neox_kcachefuse_entry(
    float* q,
    float* k,
    float* kCache,
    const unsigned int* state,
    unsigned int numHeads,
    unsigned int numKVHeads,
    unsigned int headDim,
    float theta,
    float rotDim,
    unsigned int windowSize,
    unsigned int circular
) {
    unsigned int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int threadsPerGrid = gridDim.x * blockDim.x;
    int tokenPos = state ? (int)state[0] : 0;
    int maxSeqLen = state ? (int)state[1] : 4096;
    mg_rope_neox_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, tokenPos, theta,
                 globalThreadId, threadsPerGrid,
                 kCache, maxSeqLen, tokenPos, (int)windowSize, circular != 0);
}

// Neox RoPE for one decode token with the rotated k written straight into the KV cache (eager launch).
// q: [numHeads, headDim] f32 read/write; k: [numKVHeads, headDim] f32 source; kCache: [numKVHeads, maxSeqLen, headDim] f32 write; state: state block, [0] = token position, [1] = cache length; numHeads, numKVHeads, headDim: shape; theta: frequency base; rotDim: rotated dims per head; windowSize: ring length (0 = linear); circular: nonzero = ring mode.
// Launch: 1D grid-stride over numHeads * rotDim / 2 pairs.
extern "C" __global__ void rope_neox_kvstore_kernel(
    float* q,
    float* k,
    float* kCache,
    const unsigned int* state,
    unsigned int numHeads,
    unsigned int numKVHeads,
    unsigned int headDim,
    float theta,
    float rotDim,
    unsigned int windowSize,
    unsigned int circular
) {
    mg_rope_neox_kcachefuse_entry(q, k, kCache, state, numHeads, numKVHeads, headDim, theta, rotDim, windowSize, circular);
}

// ICB twin of rope_neox_kvstore_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// q, k, kCache, state: as the eager kernel; pNumHeads, pNumKVHeads, pHeadDim: shape; pTheta: frequency base; pRotDim: rotated dims; pWindowSize: ring length; pCircular: ring-mode flag.
// Launch: as rope_neox_kvstore_kernel.
extern "C" __global__ void rope_neox_kvstore_icb_kernel(
    float* q,
    float* k,
    float* kCache,
    const unsigned int* state,
    const unsigned int* pNumHeads,
    const unsigned int* pNumKVHeads,
    const unsigned int* pHeadDim,
    const float* pTheta,
    const float* pRotDim,
    const unsigned int* pWindowSize,
    const unsigned int* pCircular
) {
    mg_rope_neox_kcachefuse_entry(q, k, kCache, state, *pNumHeads, *pNumKVHeads, *pHeadDim, *pTheta, *pRotDim, *pWindowSize, *pCircular);
}

// Qwen2-VL vision 2D RoPE over a whole token batch: split-half pairing, the first quarter of the half-dim uses hPos[token], the second quarter wPos[token], both with the same quarter-length frequency table. Full headDim is rotated.
// q, k: [seqLen, nHeads, headDim] f32 read/write (k may be null); hPos, wPos: [seqLen] i32 row/column positions; seqLen, nHeads, headDim: shape; theta: frequency base; id: global thread index.
// Launch: 1D, one thread per (token, head, pair); grid covers seqLen * nHeads * headDim / 2.
__device__ __forceinline__ void mg_vision_rope2d_op(
    float* q,
    float* k,
    const int* hPos,
    const int* wPos,
    int seqLen,
    int nHeads,
    int headDim,
    float theta,
    unsigned int id
) {
    unsigned int halfHead = (unsigned int)headDim / 2;
    unsigned int quarter = halfHead / 2;
    unsigned int perToken = (unsigned int)nHeads * halfHead;
    unsigned int total = (unsigned int)seqLen * perToken;
    if (id >= total) return;

    unsigned int tok = id / perToken;
    unsigned int rem = id % perToken;
    unsigned int headIdx = rem / halfHead;
    unsigned int i = rem % halfHead;

    float posVal;
    unsigned int freqIdx;
    if (i < quarter) {
        posVal = (float)hPos[tok];
        freqIdx = i;
    } else {
        posVal = (float)wPos[tok];
        freqIdx = i - quarter;
    }
    float freq = posVal / powf(theta, (float)(2 * freqIdx) / (float)halfHead);
    float cosVal = cosf(freq);
    float sinVal = sinf(freq);

    size_t base = (size_t)tok * (size_t)nHeads * (size_t)headDim + (size_t)headIdx * (size_t)headDim;
    float q1 = q[base + i];
    float q2 = q[base + i + halfHead];
    q[base + i]            = q1 * cosVal - q2 * sinVal;
    q[base + i + halfHead] = q1 * sinVal + q2 * cosVal;

    if (k != nullptr) {
        float k1 = k[base + i];
        float k2 = k[base + i + halfHead];
        k[base + i]            = k1 * cosVal - k2 * sinVal;
        k[base + i + halfHead] = k1 * sinVal + k2 * cosVal;
    }
}

// Qwen2-VL vision 2D RoPE (eager launch); see mg_vision_rope2d_op.
// q, k: [seqLen, nHeads, headDim] f32 read/write; hPos, wPos: [seqLen] i32; seqLen, nHeads, headDim: shape; theta: frequency base.
// Launch: 1D, one thread per (token, head, pair); grid covers seqLen * nHeads * headDim / 2.
extern "C" __global__ void vision_rope2d_kernel(
    float* q,
    float* k,
    const int* hPos,
    const int* wPos,
    int seqLen,
    int nHeads,
    int headDim,
    float theta
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_vision_rope2d_op(q, k, hPos, wPos, seqLen, nHeads, headDim, theta, id);
}

// Axial 2D RoPE of the Pixtral towers: neighbouring dims (2t, 2t+1) are a pair, the first half of the head turns with the row, the second with the column. The frequencies theta^(-2t'/headDim) are dealt out in turn: even t' to the rows, odd t' to the columns (vision_rope2d gives both axes the same ones).
// x: [rows, heads, headDim] f32 read/write; hPos, wPos: [rows] i32 read; rows, heads, headDim: shape, headDim a multiple of 4; theta: frequency base.
// Launch: 1D, at least rows*heads*headDim/2 threads.
extern "C" __global__ void rope_axial_kernel(float* x, const int* hPos, const int* wPos, int rows, int heads, int headDim, float theta) {
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned pairs = (unsigned)headDim / 2u, quarter = pairs / 2u;
    const size_t perRow = (size_t)heads * pairs;
    if (id >= (size_t)rows * perRow) return;
    const unsigned t = (unsigned)(id % pairs), row = (unsigned)(id / perRow);
    const bool column = t >= quarter;
    const unsigned f = column ? 2u * (t - quarter) + 1u : 2u * t;
    const float ang = (float)(column ? wPos : hPos)[row] / powf(theta, (float)(2u * f) / (float)headDim);
    const float c = cosf(ang), s = sinf(ang), a = x[2 * id], b = x[2 * id + 1];
    x[2 * id] = a * c - b * s;
    x[2 * id + 1] = a * s + b * c;
}

// Gemma-4 vision-tower axial 2D RoPE: two independent rotate-half rotations of headDim/4, the x-keyed pair in the first half of the head and the y-keyed pair in the second; one thread does both since they share the frequency.
// q, k: [seqLen, nHeads, headDim] f32 read/write (k may be null); xPos, yPos: [seqLen] i32 positions; seqLen, nHeads, headDim: shape; theta: frequency base; id: global thread index.
// Launch: 1D, one thread per (token, head, m < headDim/4); grid covers seqLen * nHeads * headDim / 4.
__device__ __forceinline__ void mg_gemma4_vision_rope_op(
    float* q,
    float* k,
    const int* xPos,
    const int* yPos,
    int seqLen,
    int nHeads,
    int headDim,
    float theta,
    unsigned int id
) {
    unsigned int halfDim = (unsigned int)headDim / 2;
    unsigned int quarter = halfDim / 2;
    unsigned int perToken = (unsigned int)nHeads * quarter;
    unsigned int total = (unsigned int)seqLen * perToken;
    if (id >= total) return;

    unsigned int tok = id / perToken;
    unsigned int rem = id % perToken;
    unsigned int headIdx = rem / quarter;
    unsigned int m = rem % quarter;

    float invFreq = 1.0f / powf(theta, (float)(2 * m) / (float)halfDim);
    float angleX = (float)xPos[tok] * invFreq;
    float angleY = (float)yPos[tok] * invFreq;
    float cx = cosf(angleX), sx = sinf(angleX);
    float cy = cosf(angleY), sy = sinf(angleY);

    size_t base = (size_t)tok * (size_t)nHeads * (size_t)headDim + (size_t)headIdx * (size_t)headDim;

    float q1 = q[base + m], q2 = q[base + quarter + m];
    q[base + m]           = q1 * cx - q2 * sx;
    q[base + quarter + m] = q2 * cx + q1 * sx;

    float q3 = q[base + halfDim + m], q4 = q[base + halfDim + quarter + m];
    q[base + halfDim + m]           = q3 * cy - q4 * sy;
    q[base + halfDim + quarter + m] = q4 * cy + q3 * sy;

    if (k != nullptr) {
        float k1 = k[base + m], k2 = k[base + quarter + m];
        k[base + m]           = k1 * cx - k2 * sx;
        k[base + quarter + m] = k2 * cx + k1 * sx;

        float k3 = k[base + halfDim + m], k4 = k[base + halfDim + quarter + m];
        k[base + halfDim + m]           = k3 * cy - k4 * sy;
        k[base + halfDim + quarter + m] = k4 * cy + k3 * sy;
    }
}

// Gemma-4 vision axial 2D RoPE (eager launch); see mg_gemma4_vision_rope_op.
// q, k: [seqLen, nHeads, headDim] f32 read/write; xPos, yPos: [seqLen] i32; seqLen, nHeads, headDim: shape; theta: frequency base.
// Launch: 1D, one thread per (token, head, m < headDim/4); grid covers seqLen * nHeads * headDim / 4 (Gemma4VisionRoPE dispatch).
extern "C" __global__ void gemma4_vision_rope_kernel(
    float* q,
    float* k,
    const int* xPos,
    const int* yPos,
    int seqLen,
    int nHeads,
    int headDim,
    float theta
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_gemma4_vision_rope_op(q, k, xPos, yPos, seqLen, nHeads, headDim, theta, id);
}

// Adjacent-pair RoPE with the position passed by value, for eager callers that know it at dispatch time (e.g. the TTS flow LM); same rotation as rope_pairwise_kernel.
// q: [numHeads, headDim] f32 read/write; k: [numKVHeads, headDim] f32 read/write or null; numHeads, numKVHeads, headDim: shape; pos: token position; theta: frequency base.
// Launch: 1D grid-stride over numHeads * headDim / 2 pairs.
extern "C" __global__ void rope_interleaved_kernel(
    float* q,
    float* k,
    unsigned int numHeads,
    unsigned int numKVHeads,
    unsigned int headDim,
    int pos,
    float theta
) {
    unsigned int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int threadsPerGrid = gridDim.x * blockDim.x;
    mg_rope_pairwise_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim, pos, theta, globalThreadId, threadsPerGrid);
}

// rope_interleaved_kernel over several consecutive rows: row r takes position startPos + r.
// q: [numRows, numHeads, headDim] f32 read/write; k: [numRows, numKVHeads, headDim] f32 read/write or null (may point into a KV-cache block); numRows: row count; numHeads, numKVHeads, headDim: shape; startPos: position of row 0; theta: frequency base.
// Launch: 2D, x grid-strides over numHeads * headDim / 2 pairs, blockIdx.y = row (< numRows).
extern "C" __global__ void rope_interleaved_batched_kernel(
    float* q,
    float* k,
    unsigned int numRows,
    unsigned int numHeads,
    unsigned int numKVHeads,
    unsigned int headDim,
    int startPos,
    float theta
) {
    unsigned int row = blockIdx.y;
    if (row >= numRows) return;
    unsigned int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int threadsPerGrid = gridDim.x * blockDim.x;
    float* qRow = q + (size_t)row * (size_t)numHeads * (size_t)headDim;
    float* kRow = k ? (k + (size_t)row * (size_t)numKVHeads * (size_t)headDim) : nullptr;
    mg_rope_pairwise_op(qRow, kRow, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim, startPos + (int)row, theta, globalThreadId, threadsPerGrid);
}

// Qwen2-VL multimodal RoPE for a prefill batch: pair i takes its position from axis T, H or W by section (sec0, sec1, rest), frequency theta^(-2i/headDim); mode 1 pairs (i, i+headDim/2), else (2i, 2i+1). Must use the same pairing as the model's plain RoPE.
// q: [numRows, nHeads, headDim] f32 read/write; k: [numRows, nKVHeads, headDim] f32 read/write or null; positions: [3, numRows] i32 (T, H, W); numRows: row count; nHeads, nKVHeads, headDim: shape; sec0, sec1: pair counts of the T and H sections; theta: frequency base; mode: 0 interleaved, 1 neox; id: global thread index.
// Launch: 1D, one thread per (row, head, pair); grid covers numRows * nHeads * headDim / 2.
__device__ __forceinline__ void mg_mrope_rotate_op(
    float* q,
    float* k,
    const int* positions,
    int numRows,
    int nHeads,
    int nKVHeads,
    int headDim,
    int sec0,
    int sec1,
    float theta,
    int mode,
    unsigned int id
) {
    int halfHead = headDim / 2;
    int sec2 = halfHead - sec0 - sec1;
    if (sec2 < 0) return;
    unsigned int perRow = (unsigned int)(nHeads * halfHead);
    unsigned int total = (unsigned int)numRows * perRow;
    if (id >= total) return;

    unsigned int tok = id / perRow;
    unsigned int rem = id % perRow;
    unsigned int headIdx = rem / (unsigned int)halfHead;
    unsigned int i = rem % (unsigned int)halfHead;

    int axis;
    if ((int)i < sec0) {
        axis = 0;
    } else if ((int)i < sec0 + sec1) {
        axis = 1;
    } else {
        axis = 2;
    }
    float posVal = (float)positions[axis * numRows + (int)tok];

    float freq = posVal / powf(theta, (float)(2 * (int)i) / (float)headDim);
    float cosVal = cosf(freq);
    float sinVal = sinf(freq);

    unsigned int idxA, idxB;
    if (mode == 1) {
        idxA = i;
        idxB = i + (unsigned int)halfHead;
    } else {
        idxA = 2 * i;
        idxB = 2 * i + 1;
    }

    size_t qBase = (size_t)tok * (size_t)nHeads * (size_t)headDim + (size_t)headIdx * (size_t)headDim;
    float q1 = q[qBase + idxA];
    float q2 = q[qBase + idxB];
    q[qBase + idxA] = q1 * cosVal - q2 * sinVal;
    q[qBase + idxB] = q1 * sinVal + q2 * cosVal;

    if (k != nullptr && (int)headIdx < nKVHeads) {
        size_t kBase = (size_t)tok * (size_t)nKVHeads * (size_t)headDim + (size_t)headIdx * (size_t)headDim;
        float k1 = k[kBase + idxA];
        float k2 = k[kBase + idxB];
        k[kBase + idxA] = k1 * cosVal - k2 * sinVal;
        k[kBase + idxB] = k1 * sinVal + k2 * cosVal;
    }
}

// Qwen2-VL multimodal RoPE (eager launch); see mg_mrope_rotate_op.
// q, k, positions: as mg_mrope_rotate_op; numRows: row count; nHeads, nKVHeads, headDim: shape; sec0, sec1: section pair counts; theta: frequency base; mode: 0 interleaved, 1 neox.
// Launch: 1D, one thread per (row, head, pair); grid covers numRows * nHeads * headDim / 2.
extern "C" __global__ void mrope_rotate_kernel(
    float* q,
    float* k,
    const int* positions,
    int numRows,
    int nHeads,
    int nKVHeads,
    int headDim,
    int sec0,
    int sec1,
    float theta,
    int mode
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_mrope_rotate_op(q, k, positions, numRows, nHeads, nKVHeads, headDim, sec0, sec1, theta, mode, id);
}

// ICB twin of mrope_rotate_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// q, k, positions: as the eager kernel; pNumRows, pNHeads, pNKVHeads, pHeadDim: shape; pSec0, pSec1: section pair counts; pTheta: frequency base; pMode: pairing mode.
// Launch: as mrope_rotate_kernel.
extern "C" __global__ void mrope_rotate_icb_kernel(
    float* q,
    float* k,
    const int* positions,
    const int* pNumRows,
    const int* pNHeads,
    const int* pNKVHeads,
    const int* pHeadDim,
    const int* pSec0,
    const int* pSec1,
    const float* pTheta,
    const int* pMode
) {
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_mrope_rotate_op(q, k, positions, *pNumRows, *pNHeads, *pNKVHeads, *pHeadDim, *pSec0, *pSec1, *pTheta, *pMode, id);
}


// rope_interleaved_kernel with the position read from state[0], so a compiled program serves every decode step (backend/mathState.go).
// q: [numHeads, headDim] f32 read/write; k: [numKVHeads, headDim] f32 read/write or null; state: i32 state block, [0] = token position; numHeads, numKVHeads, headDim: shape; theta: frequency base.
// Launch: 1D grid-stride over numHeads * headDim / 2 pairs.
extern "C" __global__ void rope_interleaved_dev_kernel(
    float* q, float* k, const int* state, unsigned int numHeads, unsigned int numKVHeads, unsigned int headDim, float theta
) {
    unsigned int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int threadsPerGrid = gridDim.x * blockDim.x;
    mg_rope_pairwise_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim, state[0], theta, globalThreadId, threadsPerGrid);
}

// rope_interleaved_batched_kernel with the start position read from state[0] (backend/mathState.go).
// q: [numRows, numHeads, headDim] f32 read/write; k: [numRows, numKVHeads, headDim] f32 read/write or null; state: i32 state block, [0] = start position; numRows: row count; numHeads, numKVHeads, headDim: shape; theta: frequency base.
// Launch: 2D, x grid-strides over numHeads * headDim / 2 pairs, blockIdx.y = row (< numRows).
extern "C" __global__ void rope_interleaved_batched_dev_kernel(
    float* q, float* k, const int* state, unsigned int numRows, unsigned int numHeads, unsigned int numKVHeads, unsigned int headDim, float theta
) {
    unsigned int row = blockIdx.y;
    if (row >= numRows) return;
    unsigned int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int threadsPerGrid = gridDim.x * blockDim.x;
    float* qRow = q + (size_t)row * (size_t)numHeads * (size_t)headDim;
    float* kRow = k ? (k + (size_t)row * (size_t)numKVHeads * (size_t)headDim) : nullptr;
    mg_rope_pairwise_op(qRow, kRow, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim, state[0] + (int)row, theta, globalThreadId, threadsPerGrid);
}
#endif // ROPE_HIP
