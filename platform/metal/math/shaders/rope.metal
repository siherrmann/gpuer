#include <metal_stdlib>
using namespace metal;

// In-place RoPE of one (token, head, pair) of q with optional position scaling: scaleType 1/2 divide the position by scalingFactor, 3 pairs (i, i+headDim/2) instead of (2i, 2i+1), 4 rotates only the first 32 pairs (d_rotary 64).
// q: [batchSize, seqLen, numHeads, headDim] f32 read/write; batchSize, seqLen, numHeads, headDim: shape; startPos: position of sequence index 0; theta: frequency base; scaleType: scaling/pairing mode; scalingFactor: position divisor; id: global thread index.
// Launch: 1D, one thread per (token, head, pair); grid covers batchSize * seqLen * numHeads * headDim / 2.
inline void mg_rope_standalone(
    device float* q,
    int batchSize,
    int seqLen,
    int numHeads,
    int headDim,
    int startPos,
    float theta,
    int scaleType,
    float scalingFactor,
    uint id
) {
    uint halfDim = headDim / 2;
    uint totalThreads = batchSize * seqLen * numHeads * halfDim;
    if (id >= totalThreads) return;

    uint headIdx = id / halfDim;
    uint i = id % halfDim;

    uint s = (headIdx / numHeads) % seqLen;
    uint pos = startPos + s;
    uint offset = headIdx * headDim;

    float posVal = (float)pos;
    if (scaleType == 1 || scaleType == 2) {
        posVal /= scalingFactor;
    }
    float cosVal = 1.0f;
    float sinVal = 0.0f;
    if (scaleType == 4) { // Partial RoPE (d_rotary=64)
        if (i < 32) {
            float freq = posVal / pow(theta, (float)(2 * i) / 64.0f);
            cosVal = cos(freq);
            sinVal = sin(freq);
        }
    } else {
        uint rotHalf = halfDim;
        if (i < rotHalf) {
            float freq = posVal / pow(theta, (float)(2 * i) / (float)headDim);
            cosVal = cos(freq);
            sinVal = sin(freq);
        }
    }

    if (scaleType == 3) {
        float q1 = q[offset + i];
        float q2 = q[offset + i + halfDim];
        q[offset + i] = q1 * cosVal - q2 * sinVal;
        q[offset + i + halfDim] = q1 * sinVal + q2 * cosVal;
    } else {
        float q1 = q[offset + 2 * i];
        float q2 = q[offset + 2 * i + 1];
        q[offset + 2 * i] = q1 * cosVal - q2 * sinVal;
        q[offset + 2 * i + 1] = q1 * sinVal + q2 * cosVal;
    }
}

// Adjacent-pair RoPE over `dims` axes of headDim/dims each; position = sequence index. Rotates q and, when non-null, k in place.
// q, k: [batchSize, seqLen, numHeads, headDim] f32 read/write (k may be null); batchSize, seqLen, numHeads, headDim: shape; dims: axis count; theta: frequency base; id: global thread index.
// Launch: 1D, one thread per (batch, seq, head); grid covers batchSize * seqLen * numHeads.
inline void mg_rope2d3d_op(
    device float* q,
    device float* k,
    int batchSize,
    int seqLen,
    int numHeads,
    int headDim,
    int dims,
    float theta,
    uint id
) {
    uint totalHeads = batchSize * seqLen * numHeads;
    if (id >= totalHeads) return;

    uint s = (id / numHeads) % seqLen;
    uint offset = id * headDim;

    for (int d = 0; d < dims; d++) {
        float pos = (float)s;
        for (int i = 0; i < headDim/dims; i += 2) {
            float freq = pos / pow(theta, (float)i / (float)(headDim/dims));
            float cosVal = cos(freq);
            float sinVal = sin(freq);

            uint off1 = offset + d*(headDim/dims) + i;
            uint off2 = offset + d*(headDim/dims) + i + 1;

                    float q0 = q[off1];
            float q1 = q[off2];
            q[off1] = q0*cosVal - q1*sinVal;
            q[off2] = q0*sinVal + q1*cosVal;

            if (k) {
                float k0 = k[off1];
                float k1 = k[off2];
                k[off1] = k0*cosVal - k1*sinVal;
                k[off2] = k0*sinVal + k1*cosVal;
            }
        }
    }
}

// Adjacent-pair multi-axis RoPE (eager launch); see mg_rope2d3d_op.
// q, k: [batchSize, seqLen, numHeads, headDim] f32 read/write; batchSize, seqLen, numHeads, headDim: shape; dims: axis count; theta: frequency base.
// Launch: 1D, one thread per (batch, seq, head), grid covers batchSize * seqLen * numHeads.
kernel void rope2d3d_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant int32_t& batchSize [[buffer(2)]],
    constant int32_t& seqLen [[buffer(3)]],
    constant int32_t& numHeads [[buffer(4)]],
    constant int32_t& headDim [[buffer(5)]],
    constant int32_t& dims [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    uint id [[thread_position_in_grid]]
) {
    mg_rope2d3d_op(q, k, (int)batchSize, (int)seqLen, (int)numHeads, (int)headDim, (int)dims, theta, id);
}

// Adjacent-pair RoPE of one token position: rotates q (all heads) and k (first nKVHeads heads) over the first rotaryDim dims of each head.
// q: [nHeads, headDim] f32 read/write; k: [nKVHeads, headDim] f32 read/write or null; nHeads, nKVHeads, headDim: shape; rotaryDim: rotated dims per head; pos: token position; theta: frequency base; threadId: global thread index; threadsPerGrid: grid width (0 = single pass).
// Launch: 1D, one thread per (head, pair), grid-stride over nHeads * rotaryDim / 2.
inline void mg_rope_pairwise_op(
    device float* q,
    device float* k,
    int nHeads,
    int nKVHeads,
    int headDim,
    int rotaryDim,
    int pos,
    float theta,
    uint threadId,
    uint threadsPerGrid = 0
) {
    uint totalThreads = (uint)(nHeads * (rotaryDim / 2));
    float posVal = (float)pos;

    if (threadsPerGrid == 0) {
        if (threadId < totalThreads) {
            uint headIdx = threadId / (rotaryDim / 2);
            uint i = threadId % (rotaryDim / 2);

            float freq = posVal / pow(theta, (float)(2 * i) / (float)rotaryDim);
            float cosVal = cos(freq);
            float sinVal = sin(freq);

            uint qOffset = headIdx * headDim + 2 * i;
            float q0 = q[qOffset];
            float q1 = q[qOffset + 1];
            q[qOffset]     = q0 * cosVal - q1 * sinVal;
            q[qOffset + 1] = q0 * sinVal + q1 * cosVal;

            if (k != nullptr && nKVHeads > 0 && headIdx < (uint)nKVHeads) {
                uint kOffset = headIdx * headDim + 2 * i;
                float k0 = k[kOffset];
                float k1 = k[kOffset + 1];
                k[kOffset]     = k0 * cosVal - k1 * sinVal;
                k[kOffset + 1] = k0 * sinVal + k1 * cosVal;
            }
        }
    } else {
        for (uint id = threadId; id < totalThreads; id += threadsPerGrid) {
            uint headIdx = id / (rotaryDim / 2);
            uint i = id % (rotaryDim / 2);

            float freq = posVal / pow(theta, (float)(2 * i) / (float)rotaryDim);
            float cosVal = cos(freq);
            float sinVal = sin(freq);

            uint qOffset = headIdx * headDim + 2 * i;
            float q0 = q[qOffset];
            float q1 = q[qOffset + 1];
            q[qOffset]     = q0 * cosVal - q1 * sinVal;
            q[qOffset + 1] = q0 * sinVal + q1 * cosVal;

            if (k != nullptr && nKVHeads > 0 && headIdx < (uint)nKVHeads) {
                uint kOffset = headIdx * headDim + 2 * i;
                float k0 = k[kOffset];
                float k1 = k[kOffset + 1];
                k[kOffset]     = k0 * cosVal - k1 * sinVal;
                k[kOffset + 1] = k0 * sinVal + k1 * cosVal;
            }
        }
    }
}

// Split-half (NeoX) RoPE of one token position over the first rotaryDim dims of each head (rotaryDim <= 0 = headDim). With kCache != null, k's rotated values go to the KV-cache slot of (head, kCacheTokenPos) instead of back into k, and the unrotated dims [rotaryDim, headDim) are copied through to the cache.
// q: [nHeads, headDim] f32 read/write; k: [nKVHeads, headDim] f32 source (rewritten in place when kCache is null) or null; nHeads, nKVHeads, headDim: shape; rotaryDim: rotated dims; pos: token position; theta: frequency base; threadId: global thread index; threadsPerGrid: grid width (0 = single pass; must be > 0 when kCache is set); kCache: KV cache or null; kCacheMaxSeqLen, kCacheTokenPos, kCacheWindowSize, kCacheCircular: cache slot addressing.
// Launch: 1D, one thread per (head, pair), grid-stride over nHeads * rotaryDim / 2, then a grid-stride copy-through of the unrotated dims.
inline void mg_rope_neox_op(
    device float* q,
    device float* k,
    int nHeads,
    int nKVHeads,
    int headDim,
    int rotaryDim,
    int pos,
    float theta,
    uint threadId,
    uint threadsPerGrid = 0,
    device float* kCache = nullptr,
    int kCacheMaxSeqLen = 0,
    int kCacheTokenPos = 0,
    int kCacheWindowSize = 0,
    bool kCacheCircular = false
) {
    if (rotaryDim <= 0) rotaryDim = headDim;
    uint halfHead = (uint)headDim / 2;
    uint halfRot = (uint)rotaryDim / 2;
    uint totalThreads = (uint)nHeads * halfRot;
    float posVal = float(pos);

    if (threadsPerGrid == 0) {
        if (threadId < totalThreads) {
            uint headIdx = threadId / halfRot;
            uint i = threadId % halfRot;

            float freq = posVal / pow(theta, (float)(2 * i) / (float)rotaryDim);
            float cosVal = cos(freq);
            float sinVal = sin(freq);

            uint qOffset = headIdx * headDim;
            float q1 = q[qOffset + i];
            float q2 = q[qOffset + i + halfHead];
            q[qOffset + i]            = q1 * cosVal - q2 * sinVal;
            q[qOffset + i + halfHead] = q1 * sinVal + q2 * cosVal;

            if (k != nullptr && nKVHeads > 0 && headIdx < (uint)nKVHeads) {
                uint kOffset = headIdx * headDim;
                float k1 = k[kOffset + i];
                float k2 = k[kOffset + i + halfHead];
                float k1r = k1 * cosVal - k2 * sinVal;
                float k2r = k1 * sinVal + k2 * cosVal;
                if (kCache != nullptr) {
                    long off1 = mg_kv_cache_slot_offset((int)headIdx, (int)i, headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
                    long off2 = mg_kv_cache_slot_offset((int)headIdx, (int)(i + halfHead), headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
                    if (off1 >= 0) kCache[off1] = k1r;
                    if (off2 >= 0) kCache[off2] = k2r;
                } else {
                    k[kOffset + i]            = k1r;
                    k[kOffset + i + halfHead] = k2r;
                }
            }
        }
    } else {
        for (uint id = threadId; id < totalThreads; id += threadsPerGrid) {
            uint headIdx = id / halfRot;
            uint i = id % halfRot;

            float freq = posVal / pow(theta, (float)(2 * i) / (float)rotaryDim);
            float cosVal = cos(freq);
            float sinVal = sin(freq);

            uint qOffset = headIdx * headDim;
            float q1 = q[qOffset + i];
            float q2 = q[qOffset + i + halfHead];
            q[qOffset + i]            = q1 * cosVal - q2 * sinVal;
            q[qOffset + i + halfHead] = q1 * sinVal + q2 * cosVal;

            if (k != nullptr && nKVHeads > 0 && headIdx < (uint)nKVHeads) {
                uint kOffset = headIdx * headDim;
                float k1 = k[kOffset + i];
                float k2 = k[kOffset + i + halfHead];
                float k1r = k1 * cosVal - k2 * sinVal;
                float k2r = k1 * sinVal + k2 * cosVal;
                if (kCache != nullptr) {
                    long off1 = mg_kv_cache_slot_offset((int)headIdx, (int)i, headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
                    long off2 = mg_kv_cache_slot_offset((int)headIdx, (int)(i + halfHead), headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
                    if (off1 >= 0) kCache[off1] = k1r;
                    if (off2 >= 0) kCache[off2] = k2r;
                } else {
                    k[kOffset + i]            = k1r;
                    k[kOffset + i + halfHead] = k2r;
                }
            }
        }
    }

    // Copy-through the non-rotary remainder dims [rotaryDim, headDim) — the
    // ranges [halfRot, halfHead) and [halfHead+halfRot, headDim) — straight
    // to the cache. RoPE never touches them; without this they'd silently
    // never reach the cache when kCache fusion is active and rotaryDim <
    // headDim. No-op when fully rotated (halfRot == halfHead).
    if (kCache != nullptr && nKVHeads > 0 && halfRot < halfHead) {
        uint remPerHead = halfHead - halfRot;
        uint remTotal = (uint)nKVHeads * remPerHead * 2u;
        uint stride = (threadsPerGrid == 0) ? remTotal : threadsPerGrid;
        if (stride == 0) stride = 1;
        for (uint rid = threadId; rid < remTotal; rid += stride) {
            uint headIdx = rid / (remPerHead * 2u);
            uint rr = rid % (remPerHead * 2u);
            uint d = (rr < remPerHead) ? (halfRot + rr) : (halfHead + halfRot + (rr - remPerHead));
            long off = mg_kv_cache_slot_offset((int)headIdx, (int)d, headDim, kCacheTokenPos, kCacheMaxSeqLen, kCacheWindowSize, kCacheCircular);
            if (off >= 0) kCache[off] = k[headIdx * (uint)headDim + d];
        }
    }
}

// RoPE (adjacent pairs or neox) of rows token rows by a grid-stride over the (head, pair) items: each item computes its
// frequency divisor once and rotates MG_ROPE_ROWS rows per step with all their loads issued before the first store, so
// the per-row sin/cos chains and loads overlap. Row bt's position is seqPos[bt] (batched decode with a bound seqPos),
// tokenPos (batched decode without one) or tokenPos + bt (prefill). Same expressions as mg_rope_pairwise_op /
// mg_rope_neox_op, so a row gives the same bits alone and in a batch.
// q: [rows, nHeads, headDim] f32 read/write; k: [rows, nKVHeads, headDim] f32 read/write or null; neox: split-half pairs
// (rotaryDim <= 0 = headDim) instead of adjacent pairs; threadId, threadsPerGrid: grid-stride position and width.
#define MG_ROPE_ROWS 4
inline void mg_rope_rows_op(
    device float* q,
    device float* k,
    int nHeads,
    int nKVHeads,
    int headDim,
    int rotaryDim,
    bool neox,
    bool batchedDecode,
    device const int* seqPos,
    int tokenPos,
    uint rows,
    float theta,
    uint threadId,
    uint threadsPerGrid
) {
    if (neox && rotaryDim <= 0) rotaryDim = headDim;
    uint halfRot = (uint)rotaryDim / 2;
    uint totalThreads = (uint)nHeads * halfRot;
    size_t qRow = (size_t)nHeads * (size_t)headDim;
    size_t kRow = (size_t)nKVHeads * (size_t)headDim;
    uint second = neox ? (uint)headDim / 2 : 1u;
    for (uint id = threadId; id < totalThreads; id += threadsPerGrid) {
        uint headIdx = id / halfRot;
        uint i = id % halfRot;
        float denom = pow(theta, (float)(2 * i) / (float)rotaryDim);
        uint off = headIdx * (uint)headDim + (neox ? i : 2 * i);
        bool hasK = k != nullptr && nKVHeads > 0 && headIdx < (uint)nKVHeads;
        uint bt = 0;
        for (; bt + MG_ROPE_ROWS <= rows; bt += MG_ROPE_ROWS) {
            float c[MG_ROPE_ROWS], s[MG_ROPE_ROWS], x1[MG_ROPE_ROWS], x2[MG_ROPE_ROWS], y1[MG_ROPE_ROWS], y2[MG_ROPE_ROWS];
            for (uint r = 0; r < MG_ROPE_ROWS; ++r) {
                device float* qr = q + (size_t)(bt + r) * qRow + off;
                x1[r] = qr[0];
                x2[r] = qr[second];
                if (hasK) {
                    device float* kr = k + (size_t)(bt + r) * kRow + off;
                    y1[r] = kr[0];
                    y2[r] = kr[second];
                }
            }
            for (uint r = 0; r < MG_ROPE_ROWS; ++r) {
                int pos = batchedDecode ? (seqPos ? seqPos[bt + r] : tokenPos) : tokenPos + (int)(bt + r);
                float freq = (float)pos / denom;
                c[r] = cos(freq);
                s[r] = sin(freq);
            }
            for (uint r = 0; r < MG_ROPE_ROWS; ++r) {
                device float* qr = q + (size_t)(bt + r) * qRow + off;
                qr[0]      = x1[r] * c[r] - x2[r] * s[r];
                qr[second] = x1[r] * s[r] + x2[r] * c[r];
                if (hasK) {
                    device float* kr = k + (size_t)(bt + r) * kRow + off;
                    kr[0]      = y1[r] * c[r] - y2[r] * s[r];
                    kr[second] = y1[r] * s[r] + y2[r] * c[r];
                }
            }
        }
        for (; bt < rows; ++bt) {
            int pos = batchedDecode ? (seqPos ? seqPos[bt] : tokenPos) : tokenPos + (int)bt;
            float freq = (float)pos / denom;
            float cv = cos(freq);
            float sv = sin(freq);
            device float* qr = q + (size_t)bt * qRow + off;
            float a = qr[0];
            float b = qr[second];
            qr[0]      = a * cv - b * sv;
            qr[second] = a * sv + b * cv;
            if (hasK) {
                device float* kr = k + (size_t)bt * kRow + off;
                float ka = kr[0];
                float kb = kr[second];
                kr[0]      = ka * cv - kb * sv;
                kr[second] = ka * sv + kb * cv;
            }
        }
    }
}

// RoPE (adjacent pairs or neox, selected by mode) for one decode token, a batched-decode step or a prefill batch (eager launch).
// q: [rows, numHeads, headDim] f32 read/write; k: [rows, numKVHeads, headDim] f32 read/write or null; tokenPosPtr: state block, [0] = token position, [3] = active rows; numHeads, numKVHeads, headDim: shape; theta: frequency base; rotDim: rotated dims per head; mode: low byte 0 pairwise / 1 neox, bit 8 = batched decode (row bt uses seqPos[bt], else prefill with tokenPos + bt); seqPos: [rows] i32 or null.
// Launch: 1D grid-stride over numHeads * rotDim / 2 pairs; every thread loops over the rows.
kernel void rope_pairwise_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device atomic_uint* tokenPosPtr [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& numKVHeads [[buffer(4)]],
    constant uint32_t& headDim [[buffer(5)]],
    constant float& theta [[buffer(6)]],
    constant float& rotDim [[buffer(7)]],
    constant uint32_t& mode [[buffer(8)]],
    device const int* seqPos [[buffer(9)]],
    uint globalThreadId [[thread_position_in_grid]],
    uint threadsPerGrid [[threads_per_grid]]
) {
    // mode low byte = RoPEMode (0 = pairwise, 1 = neox); bit8 = BATCHED DECODE
    // — B independent sequences, rows striped by b, rotated by seqPos[b] (when
    // a per-sequence position buffer is bound at buffer 9) or the uniform
    // tokenPos otherwise. Without bit8 the multi-row path is batched PREFILL
    // (posB = tokenPos + b).
    uint ropeMode = mode & 0xFFu;
    bool batchedDecode = (mode & 0x100u) != 0;
    uint32_t tokenPos = tokenPosPtr ? atomic_load_explicit(tokenPosPtr, memory_order_relaxed) : 0;
    uint32_t activeBatch = tokenPosPtr ? atomic_load_explicit(tokenPosPtr + 3, memory_order_relaxed) : 1;
    if (activeBatch <= 1) {
        if (ropeMode == 0) {
            mg_rope_pairwise_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, (int)tokenPos, theta, globalThreadId, threadsPerGrid);
        } else {
            mg_rope_neox_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, (int)tokenPos, theta, globalThreadId, threadsPerGrid);
        }
    } else {
        mg_rope_rows_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, ropeMode != 0,
            batchedDecode, seqPos, (int)tokenPos, activeBatch, theta, globalThreadId, threadsPerGrid);
    }
}

// RoPE inside the leading rotary dims of every head: dim i pairs with dim i + rotDim/2, dims from rotDim on stay (neox mode of rope_pairwise pairs i with i + headDim/2 whatever rotDim is).
// q: [rows, numHeads, headDim] f32 read/write; k: [rows, numKVHeads, headDim] f32 read/write or null; state: state block, [0] = token position, [3] = active rows; numHeads, numKVHeads, headDim, rotDim (even), theta: shape and frequency base; batchedDecode: 1 = positions[row], 0 = token position + row; axisStride: 0, or the entries between the T, H and W positions of a row, which positions then holds; pairsH, pairsW: as mg_rope_axis; positions: i32 read or null, negative = padding row, left alone.
// Launch: 1D grid-stride over numHeads * rotDim / 2 pairs; every thread loops over the rows.
kernel void rope_leading_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const uint32_t* state [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& numKVHeads [[buffer(4)]],
    constant uint32_t& headDim [[buffer(5)]],
    constant uint32_t& rotDim [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    constant uint32_t& batchedDecode [[buffer(8)]],
    constant uint32_t& axisStride [[buffer(9)]],
    constant uint32_t& pairsH [[buffer(10)]],
    constant uint32_t& pairsW [[buffer(11)]],
    device const int* positions [[buffer(12)]],
    uint threadId [[thread_position_in_grid]],
    uint threadsPerGrid [[threads_per_grid]]
) {
    const uint half_ = rotDim / 2u, rows = max(state[3], 1u);
    const bool own = positions != nullptr && (axisStride > 0u || batchedDecode != 0u);
    for (uint id = threadId; id < numHeads * half_; id += threadsPerGrid) {
        const uint head = id / half_, i = id % half_, axis = mg_rope_axis(i, pairsH, pairsW);
        const float denom = pow(theta, (float)(2u * i) / (float)rotDim);
        for (uint row = 0; row < rows; ++row) {
            if (own && positions[row] < 0) continue;
            const int pos = own ? positions[axis * axisStride + row] : (int)state[0] + (batchedDecode != 0u ? 0 : (int)row);
            const float ang = (float)pos / denom, c = cos(ang), s = sin(ang);
            device float* qh = q + ((size_t)row * numHeads + head) * headDim + i;
            const float q0 = qh[0], q1 = qh[half_];
            qh[0]     = q0 * c - q1 * s;
            qh[half_] = q0 * s + q1 * c;
            if (k != nullptr && head < numKVHeads) {
                device float* kh = k + ((size_t)row * numKVHeads + head) * headDim + i;
                const float k0 = kh[0], k1 = kh[half_];
                kh[0]     = k0 * c - k1 * s;
                kh[half_] = k0 * s + k1 * c;
            }
        }
    }
}

// Neox RoPE for one decode token with the rotated k written straight into the KV cache (eager launch).
// q: [numHeads, headDim] f32 read/write; k: [numKVHeads, headDim] f32 source; kCache: [numKVHeads, maxSeqLen, headDim] f32 write; state: state block, [0] = token position, [1] = cache length; numHeads, numKVHeads, headDim: shape; theta: frequency base; rotDim: rotated dims per head; windowSize: ring length (0 = linear); circular: nonzero = ring mode.
// Launch: 1D grid-stride over numHeads * rotDim / 2 pairs.
kernel void rope_neox_kvstore_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device float* kCache [[buffer(2)]],
    device const uint32_t* state [[buffer(3)]],
    constant uint32_t& numHeads [[buffer(4)]],
    constant uint32_t& numKVHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    constant float& rotDim [[buffer(8)]],
    constant uint32_t& windowSize [[buffer(9)]],
    constant uint32_t& circular [[buffer(10)]],
    uint globalThreadId [[thread_position_in_grid]],
    uint threadsPerGrid [[threads_per_grid]]
) {
    int tokenPos = state ? (int)state[0] : 0;
    int maxSeqLen = state ? (int)state[1] : 4096;
    mg_rope_neox_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)rotDim, tokenPos, theta,
        globalThreadId, threadsPerGrid,
        kCache, maxSeqLen, tokenPos, (int)windowSize, circular != 0);
}

// Adjacent-pair RoPE with a 2D spatial position: pos is split into row posY = pos / spatialW and column posX = pos % spatialW; the first half of the pairs uses posY, the second posX.
// q: [nHeads, headDim] f32 read/write; k: unused; nHeads, nKVHeads, headDim: shape; rotaryDim: rotated dims; pos: flat token position; spatialH, spatialW: grid size (spatialH unused); theta: frequency base; threadId: global thread index (fixed grid stride 512).
// Launch: 1D, grid-stride (512) over nHeads * rotaryDim / 2 pairs.
inline void mg_rope_2d_spatial_op(
    device float* q,
    device float* k,
    int nHeads,
    int nKVHeads,
    int headDim,
    int rotaryDim,
    int pos,
    int spatialH,
    int spatialW,
    float theta,
    uint threadId
) {
    uint halfRot = rotaryDim / 2;
    uint totalThreads = (uint)(nHeads * halfRot);

    int posY = pos / (spatialW > 0 ? spatialW : 1);
    int posX = pos % (spatialW > 0 ? spatialW : 1);

    for (uint id = threadId; id < totalThreads; id += 512) {
        uint headIdx = id / halfRot;
        uint i = id % halfRot;

        float posVal = (i < halfRot / 2) ? (float)posY : (float)posX;
        float freq = posVal / pow(theta, (float)(2 * (i % (halfRot / 2))) / (float)(rotaryDim / 2));
        float cosVal = cos(freq);
        float sinVal = sin(freq);

        uint qOffset = headIdx * headDim + 2 * i;
        float q0 = q[qOffset];
        float q1 = q[qOffset + 1];
        q[qOffset]     = q0 * cosVal - q1 * sinVal;
        q[qOffset + 1] = q0 * sinVal + q1 * cosVal;
    }
}

// Qwen2-VL vision 2D RoPE over a whole token batch: split-half pairing, the first quarter of the half-dim uses hPos[token], the second quarter wPos[token], both with the same quarter-length frequency table. Full headDim is rotated.
// q, k: [seqLen, nHeads, headDim] f32 read/write (k may be null); hPos, wPos: [seqLen] i32 row/column positions; seqLen, nHeads, headDim: shape; theta: frequency base; id: global thread index.
// Launch: 1D, one thread per (token, head, pair); grid covers seqLen * nHeads * headDim / 2.
inline void mg_vision_rope2d_op(
    device float* q,
    device float* k,
    device const int32_t* hPos,
    device const int32_t* wPos,
    int seqLen,
    int nHeads,
    int headDim,
    float theta,
    uint id
) {
    uint halfHead = (uint)headDim / 2;
    uint quarter = halfHead / 2;
    uint perToken = (uint)nHeads * halfHead;
    uint total = (uint)seqLen * perToken;
    if (id >= total) return;

    uint tok = id / perToken;
    uint rem = id % perToken;
    uint headIdx = rem / halfHead;
    uint i = rem % halfHead;

    float posVal;
    uint freqIdx;
    if (i < quarter) {
        posVal = (float)hPos[tok];
        freqIdx = i;
    } else {
        posVal = (float)wPos[tok];
        freqIdx = i - quarter;
    }
    float freq = posVal / pow(theta, (float)(2 * freqIdx) / (float)halfHead);
    float cosVal = cos(freq);
    float sinVal = sin(freq);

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

// Gemma-4 vision-tower axial 2D RoPE: two independent rotate-half rotations of headDim/4, the x-keyed pair in the first half of the head and the y-keyed pair in the second; one thread does both since they share the frequency.
// q, k: [seqLen, nHeads, headDim] f32 read/write (k may be null); xPos, yPos: [seqLen] i32 positions; seqLen, nHeads, headDim: shape; theta: frequency base; id: global thread index.
// Launch: 1D, one thread per (token, head, m < headDim/4); grid covers seqLen * nHeads * headDim / 4.
inline void mg_gemma4_vision_rope_op(
    device float* q,
    device float* k,
    device const int32_t* xPos,
    device const int32_t* yPos,
    int seqLen,
    int nHeads,
    int headDim,
    float theta,
    uint id
) {
    uint halfDim = (uint)headDim / 2;
    uint quarter = halfDim / 2;
    uint perToken = (uint)nHeads * quarter;
    uint total = (uint)seqLen * perToken;
    if (id >= total) return;

    uint tok = id / perToken;
    uint rem = id % perToken;
    uint headIdx = rem / quarter;
    uint m = rem % quarter;

    float invFreq = 1.0f / pow(theta, (float)(2 * m) / (float)halfDim);
    float angleX = (float)xPos[tok] * invFreq;
    float angleY = (float)yPos[tok] * invFreq;
    float cx = cos(angleX), sx = sin(angleX);
    float cy = cos(angleY), sy = sin(angleY);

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
kernel void gemma4_vision_rope_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const int32_t* xPos [[buffer(2)]],
    device const int32_t* yPos [[buffer(3)]],
    constant int32_t& seqLen [[buffer(4)]],
    constant int32_t& nHeads [[buffer(5)]],
    constant int32_t& headDim [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    uint id [[thread_position_in_grid]]
) {
    mg_gemma4_vision_rope_op(q, k, xPos, yPos, (int)seqLen, (int)nHeads, (int)headDim, theta, id);
}

// Qwen2-VL vision 2D RoPE (eager launch); see mg_vision_rope2d_op.
// q, k: [seqLen, nHeads, headDim] f32 read/write; hPos, wPos: [seqLen] i32; seqLen, nHeads, headDim: shape; theta: frequency base.
// Launch: 1D, one thread per (token, head, pair); grid covers seqLen * nHeads * headDim / 2.
kernel void vision_rope2d_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const int32_t* hPos [[buffer(2)]],
    device const int32_t* wPos [[buffer(3)]],
    constant int32_t& seqLen [[buffer(4)]],
    constant int32_t& nHeads [[buffer(5)]],
    constant int32_t& headDim [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    uint id [[thread_position_in_grid]]
) {
    mg_vision_rope2d_op(q, k, hPos, wPos, (int)seqLen, (int)nHeads, (int)headDim, theta, id);
}

// Axial 2D RoPE of the Pixtral towers: neighbouring dims (2t, 2t+1) are a pair, the first half of the head turns with the row, the second with the column. The frequencies theta^(-2t'/headDim) are dealt out in turn: even t' to the rows, odd t' to the columns (vision_rope2d gives both axes the same ones).
// x: [rows, heads, headDim] f32 read/write; hPos, wPos: [rows] i32 read; rows, heads, headDim: shape, headDim a multiple of 4; theta: frequency base.
// Launch: 1D, at least rows*heads*headDim/2 threads.
kernel void rope_axial_kernel(
    device float* x [[buffer(0)]],
    device const int32_t* hPos [[buffer(1)]],
    device const int32_t* wPos [[buffer(2)]],
    constant int32_t& rows [[buffer(3)]],
    constant int32_t& heads [[buffer(4)]],
    constant int32_t& headDim [[buffer(5)]],
    constant float& theta [[buffer(6)]],
    uint id [[thread_position_in_grid]]
) {
    const uint pairs = (uint)headDim / 2u, quarter = pairs / 2u, perRow = (uint)heads * pairs;
    if (id >= (uint)rows * perRow) return;
    const uint t = id % pairs, row = id / perRow;
    const bool column = t >= quarter;
    const uint f = column ? 2u * (t - quarter) + 1u : 2u * t;
    const float ang = (float)(column ? wPos[row] : hPos[row]) / pow(theta, (float)(2u * f) / (float)headDim);
    const float c = cos(ang), s = sin(ang);
    const size_t at = 2 * (size_t)id;
    const float a = x[at], b = x[at + 1];
    x[at]     = a * c - b * s;
    x[at + 1] = a * s + b * c;
}

// Qwen2-VL multimodal RoPE for a prefill batch: pair i takes its position from axis T, H or W by section (sec0, sec1, rest), frequency theta^(-2i/headDim); mode 1 pairs (i, i+headDim/2), else (2i, 2i+1). Must use the same pairing as the model's plain RoPE.
// q: [numRows, nHeads, headDim] f32 read/write; k: [numRows, nKVHeads, headDim] f32 read/write or null; positions: [3, numRows] i32 (T, H, W); numRows: row count; nHeads, nKVHeads, headDim: shape; sec0, sec1: pair counts of the T and H sections; theta: frequency base; mode: 0 interleaved, 1 neox; id: global thread index.
// Launch: 1D, one thread per (row, head, pair); grid covers numRows * nHeads * headDim / 2.
inline void mg_mrope_rotate_op(
    device float* q,
    device float* k,
    device const int32_t* positions, // [T(numRows), H(numRows), W(numRows)]
    int numRows,
    int nHeads,
    int nKVHeads,
    int headDim,
    int sec0,
    int sec1,
    float theta,
    int mode,
    uint id
) {
    int halfHead = headDim / 2;
    int sec2 = halfHead - sec0 - sec1;
    if (sec2 < 0) return; // malformed sections; nothing sane to do
    uint perRow = (uint)(nHeads * halfHead);
    uint total = (uint)numRows * perRow;
    if (id >= total) return;

    uint tok = id / perRow;
    uint rem = id % perRow;
    uint headIdx = rem / (uint)halfHead;
    uint i = rem % (uint)halfHead;

    int axis; // 0=T, 1=H, 2=W
    if ((int)i < sec0) {
        axis = 0;
    } else if ((int)i < sec0 + sec1) {
        axis = 1;
    } else {
        axis = 2;
    }
    float posVal = (float)positions[axis * numRows + (int)tok];

    float freq = posVal / pow(theta, (float)(2 * (int)i) / (float)headDim);
    float cosVal = cos(freq);
    float sinVal = sin(freq);

    uint idxA, idxB;
    if (mode == 1) {
        // RoPENeoX: split-half pairing (i, i+halfHead).
        idxA = i;
        idxB = i + (uint)halfHead;
    } else {
        // RoPEInterleaved (default): adjacent pairing (2i, 2i+1).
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
kernel void mrope_rotate_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const int32_t* positions [[buffer(2)]],
    constant int32_t& numRows [[buffer(3)]],
    constant int32_t& nHeads [[buffer(4)]],
    constant int32_t& nKVHeads [[buffer(5)]],
    constant int32_t& headDim [[buffer(6)]],
    constant int32_t& sec0 [[buffer(7)]],
    constant int32_t& sec1 [[buffer(8)]],
    constant float& theta [[buffer(9)]],
    constant int32_t& mode [[buffer(10)]],
    uint id [[thread_position_in_grid]]
) {
    mg_mrope_rotate_op(q, k, positions, (int)numRows, (int)nHeads, (int)nKVHeads, (int)headDim, (int)sec0, (int)sec1, theta, (int)mode, id);
}

// Adjacent-pair RoPE with the position passed by value, for eager callers that know it at dispatch time (e.g. the TTS flow LM); same rotation as rope_pairwise_kernel.
// q: [numHeads, headDim] f32 read/write; k: [numKVHeads, headDim] f32 read/write or null; numHeads, numKVHeads, headDim: shape; pos: token position; theta: frequency base.
// Launch: 1D grid-stride over numHeads * headDim / 2 pairs.
kernel void rope_interleaved_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant uint32_t& numHeads [[buffer(2)]],
    constant uint32_t& numKVHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant int32_t& pos [[buffer(5)]],
    constant float& theta [[buffer(6)]],
    uint globalThreadId [[thread_position_in_grid]],
    uint threadsPerGrid [[threads_per_grid]]
) {
    mg_rope_pairwise_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim,
                     (int)pos, theta, globalThreadId, threadsPerGrid);
}

// rope_interleaved_kernel over several consecutive rows: row r takes position startPos + r.
// q: [numRows, numHeads, headDim] f32 read/write; k: [numRows, numKVHeads, headDim] f32 read/write or null (may point into a KV-cache block); numRows: row count; numHeads, numKVHeads, headDim: shape; startPos: position of row 0; theta: frequency base.
// Launch: 2D, x grid-strides over numHeads * headDim / 2 pairs, gid.y = row (< numRows).
kernel void rope_interleaved_batched_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    constant uint32_t& numRows [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& numKVHeads [[buffer(4)]],
    constant uint32_t& headDim [[buffer(5)]],
    constant int32_t& startPos [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 gridSize [[threads_per_grid]]
) {
    uint row = gid.y;
    if (row >= numRows) return;
    device float* qRow = q + (size_t)row * (size_t)numHeads * (size_t)headDim;
    device float* kRow = k ? (k + (size_t)row * (size_t)numKVHeads * (size_t)headDim) : nullptr;
    mg_rope_pairwise_op(qRow, kRow, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim,
                     (int)startPos + (int)row, theta, gid.x, gridSize.x);
}

// rope_interleaved_kernel with the position read from state[0], so a compiled program serves every decode step (backend/mathState.go).
// q: [numHeads, headDim] f32 read/write; k: [numKVHeads, headDim] f32 read/write or null; state: i32 state block, [0] = token position; numHeads, numKVHeads, headDim: shape; theta: frequency base.
// Launch: 1D grid-stride over numHeads * headDim / 2 pairs.
kernel void rope_interleaved_dev_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const int* state [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& numKVHeads [[buffer(4)]],
    constant uint32_t& headDim [[buffer(5)]],
    constant float& theta [[buffer(6)]],
    uint globalThreadId [[thread_position_in_grid]],
    uint threadsPerGrid [[threads_per_grid]]
) {
    mg_rope_pairwise_op(q, k, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim,
                     state[0], theta, globalThreadId, threadsPerGrid);
}

// rope_interleaved_batched_kernel with the start position read from state[0] (backend/mathState.go).
// q: [numRows, numHeads, headDim] f32 read/write; k: [numRows, numKVHeads, headDim] f32 read/write or null; state: i32 state block, [0] = start position; numRows: row count; numHeads, numKVHeads, headDim: shape; theta: frequency base.
// Launch: 2D, x grid-strides over numHeads * headDim / 2 pairs, gid.y = row (< numRows).
kernel void rope_interleaved_batched_dev_kernel(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const int* state [[buffer(2)]],
    constant uint32_t& numRows [[buffer(3)]],
    constant uint32_t& numHeads [[buffer(4)]],
    constant uint32_t& numKVHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 gridSize [[threads_per_grid]]
) {
    uint row = gid.y;
    if (row >= numRows) return;
    device float* qRow = q + (size_t)row * (size_t)numHeads * (size_t)headDim;
    device float* kRow = k ? (k + (size_t)row * (size_t)numKVHeads * (size_t)headDim) : nullptr;
    mg_rope_pairwise_op(qRow, kRow, (int)numHeads, (int)numKVHeads, (int)headDim, (int)headDim,
                     state[0] + (int)row, theta, gid.x, gridSize.x);
}
