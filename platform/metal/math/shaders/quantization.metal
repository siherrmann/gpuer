// This file is compiled without fast math. Fast math lets the compiler reassociate and contract the same source
// differently in each kernel it is inlined into, so the M = 1 GEMV and the batched GEMV rounded one row differently
// and a sequence's tokens depended on the batch it ran in. With strict IEEE semantics every GEMV of one format forms a
// row's dot product in the same order: the row is bit-identical alone, batched or as a row of a speculative verification.
#pragma METAL fp math_mode(safe)

#include <metal_stdlib>
using namespace metal;

// Dequantises element id of a quantised tensor to f32.
// in: quantised bytes; out: [numElements] f32 write; numElements: element count; quantType: the backend.QuantType value (0 Q4_0, 1 Q8_0, 2 FP8 as naive int8/127, 4 FP16, 12/13/14 Q4_K/Q5_K/Q6_K, 30 BF16, 33 Q4_1, 142 PQ2_0, anything else raw fp32), as on every platform; id: global thread index.
// Launch: 1D, one thread per element, grid covers numElements.
inline void mg_dequantize_op(device const uchar* in , device float* out , int numElements , int quantType , uint id) {
    if (id >= (uint)numElements) return;

    if (quantType == 0) { // q4_0 — GGUF block_q4_0: 2-byte half scale + 16 packed nibbles = 18 bytes/32 elems
        uint b = id / 32;
        uint i = id % 32;
        uint blockOffset = b * 18;
        device const half* scalePtr = (device const half*)(in + blockOffset);
        float scale = (float)*scalePtr;
        uint byteIdx = blockOffset + 2 + (i & 15); // ggml layout: j<16 low nibble, j>=16 high nibble of byte j-16
        uint shift = (i < 16) ? 0 : 4;
        uchar nibble = (in[byteIdx] >> shift) & 0x0F;
        out[id] = ((float)nibble - 8.0f) * scale;
    } else if (quantType == 1) { // q8_0 — GGUF block_q8_0: 2-byte half scale + 32 int8 = 34 bytes/32 elems
        uint b = id / 32;
        uint i = id % 32;
        uint blockOffset = b * 34;
        device const half* scalePtr = (device const half*)(in + blockOffset);
        float scale = (float)*scalePtr;
        char val = (char)(in[blockOffset + 2 + i]);
        out[id] = (float)val * scale;
    } else if (quantType == 2) { // fp8
        char val = (char)(in[id]);
        out[id] = (float)val / 127.0f;
    } else if (quantType == 30) { // bf16
        device const ushort* uIn = (device const ushort*)in;
        uint u32 = ((uint)uIn[id]) << 16;
        out[id] = as_type<float>(u32);
    } else if (quantType == 142) { // pq2_0 — Prism ternary g128: half d + 32 B of 2-bit codes = 34 bytes/128 elems, w = (code-1)*d
        device const uchar* bp = in + (size_t)(id / 128u) * 34u;
        float d = (float)(*((device const half*)bp));
        uint e = id & 127u;
        out[id] = (float)((int)((bp[2u + (e >> 2)] >> ((e & 3u) * 2u)) & 3u) - 1) * d;
    } else if (quantType == 4) { // fp16
        device const half* hIn = (device const half*)in;
        out[id] = (float)hIn[id];
    } else if (quantType == 33) { // q4_1 — GGUF block_q4_1: half d + half m + 16 packed nibbles = 20 bytes/32 elems, w = q * d + m
        uint b = id / 32;
        uint i = id % 32;
        uint blockOffset = b * 20;
        device const half* dm = (device const half*)(in + blockOffset);
        float d = (float)dm[0];
        float m = (float)dm[1];
        uchar by = in[blockOffset + 4 + (i & 15)]; // ggml layout: i<16 low nibble, i>=16 high nibble of byte i-16
        uchar nibble = (i < 16) ? (by & 0x0F) : (by >> 4);
        out[id] = (float)nibble * d + m;
    } else if (quantType == 12) { // q4_K — GGUF super-blocks of 256 weights, 144 bytes
        out[id] = mg_q4k_weight(in + (size_t)(id / 256u) * 144u, (int)(id % 256u));
    } else if (quantType == 13) { // q5_K — 176 bytes per super-block
        out[id] = mg_q5k_weight(in + (size_t)(id / 256u) * 176u, (int)(id % 256u));
    } else if (quantType == 14) { // q6_K — 210 bytes per super-block
        out[id] = mg_q6k_weight(in + (size_t)(id / 256u) * 210u, (int)(id % 256u));
    } else { // float copy
        device const float* fIn = (device const float*)in;
        out[id] = fIn[id];
    }
}

// Dequantises a tensor to f32 (eager launch); see mg_dequantize_op.
// in: quantised bytes; out: [numElements] f32 write; numElements: element count; quantType: the backend.QuantType value, see mg_dequantize_op.
// Launch: 1D, one thread per element, grid covers numElements.
kernel void dequantize_kernel(
    device const uchar* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& numElements [[buffer(2)]],
    constant int32_t& quantType [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    mg_dequantize_op(in, out, (int)numElements, (int)quantType, id);
}



// Dequantises one embedding-table row into out[0..embDim) times scaleFactor, cooperatively by (tId, tgSize) workers.
// table: quantised rows of [vocab, embDim]; out: [embDim] f32 write; tokenID: row (negative = 0); embDim: row width; quantType: 0 Q4_0, 1 Q8_0, 4 FP16, 12/13/14 Q4_K/Q5_K/Q6_K, 30 BF16, 33 Q4_1, 142 PQ2_0, anything else fp32; scaleFactor: output multiplier; tId, tgSize: worker index and count.
// Launch: one threadgroup per row with (thread index, threadgroup size).
inline void mg_quantized_embedding_lookup_op(device const uchar* table , device float* out , int tokenID , int embDim , int quantType , float scaleFactor , uint tId , uint tgSize) {
    if (tokenID < 0) tokenID = 0;

    if (quantType == 0) { // q4_0
        int numBlocks = (embDim + 31) / 32;
        uint rowStride = (uint)numBlocks * 18;
        device const uchar* rowPtr = table + (uint)tokenID * rowStride;
        for (int b = (int)tId; b < numBlocks; b += (int)tgSize) {
            device const uchar* blockPtr = rowPtr + b * 18;
            float scale = (float)*((device const half*)blockPtr) * scaleFactor;
            for (int i = 0; i < 16; i++) {
                uchar qByte = blockPtr[2 + i];
                int p0 = b * 32 + i;
                int p1 = b * 32 + 16 + i;
                if (p0 < embDim) out[p0] = (float)((int)(qByte & 0x0F) - 8) * scale;
                if (p1 < embDim) out[p1] = (float)((int)(qByte >> 4) - 8) * scale;
            }
        }
    } else if (quantType == 1) { // q8_0
        int numBlocks = (embDim + 31) / 32;
        uint rowStride = (uint)numBlocks * 34;
        device const uchar* rowPtr = table + (uint)tokenID * rowStride;
        for (int b = (int)tId; b < numBlocks; b += (int)tgSize) {
            device const uchar* blockPtr = rowPtr + b * 34;
            float scale = (float)*((device const half*)blockPtr) * scaleFactor;
            for (int i = 0; i < 32; i++) {
                int p = b * 32 + i;
                if (p < embDim) {
                    out[p] = (float)((int8_t)blockPtr[2 + i]) * scale;
                }
            }
        }
    } else if (quantType == 33) { // q4_1: half scale + half minimum + 16 nibble bytes = 20 bytes/32 elems
        device const uchar* rowPtr = table + (size_t)tokenID * (size_t)((embDim + 31) / 32) * 20;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            device const uchar* bp = rowPtr + (size_t)(p >> 5) * 20;
            float d = (float)*((device const half*)bp);
            float m = (float)*((device const half*)(bp + 2));
            int e = p & 31;
            int nibble = (e < 16) ? (bp[4 + e] & 0x0F) : (bp[4 + e - 16] >> 4);
            out[p] = ((float)nibble * d + m) * scaleFactor;
        }
    } else if (quantType == 142) { // pq2_0 (see mg_gemv_pq2_0 for the layout)
        int numBlocks = (embDim + 127) / 128;
        size_t rowStride = (size_t)numBlocks * 34;
        device const uchar* rowPtr = table + (size_t)tokenID * rowStride;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            device const uchar* bp = rowPtr + (size_t)(p >> 7) * 34;
            float d = (float)(*((device const half*)bp));
            int e = p & 127;
            out[p] = (float)((int)((bp[2 + (e >> 2)] >> ((e & 3) * 2)) & 3) - 1) * d * scaleFactor;
        }
    } else if (quantType == 12) { // q4_k
        // Delegate to the same per-element helper the deleted interpreter's in-kernel embed
        // (mg_lm_head_broadcast_embed) uses, with the scale applied LAST — so a
        // standalone embedding lookup is bit-identical to the fused one and the
        // streamed-decode / Jacobi-oracle drift disappears.
        int numSuperBlocks = (embDim + 255) / 256;
        uint rowStride = (uint)numSuperBlocks * 144;
        device const uchar* rowPtr = table + (uint)tokenID * rowStride;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            device const uchar* sbPtr = rowPtr + (uint)(p / 256) * 144;
            out[p] = mg_q4k_weight(sbPtr, p % 256) * scaleFactor;
        }
    } else if (quantType == 13) { // q5_k
        int numSuperBlocks = (embDim + 255) / 256;
        uint rowStride = (uint)numSuperBlocks * 176;
        device const uchar* rowPtr = table + (uint)tokenID * rowStride;
        for (int sb = (int)tId; sb < numSuperBlocks; sb += (int)tgSize) {
            device const uchar* sbPtr = rowPtr + sb * 176;
            for (int p = 0; p < 256; p++) {
                int globalElem = sb * 256 + p;
                if (globalElem < embDim) {
                    out[globalElem] = mg_q5k_weight(sbPtr, p) * scaleFactor;
                }
            }
        }
    } else if (quantType == 14) { // q6_k
        int numSuperBlocks = (embDim + 255) / 256;
        uint rowStride = (uint)numSuperBlocks * 210;
        device const uchar* rowPtr = table + (uint)tokenID * rowStride;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            device const uchar* sbPtr = rowPtr + (uint)(p / 256) * 210;
            out[p] = mg_q6k_weight(sbPtr, p % 256) * scaleFactor;
        }
    } else if (quantType == 30) { // BF16
        device const ushort* rowPtr = (device const ushort*)table + (size_t)tokenID * (size_t)embDim;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            uint u32 = (uint)rowPtr[p] << 16;
            out[p] = as_type<float>(u32) * scaleFactor;
        }
    } else if (quantType == 4) { // FP16
        device const half* rowPtr = (device const half*)table + (size_t)tokenID * (size_t)embDim;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            out[p] = float(rowPtr[p]) * scaleFactor;
        }
    } else { // FP32 unquantized
        device const float* rowPtr = (device const float*)table + (size_t)tokenID * (size_t)embDim;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            out[p] = rowPtr[p] * scaleFactor;
        }
    }
}

// Embedding lookup of a host-supplied token id (eager launch); see mg_quantized_embedding_lookup_op.
// table: quantised rows; out: [embDim] f32 write; tokenID: row; embDim: row width; quantType: as mg_quantized_embedding_lookup_op; scaleFactor: output multiplier.
// Launch: one threadgroup; all threads cooperate on the row.
kernel void embedding_lookup_kernel(
    device const uchar* table [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& tokenID [[buffer(2)]],
    constant int& embDim [[buffer(3)]],
    constant int& quantType [[buffer(4)]],
    constant float& scaleFactor [[buffer(5)]],
    uint tId [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    mg_quantized_embedding_lookup_op(table, out, tokenID, embDim, quantType, scaleFactor, tId, tgSize);
}

// Embedding lookup of the token id stored in device memory (tokenIDPtr[0]); see mg_quantized_embedding_lookup_op.
// table: quantised rows; out: [embDim] f32 write; tokenIDPtr: [1] i32 read; embDim: row width; quantType: as mg_quantized_embedding_lookup_op; scaleFactor: output multiplier; tId, tgSize: worker index and count.
// Launch: one threadgroup with (thread index, threadgroup size).
inline void mg_quantized_gpu_embedding_lookup_op(device const uchar* table , device float* out , device const int32_t* tokenIDPtr , int embDim , int quantType , float scaleFactor , uint tId , uint tgSize) {
    int tokenID = tokenIDPtr[0];
    mg_quantized_embedding_lookup_op(table, out, tokenID, embDim, quantType, scaleFactor, tId, tgSize);
}

// Embedding lookup of row groupIdx of a token batch into outMatrix[groupIdx].
// table: quantised rows; outMatrix: [seqLen, embDim] f32 write; tokenIDs: [seqLen] i32 read; seqLen: sequence length; embDim: row width; quantType: as mg_quantized_embedding_lookup_op; scaleFactor: output multiplier; groupIdx: sequence position (threadgroup index); tId, tgSize: worker index and count.
// Launch: one threadgroup per sequence position, threads stride the row.
inline void mg_batch_embedding_lookup_op(
    device const uchar* table,
    device float* outMatrix,
    device const int32_t* tokenIDs,
    int seqLen,
    int embDim,
    int quantType,
    float scaleFactor,
    uint groupIdx,
    uint tId,
    uint tgSize
) {
    if ((int)groupIdx >= seqLen) return;
    int tokenID = tokenIDs[groupIdx];
    device float* outRow = outMatrix + (size_t)groupIdx * (size_t)embDim;
    mg_quantized_embedding_lookup_op(table, outRow, tokenID, embDim, quantType, scaleFactor, tId, tgSize);
}

// Batched embedding lookup (eager launch); see mg_batch_embedding_lookup_op.
// table: quantised rows; outMatrix: [seqLen, embDim] f32 write; tokenIDs: [seqLen] i32 read; seqLen: sequence length; embDim: row width; quantType: as mg_quantized_embedding_lookup_op; scaleFactor: output multiplier.
// Launch: 1D, one threadgroup per sequence position (grid = seqLen).
kernel void embedding_lookup_batched_kernel(
    device const uchar* table [[buffer(0)]],
    device float* outMatrix [[buffer(1)]],
    device const int32_t* tokenIDs [[buffer(2)]],
    constant uint32_t& seqLen [[buffer(3)]],
    constant uint32_t& embDim [[buffer(4)]],
    constant uint32_t& quantType [[buffer(5)]],
    constant float& scaleFactor [[buffer(6)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    mg_batch_embedding_lookup_op(table, outMatrix, tokenIDs, (int)seqLen, (int)embDim, (int)quantType, scaleFactor, groupIdx, tId, tgSize);
}


// C[id] = (A[id] + B[id]) * scale.
// A, B: [size] f32 read; C: [size] f32 write; scale: multiplier; size: element count; id: global thread index.
// Launch: 1D, one thread per element, grid covers size.
inline void mg_add_and_scale_op(
    device const float* A,
    device const float* B,
    device float* C,
    float scale,
    int size,
    uint id
) {
    if (id < (uint)size) {
        C[id] = (A[id] + B[id]) * scale;
    }
}

// C = (A + B) * scale (eager launch); see mg_add_and_scale_op.
// A, B: [size] f32 read; C: [size] f32 write; scale: multiplier; size: element count.
// Launch: 1D, one thread per element, grid covers size.
kernel void add_and_scale_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant int& size [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    mg_add_and_scale_op(A, B, C, scale, size, id);
}

// Transposes per-layer-embedding data from [seqLen, numLayers, pleDim] to [numLayers, seqLen, pleDim].
// in: [seqLen, numLayers, pleDim] f32 read; out: [numLayers, seqLen, pleDim] f32 write; seqLen, numLayers, pleDim: shape; id: global thread index.
// Launch: 1D, one thread per element, grid covers seqLen * numLayers * pleDim.
inline void mg_transpose_ple_op(
    device const float* in,
    device float* out,
    int seqLen,
    int numLayers,
    int pleDim,
    uint id
) {
    uint total = (uint)(seqLen * numLayers * pleDim);
    if (id < total) {
        uint d = id % (uint)pleDim;
        uint l = (id / (uint)pleDim) % (uint)numLayers;
        uint s = id / (uint)(pleDim * numLayers);
        uint outIdx = (l * (uint)seqLen + s) * (uint)pleDim + d;
        out[outIdx] = in[id];
    }
}

// PLE layout transpose (eager launch); see mg_transpose_ple_op.
// in: [seqLen, numLayers, pleDim] f32 read; out: [numLayers, seqLen, pleDim] f32 write; seqLen, numLayers, pleDim: shape.
// Launch: 1D, one thread per element, grid covers seqLen * numLayers * pleDim.
kernel void transpose_ple_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& seqLen [[buffer(2)]],
    constant int& numLayers [[buffer(3)]],
    constant int& pleDim [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    mg_transpose_ple_op(in, out, seqLen, numLayers, pleDim, id);
}

// Partial dot of one Q6_K super-block (256 weights, 210 B) against y for one lane of a simdgroup.
// sbPtr: super-block bytes; y: [256] activations (device or threadgroup pointer); simdLaneId: lane 0..31.
// Per-lane helper of a 32-lane simdgroup; the caller reduces with simd_sum.
template <typename YPtr>
inline float mg_q6k_sb_partial(device const uchar* sbPtr, YPtr y, uint simdLaneId) {
    device const uchar* ql = sbPtr;
    device const uchar* qh = sbPtr + 128;
    device const int8_t* scales = (device const int8_t*)(sbPtr + 192);
    float d = mg_half_to_float((ushort)sbPtr[208] | ((ushort)sbPtr[209] << 8));

    int l = (int)simdLaneId;
    float s = 0.0f;
    for (int n = 0; n < 256; n += 128) {
        int ql_off = n / 2;
        int qh_off = n / 4;
        int is = n / 16 + l / 16;

        uchar qlA = ql[ql_off + l];
        uchar qlB = ql[ql_off + l + 32];
        uchar qhX = qh[qh_off + l];
        int q1 = (int)((qlA & 0x0F) | (((qhX >> 0) & 3) << 4)) - 32;
        int q2 = (int)((qlB & 0x0F) | (((qhX >> 2) & 3) << 4)) - 32;
        int q3 = (int)((qlA >> 4)   | (((qhX >> 4) & 3) << 4)) - 32;
        int q4 = (int)((qlB >> 4)   | (((qhX >> 6) & 3) << 4)) - 32;

        float f1 = d * (float)scales[is + 0] * (float)q1;
        float f2 = d * (float)scales[is + 2] * (float)q2;
        float f3 = d * (float)scales[is + 4] * (float)q3;
        float f4 = d * (float)scales[is + 6] * (float)q4;

        int p = n + l;
        s += f1 * y[p];
        s += f2 * y[p + 32];
        s += f3 * y[p + 64];
        s += f4 * y[p + 96];
    }
    return s;
}

// Q6_K row dot, four super-blocks in flight in independent accumulators for memory-level parallelism.
// rowPtr: Q6_K row bytes; inVec: [inDim] activations; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper (all 32 lanes call it); every lane receives the simd_sum total.
template <typename YPtr>
inline float mg_dot_q6_k_row_impl(device const uchar* rowPtr, YPtr inVec, int inDim, uint simdLaneId) {
    int numSuperBlocks = (inDim + 255) / 256;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    int sb = 0;
    for (; sb + 3 < numSuperBlocks; sb += 4) {
        sum0 += mg_q6k_sb_partial(rowPtr + (size_t)(sb + 0) * 210, inVec + (size_t)(sb + 0) * 256, simdLaneId);
        sum1 += mg_q6k_sb_partial(rowPtr + (size_t)(sb + 1) * 210, inVec + (size_t)(sb + 1) * 256, simdLaneId);
        sum2 += mg_q6k_sb_partial(rowPtr + (size_t)(sb + 2) * 210, inVec + (size_t)(sb + 2) * 256, simdLaneId);
        sum3 += mg_q6k_sb_partial(rowPtr + (size_t)(sb + 3) * 210, inVec + (size_t)(sb + 3) * 256, simdLaneId);
    }
    for (; sb < numSuperBlocks; sb++) {
        sum0 += mg_q6k_sb_partial(rowPtr + (size_t)sb * 210, inVec + (size_t)sb * 256, simdLaneId);
    }
    return simd_sum((sum0 + sum1) + (sum2 + sum3));
}

// Q6_K row dot against a device activation vector; see mg_dot_q6_k_row_impl.
// rowPtr: Q6_K row bytes; inVec: [inDim] f32 device read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_dot_q6_k_row(device const uchar* rowPtr, device const float* inVec, int inDim, uint simdLaneId) {
    return mg_dot_q6_k_row_impl(rowPtr, inVec, inDim, simdLaneId);
}

// Per-lane scales and mins (d and dmin already applied) of the four sub-blocks (A, B, C, D) = {2iq, 2iq+1, 4+2iq, 5+2iq} that a Q4_K/Q5_K lane covers.
struct mg_q4k_sc { float scA, mA, scB, mB, scC, mC, scD, mD; };

// Decodes the get_scale_min_k4 6-bit packed scales and mins of a Q4_K/Q5_K block for lane group iq.
// scales: [12] bytes of packed scales/mins; d, dmin: block super-scales; iq: 0 or 1 (which half of the block's sub-blocks).
// Per-thread helper, no launch geometry.
inline mg_q4k_sc mg_q4k_lane_scales(device const uchar* scales, float d, float dmin, uint iq) {
    uint g0 = iq << 1;
    uint jj = iq << 1;
    mg_q4k_sc r;
    r.scA = d    * (float)(scales[g0]     & 0x3F);
    r.mA  = dmin * (float)(scales[g0 + 4] & 0x3F);
    r.scB = d    * (float)(scales[g0 + 1] & 0x3F);
    r.mB  = dmin * (float)(scales[g0 + 5] & 0x3F);
    r.scC = d    * (float)((scales[jj + 8] & 0x0F) | ((scales[jj]     >> 2) & 0x30));
    r.mC  = dmin * (float)((scales[jj + 8] >> 4)   | ((scales[jj + 4] >> 2) & 0x30));
    r.scD = d    * (float)((scales[jj + 9] & 0x0F) | ((scales[jj + 1] >> 2) & 0x30));
    r.mD  = dmin * (float)((scales[jj + 9] >> 4)   | ((scales[jj + 5] >> 2) & 0x30));
    return r;
}

// Loads one lane's decoded scales and its two 8-byte quant slices of a Q4_K super-block, plus the activation offset.
// sbPtr: super-block bytes (144 B); it: lane 0..7 within the block (iq = it/4, ir = it%4); sc: scales out; q1v, q2v: quant slices out; ybaseLo: activation offset 64*iq + 8*ir out.
// Per-thread helper, no launch geometry.
inline void mg_q4k_sb_head(device const uchar* sbPtr, uint it,
                           thread mg_q4k_sc& sc, thread uint2& q1v, thread uint2& q2v,
                           thread uint& ybaseLo) {
    // super-block base is 2-byte aligned (144-byte stride) -> aligned half loads
    device const half* dh = (device const half*)sbPtr;
    float d    = (float)dh[0];
    float dmin = (float)dh[1];
    uint iq = it >> 2;
    uint ir = it & 3;
    sc = mg_q4k_lane_scales(sbPtr + 4, d, dmin, iq);
    device const uchar* qs = sbPtr + 16;
    uint qoff = (iq << 5) + (ir << 3);           // 32*iq + 8*ir
    q1v = *(device const uint2*)(qs + qoff);
    q2v = *(device const uint2*)(qs + qoff + 64);
    ybaseLo = (iq << 6) + (ir << 3);             // 64*iq + 8*ir
}

// Splits the four bytes of a uint into low and high nibbles as two float4.
// w: four packed bytes; lo, hi: low / high nibbles of bytes 0..3 (xyzw) out.
// Per-thread helper, no launch geometry.
inline void mg_nibbles4(uint w, thread float4& lo, thread float4& hi) {
    uint4 bytes = uint4(w, w >> 8, w >> 16, w >> 24) & 0xFFu;
    lo = float4(bytes & 0x0Fu);
    hi = float4((bytes >> 4) & 0x0Fu);
}

// Branchless FMA reduction of one lane's Q4_K super-block slice against 8 activation float4: accumulates sum(nibble*y) and sum(y) per scale group and applies scale/min once per group.
// sc: lane scales; q1v, q2v: quant slices; yl0..yl3, yh0..yh3: activation planes {baseLo, baseLo+32, baseHi, baseHi+32} x {k0-3, k4-7}.
// Per-thread helper, no launch geometry.
inline float mg_q4k_sb_fma(mg_q4k_sc sc, uint2 q1v, uint2 q2v,
                           float4 yl0, float4 yl1, float4 yl2, float4 yl3,
                           float4 yh0, float4 yh1, float4 yh2, float4 yh3) {
    // Factored scale: accumulate Sum(nibble*y) and Sum(y) per scale group, then
    // apply the group scale/min ONCE — ~15% fewer float4 ALU ops than the
    // per-element (nibble*sc - min)*y form.
    float4 lo1a, hi1a, lo1b, hi1b, lo2a, hi2a, lo2b, hi2b;
    mg_nibbles4(q1v.x, lo1a, hi1a);
    mg_nibbles4(q1v.y, lo1b, hi1b);
    mg_nibbles4(q2v.x, lo2a, hi2a);
    mg_nibbles4(q2v.y, lo2b, hi2b);
    float4 pA = lo1a * yl0 + lo1b * yl1, sA = yl0 + yl1;
    float4 pB = hi1a * yl2 + hi1b * yl3, sB = yl2 + yl3;
    float4 pC = lo2a * yh0 + lo2b * yh1, sC = yh0 + yh1;
    float4 pD = hi2a * yh2 + hi2b * yh3, sD = yh2 + yh3;
    float4 acc = sc.scA * pA - sc.mA * sA + sc.scB * pB - sc.mB * sB
               + sc.scC * pC - sc.mC * sC + sc.scD * pD - sc.mD * sD;
    return acc.x + acc.y + acc.z + acc.w;
}

// Q4_K super-block partial for one lane with float4 device activation loads (16-byte aligned).
// sbPtr: super-block bytes; yBase: activations of the block; it: lane 0..7 within the block.
// Per-thread helper, no launch geometry.
inline float mg_q4k_sb_partial8(device const uchar* sbPtr, device const float* yBase, uint it) {
    mg_q4k_sc sc; uint2 q1v, q2v; uint ybaseLo;
    mg_q4k_sb_head(sbPtr, it, sc, q1v, q2v, ybaseLo);
    uint ybaseHi = ybaseLo + 128u;
    // Dynamic float4[k] indexing forces the vectors onto the stack; these
    // aligned float4 loads (megakernel actPool is 16B-aligned) keep them live.
    return mg_q4k_sb_fma(sc, q1v, q2v,
        *(device const float4*)(yBase + ybaseLo),      *(device const float4*)(yBase + ybaseLo + 4u),
        *(device const float4*)(yBase + ybaseLo + 32u), *(device const float4*)(yBase + ybaseLo + 36u),
        *(device const float4*)(yBase + ybaseHi),       *(device const float4*)(yBase + ybaseHi + 4u),
        *(device const float4*)(yBase + ybaseHi + 32u), *(device const float4*)(yBase + ybaseHi + 36u));
}

// Q4_K super-block partial for one lane with scalar threadgroup activation reads (no float4 alignment guarantee).
// sbPtr: super-block bytes; yBase: threadgroup activations of the block; it: lane 0..7 within the block.
// Per-thread helper, no launch geometry.
inline float mg_q4k_sb_partial8(device const uchar* sbPtr, threadgroup float* yBase, uint it) {
    mg_q4k_sc sc; uint2 q1v, q2v; uint ybaseLo;
    mg_q4k_sb_head(sbPtr, it, sc, q1v, q2v, ybaseLo);
    uint ybaseHi = ybaseLo + 128u;
    // threadgroup has no alignment guarantee for a float4* cast; build the
    // vectors from scalar reads (cheap — threadgroup, no DRAM latency) and reuse
    // the same branchless FMA core as the device path.
    threadgroup const float* a = yBase + ybaseLo;
    threadgroup const float* b = yBase + ybaseHi;
    return mg_q4k_sb_fma(sc, q1v, q2v,
        float4(a[0], a[1], a[2], a[3]),     float4(a[4], a[5], a[6], a[7]),
        float4(a[32], a[33], a[34], a[35]), float4(a[36], a[37], a[38], a[39]),
        float4(b[0], b[1], b[2], b[3]),     float4(b[4], b[5], b[6], b[7]),
        float4(b[32], b[33], b[34], b[35]), float4(b[36], b[37], b[38], b[39]));
}

// Q4_K row dot, llama.cpp lane partition: ix = lane/8 streams super-blocks ix, ix+4, ... (two in flight), it = lane%8 splits each super-block eight ways.
// rowPtr: Q4_K row bytes; inVec: [inDim] activations (device or threadgroup pointer); inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper (all 32 lanes call it); every lane receives the simd_sum total.
template <typename YPtr>
inline float mg_dot_q4_k_row_impl(device const uchar* rowPtr, YPtr inVec, int inDim, uint simdLaneId) {
    int numSuperBlocks = (inDim + 255) / 256;
    uint ix = simdLaneId >> 3;   // 0..3
    uint it = simdLaneId & 7;    // 0..7

    float acc0 = 0.0f, acc1 = 0.0f;
    int ib = (int)ix;
    for (; ib + 4 < numSuperBlocks; ib += 8) {
        acc0 += mg_q4k_sb_partial8(rowPtr + (size_t)ib * 144,       inVec + (size_t)ib * 256, it);
        acc1 += mg_q4k_sb_partial8(rowPtr + (size_t)(ib + 4) * 144, inVec + (size_t)(ib + 4) * 256, it);
    }
    for (; ib < numSuperBlocks; ib += 4) {
        acc0 += mg_q4k_sb_partial8(rowPtr + (size_t)ib * 144, inVec + (size_t)ib * 256, it);
    }
    return simd_sum(acc0 + acc1);
}

// Q4_K row dot against a device activation vector; see mg_dot_q4_k_row_impl.
// rowPtr: Q4_K row bytes; inVec: [inDim] f32 device read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_dot_q4_k_row(
    device const uchar* rowPtr,
    device const float* inVec,
    int inDim,
    uint simdLaneId
) {
    return mg_dot_q4_k_row_impl(rowPtr, inVec, inDim, simdLaneId);
}

// Q4_K row dot against a threadgroup activation vector; see mg_dot_q4_k_row_impl.
// rowPtr: Q4_K row bytes; inVec: [inDim] f32 threadgroup read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_dot_q4_k_row(
    device const uchar* rowPtr,
    threadgroup float* inVec,
    int inDim,
    uint simdLaneId
) {
    return mg_dot_q4_k_row_impl(rowPtr, inVec, inDim, simdLaneId);
}

// Largest window size B of mg_lm_head_argmax_batch_p1.
#define MG_ARGMAX_MAXB 16

// Phase 1 of the batched LM-head argmax for Jacobi / speculative verify: every weight row is read once and fanned out to all B activation vectors; each global simdgroup keeps a running (max, token) per window position.
// vocabW: [V, H] classifier rows (Q4_K when quantType == 12, else fp32); hidden: [B, H] f32 final-norm activations; redV, redT: [nSg * B] f32 / i32 per-simdgroup best score and token (nSg = numTGs * simdGroupsPerTG); V: vocab size; H: hidden width; B: window size (<= MG_ARGMAX_MAXB); quantType: weight format; numTGs, tgId, simdId, simdLane, simdGroupsPerTG: launch ids and dimensions.
// Launch: simdgroup-strided over V rows; the caller adds a grid barrier and then reduces redV / redT per position (phase 2).
inline void mg_lm_head_argmax_batch_p1(
    device const uchar* vocabW,
    device const float* hidden,
    device float* redV,       // [nSg * B]
    device int*   redT,       // [nSg * B]
    int V, int H, int B, int quantType,
    uint numTGs, uint tgId, uint simdId, uint simdLane, uint simdGroupsPerTG
) {
    if (B < 1) B = 1;
    if (B > MG_ARGMAX_MAXB) B = MG_ARGMAX_MAXB;
    uint gSg = tgId * simdGroupsPerTG + simdId;
    uint nSg = numTGs * simdGroupsPerTG;
    if (nSg == 0u) nSg = 1u;
    int numSB = (H + 255) / 256;

    float bestV[MG_ARGMAX_MAXB];
    int   bestT[MG_ARGMAX_MAXB];
    for (int b = 0; b < B; b++) { bestV[b] = -3.0e38f; bestT[b] = 0; }

    uint ix = simdLane >> 3;   // 0..3
    uint it = simdLane & 7;    // 0..7

    for (uint v = gSg; v < (uint)V; v += nSg) {
        float dotb[MG_ARGMAX_MAXB];
        for (int b = 0; b < B; b++) dotb[b] = 0.0f;

        if (quantType == 12) {                 // Q4_K
            device const uchar* rowPtr = vocabW + (size_t)v * (size_t)(numSB * 144);
            for (int ib = (int)ix; ib < numSB; ib += 4) {
                mg_q4k_sc sc; uint2 q1v, q2v; uint ybaseLo;
                mg_q4k_sb_head(rowPtr + (size_t)ib * 144, it, sc, q1v, q2v, ybaseLo);
                uint ybaseHi = ybaseLo + 128u;
                                for (int b = 0; b < B; b++) {
                    device const float* y = hidden + (size_t)b * (size_t)H + (size_t)ib * 256;
                    dotb[b] += mg_q4k_sb_fma(sc, q1v, q2v,
                        *(device const float4*)(y + ybaseLo),       *(device const float4*)(y + ybaseLo + 4u),
                        *(device const float4*)(y + ybaseLo + 32u), *(device const float4*)(y + ybaseLo + 36u),
                        *(device const float4*)(y + ybaseHi),       *(device const float4*)(y + ybaseHi + 4u),
                        *(device const float4*)(y + ybaseHi + 32u), *(device const float4*)(y + ybaseHi + 36u));
                }
            }
        } else {                               // dense fp32
            device const float* rowPtr = (device const float*)vocabW + (size_t)v * (size_t)H;
            for (int k = (int)simdLane; k < H; k += 32) {
                float w = rowPtr[k];
                                for (int b = 0; b < B; b++) dotb[b] += w * hidden[(size_t)b * (size_t)H + k];
            }
        }

        for (int b = 0; b < B; b++) {
            float s = simd_sum(dotb[b]);
            if (simdLane == 0u && s > bestV[b]) { bestV[b] = s; bestT[b] = (int)v; }
        }
    }

    if (simdLane == 0u) {
        for (int b = 0; b < B; b++) {
            redV[(size_t)gSg * (size_t)B + b] = bestV[b];
            redT[(size_t)gSg * (size_t)B + b] = bestT[b];
        }
    }
}

// Q4_K GEMV: each simdgroup computes whole output rows with the llama.cpp lane partition (rows split evenly across groups).
// inVec: [inDim] f32 read; matrixW: weight bytes, rows of inDim values; outVec: [outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup; tgScratch: threadgroup scratch (unused)
// Launch: totalGroups threadgroups; simdgroup s of group g handles rows groupStart + s, + simdGroupsPerTG, ...
inline void mg_q4k_gemv(
    device const float* inVec,
    device const uchar* matrixW,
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
    int numSB = (inDim + 255) / 256;
    int rowsPerGroup = (outDim + (int)totalGroups - 1) / (int)totalGroups;
    int groupStartRow = (int)groupIdx * rowsPerGroup;
    int groupEndRow = min((int)(groupIdx + 1) * rowsPerGroup, outDim);

    for (int row = groupStartRow + (int)simdGroupId; row < groupEndRow; row += (int)simdGroupsPerTG) {
        device const uchar* rowPtr = matrixW + (size_t)row * (size_t)(numSB * 144);
        float dotSum = mg_dot_q4_k_row(rowPtr, inVec, inDim, simdLaneId);
        if (simdLaneId == 0) {
            outVec[row] = dotSum;
        }
    }
}

// Q4_K GEMM for a small batch: GEMV of activation row groupIdxY against every weight row of the group's slice.
// inMatrix: [batchM, inDim] f32 read; matrixW: Q4_K rows [outDim, inDim]; outMatrix: [batchM, outDim] f32 write; batchM: row count; inDim, outDim: matrix shape; groupIdxX, groupIdxY: threadgroup coordinates (row slice, activation row); simdGroupId, simdLaneId: simdgroup and lane; totalGroupsX: threadgroup columns; simdGroupsPerTG: simdgroups per threadgroup.
// Launch: 2D, (totalGroupsX, batchM) threadgroups.
inline void mg_q4k_gemm(
    device const float* inMatrix,
    device const uchar* matrixW,
    device float* outMatrix,
    int batchM,
    int inDim,
    int outDim,
    uint groupIdxX,
    uint groupIdxY,
    uint simdGroupId,
    uint simdLaneId,
    uint totalGroupsX,
    uint simdGroupsPerTG
) {
    if (totalGroupsX == 0) totalGroupsX = 1;
    int m = (int)groupIdxY;
    if (m >= batchM) return;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    int numSB = (inDim + 255) / 256;
    int rowsPerGroup = (outDim + (int)totalGroupsX - 1) / (int)totalGroupsX;
    int groupStartRow = (int)groupIdxX * rowsPerGroup;
    int groupEndRow = min((int)(groupIdxX + 1) * rowsPerGroup, outDim);

    device const float* inVec = inMatrix + (size_t)m * (size_t)(inDim);
    for (int row = groupStartRow + (int)simdGroupId; row < groupEndRow; row += (int)simdGroupsPerTG) {
        device const uchar* rowPtr = matrixW + (size_t)row * (size_t)(numSB * 144);
        float dotSum = mg_dot_q4_k_row(rowPtr, inVec, inDim, simdLaneId);
        if (simdLaneId == 0) {
            outMatrix[(size_t)m * (size_t)outDim + row] = dotSum;
        }
    }
}

// Largest batch M of mg_q4k_gemm_prefill.
#define MG_PREFILL_MAXB 32

// Tiled Q4_K x fp32 GEMM for prefill / batched decode, C[M,N] = A[M,K] . dequant(B)[N,K]^T: the M-column activation chunk of each super-block is staged in threadgroup memory once and reused by all rows of the threadgroup, the weight is streamed once per output row.
// inMat: [batchM, inDim] f32 read; matW: Q4_K rows [outDim, inDim]; outMat: [batchM, outDim] f32 write; batchM: <= MG_PREFILL_MAXB; inDim, outDim: matrix shape; tgId, simdId, simdLane, tgSize, numTGs: launch ids and dimensions; actTile: threadgroup float[MG_PREFILL_MAXB * 256].
// Launch: 1D, numTGs threadgroups (about the core count), one simdgroup per output row, e.g. 256 threads.
inline void mg_q4k_gemm_prefill(
    device const float* inMat,
    device const uchar* matW,
    device float*       outMat,
    int batchM, int inDim, int outDim,
    uint tgId, uint simdId, uint simdLane, uint tgSize,
    uint numTGs,
    threadgroup float* actTile
) {
    int simdGroupsPerTG = (int)max(1u, tgSize / 32u);
    int numSB = (inDim + 255) / 256;
    int bM = min(batchM, MG_PREFILL_MAXB);
    if (bM < 1) bM = 1;
    uint lid = simdId * 32u + simdLane;

    // Grid = numTGs threadgroups (~= core count). Row loop OUTER so a single
    // per-(row,m) accumulator lives in registers; each row's batchM columns
    // share the decoded weight super-block AND the activation super-block chunk
    // staged in threadgroup memory (staged once per (row-group iteration,
    // super-block); reused across the numTGs*simdGroupsPerTG rows that share the
    // same super-block index within the outer strip).
    for (int rowBase = (int)tgId * simdGroupsPerTG; rowBase < outDim;
         rowBase += (int)numTGs * simdGroupsPerTG) {
        int myRow = rowBase + (int)simdId;

        float acc[MG_PREFILL_MAXB];
        for (int m = 0; m < MG_PREFILL_MAXB; m++) acc[m] = 0.0f;

        for (int sb = 0; sb < numSB; sb++) {
            for (uint idx = lid; idx < (uint)(bM * 256); idx += tgSize) {
                actTile[idx] = inMat[(size_t)(idx / 256u) * (size_t)inDim + (size_t)sb * 256 + (idx % 256u)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (myRow < outDim) {
                device const uchar* sbPtr = matW + (size_t)myRow * (size_t)(numSB * 144) + (size_t)sb * 144;
                float d    = mg_half_to_float((ushort)sbPtr[0] | ((ushort)sbPtr[1] << 8));
                float dmin = mg_half_to_float((ushort)sbPtr[2] | ((ushort)sbPtr[3] << 8));
                device const uchar* scb = sbPtr + 4;
                uint s0 = scb[0], s1 = scb[1], s2 = scb[2], s3 = scb[3];
                uint s4 = scb[4], s5 = scb[5], s6 = scb[6], s7 = scb[7];
                uint s8 = scb[8], s9 = scb[9], s10 = scb[10], s11 = scb[11];
                float sc0 = d * (float)(s0 & 0x3F), mn0 = dmin * (float)(s4 & 0x3F);
                float sc1 = d * (float)(s1 & 0x3F), mn1 = dmin * (float)(s5 & 0x3F);
                float sc2 = d * (float)(s2 & 0x3F), mn2 = dmin * (float)(s6 & 0x3F);
                float sc3 = d * (float)(s3 & 0x3F), mn3 = dmin * (float)(s7 & 0x3F);
                float sc4 = d * (float)((s8 & 0x0F) | ((s0 >> 2) & 0x30)), mn4 = dmin * (float)((s8 >> 4) | ((s4 >> 2) & 0x30));
                float sc5 = d * (float)((s9 & 0x0F) | ((s1 >> 2) & 0x30)), mn5 = dmin * (float)((s9 >> 4) | ((s5 >> 2) & 0x30));
                float sc6 = d * (float)((s10 & 0x0F) | ((s2 >> 2) & 0x30)), mn6 = dmin * (float)((s10 >> 4) | ((s6 >> 2) & 0x30));
                float sc7 = d * (float)((s11 & 0x0F) | ((s3 >> 2) & 0x30)), mn7 = dmin * (float)((s11 >> 4) | ((s7 >> 2) & 0x30));
                device const uchar* qs = sbPtr + 16;
                uint qb0 = qs[simdLane], qb1 = qs[32 + simdLane], qb2 = qs[64 + simdLane], qb3 = qs[96 + simdLane];
                float w0 = (float)(qb0 & 0x0F) * sc0 - mn0;
                float w1 = (float)(qb0 >> 4) * sc1 - mn1;
                float w2 = (float)(qb1 & 0x0F) * sc2 - mn2;
                float w3 = (float)(qb1 >> 4) * sc3 - mn3;
                float w4 = (float)(qb2 & 0x0F) * sc4 - mn4;
                float w5 = (float)(qb2 >> 4) * sc5 - mn5;
                float w6 = (float)(qb3 & 0x0F) * sc6 - mn6;
                float w7 = (float)(qb3 >> 4) * sc7 - mn7;
                uint e0 = simdLane, e1 = 32 + simdLane, e2 = 64 + simdLane, e3 = 96 + simdLane;
                uint e4 = 128 + simdLane, e5 = 160 + simdLane, e6 = 192 + simdLane, e7 = 224 + simdLane;
                for (int m = 0; m < bM; m++) {
                    threadgroup const float* a = actTile + m * 256;
                    acc[m] += w0 * a[e0] + w1 * a[e1] + w2 * a[e2] + w3 * a[e3] + w4 * a[e4] + w5 * a[e5] + w6 * a[e6] + w7 * a[e7];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (myRow < outDim) {
            for (int m = 0; m < bM; m++) {
                float t = simd_sum(acc[m]);
                if (simdLane == 0) {
                    outMat[(size_t)m * (size_t)outDim + myRow] = t;
                }
            }
        }
    }
}

#ifndef MG_GEMM_T
// GEMM tile element type and 8x8 fragment type: fp16 tiles, fp32 accumulate.
#define MG_GEMM_T  half            // fp16 GEMM tile element, fp32 accumulate
#define MG_GEMM_F8 simdgroup_half8x8
#endif
// MMA tile: NR0 weight rows (N) and NR1 activation rows (M) per threadgroup, NK k-elements per iteration (one K-quant scale group).
#define MG_MMA_NR0 64   // N (weight rows) per threadgroup
#define MG_MMA_NR1 64   // M (activation rows) per threadgroup
#define MG_MMA_NK  32   // K per iteration (== one K-quant scale group)

// Loads thread lid's eight weights of one NR0 x NK weight tile into registers, dequantising K-quant group g of super-block sb_i; mg_gemm_store_wtile puts them in the tile K-major so the MMA loads fragments without a transposed simdgroup_load.
// quantType: 1 FP16, 2 Q4_K, 3 Q8_0, 5 BF16, 7 Q4_0, 8 PQ2_0, 9 Q4_1, 13 Q5_K, 14 Q6_K, else dense fp32; matW: weight bytes; wv: the thread's eight weights; nBase: first weight row; sb_i: super-block index; g: scale group; kBase: first k; numSB: super-blocks per row; inDim, outDim: matrix shape; lid: thread index (0..255).
// Launch: per thread, lid < 256; lane layout nl = lid >> 2 (weight row), kk = (lid & 3) * 8.
inline void mg_gemm_load_wtile(
    int quantType, device const uchar* matW, thread MG_GEMM_T* wv,
    int nBase, int sb_i, int g, int kBase, int numSB, int inDim, int outDim, uint lid
) {
    int nl = (int)(lid >> 2);
    int kk = (int)((lid & 3u) * 8u);
    int n  = nBase + nl;
    #define MG_WT_PUT(t, v) wv[(t)] = (MG_GEMM_T)(v)
    if (n >= outDim) {
        for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f);
    } else if (quantType == 2) {                 // Q4_K
        device const uchar* p = matW + (size_t)n * (size_t)(numSB * 144) + (size_t)sb_i * 144;
        // Native half loads (p is 2-byte aligned: 144 is even) instead of the
        // byte-assemble + mg_half_to_float path — one hw convert each.
        float d    = (float)*(device const half*)(p + 0);
        float dmin = (float)*(device const half*)(p + 2);
        device const uchar* s = p + 4;
        float sc_g, mn_g;
        if (g < 4) {
            sc_g = d    * (float)(s[g] & 0x3F);
            mn_g = dmin * (float)(s[g + 4] & 0x3F);
        } else {
            sc_g = d    * (float)((s[g + 4] & 0x0F) | ((s[g - 4] >> 2) & 0x30));
            mn_g = dmin * (float)((s[g + 4] >> 4)   | ((s[g]     >> 2) & 0x30));
        }
        device const uchar* qs = p + 16 + (g >> 1) * 32 + kk;
        bool hi = (g & 1) != 0;
        for (int t = 0; t < 8; t++) {
            uint nib = hi ? (uint)(qs[t] >> 4) : (uint)(qs[t] & 0x0F);
            MG_WT_PUT(t, (float)nib * sc_g - mn_g);
        }
    } else if (quantType == 14) {                // Q6_K
        device const uchar*  p      = matW + (size_t)n * (size_t)(numSB * 210) + (size_t)sb_i * 210;
        device const uchar*  ql     = p;
        device const uchar*  qh     = p + 128;
        device const int8_t* scales = (device const int8_t*)(p + 192);
        float d = mg_half_to_float((ushort)p[208] | ((ushort)p[209] << 8));
        int hlf    = g >> 2;
        int gp     = g & 3;
        int ql_off = hlf * 64;
        int qh_off = hlf * 32;
        int sc_off = hlf * 8;

        // kk is a multiple of 8 and t < 8, so (kk + t) >> 4 == kk >> 4 for every
        // t: the Q6_K scale index is constant across the lane's 8 outputs. Hoist
        // the scattered int8 scale load and the d*scale product out of the loop
        // (was 8x each) and precompute the gp-branch selectors instead of a
        // 4-way branch per t.
        int   sci     = sc_off + (kk >> 4) + (gp << 1);   // gp -> +{0,2,4,6}
        float dscale  = d * (float)scales[sci];
        int   qlAdd   = (gp & 1) ? 32 : 0;                // gp 1,3 -> ql[... + 32]
        bool  qlHi    = (gp >= 2);                        // gp 2,3 -> high nibble
        int   qhShift = gp << 1;                          // 0,2,4,6
        device const uchar* qlRow = ql + ql_off + kk + qlAdd;
        device const uchar* qhRow = qh + qh_off + kk;
        for (int t = 0; t < 8; t++) {
            uint lo   = (uint)qlRow[t];
            uint qnib = qlHi ? (lo >> 4) : (lo & 0x0Fu);
            uint qhi  = ((uint)qhRow[t] >> qhShift) & 3u;
            int  q    = (int)(qnib | (qhi << 4)) - 32;
            MG_WT_PUT(t, dscale * (float)q);
        }
    } else if (quantType == 3) {                 // q8_0 (34 B / 32 elems)
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            // Stride from inDim, as the host sizes the row (compileGEMV's wSize = ceil(inDim/32) blocks).
            // numSB counts 256-element superblocks, so numSB*8 only equals the block count when inDim is a
            // multiple of 256; for a ragged inDim (576, 96, 1568) it overshoots and every row but the first
            // was read from the wrong offset.
            device const uchar* bp = matW + (size_t)n * (size_t)(((inDim + 31) / 32) * 34)
                                   + (size_t)((kBase + kk) / 32) * 34;
            float scale = (float)(*(device const half*)bp);
            for (int t = 0; t < 8; t++) {
                int k = kBase + kk + t;
                MG_WT_PUT(t, (k < inDim) ? (float)((int8_t)bp[2 + ((kk + t) & 31)]) * scale : 0.0f);
            }
        }
    } else if (quantType == 7) {                  // q4_0 (18 B / 32 elems)
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            // Row stride from inDim, not numSB*8 -- see the q8_0 branch above.
            device const uchar* bp = matW + (size_t)n * (size_t)(((inDim + 31) / 32) * 18)
                                   + (size_t)((kBase + kk) / 32) * 18;
            float scale = (float)(*(device const half*)bp);
            // As the q4_1 branch below: a thread's eight elements are eight consecutive nibble bytes of one block,
            // and kk alone decides low or high nibble. Blocks are 18 bytes here, so only 2-byte alignment can be
            // assumed (the scale load above already assumes that much) -- four ushort loads rather than the two
            // uint loads q4_1's 20-byte blocks allow, still half the eight byte loads this used to issue.
            const int byteBase = 2 + (kk & 8);
            const bool hiNib = kk >= 16;
            device const ushort* wp = (device const ushort*)(bp + byteBase);
            const ushort h0 = wp[0], h1 = wp[1], h2 = wp[2], h3 = wp[3];
            const bool whole = kBase + kk + 8 <= inDim;
            for (int t = 0; t < 8; t++) {
                float v = 0.0f;
                if (whole || kBase + kk + t < inDim) {
                    const ushort pairBytes = (t < 2) ? h0 : ((t < 4) ? h1 : ((t < 6) ? h2 : h3));
                    const uint by = (uint)((t & 1) ? (pairBytes >> 8) : (pairBytes & 0xFFu));
                    const uint nib = hiNib ? (by >> 4) : (by & 0x0Fu);
                    v = ((float)nib - 8.0f) * scale;
                }
                MG_WT_PUT(t, v);
            }
        }
    } else if (quantType == 9) {                  // q4_1 (20 B / 32 elems, w = q * d + m)
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            // Row stride from inDim, the way the host sizes the buffer (compileGEMV's wSize), not from numSB:
            // numSB counts 256-element superblocks, which only agrees with the block count when inDim is a
            // multiple of 256.
            device const uchar* bp = matW + (size_t)n * (size_t)(((inDim + 31) / 32) * 20)
                                   + (size_t)((kBase + kk) / 32) * 20;
            float d = (float)((device const half*)bp)[0];
            float m = (float)((device const half*)bp)[1];
            // kk is a multiple of 8 and t stays under 8, so a thread's eight elements sit in ONE block and in
            // eight CONSECUTIVE nibble bytes of it: loc = kk..kk+7 walks (loc & 15) = 0..7 or 8..15 without
            // wrapping, and whether they are the low or the high nibbles is decided once by kk. So two aligned
            // 4-byte loads replace eight 1-byte ones (blocks are 20 bytes and rows a whole number of them, so bp
            // is 4-byte aligned, and byte 4 + (kk & 8) .. + 7 stays inside the block). Measured on the grouped
            // expert kernel at Inkling 2 Mini's down projection, where this staging was a third of the runtime.
            const int byteBase = 4 + (kk & 8);
            const bool hiNib = kk >= 16;
            const uint w01 = *(device const uint*)(bp + byteBase);
            const uint w23 = *(device const uint*)(bp + byteBase + 4);
            const bool whole = kBase + kk + 8 <= inDim; // the common case: no per-element bound to test
            for (int t = 0; t < 8; t++) {
                float v = 0.0f;
                if (whole || kBase + kk + t < inDim) {
                    const uint word = (t < 4) ? w01 : w23;
                    const uint by = (word >> (8u * (uint)(t & 3))) & 0xFFu;
                    const uint nib = hiNib ? (by >> 4) : (by & 0x0Fu);
                    v = (float)nib * d + m;
                }
                MG_WT_PUT(t, v);
            }
        }
    } else if (quantType == 8) {                  // pq2_0 (34 B / 128 elems, w = (code - 1) * d)
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            device const uchar* row = matW + (size_t)n * (size_t)(((inDim + 127) / 128) * 34);
            for (int t = 0; t < 8; t++) {
                int k = kBase + kk + t;
                float v = 0.0f;
                if (k < inDim) {
                    device const uchar* bp = row + (size_t)(k >> 7) * 34u;
                    float d = (float)(*(device const half*)bp);
                    uint e = (uint)k & 127u;
                    v = (float)((int)((bp[2u + (e >> 2)] >> ((e & 3u) * 2u)) & 3u) - 1) * d;
                }
                MG_WT_PUT(t, v);
            }
        }
    } else if (quantType == 13) {                 // q5_K (176 B / 256 elems)
        if (kBase >= inDim) { for (int t = 0; t < 8; t++) MG_WT_PUT(t, 0.0f); }
        else {
            device const uchar* sbPtr = matW + (size_t)n * ((size_t)numSB * 176)
                                      + (size_t)sb_i * 176;
            for (int t = 0; t < 8; t++) {
                int loc = g * 32 + kk + t;         // 0..255 within the superblock
                int k = kBase + kk + t;
                MG_WT_PUT(t, (k < inDim) ? mg_q5k_weight(sbPtr, loc) : 0.0f);
            }
        }
    } else if (quantType == 1) {                  // fp16 (IEEE binary16, 2 B/elem, un-blocked)
        device const ushort* wr = (device const ushort*)matW + (size_t)n * (size_t)inDim;
        for (int t = 0; t < 8; t++) {
            int k = kBase + kk + t;
            MG_WT_PUT(t, (k < inDim) ? mg_half_to_float(wr[k]) : 0.0f);
        }
    } else if (quantType == 5) {                  // bf16 (2 B/elem, no blocking --
                                                    // same un-blocked row addressing
                                                    // as the dense-fp32 branch below,
                                                    // just half the stride and a
                                                    // per-element dequant: BF16's
                                                    // bit pattern IS an IEEE754
                                                    // float's upper 16 bits, so
                                                    // zero-extending and shifting
                                                    // left 16 recovers it exactly)
        device const ushort* wr = (device const ushort*)matW + (size_t)n * (size_t)inDim;
        for (int t = 0; t < 8; t++) {
            int k = kBase + kk + t;
            MG_WT_PUT(t, (k < inDim) ? as_type<float>(((uint)wr[k]) << 16) : 0.0f);
        }
    } else {                                     // dense fp32
        device const float* wr = (device const float*)matW + (size_t)n * (size_t)inDim;
        for (int t = 0; t < 8; t++) {
            int k = kBase + kk + t;
            MG_WT_PUT(t, (k < inDim) ? wr[k] : 0.0f);
        }
    }
    #undef MG_WT_PUT
}

// Stores the eight weights mg_gemm_load_wtile gave thread lid into the K-major tile sa (sa[k * NR0 + n]).
// wv: the thread's weights; sa: threadgroup tile; lid: thread index (0..255).
// Launch: called by the 256 threads of a threadgroup.
inline void mg_gemm_store_wtile(thread const MG_GEMM_T* wv, threadgroup MG_GEMM_T* sa, uint lid) {
    threadgroup MG_GEMM_T* dst = sa + (size_t)((lid & 3u) * 8u) * MG_MMA_NR0 + (lid >> 2);
    for (int t = 0; t < 8; t++) dst[(size_t)t * MG_MMA_NR0] = wv[t];
}

// Stages one NR0 x NK weight tile into sa: mg_gemm_load_wtile, then mg_gemm_store_wtile.
// Arguments as mg_gemm_load_wtile, sa: threadgroup tile.
// Launch: called by the 256 threads of a threadgroup (other threads return).
inline void mg_gemm_stage_wtile(
    int quantType, device const uchar* matW, threadgroup MG_GEMM_T* sa,
    int nBase, int sb_i, int g, int kBase, int numSB, int inDim, int outDim, uint lid
) {
    if (lid >= 256u) return;
    MG_GEMM_T wv[8];
    mg_gemm_load_wtile(quantType, matW, wv, nBase, sb_i, g, kBase, numSB, inDim, outDim, lid);
    mg_gemm_store_wtile(wv, sa, lid);
}

// Loads thread lid's eight activations of one NR1 x NK activation tile into registers: tile entries lid + 256 * i,
// row-major (entry idx is row idx / NK, column idx % NK), zero past batchM and inDim.
// inMat: [batchM, inDim] f32 read; av: the thread's eight activations; mBase: first activation row; kBase: first k; batchM, inDim: matrix shape; lid: thread index (0..255).
// Launch: per thread, lid < 256 (NR1 * NK == 8 * 256).
inline void mg_gemm_load_atile(
    device const float* inMat, thread MG_GEMM_T* av,
    int mBase, int kBase, int batchM, int inDim, uint lid
) {
    for (int i = 0; i < 8; i++) {
        uint idx = lid + 256u * (uint)i;
        int m = mBase + (int)(idx >> 5);
        int k = kBase + (int)(idx & 31u);
        av[i] = (MG_GEMM_T)((m < batchM && k < inDim) ? inMat[(size_t)m * (size_t)inDim + (size_t)k] : 0.0f);
    }
}

// Stores the activations mg_gemm_load_atile gave thread lid into the row-major tile sb (sb[ml * NK + kk]).
// av: the thread's activations; sb: threadgroup tile; lid: thread index (0..255).
// Launch: called by the 256 threads of a threadgroup.
inline void mg_gemm_store_atile(thread const MG_GEMM_T* av, threadgroup MG_GEMM_T* sb, uint lid) {
    for (int i = 0; i < 8; i++) sb[lid + 256u * (uint)i] = av[i];
}


// Stores the eight weights mg_gemm_load_wtile gave thread lid into mg_gemm_mma_k's blocked weight tile: 8x8 blocks of
// 64 contiguous elements, block (k / 8, n / 8) at (k / 8 * NR0 / 8 + n / 8) * 64 and n-major inside, so a thread's
// eight consecutive k are two vector stores and a fragment load reads 128 contiguous bytes. (The K-major tile of
// mg_gemm_store_wtile has a 128-byte row stride, which puts the eight rows of a fragment in the same banks.)
// wv: the thread's weights; sa: threadgroup tile; lid: thread index (0..255).
// Launch: called by the 256 threads of a threadgroup.
inline void mg_gemm_store_wtile_blk(thread const MG_GEMM_T* wv, threadgroup MG_GEMM_T* sa, uint lid) {
    uint n = lid >> 2;
    threadgroup MG_GEMM_T* dst = sa + (size_t)(((lid & 3u) * (MG_MMA_NR0 / 8) + (n >> 3)) * 64u + (n & 7u) * 8u);
    *(threadgroup vec<MG_GEMM_T, 4>*)(dst)     = vec<MG_GEMM_T, 4>(wv[0], wv[1], wv[2], wv[3]);
    *(threadgroup vec<MG_GEMM_T, 4>*)(dst + 4) = vec<MG_GEMM_T, 4>(wv[4], wv[5], wv[6], wv[7]);
}

// Loads thread lid's eight activations of one NR1 x NK activation tile into registers: row lid / 4, the eight
// consecutive k from (lid % 4) * 8, zero past batchM and inDim.
// inMat: [batchM, inDim] f32 read; av: the thread's eight activations; mBase: first activation row; kBase: first k; batchM, inDim: matrix shape; lid: thread index (0..255).
// Launch: per thread, lid < 256 (NR1 * NK == 8 * 256).
inline void mg_gemm_load_atile_blk(
    device const float* inMat, thread MG_GEMM_T* av,
    int mBase, int kBase, int batchM, int inDim, uint lid
) {
    int m = mBase + (int)(lid >> 2);
    int k0 = kBase + (int)(lid & 3u) * 8;
    device const float* p = inMat + (size_t)m * (size_t)inDim + (size_t)k0;
    if (m < batchM && k0 + 8 <= inDim) {
        for (int t = 0; t < 8; t++) av[t] = (MG_GEMM_T)p[t];
    } else {
        for (int t = 0; t < 8; t++) av[t] = (MG_GEMM_T)((m < batchM && k0 + t < inDim) ? p[t] : 0.0f);
    }
}

// Stores the activations mg_gemm_load_atile_blk gave thread lid into mg_gemm_mma_k's blocked activation tile: 8x8
// blocks of 64 contiguous elements, block (m / 8, k / 8) at (m / 8 * NK / 8 + k / 8) * 64, row-major inside.
// av: the thread's activations; sb: threadgroup tile; lid: thread index (0..255).
// Launch: called by the 256 threads of a threadgroup.
inline void mg_gemm_store_atile_blk(thread const MG_GEMM_T* av, threadgroup MG_GEMM_T* sb, uint lid) {
    uint m = lid >> 2;
    threadgroup MG_GEMM_T* dst = sb + (size_t)(((m >> 3) * (MG_MMA_NK / 8) + (lid & 3u)) * 64u + (m & 7u) * 8u);
    *(threadgroup vec<MG_GEMM_T, 4>*)(dst)     = vec<MG_GEMM_T, 4>(av[0], av[1], av[2], av[3]);
    *(threadgroup vec<MG_GEMM_T, 4>*)(dst + 4) = vec<MG_GEMM_T, 4>(av[4], av[5], av[6], av[7]);
}

// K loop of mg_gemm_mma: 8 accumulator fragments indexed only by compile-time constants, so they stay in registers.
// inMat, matW, outMat, batchM, inDim, outDim, quantType: as mg_gemm_mma; nBase, mBase: first weight / activation row of the tile; simdId, simdLane, lid: launch ids; numSB: super-blocks per row; sa, sb, sc: threadgroup tiles and per-simdgroup store scratch.
// Launch: called by the threadgroup that owns the tile; simdgroups 0..7 run the fragments.
inline void mg_gemm_mma_k(
    device const float* inMat, device const uchar* matW, device float* outMat,
    int batchM, int inDim, int outDim, int quantType,
    int nBase, int mBase, uint simdId, uint simdLane, uint lid, int numSB,
    threadgroup MG_GEMM_T* sa, threadgroup MG_GEMM_T* sb, threadgroup float* sc
) {
    simdgroup_float8x8 acc[8];
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // The next group's weights and activations are loaded into registers while this group's MMAs run, so the
    // device-memory latency of a step overlaps the work of the one before instead of stalling every threadgroup
    // at the barrier; few threadgroups cover a small batch (16 for 64 weight rows of a 1024-wide output), so
    // nothing else would hide it.
    int nGroups = numSB * 8;
    MG_GEMM_T wv[8], av[8];
    mg_gemm_load_wtile(quantType, matW, wv, nBase, 0, 0, 0, numSB, inDim, outDim, lid);
    mg_gemm_load_atile_blk(inMat, av, mBase, 0, batchM, inDim, lid);

    // A tile of at most 32 rows leaves the simdgroups of the lower half (rows 32..63) nothing but padding to
    // multiply, and the matrix units are a limit at these sizes: those four simdgroups take the odd k8 steps of the
    // upper half's fragments instead, and their sums are added in once at the end, always in the same order.
    const bool splitK = batchM - mBase <= 32;
    const uint mHalf = splitK ? 0u : (simdId >> 2);
    const int kOdd = splitK ? (int)(simdId >> 2) : -1;
    for (int grp = 0; grp < nGroups; grp++) {
        mg_gemm_store_wtile_blk(wv, sa, lid);
        mg_gemm_store_atile_blk(av, sb, lid);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (grp + 1 < nGroups) {
            int next = grp + 1;
            mg_gemm_load_wtile(quantType, matW, wv, nBase, next >> 3, next & 7, next * MG_MMA_NK, numSB, inDim, outDim, lid);
            mg_gemm_load_atile_blk(inMat, av, mBase, next * MG_MMA_NK, batchM, inDim, lid);
        }

        if (simdId < 8u) {
            // Register blocking: this simdgroup owns a 2-wide (N) x 4-tall (M)
            // block of 8x8 fragments rather than 1 column x 8 rows. Same 8 MMAs
            // per k8 step, but 2+4 = 6 threadgroup loads instead of 1+8 = 9,
            // and each loaded fragment is reused by 4 (fW) or 2 (fA) of them.
            //   simdId -> nPair = simdId & 3, mHalf = simdId >> 2
            //   n8 = 2*nPair + {0,1}      m8 = 4*mHalf + {0..3}
            // 4 nPairs x 2 mHalves = the 8 simdgroups, covering all 8x8.
            uint nPair = simdId & 3u;
            threadgroup const MG_GEMM_T* saN = sa + (size_t)nPair * 2 * 64;
            threadgroup const MG_GEMM_T* sbM = sb + (size_t)mHalf * 4 * (MG_MMA_NK / 8) * 64;
#pragma unroll
            for (int ik = 0; ik < MG_MMA_NK / 8; ik++) {
                if (kOdd >= 0 && (ik & 1) != kOdd) continue;
                MG_GEMM_F8 fW0, fW1;
                simdgroup_load(fW0, saN + (size_t)ik * (MG_MMA_NR0 / 8) * 64, 8, ulong2(0, 0), true);
                simdgroup_load(fW1, saN + (size_t)ik * (MG_MMA_NR0 / 8) * 64 + 64, 8, ulong2(0, 0), true);
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    MG_GEMM_F8 fA;
                    simdgroup_load(fA, sbM + (size_t)(mm * (MG_MMA_NK / 8) + ik) * 64, 8);
                    simdgroup_multiply_accumulate(acc[mm * 2 + 0], fA, fW0, acc[mm * 2 + 0]);
                    simdgroup_multiply_accumulate(acc[mm * 2 + 1], fA, fW1, acc[mm * 2 + 1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (splitK) {
        // The odd-step simdgroups hand their sums to the even-step one of the same fragments through the weight and
        // activation tiles, which hold 4 x 8 fragments of fp32 between them; adding a fragment is a multiply by I.
        threadgroup float* part = (threadgroup float*)(((simdId & 3u) < 2u) ? sa : sb) + (size_t)(simdId & 1u) * 512;
        if (simdId >= 4u) {
#pragma unroll
            for (int i = 0; i < 8; i++) simdgroup_store(acc[i], part + i * 64, 8);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simdId >= 4u) return;
        const simdgroup_float8x8 ident = simdgroup_float8x8(1.0f);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            simdgroup_float8x8 p;
            simdgroup_load(p, part + i * 64, 8);
            simdgroup_multiply_accumulate(acc[i], p, ident, acc[i]);
        }
    }
    if (simdId >= 8u) return;

    uint nPair = simdId & 3u;
    int n0 = nBase + (int)nPair * 16;
    int m0 = mBase + (int)mHalf * 32;

    if (nBase + MG_MMA_NR0 <= outDim && mBase + MG_MMA_NR1 <= batchM) {
        device float* Cbase = outMat + (size_t)m0 * (size_t)outDim + n0;
#pragma unroll
        for (int mm = 0; mm < 4; mm++) {
            device float* row = Cbase + (size_t)mm * 8 * (size_t)outDim;
            simdgroup_store(acc[mm * 2 + 0], row, outDim);
            simdgroup_store(acc[mm * 2 + 1], row + 8, outDim);
        }
        return;
    }

    threadgroup float* my = sc + (size_t)simdId * 64;
#pragma unroll
    for (int mm = 0; mm < 4; mm++) {
#pragma unroll
        for (int nn = 0; nn < 2; nn++) {
            simdgroup_store(acc[mm * 2 + nn], my, 8);
            simdgroup_barrier(mem_flags::mem_none);
            for (uint e = simdLane; e < 64u; e += 32u) {
                int mlocal = (int)e >> 3;
                int nlocal = (int)e & 7;
                int n = n0 + nn * 8 + nlocal;
                int m = m0 + mm * 8 + mlocal;
                if (n < outDim && m < batchM) {
                    outMat[(size_t)m * (size_t)outDim + n] = my[mlocal * 8 + nlocal];
                }
            }
            simdgroup_barrier(mem_flags::mem_none);
        }
    }
}

// Batched GEMM on the simdgroup matrix units, C[m,n] = sum_k A[m,k] * dequant(W)[n,k] for Q4_K, Q6_K or fp32 weights: one threadgroup owns an NR1 x NR0 slab, K advances one scale group at a time through threadgroup tiles.
// inMat: [batchM, inDim] f32 read; matW: weight rows [outDim, inDim]; outMat: [batchM, outDim] f32 write; batchM, inDim, outDim: shapes; quantType: 1 FP16, 2 Q4_K, 3 Q8_0, 5 BF16, 7 Q4_0, 8 PQ2_0, 9 Q4_1, 13 Q5_K, 14 Q6_K, else dense fp32; tgN, tgM: tile coordinates; simdId, simdLane: simdgroup and lane; sa: [NR0*NK] weight tile; sb: [NR1*NK] activation tile; sc: [8*8*8] store scratch.
// Launch: grid (ceil(N/64), ceil(M/64)), 256 threads (8 simdgroups); every thread joins the barriers, only simdgroups 0..7 run MMA.
inline void mg_gemm_mma(
    device const float* inMat,
    device const uchar* matW,
    device float*       outMat,
    int batchM, int inDim, int outDim, int quantType,
    uint tgN, uint tgM, uint simdId, uint simdLane,
    threadgroup MG_GEMM_T* sa,   // [MG_MMA_NR0 * MG_MMA_NK]  dequantized weight tile
    threadgroup MG_GEMM_T* sb,   // [MG_MMA_NR1 * MG_MMA_NK]  activation tile
    threadgroup float*     sc    // [8 * 8 * 8]               per-simdgroup store scratch
) {
    int numSB = (inDim + 255) / 256;
    int nBase = (int)tgN * MG_MMA_NR0;
    int mBase = (int)tgM * MG_MMA_NR1;
    uint lid  = simdId * 32u + simdLane;

    // Every tile, a partial one included, runs the 8-fragment kernel: the activation tile is zero-padded past batchM
    // and the store is guarded, so the padding rows cost only their MMAs. A fragment count chosen at run time would
    // save those, but indexing acc[] with a runtime bound moves the accumulators out of registers into scratch, and
    // that costs more: BenchmarkMathEngine_QuantizedMatMulMidBatch measured a 32-row tile slower than a 64-row one.
    mg_gemm_mma_k(inMat, matW, outMat, batchM, inDim, outDim, quantType,
                  nBase, mBase, simdId, simdLane, lid, numSB, sa, sb, sc);
}

// Simdgroup-matrix GEMM for the quantised and dense GEMM ops (eager and ICB); quantType is a runtime constant.
// inMat: [batchM, inDim] f32 read; matW: weight bytes; outMat: [batchM, outDim] f32 write; batchM, inDim, outDim: shapes; quantType: 1 FP16, 2 Q4_K, 3 Q8_0, 5 BF16, 7 Q4_0, 8 PQ2_0, 9 Q4_1, 13 Q5_K, 14 Q6_K, else dense fp32.
// Launch: 2D, (ceil(outDim/64), ceil(batchM/64)) threadgroups of exactly 256 threads.
kernel void gemm_mma_kernel(
    device const float* inMat   [[buffer(0)]],
    device const uchar* matW    [[buffer(1)]],
    device float*       outMat  [[buffer(2)]],
    constant uint32_t&  batchM  [[buffer(3)]],
    constant uint32_t&  inDim   [[buffer(4)]],
    constant uint32_t&  outDim  [[buffer(5)]],
    constant uint32_t&  quantType [[buffer(6)]],
    uint3 tgpig    [[threadgroup_position_in_grid]],
    uint  simdId   [[simdgroup_index_in_threadgroup]],
    uint  simdLane [[thread_index_in_simdgroup]]
) {
    threadgroup MG_GEMM_T mmaSA[MG_MMA_NR0 * MG_MMA_NK];
    threadgroup MG_GEMM_T mmaSB[MG_MMA_NR1 * MG_MMA_NK];
    threadgroup float     mmaSC[8 * 8 * 8];
    // Launched with a fixed tg=(256,1,1) (see CompileProgramToICB's OpQ4KGEMM/OpQ6KGEMM/OpDenseGEMM case).
    mg_gemm_mma(inMat, matW, outMat, (int)batchM, (int)inDim, (int)outDim, (int)quantType,
                tgpig.x, tgpig.y, simdId, simdLane, mmaSA, mmaSB, mmaSC);
}

// Q6_K GEMV: one simdgroup per output row via mg_dot_q6_k_row.
// inVec: [inDim] f32 read; matrixW: weight bytes, rows of inDim values; outVec: [outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup; tgScratch: threadgroup scratch (unused)
// Launch: totalGroups threadgroups; simdgroup rows strided by totalGroups * simdGroupsPerTG.
inline void mg_q6k_gemv(
    device const float* inVec,
    device const uchar* matrixW,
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
    int numSB = (inDim + 255) / 256;
    int rowsPerGroup = (outDim + (int)totalGroups - 1) / (int)totalGroups;
    int groupStartRow = (int)groupIdx * rowsPerGroup;
    int groupEndRow = min((int)(groupIdx + 1) * rowsPerGroup, outDim);

    for (int row = groupStartRow + (int)simdGroupId; row < groupEndRow; row += (int)simdGroupsPerTG) {
        device const uchar* rowPtr = matrixW + (size_t)row * (size_t)(numSB * 210);
        float dotSum = mg_dot_q6_k_row(rowPtr, inVec, inDim, simdLaneId);
        if (simdLaneId == 0) {
            outVec[row] = dotSum;
        }
    }
}
// Round 3: the older per-row GEMV entry points (q4k_gemv_kernel,
// q5k_gemv_kernel, q6k_gemv_kernel) were deleted. Every M == 1 GEMV now goes
// through the *_llamashape_kernel of its quant, which is what the ICB decode
// path runs. On a 2560x10240 gate: Q4_K 69.5 -> 113 GB/s, Q5_K 30.2 -> 65.4,
// Q6_K 50.7 -> 89.3, all bit-identical to the kernels they replaced.
//
// mg_q6k_gemv (the inline the deleted q6k_gemv_kernel wrapped) stays — the
// the (deleted) interpreter used to call it.



// BF16-weight GEMV: one simdgroup per row, fp32 accumulate.
// inVec: [inDim] f32 read; matrixW: weight bytes, rows of inDim values; outVec: [outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup; tgScratch: threadgroup scratch (unused) (weights are [outDim, inDim] bf16)
// Launch: totalGroups threadgroups; simdgroup rows strided by totalGroups * simdGroupsPerTG.
inline void mg_bf16_gemv(
    device const float* inVec,
    device const uchar* matrixW,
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
    int totalSimd = (int)totalGroups * (int)simdGroupsPerTG;
    int startRow = (int)(groupIdx * simdGroupsPerTG + simdGroupId);
    device const ushort* w_bf16 = (device const ushort*)matrixW;

    for (int row = startRow; row < outDim; row += totalSimd) {
        device const ushort* wRow = w_bf16 + (size_t)row * (size_t)inDim;
        float dotSum = 0.0f;
        for (int p = (int)simdLaneId; p < inDim; p += 32) {
            uint val32 = ((uint)wRow[p]) << 16;
            float wVal = as_type<float>(val32);
            dotSum += inVec[p] * wVal;
        }
        dotSum = simd_sum(dotSum);
        if (simdLaneId == 0) {
            outVec[row] = dotSum;
        }
    }
}

// BF16-weight GEMV (eager launch); see mg_bf16_gemv.
// inA: [inDim] f32 read; inB_bytes: [outDim, inDim] bf16 weights; out: [outDim] f32 write; inDim, outDim: matrix shape.
// Launch: 1D, any threadgroup count, 32-lane simdgroups; rows are strided across all simdgroups.
kernel void gemv_bf16_kernel(
    device const float* inA [[buffer(0)]],
    device const uchar* inB_bytes [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& inDim [[buffer(3)]],
    constant uint32_t& outDim [[buffer(4)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint totalGroups [[threadgroups_per_grid]]
) {
    mg_bf16_gemv(inA, inB_bytes, out, (int)inDim, (int)outDim, groupIdx, simdGroupId, simdLaneId, totalGroups, 32, nullptr);
}

// FP16-weight GEMV: mg_bf16_gemv with IEEE binary16 weights.
// inVec: [inDim] f32 read; matrixW: weight bytes, rows of inDim values; outVec: [outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup; tgScratch: threadgroup scratch (unused) (weights are [outDim, inDim] fp16)
// Launch: totalGroups threadgroups; simdgroup rows strided by totalGroups * simdGroupsPerTG.
inline void mg_fp16_gemv(
    device const float* inVec,
    device const uchar* matrixW,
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
    int totalSimd = (int)totalGroups * (int)simdGroupsPerTG;
    int startRow = (int)(groupIdx * simdGroupsPerTG + simdGroupId);
    device const ushort* w_f16 = (device const ushort*)matrixW;

    for (int row = startRow; row < outDim; row += totalSimd) {
        device const ushort* wRow = w_f16 + (size_t)row * (size_t)inDim;
        float dotSum = 0.0f;
        for (int p = (int)simdLaneId; p < inDim; p += 32) {
            dotSum += inVec[p] * mg_half_to_float(wRow[p]);
        }
        dotSum = simd_sum(dotSum);
        if (simdLaneId == 0) {
            outVec[row] = dotSum;
        }
    }
}

// FP16-weight GEMV (eager launch); see mg_fp16_gemv.
// inA: [inDim] f32 read; inB_bytes: [outDim, inDim] fp16 weights; out: [outDim] f32 write; inDim, outDim: matrix shape.
// Launch: 1D, any threadgroup count, 32-lane simdgroups; rows are strided across all simdgroups.
kernel void gemv_f16_kernel(
    device const float* inA [[buffer(0)]],
    device const uchar* inB_bytes [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& inDim [[buffer(3)]],
    constant uint32_t& outDim [[buffer(4)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint totalGroups [[threadgroups_per_grid]]
) {
    mg_fp16_gemv(inA, inB_bytes, out, (int)inDim, (int)outDim, groupIdx, simdGroupId, simdLaneId, totalGroups, 32, nullptr);
}

// Factored-scale variant of mg_q4k_sb_fma: sum(nibble*y) and sum(y) per scale group, scale/min applied once per group.
// sc: lane scales; q1v, q2v: quant slices; yl0..yl3, yh0..yh3: activation planes as in mg_q4k_sb_fma.
// Per-thread helper, no launch geometry.
inline float mg_q4k_sb_fma_factored(mg_q4k_sc sc, uint2 q1v, uint2 q2v,
                                    float4 yl0, float4 yl1, float4 yl2, float4 yl3,
                                    float4 yh0, float4 yh1, float4 yh2, float4 yh3) {
    float4 lo1a, hi1a, lo1b, hi1b, lo2a, hi2a, lo2b, hi2b;
    mg_nibbles4(q1v.x, lo1a, hi1a);
    mg_nibbles4(q1v.y, lo1b, hi1b);
    mg_nibbles4(q2v.x, lo2a, hi2a);
    mg_nibbles4(q2v.y, lo2b, hi2b);
    float4 pA = lo1a * yl0 + lo1b * yl1, sA = yl0 + yl1;
    float4 pB = hi1a * yl2 + hi1b * yl3, sB = yl2 + yl3;
    float4 pC = lo2a * yh0 + lo2b * yh1, sC = yh0 + yh1;
    float4 pD = hi2a * yh2 + hi2b * yh3, sD = yh2 + yh3;
    float4 acc = sc.scA * pA - sc.mA * sA + sc.scB * pB - sc.mB * sB
               + sc.scC * pC - sc.mC * sC + sc.scD * pD - sc.mD * sD;
    return acc.x + acc.y + acc.z + acc.w;
}

// mg_q4k_sb_head reading d / dmin as aligned half loads (the super-block is 2-byte aligned).
// sbPtr: super-block bytes; it: lane 0..7 within the block; sc: scales out; q1v, q2v: quant slices out; ybaseLo: activation offset out.
// Per-thread helper, no launch geometry.
inline void mg_q4k_sb_head_h(device const uchar* sbPtr, uint it,
                             thread mg_q4k_sc& sc, thread uint2& q1v, thread uint2& q2v,
                             thread uint& ybaseLo) {
    device const half* dh = (device const half*)sbPtr;
    float d    = (float)dh[0];
    float dmin = (float)dh[1];
    uint iq = it >> 2;
    uint ir = it & 3;
    sc = mg_q4k_lane_scales(sbPtr + 4, d, dmin, iq);
    device const uchar* qs = sbPtr + 16;
    uint qoff = (iq << 5) + (ir << 3);
    q1v = *(device const uint2*)(qs + qoff);
    q2v = *(device const uint2*)(qs + qoff + 64);
    ybaseLo = (iq << 6) + (ir << 3);
}

// Deferred-shift Q4_K core (llama.cpp): nibbles are masked without shifting (scaled by 1, 256, 16, 4096) and the scaling is undone once per group; this is the production Q4_K dequant core.
// sc: d*sc8[0,1,4,5] in scA..scD, dmin*sc8[2,3,6,7] in mA..mD; q1v, q2v: quant slices (bytes qoff.. and qoff+64..); yl, yh: [16] activations; sumy: four group activation sums.
// Per-thread helper, no launch geometry.
inline float mg_q4k_deferred_fma(mg_q4k_sc sc, uint2 q1v, uint2 q2v,
                                 thread const float* yl, thread const float* yh,
                                 float4 sumy) {
    // q1[0..3] / q2[0..3]: the 4 packed uint16 in each uint2 (LE: .x -> [0],[1];
    // .y -> [2],[3]) — exactly llama.cpp's `device const uint16_t * q1`.
    uint w1[4] = { q1v.x & 0xFFFFu, q1v.x >> 16, q1v.y & 0xFFFFu, q1v.y >> 16 };
    uint w2[4] = { q2v.x & 0xFFFFu, q2v.x >> 16, q2v.y & 0xFFFFu, q2v.y >> 16 };
    float4 acc1 = float4(0.0f);
    float4 acc2 = float4(0.0f);
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        uint a = w1[i];
        uint b = w2[i];
        // NO shift: the mask leaves the nibble scaled by 1 / 256 / 16 / 4096.
        acc1.x += yl[2u*i + 0u] * (float)(a & 0x000Fu);
        acc1.y += yl[2u*i + 1u] * (float)(a & 0x0F00u);
        acc1.z += yl[2u*i + 8u] * (float)(a & 0x00F0u);
        acc1.w += yl[2u*i + 9u] * (float)(a & 0xF000u);
        acc2.x += yh[2u*i + 0u] * (float)(b & 0x000Fu);
        acc2.y += yh[2u*i + 1u] * (float)(b & 0x0F00u);
        acc2.z += yh[2u*i + 8u] * (float)(b & 0x00F0u);
        acc2.w += yh[2u*i + 9u] * (float)(b & 0xF000u);
    }
    // Undo the deferred scaling once per group, fold in d (already baked into
    // scA..scD): acc?.y is x256 -> * 1/256; the high-nibble group (acc?.z,acc?.w)
    // is x16 relative to the low group -> * 1/16.
    const float inv256 = 1.0f / 256.0f;
    const float inv16  = 1.0f / 16.0f;
    float s = (acc1.x + acc1.y * inv256) * sc.scA
            + (acc1.z + acc1.w * inv256) * sc.scB * inv16
            + (acc2.x + acc2.y * inv256) * sc.scC
            + (acc2.z + acc2.w * inv256) * sc.scD * inv16;
    // Min correction: -dmin * Σ(sumy[g] * sc8[min_g]) — mA..mD already carry dmin.
    s -= sumy.x * sc.mA + sumy.y * sc.mB + sumy.z * sc.mC + sumy.w * sc.mD;
    return s;
}

// Q4_K super-block partials for two weight rows against one activation set (activation float4s loaded once).
// rowA, rowB: super-block bytes of the two rows; yBase: activations of the block; it: lane 0..7; accA, accB: running partials of the two rows (read/write).
// Per-thread helper, no launch geometry.
inline void mg_q4k_sb_partial8_x2(device const uchar* rowA, device const uchar* rowB,
                                  device const float* yBase, uint it,
                                  thread float& accA, thread float& accB) {
    mg_q4k_sc scA_; uint2 qA1, qA2; uint yb;
    mg_q4k_sb_head_h(rowA, it, scA_, qA1, qA2, yb);
    mg_q4k_sc scB_; uint2 qB1, qB2; uint yb2;
    mg_q4k_sb_head_h(rowB, it, scB_, qB1, qB2, yb2);
    uint ybHi = yb + 128u;
    float4 yl0 = *(device const float4*)(yBase + yb);
    float4 yl1 = *(device const float4*)(yBase + yb + 4u);
    float4 yl2 = *(device const float4*)(yBase + yb + 32u);
    float4 yl3 = *(device const float4*)(yBase + yb + 36u);
    float4 yh0 = *(device const float4*)(yBase + ybHi);
    float4 yh1 = *(device const float4*)(yBase + ybHi + 4u);
    float4 yh2 = *(device const float4*)(yBase + ybHi + 32u);
    float4 yh3 = *(device const float4*)(yBase + ybHi + 36u);
    accA += mg_q4k_sb_fma_factored(scA_, qA1, qA2, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3);
    accB += mg_q4k_sb_fma_factored(scB_, qB1, qB2, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3);
}

// Q4_K GEMV with two output rows per simdgroup (N_DST=2): factored-scale FMA, half d/dmin loads, activations loaded once for both rows. N_DST=4 measured slower on this GPU (register pressure).
// inVec: [inDim] f32 read; matrixW: weight bytes, rows of inDim values; outVec: [outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: totalGroups threadgroups; each simdgroup handles a row pair.
inline void mg_q4k_gemv_nd2(
    device const float* inVec,
    device const uchar* matrixW,
    device float* outVec,
    int inDim,
    int outDim,
    uint groupIdx,
    uint simdGroupId,
    uint simdLaneId,
    uint totalGroups,
    uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    int numSB = (inDim + 255) / 256;
    size_t rowStride = (size_t)(numSB * 144);
    int rowsPerGroup = (outDim + (int)totalGroups - 1) / (int)totalGroups;
    int r0 = (int)groupIdx * rowsPerGroup;
    int r1 = min(r0 + rowsPerGroup, outDim);
    uint ix = simdLaneId >> 3;
    uint it = simdLaneId & 7;

    for (int rowA = r0 + (int)simdGroupId * 2; rowA < r1; rowA += (int)simdGroupsPerTG * 2) {
        int rowB = min(rowA + 1, r1 - 1);
        device const uchar* wA = matrixW + (size_t)rowA * rowStride;
        device const uchar* wB = matrixW + (size_t)rowB * rowStride;
        float accA = 0.0f, accB = 0.0f;
        for (int ib = (int)ix; ib < numSB; ib += 4) {
            mg_q4k_sb_partial8_x2(wA + (size_t)ib * 144, wB + (size_t)ib * 144,
                inVec + (size_t)ib * 256, it, accA, accB);
        }
        accA = simd_sum(accA);
        accB = simd_sum(accB);
        if (simdLaneId == 0) {
            outVec[rowA] = accA;
            if (rowB != rowA) outVec[rowB] = accB;
        }
    }
}

// mg_q4k_gemv_nd2 with the residual add fused into the final write: outVec[row] = dot + residual[row].
// inVec: [inDim] f32 read; matrixW: weight bytes, rows of inDim values; residual: [outDim] f32 read; outVec: [outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: as mg_q4k_gemv_nd2.
inline void mg_q4k_gemv_nd2_residual(
    device const float* inVec,
    device const uchar* matrixW,
    device float* outVec,
    device const float* residual,
    int inDim,
    int outDim,
    uint groupIdx,
    uint simdGroupId,
    uint simdLaneId,
    uint totalGroups,
    uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    int numSB = (inDim + 255) / 256;
    size_t rowStride = (size_t)(numSB * 144);
    int rowsPerGroup = (outDim + (int)totalGroups - 1) / (int)totalGroups;
    int r0 = (int)groupIdx * rowsPerGroup;
    int r1 = min(r0 + rowsPerGroup, outDim);
    uint ix = simdLaneId >> 3;
    uint it = simdLaneId & 7;

    for (int rowA = r0 + (int)simdGroupId * 2; rowA < r1; rowA += (int)simdGroupsPerTG * 2) {
        int rowB = min(rowA + 1, r1 - 1);
        device const uchar* wA = matrixW + (size_t)rowA * rowStride;
        device const uchar* wB = matrixW + (size_t)rowB * rowStride;
        float accA = 0.0f, accB = 0.0f;
        for (int ib = (int)ix; ib < numSB; ib += 4) {
            mg_q4k_sb_partial8_x2(wA + (size_t)ib * 144, wB + (size_t)ib * 144,
                inVec + (size_t)ib * 256, it, accA, accB);
        }
        accA = simd_sum(accA);
        accB = simd_sum(accB);
        if (simdLaneId == 0) {
            outVec[rowA] = accA + residual[rowA];
            if (rowB != rowA) outVec[rowB] = accB + residual[rowB];
        }
    }
}





// Largest column count M of the batched GEMVs (M accumulators per lane).
#define MG_GEMV_BATCH_MAXM 16

// One lane's 32 Q4_K weights of a super-block, fully dequantised (scale and min folded in) as eight float4, so the row dot is a plain sum(wf[j] * y[j]).
struct mg_q4k_wf8 { float4 a0, a1, b0, b1, c0, c1, d0, d1; };

// Dequantises a lane's Q4_K slice to mg_q4k_wf8 weights.
// sc: lane scales; q1v, q2v: quant slices.
// Per-thread helper, no launch geometry.
inline mg_q4k_wf8 mg_q4k_unpack_wf(mg_q4k_sc sc, uint2 q1v, uint2 q2v) {
    float4 lo1a, hi1a, lo1b, hi1b, lo2a, hi2a, lo2b, hi2b;
    mg_nibbles4(q1v.x, lo1a, hi1a);
    mg_nibbles4(q1v.y, lo1b, hi1b);
    mg_nibbles4(q2v.x, lo2a, hi2a);
    mg_nibbles4(q2v.y, lo2b, hi2b);
    mg_q4k_wf8 wf;
    wf.a0 = sc.scA * lo1a - sc.mA; wf.a1 = sc.scA * lo1b - sc.mA;
    wf.b0 = sc.scB * hi1a - sc.mB; wf.b1 = sc.scB * hi1b - sc.mB;
    wf.c0 = sc.scC * lo2a - sc.mC; wf.c1 = sc.scC * lo2b - sc.mC;
    wf.d0 = sc.scD * hi2a - sc.mD; wf.d1 = sc.scD * hi2b - sc.mD;
    return wf;
}

// Dot of dequantised lane weights with eight activation float4.
// wf: dequantised weights; yl0..yl3, yh0..yh3: activation planes as in mg_q4k_sb_fma.
// Per-thread helper, no launch geometry.
inline float mg_q4k_sb_dot_wf(mg_q4k_wf8 wf,
                              float4 yl0, float4 yl1, float4 yl2, float4 yl3,
                              float4 yh0, float4 yh1, float4 yh2, float4 yh3) {
    float4 acc = wf.a0 * yl0 + wf.a1 * yl1 + wf.b0 * yl2 + wf.b1 * yl3
               + wf.c0 * yh0 + wf.c1 * yh1 + wf.d0 * yh2 + wf.d1 * yh3;
    return acc.x + acc.y + acc.z + acc.w;
}

// Loads one lane's scales and quant slices for one weight row's super-block, so the batched path decodes the weight once and fans it across M columns.
// sb: super-block bytes; it: lane 0..7 within the block; sc: scales out; q1v, q2v: quant slices out.
// Per-thread helper, no launch geometry.
inline void mg_q4k_sb_deferred_head(device const uchar* sb, uint it,
                                    thread mg_q4k_sc& sc, thread uint2& q1v, thread uint2& q2v) {
    device const half* dh = (device const half*)sb;
    uint iq = it >> 2;
    uint ir = it & 3;
    sc = mg_q4k_lane_scales(sb + 4, (float)dh[0], (float)dh[1], iq);
    uint qoff = (iq << 5) + (ir << 3);
    device const uchar* q = sb + 16 + qoff;
    q1v = *(device const uint2*)q;
    q2v = *(device const uint2*)(q + 64);
}

// Small-M batched Q4_K GEMV, out[M x outDim] = inMat[M x inDim] @ W^T: the weight row is streamed once per output row and fanned out to all M columns; strided over rows, so any launch grid is correct.
// inMat: [M, inDim] f32 read; matrixW: weight bytes [outDim, inDim]; outMat: [M, outDim] f32 write; M: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: any grid; simdgroups stride the output rows.
inline void mg_q4k_gemv_batched(
    device const float* inMat,      // [M x inDim]
    device const uchar* matrixW,    // [outDim x inDim] Q4_K
    device float*       outMat,     // [M x outDim]
    int M, int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId,
    uint totalGroups, uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    if (M < 1) M = 1;
    if (M > MG_GEMV_BATCH_MAXM) M = MG_GEMV_BATCH_MAXM;
    int numSB = (inDim + 255) / 256;
    size_t rowStride = (size_t)(numSB * 144);
    uint gSg = groupIdx * simdGroupsPerTG + simdGroupId;
    uint nSg = totalGroups * simdGroupsPerTG;
    if (nSg == 0u) nSg = 1u;
    uint ix = simdLaneId >> 3;
    uint it = simdLaneId & 7;

    for (uint n = gSg; n < (uint)outDim; n += nSg) {
        device const uchar* w = matrixW + (size_t)n * rowStride;
        float acc[MG_GEMV_BATCH_MAXM];
        for (int m = 0; m < M; m++) acc[m] = 0.0f;
        for (int ib = (int)ix; ib < numSB; ib += 4) {
            mg_q4k_sc sc; uint2 q1v, q2v; uint ybaseLo;
            mg_q4k_sb_head_h(w + (size_t)ib * 144, it, sc, q1v, q2v, ybaseLo);
            uint ybaseHi = ybaseLo + 128u;
            for (int m = 0; m < M; m++) {
                device const float* y = inMat + (size_t)m * (size_t)inDim + (size_t)ib * 256;
                acc[m] += mg_q4k_sb_fma_factored(sc, q1v, q2v,
                    *(device const float4*)(y + ybaseLo),       *(device const float4*)(y + ybaseLo + 4u),
                    *(device const float4*)(y + ybaseLo + 32u), *(device const float4*)(y + ybaseLo + 36u),
                    *(device const float4*)(y + ybaseHi),       *(device const float4*)(y + ybaseHi + 4u),
                    *(device const float4*)(y + ybaseHi + 32u), *(device const float4*)(y + ybaseHi + 36u));
            }
        }
        for (int m = 0; m < M; m++) {
            float s = simd_sum(acc[m]);
            if (simdLaneId == 0u) outMat[(size_t)m * (size_t)outDim + n] = s;
        }
    }
}

// llama.cpp-grid batched Q4_K GEMV for a compile-time column count MROWS: two simdgroups x two weight rows = four output rows per threadgroup, deferred-shift dequant.
// inMat: [MROWS, inDim] f32 read; matrixW: Q4_K rows [outDim, inDim]; outMat: [MROWS, outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane.
// Launch: ceil(outDim / 4) threadgroups of 64 threads.
template <int MROWS>
inline void mg_q4k_gemv_batched_ls_t(
    device const float* inMat, device const uchar* matrixW, device float* outMat,
    int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId
) {
    int numSB = (inDim + 255) / 256;
    size_t rowStride = (size_t)(numSB * 144);
    uint ix = simdLaneId >> 3;   // 0..3, super-block stride 4
    uint it = simdLaneId & 7;
    uint iq = it >> 2;
    uint ir = it & 3;
    uint ybase = (iq << 6) + (ir << 3);   // 64*iq + 8*ir

    int nA = (int)(groupIdx * 4u + simdGroupId * 2u);   // 2 sg/TG, N_DST=2 rows/sg
    if (nA >= outDim) return;
    int nB = nA + 1;
    bool haveB = nB < outDim;
    device const uchar* wA = matrixW + (size_t)nA * rowStride;
    device const uchar* wB = matrixW + (size_t)(haveB ? nB : nA) * rowStride;

    float accA[MROWS];
    float accB[MROWS];
    #pragma unroll
    for (int m = 0; m < MROWS; m++) { accA[m] = 0.0f; accB[m] = 0.0f; }

    for (int ib = (int)ix; ib < numSB; ib += 4) {
        mg_q4k_sc scA, scB; uint2 qA1, qA2, qB1, qB2;
        mg_q4k_sb_deferred_head(wA + (size_t)ib * 144, it, scA, qA1, qA2);
        mg_q4k_sb_deferred_head(wB + (size_t)ib * 144, it, scB, qB1, qB2);
        #pragma unroll
        for (int m = 0; m < MROWS; m++) {
            device const float* y4 = inMat + (size_t)m * (size_t)inDim + (size_t)ib * 256 + ybase;
            float yl[16];
            float yh[16];
            float4 sumy = float4(0.0f);
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                float a = y4[i + 0u];   yl[i + 0u] = a; sumy.x += a;
                float b = y4[i + 32u];  yl[i + 8u] = b; sumy.y += b;
                float c = y4[i + 128u]; yh[i + 0u] = c; sumy.z += c;
                float e = y4[i + 160u]; yh[i + 8u] = e; sumy.w += e;
            }
            accA[m] += mg_q4k_deferred_fma(scA, qA1, qA2, yl, yh, sumy);
            accB[m] += mg_q4k_deferred_fma(scB, qB1, qB2, yl, yh, sumy);
        }
    }
    #pragma unroll
    for (int m = 0; m < MROWS; m++) {
        float sA = simd_sum(accA[m]);
        float sB = simd_sum(accB[m]);
        if (simdLaneId == 0u) {
            outMat[(size_t)m * (size_t)outDim + nA] = sA;
            if (haveB) outMat[(size_t)m * (size_t)outDim + nB] = sB;
        }
    }
}

// Dispatches mg_q4k_gemv_batched_ls_t on M rounded up to the next power of two (surplus columns clamped and discarded).
// inMat: [M, inDim] f32 read; matrixW: Q4_K rows [outDim, inDim]; outMat: [M, outDim] f32 write; M: column count (<= 16); inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane.
// Launch: ceil(outDim / 4) threadgroups of 64 threads.
inline void mg_q4k_gemv_batched_ls(
    device const float* inMat, device const uchar* matrixW, device float* outMat,
    int M, int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId
) {
    if (M < 1) M = 1;
    switch (M) {
        case 1:  mg_q4k_gemv_batched_ls_t<1>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        case 2:  mg_q4k_gemv_batched_ls_t<2>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        case 3:  mg_q4k_gemv_batched_ls_t<3>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        case 4:  mg_q4k_gemv_batched_ls_t<4>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        case 5:  mg_q4k_gemv_batched_ls_t<5>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        case 6:  mg_q4k_gemv_batched_ls_t<6>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        case 7:  mg_q4k_gemv_batched_ls_t<7>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        case 8:  mg_q4k_gemv_batched_ls_t<8>(inMat, matrixW, outMat, inDim, outDim, groupIdx, simdGroupId, simdLaneId); return;
        default: break;
    }
    // M > 8: 8-row chunks (re-reads the weight per chunk; rare path).
    for (int m0 = 0; m0 < M; m0 += 8) {
        int mc = min(8, M - m0);
        device const float* inC = inMat + (size_t)m0 * (size_t)inDim;
        device float* outC = outMat + (size_t)m0 * (size_t)outDim;
        switch (mc) {
            case 1: mg_q4k_gemv_batched_ls_t<1>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
            case 2: mg_q4k_gemv_batched_ls_t<2>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
            case 3: mg_q4k_gemv_batched_ls_t<3>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
            case 4: mg_q4k_gemv_batched_ls_t<4>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
            case 5: mg_q4k_gemv_batched_ls_t<5>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
            case 6: mg_q4k_gemv_batched_ls_t<6>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
            case 7: mg_q4k_gemv_batched_ls_t<7>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
            default: mg_q4k_gemv_batched_ls_t<8>(inC, matrixW, outC, inDim, outDim, groupIdx, simdGroupId, simdLaneId); break;
        }
    }
}

// Small-M batched Q6_K GEMV; weight row streamed once and fanned out to all M columns.
// inMat: [M, inDim] f32 read; matrixW: weight bytes [outDim, inDim]; outMat: [M, outDim] f32 write; M: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: any grid; simdgroups stride the output rows.
inline void mg_q6k_gemv_batched(
    device const float* inMat,
    device const uchar* matrixW,    // [outDim x inDim] Q6_K (210 B super-block)
    device float*       outMat,
    int M, int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId,
    uint totalGroups, uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    if (M < 1) M = 1;
    if (M > MG_GEMV_BATCH_MAXM) M = MG_GEMV_BATCH_MAXM;
    int numSB = (inDim + 255) / 256;
    size_t rowStride = (size_t)(numSB * 210);
    uint gSg = groupIdx * simdGroupsPerTG + simdGroupId;
    uint nSg = totalGroups * simdGroupsPerTG;
    if (nSg == 0u) nSg = 1u;
    int l = (int)simdLaneId;

    for (uint n = gSg; n < (uint)outDim; n += nSg) {
        device const uchar* row = matrixW + (size_t)n * rowStride;
        float acc[MG_GEMV_BATCH_MAXM];
        for (int m = 0; m < M; m++) acc[m] = 0.0f;
        for (int sb = 0; sb < numSB; sb++) {
            device const uchar*  sp = row + (size_t)sb * 210;
            device const uchar*  ql = sp;
            device const uchar*  qh = sp + 128;
            device const int8_t* scales = (device const int8_t*)(sp + 192);
            float d = mg_half_to_float((ushort)sp[208] | ((ushort)sp[209] << 8));
            for (int nb = 0; nb < 256; nb += 128) {
                int ql_off = nb / 2, qh_off = nb / 4, is = nb / 16 + l / 16;
                uchar qlA = ql[ql_off + l];
                uchar qlB = ql[ql_off + l + 32];
                uchar qhX = qh[qh_off + l];
                int q1 = (int)((qlA & 0x0F) | (((qhX >> 0) & 3) << 4)) - 32;
                int q2 = (int)((qlB & 0x0F) | (((qhX >> 2) & 3) << 4)) - 32;
                int q3 = (int)((qlA >> 4)   | (((qhX >> 4) & 3) << 4)) - 32;
                int q4 = (int)((qlB >> 4)   | (((qhX >> 6) & 3) << 4)) - 32;
                float f1 = d * (float)scales[is + 0] * (float)q1;
                float f2 = d * (float)scales[is + 2] * (float)q2;
                float f3 = d * (float)scales[is + 4] * (float)q3;
                float f4 = d * (float)scales[is + 6] * (float)q4;
                int p = nb + l;
                for (int m = 0; m < M; m++) {
                    device const float* y = inMat + (size_t)m * (size_t)inDim + (size_t)sb * 256;
                    acc[m] += f1 * y[p] + f2 * y[p + 32] + f3 * y[p + 64] + f4 * y[p + 96];
                }
            }
        }
        for (int m = 0; m < M; m++) {
            float s = simd_sum(acc[m]);
            if (simdLaneId == 0u) outMat[(size_t)m * (size_t)outDim + n] = s;
        }
    }
}

// Dense weight readers of mg_dense_gemv_batched_t: element i of a weight matrix as f32, exactly as the single-row
// GEMV of the format converts it, so a batched column keeps the single-row bits.
// W: weight bytes; i: element index.
// Per-thread helpers, no launch geometry.
// VEC4: the single-row GEMV of the format (gemv_f32_kernel's mg_dense_gemv) reads a row whose length is a multiple of
// four as float4 dots, so the batched one must too.
struct mg_dense_w_f32  { constant static constexpr bool VEC4 = true;  static float at(device const uchar* W, size_t i) { return ((device const float*)W)[i]; } };
// BF16 reader of mg_dense_gemv_batched_t: the upper 16 bits of an IEEE754 float.
struct mg_dense_w_bf16 { constant static constexpr bool VEC4 = false; static float at(device const uchar* W, size_t i) { return as_type<float>(((uint)((device const ushort*)W)[i]) << 16); } };
// FP16 reader of mg_dense_gemv_batched_t: IEEE binary16.
struct mg_dense_w_f16  { constant static constexpr bool VEC4 = false; static float at(device const uchar* W, size_t i) { return mg_half_to_float(((device const ushort*)W)[i]); } };

// Small-M batched dense-weight GEMV for a compile-time column count MR: the weight row is streamed once and fanned out
// to all columns. MR is compile-time so acc[] stays in registers (a runtime M indexed it dynamically and spilled it to
// memory, 7x slower at 4 columns than four single-row GEMVs); columns past M are clamped and not written. Each column
// accumulates in the single-row GEMV's order, so it is bit-identical to it.
// inMat: [M, inDim] f32 read; matrixW: weight bytes [outDim, inDim] of format D; outMat: [M, outDim] f32 write; M: real column count (<= MR); inDim, outDim: matrix shape; gSg, nSg: global simdgroup index and count; lane: lane 0..31.
// Per-simdgroup helper; simdgroups stride the output rows.
template <typename D, int MR>
inline void mg_dense_gemv_batched_t(
    device const float* inMat, device const uchar* matrixW, device float* outMat,
    int M, int inDim, int outDim, uint gSg, uint nSg, uint lane
) {
    device const float* xc[MR];
#pragma unroll
    for (int m = 0; m < MR; m++) xc[m] = inMat + (size_t)min(m, M - 1) * (size_t)inDim;
    for (uint n = gSg; n < (uint)outDim; n += nSg) {
        size_t rowOff = (size_t)n * (size_t)inDim;
        float acc[MR];
#pragma unroll
        for (int m = 0; m < MR; m++) acc[m] = 0.0f;
        if (D::VEC4 && (inDim & 3) == 0) {
            device const float4* w4 = (device const float4*)(matrixW + rowOff * 4u);
            for (int p = (int)lane; p < inDim / 4; p += 32) {
                float4 wv = w4[p];
#pragma unroll
                for (int m = 0; m < MR; m++) acc[m] += dot(((device const float4*)xc[m])[p], wv);
            }
        } else {
            for (int k = (int)lane; k < inDim; k += 32) {
                float wv = D::at(matrixW, rowOff + (size_t)k);
#pragma unroll
                for (int m = 0; m < MR; m++) acc[m] += wv * xc[m][k];
            }
        }
#pragma unroll
        for (int m = 0; m < MR; m++) {
            float s = simd_sum(acc[m]);
            if (lane == 0u && m < M) outMat[(size_t)m * (size_t)outDim + n] = s;
        }
    }
}

// Small-M batched dense-weight GEMV: mg_dense_gemv_batched_t on M rounded up to the next of 1, 2, 3, 4, 6, 8, 12, 16 (as MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL).
// inMat: [M, inDim] f32 read; matrixW: weight bytes [outDim, inDim] of format D; outMat: [M, outDim] f32 write; M: column count (clamped to 1..MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: any grid; simdgroups stride the output rows.
template <typename D>
inline void mg_dense_gemv_batched(
    device const float* inMat, device const uchar* matrixW, device float* outMat,
    int M, int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId,
    uint totalGroups, uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    M = clamp(M, 1, MG_GEMV_BATCH_MAXM);
    uint gSg = groupIdx * simdGroupsPerTG + simdGroupId;
    uint nSg = totalGroups * simdGroupsPerTG;
    if (M <= 1)       mg_dense_gemv_batched_t<D, 1>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
    else if (M <= 2)  mg_dense_gemv_batched_t<D, 2>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
    else if (M <= 3)  mg_dense_gemv_batched_t<D, 3>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
    else if (M <= 4)  mg_dense_gemv_batched_t<D, 4>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
    else if (M <= 6)  mg_dense_gemv_batched_t<D, 6>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
    else if (M <= 8)  mg_dense_gemv_batched_t<D, 8>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
    else if (M <= 12) mg_dense_gemv_batched_t<D, 12>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
    else              mg_dense_gemv_batched_t<D, 16>(inMat, matrixW, outMat, M, inDim, outDim, gSg, nSg, simdLaneId);
}

// Small-M batched fp32-weight GEMV (eager launch); see mg_dense_gemv_batched.
// inA: [batchM, inDim] f32 read; inB_bytes: weight bytes [outDim, inDim]; out: [batchM, outDim] f32 write; batchM: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape
// Launch: 1D, about core-count threadgroups of 256 threads (8 simdgroups).
kernel void gemv_batched_f32_kernel(
    device const float* inA [[buffer(0)]],
    device const uchar* inB_bytes [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& batchM [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint totalGroups [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint simdGroupsPerTG = max(1u, tgSize / 32);
    mg_dense_gemv_batched<mg_dense_w_f32>(inA, inB_bytes, out, (int)batchM, (int)inDim, (int)outDim,
        groupIdx, simdGroupId, simdLaneId, totalGroups, simdGroupsPerTG);
}

// Small-M batched BF16-weight GEMV (eager launch); see mg_dense_gemv_batched.
// inA: [batchM, inDim] f32 read; inB_bytes: weight bytes [outDim, inDim]; out: [batchM, outDim] f32 write; batchM: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape
// Launch: 1D, about core-count threadgroups of 256 threads (8 simdgroups).
kernel void gemv_batched_bf16_kernel(
    device const float* inA [[buffer(0)]],
    device const uchar* inB_bytes [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& batchM [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint totalGroups [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint simdGroupsPerTG = max(1u, tgSize / 32);
    mg_dense_gemv_batched<mg_dense_w_bf16>(inA, inB_bytes, out, (int)batchM, (int)inDim, (int)outDim,
        groupIdx, simdGroupId, simdLaneId, totalGroups, simdGroupsPerTG);
}

// Small-M batched FP16-weight GEMV (eager launch); see mg_dense_gemv_batched.
// inA: [batchM, inDim] f32 read; inB_bytes: weight bytes [outDim, inDim]; out: [batchM, outDim] f32 write; batchM: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape
// Launch: 1D, about core-count threadgroups of 256 threads (8 simdgroups).
kernel void gemv_batched_f16_kernel(
    device const float* inA [[buffer(0)]],
    device const uchar* inB_bytes [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& batchM [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint totalGroups [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint simdGroupsPerTG = max(1u, tgSize / 32);
    mg_dense_gemv_batched<mg_dense_w_f16>(inA, inB_bytes, out, (int)batchM, (int)inDim, (int)outDim,
        groupIdx, simdGroupId, simdLaneId, totalGroups, simdGroupsPerTG);
}


// Small-M batched Q8_0 GEMV; weight row streamed once and fanned out to all M columns.
// inMat: [M, inDim] f32 read; matrixW: weight bytes [outDim, inDim]; outMat: [M, outDim] f32 write; M: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: any grid; simdgroups stride the output rows.
inline void mg_q8_0_gemv_batched(
    device const float* inMat,
    device const uchar* matrixW,
    device float*       outMat,
    int M, int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId,
    uint totalGroups, uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    if (M < 1) M = 1;
    if (M > MG_GEMV_BATCH_MAXM) M = MG_GEMV_BATCH_MAXM;
    uint gSg = groupIdx * simdGroupsPerTG + simdGroupId;
    uint nSg = totalGroups * simdGroupsPerTG;
    if (nSg == 0u) nSg = 1u;
    int numBlocks = (inDim + 31) / 32;
    size_t rowStride = (size_t)numBlocks * 34;

    for (uint n = gSg; n < (uint)outDim; n += nSg) {
        device const uchar* wr = matrixW + (size_t)n * rowStride;
        float acc[MG_GEMV_BATCH_MAXM];
        for (int m = 0; m < M; m++) acc[m] = 0.0f;
        for (int blk = (int)simdLaneId; blk < numBlocks; blk += 32) {
            device const uchar* bp = wr + (size_t)blk * 34;
            float scale = (float)(*((device const half*)bp));
            int base = blk * 32;
            int lim = min(32, inDim - base);
            for (int i = 0; i < lim; i++) {
                float wv = (float)((int8_t)bp[2 + i]) * scale;
                int k = base + i;
                for (int m = 0; m < M; m++) acc[m] += wv * inMat[(size_t)m * (size_t)inDim + k];
            }
        }
        for (int m = 0; m < M; m++) {
            float s = simd_sum(acc[m]);
            if (simdLaneId == 0u) outMat[(size_t)m * (size_t)outDim + n] = s;
        }
    }
}

// Q8_0 GEMV, llama.cpp shape: NR rows per simdgroup, each lane owning an 8-value slice of a block.
// inA: [inDim] f32 read; w: Q8_0 rows [outDim, inDim]; out: [outDim] f32 write; inDim, outDim: matrix shape; firstRow: first of the NR rows; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
template <int NR>
inline void mg_q8_0_gemv_llamashape_nd(device const float* inA, device const uchar* w,
                                       device float* out, int inDim, int outDim,
                                       int firstRow, uint simdLaneId) {
    int nb = (inDim + 31) / 32;
    size_t rowStride = (size_t)nb * 34;

    int ix = (int)simdLaneId >> 2;        // 0..7: which block within a group of 8
    int il = (int)simdLaneId & 3;         // 0..3: which 8-value slice of that block

    device const float* yb = inA + ix * 32 + 8 * il;

    float yl[8];
    float sumf[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) sumf[r] = 0.0f;

    for (int ib = ix; ib < nb; ib += 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) yl[i] = yb[i];

#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int row = firstRow + r;
            if (row < outDim) {
                device const uchar* blk = w + (size_t)row * rowStride + (size_t)ib * 34;
                float d = (float)(*((device const half*)blk));
                device const char4* qs = (device const char4*)(blk + 2 + 8 * il);
                char4 a = qs[0], b = qs[1];
                float sumq = (float)a.x * yl[0] + (float)a.y * yl[1]
                           + (float)a.z * yl[2] + (float)a.w * yl[3]
                           + (float)b.x * yl[4] + (float)b.y * yl[5]
                           + (float)b.z * yl[6] + (float)b.w * yl[7];
                sumf[r] += sumq * d;
            }
        }
        yb += 8 * 32;
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        float tot = simd_sum(sumf[r]);
        int row = firstRow + r;
        if (simdLaneId == 0 && row < outDim) out[row] = tot;
    }
}

// q8_0_gemv_llamashape_kernel — grid = ceil(outDim/8), threadgroup = 64.

// Round 3: q8_0_gemv_kernel and mg_q8_0_gemv were superseded the same way --
// 13.3 -> 189.0 GB/s.




// Small-M batched Q4_0 GEMV; weight row streamed once and fanned out to all M columns.
// inMat: [M, inDim] f32 read; matrixW: weight bytes [outDim, inDim]; outMat: [M, outDim] f32 write; M: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: any grid; simdgroups stride the output rows.
inline void mg_q4_0_gemv_batched(
    device const float* inMat,
    device const uchar* matrixW,
    device float*       outMat,
    int M, int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId,
    uint totalGroups, uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    if (M < 1) M = 1;
    if (M > MG_GEMV_BATCH_MAXM) M = MG_GEMV_BATCH_MAXM;
    uint gSg = groupIdx * simdGroupsPerTG + simdGroupId;
    uint nSg = totalGroups * simdGroupsPerTG;
    if (nSg == 0u) nSg = 1u;
    int numBlocks = (inDim + 31) / 32;
    size_t rowStride = (size_t)numBlocks * 18;

    for (uint n = gSg; n < (uint)outDim; n += nSg) {
        device const uchar* wr = matrixW + (size_t)n * rowStride;
        float acc[MG_GEMV_BATCH_MAXM];
        for (int m = 0; m < M; m++) acc[m] = 0.0f;
        for (int blk = (int)simdLaneId; blk < numBlocks; blk += 32) {
            device const uchar* bp = wr + (size_t)blk * 18;
            float scale = (float)(*((device const half*)bp));
            int base = blk * 32;
            for (int i = 0; i < 16; i++) {
                uchar qb = bp[2 + i];
                float w0 = ((float)((int)(qb & 0x0F) - 8)) * scale;
                float w1 = ((float)((int)(qb >> 4) - 8)) * scale;
                int k0 = base + i;
                int k1 = base + 16 + i;
                if (k0 < inDim) for (int m = 0; m < M; m++) acc[m] += w0 * inMat[(size_t)m * (size_t)inDim + k0];
                if (k1 < inDim) for (int m = 0; m < M; m++) acc[m] += w1 * inMat[(size_t)m * (size_t)inDim + k1];
            }
        }
        for (int m = 0; m < M; m++) {
            float s = simd_sum(acc[m]);
            if (simdLaneId == 0u) outMat[(size_t)m * (size_t)outDim + n] = s;
        }
    }
}

// Dot of one 32-weight Q4_0 block against 16 pre-scaled activations (deferred shift; the -8 offset is applied once through sumy).
// blk: 18 B block (half d, 16 packed bytes); sumy: sum of the lane's activations; yl: [16] pre-scaled activations; il: 0 or 8, which half of the block the lane owns.
// Per-thread helper, no launch geometry.
inline float mg_q4_0_dot_deferred(device const uchar* blk, float sumy,
                                  thread float* yl, int il) {
    float d = (float)(*((device const half*)blk));
    // +2 skips the half scale; +il lands on this lane's 8-byte half.
    device const uint16_t* qs = (device const uint16_t*)(blk + 2 + il);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        uint16_t q = qs[i >> 1];
        // No shifts: the mask leaves each nibble scaled by 1, 256, 16 or 4096,
        // and yl was divided by exactly those when it was loaded.
        acc0 += yl[i + 0] * (float)(q & 0x000F);
        acc1 += yl[i + 1] * (float)(q & 0x0F00);
        acc2 += yl[i + 8] * (float)(q & 0x00F0);
        acc3 += yl[i + 9] * (float)(q & 0xF000);
    }
    return d * (sumy * -8.0f + acc0 + acc1 + acc2 + acc3);
}

// Q4_0 GEMV, llama.cpp shape with deferred-shift dequant: NR rows per simdgroup, lane pairs splitting a block.
// inA: [inDim] f32 read; w: Q4_0 rows [outDim, inDim]; out: [outDim] f32 write; inDim, outDim: matrix shape; firstRow: first of the NR rows; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
template <int NR>
inline void mg_q4_0_gemv_deferred_nd(device const float* inA, device const uchar* w,
                                     device float* out, int inDim, int outDim,
                                     int firstRow, uint simdLaneId) {
    int nb = (inDim + 31) / 32;
    size_t rowStride = (size_t)nb * 18;

    int ix = (int)simdLaneId >> 1;          // 0..15: which block within a group of 16
    int il = 8 * ((int)simdLaneId & 1);     // 0 or 8: which half of that block

    device const float* yb = inA + ix * 32 + il;

    float yl[16];
    float sumf[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) sumf[r] = 0.0f;

    for (int ib = ix; ib < nb; ib += 16) {
        float sumy = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i += 2) {
            float a = yb[i + 0], b = yb[i + 1];
            float c = yb[i + 16], e = yb[i + 17];
            sumy += a + b + c + e;
            yl[i + 0] = a;
            yl[i + 1] = b / 256.0f;
            yl[i + 8] = c / 16.0f;
            yl[i + 9] = e / 4096.0f;
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            int row = firstRow + r;
            if (row < outDim) {
                sumf[r] += mg_q4_0_dot_deferred(w + (size_t)row * rowStride + (size_t)ib * 18,
                                                sumy, yl, il);
            }
        }
        yb += 16 * 32;
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        float tot = simd_sum(sumf[r]);
        int row = firstRow + r;
        if (simdLaneId == 0 && row < outDim) out[row] = tot;
    }
}




// Small-M batched Q5_K GEMV (176 B super-blocks: d, dmin, 12 B scales, 32 B qh, 128 B qs); each lane owns a 32-wide stripe, value = (low4 | qh bit << 4) * sc - m.
// inMat: [M, inDim] f32 read; matrixW: weight bytes [outDim, inDim]; outMat: [M, outDim] f32 write; M: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, simdLaneId: simdgroup and lane; totalGroups: threadgroup count; simdGroupsPerTG: simdgroups per threadgroup
// Launch: any grid; simdgroups stride the output rows.
inline void mg_q5k_gemv_batched(
    device const float* inMat,
    device const uchar* matrixW,
    device float*       outMat,
    int M, int inDim, int outDim,
    uint groupIdx, uint simdGroupId, uint simdLaneId,
    uint totalGroups, uint simdGroupsPerTG
) {
    if (totalGroups == 0) totalGroups = 1;
    if (simdGroupsPerTG == 0) simdGroupsPerTG = 1;
    if (M < 1) M = 1;
    if (M > MG_GEMV_BATCH_MAXM) M = MG_GEMV_BATCH_MAXM;
    uint gSg = groupIdx * simdGroupsPerTG + simdGroupId;
    uint nSg = totalGroups * simdGroupsPerTG;
    if (nSg == 0u) nSg = 1u;
    int numSB = (inDim + 255) / 256;
    size_t rowStride = (size_t)numSB * 176;

    for (uint n = gSg; n < (uint)outDim; n += nSg) {
        device const uchar* rowPtr = matrixW + (size_t)n * rowStride;
        float acc[MG_GEMV_BATCH_MAXM];
        for (int m = 0; m < M; m++) acc[m] = 0.0f;

        for (int sb = 0; sb < numSB; sb++) {
            device const uchar* sbPtr = rowPtr + sb * 176;
            float d    = mg_half_to_float((ushort)sbPtr[0] | ((ushort)sbPtr[1] << 8));
            float dmin = mg_half_to_float((ushort)sbPtr[2] | ((ushort)sbPtr[3] << 8));
            device const uchar* scales = sbPtr + 4;
            device const uchar* qh     = sbPtr + 16;
            device const uchar* qs     = sbPtr + 48;

            float sc[8], mm[8];
            if (simdLaneId < 4) {
                int j = (int)simdLaneId;
                sc[j]   = d    * (float)(scales[j] & 0x3F);
                mm[j]   = dmin * (float)(scales[j + 4] & 0x3F);
                sc[j+4] = d    * (float)((scales[j + 8] & 0x0F) | ((scales[j] >> 2) & 0x30));
                mm[j+4] = dmin * (float)((scales[j + 8] >> 4)   | ((scales[j + 4] >> 2) & 0x30));
            }
            for (int k = 0; k < 4; k++) {
                sc[k]   = simd_broadcast(sc[k], k);   mm[k]   = simd_broadcast(mm[k], k);
                sc[k+4] = simd_broadcast(sc[k+4], k); mm[k+4] = simd_broadcast(mm[k+4], k);
            }

            int sbBase = sb * 256;
            uchar b0 = qs[simdLaneId], b1 = qs[32 + simdLaneId];
            uchar b2 = qs[64 + simdLaneId], b3 = qs[96 + simdLaneId];
            uchar h = qh[simdLaneId];
            int q[8];
            q[0] = (int)(b0 & 0x0F) | (((int)((h >> 0) & 1)) << 4);
            q[1] = (int)(b0 >> 4)   | (((int)((h >> 1) & 1)) << 4);
            q[2] = (int)(b1 & 0x0F) | (((int)((h >> 2) & 1)) << 4);
            q[3] = (int)(b1 >> 4)   | (((int)((h >> 3) & 1)) << 4);
            q[4] = (int)(b2 & 0x0F) | (((int)((h >> 4) & 1)) << 4);
            q[5] = (int)(b2 >> 4)   | (((int)((h >> 5) & 1)) << 4);
            q[6] = (int)(b3 & 0x0F) | (((int)((h >> 6) & 1)) << 4);
            q[7] = (int)(b3 >> 4)   | (((int)((h >> 7) & 1)) << 4);

            float wv[8];
            for (int t = 0; t < 8; t++) wv[t] = (float)q[t] * sc[t] - mm[t];

            for (int m = 0; m < M; m++) {
                device const float* inv = inMat + (size_t)m * (size_t)inDim;
                float s = 0.0f;
                for (int t = 0; t < 8; t++) {
                    int p = sbBase + t * 32 + (int)simdLaneId;
                    if (p < inDim) s += wv[t] * inv[p];
                }
                acc[m] += s;
            }
        }
        for (int m = 0; m < M; m++) {
            float s = simd_sum(acc[m]);
            if (simdLaneId == 0u) outMat[(size_t)m * (size_t)outDim + n] = s;
        }
    }
}

// Q4_0 GEMV trait: block = half d | 16 nibble bytes (element j = low nibble of byte j, j+16 = high nibble), 18 B per 32 elements, 2 lanes per block; deferred-shift dequant.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; Stage/stage(xb, il, s): staged activations of one block; Frag/frag(blk, il): a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q4_0 {
    constant static constexpr int ELEMS = 32;
    constant static constexpr int BYTES = 18;
    constant static constexpr int LANES = 2;
    struct Stage { float yl[16]; float sumy; };
    static void stage(device const float* xb, uint il, thread Stage& s) {
        device const float* yb = xb + 8u * il;
        s.sumy = 0.0f;
#pragma unroll
        for (uint i = 0; i < 8u; i += 2u) {
            float a = yb[i + 0u], b = yb[i + 1u];
            float c = yb[i + 16u], e = yb[i + 17u];
            s.sumy += a + b + c + e;
            s.yl[i + 0u] = a;
            s.yl[i + 1u] = b / 256.0f;
            s.yl[i + 8u] = c / 16.0f;
            s.yl[i + 9u] = e / 4096.0f;
        }
    }
    // Frag is one weight block decoded for this lane, held so a batched GEMV can
    // reuse it across every activation column instead of re-reading the weights
    // once per column. See mg_gemv_batched_unified.
    // The block stride is 18 bytes, so blk+2 is only 2-byte aligned and a uint2
    // (or even uint) load of the quants is misaligned — it returns wrong data
    // on Apple GPUs rather than faulting. Read them as four uint16 exactly as
    // the scalar path does; the compiler still coalesces them.
    struct Frag { float d; ushort q[4]; };
    static Frag frag(device const uchar* blk, uint il) {
        Frag f;
        f.d = (float)(*((device const half*)blk));
        device const uint16_t* qs = (device const uint16_t*)(blk + 2 + 8u * il);
        f.q[0] = qs[0];
        f.q[1] = qs[1];
        f.q[2] = qs[2];
        f.q[3] = qs[3];
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint q = (uint)f.q[i];
            a0 += s.yl[2 * i + 0] * (float)(q & 0x000Fu);
            a1 += s.yl[2 * i + 1] * (float)(q & 0x0F00u);
            a2 += s.yl[2 * i + 8] * (float)(q & 0x00F0u);
            a3 += s.yl[2 * i + 9] * (float)(q & 0xF000u);
        }
        return f.d * (s.sumy * -8.0f + a0 + a1 + a2 + a3);
    }
    static float blockdot(device const uchar* blk, thread Stage& s, uint il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// Q4_1 GEMV trait: block = half d, half m | 16 nibble bytes, w = d*q + m, 20 B per 32 elements, 2 lanes per block; the 20 B stride keeps blocks 4-byte aligned. Same lane mapping as Q4_0.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; Stage/stage(xb, il, s): staged activations of one block; Frag/frag(blk, il): a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q4_1 {
    constant static constexpr int ELEMS = 32;
    constant static constexpr int BYTES = 20;
    constant static constexpr int LANES = 2;
    struct Stage { float yl[16]; float sumy; };
    static void stage(device const float* xb, uint il, thread Stage& s) {
        device const float* yb = xb + 8u * il;
        s.sumy = 0.0f;
#pragma unroll
        for (uint i = 0; i < 8u; i += 2u) {
            float a = yb[i + 0u], b = yb[i + 1u];
            float c = yb[i + 16u], e = yb[i + 17u];
            s.sumy += a + b + c + e;
            s.yl[i + 0u] = a;
            s.yl[i + 1u] = b / 256.0f;
            s.yl[i + 8u] = c / 16.0f;
            s.yl[i + 9u] = e / 4096.0f;
        }
    }
    struct Frag { float d; float m; uint q[2]; };
    static Frag frag(device const uchar* blk, uint il) {
        Frag f;
        uint dm = *((device const uint*)blk);
        f.d = mg_half_to_float((ushort)(dm & 0xFFFFu));
        f.m = mg_half_to_float((ushort)(dm >> 16));
        device const uint* qs = (device const uint*)(blk + 4 + 8u * il);
        f.q[0] = qs[0];
        f.q[1] = qs[1];
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint q = (f.q[i >> 1] >> (16u * (uint)(i & 1))) & 0xFFFFu;
            a0 += s.yl[2 * i + 0] * (float)(q & 0x000Fu);
            a1 += s.yl[2 * i + 1] * (float)(q & 0x0F00u);
            a2 += s.yl[2 * i + 8] * (float)(q & 0x00F0u);
            a3 += s.yl[2 * i + 9] * (float)(q & 0xF000u);
        }
        return f.d * (a0 + a1 + a2 + a3) + f.m * s.sumy;
    }
    static float blockdot(device const uchar* blk, thread Stage& s, uint il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// Q8_0 GEMV trait: block = half d | 32 int8, 34 B per 32 elements, 4 lanes per block.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; Stage/stage(xb, il, s): staged activations of one block; Frag/frag(blk, il): a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q8_0 {
    constant static constexpr int ELEMS = 32;
    constant static constexpr int BYTES = 34;
    constant static constexpr int LANES = 4;
    struct Stage { float yl[8]; };
    static void stage(device const float* xb, uint il, thread Stage& s) {
        device const float* yb = xb + 8u * il;
#pragma unroll
        for (uint i = 0; i < 8u; ++i) s.yl[i] = yb[i];
    }
    struct Frag { float d; char4 a, b; };
    static Frag frag(device const uchar* blk, uint il) {
        Frag f;
        f.d = (float)(*((device const half*)blk));
        device const char4* qs = (device const char4*)(blk + 2 + 8 * il);
        f.a = qs[0];
        f.b = qs[1];
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        float q = (float)f.a.x * s.yl[0] + (float)f.a.y * s.yl[1]
                + (float)f.a.z * s.yl[2] + (float)f.a.w * s.yl[3]
                + (float)f.b.x * s.yl[4] + (float)f.b.y * s.yl[5]
                + (float)f.b.z * s.yl[6] + (float)f.b.w * s.yl[7];
        return q * f.d;
    }
    static float blockdot(device const uchar* blk, thread Stage& s, uint il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// PQ2_0 (Prism ternary g128, ggml type 142) GEMV trait: block = half d | 32 B of 2-bit codes, weight j = (((qs[j/4] >> ((j%4)*2)) & 3) - 1) * d, 34 B per 128 elements, 16 lanes per block with 8 weights each.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; Stage/stage(xb, il, s): staged activations of one block; Frag/frag(blk, il): a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_pq2_0 {
    constant static constexpr int ELEMS = 128;
    constant static constexpr int BYTES = 34;
    constant static constexpr int LANES = 16;
    struct Stage { float yl[8]; float sumy; };
    static void stage(device const float* xb, uint il, thread Stage& s) {
        device const float* yb = xb + 8u * il;
#pragma unroll
        for (uint i = 0; i < 8u; ++i) s.yl[i] = yb[i];
        s.sumy = (s.yl[0] + s.yl[1]) + (s.yl[2] + s.yl[3]) + ((s.yl[4] + s.yl[5]) + (s.yl[6] + s.yl[7]));
    }
    struct Frag { float d; ushort q; };
    static Frag frag(device const uchar* blk, uint il) {
        Frag f;
        f.d = (float)(*((device const half*)blk));
        f.q = ((device const uint16_t*)(blk + 2))[il];
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f;
        uint q = (uint)f.q;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            a0 += (float)((q >> (2 * j)) & 3u) * s.yl[j];
            a1 += (float)((q >> (2 * j + 2)) & 3u) * s.yl[j + 1];
        }
        return f.d * (a0 + a1 - s.sumy);
    }
    static float blockdot(device const uchar* blk, thread Stage& s, uint il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// Activations staged for one Q4_K/Q5_K lane: yl and yh hold the 32 values of the four sub-block groups, sumy their four partial sums.
struct mg_kq_stage {
    float yl[16];
    float yh[16];
    float4 sumy;
};

// Loads four consecutive floats as one float4 (device: vectorised cast; threadgroup overload: scalar reads, since Metal cannot cast across address spaces).
// p: pointer to the first float.
// Per-thread helper, no launch geometry.
inline float4 mg_load4(device const float* p) { return *(device const float4*)p; }
// Threadgroup overload of mg_load4; four scalar reads.
// p: pointer to the first float.
// Per-thread helper, no launch geometry.
inline float4 mg_load4(threadgroup const float* p) { return float4(p[0], p[1], p[2], p[3]); }

// Stages a Q4_K/Q5_K lane's 32 activations (groups at offsets 0, 32, 128, 160 of its 8-wide slot) and their partial sums.
// xb: [256] activations of the block (device or threadgroup pointer); it: lane 0..7 within the block; s: staged output.
// Per-thread helper, no launch geometry.
template <typename YPtr>
inline void mg_kq_stage_fill(YPtr xb, uint it, thread mg_kq_stage& s) {
    uint iq = it >> 2, ir = it & 3;
    YPtr y4 = xb + (iq << 6) + (ir << 3);
    // 64*iq + 8*ir is a multiple of 8 floats, so every group below is 32-byte
    // aligned and can be read as two float4 instead of eight scalars (on the
    // device path — see mg_load4). The group sums the min-correction needs
    // then come from dot(v, 1) rather than a chain of scalar adds — the sums
    // are ~8% of this kernel's time (measured by building it once with the
    // sums removed), and this recovers part of that without needing them
    // precomputed by the producing kernel, which would mean two variants of
    // the GEMV instead of one.
    const float4 ones = float4(1.0f);
    float4 a0 = mg_load4(y4);
    float4 a1 = mg_load4(y4 + 4u);
    float4 b0 = mg_load4(y4 + 32u);
    float4 b1 = mg_load4(y4 + 36u);
    float4 c0 = mg_load4(y4 + 128u);
    float4 c1 = mg_load4(y4 + 132u);
    float4 e0 = mg_load4(y4 + 160u);
    float4 e1 = mg_load4(y4 + 164u);
    // Written out per group on purpose: routing the stores through a pointer
    // chosen at runtime (thread float* dst = ...) makes every yl/yh index
    // opaque to the compiler and spills both arrays to scratch memory — that
    // cost 47% of this kernel's throughput when tried.
    s.yl[0] = a0.x; s.yl[1] = a0.y; s.yl[2] = a0.z; s.yl[3] = a0.w;
    s.yl[4] = a1.x; s.yl[5] = a1.y; s.yl[6] = a1.z; s.yl[7] = a1.w;
    s.yl[8] = b0.x; s.yl[9] = b0.y; s.yl[10] = b0.z; s.yl[11] = b0.w;
    s.yl[12] = b1.x; s.yl[13] = b1.y; s.yl[14] = b1.z; s.yl[15] = b1.w;
    s.yh[0] = c0.x; s.yh[1] = c0.y; s.yh[2] = c0.z; s.yh[3] = c0.w;
    s.yh[4] = c1.x; s.yh[5] = c1.y; s.yh[6] = c1.z; s.yh[7] = c1.w;
    s.yh[8] = e0.x; s.yh[9] = e0.y; s.yh[10] = e0.z; s.yh[11] = e0.w;
    s.yh[12] = e1.x; s.yh[13] = e1.y; s.yh[14] = e1.z; s.yh[15] = e1.w;
    s.sumy = float4(dot(a0, ones) + dot(a1, ones),
                    dot(b0, ones) + dot(b1, ones),
                    dot(c0, ones) + dot(c1, ones),
                    dot(e0, ones) + dot(e1, ones));
}

// Q4_K GEMV trait: block = half d, dmin | 12 B 6-bit scales/mins | 128 B nibbles, 144 B per 256 elements, 8 lanes per block; core is mg_q4k_deferred_fma.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; Stage/stage(xb, il, s): staged activations of one block; Frag/frag(blk, il): a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q4_K {
    constant static constexpr int ELEMS = 256;
    constant static constexpr int BYTES = 144;
    constant static constexpr int LANES = 8;
    typedef mg_kq_stage Stage;
    template <typename YPtr>
    static void stage(YPtr xb, uint it, thread Stage& s) {
        mg_kq_stage_fill(xb, it, s);
    }
    struct Frag { mg_q4k_sc sc; uint2 q1, q2; };
    static Frag frag(device const uchar* sb, uint it) {
        Frag f;
        device const half* dh = (device const half*)sb;
        uint iq = it >> 2, ir = it & 3;
        f.sc = mg_q4k_lane_scales(sb + 4, (float)dh[0], (float)dh[1], iq);
        device const uchar* q = sb + 16 + (iq << 5) + (ir << 3);
        f.q1 = *(device const uint2*)q;
        f.q2 = *(device const uint2*)(q + 64);
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        return mg_q4k_deferred_fma(f.sc, f.q1, f.q2, s.yl, s.yh, s.sumy);
    }
    static float blockdot(device const uchar* sb, thread Stage& s, uint it) {
        Frag f = frag(sb, it);
        return apply(f, s);
    }
};

// Q5_K GEMV trait: Q4_K geometry (176 B per 256 elements, 12 B scales, 128 B nibbles) plus a 5th bit per value in qh[32].
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; Stage/stage(xb, il, s): staged activations of one block; Frag/frag(blk, il): a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q5_K {
    constant static constexpr int ELEMS = 256;
    constant static constexpr int BYTES = 176;
    constant static constexpr int LANES = 8;
    typedef mg_kq_stage Stage;
    template <typename YPtr>
    static void stage(YPtr xb, uint it, thread Stage& s) {
        mg_kq_stage_fill(xb, it, s);
    }
    // The 5th-bit selectors are held as MASKS (1 << bit) rather than shift
    // counts, so apply() can mask the bit in place instead of shifting it down
    // to bit 0 — the same deferred-shift trick the 4-bit half already uses.
    // hp carries the single per-block correction that undoes the leftover 2^bit
    // scaling; see apply().
    struct Frag { mg_q4k_sc sc; uint2 pa, pb, ph; uint mA, mB, mC, mD; float hp; };
    static Frag frag(device const uchar* sb, uint it) {
        Frag f;
        device const half* dh = (device const half*)sb;
        uint iq = it >> 2, ir = it & 3;
        f.sc = mg_q4k_lane_scales(sb + 4, (float)dh[0], (float)dh[1], iq);
        f.ph = *(device const uint2*)(sb + 16 + (ir << 3));
        f.pa = *(device const uint2*)(sb + 48 + (iq << 5) + (ir << 3));
        f.pb = *(device const uint2*)(sb + 48 + ((2u + iq) << 5) + (ir << 3));
        // Bits (bA,bB,bC,bD) = (2iq, 2iq+1, 2iq+4, 2iq+5), so all four masks
        // are shifts of the first and iq is only ever 0 or 1 (it < LANES = 8).
        f.mA = 1u << (iq << 1);
        f.mB = f.mA << 1;
        f.mC = f.mA << 4;
        f.mD = f.mA << 5;
        // 2^-bA, exact for iq in {0,1}: the deferred correction below is
        // 16/2^bit per group, and 16/2^bA = 16*hp, 16/2^bB = 8*hp,
        // 16/2^bC = 1*hp, 16/2^bD = 0.5*hp.
        f.hp = (iq == 0u) ? 1.0f : 0.25f;
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        uint wa[2] = { f.pa.x, f.pa.y };
        uint wb[2] = { f.pb.x, f.pb.y };
        uint wh[2] = { f.ph.x, f.ph.y };
        float nA = 0.0f, nB = 0.0f, nC = 0.0f, nD = 0.0f;   // 4-bit part
        float hA = 0.0f, hB = 0.0f, hC = 0.0f, hD = 0.0f;   // 5th-bit part
#pragma unroll
        for (uint k = 0; k < 2u; ++k) {
            uint a = wa[k], b = wb[k], h = wh[k];
#pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                uint i  = (k << 2) + j;
                uint sh = j << 3;
                // No & 0xFF on any of the three: every mask applied below is
                // itself within the low byte, so it discards the high bits the
                // byte-select would have. That is one AND per stream per
                // element, 24 per block, for free.
                uint ab = a >> sh;
                uint bb = b >> sh;
                uint hb = h >> sh;
                float y0 = s.yl[i], y1 = s.yl[i + 8u];
                float y2 = s.yh[i], y3 = s.yh[i + 8u];
                // NO shift on the high nibbles: 0xF0 leaves them x16, undone once below.
                nA += y0 * (float)(ab & 0x0Fu);
                nB += y1 * (float)(ab & 0xF0u);
                nC += y2 * (float)(bb & 0x0Fu);
                nD += y3 * (float)(bb & 0xF0u);
                // NO shift on the 5th bit either: masking it in place leaves it
                // scaled by its own bit weight (2^bA..2^bD), which is uniform
                // across the block and so is undone once, below, exactly as the
                // 4-bit half's x16 is. Saves 4 shifts per element, 32 per block.
                hA += y0 * (float)(hb & f.mA);
                hB += y1 * (float)(hb & f.mB);
                hC += y2 * (float)(hb & f.mC);
                hD += y3 * (float)(hb & f.mD);
            }
        }
        const float inv16 = 1.0f / 16.0f;
        // hA..hD are each still scaled by their bit weight; f.hp folds the
        // 16/2^bit correction into one multiply per group (see frag()).
        float r = (nA + hA * (16.0f * f.hp)) * f.sc.scA
                + (nB * inv16 + hB * (8.0f * f.hp)) * f.sc.scB
                + (nC + hC * f.hp) * f.sc.scC
                + (nD * inv16 + hD * (0.5f * f.hp)) * f.sc.scD;
        return r - (s.sumy.x * f.sc.mA + s.sumy.y * f.sc.mB
                  + s.sumy.z * f.sc.mC + s.sumy.w * f.sc.mD);
    }
    static float blockdot(device const uchar* sb, thread Stage& s, uint it) {
        Frag f = frag(sb, it);
        return apply(f, s);
    }
};

// Q6_K GEMV trait: block = 128 B ql | 64 B qh | 16 int8 scales | half d, 210 B per 256 elements in 16 sub-blocks, 6 bits per value, no min; 8 lanes per block, each owning four consecutive values in both halves.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; Stage/stage(xb, il, s): staged activations of one block; Frag/frag(blk, il): a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q6_K {
    constant static constexpr int ELEMS = 256;
    constant static constexpr int BYTES = 210;
    constant static constexpr int LANES = 8;
    struct Stage { float4 yv[8]; float sy[8]; };
    // Already scalar reads (p[0..3], not a vectorized pointer cast), so this
    // was already safe for any address space before the YPtr template was
    // added — no logic change, just a signature that accepts more than device.
    template <typename YPtr>
    static void stage(YPtr xb, uint il, thread Stage& s) {
        uint base = il << 2;
#pragma unroll
        for (uint hb = 0; hb < 2u; ++hb) {
#pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                YPtr p = xb + (hb << 7) + (t << 5) + base;
                float4 v = float4(p[0], p[1], p[2], p[3]);
                uint g = (hb << 2) + t;
                s.yv[g] = v;
                s.sy[g] = v.x + v.y + v.z + v.w;
            }
        }
    }
    // Frag holds BOTH halves of the super-block: the 4 low-nibble bytes, the 4
    // paired bytes and the 4 high-bit bytes this lane owns in each, plus the
    // four scales (with d already folded in). That is ~33 registers, which is
    // why the batched instantiation uses NR=1 — two of these plus a staged
    // activation would not fit.
    struct Frag {
        uint4 A[2], B[2], H[2];
        float sc[2][4];
    };
    static Frag frag(device const uchar* sb, uint il) {
        Frag f;
        device const uchar* ql = sb;
        device const uchar* qh = sb + 128;
        device const int8_t* sc = (device const int8_t*)(sb + 192);
        float d = (float)(*(device const half*)(sb + 208));
        uint base = il << 2;
#pragma unroll
        for (uint hb = 0; hb < 2u; ++hb) {
            uint qlo = hb << 6;
            uint qho = hb << 5;
            uint is = (hb << 3) + (il >> 2);
            // Scalar reads: the 210-byte block stride leaves ql/qh only
            // byte-aligned, so a uchar4 load here is unsafe.
            f.A[hb] = uint4(ql[qlo + base + 0], ql[qlo + base + 1],
                            ql[qlo + base + 2], ql[qlo + base + 3]);
            f.B[hb] = uint4(ql[qlo + 32u + base + 0], ql[qlo + 32u + base + 1],
                            ql[qlo + 32u + base + 2], ql[qlo + 32u + base + 3]);
            f.H[hb] = uint4(qh[qho + base + 0], qh[qho + base + 1],
                            qh[qho + base + 2], qh[qho + base + 3]);
            f.sc[hb][0] = d * (float)sc[is + 0];
            f.sc[hb][1] = d * (float)sc[is + 2];
            f.sc[hb][2] = d * (float)sc[is + 4];
            f.sc[hb][3] = d * (float)sc[is + 6];
        }
        return f;
    }
    static float apply(thread const Frag& f, thread const Stage& s) {
        float acc = 0.0f;
#pragma unroll
        for (uint hb = 0; hb < 2u; ++hb) {
            uint4 A = f.A[hb], B = f.B[hb], H = f.H[hb];
            // The 6-bit value (low nibble | two high bits << 4) is assembled in integers and converted once, so a
            // group is one dot instead of a nibble dot plus a high-bit dot; the -32 folds into the group sum.
            float4 q0 = float4((A & 0x0Fu) | ((H << 4u) & 0x30u));
            float4 q1 = float4((B & 0x0Fu) | ((H << 2u) & 0x30u));
            float4 q2 = float4((A >> 4u)   | (H & 0x30u));
            float4 q3 = float4((B >> 4u)   | ((H >> 2u) & 0x30u));
            uint g0 = hb << 2;
            acc += f.sc[hb][0] * (dot(s.yv[g0 + 0u], q0) - 32.0f * s.sy[g0 + 0u]);
            acc += f.sc[hb][1] * (dot(s.yv[g0 + 1u], q1) - 32.0f * s.sy[g0 + 1u]);
            acc += f.sc[hb][2] * (dot(s.yv[g0 + 2u], q2) - 32.0f * s.sy[g0 + 2u]);
            acc += f.sc[hb][3] * (dot(s.yv[g0 + 3u], q3) - 32.0f * s.sy[g0 + 3u]);
        }
        return acc;
    }
    static float blockdot(device const uchar* sb, thread Stage& s, uint il) {
        Frag f = frag(sb, il);
        return apply(f, s);
    }
};

// One output row of the unified GEMV (stage once per block, blockdot, simd_sum), templated on activation pointer space so the LM-head sampler can read device or threadgroup activations.
// x: [inDim] activations (device or threadgroup pointer); row: weight row bytes; inDim: row length; lane: lane 0..31.
// Per-simdgroup helper (all 32 lanes call it); every lane receives the total.
template <typename Q, typename YPtr>
inline float mg_gemv_row_dot(YPtr x, device const uchar* row, int inDim, uint lane) {
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const uint ix = lane / (uint)Q::LANES;
    const uint il = lane % (uint)Q::LANES;
    const int step = 32 / Q::LANES;
    float acc = 0.0f;
    for (int ib = (int)ix; ib < nb; ib += step) {
        typename Q::Stage st;
        Q::stage(x + (size_t)ib * (size_t)Q::ELEMS, il, st);
        acc += Q::blockdot(row + (size_t)ib * (size_t)Q::BYTES, st, il);
    }
    return simd_sum(acc);
}

// Q4_K row dot against a device activation vector; wrapper of mg_gemv_row_dot.
// rowPtr: weight row bytes; inVec: [inDim] f32 device read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_q4k_row_dot(device const uchar* rowPtr, device const float* inVec, int inDim, uint simdLaneId) {
    return mg_gemv_row_dot<mg_gemv_q4_K>(inVec, rowPtr, inDim, simdLaneId);
}
// Q4_K row dot against a threadgroup activation vector; wrapper of mg_gemv_row_dot.
// rowPtr: weight row bytes; inVec: [inDim] f32 threadgroup read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_q4k_row_dot(device const uchar* rowPtr, threadgroup float* inVec, int inDim, uint simdLaneId) {
    return mg_gemv_row_dot<mg_gemv_q4_K>(inVec, rowPtr, inDim, simdLaneId);
}
// Q5_K row dot against a device activation vector; wrapper of mg_gemv_row_dot.
// rowPtr: weight row bytes; inVec: [inDim] f32 device read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_q5k_row_dot(device const uchar* rowPtr, device const float* inVec, int inDim, uint simdLaneId) {
    return mg_gemv_row_dot<mg_gemv_q5_K>(inVec, rowPtr, inDim, simdLaneId);
}
// Q5_K row dot against a threadgroup activation vector; wrapper of mg_gemv_row_dot.
// rowPtr: weight row bytes; inVec: [inDim] f32 threadgroup read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_q5k_row_dot(device const uchar* rowPtr, threadgroup float* inVec, int inDim, uint simdLaneId) {
    return mg_gemv_row_dot<mg_gemv_q5_K>(inVec, rowPtr, inDim, simdLaneId);
}
// Q6_K row dot against a device activation vector; wrapper of mg_gemv_row_dot.
// rowPtr: weight row bytes; inVec: [inDim] f32 device read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_q6k_row_dot(device const uchar* rowPtr, device const float* inVec, int inDim, uint simdLaneId) {
    return mg_gemv_row_dot<mg_gemv_q6_K>(inVec, rowPtr, inDim, simdLaneId);
}
// Q6_K row dot against a threadgroup activation vector; wrapper of mg_gemv_row_dot.
// rowPtr: weight row bytes; inVec: [inDim] f32 threadgroup read; inDim: row length; simdLaneId: lane 0..31.
// Per-simdgroup helper, no launch geometry.
inline float mg_q6k_row_dot(device const uchar* rowPtr, threadgroup float* inVec, int inDim, uint simdLaneId) {
    return mg_gemv_row_dot<mg_gemv_q6_K>(inVec, rowPtr, inDim, simdLaneId);
}

// GEMV of NR rows for one simdgroup: out[row] = dot(W[row], x). Rows past outDim are clamped to the last valid row (duplicate work, not written); activation staged once per block and reused by all NR rows.
// x: [inDim] f32 read; w: quantised weight bytes [outDim, ceil(inDim/ELEMS)*BYTES]; out: [outDim] f32 write; inDim, outDim: matrix shape; firstRow: first row of this simdgroup; lane: lane 0..31.
// Per-simdgroup helper; Q supplies the quant block traits.
template <typename Q, int NR>
inline void mg_gemv_unified(device const float* x, device const uchar* w,
                            device float* out, int inDim, int outDim,
                            int firstRow, uint lane) {
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const uint ix = lane / (uint)Q::LANES;    // which block slot this lane serves
    const uint il = lane % (uint)Q::LANES;    // which slice of that block
    const int step = 32 / Q::LANES;           // blocks advanced per iteration

    // Row base pointers are hoisted out of the block loop, and rows past the
    // end are CLAMPED to the last valid row rather than guarded with a branch.
    // A per-row `if (row < outDim)` inside the loop costs far more than the
    // duplicated work it avoids: it serialises the NR block decodes, so the
    // compiler can no longer interleave their loads to hide memory latency.
    // Measured at -12% on q4_K before this was hoisted. The duplicate rows are
    // computed and then simply not written.
    device const uchar* wr[NR];
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = min(firstRow + r, outDim - 1);
        wr[r] = w + (size_t)row * rowStride;
        acc[r] = 0.0f;
    }

    for (int ib = (int)ix; ib < nb; ib += step) {
        // Staged ONCE, then reused by all NR rows — the whole point of the shape.
        typename Q::Stage st;
        Q::stage(x + (size_t)ib * (size_t)Q::ELEMS, il, st);
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r] += Q::blockdot(wr[r] + blkOff, st, il);
        }
    }

    // simd_sum must be reached by every lane; firstRow is simdgroup-uniform, so
    // the guard below is uniform and safe.
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        float tot = simd_sum(acc[r]);
        int row = firstRow + r;
        if (lane == 0u && row < outDim) out[row] = tot;
    }
}

// Batched GEMV of NR rows for MROWS columns: MROWS is compile-time so acc[NR][MROWS] stays in registers, each weight block is decoded once and reused across columns, one column's Stage is live at a time; columns past batchM are clamped and not written.
// x: [batchM, inDim] f32 read; w: quantised weight bytes; out: [batchM, outDim] f32 write; batchM: real column count; inDim, outDim: matrix shape; firstRow: first row of this simdgroup; lane: lane 0..31.
// Per-simdgroup helper; Q supplies the quant block traits.
template <typename Q, int NR, int MROWS>
inline void mg_gemv_batched_unified(device const float* x, device const uchar* w,
                                    device float* out, int batchM, int inDim,
                                    int outDim, int firstRow, uint lane) {
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const uint ix = lane / (uint)Q::LANES;
    const uint il = lane % (uint)Q::LANES;
    const int step = 32 / Q::LANES;

    device const uchar* wr[NR];
    float acc[NR][MROWS];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        wr[r] = w + (size_t)min(firstRow + r, outDim - 1) * rowStride;
#pragma unroll
        for (int m = 0; m < MROWS; ++m) acc[r][m] = 0.0f;
    }

    for (int ib = (int)ix; ib < nb; ib += step) {
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
        typename Q::Frag f[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) f[r] = Q::frag(wr[r] + blkOff, il);
#pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            int mc = min(m, batchM - 1);
            typename Q::Stage st;
            Q::stage(x + (size_t)mc * (size_t)inDim + (size_t)ib * (size_t)Q::ELEMS, il, st);
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][m] += Q::apply(f[r], st);
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = firstRow + r;
#pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            float tot = simd_sum(acc[r][m]);
            if (lane == 0u && row < outDim && m < batchM) {
                out[(size_t)m * (size_t)outDim + row] = tot;
            }
        }
    }
}

// Instantiates NAME (eager launch) for single-vector GEMV with quant traits TRAITS and NR rows per simdgroup; the NR must match MG_GEMV_ROWS_PER_TG in icbCompile.go / mathGemm.go. NR=4 is measured optimal for q4_0.
// inA: [inDim] f32 read; inB_bytes: weight bytes [outDim, ceil(inDim/ELEMS)*BYTES]; out: [outDim] f32 write; inDim, outDim: matrix shape; NAME, TRAITS, NR: kernel name, quant traits, rows per simdgroup
// Launch: 1D, ceil(outDim / (2*NR)) threadgroups of 64 threads.
#define MG_KQUANT_DEFINE_GEMV_KERNEL(NAME, TRAITS, NR)                                  \
kernel void NAME(                                                                \
    device const float* inA [[buffer(0)]],                                       \
    device const uchar* inB_bytes [[buffer(1)]],                                 \
    device float* out [[buffer(2)]],                                             \
    constant uint32_t& inDim [[buffer(3)]],                                      \
    constant uint32_t& outDim [[buffer(4)]],                                     \
    uint groupIdx [[threadgroup_position_in_grid]],                              \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                         \
    uint simdLaneId [[thread_index_in_simdgroup]]                                \
) {                                                                              \
    int firstRow = (int)(groupIdx * (2u * (uint)(NR)) + simdGroupId * (uint)(NR));\
    if (firstRow >= (int)outDim) return;                                         \
    mg_gemv_unified<TRAITS, NR>(inA, inB_bytes, out,                             \
                                (int)inDim, (int)outDim, firstRow, simdLaneId);  \
}

MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q4_0_kernel, mg_gemv_q4_0, 4)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q8_0_kernel, mg_gemv_q8_0, 4)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_pq2_0_kernel, mg_gemv_pq2_0, 4)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q4_K_kernel, mg_gemv_q4_K, 2)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q5_K_kernel, mg_gemv_q5_K, 2)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q6_K_kernel, mg_gemv_q6_K, 2)

// mg_gemv_unified with a fused residual add on the final write: out[row] = dot + residual[row] (out may alias residual).
// x: [inDim] f32 read; w: quantised weight bytes; out: [outDim] f32 write; residual: [outDim] f32 read; inDim, outDim: matrix shape; firstRow: first row of this simdgroup; lane: lane 0..31.
// Per-simdgroup helper; Q supplies the quant block traits.
template <typename Q, int NR>
inline void mg_gemv_unified_residual(device const float* x, device const uchar* w,
                                     device float* out, device const float* residual,
                                     int inDim, int outDim, int firstRow, uint lane) {
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const uint ix = lane / (uint)Q::LANES;
    const uint il = lane % (uint)Q::LANES;
    const int step = 32 / Q::LANES;

    device const uchar* wr[NR];
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = min(firstRow + r, outDim - 1);
        wr[r] = w + (size_t)row * rowStride;
        acc[r] = 0.0f;
    }

    for (int ib = (int)ix; ib < nb; ib += step) {
        typename Q::Stage st;
        Q::stage(x + (size_t)ib * (size_t)Q::ELEMS, il, st);
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r] += Q::blockdot(wr[r] + blkOff, st, il);
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        float tot = simd_sum(acc[r]);
        int row = firstRow + r;
        if (lane == 0u && row < outDim) out[row] = tot + residual[row];
    }
}

// Instantiates NAME for GEMV with fused residual add (MLP down-projection without post-FFW norm); only the Q4_K instantiation exists.
// inA: [inDim] f32 read; inB_bytes: weight bytes [outDim, ceil(inDim/ELEMS)*BYTES]; out: [outDim] f32 write (may alias residual); residual: [outDim] f32 read; inDim, outDim: matrix shape; NAME, TRAITS, NR: kernel name, quant traits, rows per simdgroup
// Launch: 1D, ceil(outDim / (2*NR)) threadgroups of 64 threads.
#define MG_KQUANT_DEFINE_GEMV_RESIDUAL_KERNEL(NAME, TRAITS, NR)                         \
kernel void NAME(                                                                \
    device const float* inA [[buffer(0)]],                                       \
    device const uchar* inB_bytes [[buffer(1)]],                                 \
    device float* out [[buffer(2)]],                                             \
    device const float* residual [[buffer(3)]],                                  \
    constant uint32_t& inDim [[buffer(4)]],                                      \
    constant uint32_t& outDim [[buffer(5)]],                                     \
    uint groupIdx [[threadgroup_position_in_grid]],                              \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                         \
    uint simdLaneId [[thread_index_in_simdgroup]]                                \
) {                                                                              \
    int firstRow = (int)(groupIdx * (2u * (uint)(NR)) + simdGroupId * (uint)(NR));\
    if (firstRow >= (int)outDim) return;                                         \
    mg_gemv_unified_residual<TRAITS, NR>(inA, inB_bytes, out, residual,          \
                                (int)inDim, (int)outDim, firstRow, simdLaneId);  \
}

MG_KQUANT_DEFINE_GEMV_RESIDUAL_KERNEL(gemv_residual_q4_K_kernel, mg_gemv_q4_K, 2)

// Instantiates NAME for batched GEMV (M = 2..16 columns): batchM is rounded up to the next of 1, 2, 3, 4, 6, 8, 12, 16 (surplus columns clamped and discarded), no extra weight traffic. Powers of two alone cost a 9-column batch the ALU of 16 (+65% time); a runtime column guard inside the loop instead slowed q8_0 at 16 columns by 17%.
// inA: [batchM, inDim] f32 read; inB_bytes: weight bytes [outDim, inDim]; out: [batchM, outDim] f32 write; batchM: column count (<= MG_GEMV_BATCH_MAXM); inDim, outDim: matrix shape; NAME, TRAITS, NR: kernel name, quant traits, rows per simdgroup
// Launch: 1D, ceil(outDim / (2*NR)) threadgroups of 64 threads.
#define MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(NAME, TRAITS, NR)                          \
kernel void NAME(                                                                \
    device const float* inA [[buffer(0)]],                                       \
    device const uchar* inB_bytes [[buffer(1)]],                                 \
    device float* out [[buffer(2)]],                                             \
    constant uint32_t& batchM [[buffer(3)]],                                     \
    constant uint32_t& inDim [[buffer(4)]],                                      \
    constant uint32_t& outDim [[buffer(5)]],                                     \
    uint groupIdx [[threadgroup_position_in_grid]],                              \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                         \
    uint simdLaneId [[thread_index_in_simdgroup]]                                \
) {                                                                              \
    int firstRow = (int)(groupIdx * (2u * (uint)(NR)) + simdGroupId * (uint)(NR));\
    if (firstRow >= (int)outDim) return;                                         \
    int M = (int)batchM; if (M < 1) M = 1; if (M > 16) M = 16;                    \
    if (M <= 1) {                                                                \
        mg_gemv_batched_unified<TRAITS, NR, 1>(inA, inB_bytes, out, M,           \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    } else if (M <= 2) {                                                         \
        mg_gemv_batched_unified<TRAITS, NR, 2>(inA, inB_bytes, out, M,           \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    } else if (M <= 3) {                                                         \
        mg_gemv_batched_unified<TRAITS, NR, 3>(inA, inB_bytes, out, M,           \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    } else if (M <= 4) {                                                         \
        mg_gemv_batched_unified<TRAITS, NR, 4>(inA, inB_bytes, out, M,           \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    } else if (M <= 6) {                                                         \
        mg_gemv_batched_unified<TRAITS, NR, 6>(inA, inB_bytes, out, M,           \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    } else if (M <= 8) {                                                         \
        mg_gemv_batched_unified<TRAITS, NR, 8>(inA, inB_bytes, out, M,           \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    } else if (M <= 12) {                                                        \
        mg_gemv_batched_unified<TRAITS, NR, 12>(inA, inB_bytes, out, M,          \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    } else {                                                                     \
        mg_gemv_batched_unified<TRAITS, NR, 16>(inA, inB_bytes, out, M,          \
            (int)inDim, (int)outDim, firstRow, simdLaneId);                      \
    }                                                                            \
}

MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q4_0_kernel, mg_gemv_q4_0, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q8_0_kernel, mg_gemv_q8_0, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_pq2_0_kernel, mg_gemv_pq2_0, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q4_K_kernel, mg_gemv_q4_K, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q5_K_kernel, mg_gemv_q5_K, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q6_K_kernel, mg_gemv_q6_K, 1)

MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q4_1_kernel, mg_gemv_q4_1, 4)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q4_1_kernel, mg_gemv_q4_1, 2)

// Three GEMVs sharing the input vector (Q/K/V projections) in one launch: row g of the concatenated output space belongs to matrix 0, 1 or 2; each segment length is a multiple of NR.
// x: [inDim] f32 read; w0, w1, w2: quantised weight bytes; o0, o1, o2: [n0], [n1], [n2] f32 write; inDim: input width; n0, n1, n2: output rows per matrix; groupIdx: threadgroup index; simdGroupId, lane: simdgroup and lane.
// Launch: 1D, ceil((n0+n1+n2) / (2*NR)) threadgroups of 64 threads.
template <typename Q, int NR>
inline void mg_gemv3_entry(device const float* x,
                           device const uchar* w0, device const uchar* w1, device const uchar* w2,
                           device float* o0, device float* o1, device float* o2,
                           uint inDim, uint n0, uint n1, uint n2,
                           uint groupIdx, uint simdGroupId, uint lane) {
    uint g = groupIdx * (2u * (uint)NR) + simdGroupId * (uint)NR;
    if (g >= n0 + n1 + n2) return;
    if (g < n0) {
        mg_gemv_unified<Q, NR>(x, w0, o0, (int)inDim, (int)n0, (int)g, lane);
    } else if (g < n0 + n1) {
        mg_gemv_unified<Q, NR>(x, w1, o1, (int)inDim, (int)n1, (int)(g - n0), lane);
    } else {
        mg_gemv_unified<Q, NR>(x, w2, o2, (int)inDim, (int)n2, (int)(g - n0 - n1), lane);
    }
}

// Fused SwiGLU projections: out[row] = silu(Wg[row].x) * Wu[row].x in one launch.
// x: [inDim] f32 read; wg, wu: quantised gate / up weight bytes; out: [outDim] f32 write; inDim, outDim: matrix shape; groupIdx: threadgroup index; simdGroupId, lane: simdgroup and lane.
// Launch: 1D, ceil(outDim / (2*NR)) threadgroups of 64 threads.
template <typename Q, int NR>
inline void mg_gemv_gateup_entry(device const float* x, device const uchar* wg, device const uchar* wu,
                                 device float* out, uint inDim, uint outDim,
                                 uint groupIdx, uint simdGroupId, uint lane) {
    int firstRow = (int)(groupIdx * (2u * (uint)NR) + simdGroupId * (uint)NR);
    if (firstRow >= (int)outDim) return;
    const int nb = ((int)inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const uint ix = lane / (uint)Q::LANES;
    const uint il = lane % (uint)Q::LANES;
    const int step = 32 / Q::LANES;
    device const uchar* rg[NR];
    device const uchar* ru[NR];
    float ag[NR], au[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = min(firstRow + r, (int)outDim - 1);
        rg[r] = wg + (size_t)row * rowStride;
        ru[r] = wu + (size_t)row * rowStride;
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    for (int ib = (int)ix; ib < nb; ib += step) {
        typename Q::Stage st;
        Q::stage(x + (size_t)ib * (size_t)Q::ELEMS, il, st);
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            ag[r] += Q::blockdot(rg[r] + blkOff, st, il);
            au[r] += Q::blockdot(ru[r] + blkOff, st, il);
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        float g = simd_sum(ag[r]);
        float u = simd_sum(au[r]);
        int row = firstRow + r;
        if (lane == 0u && row < (int)outDim) out[row] = u * (g / (1.0f + exp(-g)));
    }
}

// Instantiates gemv_x3_<FMT>_kernel and gemv_gate_up_<FMT>_kernel for quant traits TRAITS with NR rows per simdgroup.
// Arguments: see mg_gemv3_entry and mg_gemv_gateup_entry (buffers first, then scalars).
// Launch: 1D, 64 threads per threadgroup, grid as the entry helpers.
#define MG_KQUANT_DEFINE_FUSED_KERNELS(FMT, TRAITS, NR)                                                   \
kernel void gemv_x3_##FMT##_kernel(                                                                  \
    device const float* x [[buffer(0)]],                                                           \
    device const uchar* w0 [[buffer(1)]], device const uchar* w1 [[buffer(2)]],                    \
    device const uchar* w2 [[buffer(3)]],                                                          \
    device float* o0 [[buffer(4)]], device float* o1 [[buffer(5)]], device float* o2 [[buffer(6)]],\
    constant uint32_t& inDim [[buffer(7)]], constant uint32_t& n0 [[buffer(8)]],                   \
    constant uint32_t& n1 [[buffer(9)]], constant uint32_t& n2 [[buffer(10)]],                     \
    uint groupIdx [[threadgroup_position_in_grid]],                                                \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                                           \
    uint simdLaneId [[thread_index_in_simdgroup]]                                                  \
) {                                                                                                \
    mg_gemv3_entry<TRAITS, NR>(x, w0, w1, w2, o0, o1, o2, inDim, n0, n1, n2,                       \
                               groupIdx, simdGroupId, simdLaneId);                                 \
}                                                                                                  \
kernel void gemv_gate_up_##FMT##_kernel(                                                            \
    device const float* x [[buffer(0)]],                                                           \
    device const uchar* wg [[buffer(1)]], device const uchar* wu [[buffer(2)]],                    \
    device float* out [[buffer(3)]],                                                               \
    constant uint32_t& inDim [[buffer(4)]], constant uint32_t& outDim [[buffer(5)]],               \
    uint groupIdx [[threadgroup_position_in_grid]],                                                \
    uint simdGroupId [[simdgroup_index_in_threadgroup]],                                           \
    uint simdLaneId [[thread_index_in_simdgroup]]                                                  \
) {                                                                                                \
    mg_gemv_gateup_entry<TRAITS, NR>(x, wg, wu, out, inDim, outDim, groupIdx, simdGroupId, simdLaneId); \
}

MG_KQUANT_DEFINE_FUSED_KERNELS(q4_1, mg_gemv_q4_1, 4)

// Quantises a dense tensor (fp32 / fp16 / bf16) into block_q8_0 (GGUF layout, 34 B: fp16 scale d = amax/127, then 32 int8 q = round(x/d)); mirror of
// quantize_q8_0_kernel in rocm/shaders/quantization.hip (UNTESTED on hardware: written on Windows).
// in: numBlocks*32 source values; out: [numBlocks * 34] bytes write; numBlocks: block count; srcType: backend.QuantType of in (3 FP32, 4 FP16, 30 BF16).
// Launch: 1D, one thread per 32-value block, grid covers numBlocks.
kernel void quantize_q8_0_kernel(
    device const uchar* in [[buffer(0)]],
    device uchar* out [[buffer(1)]],
    constant int32_t& numBlocks [[buffer(2)]],
    constant int32_t& srcType [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    if ((int)id >= numBlocks) return;
    float v[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        size_t i = (size_t)id * 32 + (size_t)j;
        float x;
        if (srcType == 30) {
            x = as_type<float>(((uint)((device const ushort*)in)[i]) << 16);
        } else if (srcType == 4) {
            x = (float)as_type<half>(((device const ushort*)in)[i]);
        } else {
            x = ((device const float*)in)[i];
        }
        v[j] = x;
        amax = max(amax, fabs(x));
    }
    // precise:: because the library is built with fast math: an approximate divide flips exact .5 ties against the
    // GGUF reference (seen on Apple M2 Pro with fp16/bf16 inputs).
    float d = precise::divide(amax, 127.0f);
    float idv = d != 0.0f ? precise::divide(1.0f, d) : 0.0f;
    ushort hb = as_type<ushort>((half)d);
    device uchar* bp = out + (size_t)id * 34;
    bp[0] = (uchar)(hb & 0xFF);
    bp[1] = (uchar)(hb >> 8);
    for (int j = 0; j < 32; j++) {
        bp[2 + j] = (uchar)(char)(int)round(v[j] * idv);
    }
}

// The library is compiled as one source: the files after this one keep fast math.
#pragma METAL fp math_mode(fast)
