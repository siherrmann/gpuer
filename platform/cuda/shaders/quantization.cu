#ifndef QUANTIZATION_CU
#define QUANTIZATION_CU

#include "common.cu"

#ifndef MG_GEMV_BATCH_MAXM
// Largest batch column count of the batched quantised GEMVs.
#define MG_GEMV_BATCH_MAXM 16
#endif


// Decodes one Q4_K weight: nibble * scale - min of element inSb of a 144 B super-block.
// sbPtr: super-block bytes; inSb: element index 0..255 inside it.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_q4k_weight(const unsigned char* sbPtr, int inSb) {
    float d = mg_half_to_float((unsigned short)sbPtr[0] | ((unsigned short)sbPtr[1] << 8));
    float dmin = mg_half_to_float((unsigned short)sbPtr[2] | ((unsigned short)sbPtr[3] << 8));
    const unsigned char* scales = sbPtr + 4;
    const unsigned char* qs = sbPtr + 16;

    int b = inSb / 32;
    int l = inSb % 32;

    float sc, m_val;
    if (b < 4) {
        sc = d * (float)(scales[b] & 0x3F);
        m_val = dmin * (float)(scales[4 + b] & 0x3F);
    } else {
        int j = b - 4;
        sc = d * (float)((scales[8 + j] & 0x0F) | ((scales[j] >> 2) & 0x30));
        m_val = dmin * (float)((scales[8 + j] >> 4) | ((scales[4 + j] >> 2) & 0x30));
    }

    int pair = b / 2;
    unsigned char qByte = qs[pair * 32 + l];
    unsigned char q = ((b % 2) == 0) ? (qByte & 0x0F) : (qByte >> 4);
    return (float)q * sc - m_val;
}

// Decodes one Q5_K weight: (nibble | 5th bit) * scale - min of element inSb of a 176 B super-block.
// sbPtr: super-block bytes; inSb: element index 0..255 inside it.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_q5k_weight(const unsigned char* sbPtr, int inSb) {
    float d = mg_half_to_float((unsigned short)sbPtr[0] | ((unsigned short)sbPtr[1] << 8));
    float dmin = mg_half_to_float((unsigned short)sbPtr[2] | ((unsigned short)sbPtr[3] << 8));
    const unsigned char* scales = sbPtr + 4;
    const unsigned char* qh = sbPtr + 16;
    const unsigned char* qs = sbPtr + 48;

    int b = inSb / 32;
    int l = inSb % 32;

    float sc, m_val;
    if (b < 4) {
        sc = d * (float)(scales[b] & 0x3F);
        m_val = dmin * (float)(scales[4 + b] & 0x3F);
    } else {
        int j = b - 4;
        sc = d * (float)((scales[8 + j] & 0x0F) | ((scales[j] >> 2) & 0x30));
        m_val = dmin * (float)((scales[8 + j] >> 4) | ((scales[4 + j] >> 2) & 0x30));
    }

    int qsBlock = b / 2;
    unsigned char qByte = qs[qsBlock * 32 + l];
    unsigned char hByte = qh[l];
    int hbit = ((int)((hByte >> b) & 1)) << 4;
    int q = ((b % 2) == 0) ? ((int)(qByte & 0x0F) | hbit) : ((int)(qByte >> 4) | hbit);
    return (float)q * sc - m_val;
}

// Decodes one Q6_K weight: d * scale * (6-bit value - 32) of element inSb of a 210 B super-block.
// sbPtr: super-block bytes; inSb: element index 0..255 inside it.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_q6k_weight(const unsigned char* sbPtr, int inSb) {
    const unsigned char* ql = sbPtr;
    const unsigned char* qh = sbPtr + 128;
    const signed char* scales = (const signed char*)(sbPtr + 192);
    float d = mg_half_to_float((unsigned short)sbPtr[208] | ((unsigned short)sbPtr[209] << 8));

    int n = (inSb / 128) * 128;
    int rem = inSb % 128;
    int group32 = rem / 32;
    int lane = rem % 32;

    int ql_off = n / 2;
    int qh_off = n / 4;
    int sc_off = n / 16;
    int is = sc_off + lane / 16;

    int q = 0;
    int sc_idx = 0;
    if (group32 == 0) {
        q = (int)((ql[ql_off + lane] & 0x0F) | (((qh[qh_off + lane] >> 0) & 3) << 4)) - 32;
        sc_idx = is + 0;
    } else if (group32 == 1) {
        q = (int)((ql[ql_off + lane + 32] & 0x0F) | (((qh[qh_off + lane] >> 2) & 3) << 4)) - 32;
        sc_idx = is + 2;
    } else if (group32 == 2) {
        q = (int)((ql[ql_off + lane] >> 4) | (((qh[qh_off + lane] >> 4) & 3) << 4)) - 32;
        sc_idx = is + 4;
    } else {
        q = (int)((ql[ql_off + lane + 32] >> 4) | (((qh[qh_off + lane] >> 6) & 3) << 4)) - 32;
        sc_idx = is + 6;
    }
    return d * (float)scales[sc_idx] * (float)q;
}


// Dequantises element id of a quantised tensor to f32.
// in: quantised bytes; out: [numElements] f32 write; numElements: element count; quantType: 0 Q4_0, 1 Q8_0, 2 FP8 (naive int8/127), 4 FP16, 12/13/14 Q4_K/Q5_K/Q6_K, 30 BF16, 33 Q4_1, 142 PQ2_0, anything else raw fp32 (gpubase passes the raw backend.QuantType enum); id: global thread index.
// Launch: 1D, one thread per element, grid covers numElements.
__device__ __forceinline__ void mg_dequantize_op(
    const void* in,
    float* out,
    int numElements,
    int quantType,
    int id
) {
    if (id >= numElements) return;

    if (quantType == 1) {
        int blk = id / 32;
        int inBlock = id % 32;
        const unsigned char* bPtr = (const unsigned char*)in + (size_t)blk * 34;
        float scale = mg_half_to_float(*reinterpret_cast<const unsigned short*>(bPtr));
        const signed char* qs = (const signed char*)(bPtr + 2);
        out[id] = (float)qs[inBlock] * scale;
    } else if (quantType == 0) {
        int blk = id / 32;
        int inBlock = id % 32;
        const unsigned char* bPtr = (const unsigned char*)in + (size_t)blk * 18;
        float scale = mg_half_to_float(*reinterpret_cast<const unsigned short*>(bPtr));
        const unsigned char* qs = bPtr + 2;
        // ggml block_q4_0: element j<16 = low nibble of byte j, j>=16 = high nibble of byte j-16.
        unsigned char byteVal = qs[inBlock & 15];
        int nibble = (inBlock < 16) ? (byteVal & 0x0F) : (byteVal >> 4);
        out[id] = ((float)nibble - 8.0f) * scale;
    } else if (quantType == 33) {
        // block_q4_1: half d | half m | 16 nibble bytes, w = d*q + m (QUANT_Q_4_1).
        int blk = id / 32;
        int inBlock = id % 32;
        const unsigned char* bPtr = (const unsigned char*)in + (size_t)blk * 20;
        float scale = mg_half_to_float((unsigned short)bPtr[0] | ((unsigned short)bPtr[1] << 8));
        float mn = mg_half_to_float((unsigned short)bPtr[2] | ((unsigned short)bPtr[3] << 8));
        unsigned char byteVal = bPtr[4 + (inBlock & 15)];
        int nibble = (inBlock < 16) ? (byteVal & 0x0F) : (byteVal >> 4);
        out[id] = (float)nibble * scale + mn;
    } else if (quantType == 2) {
        const signed char* p = (const signed char*)in;
        out[id] = (float)p[id] / 127.0f;
    } else if (quantType == 30) {
        const unsigned short* p = (const unsigned short*)in;
        unsigned int u32 = ((unsigned int)p[id]) << 16;
        out[id] = *reinterpret_cast<float*>(&u32);
    } else if (quantType == 4) {
        const unsigned short* p = (const unsigned short*)in;
        out[id] = mg_half_to_float(p[id]);
    } else if (quantType == 142) {
        const unsigned char* bp = (const unsigned char*)in + (size_t)(id / 128) * 34;
        float d = mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
        int e = id & 127;
        out[id] = (float)((int)((bp[2 + (e >> 2)] >> ((e & 3) * 2)) & 3) - 1) * d;
    } else if (quantType == 12) {
        out[id] = mg_q4k_weight((const unsigned char*)in + (size_t)(id / 256) * 144, id % 256);
    } else if (quantType == 13) {
        out[id] = mg_q5k_weight((const unsigned char*)in + (size_t)(id / 256) * 176, id % 256);
    } else if (quantType == 14) {
        out[id] = mg_q6k_weight((const unsigned char*)in + (size_t)(id / 256) * 210, id % 256);
    } else {
        const float* p = (const float*)in;
        out[id] = p[id];
    }
}

// Dequantises a tensor to f32 (eager launch); see mg_dequantize_op.
// in: quantised bytes; out: [numElements] f32 write; numElements: element count; quantType: 0 Q4_0, 1 Q8_0, 2 FP8 (naive int8/127), 4 FP16, 12/13/14 Q4_K/Q5_K/Q6_K, 30 BF16, 33 Q4_1, 142 PQ2_0, anything else raw fp32 (gpubase passes the raw backend.QuantType enum).
// Launch: 1D, one thread per element, grid covers numElements.
extern "C" __global__ void dequantize_kernel(
    const void* in,
    float* out,
    int numElements,
    int quantType
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_dequantize_op(in, out, numElements, quantType, id);
}


// Dequantises one embedding-table row into out[0..embDim) times scaleFactor, cooperatively by (tId, tgSize) workers; any launch geometry that covers the row once gives the same result.
// table: quantised rows of [vocab, embDim]; out: [embDim] f32 write; tokenID: row (negative = 0); embDim: row width; quantType: 0 Q4_0, 1 Q8_0, 4 FP16, 12/13/14 Q4_K/Q5_K/Q6_K, 30 BF16, 33 Q4_1, 142 PQ2_0, anything else raw fp32 (gpubase passes the raw backend.QuantType enum); scaleFactor: output multiplier; tId, tgSize: worker index and count.
// Launch: one block per row with (threadIdx, blockDim), or any grid with global thread id / count.
__device__ __forceinline__ void mg_quantized_embedding_lookup_op(
    const unsigned char* table,
    float* out,
    int tokenID,
    int embDim,
    int quantType,
    float scaleFactor,
    unsigned int tId,
    unsigned int tgSize
) {
    if (tokenID < 0) tokenID = 0;

    if (quantType == 0) {
        int numBlocks = (embDim + 31) / 32;
        size_t rowStride = (size_t)numBlocks * 18;
        const unsigned char* rowPtr = table + (size_t)tokenID * rowStride;
        for (int b = (int)tId; b < numBlocks; b += (int)tgSize) {
            const unsigned char* blockPtr = rowPtr + (size_t)b * 18;
            float scale = mg_half_to_float((unsigned short)blockPtr[0] | ((unsigned short)blockPtr[1] << 8)) * scaleFactor;
            for (int i = 0; i < 16; i++) {
                unsigned char qByte = blockPtr[2 + i];
                int p0 = b * 32 + i;
                int p1 = b * 32 + 16 + i;
                if (p0 < embDim) out[p0] = (float)((int)(qByte & 0x0F) - 8) * scale;
                if (p1 < embDim) out[p1] = (float)((int)(qByte >> 4) - 8) * scale;
            }
        }
    } else if (quantType == 1) {
        int numBlocks = (embDim + 31) / 32;
        size_t rowStride = (size_t)numBlocks * 34;
        const unsigned char* rowPtr = table + (size_t)tokenID * rowStride;
        for (int b = (int)tId; b < numBlocks; b += (int)tgSize) {
            const unsigned char* blockPtr = rowPtr + (size_t)b * 34;
            float scale = mg_half_to_float((unsigned short)blockPtr[0] | ((unsigned short)blockPtr[1] << 8)) * scaleFactor;
            for (int i = 0; i < 32; i++) {
                int p = b * 32 + i;
                if (p < embDim) {
                    out[p] = (float)((signed char)blockPtr[2 + i]) * scale;
                }
            }
        }
    } else if (quantType == 33) {
        const unsigned char* rowPtr = table + (size_t)tokenID * (size_t)((embDim + 31) / 32) * 20;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            const unsigned char* bp = rowPtr + (size_t)(p >> 5) * 20;
            float d = mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            float m = mg_half_to_float((unsigned short)bp[2] | ((unsigned short)bp[3] << 8));
            int e = p & 31;
            out[p] = ((float)((bp[4 + (e & 15)] >> (e >> 4 << 2)) & 15) * d + m) * scaleFactor;
        }
    } else if (quantType == 142) {
        int numBlocks = (embDim + 127) / 128;
        size_t rowStride = (size_t)numBlocks * 34;
        const unsigned char* rowPtr = table + (size_t)tokenID * rowStride;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            const unsigned char* bp = rowPtr + (size_t)(p >> 7) * 34;
            float d = mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
            int e = p & 127;
            out[p] = (float)((int)((bp[2 + (e >> 2)] >> ((e & 3) * 2)) & 3) - 1) * d * scaleFactor;
        }
    } else if (quantType == 12) {
        int numSuperBlocks = (embDim + 255) / 256;
        size_t rowStride = (size_t)numSuperBlocks * 144;
        const unsigned char* rowPtr = table + (size_t)tokenID * rowStride;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            out[p] = mg_q4k_weight(rowPtr + (size_t)(p / 256) * 144, p % 256) * scaleFactor;
        }
    } else if (quantType == 13) {
        int numSuperBlocks = (embDim + 255) / 256;
        size_t rowStride = (size_t)numSuperBlocks * 176;
        const unsigned char* rowPtr = table + (size_t)tokenID * rowStride;
        for (int sb = (int)tId; sb < numSuperBlocks; sb += (int)tgSize) {
            const unsigned char* sbPtr = rowPtr + (size_t)sb * 176;
            for (int p = 0; p < 256; p++) {
                int globalElem = sb * 256 + p;
                if (globalElem < embDim) {
                    out[globalElem] = mg_q5k_weight(sbPtr, p) * scaleFactor;
                }
            }
        }
    } else if (quantType == 14) {
        int numSuperBlocks = (embDim + 255) / 256;
        size_t rowStride = (size_t)numSuperBlocks * 210;
        const unsigned char* rowPtr = table + (size_t)tokenID * rowStride;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            out[p] = mg_q6k_weight(rowPtr + (size_t)(p / 256) * 210, p % 256) * scaleFactor;
        }
    } else if (quantType == 30) {
        const unsigned short* rowPtr = (const unsigned short*)table + (size_t)tokenID * (size_t)embDim;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            unsigned int u32 = (unsigned int)rowPtr[p] << 16;
            out[p] = __uint_as_float(u32) * scaleFactor;
        }
    } else if (quantType == 4) {
        const unsigned short* rowPtr = (const unsigned short*)table + (size_t)tokenID * (size_t)embDim;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            out[p] = mg_half_to_float(rowPtr[p]) * scaleFactor;
        }
    } else {
        const float* rowPtr = (const float*)table + (size_t)tokenID * (size_t)embDim;
        for (int p = (int)tId; p < embDim; p += (int)tgSize) {
            out[p] = rowPtr[p] * scaleFactor;
        }
    }
}

// Embedding lookup of a host-supplied token id (eager launch); see mg_quantized_embedding_lookup_op.
// table: quantised rows; out: [embDim] f32 write; tokenID: row; embDim: row width; quantType: as mg_quantized_embedding_lookup_op; scaleFactor: output multiplier.
// Launch: 1D, any grid covering the row, all threads cooperate.
extern "C" __global__ void embedding_lookup_kernel(
    const unsigned char* table,
    float* out,
    int tokenID,
    int embDim,
    int quantType,
    float scaleFactor
) {
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int gsz = gridDim.x * blockDim.x;
    mg_quantized_embedding_lookup_op(table, out, tokenID, embDim, quantType, scaleFactor, gid, gsz);
}

// Embedding lookup of row groupIdx of a token batch into outMatrix[groupIdx].
// table: quantised rows; outMatrix: [seqLen, embDim] f32 write; tokenIDs: [seqLen] i32 read; seqLen: sequence length; embDim: row width; quantType: as mg_quantized_embedding_lookup_op; scaleFactor: output multiplier; groupIdx: sequence position (block index); tId, tgSize: worker index and count in the block.
// Launch: one block per sequence position, threads stride the row.
__device__ __forceinline__ void mg_batch_embedding_lookup_op(
    const unsigned char* table,
    float* outMatrix,
    const int* tokenIDs,
    int seqLen,
    int embDim,
    int quantType,
    float scaleFactor,
    unsigned int groupIdx,
    unsigned int tId,
    unsigned int tgSize
) {
    if ((int)groupIdx >= seqLen) return;
    int tokenID = tokenIDs[groupIdx];
    float* outRow = outMatrix + (size_t)groupIdx * (size_t)embDim;
    mg_quantized_embedding_lookup_op(table, outRow, tokenID, embDim, quantType, scaleFactor, tId, tgSize);
}

// Batched embedding lookup (eager launch); see mg_batch_embedding_lookup_op.
// table: quantised rows; outMatrix: [seqLen, embDim] f32 write; tokenIDs: [seqLen] i32 read; seqLen: sequence length; embDim: row width; quantType: as mg_quantized_embedding_lookup_op; scaleFactor: output multiplier.
// Launch: 1D, one block per sequence position (grid = seqLen), threads stride the row.
extern "C" __global__ void embedding_lookup_batched_kernel(
    const unsigned char* table,
    float* outMatrix,
    const int* tokenIDs,
    int seqLen,
    int embDim,
    int quantType,
    float scaleFactor
) {
    mg_batch_embedding_lookup_op(table, outMatrix, tokenIDs, seqLen, embDim, quantType, scaleFactor,
                              blockIdx.x, threadIdx.x, blockDim.x);
}

// Quantises one block of 32 source values to block_q8_0 (GGUF layout, 34 B: fp16 scale d = amax/127, then 32 int8 q = round(x/d)).
// Reference: ggml quantize_row_q8_0_ref; the CPU kernel of the same name (platform/cpu/math/kernels_quantize.go) is byte-identical.
// in: source values; out: [numBlocks * 34] bytes write; b: block index; srcType: element type of in (backend.QuantType: 3 FP32, 4 FP16, 30 BF16).
// Per-thread helper, one thread per block.
__device__ __forceinline__ void mg_quantize_q8_0_block(const void* in, unsigned char* out, int srcType, size_t b) {
    float v[32];
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        size_t i = b * 32 + (size_t)j;
        float x;
        if (srcType == 30) {
            unsigned int u32 = ((unsigned int)((const unsigned short*)in)[i]) << 16;
            x = *reinterpret_cast<float*>(&u32);
        } else if (srcType == 4) {
            x = mg_half_to_float(((const unsigned short*)in)[i]);
        } else {
            x = ((const float*)in)[i];
        }
        v[j] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    float d = amax / 127.0f;
    float id = d != 0.0f ? 1.0f / d : 0.0f;
    __half h = __float2half(d);
    unsigned short hb = __half_as_ushort(h);
    unsigned char* bp = out + b * 34;
    bp[0] = (unsigned char)(hb & 0xFF);
    bp[1] = (unsigned char)(hb >> 8);
    for (int j = 0; j < 32; j++) {
        bp[2 + j] = (unsigned char)(signed char)(int)roundf(v[j] * id);
    }
}

// Quantises a dense tensor (fp32 / fp16 / bf16) into block_q8_0 rows at load time, so a safetensors table can live in device memory
// at 1.0625 B/value like the Q8_0 tensors of a GGUF (the weight-format rule, modelrunner/core/weightFormat.go).
// in: numBlocks*32 source values; out: [numBlocks * 34] bytes write; numBlocks: block count; srcType: backend.QuantType of in (3 FP32, 4 FP16, 30 BF16).
// Launch: 1D, one thread per 32-value block, grid covers numBlocks.
extern "C" __global__ void quantize_q8_0_kernel(
    const void* in,
    unsigned char* out,
    int numBlocks,
    int srcType
) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (size_t)numBlocks) return;
    mg_quantize_q8_0_block(in, out, srcType, b);
}

#endif // QUANTIZATION_CU
