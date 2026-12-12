#include <metal_stdlib>
using namespace metal;

// Rows (positions) handled per pass over the projection; every weight element is fanned out to up to this many rows.
#define MG_PLE_GEMV_MAXM 16

// Gemma-4 per-layer-embedding projection for a few rows: out[layer][m][pe] = projScale * sum_k inA[m][k] * projW[layer*dimN + pe][k].
// inA: [batch, dimK] f32 read; projW: [dimM*dimN, dimK] f32 read, streamed once per 16 rows; out: [dimM, batch, dimN] f32 write; dStatePtr: runtime state, word 3 = active batch size (null = 1); pDimM: layer count; pDimN: pleDim; pDimK: hiddenDim; projScale: output scale.
// Launch: 1D, one simdgroup per weight row (grid-stride over dimM*dimN rows), 256 threads per threadgroup, float4 loads when dimK % 4 == 0.
kernel void ple_proj_gemv_kernel(
    device const float* inA [[buffer(0)]],
    device const float* projW [[buffer(1)]],
    device float* out [[buffer(2)]],
    device atomic_uint* dStatePtr [[buffer(3)]],
    constant uint32_t& pDimM [[buffer(4)]],
    constant uint32_t& pDimN [[buffer(5)]],
    constant uint32_t& pDimK [[buffer(6)]],
    constant float& projScale [[buffer(7)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint simdId [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint numTGs [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]]
) {
    const int dimM = (int)pDimM, dimN = (int)pDimN, dimK = (int)pDimK;
    const int batch = dStatePtr ? (int)atomic_load_explicit(dStatePtr + 3, memory_order_relaxed) : 1;
    const int totalN = dimM * dimN;
    const uint wavesPerBlock = max(1u, tgSize / 32u);
    const uint gSg = tgId * wavesPerBlock + simdId;
    const uint nSg = numTGs * wavesPerBlock;
    const bool vec4 = ((dimK & 3) == 0);
    for (int m0 = 0; m0 < batch; m0 += MG_PLE_GEMV_MAXM) {
        const int mc = min(batch - m0, MG_PLE_GEMV_MAXM);
        for (uint n = gSg; n < (uint)totalN; n += nSg) {
            device const float* wr = projW + (size_t)n * (size_t)dimK;
            float acc[MG_PLE_GEMV_MAXM];
#pragma unroll
            for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) acc[m] = 0.0f;
            if (vec4) {
                int k = (int)lane * 4;
                // Four weight float4s in flight per lane before their FMAs; per column the same additions in the same
                // order as one step at a time.
                for (; k + 3 * 128 < dimK; k += 4 * 128) {
                    const float4 w0 = *((device const float4*)(wr + k));
                    const float4 w1 = *((device const float4*)(wr + k + 128));
                    const float4 w2 = *((device const float4*)(wr + k + 256));
                    const float4 w3 = *((device const float4*)(wr + k + 384));
#pragma unroll
                    for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                        if (m < mc) {
                            device const float* xr = inA + (size_t)(m0 + m) * (size_t)dimK + k;
                            const float4 x0 = *((device const float4*)(xr));
                            const float4 x1 = *((device const float4*)(xr + 128));
                            const float4 x2 = *((device const float4*)(xr + 256));
                            const float4 x3 = *((device const float4*)(xr + 384));
                            acc[m] += (w0.x * x0.x + w0.y * x0.y) + (w0.z * x0.z + w0.w * x0.w);
                            acc[m] += (w1.x * x1.x + w1.y * x1.y) + (w1.z * x1.z + w1.w * x1.w);
                            acc[m] += (w2.x * x2.x + w2.y * x2.y) + (w2.z * x2.z + w2.w * x2.w);
                            acc[m] += (w3.x * x3.x + w3.y * x3.y) + (w3.z * x3.z + w3.w * x3.w);
                        }
                    }
                }
                for (; k < dimK; k += 32 * 4) {
                    const float4 w = *((device const float4*)(wr + k));
#pragma unroll
                    for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                        if (m < mc) {
                            const float4 x = *((device const float4*)(inA + (size_t)(m0 + m) * (size_t)dimK + k));
                            acc[m] += (w.x * x.x + w.y * x.y) + (w.z * x.z + w.w * x.w);
                        }
                    }
                }
            } else {
                for (int k = (int)lane; k < dimK; k += 32) {
                    const float w = wr[k];
#pragma unroll
                    for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                        if (m < mc) acc[m] += w * inA[(size_t)(m0 + m) * (size_t)dimK + k];
                    }
                }
            }
            const int layer = (int)(n / (uint)dimN), pe = (int)(n - (uint)layer * (uint)dimN);
#pragma unroll
            for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                if (m < mc) {
                    const float s = simd_sum(acc[m]);
                    if (lane == 0u) out[((size_t)layer * (size_t)batch + (size_t)(m0 + m)) * (size_t)dimN + (size_t)pe] = s * projScale;
                }
            }
        }
    }
}

// Tile sizes of ple_proj_wmma_kernel: NT weight rows, MT position rows, KT k-step; LDK/LDN are halves per staged row (tile + pad).
#define MG_PLE_WMMA_NT 64
#define MG_PLE_WMMA_MT 64
#define MG_PLE_WMMA_KT 32
#define MG_PLE_WMMA_LDK 40   // halves per staged activation row (32 + pad)
#define MG_PLE_WMMA_LDN 72   // halves per staged weight k-row (64 + pad)

// Matrix-unit variant of ple_proj_gemv_kernel for prefill tiles: fp16 staged tiles, fp32 accumulate on simdgroup matrices.
// inA: [batch, dimK] f32 read; projW: [dimM*dimN, dimK] f32 read; out: [dimM, batch, dimN] f32 write; dStatePtr: runtime state, word 3 = active batch size (null = 1); pDimM: layer count; pDimN: pleDim; pDimK: hiddenDim; projScale: output scale.
// Launch: 2D, (ceil(dimM*dimN / 64), 8) threadgroups of 256 threads (8 simdgroups); a threadgroup covers 64 weight rows x 64 position rows, grid.y strides the position rows.
kernel void ple_proj_wmma_kernel(
    device const float* inA [[buffer(0)]],
    device const float* projW [[buffer(1)]],
    device float* out [[buffer(2)]],
    device atomic_uint* dStatePtr [[buffer(3)]],
    constant uint32_t& pDimM [[buffer(4)]],
    constant uint32_t& pDimN [[buffer(5)]],
    constant uint32_t& pDimK [[buffer(6)]],
    constant float& projScale [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgDim [[threadgroups_per_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) { const uint tid = tid__v.x;
    threadgroup half sx[MG_PLE_WMMA_MT * MG_PLE_WMMA_LDK];          // [m][k]
    threadgroup half sw[MG_PLE_WMMA_KT * MG_PLE_WMMA_LDN];          // [k][n]
    threadgroup float stage[8 * 64];                        // one 8x8 fp32 tile per simdgroup

    const int dimM = (int)pDimM, dimN = (int)pDimN, dimK = (int)pDimK;
    const int batch = dStatePtr ? (int)atomic_load_explicit(dStatePtr + 3, memory_order_relaxed) : 1;
    const int totalN = dimM * dimN;
    const int nBase = (int)tgp.x * MG_PLE_WMMA_NT;

    for (int mBase = (int)tgp.y * MG_PLE_WMMA_MT; mBase < batch; mBase += (int)tgDim.y * MG_PLE_WMMA_MT) {
        simdgroup_float8x8 acc[8];
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < dimK; k0 += MG_PLE_WMMA_KT) {
            // stage the activation tile [64 m][32 k] and the weight tile [32 k][64 n] (zero padded past the edges)
            for (int idx = (int)tid; idx < MG_PLE_WMMA_MT * MG_PLE_WMMA_KT; idx += 256) {
                const int row = idx / MG_PLE_WMMA_KT, kk = idx % MG_PLE_WMMA_KT;
                const int m = mBase + row, n = nBase + row, k = k0 + kk;
                float xv = (m < batch && k < dimK) ? inA[(size_t)m * (size_t)dimK + k] : 0.0f;
                float wv = (n < totalN && k < dimK) ? projW[(size_t)n * (size_t)dimK + k] : 0.0f;
                sx[row * MG_PLE_WMMA_LDK + kk] = (half)xv;
                sw[kk * MG_PLE_WMMA_LDN + row] = (half)wv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (int ik = 0; ik < MG_PLE_WMMA_KT / 8; ik++) {
                simdgroup_half8x8 fA;
                simdgroup_load(fA, sx + (sg * 8) * MG_PLE_WMMA_LDK + ik * 8, MG_PLE_WMMA_LDK);
#pragma unroll
                for (int nb = 0; nb < 8; nb++) {
                    simdgroup_half8x8 fW;
                    simdgroup_load(fW, sw + (ik * 8) * MG_PLE_WMMA_LDN + nb * 8, MG_PLE_WMMA_LDN);
                    simdgroup_multiply_accumulate(acc[nb], fA, fW, acc[nb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // epilogue: every 8x8 accumulator goes through a per-simdgroup scratch tile so the scatter into the
        // [layer][position][pleDim] layout is bounds-checked per element (pleDim need not be a multiple of 8)
        threadgroup float* my = stage + sg * 64;
        for (int nb = 0; nb < 8; nb++) {
            simdgroup_store(acc[nb], my, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = (int)lane; e < 64; e += 32) {
                const int m = mBase + (int)sg * 8 + e / 8;
                const int n = nBase + nb * 8 + e % 8;
                if (m < batch && n < totalN) {
                    const int layer = n / dimN, pe = n - layer * dimN;
                    out[((size_t)layer * (size_t)batch + (size_t)m) * (size_t)dimN + (size_t)pe] = my[e] * projScale;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Token-embedding value of one element of token curTok's per-layer embedding row; decoder by qType: 2/12 Q4_K, 6/13 Q5_K, 4/14 Q6_K, 3/8 Q8_0, 5/30 BF16, 1 FP16, else FP32.
// pleEmbdPtr: embedding table bytes; flags: low byte = qType; curTok: token id; globalElem: element index within the row; totalElements: elements per row.
// Per-thread helper, no launch geometry.
inline float mg_ple_tok_value(device const uchar* pleEmbdPtr, uint flags, int curTok, int globalElem, int totalElements) {
    float tokVal = 0.0f;
    uint qType = flags & 0xFF;
    int numSB = (totalElements + 255) / 256;
    uint sb = (uint)globalElem / 256;
    uint l = (uint)globalElem % 256;
    if (qType == 2 || qType == 12) {
        device const uchar* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 144);
        tokVal = mg_q4k_weight(rowPtr + sb * 144, (int)l);
    } else if (qType == 6 || qType == 13) {
        device const uchar* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 176);
        tokVal = mg_q5k_weight(rowPtr + sb * 176, (int)l);
    } else if (qType == 4 || qType == 14) {
        device const uchar* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 210);
        tokVal = mg_q6k_weight(rowPtr + sb * 210, (int)l);
    } else if (qType == 3 || qType == 8) { // Q8_0: rows of totalElements/32 blocks of 34 B (fp16 scale + 32 int8); totalElements is a multiple of 32 (UNTESTED on hardware)
        device const uchar* bp = pleEmbdPtr + (size_t)curTok * (size_t)(totalElements / 32) * 34 + (size_t)(globalElem / 32) * 34;
        tokVal = float(as_type<char>(bp[2 + (globalElem % 32)])) * float(as_type<half>((ushort)((ushort)bp[0] | ((ushort)bp[1] << 8))));
    } else if (qType == 5 || qType == 30) {
        device const ushort* rowPtr = (device const ushort*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
        uint u32 = (uint)rowPtr[globalElem] << 16;
        tokVal = as_type<float>(u32);
    } else if (qType == 1) {
        device const half* rowPtr = (device const half*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
        tokVal = float(rowPtr[globalElem]);
    } else {
        device const float* rowPtr = (device const float*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
        tokVal = rowPtr[globalElem];
    }
    return tokVal;
}

// Finishes the PLE slice per (layer, position): RMS-normalises the projection, scales by gamma, adds the sqrt(dimN)-scaled token embedding, multiplies by 1/sqrt(2).
// tokIds: [batch] i32 read (null = token 0); pleEmbdPtr: token-embedding table bytes (null = none); pleProjNormPtr: [dimN] f32 gamma (null = 1); out: [dimM, batch, dimN] f32 read/write in place; dStatePtr: runtime state, word 3 = active batch size (null = 1); pDimM: layer count; pDimN: pleDim; flags: low byte = embedding qType.
// Launch: 2D, (dimM, 16) threadgroups of 256 threads; threadgroup (layer, y) walks positions y, y+16, ...
kernel void ple_finish_kernel(
    device const int* tokIds [[buffer(0)]],
    device const uchar* pleEmbdPtr [[buffer(1)]],
    device const float* pleProjNormPtr [[buffer(2)]],
    device float* out [[buffer(3)]],
    device atomic_uint* dStatePtr [[buffer(4)]],
    constant uint32_t& pDimM [[buffer(5)]],
    constant uint32_t& pDimN [[buffer(6)]],
    constant uint32_t& flags [[buffer(7)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint2 tgDim [[threadgroups_per_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]],
    uint2 tgSize__v [[threads_per_threadgroup]]
) { const uint tid = tid__v.x; const uint tgSize = tgSize__v.x;
    threadgroup float sRed[32];
    const int dimM = (int)pDimM, dimN = (int)pDimN;
    const int batch = dStatePtr ? (int)atomic_load_explicit(dStatePtr + 3, memory_order_relaxed) : 1;
    const int totalElements = dimM * dimN;
    const float invSqrt2 = 0.7071067811865475f;
    const float tokScale = sqrt((float)dimN);
    const int layer = (int)tgp.x;
    const uint nSg = (tgSize + 31u) / 32u;
    for (int tokIdx = (int)tgp.y; tokIdx < batch; tokIdx += (int)tgDim.y) {
        int curTok = (tokIds != nullptr) ? tokIds[tokIdx] : 0;
        if (curTok < 0 || curTok >= 262144) curTok = 0;
        device float* slice = out + ((size_t)layer * (size_t)batch + (size_t)tokIdx) * (size_t)dimN;
        float sumSq = 0.0f;
        for (int pe = (int)tid; pe < dimN; pe += (int)tgSize) {
            float v = slice[pe];
            sumSq += v * v;
        }
        sumSq = simd_sum(sumSq);
        if ((tid & 31u) == 0u) sRed[tid >> 5] = sumSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (uint w = 0; w < nSg; w++) total += sRed[w];
        const float invScale = rsqrt(total / (float)dimN + 1e-6f);
        for (int pe = (int)tid; pe < dimN; pe += (int)tgSize) {
            int globalElem = layer * dimN + pe;
            float gamma = (pleProjNormPtr != nullptr) ? pleProjNormPtr[pe] : 1.0f;
            float normedProj = slice[pe] * invScale * gamma;
            float tokVal = 0.0f;
            if (pleEmbdPtr != nullptr) tokVal = mg_ple_tok_value(pleEmbdPtr, flags, curTok, globalElem, totalElements);
            slice[pe] = (normedProj + tokVal * tokScale) * invSqrt2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
