#ifndef PLE_GEMV_HIP
#define PLE_GEMV_HIP

#include "common.hip"

// Rows (positions) handled per pass over the projection; every weight element is fanned out to up to this many rows.
#define MG_PLE_GEMV_MAXM 16

// Gemma-4 per-layer-embedding projection for a few rows: out[layer][m][pe] = projScale * sum_k inA[m][k] * projW[layer*dimN + pe][k].
// inA: [batch, dimK] f32 read; projW: [dimM*dimN, dimK] f32 read, streamed once per 16 rows; out: [dimM, batch, dimN] f32 write; dStatePtr: runtime state, word 3 = active batch size (null = 1); pDimM: layer count; pDimN: pleDim; pDimK: hiddenDim; pProjScale: output scale.
// Launch: 1D, one wave per weight row (grid-stride over dimM*dimN rows), float4 loads when dimK % 4 == 0. ICB-only: scalars are const T* p<Name>.
extern "C" __global__ void ple_proj_gemv_icb_kernel(
    const float* inA, const float* projW, float* out, const unsigned int* dStatePtr,
    const unsigned int* pDimM, const unsigned int* pDimN, const unsigned int* pDimK, const float* pProjScale
) {
    const int dimM = (int)*pDimM, dimN = (int)*pDimN, dimK = (int)*pDimK;
    const float projScale = *pProjScale;
    const int batch = dStatePtr ? (int)(((const volatile unsigned int*)dStatePtr)[3]) : 1;
    const int totalN = dimM * dimN;
    const unsigned lane = threadIdx.x % warpSize;
    const unsigned wavesPerBlock = blockDim.x / warpSize;
    const unsigned gSg = blockIdx.x * wavesPerBlock + threadIdx.x / warpSize;
    const unsigned nSg = gridDim.x * wavesPerBlock;
    const bool vec4 = ((dimK & 3) == 0);
    for (int m0 = 0; m0 < batch; m0 += MG_PLE_GEMV_MAXM) {
        const int mc = (batch - m0) < MG_PLE_GEMV_MAXM ? (batch - m0) : MG_PLE_GEMV_MAXM;
        for (unsigned n = gSg; n < (unsigned)totalN; n += nSg) {
            const float* wr = projW + (size_t)n * (size_t)dimK;
            float acc[MG_PLE_GEMV_MAXM];
#pragma unroll
            for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) acc[m] = 0.0f;
            if (vec4) {
                const int step = (int)warpSize * 4;
                int k = (int)lane * 4;
                // Four weight float4s in flight per lane before their FMAs; per row the same additions in the same order
                // as one step at a time.
                for (; k + 3 * step < dimK; k += 4 * step) {
                    const float4 w0 = *(const float4*)(wr + k);
                    const float4 w1 = *(const float4*)(wr + k + step);
                    const float4 w2 = *(const float4*)(wr + k + 2 * step);
                    const float4 w3 = *(const float4*)(wr + k + 3 * step);
#pragma unroll
                    for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                        if (m < mc) {
                            const float* xr = inA + (size_t)(m0 + m) * (size_t)dimK + k;
                            const float4 x0 = *(const float4*)(xr);
                            const float4 x1 = *(const float4*)(xr + step);
                            const float4 x2 = *(const float4*)(xr + 2 * step);
                            const float4 x3 = *(const float4*)(xr + 3 * step);
                            acc[m] += (w0.x * x0.x + w0.y * x0.y) + (w0.z * x0.z + w0.w * x0.w);
                            acc[m] += (w1.x * x1.x + w1.y * x1.y) + (w1.z * x1.z + w1.w * x1.w);
                            acc[m] += (w2.x * x2.x + w2.y * x2.y) + (w2.z * x2.z + w2.w * x2.w);
                            acc[m] += (w3.x * x3.x + w3.y * x3.y) + (w3.z * x3.z + w3.w * x3.w);
                        }
                    }
                }
                for (; k < dimK; k += step) {
                    const float4 w = *(const float4*)(wr + k);
#pragma unroll
                    for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                        if (m < mc) {
                            const float4 x = *(const float4*)(inA + (size_t)(m0 + m) * (size_t)dimK + k);
                            acc[m] += (w.x * x.x + w.y * x.y) + (w.z * x.z + w.w * x.w);
                        }
                    }
                }
            } else {
                for (int k = (int)lane; k < dimK; k += (int)warpSize) {
                    const float w = wr[k];
#pragma unroll
                    for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                        if (m < mc) acc[m] += w * inA[(size_t)(m0 + m) * (size_t)dimK + k];
                    }
                }
            }
            const int layer = (int)(n / (unsigned)dimN), pe = (int)(n - (unsigned)layer * (unsigned)dimN);
#pragma unroll
            for (int m = 0; m < MG_PLE_GEMV_MAXM; ++m) {
                if (m < mc) {
                    const float s = mg_warp_reduce_sum(acc[m]);
                    if (lane == 0u) out[((size_t)layer * (size_t)batch + (size_t)(m0 + m)) * (size_t)dimN + (size_t)pe] = s * projScale;
                }
            }
        }
    }
}

#endif // PLE_GEMV_HIP
