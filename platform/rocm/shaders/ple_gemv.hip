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
#pragma unroll 4
                for (int k = (int)lane * 4; k < dimK; k += (int)warpSize * 4) {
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
