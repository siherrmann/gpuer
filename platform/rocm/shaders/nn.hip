#ifndef NN_HIP
#define NN_HIP

#include "common.hip"


// Residual add with a scaled second operand: out[id] = inA[id] + inB[id] * scaleB.
// inA, inB: [dim] f32 read; out: [dim] f32 write; dim: element count; scaleB: factor on inB; id: global thread index.
// Launch: 1D, at least dim threads.
__device__ __forceinline__ void mg_add_residual_op(
    const float* inA,
    const float* inB,
    float* out,
    int dim,
    float scaleB,
    int id
) {
    if (id < dim) {
        out[id] = inA[id] + inB[id] * scaleB;
    }
}

// Scaled add out = inA + inB * scaleB (eager launch); out may alias inA, which makes it the in-place accumulation dst += alpha * src.
// inA, inB: [dim] f32 read; out: [dim] f32 write; dim: element count; scaleB: factor on inB.
// Launch: 1D, any grid size, 256 threads per block (grid-stride).
extern "C" __global__ void add_scaled_kernel(
    const float* inA,
    const float* inB,
    float* out,
    int dim,
    float scaleB
) {
    int n = dim;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < n; id += gridDim.x * blockDim.x) mg_add_residual_op(inA, inB, out, n, scaleB, id);
}

// ICB twin of add_scaled_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA, inB: [dim] f32 read; out: [dim] f32 write; pDim: element count; pScaleB: factor on inB.
// Launch: 1D, any grid size, 256 threads per block (grid-stride).
extern "C" __global__ void add_scaled_icb_kernel(
    const float* inA,
    const float* inB,
    float* out,
    const int* pDim,
    const float* pScaleB
) {
    int n = *pDim;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < n; id += gridDim.x * blockDim.x) mg_add_residual_op(inA, inB, out, n, *pScaleB, id);
}

// Element-wise product: C[id] = A[id] * B[id].
// A, B: [numElements] f32 read; C: [numElements] f32 write; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_elementwise_mul_op(
    const float* A,
    const float* B,
    float* C,
    int numElements,
    int id
) {
    if (id < numElements) {
        C[id] = A[id] * B[id];
    }
}

// Element-wise product (eager launch).
// A, B: [numElements] f32 read; C: [numElements] f32 write; numElements: element count.
// Launch: 1D, any grid size, 256 threads per block (grid-stride).
extern "C" __global__ void mul_kernel(
    const float* A,
    const float* B,
    float* C,
    int numElements
) {
    int n = numElements;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < n; id += gridDim.x * blockDim.x) mg_elementwise_mul_op(A, B, C, n, id);
}

// ICB twin of mul_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// A, B: [numElements] f32 read; C: [numElements] f32 write; pNumElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void mul_icb_kernel(
    const float* A,
    const float* B,
    float* C,
    const int* pNumElements
) {
    int n = *pNumElements;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        mg_elementwise_mul_op(A, B, C, n, i);
    }
}

// Element-wise sum: C[id] = A[id] + B[id].
// A, B: [numElements] f32 read; C: [numElements] f32 write; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_elementwise_add_op(
    const float* A,
    const float* B,
    float* C,
    int numElements,
    int id
) {
    if (id < numElements) {
        C[id] = A[id] + B[id];
    }
}

// Element-wise sum (eager launch).
// A, B: [numElements] f32 read; C: [numElements] f32 write; numElements: element count.
// Launch: 1D, any grid size, 256 threads per block (grid-stride).
extern "C" __global__ void add_kernel(
    const float* A,
    const float* B,
    float* C,
    int numElements
) {
    int n = numElements;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < n; id += gridDim.x * blockDim.x) mg_elementwise_add_op(A, B, C, n, id);
}

// ICB twin of add_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// A, B: [numElements] f32 read; C: [numElements] f32 write; pNumElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void add_icb_kernel(
    const float* A,
    const float* B,
    float* C,
    const int* pNumElements
) {
    int n = *pNumElements;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        mg_elementwise_add_op(A, B, C, n, i);
    }
}

// Scales an array: out[id] = in[id] * factor.
// in: [numElements] f32 read; out: [numElements] f32 write; factor: multiplier; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_scale_op(
    const float* in,
    float* out,
    float factor,
    int numElements,
    int id
) {
    if (id < numElements) {
        out[id] = in[id] * factor;
    }
}

// Scales an array by a constant (eager launch); out may alias in.
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; factor: multiplier.
// Launch: 1D, any grid size, 256 threads per block (grid-stride).
extern "C" __global__ void scale_kernel(
    const float* in,
    float* out,
    int numElements,
    float factor
) {
    int n = numElements;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < n; id += gridDim.x * blockDim.x) mg_scale_op(in, out, factor, n, id);
}

// ICB twin of scale_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [numElements] f32 read; out: [numElements] f32 write; pNumElements: element count; pFactor: multiplier.
// Launch: 1D, any grid size, 256 threads per block (grid-stride).
extern "C" __global__ void scale_icb_kernel(
    const float* in,
    float* out,
    const int* pNumElements,
    const float* pFactor
) {
    int n = *pNumElements;
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < n; id += gridDim.x * blockDim.x) mg_scale_op(in, out, *pFactor, n, id);
}

// Scales each row of a matrix by its own factor: out[r][c] = in[r][c] * scale[r] (folds a per-channel LayerScale into the producing weight).
// in: [rows, cols] f32 read; scale: [rows] f32 read; out: [rows, cols] f32 write; rows, cols: shape.
// Launch: 1D grid-stride loop, any grid size.
extern "C" __global__ void row_scale_kernel(
    const float* in,
    const float* scale,
    float* out,
    int rows,
    int cols
) {
    unsigned int total = (unsigned int)rows * (unsigned int)cols;
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        out[i] = in[i] * scale[i / (unsigned int)cols];
    }
}

// Adds a per-column bias: out[r][c] = in[r][c] + bias[c].
// in: [numRows, numCols] f32 read; bias: [numCols] f32 read; out: [numRows, numCols] f32 write; numRows, numCols: shape; r, c: thread row and column.
// Launch: 2D grid covering numRows x numCols; x = row, y = column.
__device__ __forceinline__ void mg_bias_add_op(
    const float* in,
    const float* bias,
    float* out,
    int numRows,
    int numCols,
    int r,
    int c
) {
    if (r < numRows && c < numCols) {
        out[r * numCols + c] = in[r * numCols + c] + bias[c];
    }
}

// Adds a per-column bias (eager launch).
// in: [numRows, numCols] f32 read; bias: [numCols] f32 read; out: [numRows, numCols] f32 write; numRows, numCols: shape.
// Launch: 2D grid covering numRows x numCols; x = row, y = column.
extern "C" __global__ void bias_add_kernel(
    const float* in,
    const float* bias,
    float* out,
    int numRows,
    int numCols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    mg_bias_add_op(in, bias, out, numRows, numCols, r, c);
}

// ICB twin of bias_add_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [numRows, numCols] f32 read; bias: [numCols] f32 read; out: [numRows, numCols] f32 write; pNumRows, pNumCols: shape.
// Launch: 2D grid covering numRows x numCols; x = row, y = column.
extern "C" __global__ void bias_add_icb_kernel(
    const float* in,
    const float* bias,
    float* out,
    const int* pNumRows,
    const int* pNumCols
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    mg_bias_add_op(in, bias, out, *pNumRows, *pNumCols, r, c);
}

// Adds a per-channel bias to an NCHW tensor: out[i] = in[i] + bias[(i / spatial) % channels].
// in: [batch, channels, spatial] f32 read; bias: [channels] f32 read; out: same shape f32 write; batch, channels, spatial: shape; id: global thread index.
// Launch: 1D, at least batch*channels*spatial threads.
__device__ __forceinline__ void mg_bias_add_nchw_op(
    const float* in,
    const float* bias,
    float* out,
    int batch,
    int channels,
    int spatial,
    int id
) {
    int total = batch * channels * spatial;
    if (id < total) {
        int c = (id / spatial) % channels;
        out[id] = in[id] + bias[c];
    }
}

// Per-channel bias add on an NCHW tensor (eager launch).
// in: [batch, channels, spatial] f32 read; bias: [channels] f32 read; out: same shape f32 write; batch, channels, spatial: shape.
// Launch: 1D, at least batch*channels*spatial threads, 256 threads per block.
extern "C" __global__ void bias_add_nchw_kernel(
    const float* in,
    const float* bias,
    float* out,
    int batch,
    int channels,
    int spatial
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_bias_add_nchw_op(in, bias, out, batch, channels, spatial, id);
}

// ICB twin of bias_add_nchw_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [batch, channels, spatial] f32 read; bias: [channels] f32 read; out: same shape f32 write; pBatch, pChannels, pSpatial: shape.
// Launch: 1D, at least batch*channels*spatial threads, 256 threads per block.
extern "C" __global__ void bias_add_nchw_icb_kernel(
    const float* in,
    const float* bias,
    float* out,
    const int* pBatch,
    const int* pChannels,
    const int* pSpatial
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_bias_add_nchw_op(in, bias, out, *pBatch, *pChannels, *pSpatial, id);
}

// Inference BatchNorm1d over [channels, length]: out = (in - mean) / sqrt(var + eps) * gamma + beta.
// in: [channels, length] f32 read; gamma, beta, mean, var: [channels] f32 read; out: [channels, length] f32 write; channels, length: shape; eps: epsilon; id: global thread index.
// Launch: 1D, at least channels*length threads.
__device__ __forceinline__ void mg_batch_norm1d_op(
    const float* in,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    float* out,
    int channels,
    int length,
    float eps,
    int id
) {
    int total = channels * length;
    if (id < total) {
        int c = id / length;
        float invStd = rsqrtf(var[c] + eps);
        out[id] = (in[id] - mean[c]) * invStd * gamma[c] + beta[c];
    }
}

// Inference BatchNorm1d (eager launch).
// in: [channels, length] f32 read; gamma, beta, mean, var: [channels] f32 read; out: [channels, length] f32 write; channels, length: shape; eps: epsilon.
// Launch: 1D, at least channels*length threads, 256 threads per block.
extern "C" __global__ void batchnorm1d_kernel(
    const float* in,
    const float* gamma,
    const float* beta,
    const float* mean,
    const float* var,
    float* out,
    int channels,
    int length,
    float eps
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_batch_norm1d_op(in, gamma, beta, mean, var, out, channels, length, eps, id);
}

// Element-wise square root: out[id] = sqrt(in[id]).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_sqrt_op(
    const float* in,
    float* out,
    int numElements,
    int id
) {
    if (id < numElements) {
        out[id] = sqrtf(in[id]);
    }
}

// Element-wise square root (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void sqrt_kernel(
    const float* in,
    float* out,
    int numElements
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_sqrt_op(in, out, numElements, id);
}

// Element-wise exponential: out[id] = exp(in[id]).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_exp_op(
    const float* in,
    float* out,
    int numElements,
    int id
) {
    if (id < numElements) {
        out[id] = expf(in[id]);
    }
}

// Element-wise exponential (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void exp_kernel(
    const float* in,
    float* out,
    int numElements
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_exp_op(in, out, numElements, id);
}

// Log with an additive floor, the log-mel step of the audio front ends: out[id] = log(in[id] + floorVal).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; floorVal: value added before the log (e.g. 1e-3); id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_log_epsilon_op(
    const float* in,
    float* out,
    int numElements,
    float floorVal,
    int id
) {
    if (id < numElements) {
        out[id] = logf(in[id] + floorVal);
    }
}

// Element-wise log(x + floorVal) (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; floorVal: value added before the log.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void log_epsilon_kernel(
    const float* in,
    float* out,
    int numElements,
    float floorVal
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_log_epsilon_op(in, out, numElements, floorVal, id);
}

// Clamps each element: out[id] = clamp(in[id], minVal, maxVal).
// in: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; minVal, maxVal: bounds; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_clamp_op(
    const float* in,
    float* out,
    int numElements,
    float minVal,
    float maxVal,
    int id
) {
    if (id < numElements) {
        out[id] = fminf(fmaxf(in[id], minVal), maxVal);
    }
}

// Element-wise clamp to [minVal, maxVal] (eager launch).
// in: [numElements] f32 read; out: [numElements] f32 write; minVal, maxVal: bounds; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void clamp_kernel(
    const float* in,
    float* out,
    float minVal,
    float maxVal,
    int numElements
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_clamp_op(in, out, numElements, minVal, maxVal, id);
}

// ICB twin of clamp_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [numElements] f32 read; out: [numElements] f32 write; pMinVal, pMaxVal: bounds; pNumElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void clamp_icb_kernel(
    const float* in,
    float* out,
    const float* pMinVal,
    const float* pMaxVal,
    const int* pNumElements
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_clamp_op(in, out, *pNumElements, *pMinVal, *pMaxVal, id);
}

// Output channels computed per thread by mg_conv2d_octiled_op; core/engine/compile.compileConv2D sizes its grid for this tiling.
#define MG_CONV_OC_TILE 8

// Output-channel-tiled 2D convolution (NCHW): each thread owns MG_CONV_OC_TILE consecutive output channels, so every input float4 is loaded once and reused across all of them (cuts input traffic by ~MG_CONV_OC_TILE x; same math as one output per thread).
// in: [batch, inChan, inH, inW] f32 read; weight: [outChan, inChan, kH, kW] f32 read; bias: [outChan] f32 read or null; out: [batch, outChan, outH, outW] f32 write; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry (stride s, padding p); ow, oh, idz: output column, row and batch*channel-tile index.
// Launch: 3D grid; x = output column, y = output row, z = batch * ceil(outChan / MG_CONV_OC_TILE) + channel tile; core/engine/compile.compileConv2D writes its grid for this tiling.
__device__ __forceinline__ void mg_conv2d_octiled_op(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int batch,
    int inChan,
    int outChan,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int ow,
    int oh,
    int idz
) {
    int outW = (inW - kW + 2 * pW) / sW + 1;
    int outH = (inH - kH + 2 * pH) / sH + 1;

    int ocTiles = (outChan + MG_CONV_OC_TILE - 1) / MG_CONV_OC_TILE;
    int b = idz / ocTiles;
    int ocBase = (idz % ocTiles) * MG_CONV_OC_TILE;

    if (ow >= outW || oh >= outH || b >= batch || ocBase >= outChan) return;

    int ocCount = MG_CONV_OC_TILE;
    if (outChan - ocBase < ocCount) ocCount = outChan - ocBase;

    float val[MG_CONV_OC_TILE];
    for (int t = 0; t < MG_CONV_OC_TILE; t++) {
        val[t] = (bias && t < ocCount) ? bias[ocBase + t] : 0.0f;
    }

    int inHW = inH * inW;
    int kHW = kH * kW;
    int bInChan = b * inChan;
    int ocStrideW = inChan * kHW;

    if ((inChan % 4) == 0) {
        int inChan4 = inChan / 4;
        for (int kh = 0; kh < kH; kh++) {
            int ih = oh * sH - pH + kh;
            if (ih < 0 || ih >= inH) continue;
            int ihInW = ih * inW;
            for (int kw = 0; kw < kW; kw++) {
                int iw = ow * sW - pW + kw;
                if (iw < 0 || iw >= inW) continue;
                int spatialIn = ihInW + iw;
                int khKW_kw = kh * kW + kw;

                for (int ic4 = 0; ic4 < inChan4; ic4++) {
                    int ic = ic4 * 4;
                    int inIdx = (bInChan + ic) * inHW + spatialIn;
                    float4 inV = make_float4(in[inIdx], in[inIdx + inHW], in[inIdx + 2 * inHW], in[inIdx + 3 * inHW]);
                    int wBase = ocBase * ocStrideW + (ic * kHW) + khKW_kw;
                    for (int t = 0; t < ocCount; t++) {
                        int wIdx = wBase + t * ocStrideW;
                        float4 wV = make_float4(weight[wIdx], weight[wIdx + kHW], weight[wIdx + 2 * kHW], weight[wIdx + 3 * kHW]);
                        val[t] += inV.x * wV.x + inV.y * wV.y + inV.z * wV.z + inV.w * wV.w;
                    }
                }
            }
        }
    } else {
        for (int kh = 0; kh < kH; kh++) {
            int ih = oh * sH - pH + kh;
            if (ih < 0 || ih >= inH) continue;
            for (int kw = 0; kw < kW; kw++) {
                int iw = ow * sW - pW + kw;
                if (iw < 0 || iw >= inW) continue;
                int khKW_kw = kh * kW + kw;
                for (int ic = 0; ic < inChan; ic++) {
                    int inIdx = ((bInChan + ic) * inH + ih) * inW + iw;
                    float inVal = in[inIdx];
                    int wBase = ocBase * ocStrideW + ic * kHW + khKW_kw;
                    for (int t = 0; t < ocCount; t++) {
                        val[t] += inVal * weight[wBase + t * ocStrideW];
                    }
                }
            }
        }
    }

    for (int t = 0; t < ocCount; t++) {
        int outIdx = ((b * outChan + ocBase + t) * outH + oh) * outW + ow;
        out[outIdx] = val[t];
    }
}

// 2D convolution (eager launch), the same output-channel-tiled reduction as conv2d_icb_kernel, so an eager convolution and a compiled one, split or not, give bit-identical outputs.
// in, weight, bias, out: as mg_conv2d_octiled_op; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry.
// Launch: 3D grid of (8, 8, 4) blocks; x = output column, y = output row, z = batch * ceil(outChan / MG_CONV_OC_TILE) + channel tile.
extern "C" __global__ void conv2d_kernel(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int batch,
    int inChan,
    int outChan,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW
) {
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    mg_conv2d_octiled_op(in, weight, bias, out, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW, ow, oh, idz);
}

// ICB twin of conv2d_kernel (mg_conv2d_octiled_op), which core/engine/compile.compileConv2D's grid assumes. Scalars are const T* p<Name>.
// in, weight, bias, out: as mg_conv2d_octiled_op; pBatch, pInChan, pOutChan, pInH, pInW, pKH, pKW, pSH, pSW, pH, pW: conv geometry.
// Launch: 3D grid; x = output column, y = output row, z = batch * ceil(outChan / MG_CONV_OC_TILE) + channel tile.
extern "C" __global__ void conv2d_icb_kernel(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    const int* pBatch,
    const int* pInChan,
    const int* pOutChan,
    const int* pInH,
    const int* pInW,
    const int* pKH,
    const int* pKW,
    const int* pSH,
    const int* pSW,
    const int* pH,
    const int* pW
) {
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int idz = blockIdx.z * blockDim.z + threadIdx.z;
    mg_conv2d_octiled_op(in, weight, bias, out, *pBatch, *pInChan, *pOutChan, *pInH, *pInW, *pKH, *pKW, *pSH, *pSW, *pH, *pW, ow, oh, idz);
}

// Depthwise 2D convolution (NCHW), one thread per output element with asymmetric top/left padding.
// in: [channels, inH, inW] f32 read; weight: [channels, kH, kW] f32 read; bias: [channels] f32 read or null; out: [channels, outH, outW] f32 write; channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW: geometry; ow, oh, c: output column, row and channel.
// Launch: 3D grid; x = output column, y = output row, z = channel.
__device__ __forceinline__ void mg_depthwise_conv2d_op(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int channels,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int padTop,
    int padLeft,
    int outH,
    int outW,
    int ow,
    int oh,
    int c
) {
    if (ow >= outW || oh >= outH || c >= channels) return;

    float val = bias ? bias[c] : 0.0f;

    int inHW = inH * inW;
    int kHW = kH * kW;
    int inBase = c * inHW;
    int wBase = c * kHW;

    for (int kh = 0; kh < kH; kh++) {
        int ih = oh * sH - padTop + kh;
        if (ih < 0 || ih >= inH) continue;
        for (int kw = 0; kw < kW; kw++) {
            int iw = ow * sW - padLeft + kw;
            if (iw < 0 || iw >= inW) continue;
            val += in[inBase + ih * inW + iw] * weight[wBase + kh * kW + kw];
        }
    }

    out[(c * outH + oh) * outW + ow] = val;
}

// Depthwise 2D convolution (eager launch).
// in, weight, bias, out: as mg_depthwise_conv2d_op; channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW: geometry.
// Launch: 3D grid; x = output column, y = output row, z = channel.
extern "C" __global__ void depthwise_conv2d_kernel(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int channels,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int padTop,
    int padLeft,
    int outH,
    int outW
) {
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;
    mg_depthwise_conv2d_op(in, weight, bias, out, channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW, ow, oh, c);
}

// 1D convolution without padding (Mimi / SEANet audio codec convs keep their own streaming left context, so a pad here would double up with it); grouped and dilated.
// in: [inChan, inT] f32 read; weight: [outChan, inChan/groups, kernelSize] f32 read; bias: [outChan] f32 read or null; out: [outChan, outT] f32 write; inChan, outChan, inT, kernelSize, stride, dilation, groups, outT: geometry; t, oc: output time step and channel.
// Launch: 2D grid; x = output time step, y = output channel.
__device__ __forceinline__ void mg_conv1d_op(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int inChan,
    int outChan,
    int inT,
    int kernelSize,
    int stride,
    int dilation,
    int groups,
    int outT,
    int t,
    int oc
) {
    if (t >= outT || oc >= outChan) return;

    int icPerGroup = inChan / groups;
    int ocPerGroup = outChan / groups;
    int g = (ocPerGroup > 0) ? (oc / ocPerGroup) : 0;
    int icStart = g * icPerGroup;

    float val = bias ? bias[oc] : 0.0f;
    int wBase = oc * icPerGroup * kernelSize;

    for (int k = 0; k < kernelSize; k++) {
        int ti = t * stride + k * dilation;
        if (ti < 0 || ti >= inT) continue;
        const float* ip = in + icStart * inT + ti;
        const float* wp = weight + wBase + k;
        int icl = 0;
        // Eight input / weight pairs loaded before their FMAs (one pair in flight made the channel walk latency bound);
        // the products are added in the same channel order.
        for (; icl + 8 <= icPerGroup; icl += 8) {
            float x[8], w[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                x[u] = ip[(icl + u) * inT];
                w[u] = wp[(icl + u) * kernelSize];
            }
#pragma unroll
            for (int u = 0; u < 8; u++) val += x[u] * w[u];
        }
        for (; icl < icPerGroup; icl++) {
            val += ip[icl * inT] * wp[icl * kernelSize];
        }
    }
    out[oc * outT + t] = val;
}

// 1D convolution (eager launch).
// in, weight, bias, out: as mg_conv1d_op; inChan, outChan, inT, kernelSize, stride, dilation, groups, outT: geometry.
// Launch: 2D grid; x = output time step, y = output channel.
extern "C" __global__ void conv1d_kernel(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int inChan,
    int outChan,
    int inT,
    int kernelSize,
    int stride,
    int dilation,
    int groups,
    int outT
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y * blockDim.y + threadIdx.y;
    mg_conv1d_op(in, weight, bias, out, inChan, outChan, inT, kernelSize, stride, dilation, groups, outT, t, oc);
}

// 1D transposed convolution without padding (see mg_conv1d_op); grouped.
// in: [inChan, inT] f32 read; weight: [inChan, outChan/groups, kernelSize] f32 read; bias: [outChan] f32 read or null; out: [outChan, outT] f32 write; inChan, outChan, inT, kernelSize, stride, groups, outT: geometry; t, oc: output time step and channel.
// Launch: 2D grid; x = output time step, y = output channel.
__device__ __forceinline__ void mg_conv_transpose1d_op(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int inChan,
    int outChan,
    int inT,
    int kernelSize,
    int stride,
    int groups,
    int outT,
    int t,
    int oc
) {
    if (t >= outT || oc >= outChan) return;

    int icPerGroup = inChan / groups;
    int ocPerGroup = outChan / groups;
    int g = (ocPerGroup > 0) ? (oc / ocPerGroup) : 0;
    int ocl = (ocPerGroup > 0) ? (oc % ocPerGroup) : 0;
    int icStart = g * icPerGroup;

    float val = bias ? bias[oc] : 0.0f;

    for (int k = 0; k < kernelSize; k++) {
        int d = t - k;
        if (d < 0) break;
        if (d % stride != 0) continue;
        int ti = d / stride;
        if (ti >= inT) continue;
        const float* ip = in + icStart * inT + ti;
        const float* wp = weight + (icStart * ocPerGroup + ocl) * kernelSize + k;
        const int wStride = ocPerGroup * kernelSize;
        int icl = 0;
        // Eight pairs in flight, same channel order (as mg_conv1d_op).
        for (; icl + 8 <= icPerGroup; icl += 8) {
            float x[8], w[8];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                x[u] = ip[(icl + u) * inT];
                w[u] = wp[(icl + u) * wStride];
            }
#pragma unroll
            for (int u = 0; u < 8; u++) val += x[u] * w[u];
        }
        for (; icl < icPerGroup; icl++) {
            val += ip[icl * inT] * wp[icl * wStride];
        }
    }
    out[oc * outT + t] = val;
}

// 1D transposed convolution (eager launch).
// in, weight, bias, out: as mg_conv_transpose1d_op; inChan, outChan, inT, kernelSize, stride, groups, outT: geometry.
// Launch: 2D grid; x = output time step, y = output channel.
extern "C" __global__ void conv_transpose1d_kernel(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int inChan,
    int outChan,
    int inT,
    int kernelSize,
    int stride,
    int groups,
    int outT
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y * blockDim.y + threadIdx.y;
    mg_conv_transpose1d_op(in, weight, bias, out, inChan, outChan, inT, kernelSize, stride, groups, outT, t, oc);
}

// 2D transposed convolution (NCHW), one thread per output element. ob = b*outChan + oc.
// in: [batch, inChan, inH, inW] f32 read; weight: [inChan, outChan, kH, kW] f32 read; bias: [outChan] f32 read or null; out: [batch, outChan, outH, outW] f32 write; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry (stride s, padding p); ox, oy, ob: output column, row and batch*channel index.
// Launch: 3D grid; x = output column, y = output row, z = batch*outChan + channel.
__device__ __forceinline__ void mg_conv_transpose2d_op(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int batch,
    int inChan,
    int outChan,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int ox,
    int oy,
    int ob
) {
    int outH = (inH - 1) * sH - 2 * pH + kH;
    int outW = (inW - 1) * sW - 2 * pW + kW;
    if (ox >= outW || oy >= outH || ob >= outChan * batch) return;

    int oc = ob % outChan;
    int b = ob / outChan;

    float sum = bias ? bias[oc] : 0.0f;
    for (int ic = 0; ic < inChan; ic++) {
        for (int kh = 0; kh < kH; kh++) {
            int num = oy + pH - kh;
            if (num < 0 || num % sH != 0) continue;
            int iy = num / sH;
            if (iy >= inH) continue;

            for (int kw = 0; kw < kW; kw++) {
                int numW = ox + pW - kw;
                if (numW < 0 || numW % sW != 0) continue;
                int ix = numW / sW;
                if (ix >= inW) continue;

                int inIdx = ((b * inChan + ic) * inH + iy) * inW + ix;
                int wIdx = ((ic * outChan + oc) * kH + kh) * kW + kw;
                sum += in[inIdx] * weight[wIdx];
            }
        }
    }
    int outIdx = ((b * outChan + oc) * outH + oy) * outW + ox;
    out[outIdx] = sum;
}

// 2D transposed convolution (eager launch).
// in, weight, bias, out: as mg_conv_transpose2d_op; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry.
// Launch: 3D grid; x = output column, y = output row, z = batch*outChan + channel.
extern "C" __global__ void conv_transpose2d_kernel(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    int batch,
    int inChan,
    int outChan,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int ob = blockIdx.z * blockDim.z + threadIdx.z;
    mg_conv_transpose2d_op(in, weight, bias, out, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW, ox, oy, ob);
}

// ICB twin of conv_transpose2d_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, weight, bias, out: as mg_conv_transpose2d_op; pBatch, pInChan, pOutChan, pInH, pInW, pKH, pKW, pSH, pSW, pH, pW: conv geometry.
// Launch: 3D grid; x = output column, y = output row, z = batch*outChan + channel.
extern "C" __global__ void conv_transpose2d_icb_kernel(
    const float* in,
    const float* weight,
    const float* bias,
    float* out,
    const int* pBatch,
    const int* pInChan,
    const int* pOutChan,
    const int* pInH,
    const int* pInW,
    const int* pKH,
    const int* pKW,
    const int* pSH,
    const int* pSW,
    const int* pH,
    const int* pW
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int ob = blockIdx.z * blockDim.z + threadIdx.z;
    mg_conv_transpose2d_op(in, weight, bias, out, *pBatch, *pInChan, *pOutChan, *pInH, *pInW, *pKH, *pKW, *pSH, *pSW, *pH, *pW, ox, oy, ob);
}

// 2D max or average pooling (NCHW), one thread per output element. ob = b*chanCount + channel.
// in: [batch, chanCount, inH, inW] f32 read; out: [batch, chanCount, outH, outW] f32 write; batch, chanCount, inH, inW, kH, kW, sH, sW, pH, pW: geometry (stride s, padding p); isMax: nonzero = max pooling, else average; ox, oy, ob: output column, row and batch*channel index.
// Launch: 3D grid; x = output column, y = output row, z = batch*chanCount + channel.
__device__ __forceinline__ void mg_pool2d_op(
    const float* in,
    float* out,
    int batch,
    int chanCount,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int isMax,
    int ox,
    int oy,
    int ob
) {
    int outW = (inW + 2 * pW - kW) / sW + 1;
    int outH = (inH + 2 * pH - kH) / sH + 1;
    if (ox >= outW || oy >= outH || ob >= chanCount * batch) return;

    int c = ob % chanCount;
    int b = ob / chanCount;

    float acc = isMax ? -1e30f : 0.0f;
    int count = 0;

    for (int kh = 0; kh < kH; kh++) {
        int iy = oy * sH - pH + kh;
        if (iy < 0 || iy >= inH) continue;
        for (int kw = 0; kw < kW; kw++) {
            int ix = ox * sW - pW + kw;
            if (ix < 0 || ix >= inW) continue;

            int inIdx = ((b * chanCount + c) * inH + iy) * inW + ix;
            float val = in[inIdx];
            if (isMax) {
                if (val > acc) acc = val;
            } else {
                acc += val;
                count++;
            }
        }
    }
    int outIdx = ((b * chanCount + c) * outH + oy) * outW + ox;
    out[outIdx] = isMax ? acc : (count > 0 ? (acc / (float)count) : 0.0f);
}

// 2D max / average pooling (eager launch).
// in, out: as mg_pool2d_op; batch, chanCount, inH, inW, kH, kW, sH, sW, pH, pW, isMax: geometry and mode.
// Launch: 3D grid; x = output column, y = output row, z = batch*chanCount + channel.
extern "C" __global__ void pool2d_kernel(
    const float* in,
    float* out,
    int batch,
    int chanCount,
    int inH,
    int inW,
    int kH,
    int kW,
    int sH,
    int sW,
    int pH,
    int pW,
    int isMax
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int ob = blockIdx.z * blockDim.z + threadIdx.z;
    mg_pool2d_op(in, out, batch, chanCount, inH, inW, kH, kW, sH, sW, pH, pW, isMax, ox, oy, ob);
}

// ICB twin of pool2d_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, out: as mg_pool2d_op; pBatch, pChanCount, pInH, pInW, pKH, pKW, pSH, pSW, pH, pW, pIsMax: geometry and mode.
// Launch: 3D grid; x = output column, y = output row, z = batch*chanCount + channel.
extern "C" __global__ void pool2d_icb_kernel(
    const float* in,
    float* out,
    const int* pBatch,
    const int* pChanCount,
    const int* pInH,
    const int* pInW,
    const int* pKH,
    const int* pKW,
    const int* pSH,
    const int* pSW,
    const int* pH,
    const int* pW,
    const int* pIsMax
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int ob = blockIdx.z * blockDim.z + threadIdx.z;
    mg_pool2d_op(in, out, *pBatch, *pChanCount, *pInH, *pInW, *pKH, *pKW, *pSH, *pSW, *pH, *pW, *pIsMax, ox, oy, ob);
}

// Concatenates two tensors along the inner dimension: out[o] = [A[o,:], B[o,:]].
// A: [outerDim, innerDimA] f32 read; B: [outerDim, innerDimB] f32 read; out: [outerDim, innerDimA + innerDimB] f32 write; outerDim, innerDimA, innerDimB: shape; id: global thread index.
// Launch: 1D, at least outerDim*(innerDimA + innerDimB) threads.
__device__ __forceinline__ void mg_concat_op(
    const float* A,
    const float* B,
    float* out,
    int outerDim,
    int innerDimA,
    int innerDimB,
    int id
) {
    int totalInner = innerDimA + innerDimB;
    int totalElements = outerDim * totalInner;
    if (id >= totalElements) return;

    int outer = id / totalInner;
    int inner = id % totalInner;

    if (inner < innerDimA) {
        out[id] = A[outer * innerDimA + inner];
    } else {
        out[id] = B[outer * innerDimB + (inner - innerDimA)];
    }
}

// Concatenation along the inner dimension (eager launch).
// A: [outerDim, innerDimA] f32 read; B: [outerDim, innerDimB] f32 read; out: [outerDim, innerDimA + innerDimB] f32 write; outerDim, innerDimA, innerDimB: shape.
// Launch: 1D, at least outerDim*(innerDimA + innerDimB) threads, 256 threads per block.
extern "C" __global__ void concat_kernel(
    const float* A,
    const float* B,
    float* out,
    int outerDim,
    int innerDimA,
    int innerDimB
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_concat_op(A, B, out, outerDim, innerDimA, innerDimB, id);
}

// Slices the inner dimension: out[o, i] = in[o, sliceStart + i].
// in: [outerDim, innerDim] f32 read; out: [outerDim, sliceLen] f32 write; outerDim, innerDim: shape; sliceStart, sliceLen: slice range; id: global thread index.
// Launch: 1D, at least outerDim*sliceLen threads.
__device__ __forceinline__ void mg_slice_op(
    const float* in,
    float* out,
    int outerDim,
    int innerDim,
    int sliceStart,
    int sliceLen,
    int id
) {
    int total = outerDim * sliceLen;
    if (id >= total) return;

    int outer = id / sliceLen;
    int s = id % sliceLen;

    out[id] = in[outer * innerDim + sliceStart + s];
}

// Inner-dimension slice (eager launch).
// in: [outerDim, innerDim] f32 read; out: [outerDim, sliceLen] f32 write; outerDim, innerDim: shape; sliceStart, sliceLen: slice range.
// Launch: 1D, at least outerDim*sliceLen threads, 256 threads per block.
extern "C" __global__ void slice_kernel(
    const float* in,
    float* out,
    int outerDim,
    int innerDim,
    int sliceStart,
    int sliceLen
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_slice_op(in, out, outerDim, innerDim, sliceStart, sliceLen, id);
}

// ICB twin of slice_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in: [outerDim, innerDim] f32 read; out: [outerDim, sliceLen] f32 write; pOuterDim, pInnerDim, pSliceStart, pSliceLen: shape and slice range.
// Launch: 1D, at least outerDim*sliceLen threads, 256 threads per block.
extern "C" __global__ void slice_icb_kernel(
    const float* in,
    float* out,
    const int* pOuterDim,
    const int* pInnerDim,
    const int* pSliceStart,
    const int* pSliceLen
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_slice_op(in, out, *pOuterDim, *pInnerDim, *pSliceStart, *pSliceLen, id);
}

// mg_tp_pick is component i (0..3) of v, chosen by selects so that no int array is indexed at run time (which would put it
// in local memory on CUDA, scratch on ROCm).
__device__ __forceinline__ int mg_tp_pick(int4 v, int i) {
    return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

// General transpose of up to 4 dims: out[outIdx] = in[inIdx] for the permutation perm over the given strides.
// in: [totalSize] f32 read; out: [totalSize] f32 write; ndims: dimension count (<= 4); totalSize: element count; inStrides, outStrides, perm: the first ndims components used; id: global thread index.
// Launch: 1D, at least totalSize threads.
__device__ __forceinline__ void mg_transpose_permute_op(
    const float* in,
    float* out,
    int ndims,
    int totalSize,
    int4 inStrides,
    int4 outStrides,
    int4 perm,
    int id
) {
    if (id >= totalSize) return;

    int idx = id;
    int inOffset = 0;
    // A compile-time trip count with the ndims guard inside: the coordinates stay in registers instead of a
    // runtime-indexed local array.
#pragma unroll
    for (int d = 0; d < 4; d++) {
        if (d < ndims) {
            int s = mg_tp_pick(outStrides, d);
            int c = idx / s;
            idx %= s;
            inOffset += c * mg_tp_pick(inStrides, mg_tp_pick(perm, d));
        }
    }
    out[id] = in[inOffset];
}

// Permuted transpose of up to 4 dims (eager launch, strides and permutation passed by value as int4).
// in: [totalSize] f32 read; out: [totalSize] f32 write; ndims, totalSize: shape; inStrides, outStrides: strides; perm: permutation.
// Launch: 1D, at least totalSize threads, 256 threads per block.
extern "C" __global__ void transpose_permute_kernel(
    const float* in,
    float* out,
    int ndims,
    int totalSize,
    int4 inStrides,
    int4 outStrides,
    int4 perm
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_transpose_permute_op(in, out, ndims, totalSize, inStrides, outStrides, perm, id);
}

// ICB twin of transpose_permute_kernel; strides and permutation come from device buffers. Scalars are const T* p<Name>.
// in: [totalSize] f32 read; out: [totalSize] f32 write; pNdims, pTotalSize: shape; inStrides, outStrides, perm: [ndims] i32 read.
// Launch: 1D, at least totalSize threads, 256 threads per block.
extern "C" __global__ void transpose_permute_icb_kernel(
    const float* in,
    float* out,
    const int* pNdims,
    const int* pTotalSize,
    const int* inStrides,
    const int* outStrides,
    const int* perm
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_transpose_permute_op(in, out, *pNdims, *pTotalSize, make_int4(inStrides[0], inStrides[1], inStrides[2], inStrides[3]),
        make_int4(outStrides[0], outStrides[1], outStrides[2], outStrides[3]), make_int4(perm[0], perm[1], perm[2], perm[3]), id);
}

// Concatenates two embedding streams per token: out[token] = [emb1[token], emb2[token]] (text-encoder dual embeddings).
// emb1: [contextLen, dim1] f32 read; emb2: [contextLen, dim2] f32 read; out: [contextLen, dim1 + dim2] f32 write; contextLen, dim1, dim2: shape; tokenIdx, dimIdx: thread token and output dimension.
// Launch: 2D grid; x = token, y = output dimension.
__device__ __forceinline__ void mg_concat_dual_emb_op(
    const float* emb1,
    const float* emb2,
    float* out,
    int contextLen,
    int dim1,
    int dim2,
    int tokenIdx,
    int dimIdx
) {
    if (tokenIdx >= contextLen) return;
    int totalDim = dim1 + dim2;
    if (dimIdx < dim1) {
        out[tokenIdx * totalDim + dimIdx] = emb1[tokenIdx * dim1 + dimIdx];
    } else if (dimIdx < totalDim) {
        out[tokenIdx * totalDim + dimIdx] = emb2[tokenIdx * dim2 + (dimIdx - dim1)];
    }
}

// Dual-embedding concatenation (eager launch).
// emb1: [contextLen, dim1] f32 read; emb2: [contextLen, dim2] f32 read; out: [contextLen, dim1 + dim2] f32 write; contextLen, dim1, dim2: shape.
// Launch: 2D grid; x = token, y = output dimension.
extern "C" __global__ void concat_dual_emb_kernel(
    const float* emb1,
    const float* emb2,
    float* out,
    int contextLen,
    int dim1,
    int dim2
) {
    int tokenIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int dimIdx = blockIdx.y * blockDim.y + threadIdx.y;
    mg_concat_dual_emb_op(emb1, emb2, out, contextLen, dim1, dim2, tokenIdx, dimIdx);
}

// ICB twin of concat_dual_emb_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// emb1, emb2, out: as the eager kernel; pContextLen, pDim1, pDim2: shape.
// Launch: 2D grid; x = token, y = output dimension.
extern "C" __global__ void concat_dual_emb_icb_kernel(
    const float* emb1,
    const float* emb2,
    float* out,
    const int* pContextLen,
    const int* pDim1,
    const int* pDim2
) {
    int tokenIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int dimIdx = blockIdx.y * blockDim.y + threadIdx.y;
    mg_concat_dual_emb_op(emb1, emb2, out, *pContextLen, *pDim1, *pDim2, tokenIdx, dimIdx);
}

// Nearest-neighbour 2D upsampling by an integer factor (NCHW).
// in: [batch, channels, inH, inW] f32 read; out: [batch, channels, inH*scaleFactor, inW*scaleFactor] f32 write; batch, channels, inH, inW: shape; scaleFactor: integer factor; id: global thread index.
// Launch: 1D, at least batch*channels*inH*inW*scaleFactor^2 threads.
__device__ __forceinline__ void mg_nearest_upsample2d_op(
    const float* in,
    float* out,
    int batch,
    int channels,
    int inH,
    int inW,
    int scaleFactor,
    int id
) {
    int outH = inH * scaleFactor;
    int outW = inW * scaleFactor;
    int totalElements = batch * channels * outH * outW;
    if (id >= totalElements) return;

    int ox = id % outW;
    int temp = id / outW;
    int oy = temp % outH;
    temp = temp / outH;
    int c = temp % channels;
    int b = temp / channels;

    int ix = max(0, min(ox / scaleFactor, inW - 1));
    int iy = max(0, min(oy / scaleFactor, inH - 1));

    int inIdx = ((b * channels + c) * inH + iy) * inW + ix;
    out[id] = in[inIdx];
}

// Nearest-neighbour upsampling (eager launch).
// in: [batch, channels, inH, inW] f32 read; out: upsampled f32 write; batch, channels, inH, inW: shape; scaleFactor: integer factor.
// Launch: 1D, at least one thread per output element, 256 threads per block.
extern "C" __global__ void nearest_upsample2d_kernel(
    const float* in,
    float* out,
    int batch,
    int channels,
    int inH,
    int inW,
    int scaleFactor
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_nearest_upsample2d_op(in, out, batch, channels, inH, inW, scaleFactor, id);
}

// ICB twin of nearest_upsample2d_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, out: as the eager kernel; pBatch, pChannels, pInH, pInW, pScaleFactor: shape and factor.
// Launch: 1D, at least one thread per output element, 256 threads per block.
extern "C" __global__ void nearest_upsample2d_icb_kernel(
    const float* in,
    float* out,
    const int* pBatch,
    const int* pChannels,
    const int* pInH,
    const int* pInW,
    const int* pScaleFactor
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_nearest_upsample2d_op(in, out, *pBatch, *pChannels, *pInH, *pInW, *pScaleFactor, id);
}

// Classifier-free guidance mix: out[id] = uncond[id] + scale * (cond[id] - uncond[id]).
// cond, uncond: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; scale: guidance scale; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_cfg_guidance_op(
    const float* cond,
    const float* uncond,
    float* out,
    int numElements,
    float scale,
    int id
) {
    if (id < numElements) {
        out[id] = uncond[id] + scale * (cond[id] - uncond[id]);
    }
}

// Classifier-free guidance mix (eager launch).
// cond, uncond: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; scale: guidance scale.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void cfg_guidance_kernel(
    const float* cond,
    const float* uncond,
    float* out,
    int numElements,
    float scale
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_cfg_guidance_op(cond, uncond, out, numElements, scale, id);
}

// ICB twin of cfg_guidance_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// cond, uncond: [numElements] f32 read; out: [numElements] f32 write; pNumElements: element count; pScale: guidance scale.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void cfg_guidance_icb_kernel(
    const float* cond,
    const float* uncond,
    float* out,
    const int* pNumElements,
    const float* pScale
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_cfg_guidance_op(cond, uncond, out, *pNumElements, *pScale, id);
}

// Guidance rescale: out *= rescaleFactor * (std(cond) / std(out)) + (1 - rescaleFactor), with the means and variances reduced over the whole block (ratio 1 when std(out) is tiny).
// cond: [n] f32 read; out: [n] f32 read/write (guided prediction, rescaled in place); n: element count; rescaleFactor: mix weight between rescaled and original.
// Launch: one block (blockDim.x threads, up to 64 waves), looping over n.
__device__ __forceinline__ void mg_cfg_rescale_op(
    const float* cond,
    float* out,
    int n,
    float rescaleFactor
) {
    __shared__ float partC[64];
    __shared__ float partO[64];
    __shared__ float shared2[2];

    if (n <= 0) return;

    int tId = threadIdx.x;
    int lane = tId % warpSize;
    int wid = tId / warpSize;
    int numWaves = ((int)blockDim.x + warpSize - 1) / warpSize;

    float sumC = 0.0f, sumO = 0.0f;
    for (int i = tId; i < n; i += (int)blockDim.x) {
        sumC += cond[i];
        sumO += out[i];
    }
    sumC = mg_warp_reduce_sum(sumC);
    sumO = mg_warp_reduce_sum(sumO);
    if (lane == 0) {
        partC[wid] = sumC;
        partO[wid] = sumO;
    }
    __syncthreads();
    if (tId == 0) {
        float tc = 0.0f, to = 0.0f;
        for (int w = 0; w < numWaves; ++w) {
            tc += partC[w];
            to += partO[w];
        }
        shared2[0] = tc / (float)n;
        shared2[1] = to / (float)n;
    }
    __syncthreads();
    float meanC = shared2[0], meanO = shared2[1];

    float sqC = 0.0f, sqO = 0.0f;
    for (int i = tId; i < n; i += (int)blockDim.x) {
        float dc = cond[i] - meanC;
        float d0 = out[i] - meanO;
        sqC += dc * dc;
        sqO += d0 * d0;
    }
    sqC = mg_warp_reduce_sum(sqC);
    sqO = mg_warp_reduce_sum(sqO);
    if (lane == 0) {
        partC[wid] = sqC;
        partO[wid] = sqO;
    }
    __syncthreads();
    if (tId == 0) {
        float tc = 0.0f, to = 0.0f;
        for (int w = 0; w < numWaves; ++w) {
            tc += partC[w];
            to += partO[w];
        }
        float stdC = sqrtf(tc / (float)n);
        float stdO = sqrtf(to / (float)n);
        float ratio = 1.0f;
        if (stdO > 1e-8f) {
            ratio = stdC / stdO;
        }
        shared2[0] = rescaleFactor * ratio + (1.0f - rescaleFactor);
    }
    __syncthreads();
    float factor = shared2[0];

    for (int i = tId; i < n; i += (int)blockDim.x) {
        out[i] = out[i] * factor;
    }
}

// Guidance rescale (eager launch).
// cond: [numElements] f32 read; out: [numElements] f32 read/write; numElements: element count; rescaleFactor: mix weight.
// Launch: a single block.
extern "C" __global__ void cfg_rescale_kernel(
    const float* cond,
    float* out,
    int numElements,
    float rescaleFactor
) {
    mg_cfg_rescale_op(cond, out, numElements, rescaleFactor);
}

// ICB twin of cfg_rescale_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// cond, out: as the eager kernel; pNumElements: element count; pRescaleFactor: mix weight.
// Launch: a single block.
extern "C" __global__ void cfg_rescale_icb_kernel(
    const float* cond,
    float* out,
    const int* pNumElements,
    const float* pRescaleFactor
) {
    mg_cfg_rescale_op(cond, out, *pNumElements, *pRescaleFactor);
}

// Euler scheduler step: prevSample = sample + modelOutput * dtCoeff; one element per thread.
// sample, modelOutput: [numElements] f32 read; prevSample: [numElements] f32 write; numElements: element count; sqrtOneMinusAlpha, sqrtAlpha, sigmaT: per-step coefficients (unused by this update); dtCoeff: step coefficient; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_euler_step_op(
    const float* sample,
    const float* modelOutput,
    float* prevSample,
    int numElements,
    float sqrtOneMinusAlpha,
    float sqrtAlpha,
    float sigmaT,
    float dtCoeff,
    int id
) {
    if (id < numElements) {
        float s = sample[id];
        float m = modelOutput[id];
        prevSample[id] = s + m * dtCoeff;
    }
}

// Euler scheduler step (eager launch).
// sample, modelOutput: [numElements] f32 read; prevSample: [numElements] f32 write; numElements: element count; sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff: per-step coefficients.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void euler_step_kernel(
    const float* sample,
    const float* modelOutput,
    float* prevSample,
    int numElements,
    float sqrtOneMinusAlpha,
    float sqrtAlpha,
    float sigmaT,
    float dtCoeff
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_euler_step_op(sample, modelOutput, prevSample, numElements, sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff, id);
}

// Builds the Euler scheduler tables on the device for numInferenceSteps evenly spaced timesteps (scaled-linear betas from betaStart to betaEnd, interpolated sigmas, sqrt(1-alpha_cumprod) and sqrt(alpha_cumprod) per step; numTrainTimesteps <= 1024, numInferenceSteps <= 255).
// outTimesteps: [numInferenceSteps] i32 write or null; outSigmas: [numInferenceSteps + 1] f32 write (last entry 0); outDtCoeffs (sigma[i+1] - sigma[i]), outSqrtOneMinusAlpha, outSqrtAlpha: [numInferenceSteps] f32 write (every output may be null); numTrainTimesteps, numInferenceSteps: counts; betaStart, betaEnd: beta range; tgAlphasCumprod [1024], tgAllSigmas [1024], tgSigmas [256]: block scratch.
// Launch: one block; threads stride over the steps.
__device__ __forceinline__ void mg_compute_euler_schedule_op(
    int* outTimesteps,
    float* outSigmas,
    float* outDtCoeffs,
    float* outSqrtOneMinusAlpha,
    float* outSqrtAlpha,
    int numTrainTimesteps,
    int numInferenceSteps,
    float betaStart,
    float betaEnd,
    float* tgAlphasCumprod,
    float* tgAllSigmas,
    float* tgSigmas
) {
    if (numTrainTimesteps <= 0 || numInferenceSteps <= 0) return;
    if (numTrainTimesteps > 1024) numTrainTimesteps = 1024;
    if (numInferenceSteps > 255) numInferenceSteps = 255;

    float sqrtBetaStart = sqrtf(betaStart);
    float sqrtBetaEnd = sqrtf(betaEnd);

    if (threadIdx.x == 0) {
        float prod = 1.0f;
        float invTrain = (numTrainTimesteps > 1) ? (1.0f / (float)(numTrainTimesteps - 1)) : 0.0f;
        for (int k = 0; k < numTrainTimesteps; k++) {
            float sqrtBeta = sqrtBetaStart + (float)k * invTrain * (sqrtBetaEnd - sqrtBetaStart);
            float beta = sqrtBeta * sqrtBeta;
            float alpha = 1.0f - beta;
            prod *= alpha;
            tgAlphasCumprod[k] = prod;
            tgAllSigmas[k] = sqrtf((1.0f - prod) / prod);
        }
    }
    __syncthreads();

    float invInf = (numInferenceSteps > 1) ? (1.0f / (float)(numInferenceSteps - 1)) : 0.0f;
    for (int i = (int)threadIdx.x; i < numInferenceSteps; i += (int)blockDim.x) {
        float tF = (float)(numTrainTimesteps - 1);
        if (numInferenceSteps > 1) {
            tF -= (float)i * (float)(numTrainTimesteps - 1) * invInf;
        }
        int tInt = (int)roundf(tF);
        if (tInt < 0) tInt = 0;
        if (tInt >= numTrainTimesteps) tInt = numTrainTimesteps - 1;

        if (outTimesteps != nullptr) {
            outTimesteps[i] = tInt;
        }

        int lowIdx = (int)floorf(tF);
        int highIdx = (int)ceilf(tF);
        if (lowIdx < 0) lowIdx = 0;
        if (highIdx >= numTrainTimesteps) highIdx = numTrainTimesteps - 1;
        float weight = tF - (float)lowIdx;
        float s = tgAllSigmas[lowIdx] * (1.0f - weight) + tgAllSigmas[highIdx] * weight;
        tgSigmas[i] = s;

        if (outSigmas != nullptr) {
            outSigmas[i] = s;
        }

        float ac = tgAlphasCumprod[tInt];
        if (outSqrtOneMinusAlpha != nullptr) {
            outSqrtOneMinusAlpha[i] = sqrtf(1.0f - ac);
        }
        if (outSqrtAlpha != nullptr) {
            outSqrtAlpha[i] = sqrtf(ac);
        }
    }

    if (threadIdx.x == 0) {
        tgSigmas[numInferenceSteps] = 0.0f;
        if (outSigmas != nullptr) {
            outSigmas[numInferenceSteps] = 0.0f;
        }
    }
    __syncthreads();

    for (int i = (int)threadIdx.x; i < numInferenceSteps; i += (int)blockDim.x) {
        if (outDtCoeffs != nullptr) {
            outDtCoeffs[i] = tgSigmas[i + 1] - tgSigmas[i];
        }
    }
}

// Euler schedule tables (eager launch).
// outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha: as mg_compute_euler_schedule_op; numTrainTimesteps, numInferenceSteps, betaStart, betaEnd: schedule parameters.
// Launch: a single block.
extern "C" __global__ void euler_schedule_kernel(
    int* outTimesteps,
    float* outSigmas,
    float* outDtCoeffs,
    float* outSqrtOneMinusAlpha,
    float* outSqrtAlpha,
    int numTrainTimesteps,
    int numInferenceSteps,
    float betaStart,
    float betaEnd
) {
    __shared__ float tgAlphasCumprod[1024];
    __shared__ float tgAllSigmas[1024];
    __shared__ float tgSigmas[256];
    mg_compute_euler_schedule_op(outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha,
        numTrainTimesteps, numInferenceSteps, betaStart, betaEnd,
        tgAlphasCumprod, tgAllSigmas, tgSigmas);
}

// ICB twin of euler_schedule_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// outputs: as the eager kernel; pNumTrainTimesteps, pNumInferenceSteps, pBetaStart, pBetaEnd: schedule parameters.
// Launch: a single block.
extern "C" __global__ void euler_schedule_icb_kernel(
    int* outTimesteps,
    float* outSigmas,
    float* outDtCoeffs,
    float* outSqrtOneMinusAlpha,
    float* outSqrtAlpha,
    const int* pNumTrainTimesteps,
    const int* pNumInferenceSteps,
    const float* pBetaStart,
    const float* pBetaEnd
) {
    __shared__ float tgAlphasCumprod[1024];
    __shared__ float tgAllSigmas[1024];
    __shared__ float tgSigmas[256];
    mg_compute_euler_schedule_op(outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha,
        *pNumTrainTimesteps, *pNumInferenceSteps, *pBetaStart, *pBetaEnd,
        tgAlphasCumprod, tgAllSigmas, tgSigmas);
}

// Idefics3 pixel-shuffle merge of the vision grid: folds each scaleFactor x scaleFactor patch neighbourhood into the channel dimension.
// in: [gridH*gridW, channels] f32 read; out: [(gridH/scaleFactor)*(gridW/scaleFactor), channels*scaleFactor^2] f32 write; gridH, gridW: patch grid; scaleFactor: merge factor; channels: per-patch width; id: global thread index.
// Launch: 1D, at least one thread per output element.
__device__ __forceinline__ void mg_idefics3_merge_op(
    const float* in,
    float* out,
    int gridH,
    int gridW,
    int scaleFactor,
    int channels,
    int id
) {
    int groupH = gridH / scaleFactor;
    int groupW = gridW / scaleFactor;
    int numTokens = groupH * groupW;
    int mergedDim = scaleFactor * scaleFactor * channels;
    int totalElements = numTokens * mergedDim;
    if (id >= totalElements) return;

    int tok = id / mergedDim;
    int d = id % mergedDim;

    int gy = tok / groupW;
    int gx = tok % groupW;

    int c = d % channels;
    int sub = d / channels;
    int sy = sub / scaleFactor;
    int sx = sub % scaleFactor;

    int origY = gy * scaleFactor + sy;
    int origX = gx * scaleFactor + sx;

    int srcIdx = (origY * gridW + origX) * channels + c;
    out[id] = in[srcIdx];
}

// Idefics3 pixel-shuffle merge (eager launch).
// in, out: as mg_idefics3_merge_op; gridH, gridW, scaleFactor, channels: geometry.
// Launch: 1D, at least one thread per output element, 256 threads per block.
extern "C" __global__ void idefics3_merge_kernel(
    const float* in,
    float* out,
    int gridH,
    int gridW,
    int scaleFactor,
    int channels
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_idefics3_merge_op(in, out, gridH, gridW, scaleFactor, channels, id);
}

// Fused add and scale: out[id] = (A[id] + B[id]) * scale.
// A, B: [numElements] f32 read; out: [numElements] f32 write; scale: factor; numElements: element count; id: global thread index.
// Launch: 1D, at least numElements threads.
__device__ __forceinline__ void mg_add_and_scale_op(
    const float* A,
    const float* B,
    float* out,
    float scale,
    int numElements,
    int id
) {
    if (id < numElements) {
        out[id] = (A[id] + B[id]) * scale;
    }
}

// Fused add and scale (eager launch).
// A, B: [numElements] f32 read; out: [numElements] f32 write; scale: factor; numElements: element count.
// Launch: 1D, at least numElements threads, 256 threads per block.
extern "C" __global__ void add_and_scale_kernel(
    const float* A,
    const float* B,
    float* out,
    float scale,
    int numElements
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_add_and_scale_op(A, B, out, scale, numElements, id);
}

// Transposes the per-layer-embedding tensor from [seqLen, numLayers, pleDim] to [numLayers, seqLen, pleDim].
// in: [seqLen, numLayers, pleDim] f32 read; out: [numLayers, seqLen, pleDim] f32 write; seqLen, numLayers, pleDim: shape; id: global thread index.
// Launch: 1D, at least seqLen*numLayers*pleDim threads.
__device__ __forceinline__ void mg_transpose_ple_op(
    const float* in,
    float* out,
    int seqLen,
    int numLayers,
    int pleDim,
    int id
) {
    int totalElements = seqLen * numLayers * pleDim;
    if (id >= totalElements) return;

    int d = id % pleDim;
    int temp = id / pleDim;
    int l = temp % numLayers;
    int s = temp / numLayers;

    int dstIdx = (l * seqLen + s) * pleDim + d;
    out[dstIdx] = in[id];
}

// PLE layout transpose (eager launch).
// in: [seqLen, numLayers, pleDim] f32 read; out: [numLayers, seqLen, pleDim] f32 write; seqLen, numLayers, pleDim: shape.
// Launch: 1D, at least seqLen*numLayers*pleDim threads, 256 threads per block.
extern "C" __global__ void transpose_ple_kernel(
    const float* in,
    float* out,
    int seqLen,
    int numLayers,
    int pleDim
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_transpose_ple_op(in, out, seqLen, numLayers, pleDim, id);
}

// Complex STFT with a Hann window (real and imaginary parts interleaved): one thread per (batch, frame, frequency) bin.
// in: [batch, signalLen] f32 read; out: [batch, numFrames, fftSize/2 + 1, 2] f32 write (numFrames = (signalLen - windowSize) / hopSize + 1); batch, signalLen, fftSize, hopSize, windowSize: geometry; b, frameIdx, freqIdx: thread batch, frame and frequency bin.
// Launch: 3D grid; x = frequency bin, y = frame, z = batch.
__device__ __forceinline__ void mg_stft_op(
    const float* in,
    float* out,
    int batch,
    int signalLen,
    int fftSize,
    int hopSize,
    int windowSize,
    int b,
    int frameIdx,
    int freqIdx
) {
    int numFrames = (signalLen - windowSize) / hopSize + 1;
    int numFreqs = fftSize / 2 + 1;
    if (b >= batch || frameIdx >= numFrames || freqIdx >= numFreqs) return;

    float real = 0.0f;
    float imag = 0.0f;
    int startSample = frameIdx * hopSize;

    for (int n = 0; n < windowSize; n++) {
        int sampleIdx = startSample + n;
        float x = (sampleIdx < signalLen) ? in[b * signalLen + sampleIdx] : 0.0f;
        float w = 0.5f * (1.0f - cosf(2.0f * M_PI_F * (float)n / (float)windowSize));
        float angle = -2.0f * M_PI_F * (float)(freqIdx * n) / (float)fftSize;
        real += x * w * cosf(angle);
        imag += x * w * sinf(angle);
    }

    int outIdx = ((b * numFrames + frameIdx) * numFreqs + freqIdx) * 2;
    out[outIdx] = real;
    out[outIdx + 1] = imag;
}

// Hann-window complex STFT (eager launch).
// in: [batch, signalLen] f32 read; out: [batch, numFrames, fftSize/2 + 1, 2] f32 write; batch, signalLen, fftSize, hopSize, windowSize: geometry.
// Launch: 3D grid; x = frequency bin, y = frame, z = batch.
extern "C" __global__ void stft_kernel(
    const float* in,
    float* out,
    int batch,
    int signalLen,
    int fftSize,
    int hopSize,
    int windowSize
) {
    int freqIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int frameIdx = blockIdx.y;
    int b = blockIdx.z;
    mg_stft_op(in, out, batch, signalLen, fftSize, hopSize, windowSize, b, frameIdx, freqIdx);
}

// Complex STFT with a caller-supplied window (real and imaginary parts interleaved): one thread per (batch, frame, frequency) bin.
// in: [batch, signalLen] f32 read; window: [windowSize] f32 read; out: [batch, numFrames, fftSize/2 + 1, 2] f32 write; batch, signalLen, fftSize, hopSize, windowSize: geometry; b, frameIdx, freqIdx: thread batch, frame and frequency bin.
// Launch: 3D grid; x = frequency bin, y = frame, z = batch.
__device__ __forceinline__ void mg_stft_custom_window_op(
    const float* in,
    const float* window,
    float* out,
    int batch,
    int signalLen,
    int fftSize,
    int hopSize,
    int windowSize,
    int b,
    int frameIdx,
    int freqIdx
) {
    int numFrames = (signalLen - windowSize) / hopSize + 1;
    int numFreqs = fftSize / 2 + 1;
    if (b >= batch || frameIdx >= numFrames || freqIdx >= numFreqs) return;

    float real = 0.0f;
    float imag = 0.0f;
    int startSample = frameIdx * hopSize;

    for (int n = 0; n < windowSize; n++) {
        int sampleIdx = startSample + n;
        float x = (sampleIdx < signalLen) ? in[b * signalLen + sampleIdx] : 0.0f;
        float w = window[n];
        float angle = -2.0f * M_PI_F * (float)(freqIdx * n) / (float)fftSize;
        real += x * w * cosf(angle);
        imag += x * w * sinf(angle);
    }

    int outIdx = ((b * numFrames + frameIdx) * numFreqs + freqIdx) * 2;
    out[outIdx] = real;
    out[outIdx + 1] = imag;
}

// Custom-window complex STFT (eager launch).
// in: [batch, signalLen] f32 read; window: [windowSize] f32 read; out: [batch, numFrames, fftSize/2 + 1, 2] f32 write; batch, signalLen, fftSize, hopSize, windowSize: geometry.
// Launch: 3D grid; x = frequency bin, y = frame, z = batch.
extern "C" __global__ void stft_custom_window_kernel(
    const float* in,
    const float* window,
    float* out,
    int batch,
    int signalLen,
    int fftSize,
    int hopSize,
    int windowSize
) {
    int freqIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int frameIdx = blockIdx.y;
    int b = blockIdx.z;
    mg_stft_custom_window_op(in, window, out, batch, signalLen, fftSize, hopSize, windowSize, b, frameIdx, freqIdx);
}

// Order-preserving key of a logit: a larger float gives a larger key, -0 is folded onto +0 so the two tie as they do
// under a float compare.
// v: logit.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned int mg_topk_key(float v) {
    unsigned int b = __float_as_uint(v);
    if ((b & 0x7fffffffu) == 0u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Whether a logit can be selected: neither NaN nor -inf (both read as "no candidate"); a bit test, since fast math
// may fold a float NaN test away.
// v: logit.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ bool mg_topk_valid(float v) {
    unsigned int b = __float_as_uint(v);
    return (b & 0x7fffffffu) <= 0x7f800000u && b != 0xff800000u;
}

// Maximum (isMin false) or minimum (isMin true) of v over a 32-lane group; every lane gets the result.
// v: this lane's value; isMin: minimum instead of maximum.
// Group-level helper, called by all 32 lanes of the group (32-lane groups on wave32 and wave64 alike).
__device__ __forceinline__ unsigned int mg_topk_grp_ext(unsigned int v, bool isMin) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        unsigned int w = __shfl_xor(v, o, 32);
        v = isMin ? min(v, w) : max(v, w);
    }
    return v;
}

// Inclusive prefix sum of v over a 32-lane group (lane l gets the sum of lanes 0..l).
// v: this lane's value; lane: lane in the group.
// Group-level helper, called by all 32 lanes of the group.
__device__ __forceinline__ unsigned int mg_topk_grp_incl(unsigned int v, unsigned int lane) {
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        unsigned int w = __shfl_up(v, d, 32);
        if (lane >= (unsigned int)d) v += w;
    }
    return v;
}

// Shared memory of mg_topk_range: per-group histograms, the gather counter and list, per-group scratch.
struct MgTopKShared {
    unsigned int hist[2048];
    unsigned int cnt;
    unsigned long long cc[256];
    unsigned int red[16];
    unsigned int ctl[4];
};

// Top K of V[lo, hi) into outV/outI (descending by value, ties by lowest position), masking every winner in V to
// -inf; slots past the valid entries get (-inf, -1).
// V: [hi] f32 read/write; ids: [hi] i32 read when useIds; lo, hi: range; K: results; outV, outI: [K] write; sm: block scratch; tId: thread index (0..255).
// Launch: called by all 256 threads of the block (8 groups of 32 lanes); contains block barriers.
// Works in blocks of 256 ranks: per block an 8-bit radix select finds the threshold key (four histogram passes over
// the range instead of one pass per rank), the entries above it and the lowest-position ties at it are gathered, and
// a rank sort places them. A block of one rank is a plain arg max. The index of position j is ids[j] when useIds.
__device__ __forceinline__ void mg_topk_range(
    float* V, const int* ids, bool useIds, unsigned int lo, unsigned int hi, unsigned int K,
    float* outV, int* outI, MgTopKShared& sm, unsigned int tId
) {
    const unsigned int sg = tId / 32u, lane = tId % 32u;
    for (unsigned int done = 0; done < K; done += 256u) {
        const unsigned int kb = min(256u, K - done);
        if (kb == 1u) {
            unsigned int bk = 0u, bj = 0xffffffffu;
            for (unsigned int i = lo + tId; i < hi; i += 256u) {
                const float v = V[i];
                const unsigned int k = mg_topk_key(v);
                if (mg_topk_valid(v) && k > bk) { bk = k; bj = i; }
            }
            const unsigned int mk = mg_topk_grp_ext(bk, false);
            const unsigned int mj = mg_topk_grp_ext(bk == mk ? bj : 0xffffffffu, true);
            if (lane == 0u) { sm.red[sg] = mk; sm.red[8u + sg] = mj; }
            __syncthreads();
            if (tId == 0u) {
                unsigned int ck = 0u, cj = 0xffffffffu;
                for (unsigned int s = 0; s < 8u; s++) {
                    const unsigned int k = sm.red[s], j = sm.red[8u + s];
                    if (k > ck || (k == ck && j < cj)) { ck = k; cj = j; }
                }
                if (ck != 0u) {
                    outV[done] = V[cj];
                    outI[done] = useIds ? ids[cj] : (int)cj;
                    V[cj] = -INFINITY;
                } else {
                    outV[done] = -INFINITY;
                    outI[done] = -1;
                }
            }
            __syncthreads();
            continue;
        }

        // Radix select: after the four passes prefix is the kb-th largest key, gt the entries above it, need the ties
        // at it to take and ties all of them. takeAll when the range holds no more than kb valid entries.
        unsigned int prefix = 0u, need = kb, gt = 0u, ties = 0u;
        bool takeAll = false;
        for (int shift = 24; shift >= 0; shift -= 8) {
            const unsigned int hiMask = shift == 24 ? 0u : (0xffffffffu << (unsigned int)(shift + 8));
            for (unsigned int b = tId; b < 2048u; b += 256u) sm.hist[b] = 0u;
            __syncthreads();
            unsigned int* h = sm.hist + sg * 256u;
            for (unsigned int i = lo + tId; i < hi; i += 256u) {
                const float v = V[i];
                const unsigned int k = mg_topk_key(v);
                if (mg_topk_valid(v) && (k & hiMask) == prefix) atomicAdd(&h[(k >> (unsigned int)shift) & 255u], 1u);
            }
            __syncthreads();
            // Thread t holds bin 255 - t, so the inclusive prefix over threads counts the entries at or above a bin.
            const unsigned int bin = 255u - tId;
            unsigned int c = 0u;
            for (unsigned int s = 0; s < 8u; s++) c += sm.hist[s * 256u + bin];
            unsigned int incl = mg_topk_grp_incl(c, lane);
            if (lane == 31u) sm.red[sg] = incl;
            __syncthreads();
            unsigned int total = 0u;
            for (unsigned int s = 0; s < 8u; s++) {
                const unsigned int r = sm.red[s];
                if (s < sg) incl += r;
                total += r;
            }
            if (shift == 24 && total <= kb) {
                takeAll = true;
                break;
            }
            if (incl >= need && incl - c < need) { sm.ctl[0] = bin; sm.ctl[1] = incl - c; sm.ctl[2] = c; }
            __syncthreads();
            const unsigned int d = sm.ctl[0], above = sm.ctl[1];
            ties = sm.ctl[2];
            gt += above;
            need -= above;
            prefix |= d << (unsigned int)shift;
        }

        if (tId == 0u) sm.cnt = 0u;
        __syncthreads();
        const bool allTies = takeAll || ties == need;
        for (unsigned int i = lo + tId; i < hi; i += 256u) {
            const float v = V[i];
            const unsigned int k = mg_topk_key(v);
            if (mg_topk_valid(v) && (takeAll || k > prefix || (allTies && k == prefix))) {
                const unsigned int p = atomicAdd(&sm.cnt, 1u);
                sm.cc[p] = ((unsigned long long)k << 32) | (unsigned long long)(~i);
            }
        }
        if (!allTies) {
            // More ties at the threshold than ranks left: take them in position order, one 256-wide tile at a time.
            unsigned int taken = 0u;
            for (unsigned int base = lo; base < hi && taken < need; base += 256u) {
                const unsigned int i = base + tId;
                bool t = false;
                if (i < hi) {
                    const float v = V[i];
                    t = mg_topk_valid(v) && mg_topk_key(v) == prefix;
                }
                const unsigned int p = mg_topk_grp_incl((unsigned int)t, lane) - (unsigned int)t;
                if (lane == 31u) sm.red[sg] = p + (unsigned int)t;
                __syncthreads();
                unsigned int off = 0u, tot = 0u;
                for (unsigned int s = 0; s < 8u; s++) {
                    const unsigned int r = sm.red[s];
                    if (s < sg) off += r;
                    tot += r;
                }
                if (t && taken + off + p < need) sm.cc[gt + taken + off + p] = ((unsigned long long)prefix << 32) | (unsigned long long)(~i);
                taken += tot;
                __syncthreads();
            }
        }
        __syncthreads();
        const unsigned int cnt = takeAll ? sm.cnt : kb;
        if (tId < cnt) {
            const unsigned long long c = sm.cc[tId];
            unsigned int rank = 0u;
            for (unsigned int u = 0; u < cnt; u++) rank += (unsigned int)(sm.cc[u] > c);
            const unsigned int j = ~(unsigned int)c;
            outV[done + rank] = V[j];
            outI[done + rank] = useIds ? ids[j] : (int)j;
            V[j] = -INFINITY;
        } else if (tId < kb) {
            outV[done + tId] = -INFINITY;
            outI[done + tId] = -1;
        }
        __syncthreads();
        if (cnt < kb) {
            for (unsigned int r = done + kb + tId; r < K; r += 256u) {
                outV[r] = -INFINITY;
                outI[r] = -1;
            }
            return;
        }
    }
}

// Single-pass top-K per row (mg_topk_range over the whole row), masking each winner in place.
// logits: [B, vocab] f32 read/write (winners masked); outVals: [B, K] f32 write (descending); outIdx: [B, K] i32 write; vocabSize: row length; K: results per row.
// Launch: one block of 256 threads per row.
extern "C" __global__ void topk_batch_kernel(
    float* logits,
    float* outVals,
    int* outIdx,
    int vocabSize,
    int K
) {
    __shared__ MgTopKShared sm;
    unsigned int row = blockIdx.x;
    mg_topk_range(logits + (size_t)row * (size_t)vocabSize, nullptr, false, 0u, (unsigned int)vocabSize, (unsigned int)K,
                  outVals + (size_t)row * (size_t)K, outIdx + (size_t)row * (size_t)K, sm, threadIdx.x);
}

// Two-stage top-K, stage 1: each (group, row) block extracts the top K of its vocab chunk (mg_topk_range), masking winners in place.
// logits: [B, vocab] f32 read/write; partV: [B, G, K] f32 write; partI: [B, G, K] i32 write; vocabSize: row length; K: candidates per group; G: groups per row.
// Launch: (G, B) blocks of 256 threads.
extern "C" __global__ void topk_stage1_kernel(
    float* logits,
    float* partV,
    int* partI,
    unsigned int vocabSize,
    unsigned int K,
    unsigned int G
) {
    __shared__ MgTopKShared sm;
    unsigned int g = blockIdx.x;
    unsigned int row = blockIdx.y;
    unsigned int chunk = (vocabSize + G - 1u) / G;
    unsigned int lo = g * chunk;
    if (lo >= vocabSize) lo = vocabSize;
    unsigned int hi = lo + chunk;
    if (hi > vocabSize) hi = vocabSize;
    size_t outBase = ((size_t)row * (size_t)G + (size_t)g) * (size_t)K;
    // Chunks are disjoint, so masking here cannot affect another group.
    mg_topk_range(logits + (size_t)row * (size_t)vocabSize, nullptr, false, lo, hi, K, partV + outBase, partI + outBase, sm, threadIdx.x);
}

// Two-stage top-K, stage 2: merges the G*K stage-1 candidates of each row into the final top K (mg_topk_range; ties by candidate position, which is vocab order).
// partV: [B, G*K] f32 read/write (winners masked); partI: [B, G*K] i32 read; outVals: [B, K] f32 write (descending); outIdx: [B, K] i32 write; nCand: G*K; K: results per row.
// Launch: one block of 256 threads per row.
extern "C" __global__ void topk_stage2_kernel(
    float* partV,
    int* partI,
    float* outVals,
    int* outIdx,
    unsigned int nCand,
    unsigned int K
) {
    __shared__ MgTopKShared sm;
    unsigned int row = blockIdx.x;
    mg_topk_range(partV + (size_t)row * (size_t)nCand, partI + (size_t)row * (size_t)nCand, true, 0u, nCand, K,
                  outVals + (size_t)row * (size_t)K, outIdx + (size_t)row * (size_t)K, sm, threadIdx.x);
}

// Dequantises one element of a Q4_K super-block (the PLE token-embedding table).
// sbPtr: 144-byte Q4_K super-block; inSb: element index inside the super-block (0..255).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_ple_q4k_weight(const unsigned char* sbPtr, int inSb) {
    unsigned short d_u16 = (unsigned short)sbPtr[0] | ((unsigned short)sbPtr[1] << 8);
    unsigned short m_u16 = (unsigned short)sbPtr[2] | ((unsigned short)sbPtr[3] << 8);
    float d = mg_half_to_float(d_u16);
    float dmin = mg_half_to_float(m_u16);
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

// Dequantises one element of a Q6_K super-block (the PLE token-embedding table).
// sbPtr: 210-byte Q6_K super-block; inSb: element index inside the super-block (0..255).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_ple_q6k_weight(const unsigned char* sbPtr, int inSb) {
    const unsigned char* ql = sbPtr;
    const unsigned char* qh = sbPtr + 128;
    const signed char* scales = (const signed char*)(sbPtr + 192);
    unsigned short d_u16 = (unsigned short)sbPtr[208] | ((unsigned short)sbPtr[209] << 8);
    float d = mg_half_to_float(d_u16);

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

// Dequantises one element of a Q5_K super-block (the PLE token-embedding table).
// sbPtr: 176-byte Q5_K super-block; inSb: element index inside the super-block (0..255).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_ple_q5k_weight(const unsigned char* sbPtr, int inSb) {
    unsigned short d_u16 = (unsigned short)sbPtr[0] | ((unsigned short)sbPtr[1] << 8);
    unsigned short m_u16 = (unsigned short)sbPtr[2] | ((unsigned short)sbPtr[3] << 8);
    float d = mg_half_to_float(d_u16);
    float dmin = mg_half_to_float(m_u16);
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
    int offset = qsBlock * 32 + l;
    unsigned char qByte = qs[offset];
    unsigned char hByte = qh[l];
    int q = ((b % 2) == 0) ? ((int)(qByte & 0x0F) | (((int)((hByte >> b) & 1)) << 4))
                           : ((int)(qByte >> 4)    | (((int)((hByte >> b) & 1)) << 4));
    return (float)q * sc - m_val;
}

// Sum of v across one wave; every lane receives the total.
// v: per-lane partial value.
// Wave-level helper, no launch geometry.
__device__ __forceinline__ float mg_nn_wave_sum_all(float v) {
    return mg_warp_reduce_sum_all(v);
}

// Gemma-4 per-layer-embedding update: for each (position, layer) a pleDim-wide slice of hidden . W^T (x projScale) is RMS-normalised with gamma, the dequantised token-embedding slice (x sqrt(pleDim)) is added and the sum is scaled by 1/sqrt(2).
// tokIds: [batch] i32 read; fallbackTok: token used when tokIds is null; inABase: hidden rows f32 read; pleEmbdPtr: token-embedding table (quant type in flags & 0xFF) or null; pleModelProjPtr: [dimM*dimN, dimK] f32 projection; pleProjNormPtr: [dimN] f32 gamma or null; out: [dimM, batch, dimN] f32 write; dimM, dimN, dimK: layers, pleDim, hidden size; projScale: projection scale; flags: embedding quant type; remaining arguments: threadgroup/wave indices and scratch.
// Launch: see ple_update_batched_kernel.
__device__ __forceinline__ void mg_ple_update_batched_op(
    const int* tokIds,
    int fallbackTok,
    const float* inABase,
    const unsigned char* pleEmbdPtr,
    const float* pleModelProjPtr,
    const float* pleProjNormPtr,
    float* out,
    int dimM, int dimN, int dimK,
    float projScale,
    unsigned int flags,
    unsigned int groupIdx,
    unsigned int simdGroupId,
    unsigned int simdLaneId,
    unsigned int tgSize,
    unsigned int totalGroups,
    int batchSize
) {
    if (totalGroups == 0) totalGroups = 1;
    if (batchSize < 1) batchSize = 1;
    const float invSqrt2 = 0.7071067811865475f;
    float tokScale = sqrtf((float)dimN);
    int totalElements = dimM * dimN;
    int k4 = dimK & ~3;

    int numSimdPerGroup = (int)tgSize / warpSize;
    if (numSimdPerGroup == 0) numSimdPerGroup = 1;
    int totalSimd = (int)totalGroups * numSimdPerGroup;
    int mySimd = (int)(groupIdx * numSimdPerGroup + simdGroupId);

    int nItems = batchSize * dimM;
    for (int item = mySimd; item < nItems; item += totalSimd) {
        int tokIdx = item / dimM;
        int layerIdx = item % dimM;
        int curTok = (tokIds != nullptr) ? tokIds[tokIdx] : fallbackTok;
        if (curTok < 0) curTok = 0;
        if (curTok >= 262144) curTok = 0;

        const float* inA = inABase + (size_t)tokIdx * (size_t)dimK;

        float localProj[8];
        for (int e = 0; e < 8; e++) localProj[e] = 0.0f;
        float sumSq = 0.0f;
        for (int e = 0; e < 8; e++) {
            int pe = (int)simdLaneId + e * warpSize;
            if (pe < dimN) {
                int globalElem = layerIdx * dimN + pe;
                float dotSum = 0.0f;
                if (pleModelProjPtr != nullptr) {
                    const float* wRow = pleModelProjPtr + (size_t)globalElem * (size_t)dimK;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int k = 0; k < k4; k += 4) {
                        a0 = fmaf(inA[k], wRow[k], a0);
                        a1 = fmaf(inA[k + 1], wRow[k + 1], a1);
                        a2 = fmaf(inA[k + 2], wRow[k + 2], a2);
                        a3 = fmaf(inA[k + 3], wRow[k + 3], a3);
                    }
                    dotSum = a0 + a1 + a2 + a3;
                    for (int k = k4; k < dimK; k++) {
                        dotSum += inA[k] * wRow[k];
                    }
                }
                float pVal = dotSum * projScale;
                localProj[e] = pVal;
                sumSq += pVal * pVal;
            }
        }

        float totalSumSq = mg_nn_wave_sum_all(sumSq);
        float invScale = rsqrtf(totalSumSq / (float)dimN + 1e-6f);

        for (int e = 0; e < 8; e++) {
            int pe = (int)simdLaneId + e * warpSize;
            if (pe < dimN) {
                int globalElem = layerIdx * dimN + pe;
                float gamma = (pleProjNormPtr != nullptr) ? pleProjNormPtr[pe] : 1.0f;
                float normedProj = localProj[e] * invScale * gamma;

                float tokVal = 0.0f;
                if (pleEmbdPtr != nullptr) {
                    unsigned int qType = flags & 0xFF;
                    if (qType == 2 || qType == 12) {
                        int numSB = (totalElements + 255) / 256;
                        const unsigned char* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 144);
                        unsigned int sb = (unsigned int)globalElem / 256;
                        unsigned int l = (unsigned int)globalElem % 256;
                        tokVal = mg_ple_q4k_weight(rowPtr + sb * 144, (int)l);
                    } else if (qType == 6 || qType == 13) {
                        int numSB = (totalElements + 255) / 256;
                        const unsigned char* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 176);
                        unsigned int sb = (unsigned int)globalElem / 256;
                        unsigned int l = (unsigned int)globalElem % 256;
                        tokVal = mg_ple_q5k_weight(rowPtr + sb * 176, (int)l);
                    } else if (qType == 4 || qType == 14) {
                        int numSB = (totalElements + 255) / 256;
                        const unsigned char* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 210);
                        unsigned int sb = (unsigned int)globalElem / 256;
                        unsigned int l = (unsigned int)globalElem % 256;
                        tokVal = mg_ple_q6k_weight(rowPtr + sb * 210, (int)l);
                    } else if (qType == 3 || qType == 8) { // Q8_0: rows of totalElements/32 blocks of 34 B (fp16 scale + 32 int8); totalElements is a multiple of 32
                        const unsigned char* bp = pleEmbdPtr + (size_t)curTok * (size_t)(totalElements / 32) * 34 + (size_t)(globalElem / 32) * 34;
                        tokVal = (float)(signed char)bp[2 + (globalElem % 32)] * mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
                    } else if (qType == 5 || qType == 30) {
                        const unsigned short* rowPtr = (const unsigned short*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                        tokVal = __uint_as_float((unsigned int)rowPtr[globalElem] << 16);
                    } else if (qType == 1) {
                        const unsigned short* rowPtr = (const unsigned short*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                        tokVal = mg_half_to_float(rowPtr[globalElem]);
                    } else {
                        const float* rowPtr = (const float*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                        tokVal = rowPtr[globalElem];
                    }
                }
                size_t outOffset = ((size_t)layerIdx * (size_t)batchSize + (size_t)tokIdx) * (size_t)dimN + (size_t)pe;
                out[outOffset] = (normedProj + tokVal * tokScale) * invSqrt2;
            }
        }
    }
}

// Active batch size read from the runtime state word 3, or 1 when no state pointer is given.
// dStatePtr: runtime state words (volatile read) or null.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_ple_active_batch(const unsigned int* dStatePtr) {
    return dStatePtr ? (int)(((const volatile unsigned int*)dStatePtr)[3]) : 1;
}

// Gemma-4 per-layer-embedding update (eager launch): one block per (layer, position) slice.
// tokIds: [batch] i32 read; inABase: hidden rows f32 read; pleEmbdPtr: token-embedding table or null; pleModelProjPtr: f32 projection; pleProjNormPtr: [dimN] f32 gamma or null; out: [dimM, batch, dimN] f32 write; dStatePtr: runtime state words (batch = word 3) or null; dimM, dimN, dimK: layers, pleDim, hidden size; projScale: projection scale; flags: embedding quant type in the low byte.
// Launch: (dimM, batch rows strided over the grid) blocks.
extern "C" __global__ void ple_update_batched_kernel(
    const int* tokIds,
    const float* inABase,
    const unsigned char* pleEmbdPtr,
    const float* pleModelProjPtr,
    const float* pleProjNormPtr,
    float* out,
    const unsigned int* dStatePtr,
    int dimM,
    int dimN,
    int dimK,
    float projScale,
    unsigned int flags
) {
    mg_ple_update_batched_op(tokIds, 0, inABase, pleEmbdPtr, pleModelProjPtr, pleProjNormPtr, out,
        dimM, dimN, dimK, projScale, flags,
        blockIdx.x, threadIdx.x / warpSize, threadIdx.x % warpSize, blockDim.x, gridDim.x,
        mg_ple_active_batch(dStatePtr));
}

// ICB twin of ple_update_batched_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// tokIds ... dStatePtr: as the eager kernel; pDimM, pDimN, pDimK: layers, pleDim, hidden size; pProjScale: projection scale; pFlags: embedding quant type.
// Launch: (dimM, batch rows strided over the grid) blocks.
extern "C" __global__ void ple_update_batched_icb_kernel(
    const int* tokIds,
    const float* inABase,
    const unsigned char* pleEmbdPtr,
    const float* pleModelProjPtr,
    const float* pleProjNormPtr,
    float* out,
    const unsigned int* dStatePtr,
    const int* pDimM,
    const int* pDimN,
    const int* pDimK,
    const float* pProjScale,
    const unsigned int* pFlags
) {
    mg_ple_update_batched_op(tokIds, 0, inABase, pleEmbdPtr, pleModelProjPtr, pleProjNormPtr, out,
        *pDimM, *pDimN, *pDimK, *pProjScale, *pFlags,
        blockIdx.x, threadIdx.x / warpSize, threadIdx.x % warpSize, blockDim.x, gridDim.x,
        mg_ple_active_batch(dStatePtr));
}

#endif // NN_HIP
