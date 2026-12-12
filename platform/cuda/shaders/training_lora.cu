#ifndef TRAINING_LORA_CU
#define TRAINING_LORA_CU

#include "common.cu"
#include "training_gemm.cu"

// The skinny adapter product (CUDA; generated from the HIP source of targets without WMMA), with the WMMA kernels' grid: thread (row, half)
// owns one row of the 64-row block and half of the r <= 16 * NJ result columns, f32 accumulation over K.
// Arguments as mgt_skinny.
// Per-block helper: 128 threads per block, 64 rows per block (row = blockIdx.x * 64 + threadIdx.x / 2).
template <int NJ>
__device__ __forceinline__ void mgt_skinnyp(unsigned short* X, const unsigned short* __restrict__ W, float* __restrict__ out, int M, int K, int r, int ldx, float scale) {
    constexpr int CMAX = 8 * NJ;
    const int row = (int)blockIdx.x * 64 + (int)threadIdx.x / 2, n0 = ((int)threadIdx.x % 2) * CMAX;
    if (row >= M) return;
    float acc[CMAX];
    for (int j = 0; j < CMAX; j++) acc[j] = 0.0f;
    const unsigned short* x = X + (size_t)row * ldx;
    for (int k = 0; k < K; k++) {
        const float xv = mgt_bf16_to_float(x[k]);
        for (int j = 0; j < CMAX; j++)
            if (n0 + j < r) acc[j] += xv * mgt_bf16_to_float(W[(size_t)(n0 + j) * K + k]);
    }
    for (int j = 0; j < CMAX; j++) {
        const int n = n0 + j;
        if (n >= r) continue;
        const float v = acc[j] * scale;
        if (out) out[(size_t)row * r + n] = v;
        X[(size_t)row * ldx + K + n] = mgt_bf16(v);
    }
}
// Forward adapter product t = x A^T, lora_t_n<NJ>_kernel (targets without WMMA). Arguments as the WMMA kernel.
// Launch: ceil(M / 64) blocks, 128 threads per block.
#define MGT_LORA_T(NJ)                                                                                                                         \
    extern "C" __global__ __launch_bounds__(128) void lora_t_n##NJ##_kernel(unsigned short* xb, const unsigned short* A, float* t, int M, int K, \
                                                                            int r, int ldx) {                                                  \
        mgt_skinnyp<NJ>(xb, A, t, M, K, r, ldx, 1.0f);                                                                                         \
    }
// Backward adapter product dt = scale * dy B, lora_dt_n<NJ>_kernel (targets without WMMA). Arguments as the WMMA kernel.
// Launch: ceil(M / 64) blocks, 128 threads per block.
#define MGT_LORA_DT(NJ)                                                                                                                        \
    extern "C" __global__ __launch_bounds__(128) void lora_dt_n##NJ##_kernel(unsigned short* dyb, const unsigned short* Bt, int M, int K, int r,   \
                                                                             int ldx, float scale) {                                           \
        mgt_skinnyp<NJ>(dyb, Bt, nullptr, M, K, r, ldx, scale);                                                                                \
    }
MGT_LORA_T(1)
MGT_LORA_T(2)
MGT_LORA_T(4)
MGT_LORA_DT(1)
MGT_LORA_DT(2)
MGT_LORA_DT(4)

// Appends the scaled adapter B to the decoded weight rows: wbf[o*ldw + in + j] = bf16(scale * B[o*r + j]).
// B: [rows, r] f32 read; wbf: [rows, ldw] bf16 write (columns in .. in + r - 1); rows: output rows; in: input features; r: adapter rank; ldw: row stride of wbf; scale: adapter scale s.
// Launch: 1D, any grid size, 256 threads per block; grid-stride over rows * r.
extern "C" __global__ void lora_tail_kernel(const float* __restrict__ B, unsigned short* __restrict__ wbf, int rows, int in, int r, int ldw, float scale) {
    const long long total = (long long)rows * r;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int o = (int)(i / r), j = (int)(i - (long long)o * r);
        wbf[(size_t)o * ldw + in + j] = mgt_bf16(scale * B[i]);
    }
}

// Transposes the adapter B to bf16 for the backward product: Bt[j][o] = bf16(B[o][j]), so K = out is contiguous.
// B: [out, r] f32 read; Bt: [r, out] bf16 write; out: out features; r: adapter rank.
// Launch: 1D, any grid size, 256 threads per block; grid-stride over out * r.
extern "C" __global__ void lora_bt_kernel(const float* __restrict__ B, unsigned short* __restrict__ Bt, int out, int r) {
    const long long total = (long long)out * r;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int o = (int)(i / r), j = (int)(i - (long long)o * r);
        Bt[(size_t)j * out + o] = mgt_bf16(B[i]);
    }
}

// Scaled f32 to bf16 conversion: dst[i] = bf16(mul * src[i]).
// src: [n] f32 read; dst: [n] bf16 write; n: element count; mul: multiplier.
// Launch: 1D, any grid size, 256 threads per block; grid-stride loop.
extern "C" __global__ void cast_f32_bf16_mul_kernel(const float* __restrict__ src, unsigned short* __restrict__ dst, long long n, float mul) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) dst[i] = mgt_bf16(mul * src[i]);
}

#endif // TRAINING_LORA_CU
