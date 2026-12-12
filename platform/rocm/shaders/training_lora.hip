#ifndef TRAINING_LORA_HIP
#define TRAINING_LORA_HIP

#include "common.hip"
#include "training_gemm.hip"

#if MGT_GEMM_WMMA

// Skinny LoRA adapter product on tensor cores: tails[m][n] = sum_k X[m][k] * W[n][k] for the 16-row tile of this wave, with X bf16 [m][ldx] (k < K) and W bf16 [r][K]; NJ fragments of 16 columns (r <= 16 * NJ). Rounds to bf16 and writes into X at column K + n (the extra columns are not read); also stores the f32 value (times scale) to out[m][r] when out != nullptr. A LoRA layer is then one GEMM over K = in + r (forward) or K = out + r (backward).
// X: [M, ldx] bf16 read-modify-write; W: [r, K] bf16 read; out: [M, r] f32 write or nullptr; M: rows; K: product depth; r: adapter rank; ldx: row stride of X (K + r); scale: multiplier on the result.
// Per-block helper: 4 waves per 128-thread block, block handles 64 rows (m0 = (blockIdx.x * 4 + wave) * 16).
template <int NJ>
__device__ __forceinline__ void mgt_skinny(unsigned short* X, const unsigned short* __restrict__ W, float* __restrict__ out, int M, int K, int r, int ldx, float scale) {
    const int lane = (int)(threadIdx.x & 31), wave = (int)(threadIdx.x >> 5);
    const int m0 = ((int)blockIdx.x * 4 + wave) * 16;
    if (m0 >= M) return;
    const int row = m0 + (lane & 15);
    const bool rowOk = row < M;
    mgt_v8f acc[2][NJ];
    for (int c = 0; c < 2; c++)
        for (int j = 0; j < NJ; j++) acc[c][j] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const unsigned short* xr = X + (size_t)(rowOk ? row : 0) * ldx + (lane >> 4) * 8;
    const mgt_v8s zero8 = (mgt_v8s){0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int c = 0; c < 2; c++) {
            const int k = k0 + c * 16;
            if (k >= K) break;
            const mgt_v8s a = rowOk ? *(const mgt_v8s*)(xr + k) : zero8;
            for (int j = 0; j < NJ; j++) {
                const int n = j * 16 + (lane & 15);
                const mgt_v8s b = n < r ? *(const mgt_v8s*)(W + (size_t)n * K + k + (lane >> 4) * 8) : zero8;
                acc[c][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc[c][j]);
            }
        }
    }
    for (int j = 0; j < NJ; j++) {
        const int n = j * 16 + (lane & 15);
        for (int i = 0; i < 8; i++) {
            const int mr = m0 + (lane >> 4) * 8 + i;
            if (mr >= M || n >= r) continue;
            const float v = (acc[0][j][i] + acc[1][j][i]) * scale;
            if (out) out[(size_t)mr * r + n] = v;
            X[(size_t)mr * ldx + K + n] = mgt_bf16(v);
        }
    }
}

// Forward adapter product t = x A^T, defines lora_t_n<NJ>_kernel.
// xb: [M, ldx] bf16 read-modify-write (columns < K hold x, tail columns receive bf16 t); A: [r, K] bf16 read; t: [M, r] f32 write; M: rows; K: in features; r: adapter rank; ldx: row stride of xb (K + r).
// Launch: ceil(M / 64) blocks, 128 threads per block.
#define MGT_LORA_T(NJ)                                                                                                                         \
    extern "C" __global__ __launch_bounds__(128) void lora_t_n##NJ##_kernel(unsigned short* xb, const unsigned short* A, float* t, int M, int K, \
                                                                            int r, int ldx) {                                                  \
        mgt_skinny<NJ>(xb, A, t, M, K, r, ldx, 1.0f);                                                                                          \
    }
// Backward adapter product dt = scale * dy B, defines lora_dt_n<NJ>_kernel; the bf16 result is appended to dyb's rows.
// dyb: [M, ldx] bf16 read-modify-write (columns < K hold dy); Bt: [r, K] bf16 read (K = out features); M: rows; K: out features; r: adapter rank; ldx: row stride of dyb (K + r); scale: adapter scale s.
// Launch: ceil(M / 64) blocks, 128 threads per block.
#define MGT_LORA_DT(NJ)                                                                                                                        \
    extern "C" __global__ __launch_bounds__(128) void lora_dt_n##NJ##_kernel(unsigned short* dyb, const unsigned short* Bt, int M, int K, int r,   \
                                                                             int ldx, float scale) {                                           \
        mgt_skinny<NJ>(dyb, Bt, nullptr, M, K, r, ldx, scale);                                                                                 \
    }
MGT_LORA_T(1)
MGT_LORA_T(2)
MGT_LORA_T(4)
MGT_LORA_DT(1)
MGT_LORA_DT(2)
MGT_LORA_DT(4)
#else
// The skinny adapter product on targets without WMMA (and, in training_lora.cu, on CUDA), with the WMMA kernels' grid: thread (row, half)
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
#endif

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

#endif // TRAINING_LORA_HIP
