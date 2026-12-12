#ifndef ACT_CU
#define ACT_CU

#include "common.cu"
#include <cuda_fp16.h>
#include <math.h>

// Sum of v across one wave; every lane receives the total.
// v: per-lane partial value.
// Wave-level helper, no launch geometry.
__device__ __forceinline__ float mg_act_wave_sum(float v) {
    return mg_warp_reduce_sum_all(v);
}
// Sum of v across the whole block; every thread receives the total.
// v: per-thread partial value; red: shared scratch of at least 32 floats (one per wave).
// block-wide helper, no launch geometry; every thread must call it.
__device__ __forceinline__ float mg_act_block_sum(float v, float* red) {
    int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = mg_act_wave_sum(v);
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += red[i];
    return t;
}
// Converts f32 to f16 with saturation at +-65504.
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ __half mg_act_to_half(float x) {
    return __float2half(fminf(fmaxf(x, -65504.f), 65504.f));
}
// GELU (tanh approximation) with the argument clamped to +-10 and the identity / zero asymptotes outside it.
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_act_gelu_tanh(float x) {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    float y = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(fminf(fmaxf(y, -10.0f), 10.0f)));
}

// Casts f32 to f16 with saturation and a scale: out[i] = to_half(in[i] * scale); used once per weight at load and for the embedding activations.
// in: [n] f32 read; out: [n] f16 write; n: element count; scale: multiplier.
// Launch: 1D, any grid size, 256 threads per block (grid-stride).
extern "C" __global__ void cast_f32_f16_kernel(const float* in, __half* out, long long n, float scale) {
    for (long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x; id < n; id += (long long)gridDim.x * blockDim.x) out[id] = mg_act_to_half(in[id] * scale);
}

// RMSNorm (gamma scale, Gemma-4 "standard" form) of fp32 rows into fp16 rows.
// in: [rows, dim] f32 read; gamma: [dim] f32 read; out: [rows, dim] f16 write; dim: row length; eps: epsilon.
// Launch: one block of 256 threads per row.
extern "C" __global__ void rmsnorm_f16_kernel(const float* in, const float* gamma, __half* out, int dim, float eps) {
    __shared__ float red[32];
    const float* r = in + (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) ss += r[d] * r[d];
    ss = mg_act_block_sum(ss, red);
    float inv = rsqrtf(ss / (float)dim + eps);
    __half* o = out + (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) o[d] = mg_act_to_half(r[d] * inv * gamma[d]);
}

// Residual update resid = (resid + RMSNorm(in) * gamma) * outScale, optionally also writing the fp16 copy of the new resid (out16 null = no copy).
// in: [rows, dim] f32 read; gamma: [dim] f32 read; resid: [rows, dim] f32 read/write; out16: [rows, dim] f16 write or null; dim: row length; eps: epsilon; outScale: scale on the sum.
// Launch: one block of 256 threads per row.
extern "C" __global__ void rmsnorm_add_f16_kernel(const float* in, const float* gamma, float* resid, __half* out16, int dim, float eps, float outScale) {
    __shared__ float red[32];
    const float* r = in + (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) ss += r[d] * r[d];
    ss = mg_act_block_sum(ss, red);
    float inv = rsqrtf(ss / (float)dim + eps);
    float* h = resid + (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = (h[d] + r[d] * inv * gamma[d]) * outScale;
        h[d] = v;
        if (out16) out16[(size_t)blockIdx.x * dim + d] = mg_act_to_half(v);
    }
}

// Inverse RoPE frequencies inv_freq[t] = theta^(-2t/hd), computed once per layer type on the GPU.
// out: [hd/2] f32 write; hd: head dim; theta: RoPE base.
// Launch: 1D, at least hd/2 threads (one block of hd/2 threads).
extern "C" __global__ void rope_invfreq_kernel(float* out, int hd, float theta) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < hd / 2) out[t] = 1.0f / powf(theta, (float)(2 * t) / (float)hd);
}

// Per (token, head chunk) of the fused [T, (nh+2*nkv)*hd] fp16 q|k|v projection: RMSNorm (q: qG, k: kG, v: unit gamma) and, for q and k, split-half (NeoX) RoPE, in place.
// qkv: [T, (nh+2*nkv)*hd] f16 read/write; qG, kG: [hd] f32 read (q / k RMSNorm gamma); pos: [T] i32 read; invFreq: [hd/2] f32 read; nh, nkv, hd: head counts and head dim; eps: epsilon.
// Launch: T*(nh+2*nkv) blocks of hd/2 threads; one block per (token, head chunk).
extern "C" __global__ void qkv_prep_f16_kernel(__half* qkv, const float* qG, const float* kG, const int* pos, const float* invFreq,
                                              int nh, int nkv, int hd, float eps) {
    __shared__ float red[32];
    int nTot = nh + 2 * nkv;
    int blk = blockIdx.x;
    int tok = blk / nTot, h = blk % nTot;
    __half* v = qkv + (size_t)tok * nTot * hd + (size_t)h * hd;
    int half = hd >> 1, t = threadIdx.x;
    float a = __half2float(v[t]), b = __half2float(v[t + half]);
    float ss = mg_act_block_sum(a * a + b * b, red);
    float inv = rsqrtf(ss / (float)hd + eps);
    const float* g = h < nh ? qG : (h < nh + nkv ? kG : nullptr);
    a = a * inv * (g ? g[t] : 1.f);
    b = b * inv * (g ? g[t + half] : 1.f);
    if (h < nh + nkv) {
        float freq = (float)pos[tok] * invFreq[t];
        float c = cosf(freq), s = sinf(freq);
        float a2 = a * c - b * s;
        float b2 = a * s + b * c;
        a = a2;
        b = b2;
    }
    v[t] = mg_act_to_half(a);
    v[t + half] = mg_act_to_half(b);
}

// GeGLU on a concatenated gate|up projection: out[t, i] = gelu_tanh(in[t, i]) * in[t, inter + i], 8 elements per thread.
// in: [T, 2*inter] f16 read (gate | up per row); out: [T, inter] f16 write; inter: intermediate size (multiple of 8); total8: T * inter / 8 work items.
// Launch: 1D, at least total8 threads, 256 threads per block.
extern "C" __global__ void geglu_cat_f16_kernel(const __half* in, __half* out, int inter, int total8) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total8) return;
    int per = inter >> 3;
    int t = id / per, i8 = id - t * per;
    const __half* r = in + (size_t)t * 2 * inter;
    for (int e = 0; e < 8; e++) {
        int i = i8 * 8 + e;
        out[(size_t)t * inter + i] = mg_act_to_half(mg_act_gelu_tanh(__half2float(r[i])) * __half2float(r[inter + i]));
    }
}

// GeGLU of separate gate and up tensors: out = gelu_tanh(a) * b (may alias a).
// a, b: [total] f16 read; out: [total] f16 write; total: element count.
// Launch: 1D, at least total threads, 256 threads per block.
extern "C" __global__ void geglu_f16_kernel(const __half* a, const __half* b, __half* out, int total) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    out[id] = mg_act_to_half(mg_act_gelu_tanh(__half2float(a[id])) * __half2float(b[id]));
}

// Mean over the tokens of each sequence (fp32 rows); a sequence of length 0 (padding of a graph-bucketed batch) gives a zero row.
// x: [tokens, D] f32 read; seqStart, seqLen: [S] i32 read; out: [S, D] f32 write; D: row width.
// Launch: one block of 256 threads per sequence.
extern "C" __global__ void segment_mean_pool_kernel(const float* x, const int* seqStart, const int* seqLen, float* out, int D) {
    int s = blockIdx.x;
    int st = seqStart[s], n = seqLen[s];
    float inv = n > 0 ? 1.f / (float)n : 0.f;  // n == 0: padding sequence of a graph-bucketed batch -> zero row
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < n; j++) acc += x[(size_t)(st + j) * D + d];
        out[(size_t)s * D + d] = acc * inv;
    }
}

// In-place L2 normalisation of every row (zero rows stay zero).
// x: [rows, D] f32 read/write; D: row width.
// Launch: one block of 256 threads per row.
extern "C" __global__ void l2norm_rows_kernel(float* x, int D) {
    __shared__ float red[32];
    float* r = x + (size_t)blockIdx.x * D;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += r[d] * r[d];
    ss = mg_act_block_sum(ss, red);
    float inv = ss > 0.f ? rsqrtf(ss) : 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) r[d] *= inv;
}

// Bidirectional varlen attention, scale 1, optional symmetric window (only for sequences longer than window+1); tiles with cnt == 0 (padding tiles of a graph-bucketed batch) do nothing.
// qkv: [T, (nh+2*nkv)*hd] f16 read; out: [T, nh*hd] f16 write; tileTok0, tileCnt, tileSeqStart, tileSeqLen: [tiles] i32 read; nh, nkv, hd: head counts and head dim; window: symmetric window or 0.
// Launch: grid (tiles, nh), blocks of 128 threads: one warp per query row, 4 warps share a 16-query tile; hd a multiple of 32 and <= 512.
extern "C" __global__ void varlen_attention_f16_kernel(const __half* qkv, __half* out, const int* tileTok0, const int* tileCnt,
                                               const int* tileSeqStart, const int* tileSeqLen, int nh, int nkv, int hd, int window) {
    const int tile = blockIdx.x, h = blockIdx.y;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int q0 = tileTok0[tile], cnt = tileCnt[tile], s0 = tileSeqStart[tile], n = tileSeqLen[tile];
    const int nTot = nh + 2 * nkv;
    const size_t RS = (size_t)nTot * hd;
    const int kvh = h / (nh / nkv);
    const int per = hd >> 5;
    for (int r = warp; r < cnt; r += nw) {
        const int tok = q0 + r, pi = tok - s0;
        int lo = 0, hi = n - 1;
        if (window > 0 && n > window + 1) {
            lo = max(0, pi - window);
            hi = min(n - 1, pi + window);
        }
        const __half* qp = qkv + (size_t)tok * RS + (size_t)h * hd;
        float q[16], acc[16];
#pragma unroll
        for (int i = 0; i < 16; i++) {
            q[i] = i < per ? __half2float(qp[lane + 32 * i]) : 0.f;
            acc[i] = 0.f;
        }
        float m = -INFINITY, l = 0.f;
        for (int j = lo; j <= hi; j++) {
            const __half* kp = qkv + (size_t)(s0 + j) * RS + (size_t)(nh + kvh) * hd;
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++)
                if (i < per) s += q[i] * __half2float(kp[lane + 32 * i]);
            s = mg_act_wave_sum(s);
            const float mn = fmaxf(m, s);
            const float a = (m == -INFINITY) ? 0.f : __expf(m - mn);
            const float p = __expf(s - mn);
            l = l * a + p;
            const __half* vp = qkv + (size_t)(s0 + j) * RS + (size_t)(nh + nkv + kvh) * hd;
#pragma unroll
            for (int i = 0; i < 16; i++)
                if (i < per) acc[i] = acc[i] * a + p * __half2float(vp[lane + 32 * i]);
            m = mn;
        }
        const float inv = l > 0.f ? 1.f / l : 0.f;
        __half* o = out + (size_t)tok * nh * hd + (size_t)h * hd;
#pragma unroll
        for (int i = 0; i < 16; i++)
            if (i < per) o[lane + 32 * i] = mg_act_to_half(acc[i] * inv);
    }
}


// Embedding lookup of an fp32 table, scaled (by sqrt(hidden) for Gemma): out[t, :] = table[ids[t], :] * scale.
// ids: [T] i32 read; table: [vocab, H] f32 read; out: [T, H] f32 write; H: hidden size; scale: multiplier.
// Launch: one block of 256 threads per token.
extern "C" __global__ void embedding_lookup_scaled_kernel(const int* ids, const float* table, float* out, int H, float scale) {
    const float* r = table + (size_t)ids[blockIdx.x] * H;
    float* o = out + (size_t)blockIdx.x * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) o[d] = r[d] * scale;
}

// fp32 projection of pooled rows (the 512 -> 768 embedding projection): out[s, n] = sum_k a[s, k] * w[n, k]; rows with seqLen[s] == 0 (padding rows of a graph-bucketed batch) are skipped.
// a: [S, K] f32 read; w: [N, K] f32 read; out: [S, N] f32 write; seqLen: [S] i32 read; N, K: output and input width (K <= 2048).
// Launch: (ceil(N/256), S) blocks of 256 threads.
extern "C" __global__ void gemm_segment_kernel(const float* a, const float* w, float* out, const int* seqLen, int N, int K) {
    __shared__ float ar[2048];
    int s = blockIdx.y;
    if (seqLen[s] == 0) return;
    for (int k = threadIdx.x; k < K; k += blockDim.x) ar[k] = a[(size_t)s * K + k];
    __syncthreads();
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const float* wr = w + (size_t)n * K;
    float acc = 0.f;
    for (int k = 0; k < K; k++) acc += ar[k] * wr[k];
    out[(size_t)s * N + n] = acc;
}

// Tile edge (outputs per block side) and k step of the portable GEMM; the 16x16 threads own 4x4 outputs each.
#define MG_ACT_PG_T 64
#define MG_ACT_PG_K 16
// Portable fp16 GEMM (no matrix-unit builtins, any m, n, k): C[m, n] = A[m, k] . W[n, k]^T with fp32 accumulation and fp16 (out32 == 0) or fp32 output; 64x64 tile, 16x16 threads of 4x4 outputs, k staged through shared memory in steps of 16.
// A: [m, k] f16 read; W: [n, k] f16 read; C: [m, n] f16 or f32 write; m, n, k: shape; out32: nonzero = fp32 output.
// Launch: (ceil(n/64), ceil(m/64)) blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256) gemm_f16_kernel(const __half* A, const __half* W, void* C, int m, int n, int k, int out32) {
    __shared__ float As[MG_ACT_PG_K][MG_ACT_PG_T + 1];
    __shared__ float Ws[MG_ACT_PG_K][MG_ACT_PG_T + 1];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int row0 = blockIdx.y * MG_ACT_PG_T, col0 = blockIdx.x * MG_ACT_PG_T;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < k; k0 += MG_ACT_PG_K) {
        for (int i = threadIdx.x; i < MG_ACT_PG_T * MG_ACT_PG_K; i += 256) {
            const int r = i / MG_ACT_PG_K, c = i % MG_ACT_PG_K;
            const int gk = k0 + c, gr = row0 + r, gc = col0 + r;
            As[c][r] = (gr < m && gk < k) ? __half2float(A[(size_t)gr * k + gk]) : 0.f;
            Ws[c][r] = (gc < n && gk < k) ? __half2float(W[(size_t)gc * k + gk]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < MG_ACT_PG_K; kk++) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; i++) {
                a[i] = As[kk][ty * 4 + i];
                b[i] = Ws[kk][tx * 4 + i];
            }
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = row0 + ty * 4 + i;
        if (row >= m) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int col = col0 + tx * 4 + j;
            if (col >= n) continue;
            if (out32) ((float*)C)[(size_t)row * n + col] = acc[i][j];
            else ((__half*)C)[(size_t)row * n + col] = mg_act_to_half(acc[i][j]);
        }
    }
}

#endif // ACT_CU
