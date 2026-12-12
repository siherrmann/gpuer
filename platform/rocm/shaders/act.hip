#ifndef ACT_HIP
#define ACT_HIP

#include "common.hip"

typedef _Float16 mg_act_half;
typedef _Float16 mg_act_v8h __attribute__((ext_vector_type(8)));
typedef float mg_act_v8f __attribute__((ext_vector_type(8)));

// Sum of v across one wave; every lane receives the total.
// v: per-lane partial value.
// Wave-level helper, no launch geometry.
__device__ __forceinline__ float mg_act_wave_sum(float v) {
    return mg_warp_reduce_sum_all(v);
}
// Maximum of v across one wave; every lane receives the result.
// v: per-lane value.
// Wave-level helper, no launch geometry.
__device__ __forceinline__ float mg_act_wave_max(float v) {
    return mg_warp_reduce_max_all(v);
}
// Sum of v across the whole block; every thread receives the total.
// v: per-thread partial value; red: shared scratch of at least 32 floats (one per wave).
// block-wide helper, no launch geometry; every thread must call it.
__device__ __forceinline__ float mg_act_block_sum(float v, float* red) {
    int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, nw = (blockDim.x + warpSize - 1) / warpSize;
    v = mg_act_wave_sum(v);
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; i++) t += red[i];
    return t;
}
// Maximum of v across the whole block; every thread receives the result.
// v: per-thread value; red: shared scratch of at least 32 floats (one per wave).
// block-wide helper, no launch geometry; every thread must call it.
__device__ __forceinline__ float mg_act_block_max(float v, float* red) {
    int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, nw = (blockDim.x + warpSize - 1) / warpSize;
    v = mg_act_wave_max(v);
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < nw; i++) t = fmaxf(t, red[i]);
    return t;
}
// Converts f32 to f16 with saturation at +-65504.
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ mg_act_half mg_act_to_half(float x) {
    return (mg_act_half)fminf(fmaxf(x, -65504.f), 65504.f);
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
extern "C" __global__ void cast_f32_f16_kernel(const float* in, mg_act_half* out, long long n, float scale) {
    for (long long id = (long long)blockIdx.x * blockDim.x + threadIdx.x; id < n; id += (long long)gridDim.x * blockDim.x) out[id] = mg_act_to_half(in[id] * scale);
}

// RMSNorm (gamma scale, Gemma-4 "standard" form) of fp32 rows into fp16 rows.
// in: [rows, dim] f32 read; gamma: [dim] f32 read; out: [rows, dim] f16 write; dim: row length; eps: epsilon.
// Launch: one block of 256 threads per row.
extern "C" __global__ void rmsnorm_f16_kernel(const float* in, const float* gamma, mg_act_half* out, int dim, float eps) {
    __shared__ float red[32];
    const float* r = in + (size_t)blockIdx.x * dim;
    float ss = 0.f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) ss += r[d] * r[d];
    ss = mg_act_block_sum(ss, red);
    float inv = rsqrtf(ss / (float)dim + eps);
    mg_act_half* o = out + (size_t)blockIdx.x * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) o[d] = mg_act_to_half(r[d] * inv * gamma[d]);
}

// Residual update resid = (resid + RMSNorm(in) * gamma) * outScale, optionally also writing the fp16 copy of the new resid (out16 null = no copy).
// in: [rows, dim] f32 read; gamma: [dim] f32 read; resid: [rows, dim] f32 read/write; out16: [rows, dim] f16 write or null; dim: row length; eps: epsilon; outScale: scale on the sum.
// Launch: one block of 256 threads per row.
extern "C" __global__ void rmsnorm_add_f16_kernel(const float* in, const float* gamma, float* resid, mg_act_half* out16, int dim, float eps, float outScale) {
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
extern "C" __global__ void qkv_prep_f16_kernel(mg_act_half* qkv, const float* qG, const float* kG, const int* pos, const float* invFreq,
                                              int nh, int nkv, int hd, float eps) {
    __shared__ float red[32];
    int nTot = nh + 2 * nkv;
    int blk = blockIdx.x;
    int tok = blk / nTot, h = blk % nTot;
    mg_act_half* v = qkv + (size_t)tok * nTot * hd + (size_t)h * hd;
    int half = hd >> 1, t = threadIdx.x;
    float a = (float)v[t], b = (float)v[t + half];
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
extern "C" __global__ void geglu_cat_f16_kernel(const mg_act_half* in, mg_act_half* out, int inter, int total8) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total8) return;
    int per = inter >> 3;
    int t = id / per, i8 = id - t * per;
    const mg_act_half* r = in + (size_t)t * 2 * inter;
    mg_act_v8h g = *(const mg_act_v8h*)(r + i8 * 8);
    mg_act_v8h u = *(const mg_act_v8h*)(r + inter + i8 * 8);
    mg_act_v8h o;
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] = mg_act_to_half(mg_act_gelu_tanh((float)g[e]) * (float)u[e]);
    *(mg_act_v8h*)(out + (size_t)t * inter + i8 * 8) = o;
}

// GeGLU of separate gate and up tensors: out = gelu_tanh(a) * b (may alias a).
// a, b: [total] f16 read; out: [total] f16 write; total: element count.
// Launch: 1D, at least total threads, 256 threads per block.
extern "C" __global__ void geglu_f16_kernel(const mg_act_half* a, const mg_act_half* b, mg_act_half* out, int total) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= total) return;
    out[id] = mg_act_to_half(mg_act_gelu_tanh((float)a[id]) * (float)b[id]);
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

#if (defined(__gfx1200__) || defined(__gfx1201__)) && __AMDGCN_WAVEFRONT_SIZE == 32  /* the WMMA builtins are wave32-only; every other arch / wave64 build uses the portable kernels */
// fp16 GEMM C[m, n] = A[m, k] . W[n, k]^T with fp32 accumulation and fp16 (out32 == 0) or fp32 output on the matrix units (WMMA 16x16x16, gfx12 wave32 only); operands are read straight from global memory; gemm_f16_kernel serves every other architecture.
// A: [m, k] f16 read; W: [n, k] f16 read; C: [m, n] f16 or f32 write; m, n, k: shape (k % 16 == 0); out32: nonzero = fp32 output.
// Launch: (ceil(n/64), ceil(m/64)) blocks of 128 threads; 4 waves per block tile, 32x32 outputs per wave.
extern "C" __global__ void __launch_bounds__(128) gemm_wmma_f16_kernel(const mg_act_half* A, const mg_act_half* W, void* C, int m, int n, int k, int out32) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int qi = lane & 15, hf = lane >> 4;
    const int rb = blockIdx.y * 64 + (wave >> 1) * 32;
    const int cb = blockIdx.x * 64 + (wave & 1) * 32;
    const mg_act_v8h zero8 = (mg_act_v8h){0, 0, 0, 0, 0, 0, 0, 0};
    const mg_act_half* ap[2];
    const mg_act_half* wp[2];
    bool av[2], wv[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        int r = rb + i * 16 + qi, c = cb + i * 16 + qi;
        av[i] = r < m;
        wv[i] = c < n;
        ap[i] = A + (size_t)(av[i] ? r : 0) * k + hf * 8;
        wp[i] = W + (size_t)(wv[i] ? c : 0) * k + hf * 8;
    }
    mg_act_v8f acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) acc[i][j] = (mg_act_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int kk = 0; kk < k; kk += 16) {
        mg_act_v8h a0 = av[0] ? *(const mg_act_v8h*)(ap[0] + kk) : zero8;
        mg_act_v8h a1 = av[1] ? *(const mg_act_v8h*)(ap[1] + kk) : zero8;
        mg_act_v8h b0 = wv[0] ? *(const mg_act_v8h*)(wp[0] + kk) : zero8;
        mg_act_v8h b1 = wv[1] ? *(const mg_act_v8h*)(wp[1] + kk) : zero8;
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc[0][1]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[1][0]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc[1][1]);
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int col = cb + j * 16 + qi;
            if (col >= n) continue;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                int row = rb + i * 16 + hf * 8 + e;
                if (row >= m) continue;
                if (out32) ((float*)C)[(size_t)row * n + col] = acc[i][j][e];
                else ((mg_act_half*)C)[(size_t)row * n + col] = mg_act_to_half(acc[i][j][e]);
            }
        }
}
#endif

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

#if (defined(__gfx1200__) || defined(__gfx1201__)) && __AMDGCN_WAVEFRONT_SIZE == 32  /* the WMMA builtins are wave32-only; every other arch / wave64 build uses the portable kernels */
#define MG_ACT_VS 24 /* LDS row stride (halfs) of the transposed V tile: 16 keys + padding */

// Bidirectional varlen attention on WMMA, scale 1: one wave per (16-query tile, head, 256-wide slice of the head dim).
// qkv: [T, (nh+2*nkv)*hd] f16 read; out: [T, nh*hd] f16 write; tileTok0, tileCnt, tileSeqStart, tileSeqLen: [tiles] i32 read (first token, token count, sequence start and length); nh, nkv: head counts; window: symmetric window (0 = none, applies to sequences longer than window+1); sV: LDS V tile; HD: head dim.
// Launch: called from varlen_attention_wmma_f16_kernel, grid (tiles, nh, hd/256), 32 threads.
// Scores are computed transposed (S^T = K Q^T, keys on the accumulator rows) so the accumulator registers are directly the A operand of O = P V; the V tile is transposed through LDS; online softmax.
template <int HD>
__device__ __forceinline__ void mg_act_attn_wmma(const mg_act_half* qkv, mg_act_half* out, const int* tileTok0, const int* tileCnt,
                                             const int* tileSeqStart, const int* tileSeqLen, int nh, int nkv, int window, mg_act_half* sV) {
    constexpr int OD = HD > 256 ? 256 : HD;  // output columns per block
    constexpr int NT = OD / 16;
    const int tile = blockIdx.x, h = blockIdx.y, d0 = blockIdx.z * OD;
    const int lane = threadIdx.x, qi = lane & 15, hf = lane >> 4;
    const int q0 = tileTok0[tile], cnt = tileCnt[tile], s0 = tileSeqStart[tile], n = tileSeqLen[tile];
    const int pi0 = q0 - s0;
    const bool windowed = window > 0 && n > window + 1;
    int lo = 0, hi = n - 1;
    if (windowed) {
        lo = max(0, pi0 - window);
        hi = min(n - 1, pi0 + cnt - 1 + window);
    }
    const int nTot = nh + 2 * nkv;
    const size_t RS = (size_t)nTot * HD;
    const int kvh = h / (nh / nkv);
    const bool qvalid = qi < cnt;
    const int piq = pi0 + qi;  // position of this lane's query inside its sequence
    const mg_act_half* qp = qkv + (size_t)(q0 + (qvalid ? qi : 0)) * RS + (size_t)h * HD;
    const mg_act_half* kp = qkv + (size_t)s0 * RS + (size_t)(nh + kvh) * HD;
    const mg_act_half* vp = qkv + (size_t)s0 * RS + (size_t)(nh + nkv + kvh) * HD;

    mg_act_v8f acc[NT];
#pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = (mg_act_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.f;
    const mg_act_v8h zero8 = (mg_act_v8h){0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = lo; kb <= hi; kb += 16) {
        // S^T tile: rows = keys kb + hf*8 + i, column = query qi
        const int krow = kb + qi;  // A operand row of this lane
        const bool kvalid = krow <= hi;
        const mg_act_half* kr = kp + (size_t)(kvalid ? krow : 0) * RS;
        mg_act_v8f s = (mg_act_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int dc = 0; dc < HD / 16; dc++) {
            mg_act_v8h a = kvalid ? *(const mg_act_v8h*)(kr + dc * 16 + hf * 8) : zero8;
            mg_act_v8h b = qvalid ? *(const mg_act_v8h*)(qp + dc * 16 + hf * 8) : zero8;
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, s);
        }
        float x[8];
        float tmax = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int key = kb + hf * 8 + i;
            bool ok = qvalid && key <= hi && (!windowed || (key - piq <= window && piq - key <= window));
            x[i] = ok ? s[i] : -INFINITY;
            tmax = fmaxf(tmax, x[i]);
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16));
        float mn = fmaxf(m, tmax);
        float alpha = (mn == -INFINITY) ? 1.0f : expf(m - mn);
        m = mn;
        mg_act_v8h pa;
        float psum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float p = (x[i] == -INFINITY) ? 0.0f : expf(x[i] - mn);
            psum += p;
            pa[i] = (mg_act_half)p;
        }
        l = l * alpha + psum;
        if (__any(alpha != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float a = __shfl(alpha, hf * 8 + i);
#pragma unroll
                for (int t = 0; t < NT; t++) acc[t][i] *= a;
            }
        }
        // stage V[kb..kb+15][d0..d0+OD) transposed: sV[d][key]
#pragma unroll 4
        for (int j = 0; j < OD / 16; j++) {
            int dchunk = hf + 2 * j;  // 8-wide chunk index inside OD
            int key = kb + qi;
            mg_act_v8h v = (key <= hi) ? *(const mg_act_v8h*)(vp + (size_t)key * RS + d0 + dchunk * 8) : zero8;
#pragma unroll
            for (int e = 0; e < 8; e++) sV[(dchunk * 8 + e) * MG_ACT_VS + qi] = v[e];
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < NT; t++) {
            mg_act_v8h b = *(const mg_act_v8h*)(sV + (t * 16 + qi) * MG_ACT_VS + hf * 8);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, b, acc[t]);
        }
        __syncthreads();
    }
    float lsum = l + __shfl_xor(l, 16);
    float inv = lsum > 0.f ? 1.0f / lsum : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = hf * 8 + i;
        float iv = __shfl(inv, r);
        if (r >= cnt) continue;
        mg_act_half* o = out + (size_t)(q0 + r) * nh * HD + (size_t)h * HD + d0;
#pragma unroll
        for (int t = 0; t < NT; t++) o[t * 16 + qi] = mg_act_to_half(acc[t][i] * iv);
    }
}

// Bidirectional varlen attention, scale 1, optional symmetric window (only for sequences longer than window+1); tiles with cnt == 0 (padding tiles of a graph-bucketed batch) do nothing.
// qkv: [T, (nh+2*nkv)*hd] f16 read; out: [T, nh*hd] f16 write; tileTok0, tileCnt, tileSeqStart, tileSeqLen: [tiles] i32 read; nh, nkv, hd: head counts and head dim; window: symmetric window or 0.
// Launch: grid (tiles, nh, hd/256), blocks of 32 threads (gfx12 WMMA path only; varlen_attention_f16_kernel serves other architectures).
extern "C" __global__ void __launch_bounds__(32) varlen_attention_wmma_f16_kernel(const mg_act_half* qkv, mg_act_half* out, const int* tileTok0, const int* tileCnt,
                                                                 const int* tileSeqStart, const int* tileSeqLen, int nh, int nkv, int hd, int window) {
    __shared__ mg_act_half sV[256 * MG_ACT_VS] __attribute__((aligned(16)));  // one LDS tile shared by both instantiations
    if (hd == 256) mg_act_attn_wmma<256>(qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen, nh, nkv, window, sV);
    else if (hd == 512) mg_act_attn_wmma<512>(qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen, nh, nkv, window, sV);
}
#endif

// Tile edge (outputs per block side) and k step of the portable GEMM; the 16x16 threads own 4x4 outputs each.
#define MG_ACT_PG_T 64
#define MG_ACT_PG_K 16
// Portable fp16 GEMM (no matrix-unit builtins, any m, n, k): C[m, n] = A[m, k] . W[n, k]^T with fp32 accumulation and fp16 (out32 == 0) or fp32 output; 64x64 tile, 16x16 threads of 4x4 outputs, k staged through shared memory in steps of 16.
// A: [m, k] f16 read; W: [n, k] f16 read; C: [m, n] f16 or f32 write; m, n, k: shape; out32: nonzero = fp32 output.
// Launch: (ceil(n/64), ceil(m/64)) blocks of 256 threads.
extern "C" __global__ void __launch_bounds__(256) gemm_f16_kernel(const mg_act_half* A, const mg_act_half* W, void* C, int m, int n, int k, int out32) {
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
            const int r = i / MG_ACT_PG_K, c = i % MG_ACT_PG_K;  // consecutive threads read consecutive k of one row
            const int gk = k0 + c, gr = row0 + r, gc = col0 + r;
            As[c][r] = (gr < m && gk < k) ? (float)A[(size_t)gr * k + gk] : 0.f;
            Ws[c][r] = (gc < n && gk < k) ? (float)W[(size_t)gc * k + gk] : 0.f;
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
            else ((mg_act_half*)C)[(size_t)row * n + col] = mg_act_to_half(acc[i][j]);
        }
    }
}

// Portable bidirectional varlen attention (scale 1, optional symmetric window): the block walks the tile's queries, scores 256 keys per step (one key per thread), keeps an online softmax and owns hd/256 output columns per thread; hd <= 512.
// qkv: [T, (nh+2*nkv)*hd] f16 read; out: [T, nh*hd] f16 write; tileTok0, tileCnt, tileSeqStart, tileSeqLen: [tiles] i32 read; nh, nkv, hd: head counts and head dim; window: symmetric window or 0.
// Launch: (tiles, nh) blocks of 256 threads; tiles with cnt == 0 do nothing.
extern "C" __global__ void __launch_bounds__(256) varlen_attention_f16_kernel(const mg_act_half* qkv, mg_act_half* out, const int* tileTok0, const int* tileCnt,
                                                                           const int* tileSeqStart, const int* tileSeqLen, int nh, int nkv, int hd, int window) {
    __shared__ float sq[512];
    __shared__ float sp[256];
    __shared__ float red[32];
    const int tile = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int q0 = tileTok0[tile], cnt = tileCnt[tile], s0 = tileSeqStart[tile], n = tileSeqLen[tile];
    if (cnt <= 0) return;
    const int pi0 = q0 - s0;
    const bool windowed = window > 0 && n > window + 1;
    const int nTot = nh + 2 * nkv;
    const size_t RS = (size_t)nTot * hd;
    const int kvh = h / (nh / nkv);
    const mg_act_half* kp = qkv + (size_t)s0 * RS + (size_t)(nh + kvh) * hd;
    const mg_act_half* vp = qkv + (size_t)s0 * RS + (size_t)(nh + nkv + kvh) * hd;
    for (int r = 0; r < cnt; r++) {
        const mg_act_half* qr = qkv + (size_t)(q0 + r) * RS + (size_t)h * hd;
        __syncthreads();  // sq is reused by the next query
        for (int d = tid; d < hd; d += 256) sq[d] = (float)qr[d];
        __syncthreads();
        const int piq = pi0 + r;
        int lo = 0, hi = n - 1;
        if (windowed) {
            lo = max(0, piq - window);
            hi = min(n - 1, piq + window);
        }
        float m = -INFINITY, l = 0.f, acc0 = 0.f, acc1 = 0.f;
        for (int kb = lo; kb <= hi; kb += 256) {
            const int key = kb + tid;
            float s = -INFINITY;
            if (key <= hi) {
                const mg_act_half* kr = kp + (size_t)key * RS;
                float dot = 0.f;
                for (int d = 0; d < hd; d++) dot += sq[d] * (float)kr[d];
                s = dot;
            }
            const float mn = fmaxf(m, mg_act_block_max(s, red));
            const float alpha = (mn == -INFINITY) ? 1.0f : expf(m - mn);
            const float p = (s == -INFINITY) ? 0.0f : expf(s - mn);
            sp[tid] = p;
            const float psum = mg_act_block_sum(p, red);  // the barriers inside also publish sp
            l = l * alpha + psum;
            m = mn;
            const int ck = min(256, hi - kb + 1);
            if (tid < hd) {
                float a = acc0 * alpha;
                for (int j = 0; j < ck; j++) a += sp[j] * (float)vp[(size_t)(kb + j) * RS + tid];
                acc0 = a;
            }
            if (tid + 256 < hd) {
                float a = acc1 * alpha;
                for (int j = 0; j < ck; j++) a += sp[j] * (float)vp[(size_t)(kb + j) * RS + tid + 256];
                acc1 = a;
            }
            __syncthreads();  // sp is rewritten by the next chunk
        }
        const float inv = l > 0.f ? 1.0f / l : 0.f;
        mg_act_half* o = out + (size_t)(q0 + r) * nh * hd + (size_t)h * hd;
        if (tid < hd) o[tid] = mg_act_to_half(acc0 * inv);
        if (tid + 256 < hd) o[tid + 256] = mg_act_to_half(acc1 * inv);
    }
}

#endif // ACT_HIP
