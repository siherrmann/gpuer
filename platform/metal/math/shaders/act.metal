#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// Converts f32 to f16 with saturation at +-65504.
// x: input value.
// Per-thread helper, no launch geometry.
inline half mg_act_to_half(float x) {
    return (half)clamp(x, -65504.0f, 65504.0f);
}
// GELU (tanh approximation) with the argument clamped to +-10 and the identity / zero asymptotes outside it.
// x: input value.
// Per-thread helper, no launch geometry.
inline float mg_act_gelu_tanh(float x) {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    float y = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(clamp(y, -10.0f, 10.0f)));
}
// Sum of v across the whole threadgroup; every thread receives the total.
// v: per-thread partial value; red: threadgroup scratch of at least 32 floats (one per wave).
// threadgroup-wide helper, no launch geometry; every thread must call it.
inline float mg_act_block_sum(float v, threadgroup float* red, uint tid, uint tgsize) {
    uint lane = tid & 31, wave = tid >> 5, nw = (tgsize + 31) >> 5;
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) red[wave] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < nw; i++) t += red[i];
    return t;
}

// Inverse RoPE frequencies inv_freq[t] = theta^(-2t/hd), computed once per layer type on the GPU.
// out: [hd/2] f32 write; hd: head dim; theta: RoPE base.
// Launch: 1D, at least hd/2 threads (one threadgroup of hd/2 threads).
kernel void rope_invfreq_kernel(device float* out [[buffer(0)]], constant int& hd [[buffer(1)]], constant float& theta [[buffer(2)]],
                              uint t [[thread_position_in_grid]]) {
    if ((int)t < hd / 2) out[t] = 1.0f / pow(theta, (float)(2 * (int)t) / (float)hd);
}

// Casts f32 to f16 with saturation and a scale: out[i] = to_half(in[i] * scale); used once per weight at load and for the embedding activations.
// in: [n] f32 read; out: [n] f16 write; n: element count; scale: multiplier.
// Launch: 1D, any grid size, 256 threads per threadgroup (grid-stride).
kernel void cast_f32_f16_kernel(device const float* in [[buffer(0)]], device half* out [[buffer(1)]], constant ulong& n [[buffer(2)]],
                                constant float& scale [[buffer(3)]], uint id [[thread_position_in_grid]], uint total [[threads_per_grid]]) {
    for (ulong i = id; i < n; i += total) out[i] = mg_act_to_half(in[i] * scale);
}

// Embedding lookup of an fp32 table, scaled (by sqrt(hidden) for Gemma): out[t, :] = table[ids[t], :] * scale.
// ids: [T] i32 read; table: [vocab, H] f32 read; out: [T, H] f32 write; H: hidden size; scale: multiplier.
// Launch: one threadgroup of 256 threads per token.
kernel void embedding_lookup_scaled_kernel(device const int* ids [[buffer(0)]], device const float* table [[buffer(1)]], device float* out [[buffer(2)]],
                             constant int& H [[buffer(3)]], constant float& scale [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint tgsize [[threads_per_threadgroup]]) {
    device const float* r = table + (ulong)ids[row] * H;
    device float* o = out + (ulong)row * H;
    for (int d = (int)tid; d < H; d += (int)tgsize) o[d] = r[d] * scale;
}

// RMSNorm (gamma scale, Gemma-4 "standard" form) of fp32 rows into fp16 rows.
// in: [rows, dim] f32 read; gamma: [dim] f32 read; out: [rows, dim] f16 write; dim: row length; eps: epsilon.
// Launch: one threadgroup of 256 threads per row.
kernel void rmsnorm_f16_kernel(device const float* in [[buffer(0)]], device const float* gamma [[buffer(1)]], device half* out [[buffer(2)]],
                                  constant int& dim [[buffer(3)]], constant float& eps [[buffer(4)]],
                                  uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                                  uint tgsize [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    device const float* r = in + (ulong)row * dim;
    float ss = 0.0f;
    for (int d = (int)tid; d < dim; d += (int)tgsize) ss += r[d] * r[d];
    ss = mg_act_block_sum(ss, red, tid, tgsize);
    float inv = rsqrt(ss / (float)dim + eps);
    device half* o = out + (ulong)row * dim;
    for (int d = (int)tid; d < dim; d += (int)tgsize) o[d] = mg_act_to_half(r[d] * inv * gamma[d]);
}

// Residual update resid = (resid + RMSNorm(in) * gamma) * outScale, optionally also writing the fp16 copy of the new resid (out16 null = no copy).
// in: [rows, dim] f32 read; gamma: [dim] f32 read; resid: [rows, dim] f32 read/write; out16: [rows, dim] f16 write or null; dim: row length; eps: epsilon; outScale: scale on the sum.
// Launch: one threadgroup of 256 threads per row.
kernel void rmsnorm_add_f16_kernel(device const float* in [[buffer(0)]], device const float* gamma [[buffer(1)]], device float* resid [[buffer(2)]],
                                  device half* out16 [[buffer(3)]], constant int& dim [[buffer(4)]], constant float& eps [[buffer(5)]],
                                  constant float& outScale [[buffer(6)]],
                                  uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                                  uint tgsize [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    device const float* r = in + (ulong)row * dim;
    float ss = 0.0f;
    for (int d = (int)tid; d < dim; d += (int)tgsize) ss += r[d] * r[d];
    ss = mg_act_block_sum(ss, red, tid, tgsize);
    float inv = rsqrt(ss / (float)dim + eps);
    device float* h = resid + (ulong)row * dim;
    for (int d = (int)tid; d < dim; d += (int)tgsize) {
        float v = (h[d] + r[d] * inv * gamma[d]) * outScale;
        h[d] = v;
        if (out16 != nullptr) out16[(ulong)row * dim + d] = mg_act_to_half(v);
    }
}

// Per (token, head chunk) of the fused [T, (nh+2*nkv)*hd] fp16 q|k|v projection: RMSNorm (q: qG, k: kG, v: unit gamma) and, for q and k, split-half (NeoX) RoPE, in place.
// qkv: [T, (nh+2*nkv)*hd] f16 read/write; qG, kG: [hd] f32 read (q / k RMSNorm gamma); pos: [T] i32 read; invFreq: [hd/2] f32 read; nh, nkv, hd: head counts and head dim; eps: epsilon.
// Launch: T*(nh+2*nkv) threadgroups of hd/2 threads; one threadgroup per (token, head chunk).
kernel void qkv_prep_f16_kernel(device half* qkv [[buffer(0)]], device const float* qG [[buffer(1)]], device const float* kG [[buffer(2)]],
                               device const int* pos [[buffer(3)]], device const float* invFreq [[buffer(4)]],
                               constant int& nh [[buffer(5)]], constant int& nkv [[buffer(6)]], constant int& hd [[buffer(7)]],
                               constant float& eps [[buffer(8)]],
                               uint blk [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                               uint tgsize [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    int nTot = nh + 2 * nkv;
    int tok = (int)blk / nTot, h = (int)blk % nTot;
    device half* v = qkv + (ulong)tok * nTot * hd + (ulong)h * hd;
    int half_ = hd >> 1;
    float a = (float)v[t], b = (float)v[t + half_];
    float ss = mg_act_block_sum(a * a + b * b, red, t, tgsize);
    float inv = rsqrt(ss / (float)hd + eps);
    float ga = 1.0f, gb = 1.0f;
    if (h < nh) { ga = qG[t]; gb = qG[t + half_]; }
    else if (h < nh + nkv) { ga = kG[t]; gb = kG[t + half_]; }
    a = a * inv * ga;
    b = b * inv * gb;
    if (h < nh + nkv) {
        float freq = (float)pos[tok] * invFreq[t];
        float c = cos(freq), s = sin(freq);
        float a2 = a * c - b * s;
        float b2 = a * s + b * c;
        a = a2;
        b = b2;
    }
    v[t] = mg_act_to_half(a);
    v[t + half_] = mg_act_to_half(b);
}

// GeGLU on a concatenated gate|up projection: out[t, i] = gelu_tanh(in[t, i]) * in[t, inter + i], 8 elements per thread.
// in: [T, 2*inter] f16 read (gate | up per row); out: [T, inter] f16 write; inter: intermediate size (multiple of 8); total8: T * inter / 8 work items.
// Launch: 1D, at least total8 threads, 256 threads per threadgroup.
kernel void geglu_cat_f16_kernel(device const half* in [[buffer(0)]], device half* out [[buffer(1)]], constant int& inter [[buffer(2)]],
                                constant int& total8 [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    if ((int)id >= total8) return;
    int per = inter >> 3;
    int t = (int)id / per, i8 = (int)id - t * per;
    device const half* r = in + (ulong)t * 2 * inter;
    for (int e = 0; e < 8; e++) {
        int i = i8 * 8 + e;
        out[(ulong)t * inter + i] = mg_act_to_half(mg_act_gelu_tanh((float)r[i]) * (float)r[inter + i]);
    }
}

// GeGLU of separate gate and up tensors: out = gelu_tanh(a) * b (may alias a).
// a, b: [total] f16 read; out: [total] f16 write; total: element count.
// Launch: 1D, at least total threads, 256 threads per threadgroup.
kernel void geglu_f16_kernel(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]], device half* out [[buffer(2)]],
                             constant int& total [[buffer(3)]], uint id [[thread_position_in_grid]]) {
    if ((int)id >= total) return;
    out[id] = mg_act_to_half(mg_act_gelu_tanh((float)a[id]) * (float)b[id]);
}

// Mean over the tokens of each sequence (fp32 rows); a sequence of length 0 (padding of a graph-bucketed batch) gives a zero row.
// x: [tokens, D] f32 read; seqStart, seqLen: [S] i32 read; out: [S, D] f32 write; D: row width.
// Launch: one threadgroup of 256 threads per sequence.
kernel void segment_mean_pool_kernel(device const float* x [[buffer(0)]], device const int* seqStart [[buffer(1)]], device const int* seqLen [[buffer(2)]],
                               device float* out [[buffer(3)]], constant int& D [[buffer(4)]],
                               uint s [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                               uint tgsize [[threads_per_threadgroup]]) {
    int st = seqStart[s], n = seqLen[s];
    float inv = n > 0 ? 1.0f / (float)n : 0.0f;
    for (int d = (int)tid; d < D; d += (int)tgsize) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += x[(ulong)(st + j) * D + d];
        out[(ulong)s * D + d] = acc * inv;
    }
}

// fp32 projection of pooled rows (the 512 -> 768 embedding projection): out[s, n] = sum_k a[s, k] * w[n, k]; rows with seqLen[s] == 0 (padding rows of a graph-bucketed batch) are skipped.
// a: [S, K] f32 read; w: [N, K] f32 read; out: [S, N] f32 write; seqLen: [S] i32 read; N, K: output and input width (K <= 2048).
// Launch: (ceil(N/256), S) threadgroups of 256 threads.
kernel void gemm_segment_kernel(device const float* a [[buffer(0)]], device const float* w [[buffer(1)]], device float* out [[buffer(2)]],
                                 device const int* seqLen [[buffer(3)]], constant int& N [[buffer(4)]], constant int& K [[buffer(5)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint2 tid__v [[thread_position_in_threadgroup]],
                                 uint2 tgsize__v [[threads_per_threadgroup]]) { const uint tid = tid__v.x; const uint tgsize = tgsize__v.x;
    threadgroup float ar[2048];
    uint s = tg.y;
    if (seqLen[s] == 0) return;
    for (int k = (int)tid; k < K; k += (int)tgsize) ar[k] = a[(ulong)s * K + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int n = (int)(tg.x * tgsize + tid);
    if (n >= N) return;
    device const float* wr = w + (ulong)n * K;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += ar[k] * wr[k];
    out[(ulong)s * N + n] = acc;
}

// In-place L2 normalisation of every row (zero rows stay zero).
// x: [rows, D] f32 read/write; D: row width.
// Launch: one threadgroup of 256 threads per row.
kernel void l2norm_rows_kernel(device float* x [[buffer(0)]], constant int& D [[buffer(1)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                             uint tgsize [[threads_per_threadgroup]]) {
    threadgroup float red[32];
    device float* r = x + (ulong)row * D;
    float ss = 0.0f;
    for (int d = (int)tid; d < D; d += (int)tgsize) ss += r[d] * r[d];
    ss = mg_act_block_sum(ss, red, tid, tgsize);
    float inv = ss > 0.0f ? rsqrt(ss) : 0.0f;
    for (int d = (int)tid; d < D; d += (int)tgsize) r[d] *= inv;
}

// Bidirectional varlen attention, scale 1, optional symmetric window (only for sequences longer than window+1); tiles with cnt == 0 (padding tiles of a graph-bucketed batch) do nothing.
// qkv: [T, (nh+2*nkv)*hd] f16 read; out: [T, nh*hd] f16 write; tileTok0, tileCnt, tileSeqStart, tileSeqLen: [tiles] i32 read; nh, nkv, hd: head counts and head dim; window: symmetric window or 0.
// Launch: grid (tiles, nh), threadgroups of 128 threads: one SIMD group per query row, 4 SIMD groups share a 16-query tile; hd a multiple of 32 and <= 512.
kernel void varlen_attention_f16_kernel(device const half* qkv [[buffer(0)]], device half* out [[buffer(1)]], device const int* tileTok0 [[buffer(2)]],
                           device const int* tileCnt [[buffer(3)]], device const int* tileSeqStart [[buffer(4)]],
                           device const int* tileSeqLen [[buffer(5)]], constant int& nh [[buffer(6)]], constant int& nkv [[buffer(7)]],
                           constant int& hd [[buffer(8)]], constant int& window [[buffer(9)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint2 tid__v [[thread_position_in_threadgroup]],
                           uint2 tgsize__v [[threads_per_threadgroup]]) { const uint tid = tid__v.x; const uint tgsize = tgsize__v.x;
    const int tile = (int)tg.x, h = (int)tg.y;
    const uint lane = tid & 31, warp = tid >> 5, nw = tgsize >> 5;
    const int q0 = tileTok0[tile], cnt = tileCnt[tile], s0 = tileSeqStart[tile], n = tileSeqLen[tile];
    const int nTot = nh + 2 * nkv;
    const ulong RS = (ulong)nTot * hd;
    const int kvh = h / (nh / nkv);
    const int per = hd >> 5;
    for (int r = (int)warp; r < cnt; r += (int)nw) {
        const int tok = q0 + r, pi = tok - s0;
        int lo = 0, hi = n - 1;
        if (window > 0 && n > window + 1) {
            lo = max(0, pi - window);
            hi = min(n - 1, pi + window);
        }
        device const half* qp = qkv + (ulong)tok * RS + (ulong)h * hd;
        float q[16], acc[16];
        for (int i = 0; i < 16; i++) {
            q[i] = i < per ? (float)qp[lane + 32 * i] : 0.0f;
            acc[i] = 0.0f;
        }
        float m = -INFINITY, l = 0.0f;
        for (int j = lo; j <= hi; j++) {
            device const half* kp = qkv + (ulong)(s0 + j) * RS + (ulong)(nh + kvh) * hd;
            float s = 0.0f;
            for (int i = 0; i < 16; i++)
                if (i < per) s += q[i] * (float)kp[lane + 32 * i];
            s = simd_sum(s);
            const float mn = max(m, s);
            const float a = (m == -INFINITY) ? 0.0f : exp(m - mn);
            const float p = exp(s - mn);
            l = l * a + p;
            device const half* vp = qkv + (ulong)(s0 + j) * RS + (ulong)(nh + nkv + kvh) * hd;
            for (int i = 0; i < 16; i++)
                if (i < per) acc[i] = acc[i] * a + p * (float)vp[lane + 32 * i];
            m = mn;
        }
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        device half* o = out + (ulong)tok * nh * hd + (ulong)h * hd;
        for (int i = 0; i < 16; i++)
            if (i < per) o[lane + 32 * i] = mg_act_to_half(acc[i] * inv);
    }
}

// fp16 GEMM C[m, n] = A[m, k] . W[n, k]^T with fp32 accumulation and fp16 (out32 == 0) or fp32 output on the matrix units (simdgroup_matrix 8x8); operands are read straight from global memory; gemm_f16_kernel serves every other architecture.
// A: [m, k] f16 read; W: [n, k] f16 read; C: [m, n] f16 or f32 write; m, n, k: shape (m, n and k multiples of 8); out32: nonzero = fp32 output.
// Launch: (ceil(n/32), ceil(m/32)) threadgroups of 128 threads; 4 SIMD groups per tile, 16x16 outputs per SIMD group.
kernel void gemm_wmma_f16_kernel(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]], device uchar* C [[buffer(2)]],
                           constant int& m [[buffer(3)]], constant int& n [[buffer(4)]], constant int& k [[buffer(5)]],
                           constant int& out32 [[buffer(6)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stage[4 * 64];
    const int rb = (int)tg.y * 32 + (int)(sg >> 1) * 16;
    const int cb = (int)tg.x * 32 + (int)(sg & 1) * 16;
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < k; kk += 8) {
        simdgroup_half8x8 a[2], b[2];
        for (int i = 0; i < 2; i++) {
            if (rb + i * 8 < m) simdgroup_load(a[i], A + (ulong)(rb + i * 8) * k + kk, (ulong)k);
            else a[i] = make_filled_simdgroup_matrix<half, 8, 8>((half)0);
            if (cb + i * 8 < n) simdgroup_load(b[i], W + (ulong)(cb + i * 8) * k + kk, (ulong)k, ulong2(0, 0), true);
            else b[i] = make_filled_simdgroup_matrix<half, 8, 8>((half)0);
        }
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    threadgroup float* tmp = stage + sg * 64;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            const int r0 = rb + i * 8, c0 = cb + j * 8;
            if (r0 >= m || c0 >= n) continue;
            if (out32 != 0) {
                simdgroup_store(acc[i][j], ((device float*)C) + (ulong)r0 * n + c0, (ulong)n);
            } else {
                simdgroup_store(acc[i][j], tmp, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = lane; e < 64; e += 32)
                    ((device half*)C)[(ulong)(r0 + (int)(e >> 3)) * n + c0 + (int)(e & 7)] = mg_act_to_half(tmp[e]);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
}

// Portable fp16 GEMM (no matrix-unit builtins, any m, n, k): C[m, n] = A[m, k] . W[n, k]^T with fp32 accumulation and fp16 (out32 == 0) or fp32 output; 64x64 tile, 16x16 threads of 4x4 outputs, k staged through threadgroup memory in steps of 16.
// A: [m, k] f16 read; W: [n, k] f16 read; C: [m, n] f16 or f32 write; m, n, k: shape; out32: nonzero = fp32 output.
// Launch: (ceil(n/64), ceil(m/64)) threadgroups of 256 threads.
kernel void gemm_f16_kernel(device const half* A [[buffer(0)]], device const half* W [[buffer(1)]], device uchar* C [[buffer(2)]],
                                     constant int& m [[buffer(3)]], constant int& n [[buffer(4)]], constant int& k [[buffer(5)]],
                                     constant int& out32 [[buffer(6)]],
                                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float As[16][65];
    threadgroup float Ws[16][65];
    const int tx = (int)(tid & 15), ty = (int)(tid >> 4);
    const int row0 = (int)tg.y * 64, col0 = (int)tg.x * 64;
    float acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < k; k0 += 16) {
        for (int i = (int)tid; i < 64 * 16; i += 256) {
            const int r = i / 16, c = i % 16;
            const int gk = k0 + c, gr = row0 + r, gc = col0 + r;
            As[c][r] = (gr < m && gk < k) ? (float)A[(ulong)gr * k + gk] : 0.0f;
            Ws[c][r] = (gc < n && gk < k) ? (float)W[(ulong)gc * k + gk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) {
                a[i] = As[kk][ty * 4 + i];
                b[i] = Ws[kk][tx * 4 + i];
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) {
        const int row = row0 + ty * 4 + i;
        if (row >= m) continue;
        for (int j = 0; j < 4; j++) {
            const int col = col0 + tx * 4 + j;
            if (col >= n) continue;
            if (out32 != 0) ((device float*)C)[(ulong)row * n + col] = acc[i][j];
            else ((device half*)C)[(ulong)row * n + col] = mg_act_to_half(acc[i][j]);
        }
    }
}
