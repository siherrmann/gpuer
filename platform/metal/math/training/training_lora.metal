#include <metal_stdlib>
using namespace metal;

// LoRA folding kernels (port of platform/rocm/shaders/training_lora.hip, same names and arguments): the skinny adapter products are appended as
// extra bf16 columns of the operand, so a LoRA projection is ONE gemm2 product over K = in + r (forward) or K = out + r (backward).

// Fragment coordinates of an 8x8 simdgroup matrix: lane holds elements (fm, fn) and (fm, fn + 1) (also in training_gemm2.metal).
inline void mgt_frag_coord(uint lane, thread int& fm, thread int& fn) {
    const int q = (int)(lane >> 2);
    fm = (q & 4) + (int)((lane >> 1) & 3);
    fn = ((q & 2) << 1) + (int)((lane & 1) << 1);
}

inline thread float2& mgt_frag_elems(thread simdgroup_float8x8& f) { return reinterpret_cast<thread float2&>(f.thread_elements()); }

// Skinny product tails[m][n] = sum_k X[m][k] * W[n][k] for the 16 rows of this simdgroup (two 8-row fragments) and NJ * 16 columns (r <= 16 * NJ),
// X bf16 [m][ldx] (k < K), W bf16 [r][K]. The result times scale is rounded to bf16 into X at column K + n (columns >= K are never read here) and
// stored as f32 to out[m][r] when out is given.
// X: [M, ldx] bf16 read-modify-write; W: [r, K] bf16 read; out: [M, r] f32 write or null; M: rows; K: product depth (multiple of 8); r: rank; ldx: row stride of X (K + r, even); scale: multiplier.
// Per-threadgroup helper: 4 simdgroups per 128-thread threadgroup, 64 rows per threadgroup (m0 = (blockIdx.x * 4 + simdgroup) * 16).
template <int NJ>
inline void mgt_skinny(device ushort* X, device const ushort* W, device float* out, int M, int K, int r, int ldx, float scale, uint bx, uint sg,
                       uint lane) {
    const int m0 = ((int)bx * 4 + (int)sg) * 16;
    if (m0 >= M) return;
    int fm, fn;
    mgt_frag_coord(lane, fm, fn);
    simdgroup_float8x8 acc[2][2 * NJ];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2 * NJ; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < K; k0 += 8) {
        simdgroup_float8x8 b[2 * NJ];
        for (int j = 0; j < 2 * NJ; j++) {
            const int n = j * 8 + fn, k = k0 + fm;
            thread float2& e = mgt_frag_elems(b[j]);
            e[0] = (n < r && k < K) ? mgt_bf16_to_float(W[(ulong)n * (ulong)K + (ulong)k]) : 0.0f;
            e[1] = (n + 1 < r && k < K) ? mgt_bf16_to_float(W[(ulong)(n + 1) * (ulong)K + (ulong)k]) : 0.0f;
        }
        for (int i = 0; i < 2; i++) {
            const int row = m0 + i * 8 + fm, k = k0 + fn;
            simdgroup_float8x8 a;
            thread float2& e = mgt_frag_elems(a);
            e[0] = (row < M && k < K) ? mgt_bf16_to_float(X[(ulong)row * (ulong)ldx + (ulong)k]) : 0.0f;
            e[1] = (row < M && k + 1 < K) ? mgt_bf16_to_float(X[(ulong)row * (ulong)ldx + (ulong)k + 1]) : 0.0f;
            for (int j = 0; j < 2 * NJ; j++) simdgroup_multiply_accumulate(acc[i][j], a, b[j], acc[i][j]);
        }
    }
    for (int i = 0; i < 2; i++) {
        const int row = m0 + i * 8 + fm;
        if (row >= M) continue;
        for (int j = 0; j < 2 * NJ; j++) {
            thread float2& e = mgt_frag_elems(acc[i][j]);
            for (int c = 0; c < 2; c++) {
                const int n = j * 8 + fn + c;
                if (n >= r) continue;
                const float v = e[c] * scale;
                if (out) out[(ulong)row * (ulong)r + (ulong)n] = v;
                X[(ulong)row * (ulong)ldx + (ulong)K + (ulong)n] = mgt_bf16(v);
            }
        }
    }
}

// Forward adapter product t = x A^T, lora_t_n<NJ>_kernel.
// xb: [M, ldx] bf16 read-modify-write (columns < K hold x, the tail receives bf16 t); A: [r, K] bf16 read; t: [M, r] f32 write; M: rows; K: in features; r: rank; ldx: row stride of xb (K + r).
// Launch: ceil(M / 64) threadgroups, 128 threads per threadgroup.
#define MGT_LORA_T(NJ)                                                                                                                         \
    kernel void lora_t_n##NJ##_kernel(device ushort* xb [[buffer(0)]], device const ushort* A [[buffer(1)]], DF t [[buffer(2)]], KI M [[buffer(3)]], \
                                      KI K [[buffer(4)]], KI r [[buffer(5)]], KI ldx [[buffer(6)]], MGT_IDS) {                                 \
        mgt_skinny<NJ>(xb, A, t, M, K, r, ldx, 1.0f, blockIdx.x, simdId, simdLane);                                                             \
    }
// Backward adapter product dt = scale * dy B, lora_dt_n<NJ>_kernel; the bf16 result is appended to dyb's rows.
// dyb: [M, ldx] bf16 read-modify-write (columns < K hold dy); Bt: [r, K] bf16 read (K = out features); M: rows; K: out features; r: rank; ldx: row stride of dyb (K + r); scale: adapter scale.
// Launch: ceil(M / 64) threadgroups, 128 threads per threadgroup.
#define MGT_LORA_DT(NJ)                                                                                                                        \
    kernel void lora_dt_n##NJ##_kernel(device ushort* dyb [[buffer(0)]], device const ushort* Bt [[buffer(1)]], KI M [[buffer(2)]], KI K [[buffer(3)]], \
                                       KI r [[buffer(4)]], KI ldx [[buffer(5)]], KF scale [[buffer(6)]], MGT_IDS) {                            \
        mgt_skinny<NJ>(dyb, Bt, (device float*)nullptr, M, K, r, ldx, scale, blockIdx.x, simdId, simdLane);                                     \
    }
MGT_LORA_T(1)
MGT_LORA_T(2)
MGT_LORA_T(4)
MGT_LORA_DT(1)
MGT_LORA_DT(2)
MGT_LORA_DT(4)

// Appends the scaled adapter B to the decoded weight rows: wbf[o*ldw + in + j] = bf16(scale * B[o*r + j]).
// B: [rows, r] f32 read; wbf: [rows, ldw] bf16 write (columns in .. in + r - 1); rows: output rows; in: input features; r: rank; ldw: row stride of wbf; scale: adapter scale.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride over rows * r.
kernel void lora_tail_kernel(CF B [[buffer(0)]], device ushort* wbf [[buffer(1)]], KI rows [[buffer(2)]], KI in [[buffer(3)]], KI r [[buffer(4)]],
                             KI ldw [[buffer(5)]], KF scale [[buffer(6)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)rows * (ulong)r) {
        const ulong o = i / (ulong)r, j = i - o * (ulong)r;
        wbf[o * (ulong)ldw + (ulong)in + j] = mgt_bf16(scale * B[i]);
    }
}

// Transposes the adapter B to bf16 for the backward product: Bt[j][o] = bf16(B[o][j]), so K = out is contiguous.
// B: [out, r] f32 read; Bt: [r, out] bf16 write; out: out features; r: rank.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride over out * r.
kernel void lora_bt_kernel(CF B [[buffer(0)]], device ushort* Bt [[buffer(1)]], KI out [[buffer(2)]], KI r [[buffer(3)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)out * (ulong)r) {
        const ulong o = i / (ulong)r, j = i - o * (ulong)r;
        Bt[j * (ulong)out + o] = mgt_bf16(B[i]);
    }
}

// Scaled f32 to bf16 conversion: dst[i] = bf16(mul * src[i]).
// src: [n] f32 read; dst: [n] bf16 write; n: element count; mul: multiplier.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
kernel void cast_f32_bf16_mul_kernel(CF src [[buffer(0)]], device ushort* dst [[buffer(1)]], constant ulong& n [[buffer(2)]], KF mul [[buffer(3)]],
                                    MGT_IDS) {
    MGT_GRID_STRIDE(i, n) { dst[i] = mgt_bf16(mul * src[i]); }
}
