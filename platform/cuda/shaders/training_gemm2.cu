#ifndef TRAINING_GEMM2_CU
#define TRAINING_GEMM2_CU

#include "common.cu"
#include "training_gemm.cu"
#include <mma.h>

// Converts f32 to bf16 once so the second-generation GEMM multiplies operands that are already bf16 in global memory: dst[i] = bf16(src[i]) (flat, same indexing). Each thread converts 4 elements.
// src: [n] f32 read; dst: [n] bf16 write; n: element count.
// Launch: 1D, any grid size, 256 threads per block; grid-stride loop.
extern "C" __global__ void cast_f32_bf16_kernel(const float* __restrict__ src, unsigned short* __restrict__ dst, long long n) {
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    long long step = (long long)gridDim.x * blockDim.x * 4;
    for (; i < n; i += step) {
        if (i + 3 < n && (((size_t)(src + i) & 15) == 0)) {
            float4 f = *(const float4*)(src + i);
            uint2 o;
            o.x = (unsigned)mgt_bf16(f.x) | ((unsigned)mgt_bf16(f.y) << 16);
            o.y = (unsigned)mgt_bf16(f.z) | ((unsigned)mgt_bf16(f.w) << 16);
            *(uint2*)(dst + i) = o;
        } else {
            for (int t = 0; t < 4; t++) if (i + t < n) dst[i + t] = mgt_bf16(src[i + t]);
        }
    }
}

// Dequantises element id of a quantised tensor to f32. quantType as dequantize_kernel (quantization.cu): 0 Q4_0, 1 Q8_0, 4 F16, 12 Q4_K, 13 Q5_K, 14 Q6_K, 30 BF16, 33 Q4_1, 142 PQ2_0; anything else is an f32 copy.
// in: quantised tensor bytes read; quantType: quantisation code; id: element index.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_dq1(const unsigned char* in, int quantType, long long id) {
    if (quantType == 1) {
        const unsigned char* b = in + (size_t)(id / 32) * 34;
        return (float)((const signed char*)(b + 2))[id % 32] * mg_half_to_float(*reinterpret_cast<const unsigned short*>(b));
    } else if (quantType == 0) {
        const unsigned char* b = in + (size_t)(id / 32) * 18;
        int j = (int)(id % 32);
        unsigned char v = b[2 + (j & 15)];
        return ((float)(j < 16 ? (v & 0x0F) : (v >> 4)) - 8.0f) * mg_half_to_float(*reinterpret_cast<const unsigned short*>(b));
    } else if (quantType == 33) {
        const unsigned char* b = in + (size_t)(id / 32) * 20;
        int j = (int)(id % 32);
        unsigned char v = b[4 + (j & 15)];
        return (float)(j < 16 ? (v & 0x0F) : (v >> 4)) * mg_half_to_float((unsigned short)b[0] | ((unsigned short)b[1] << 8)) +
               mg_half_to_float((unsigned short)b[2] | ((unsigned short)b[3] << 8));
    } else if (quantType == 30) {
        return __uint_as_float(((unsigned int)((const unsigned short*)in)[id]) << 16);
    } else if (quantType == 4) {
        return mg_half_to_float(((const unsigned short*)in)[id]);
    } else if (quantType == 142) {
        const unsigned char* bp = in + (size_t)(id / 128) * 34;
        int e = (int)(id & 127);
        return (float)((int)((bp[2 + (e >> 2)] >> ((e & 3) * 2)) & 3) - 1) * mg_half_to_float((unsigned short)bp[0] | ((unsigned short)bp[1] << 8));
    } else if (quantType == 12) {
        return mg_q4k_weight(in + (size_t)(id / 256) * 144, (int)(id % 256));
    } else if (quantType == 13) {
        return mg_q5k_weight(in + (size_t)(id / 256) * 176, (int)(id % 256));
    } else if (quantType == 14) {
        return mg_q6k_weight(in + (size_t)(id / 256) * 210, (int)(id % 256));
    }
    return ((const float*)in)[id];
}

// Eight consecutive weights e0 .. e0 + 7 (e0 % 8 == 0) as f32 into v: the K-quant and Q8_0 formats decode their shared block scale
// once (the eight share one 32-weight sub-block, one 16-weight scale group in Q6_K), the others go element by element. Same
// arithmetic per element as mgt_dq1.
// in: quantised tensor bytes read; quantType: see mgt_dq1; e0: first element; v: [8] f32 write.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mgt_dq8(const unsigned char* in, int quantType, long long e0, float* v) {
    if (quantType == 12 || quantType == 13) { // Q4_K, Q5_K
        const bool q5 = quantType == 13;
        const unsigned char* sb = in + (size_t)(e0 / 256) * (q5 ? 176 : 144);
        const int e = (int)(e0 % 256), b = e / 32, l = e % 32;
        const float d = mg_half_to_float((unsigned short)sb[0] | ((unsigned short)sb[1] << 8));
        const float dmin = mg_half_to_float((unsigned short)sb[2] | ((unsigned short)sb[3] << 8));
        const unsigned char* sc = sb + 4;
        float s, m;
        if (b < 4) {
            s = d * (float)(sc[b] & 0x3F);
            m = dmin * (float)(sc[4 + b] & 0x3F);
        } else {
            const int j = b - 4;
            s = d * (float)((sc[8 + j] & 0x0F) | ((sc[j] >> 2) & 0x30));
            m = dmin * (float)((sc[8 + j] >> 4) | ((sc[4 + j] >> 2) & 0x30));
        }
        const unsigned char* qs = sb + (q5 ? 48 : 16) + (b / 2) * 32 + l;
        const unsigned char* qh = sb + 16 + l;
        const int sh = (b % 2) * 4;
#pragma unroll
        for (int t = 0; t < 8; t++) {
            int q = (qs[t] >> sh) & 0x0F;
            if (q5) q |= ((qh[t] >> b) & 1) << 4;
            v[t] = (float)q * s - m;
        }
    } else if (quantType == 14) { // Q6_K
        const unsigned char* sb = in + (size_t)(e0 / 256) * 210;
        const int e = (int)(e0 % 256);
        const int n = (e / 128) * 128, rem = e % 128, g = rem / 32, l = rem % 32;
        const unsigned char* ql = sb + n / 2 + l + (g & 1) * 32;
        const unsigned char* qh = sb + 128 + n / 4 + l;
        const float ds = mg_half_to_float((unsigned short)sb[208] | ((unsigned short)sb[209] << 8)) *
                         (float)((const signed char*)(sb + 192))[n / 16 + l / 16 + 2 * g];
        const int lsh = (g >> 1) * 4, hsh = 2 * g;
#pragma unroll
        for (int t = 0; t < 8; t++) v[t] = ds * (float)((int)(((ql[t] >> lsh) & 0x0F) | (((qh[t] >> hsh) & 3) << 4)) - 32);
    } else if (quantType == 1) { // Q8_0
        const unsigned char* b = in + (size_t)(e0 / 32) * 34;
        const signed char* q = (const signed char*)(b + 2) + e0 % 32;
        const float d = mg_half_to_float(*reinterpret_cast<const unsigned short*>(b));
#pragma unroll
        for (int t = 0; t < 8; t++) v[t] = (float)q[t] * d;
    } else {
#pragma unroll
        for (int t = 0; t < 8; t++) v[t] = mgt_dq1(in, quantType, e0 + t);
    }
}

// One-pass dequantisation straight to bf16 (no f32 intermediate): element e of the row-major [n / cols, cols] weight goes to
// out[(e / cols) * ldd + e % cols] (ldd >= cols leaves room for padding or appended columns). Every thread decodes 8 consecutive elements;
// when they lie in one row at a 16-byte aligned destination they are written as one vector (every quantised layout: blocks are multiples
// of 8), otherwise one by one (F16 / BF16 / F32 rows of any width).
// in: quantised tensor read; out: bf16 write; n: element count; quantType: quantisation code (see mgt_dq1); cols: matrix columns; ldd: row stride of out.
// Launch: 1D, any grid size, 256 threads per block; grid-stride over ceil(n / 8).
extern "C" __global__ void dequantize_to_bf16_kernel(const void* __restrict__ in, unsigned short* __restrict__ out, long long n, int quantType, int cols, int ldd) {
    for (long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x; g * 8 < n; g += (long long)gridDim.x * blockDim.x) {
        const long long e0 = g * 8;
        long long row = e0 / cols;
        int col = (int)(e0 - row * cols);
        const size_t o = (size_t)row * ldd + (size_t)col;
        if (e0 + 8 <= n && col + 8 <= cols && (o & 7) == 0) {
            float f[8];
            mgt_dq8((const unsigned char*)in, quantType, e0, f);
            unsigned short h[8];
#pragma unroll
            for (int t = 0; t < 8; t++) h[t] = mgt_bf16(f[t]);
            uint4 v;
            v.x = (unsigned)h[0] | ((unsigned)h[1] << 16);
            v.y = (unsigned)h[2] | ((unsigned)h[3] << 16);
            v.z = (unsigned)h[4] | ((unsigned)h[5] << 16);
            v.w = (unsigned)h[6] | ((unsigned)h[7] << 16);
            *(uint4*)(out + o) = v;
            continue;
        }
        for (int t = 0; t < 8 && e0 + t < n; t++) {
            out[(size_t)row * ldd + (size_t)col] = mgt_bf16(mgt_dq1((const unsigned char*)in, quantType, e0 + t));
            if (++col == cols) { col = 0; row++; }
        }
    }
}

// 2-D f32 to bf16 conversion into a compact buffer, used instead of the flat pass when source rows are much longer than the used columns: dst[z*sD + r*ldd + c] = bf16(src[z*sS + r*ld + c]) for r < rows, c < cols.
// src: f32 read; dst: bf16 write; batch: matrices; rows, cols: used extent; ld: source row stride; ldd: destination row stride; sS, sD: batch strides in elements.
// Launch: 1D over batch * rows * ceil(cols / 4), any grid size, 256 threads per block.
extern "C" __global__ void cast_f32_bf16_2d_kernel(const float* __restrict__ src, unsigned short* __restrict__ dst, int batch, int rows, int cols, int ld,
                                                  int ldd, long long sS, long long sD) {
    const int cq = (cols + 3) >> 2; // groups of 4 columns
    const long long total = (long long)batch * rows * cq;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long zr = i / cq;
        const int c = (int)(i - zr * cq) * 4;
        const long long z = zr / rows;
        const int r = (int)(zr - z * rows);
        const float* s = src + (size_t)z * (size_t)sS + (size_t)r * ld + c;
        unsigned short* d = dst + (size_t)z * (size_t)sD + (size_t)r * ldd + c;
        if (c + 3 < cols && (((size_t)s & 15) == 0) && (((size_t)d & 7) == 0)) {
            float4 f = *(const float4*)s;
            uint2 o;
            o.x = (unsigned)mgt_bf16(f.x) | ((unsigned)mgt_bf16(f.y) << 16);
            o.y = (unsigned)mgt_bf16(f.z) | ((unsigned)mgt_bf16(f.w) << 16);
            *(uint2*)d = o;
        } else {
            for (int t = 0; t < 4; t++) if (c + t < cols) d[t] = mgt_bf16(s[t]);
        }
    }
}

// Precise operand packing: x.w with ~16 mantissa bits is xh.wh + xl.wh + xh.wl (h = bf16(x), l = bf16(x - h)), one GEMM over a K three times longer, [Xh | Xl | Xh] . [Wh | Wh | Wl]^T. This kernel writes the operand already stacked that way: segment g (0..2) holds the lo plane when bit g of loMask is set, else the hi plane. kmajor = 0 (K along c): dst[z*sD + r*ldd + g*cols + c], ldd >= 3*cols; kmajor = 1 (K along r): dst[z*sD + (g*rows + r)*ldd + c], ldd >= cols.
// src: f32 read, element (r, c) of batch z at src[z*sS + r*ld + c]; dst: bf16 write; batch: matrices; rows, cols: extent; ld: source row stride; ldd: destination row stride; sS, sD: batch strides in elements; kmajor: K runs along r; loMask: which of the 3 segments use the lo plane.
// Launch: 1D over batch * rows * cols, any grid size, 256 threads per block.
extern "C" __global__ void cast_f32_bf16_p3_kernel(const float* __restrict__ src, unsigned short* __restrict__ dst, int batch, int rows, int cols, int ld,
                                                  int ldd, long long sS, long long sD, int kmajor, int loMask) {
    const long long per = (long long)rows * cols;
    const long long total = per * batch;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long z = i / per;
        const long long rem = i - z * per;
        const int r = (int)(rem / cols), c = (int)(rem - (long long)r * cols);
        const float v = src[(size_t)z * (size_t)sS + (size_t)r * ld + c];
        const unsigned short hi = mgt_bf16(v);
        const unsigned short lo = mgt_bf16(v - mgt_bf16_to_float(hi));
        for (int g = 0; g < 3; g++) {
            const unsigned short x = ((loMask >> g) & 1) ? lo : hi;
            const size_t o = kmajor ? (size_t)z * (size_t)sD + (size_t)(g * rows + r) * ldd + c : (size_t)z * (size_t)sD + (size_t)r * ldd + (size_t)g * cols + c;
            dst[o] = x;
        }
    }
}

// Tile constants of gemm2: BM x BN output tile, BK K depth per step, GROUP M tiles per cache group (so resident blocks share A/B tiles), LS LDS row stride in bf16 (80 B: 16 B aligned, spreads the 16 rows a fragment load touches over the banks).
#define MGT_GEMM2_BM 128
#define MGT_GEMM2_BN 128
#define MGT_GEMM2_BK 32
#define MGT_GEMM2_GROUP 8
#define MGT_GEMM2_LS 40 // LDS row stride in bf16 (80 B: 16 B aligned, spreads the 16 rows a fragment load touches over the banks)

// Staged tile registers: 8 dwords per thread (128 rows x 32 k of bf16 = 8 KB per operand over 256 threads).
struct mgt_gemm2_regs { unsigned r[8]; };

// Element i of p, or 0 when i >= n (tail guard).
// p: bf16 pointer; i: index; n: valid element count.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ unsigned short mgt_gemm2_at(const unsigned short* p, int i, int n) { return i < n ? p[i] : (unsigned short)0; }

// Loads one 128 x 32 bf16 operand tile into registers, zero padded past R / K. ROWK (K runs along the row): thread (tid >> 2, (tid & 3) * 8) loads rows lr and lr + 64, 8 consecutive k each. K-major: thread (tid >> 5, (tid & 31) * 4) loads rows k0 + 4 (tid >> 5) + j (j < 4), 4 consecutive columns each.
// S: bf16 operand read; ld: row stride; base: first row (ROWK) or column (K-major) of the tile; R: extent of that dimension; k0: first k; K: reduction length; tid: thread index in the block.
// Block helper (all 256 threads call it), no launch geometry of its own.
template <bool ROWK>
__device__ __forceinline__ mgt_gemm2_regs mgt_gemm2_load(const unsigned short* __restrict__ S, int ld, int base, int R, int k0, int K, int tid) {
    mgt_gemm2_regs g;
    if (ROWK) {
        const int lq = (tid & 3) * 8;
        for (int h = 0; h < 2; h++) {
            const int row = base + (tid >> 2) + 64 * h, k = k0 + lq;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row < R && k < K) {
                const unsigned short* p = S + (size_t)row * ld + k;
                if (k + 7 < K) {
                    v = *(const uint4*)p;
                } else {
                    v.x = (unsigned)mgt_gemm2_at(p, 0, K - k) | ((unsigned)mgt_gemm2_at(p, 1, K - k) << 16);
                    v.y = (unsigned)mgt_gemm2_at(p, 2, K - k) | ((unsigned)mgt_gemm2_at(p, 3, K - k) << 16);
                    v.z = (unsigned)mgt_gemm2_at(p, 4, K - k) | ((unsigned)mgt_gemm2_at(p, 5, K - k) << 16);
                    v.w = (unsigned)mgt_gemm2_at(p, 6, K - k) | ((unsigned)mgt_gemm2_at(p, 7, K - k) << 16);
                }
            }
            g.r[4 * h] = v.x; g.r[4 * h + 1] = v.y; g.r[4 * h + 2] = v.z; g.r[4 * h + 3] = v.w;
        }
    } else {
        // K-major: thread (kb = tid>>5, nq = (tid&31)*4) loads rows k = k0 + 4kb + j (j<4), 4 consecutive columns each (8 bytes)
        const int col = base + (tid & 31) * 4;
        for (int j = 0; j < 4; j++) {
            const int k = k0 + 4 * (tid >> 5) + j;
            uint2 v = make_uint2(0, 0);
            if (k < K && col < R) {
                const unsigned short* p = S + (size_t)k * ld + col;
                if (col + 3 < R) {
                    v = *(const uint2*)p;
                } else {
                    v.x = (unsigned)mgt_gemm2_at(p, 0, R - col) | ((unsigned)mgt_gemm2_at(p, 1, R - col) << 16);
                    v.y = (unsigned)mgt_gemm2_at(p, 2, R - col) | ((unsigned)mgt_gemm2_at(p, 3, R - col) << 16);
                }
            }
            g.r[2 * j] = v.x; g.r[2 * j + 1] = v.y;
        }
    }
    return g;
}

// Stores a staged tile into the [row][k] LDS layout; a K-major tile is transposed in registers (4x4 byte permute) on the way.
// L: [128, LS] bf16 shared write; g: staged registers; tid: thread index in the block.
// Block helper (all 256 threads call it), no launch geometry of its own.
template <bool ROWK>
__device__ __forceinline__ void mgt_gemm2_store(unsigned short* __restrict__ L, const mgt_gemm2_regs& g, int tid) {
    if (ROWK) {
        const int lr = tid >> 2, lq = (tid & 3) * 8;
        *(uint4*)(L + lr * MGT_GEMM2_LS + lq) = make_uint4(g.r[0], g.r[1], g.r[2], g.r[3]);
        *(uint4*)(L + (lr + 64) * MGT_GEMM2_LS + lq) = make_uint4(g.r[4], g.r[5], g.r[6], g.r[7]);
    } else {
        // 4x4 transpose: input j = k row (4 columns n0..n3 as two dwords), output n = 4 consecutive k for column n
        const int kb = tid >> 5, nq = (tid & 31) * 4;
        const unsigned lo = 0x5410u, hi = 0x7632u; // __byte_perm selectors: low / high halves of (x, y)
        for (int h = 0; h < 2; h++) { // h = which dword pair of the row (columns 2h, 2h+1)
            const unsigned a0 = g.r[0 + h], a1 = g.r[2 + h], a2 = g.r[4 + h], a3 = g.r[6 + h];
            *(uint2*)(L + (nq + 2 * h) * MGT_GEMM2_LS + 4 * kb) = make_uint2(__byte_perm(a0, a1, lo), __byte_perm(a2, a3, lo));
            *(uint2*)(L + (nq + 2 * h + 1) * MGT_GEMM2_LS + 4 * kb) = make_uint2(__byte_perm(a0, a1, hi), __byte_perm(a2, a3, hi));
        }
    }
}

#if MGT_GEMM_WMMA
// Training GEMM on bf16 operands with f32 accumulation (contract of the HIP gemm2 kernels): C[M,N] (+)= op(A)[M,K] . op(B)[K,N]. Tiles as
// on ROCm (128x128x32, 8 warps as 2 along M x 4 along N, warp tile 64x32 = 4x2 fragments of 16x16), staged tiles double buffered in shared
// memory with one barrier per K step; the fragments are nvcuda::wmma bf16 16x16x16 with f32 accumulators (sm_80+).
// Arguments as the HIP mgt_gemm2_body.
template <bool AROWK, bool BROWK>
__device__ __forceinline__ void mgt_gemm2_body(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B, float* __restrict__ C, int M, int N,
                                         int K, int lda, int ldb, int ldc, int accumulate, long long sA, long long sB, long long sC, int bdiv, int ksplit, int kslice,
                                         long long sSplit) {
    using namespace nvcuda;
    __shared__ __align__(32) unsigned short sx[2][MGT_GEMM2_BM * MGT_GEMM2_LS];
    __shared__ __align__(32) unsigned short sw[2][MGT_GEMM2_BN * MGT_GEMM2_LS];
    int z = (int)blockIdx.y, ks = 0;
    if (ksplit > 1) { z = (int)blockIdx.y / ksplit; ks = (int)blockIdx.y % ksplit; }
    const int k0s = ks * kslice;
    if (ksplit > 1) K = min(K - k0s, kslice);
    A += (size_t)z * (size_t)sA + (AROWK ? (size_t)k0s : (size_t)k0s * (size_t)lda);
    B += (size_t)(z / bdiv) * (size_t)sB + (BROWK ? (size_t)k0s : (size_t)k0s * (size_t)ldb);
    C += (size_t)z * (size_t)sC + (size_t)ks * (size_t)sSplit;
    const int nTilesM = (M + MGT_GEMM2_BM - 1) / MGT_GEMM2_BM, nTilesN = (N + MGT_GEMM2_BN - 1) / MGT_GEMM2_BN;
    const int bid = (int)blockIdx.x;
    const int width = MGT_GEMM2_GROUP * nTilesN;
    const int gfirst = (bid / width) * MGT_GEMM2_GROUP;
    const int gsize = min(nTilesM - gfirst, MGT_GEMM2_GROUP);
    const int mBase = (gfirst + (bid % width) % gsize) * MGT_GEMM2_BM;
    const int nBase = ((bid % width) / gsize) * MGT_GEMM2_BN;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);

    mgt_gemm2_regs ga = mgt_gemm2_load<AROWK>(A, lda, mBase, M, 0, K, tid);
    mgt_gemm2_regs gb = mgt_gemm2_load<BROWK>(B, ldb, nBase, N, 0, K, tid);
    mgt_gemm2_store<AROWK>(sx[0], ga, tid);
    mgt_gemm2_store<BROWK>(sw[0], gb, tid);
    __syncthreads();

    const int nk = (K + MGT_GEMM2_BK - 1) / MGT_GEMM2_BK;
    for (int kt = 0; kt < nk; kt++) {
        const int cur = kt & 1;
        const bool more = kt + 1 < nk;
        if (more) {
            ga = mgt_gemm2_load<AROWK>(A, lda, mBase, M, (kt + 1) * MGT_GEMM2_BK, K, tid);
            gb = mgt_gemm2_load<BROWK>(B, ldb, nBase, N, (kt + 1) * MGT_GEMM2_BK, K, tid);
        }
        const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(sx[cur]);
        const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(sw[cur]);
        for (int kk = 0; kk < MGT_GEMM2_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b[2];
            for (int i = 0; i < 4; i++) wmma::load_matrix_sync(a[i], px + (wm * 64 + i * 16) * MGT_GEMM2_LS + kk, MGT_GEMM2_LS);
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], pw + (wn * 32 + j * 16) * MGT_GEMM2_LS + kk, MGT_GEMM2_LS);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        if (more) {
            mgt_gemm2_store<AROWK>(sx[cur ^ 1], ga, tid);
            mgt_gemm2_store<BROWK>(sw[cur ^ 1], gb, tid);
        }
        __syncthreads();
    }

    // The fragment layout is opaque: each warp writes a fragment through 256 floats of its own (the staging buffers are free now), then
    // row by row with the bounds and accumulate.
    float* scr = reinterpret_cast<float*>(&sx[0][0]) + warp * 256;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(scr, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int m = mBase + wm * 64 + i * 16 + (e >> 4), n = nBase + wn * 32 + j * 16 + (e & 15);
                if (m < M && n < N) {
                    float* p = C + (size_t)m * ldc + n;
                    *p = accumulate ? *p + scr[e] : scr[e];
                }
            }
            __syncwarp();
        }
    }
}
#else
// The same GEMM (contract, tiles, grid, split-K) on GPUs without bf16 tensor cores (before sm_80): the staged 128x128x32 tiles are multiplied by a register-tiled
// loop, each of the 256 threads owning an 8x8 block of the output tile (thread (ty, tx) = (tid >> 4, tid & 15): rows ty*8.., columns tx*8..).
template <bool AROWK, bool BROWK>
__device__ __forceinline__ void mgt_gemm2_body(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B, float* __restrict__ C, int M, int N,
                                         int K, int lda, int ldb, int ldc, int accumulate, long long sA, long long sB, long long sC, int bdiv, int ksplit, int kslice,
                                         long long sSplit) {
    __shared__ unsigned short sx[MGT_GEMM2_BM * MGT_GEMM2_LS] __attribute__((aligned(16)));
    __shared__ unsigned short sw[MGT_GEMM2_BN * MGT_GEMM2_LS] __attribute__((aligned(16)));
    int z = (int)blockIdx.y, ks = 0;
    if (ksplit > 1) { z = (int)blockIdx.y / ksplit; ks = (int)blockIdx.y % ksplit; }
    const int k0s = ks * kslice;
    if (ksplit > 1) K = min(K - k0s, kslice);
    A += (size_t)z * (size_t)sA + (AROWK ? (size_t)k0s : (size_t)k0s * (size_t)lda);
    B += (size_t)(z / bdiv) * (size_t)sB + (BROWK ? (size_t)k0s : (size_t)k0s * (size_t)ldb);
    C += (size_t)z * (size_t)sC + (size_t)ks * (size_t)sSplit;
    const int nTilesM = (M + MGT_GEMM2_BM - 1) / MGT_GEMM2_BM, nTilesN = (N + MGT_GEMM2_BN - 1) / MGT_GEMM2_BN;
    const int bid = (int)blockIdx.x;
    const int width = MGT_GEMM2_GROUP * nTilesN;
    const int gfirst = (bid / width) * MGT_GEMM2_GROUP;
    const int gsize = min(nTilesM - gfirst, MGT_GEMM2_GROUP);
    const int mBase = (gfirst + (bid % width) % gsize) * MGT_GEMM2_BM;
    const int nBase = ((bid % width) / gsize) * MGT_GEMM2_BN;
    const int tid = (int)threadIdx.x;
    const int ty = tid >> 4, tx = tid & 15;
    float acc[8][8];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) acc[i][j] = 0.f;
    const int nk = (K + MGT_GEMM2_BK - 1) / MGT_GEMM2_BK;
    for (int kt = 0; kt < nk; kt++) {
        mgt_gemm2_regs ga = mgt_gemm2_load<AROWK>(A, lda, mBase, M, kt * MGT_GEMM2_BK, K, tid);
        mgt_gemm2_regs gb = mgt_gemm2_load<BROWK>(B, ldb, nBase, N, kt * MGT_GEMM2_BK, K, tid);
        mgt_gemm2_store<AROWK>(sx, ga, tid);
        mgt_gemm2_store<BROWK>(sw, gb, tid);
        __syncthreads();
        for (int k = 0; k < MGT_GEMM2_BK; k++) {
            float a[8], b[8];
            for (int i = 0; i < 8; i++) a[i] = mgt_bf16_to_float(sx[(ty * 8 + i) * MGT_GEMM2_LS + k]);
            for (int j = 0; j < 8; j++) b[j] = mgt_bf16_to_float(sw[(tx * 8 + j) * MGT_GEMM2_LS + k]);
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 8; i++) {
        const int m = mBase + ty * 8 + i;
        if (m >= M) continue;
        for (int j = 0; j < 8; j++) {
            const int n = nBase + tx * 8 + j;
            if (n < N) {
                float* p = C + (size_t)m * ldc + n;
                *p = accumulate ? *p + acc[i][j] : acc[i][j];
            }
        }
    }
}
#endif

// Defines the eager kernel NAME running mgt_gemm2_body<AROWK, BROWK> (gemm_bf16_nt / nn / tn / tt_kernel).
// Arguments as mgt_gemm2_body.
// Launch: grid (ceil(M / 128) * ceil(N / 128), batch * ksplit), 256 threads per block.
#define MGT_GEMM2_KERNEL(NAME, AROWK, BROWK)                                                                                                         \
    extern "C" __global__ __launch_bounds__(256) void NAME(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B,         \
                                                           float* __restrict__ C, int M, int N, int K, int lda, int ldb, int ldc,              \
                                                           int accumulate, long long sA, long long sB, long long sC, int bdiv,     \
                                                           int ksplit, int kslice, long long sSplit) {                         \
        mgt_gemm2_body<AROWK, BROWK>(A, B, C, M, N, K, lda, ldb, ldc, accumulate, sA, sB, sC, bdiv, ksplit, kslice, sSplit);                        \
    }

// Sums the split-K partials of gemm2: the partials are compact, ws[p*sSplit + z*sCw + m*ldw + n]; the result goes to C[z*sC + m*ldc + n] (+= when accumulate).
// ws: f32 read, partials; C: f32 write or accumulate; M, N: dims; ldw: workspace row stride; sCw: workspace batch stride; sSplit: workspace stride between partials; ldc: C row stride; sC: C batch stride; accumulate: nonzero adds into C; ksplit: partial count; batch: matrices.
// Launch: 1D over batch * M * N, any grid size, 256 threads per block.
extern "C" __global__ void gemm_splitk_reduce_kernel(const float* __restrict__ ws, float* __restrict__ C, int M, int N, int ldw, long long sCw,
                                                      long long sSplit, int ldc, long long sC, int accumulate, int ksplit, int batch) {
    const long long total = (long long)batch * M * N;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long z = i / ((long long)M * N);
        const long long rem = i - z * ((long long)M * N);
        const int m = (int)(rem / N), n = (int)(rem - (long long)m * N);
        const size_t ow = (size_t)z * (size_t)sCw + (size_t)m * ldw + n;
        const size_t oc = (size_t)z * (size_t)sC + (size_t)m * ldc + n;
        float s = 0.f;
        for (int p = 0; p < ksplit; p++) s += ws[ow + (size_t)p * (size_t)sSplit];
        C[oc] = accumulate ? C[oc] + s : s;
    }
}

MGT_GEMM2_KERNEL(gemm_bf16_nt_kernel, true, true)   // C = A . B^T   (x . W^T)
MGT_GEMM2_KERNEL(gemm_bf16_nn_kernel, true, false)  // C = A . B     (dy . W)
MGT_GEMM2_KERNEL(gemm_bf16_tn_kernel, false, false) // C = A^T . B   (dy^T . x)
MGT_GEMM2_KERNEL(gemm_bf16_tt_kernel, false, true)  // C = A^T . B^T

#endif // TRAINING_GEMM2_CU
