#include <metal_stdlib>
using namespace metal;

// The trainer's one dense GEMM and its operand kernels (port of platform/rocm/shaders/training_gemm2.hip, same names, arguments and
// numerics): every product runs as C[M,N] (+)= op(A)[M,K] . op(B)[K,N] on bf16 operands already in device memory with f32 accumulation.
// The f32 -> bf16 conversion (cvt_*), the 3-plane precise packing (cast_f32_bf16_p3), the one-pass weight decode (dequantize_to_bf16) and the
// split-K reduction are the only other kernels of the path. Matrix units: simdgroup 8x8 MMA; operands are staged in threadgroup memory as
// bf16 and widened to f32 fragments (Apple GPUs before M3 multiply f32 and f16 at the same rate, f16 would lose bf16's range).

// ---------------------------------------------------------------------------------------------------------------------------------
// conversions

// dst[i] = bf16(src[i]) (flat, same indexing). Each thread converts 4 elements per grid-stride step.
// src: [n] f32 read; dst: [n] bf16 write; n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride loop.
kernel void cast_f32_bf16_kernel(CF src [[buffer(0)]], device ushort* dst [[buffer(1)]], constant ulong& n [[buffer(2)]], MGT_IDS) {
    const ulong step = (ulong)gridDim.x * blockDim.x * 4;
    for (ulong i = ((ulong)blockIdx.x * blockDim.x + threadIdx.x) * 4; i < n; i += step) {
        if (i + 3 < n) {
            const float4 f = *(device const packed_float4*)(src + i);
            dst[i] = mgt_bf16(f.x);
            dst[i + 1] = mgt_bf16(f.y);
            dst[i + 2] = mgt_bf16(f.z);
            dst[i + 3] = mgt_bf16(f.w);
        } else {
            for (ulong t = i; t < n; t++) dst[t] = mgt_bf16(src[t]);
        }
    }
}

// 2-D f32 -> bf16 into a compact buffer: dst[z*sD + r*ldd + c] = bf16(src[z*sS + r*ld + c]) for r < rows, c < cols.
// src: f32 read; dst: bf16 write; batch: matrices; rows, cols: used extent; ld: source row stride; ldd: destination row stride; sS, sD: batch strides in elements.
// Launch: 1D over batch * rows * ceil(cols / 4), any grid size, 256 threads per threadgroup.
kernel void cast_f32_bf16_2d_kernel(CF src [[buffer(0)]], device ushort* dst [[buffer(1)]], KI batch [[buffer(2)]], KI rows [[buffer(3)]],
                                   KI cols [[buffer(4)]], KI ld [[buffer(5)]], KI ldd [[buffer(6)]], constant ulong& sS [[buffer(7)]],
                                   constant ulong& sD [[buffer(8)]], MGT_IDS) {
    const int cq = (cols + 3) >> 2;
    const ulong total = (ulong)batch * (ulong)rows * (ulong)cq;
    MGT_GRID_STRIDE(i, total) {
        const ulong zr = i / (ulong)cq;
        const int c = (int)(i - zr * (ulong)cq) * 4;
        const ulong z = zr / (ulong)rows;
        const int r = (int)(zr - z * (ulong)rows);
        device const float* s = src + z * sS + (ulong)r * (ulong)ld + (ulong)c;
        device ushort* d = dst + z * sD + (ulong)r * (ulong)ldd + (ulong)c;
        for (int t = 0; t < 4; t++)
            if (c + t < cols) d[t] = mgt_bf16(s[t]);
    }
}

// Precise operand packing: x.w to ~16 mantissa bits is xh.wh + xl.wh + xh.wl (h = bf16(x), l = bf16(x - h)), one GEMM over a K three times
// longer. Segment g (0..2) of the packed operand holds the lo plane when bit g of loMask is set, else the hi plane. kmajor = 0 (K along c):
// dst[z*sD + r*ldd + g*cols + c], ldd >= 3*cols; kmajor = 1 (K along r): dst[z*sD + (g*rows + r)*ldd + c], ldd >= cols.
// src: f32 read, element (r, c) of batch z at src[z*sS + r*ld + c]; dst: bf16 write; batch, rows, cols: extent; ld: source row stride; ldd: destination row stride; sS, sD: batch strides in elements; kmajor: K runs along r; loMask: segments that take the lo plane.
// Launch: 1D over batch * rows * cols, any grid size, 256 threads per threadgroup.
kernel void cast_f32_bf16_p3_kernel(CF src [[buffer(0)]], device ushort* dst [[buffer(1)]], KI batch [[buffer(2)]], KI rows [[buffer(3)]],
                                   KI cols [[buffer(4)]], KI ld [[buffer(5)]], KI ldd [[buffer(6)]], constant ulong& sS [[buffer(7)]],
                                   constant ulong& sD [[buffer(8)]], KI kmajor [[buffer(9)]], KI loMask [[buffer(10)]], MGT_IDS) {
    const ulong per = (ulong)rows * (ulong)cols;
    MGT_GRID_STRIDE(i, per * (ulong)batch) {
        const ulong z = i / per;
        const ulong rem = i - z * per;
        const int r = (int)(rem / (ulong)cols), c = (int)(rem - (ulong)r * (ulong)cols);
        const float v = src[z * sS + (ulong)r * (ulong)ld + (ulong)c];
        const ushort hi = mgt_bf16(v);
        const ushort lo = mgt_bf16(v - mgt_bf16_to_float(hi));
        for (int g = 0; g < 3; g++) {
            const ushort x = ((loMask >> g) & 1) ? lo : hi;
            const ulong o = kmajor ? z * sD + (ulong)(g * rows + r) * (ulong)ldd + (ulong)c : z * sD + (ulong)r * (ulong)ldd + (ulong)(g * cols + c);
            dst[o] = x;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// weight decode

// binary16 bits to f32.
// Per-thread helper, no launch geometry.
inline float mgt_f16(ushort v) { return (float)as_type<half>(v); }
inline float mgt_f16_at(device const uchar* p) { return mgt_f16((ushort)p[0] | ((ushort)p[1] << 8)); }

// One weight of a Q4_K super-block (144 bytes, 256 weights). sb: super-block; e: index 0..255.
inline float mgt_q4k(device const uchar* sb, int e) {
    const float d = mgt_f16_at(sb), dmin = mgt_f16_at(sb + 2);
    device const uchar* sc = sb + 4;
    device const uchar* qs = sb + 16;
    const int b = e / 32, l = e % 32;
    float s, m;
    if (b < 4) {
        s = d * (float)(sc[b] & 0x3F);
        m = dmin * (float)(sc[4 + b] & 0x3F);
    } else {
        const int j = b - 4;
        s = d * (float)((sc[8 + j] & 0x0F) | ((sc[j] >> 2) & 0x30));
        m = dmin * (float)((sc[8 + j] >> 4) | ((sc[4 + j] >> 2) & 0x30));
    }
    const uchar q = qs[(b / 2) * 32 + l];
    return (float)((b % 2) == 0 ? (q & 0x0F) : (q >> 4)) * s - m;
}

// One weight of a Q5_K super-block (176 bytes, 256 weights).
inline float mgt_q5k(device const uchar* sb, int e) {
    const float d = mgt_f16_at(sb), dmin = mgt_f16_at(sb + 2);
    device const uchar* sc = sb + 4;
    device const uchar* qh = sb + 16;
    device const uchar* qs = sb + 48;
    const int b = e / 32, l = e % 32;
    float s, m;
    if (b < 4) {
        s = d * (float)(sc[b] & 0x3F);
        m = dmin * (float)(sc[4 + b] & 0x3F);
    } else {
        const int j = b - 4;
        s = d * (float)((sc[8 + j] & 0x0F) | ((sc[j] >> 2) & 0x30));
        m = dmin * (float)((sc[8 + j] >> 4) | ((sc[4 + j] >> 2) & 0x30));
    }
    const uchar q = qs[(b / 2) * 32 + l];
    const int hb = (qh[l] >> b) & 1;
    const int v = ((b % 2) == 0 ? (int)(q & 0x0F) : (int)(q >> 4)) | (hb << 4);
    return (float)v * s - m;
}

// One weight of a Q6_K super-block (210 bytes, 256 weights).
inline float mgt_q6k(device const uchar* sb, int e) {
    device const uchar* ql = sb;
    device const uchar* qh = sb + 128;
    device const char* scales = (device const char*)(sb + 192);
    const float d = mgt_f16_at(sb + 208);
    const int n = (e / 128) * 128, rem = e % 128, g = rem / 32, l = rem % 32;
    const int qlo = n / 2, qho = n / 4, is = n / 16 + l / 16;
    int q;
    if (g == 0) q = (int)((ql[qlo + l] & 0x0F) | (((qh[qho + l] >> 0) & 3) << 4)) - 32;
    else if (g == 1) q = (int)((ql[qlo + l + 32] & 0x0F) | (((qh[qho + l] >> 2) & 3) << 4)) - 32;
    else if (g == 2) q = (int)((ql[qlo + l] >> 4) | (((qh[qho + l] >> 4) & 3) << 4)) - 32;
    else q = (int)((ql[qlo + l + 32] >> 4) | (((qh[qho + l] >> 6) & 3) << 4)) - 32;
    return d * (float)scales[is + 2 * g] * (float)q;
}

// Element id of a quantised tensor as f32. quantType: 0 Q4_0, 1 Q8_0, 4 F16, 12 Q4_K, 13 Q5_K, 14 Q6_K, 30 BF16, 33 Q4_1, 142 PQ2_0;
// anything else is an f32 copy (same codes as the HIP mgt_dq1).
inline float mgt_dq1(device const uchar* in, int quantType, ulong id) {
    if (quantType == 1) {
        device const uchar* b = in + (id / 32) * 34;
        return (float)((device const char*)(b + 2))[id % 32] * mgt_f16_at(b);
    } else if (quantType == 0) {
        device const uchar* b = in + (id / 32) * 18;
        const int j = (int)(id % 32);
        const uchar v = b[2 + (j & 15)];
        return ((float)(j < 16 ? (v & 0x0F) : (v >> 4)) - 8.0f) * mgt_f16_at(b);
    } else if (quantType == 33) {
        device const uchar* b = in + (id / 32) * 20;
        const int j = (int)(id % 32);
        const uchar v = b[4 + (j & 15)];
        return (float)(j < 16 ? (v & 0x0F) : (v >> 4)) * mgt_f16_at(b) + mgt_f16_at(b + 2);
    } else if (quantType == 30) {
        return mgt_bf16_to_float(((device const ushort*)in)[id]);
    } else if (quantType == 4) {
        return mgt_f16(((device const ushort*)in)[id]);
    } else if (quantType == 142) {
        device const uchar* bp = in + (id / 128) * 34;
        const int e = (int)(id & 127);
        return (float)((int)((bp[2 + (e >> 2)] >> ((e & 3) * 2)) & 3) - 1) * mgt_f16_at(bp);
    } else if (quantType == 12) {
        return mgt_q4k(in + (id / 256) * 144, (int)(id % 256));
    } else if (quantType == 13) {
        return mgt_q5k(in + (id / 256) * 176, (int)(id % 256));
    } else if (quantType == 14) {
        return mgt_q6k(in + (id / 256) * 210, (int)(id % 256));
    }
    return ((device const float*)in)[id];
}

// Eight consecutive weights e0 .. e0 + 7 (e0 % 8 == 0) as f32 into v: the K-quant and Q8_0 formats decode their shared block scale once
// (the eight share one 32-weight sub-block, one 16-weight scale group in Q6_K), the others go element by element. Same arithmetic per
// element as mgt_dq1.
inline void mgt_dq8(device const uchar* in, int quantType, ulong e0, thread float* v) {
    if (quantType == 12 || quantType == 13) { // Q4_K, Q5_K
        const bool q5 = quantType == 13;
        device const uchar* sb = in + (e0 / 256) * (q5 ? 176 : 144);
        const int e = (int)(e0 % 256), b = e / 32, l = e % 32;
        const float d = mgt_f16_at(sb), dmin = mgt_f16_at(sb + 2);
        device const uchar* sc = sb + 4;
        float s, m;
        if (b < 4) {
            s = d * (float)(sc[b] & 0x3F);
            m = dmin * (float)(sc[4 + b] & 0x3F);
        } else {
            const int j = b - 4;
            s = d * (float)((sc[8 + j] & 0x0F) | ((sc[j] >> 2) & 0x30));
            m = dmin * (float)((sc[8 + j] >> 4) | ((sc[4 + j] >> 2) & 0x30));
        }
        device const uchar* qs = sb + (q5 ? 48 : 16) + (b / 2) * 32 + l;
        device const uchar* qh = sb + 16 + l;
        const int sh = (b % 2) * 4;
        for (int t = 0; t < 8; t++) {
            int q = (qs[t] >> sh) & 0x0F;
            if (q5) q |= ((qh[t] >> b) & 1) << 4;
            v[t] = (float)q * s - m;
        }
    } else if (quantType == 14) { // Q6_K
        device const uchar* sb = in + (e0 / 256) * 210;
        const int e = (int)(e0 % 256);
        const int n = (e / 128) * 128, rem = e % 128, g = rem / 32, l = rem % 32;
        device const uchar* ql = sb + n / 2 + l + (g & 1) * 32;
        device const uchar* qh = sb + 128 + n / 4 + l;
        const float ds = mgt_f16_at(sb + 208) * (float)((device const char*)(sb + 192))[n / 16 + l / 16 + 2 * g];
        const int lsh = (g >> 1) * 4, hsh = 2 * g;
        for (int t = 0; t < 8; t++) v[t] = ds * (float)((int)(((ql[t] >> lsh) & 0x0F) | (((qh[t] >> hsh) & 3) << 4)) - 32);
    } else if (quantType == 1) { // Q8_0
        device const uchar* b = in + (e0 / 32) * 34;
        device const char* q = (device const char*)(b + 2) + e0 % 32;
        const float d = mgt_f16_at(b);
        for (int t = 0; t < 8; t++) v[t] = (float)q[t] * d;
    } else {
        for (int t = 0; t < 8; t++) v[t] = mgt_dq1(in, quantType, e0 + (ulong)t);
    }
}

// One-pass decode straight to bf16: element e of the row-major [n / cols, cols] weight goes to out[(e / cols) * ldd + e % cols]
// (ldd >= cols leaves room for padding or appended columns). Each thread decodes 8 consecutive elements per grid-stride step.
// in: quantised tensor read; out: bf16 write; n: element count; quantType: see mgt_dq1; cols: matrix columns; ldd: row stride of out.
// Launch: 1D, any grid size, 256 threads per threadgroup; grid-stride over ceil(n / 8).
kernel void dequantize_to_bf16_kernel(device const uchar* in [[buffer(0)]], device ushort* out [[buffer(1)]], constant ulong& n [[buffer(2)]],
                                KI quantType [[buffer(3)]], KI cols [[buffer(4)]], KI ldd [[buffer(5)]], MGT_IDS) {
    MGT_GRID_STRIDE(g, (n + 7) / 8) {
        const ulong e0 = g * 8;
        ulong row = e0 / (ulong)cols;
        int col = (int)(e0 - row * (ulong)cols);
        if (e0 + 8 <= n && col + 8 <= cols) { // the common case: eight whole elements of one row
            float v[8];
            mgt_dq8(in, quantType, e0, v);
            device packed_ushort4* o = (device packed_ushort4*)(out + row * (ulong)ldd + (ulong)col);
            o[0] = packed_ushort4(mgt_bf16(v[0]), mgt_bf16(v[1]), mgt_bf16(v[2]), mgt_bf16(v[3]));
            o[1] = packed_ushort4(mgt_bf16(v[4]), mgt_bf16(v[5]), mgt_bf16(v[6]), mgt_bf16(v[7]));
            continue;
        }
        for (int t = 0; t < 8 && e0 + (ulong)t < n; t++) {
            out[row * (ulong)ldd + (ulong)col] = mgt_bf16(mgt_dq1(in, quantType, e0 + (ulong)t));
            if (++col == cols) {
                col = 0;
                row++;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// GEMM

// Output tile 64 x 64 per threadgroup (backend.Gemm2Tile("metal"): grid ceil(M/64) * ceil(N/64) tiles, swizzled in groups of 8 M tiles),
// K step 16, 128 threads = 4 simdgroups as 2 (M) x 2 (N), simdgroup tile 32 x 32 = 4 x 4 fragments of 8x8. The small tile keeps the
// threadgroup memory at 5 KB, so several threadgroups share a core and hide each other's load latency; every fixed-length loop is fully
// unrolled so the 16 accumulators stay in registers (measured on M2 Pro: 3.5 TFLOPS at 4096 x 10240 x 2560, 5x the 128 x 128 design).
#define MGT_G2_BM 64
#define MGT_G2_BN 64
#define MGT_G2_BK 16
#define MGT_G2_NT 128
#define MGT_G2_UNROLL _Pragma("clang loop unroll(full)")

// Operand tiles are copied unchanged from their device layout: ROWK (K contiguous, element (row, k) at S[row*ld + k]) as [row][k] with row
// stride BK + 8; K-major (element (k, col) at S[k*ld + col]) as [k][col] with row stride 64 + 8 (both 16 B aligned rows). 8 bf16 per chunk.
#define MGT_G2_LROWK (MGT_G2_BK + 8)
#define MGT_G2_LKMAJ (MGT_G2_BM + 8)

// 8 bf16 at p, zero where !ok or past `left` elements. ROWK operands are 16 B aligned with ld % 8 == 0 (one 16 B load); K-major ones only
// 8 B aligned with ld % 4 == 0 (two 8 B loads).
template <bool ROWK>
inline uint4 mgt_g2_chunk(device const ushort* p, bool ok, int left) {
    if (ok && left >= 8) {
        if (ROWK) return *(device const uint4*)p;
        const uint2 lo = *(device const uint2*)p, hi = *(device const uint2*)(p + 4);
        return uint4(lo.x, lo.y, hi.x, hi.y);
    }
    ushort v[8];
    MGT_G2_UNROLL
    for (int i = 0; i < 8; i++) v[i] = (ok && i < left) ? p[i] : (ushort)0;
    return uint4(v[0] | ((uint)v[1] << 16), v[2] | ((uint)v[3] << 16), v[4] | ((uint)v[5] << 16), v[6] | ((uint)v[7] << 16));
}

// Chunk tid of a 64 x 16 operand tile (64 rows/cols of the output side, 16 of K): ROWK: row tid >> 1, k = k0 + (tid & 1) * 8; K-major:
// k = k0 + (tid >> 3), col = base + (tid & 7) * 8. R: rows/cols of the output side; K: K extent.
template <bool ROWK>
inline uint4 mgt_g2_fetch(device const ushort* S, int ld, int base, int R, int k0, int K, uint tid) {
    if (ROWK) {
        const int r = base + (int)(tid >> 1), kc = k0 + (int)(tid & 1) * 8;
        return mgt_g2_chunk<true>(S + (ulong)r * (ulong)ld + (ulong)kc, r < R, K - kc);
    }
    const int k = k0 + (int)(tid >> 3), c = base + (int)(tid & 7) * 8;
    return mgt_g2_chunk<false>(S + (ulong)k * (ulong)ld + (ulong)c, k < K, R - c);
}

template <bool ROWK>
inline void mgt_g2_stash(threadgroup ushort* s, uint4 v, uint tid) {
    if (ROWK) *(threadgroup uint4*)(s + (tid >> 1) * MGT_G2_LROWK + (tid & 1) * 8) = v;
    else *(threadgroup uint4*)(s + (tid >> 3) * MGT_G2_LKMAJ + (tid & 7) * 8) = v;
}

// Two bf16 widened to f32: consecutive (p[0], p[1]) or strided (p[0], p[stride]).
inline float2 mgt_g2_pair(threadgroup const ushort* p) {
    const uint w = *(threadgroup const uint*)p;
    return float2(as_type<float>(w << 16), as_type<float>(w & 0xFFFF0000u));
}
inline float2 mgt_g2_pair_s(threadgroup const ushort* p, int stride) { return float2(mgt_bf16_to_float(p[0]), mgt_bf16_to_float(p[stride])); }

// Lane (fm, fn) pair of an 8x8 fragment. A fragment rows are m, columns k; B fragment rows are k, columns n. s: staged tile; r: first
// row/col of the fragment on the output side (m for A, n for B); kk: first k.
template <bool ROWK>
inline float2 mgt_g2_afrag(threadgroup const ushort* s, int r, int kk, int fm, int fn) {
    return ROWK ? mgt_g2_pair(s + (r + fm) * MGT_G2_LROWK + kk + fn) : mgt_g2_pair_s(s + (kk + fn) * MGT_G2_LKMAJ + r + fm, MGT_G2_LKMAJ);
}
template <bool ROWK>
inline float2 mgt_g2_bfrag(threadgroup const ushort* s, int c, int kk, int fm, int fn) {
    return ROWK ? mgt_g2_pair_s(s + (c + fn) * MGT_G2_LROWK + kk + fm, MGT_G2_LROWK) : mgt_g2_pair(s + (kk + fm) * MGT_G2_LKMAJ + c + fn);
}

// C[M,N] (+)= op(A) . op(B) on bf16 operands, f32 accumulation (contract of the HIP gemm2 kernels). AROWK: A[m*lda + k] (!transA), else
// A[k*lda + m]; BROWK: B[n*ldb + k] (transB), else B[k*ldb + n]. Batch z = blockIdx.y / ksplit: A += z*sA, B += (z/bdiv)*sB, C += z*sC.
// Split-K: split s = blockIdx.y % ksplit multiplies K range [s*kslice, ...) and writes its partial to C + s*sSplit.
template <bool AROWK, bool BROWK>
inline void mgt_g2_body(device const ushort* A, device const ushort* B, device float* C, int M, int N, int K, int lda, int ldb, int ldc,
                        int accumulate, ulong sA, ulong sB, ulong sC, int bdiv, int ksplit, int kslice, ulong sSplit, threadgroup ushort* sa,
                        threadgroup ushort* sb, uint3 blockIdx, uint tid, uint lane, uint sg) {
    int z = (int)blockIdx.y, ks = 0;
    if (ksplit > 1) {
        z = (int)blockIdx.y / ksplit;
        ks = (int)blockIdx.y % ksplit;
    }
    const int k0s = ks * kslice;
    if (ksplit > 1) K = min(K - k0s, kslice);
    A += (ulong)z * sA + (AROWK ? (ulong)k0s : (ulong)k0s * (ulong)lda);
    B += (ulong)(z / bdiv) * sB + (BROWK ? (ulong)k0s : (ulong)k0s * (ulong)ldb);
    C += (ulong)z * sC + (ulong)ks * sSplit;
    const int nTilesM = (M + MGT_G2_BM - 1) / MGT_G2_BM, nTilesN = (N + MGT_G2_BN - 1) / MGT_G2_BN;
    const int bid = (int)blockIdx.x, width = 8 * nTilesN, gfirst = (bid / width) * 8, gsize = min(nTilesM - gfirst, 8);
    const int mBase = (gfirst + (bid % width) % gsize) * MGT_G2_BM, nBase = ((bid % width) / gsize) * MGT_G2_BN;
    const int wm = (int)sg >> 1, wn = (int)sg & 1;
    const int q = (int)(lane >> 2);
    const int fm = (q & 4) + (int)((lane >> 1) & 3), fn = ((q & 2) << 1) + (int)((lane & 1) << 1);
    simdgroup_float8x8 acc[4][4];
    MGT_G2_UNROLL
    for (int i = 0; i < 4; i++) {
        MGT_G2_UNROLL
        for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint4 ra = mgt_g2_fetch<AROWK>(A, lda, mBase, M, 0, K, tid), rb = mgt_g2_fetch<BROWK>(B, ldb, nBase, N, 0, K, tid);
    for (int k0 = 0; k0 < K; k0 += MGT_G2_BK) {
        mgt_g2_stash<AROWK>(sa, ra, tid);
        mgt_g2_stash<BROWK>(sb, rb, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + MGT_G2_BK < K) {
            ra = mgt_g2_fetch<AROWK>(A, lda, mBase, M, k0 + MGT_G2_BK, K, tid);
            rb = mgt_g2_fetch<BROWK>(B, ldb, nBase, N, k0 + MGT_G2_BK, K, tid);
        }
        MGT_G2_UNROLL
        for (int kk = 0; kk < MGT_G2_BK; kk += 8) {
            simdgroup_float8x8 b[4];
            MGT_G2_UNROLL
            for (int j = 0; j < 4; j++)
                reinterpret_cast<thread float2&>(b[j].thread_elements()) = mgt_g2_bfrag<BROWK>(sb, wn * 32 + j * 8, kk, fm, fn);
            MGT_G2_UNROLL
            for (int i = 0; i < 4; i++) {
                simdgroup_float8x8 a;
                reinterpret_cast<thread float2&>(a.thread_elements()) = mgt_g2_afrag<AROWK>(sa, wm * 32 + i * 8, kk, fm, fn);
                MGT_G2_UNROLL
                for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a, b[j], acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    MGT_G2_UNROLL
    for (int i = 0; i < 4; i++) {
        const int m = mBase + wm * 32 + i * 8 + fm;
        if (m >= M) continue;
        MGT_G2_UNROLL
        for (int j = 0; j < 4; j++) {
            thread float2& e = reinterpret_cast<thread float2&>(acc[i][j].thread_elements());
            const int n = nBase + wn * 32 + j * 8 + fn;
            device float* p = C + (ulong)m * (ulong)ldc + (ulong)n;
            if (n < N) p[0] = accumulate ? p[0] + e[0] : e[0];
            if (n + 1 < N) p[1] = accumulate ? p[1] + e[1] : e[1];
        }
    }
}

// The four storage layouts of the operands; arguments as mgt_g2_body.
// Launch: grid (ceil(M / 64) * ceil(N / 64), batch * ksplit), 128 threads per threadgroup (backend.Gemm2Tile).
#define MGT_G2_KERNEL(NAME, AROWK, BROWK)                                                                                               \
    kernel void NAME(device const ushort* A [[buffer(0)]], device const ushort* B [[buffer(1)]], DF C [[buffer(2)]], KI M [[buffer(3)]], \
                     KI N [[buffer(4)]], KI K [[buffer(5)]], KI lda [[buffer(6)]], KI ldb [[buffer(7)]], KI ldc [[buffer(8)]],             \
                     KI accumulate [[buffer(9)]], constant ulong& sA [[buffer(10)]], constant ulong& sB [[buffer(11)]],                    \
                     constant ulong& sC [[buffer(12)]], KI bdiv [[buffer(13)]], KI ksplit [[buffer(14)]], KI kslice [[buffer(15)]],        \
                     constant ulong& sSplit [[buffer(16)]], MGT_IDS) {                                                                    \
        threadgroup uint4 sa4[(AROWK ? MGT_G2_BM * MGT_G2_LROWK : MGT_G2_BK * MGT_G2_LKMAJ) / 8];                                       \
        threadgroup uint4 sb4[(BROWK ? MGT_G2_BN * MGT_G2_LROWK : MGT_G2_BK * MGT_G2_LKMAJ) / 8];                                       \
        mgt_g2_body<AROWK, BROWK>(A, B, C, M, N, K, lda, ldb, ldc, accumulate, sA, sB, sC, bdiv, ksplit, kslice, sSplit,                  \
                                  (threadgroup ushort*)sa4, (threadgroup ushort*)sb4, blockIdx, threadIdx.x, simdLane, simdId);         \
    }

MGT_G2_KERNEL(gemm_bf16_nt_kernel, true, true)   // C = A . B^T   (x . W^T)
MGT_G2_KERNEL(gemm_bf16_nn_kernel, true, false)  // C = A . B     (dy . W)
MGT_G2_KERNEL(gemm_bf16_tn_kernel, false, false) // C = A^T . B   (dy^T . x)
MGT_G2_KERNEL(gemm_bf16_tt_kernel, false, true)  // C = A^T . B^T

// Sums the split-K partials: ws[p*sSplit + z*sCw + m*ldw + n] over p -> C[z*sC + m*ldc + n] (+= when accumulate).
// ws: f32 read; C: f32 write or accumulate; M, N: dims; ldw: workspace row stride; sCw: workspace batch stride; sSplit: stride between partials; ldc: C row stride; sC: C batch stride; accumulate: nonzero adds; ksplit: partial count; batch: matrices.
// Launch: 1D over batch * M * N, any grid size, 256 threads per threadgroup.
kernel void gemm_splitk_reduce_kernel(CF ws [[buffer(0)]], DF C [[buffer(1)]], KI M [[buffer(2)]], KI N [[buffer(3)]], KI ldw [[buffer(4)]],
                                       constant ulong& sCw [[buffer(5)]], constant ulong& sSplit [[buffer(6)]], KI ldc [[buffer(7)]],
                                       constant ulong& sC [[buffer(8)]], KI accumulate [[buffer(9)]], KI ksplit [[buffer(10)]], KI batch [[buffer(11)]],
                                       MGT_IDS) {
    const ulong mn = (ulong)M * (ulong)N;
    MGT_GRID_STRIDE(i, (ulong)batch * mn) {
        const ulong z = i / mn;
        const ulong rem = i - z * mn;
        const int m = (int)(rem / (ulong)N), n = (int)(rem - (ulong)m * (ulong)N);
        const ulong ow = z * sCw + (ulong)m * (ulong)ldw + (ulong)n;
        const ulong oc = z * sC + (ulong)m * (ulong)ldc + (ulong)n;
        float s = 0.0f;
        for (int p = 0; p < ksplit; p++) s += ws[ow + (ulong)p * sSplit];
        C[oc] = accumulate ? C[oc] + s : s;
    }
}
