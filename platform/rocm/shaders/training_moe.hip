#ifndef TRAINING_MOE_HIP
#define TRAINING_MOE_HIP

#include "common.hip"
#include "training_gemm.hip"

// Tile constants of the grouped MoE kernels: BM pair rows and BN output columns per block, ST row stride of the staged bf16 tiles, THREADS per block. Expert weights are raw ggml Q4_1 stacks [E, out, in] (block = f16 d, f16 m, 16 nibble bytes, value = d*q+m, matrix e starts at e*matBytes), dequantised in the tile loader and rounded to bf16; activations are rounded to bf16 when staged, accumulation is f32. Pair-major buffers (hg, hu, act, y, dhg, dhu, dxp) are indexed by pair p = t*K + k.
#define MGT_MOE_BM 128
#define MGT_MOE_BN 64
#define MGT_MOE_ST 40
#define MGT_MOE_THREADS 256

// Router top-K: one thread per token takes the K largest raw logits (lowest index wins ties), applies sigmoid, optionally renormalises, and multiplies by scale.
// logits: [T, NE] f32 read; ids: [T*K] i32 write (expert per pair); wts: [T*K] f32 write (weight per pair); T: tokens; NE: experts; K: experts per token (<= 16); renorm: nonzero to renormalise the K scores; scale: weight multiplier.
// Launch: ceil(T / 128) blocks, 128 threads per block.
extern "C" __global__ void moe_topk_kernel(const float* logits, int* ids, float* wts, int T, int NE, int K, int renorm, float scale) {
    const int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;
    const float* row = logits + (size_t)t * NE;
    int selE[16];
    float selV[16];
    float total = 0.f;
    for (int j = 0; j < K; j++) {
        float best = -INFINITY;
        int be = -1;
        for (int e = 0; e < NE; e++) {
            bool taken = false;
            for (int i = 0; i < j; i++) taken |= (selE[i] == e);
            if (taken) continue;
            const float v = row[e];
            if (be < 0 || v > best) { best = v; be = e; }
        }
        selE[j] = be;
        selV[j] = 1.0f / (1.0f + expf(-best));
        total += selV[j];
    }
    const float norm = renorm ? 1.0f / total : 1.0f;
    for (int j = 0; j < K; j++) {
        ids[t * K + j] = selE[j];
        wts[t * K + j] = selV[j] * norm * scale;
    }
}

// Per-expert pair list: pairs[e*T + i] is the i-th (ascending) pair routed to expert e, deterministic order.
// ids: [P] i32 read (expert per pair); counts: [NE] i32 write (pairs per expert); pairs: [NE, T] i32 write; T: tokens; P: pair count (T*K).
// Launch: NE blocks (blockIdx.x = expert), 256 threads per block (sScan is sized 256).
extern "C" __global__ void moe_bucket_kernel(const int* ids, int* counts, int* pairs, int T, int P) {
    __shared__ int sScan[256];
    __shared__ int sBase;
    const int e = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (tid == 0) sBase = 0;
    __syncthreads();
    for (int chunk = 0; chunk < P; chunk += 256) {
        const int p = chunk + tid;
        const int flag = (p < P && ids[p] == e) ? 1 : 0;
        sScan[tid] = flag;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const int v = tid >= off ? sScan[tid - off] : 0;
            __syncthreads();
            sScan[tid] += v;
            __syncthreads();
        }
        if (flag) pairs[(size_t)e * T + sBase + sScan[tid] - 1] = p;
        const int tot = sScan[255];
        __syncthreads();
        if (tid == 0) sBase += tot;
        __syncthreads();
    }
    if (tid == 0) counts[e] = sBase;
}

// Tile list for all experts: (expert, first row) of every 128-row tile, plus its length.
// counts: [NE] i32 read; tiles: [2 * maxTiles] i32 write ((expert, first row) pairs); nTiles: [1] i32 write; NE: experts (<= 512).
// Launch: 1 block, 256 threads.
extern "C" __global__ void moe_tiles_kernel(const int* counts, int* tiles, int* nTiles, int NE) {
    __shared__ int sOff[513];
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < NE; e++) {
            sOff[e] = acc;
            acc += (counts[e] + MGT_MOE_BM - 1) / MGT_MOE_BM;
        }
        sOff[NE] = acc;
        *nTiles = acc;
    }
    __syncthreads();
    for (int e = tid; e < NE; e += (int)blockDim.x) {
        const int n = sOff[e + 1] - sOff[e];
        for (int j = 0; j < n; j++) {
            tiles[2 * (sOff[e] + j)] = e;
            tiles[2 * (sOff[e] + j) + 1] = j * MGT_MOE_BM;
        }
    }
}

// Per-thread accumulator of a 128 x 64 output tile: WMMA fragments (4 x v8f per wave, 16 rows per wave) on gfx12, 4 x 8 floats per thread in the portable path.
#if MGT_GEMM_WMMA
struct MgtMoeAcc { mgt_v8f v[4]; };
// Zeroes an accumulator.
// a: accumulator.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mgt_moe_zero(MgtMoeAcc& a) {
    for (int i = 0; i < 4; i++) a.v[i] = (mgt_v8f){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
}
// acc += sx[128 x 32] . sw[64 x 32]^T for the rows this thread (portable) or wave (WMMA) owns.
// a: accumulator; sx: [128, ST] bf16 shared activations tile; sw: [64, ST] bf16 shared weights tile.
// Block helper (all 256 threads call it), no launch geometry of its own.
__device__ __forceinline__ void mgt_moe_mma(MgtMoeAcc& a, const unsigned short* sx, const unsigned short* sw) {
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    for (int ks = 0; ks < 2; ks++) {
        const int kOff = ks * 16 + (lane >> 4) * 8;
        const mgt_v8s av = *(const mgt_v8s*)(sx + (wave * 16 + (lane & 15)) * MGT_MOE_ST + kOff);
        for (int nf = 0; nf < 4; nf++) {
            const mgt_v8s bv = *(const mgt_v8s*)(sw + (nf * 16 + (lane & 15)) * MGT_MOE_ST + kOff);
            a.v[nf] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, a.v[nf]);
        }
    }
}
// Calls f(row, col, a, b) for every tile element this thread owns: row in [0, 128), col in [0, 64), and the matching values of accumulators a and b.
// a, b: accumulators (b may be a dummy); f: callback.
// Block helper (all 256 threads call it), no launch geometry of its own.
template <typename F>
__device__ __forceinline__ void mgt_moe_visit(const MgtMoeAcc& a, const MgtMoeAcc& b, F f) {
    const int lane = (int)threadIdx.x & 31, wave = (int)threadIdx.x >> 5;
    for (int nf = 0; nf < 4; nf++)
        for (int i = 0; i < 8; i++) f(wave * 16 + (lane >> 4) * 8 + i, nf * 16 + (lane & 15), a.v[nf][i], b.v[nf][i]);
}
#else
struct MgtMoeAcc { float v[4][8]; };
// Zeroes an accumulator.
// a: accumulator.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mgt_moe_zero(MgtMoeAcc& a) {
    for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) a.v[i][j] = 0.f;
}
// acc += sx[128 x 32] . sw[64 x 32]^T for the rows this thread (portable) or wave (WMMA) owns.
// a: accumulator; sx: [128, ST] bf16 shared activations tile; sw: [64, ST] bf16 shared weights tile.
// Block helper (all 256 threads call it), no launch geometry of its own.
__device__ __forceinline__ void mgt_moe_mma(MgtMoeAcc& a, const unsigned short* sx, const unsigned short* sw) {
    const int ty = (int)threadIdx.x >> 3, tx = (int)threadIdx.x & 7;
    for (int k = 0; k < 32; k++) {
        float av[4], bv[8];
        for (int i = 0; i < 4; i++) av[i] = mgt_bf16_to_float(sx[(ty * 4 + i) * MGT_MOE_ST + k]);
        for (int j = 0; j < 8; j++) bv[j] = mgt_bf16_to_float(sw[(tx * 8 + j) * MGT_MOE_ST + k]);
        for (int i = 0; i < 4; i++) for (int j = 0; j < 8; j++) a.v[i][j] += av[i] * bv[j];
    }
}
// Calls f(row, col, a, b) for every tile element this thread owns: row in [0, 128), col in [0, 64), and the matching values of accumulators a and b.
// a, b: accumulators (b may be a dummy); f: callback.
// Block helper (all 256 threads call it), no launch geometry of its own.
template <typename F>
__device__ __forceinline__ void mgt_moe_visit(const MgtMoeAcc& a, const MgtMoeAcc& b, F f) {
    const int ty = (int)threadIdx.x >> 3, tx = (int)threadIdx.x & 7;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++) f(ty * 4 + i, tx * 8 + j, a.v[i][j], b.v[i][j]);
}
#endif

// Stages a 128 x 32 tile of an f32 matrix into sx as bf16. MODE 0: row = p / topK (token rows); 1: row = p (pair rows); 2: token row scaled by wts[p]. Rows with sPair < 0 are zero.
// sx: [128, ST] bf16 shared write; A: f32 matrix read; wts: [P] f32 read (MODE 2 only); sPair: [128] pair ids of the tile (-1 = none); topK: experts per token; lda: row stride of A; k0: first column.
// Block helper (all 256 threads call it), no launch geometry of its own.
template <int MODE>
__device__ __forceinline__ void mgt_moe_stageA(unsigned short* sx, const float* A, const float* wts, const int* sPair, int topK, int lda, int k0) {
    const int lid = (int)threadIdx.x;
    for (int it = 0; it < 4; it++) {
        const int idx = lid + it * MGT_MOE_THREADS;
        const int ml = idx >> 3, kq = (idx & 7) * 4;
        const int p = sPair[ml];
        float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
        if (p >= 0) {
            const size_t row = (MODE == 1) ? (size_t)p : (size_t)(p / topK);
            f = *(const float4*)(A + row * (size_t)lda + (size_t)k0 + (size_t)kq);
            if (MODE == 2) { const float w = wts[p]; f.x *= w; f.y *= w; f.z *= w; f.w *= w; }
        }
        unsigned short* d = sx + ml * MGT_MOE_ST + kq;
        d[0] = mgt_bf16(f.x); d[1] = mgt_bf16(f.y); d[2] = mgt_bf16(f.z); d[3] = mgt_bf16(f.w);
    }
}

// Dequantises elements q*8 .. q*8+7 (q = 0..3) of a Q4_1 block to bf16, written to dst[i*stride].
// blk: 20-byte Q4_1 block; q: eighth of the 32-element block; dst: bf16 destination; stride: element stride of dst.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mgt_moe_dec8(const unsigned char* blk, int q, unsigned short* dst, int stride) {
    const unsigned dm = *(const unsigned*)blk;
    const float d = mg_half_to_float((unsigned short)(dm & 0xFFFFu));
    const float m = mg_half_to_float((unsigned short)(dm >> 16));
    const unsigned w0 = *(const unsigned*)(blk + 4 + (q & 1) * 8);
    const unsigned w1 = *(const unsigned*)(blk + 8 + (q & 1) * 8);
    for (int i = 0; i < 8; i++) {
        const unsigned w = i < 4 ? w0 : w1;
        const unsigned byte = (w >> (8 * (i & 3))) & 0xFFu;
        const unsigned nib = q >= 2 ? (byte >> 4) : (byte & 0xFu);
        dst[i * stride] = mgt_bf16((float)nib * d + m);
    }
}

// Weight tile for products x . W^T (reduction along the weight row): rows n0..n0+63 of the matrix, Q4_1 block kblk, into sw[n][k]; rows >= N are zero.
// sw: [64, ST] bf16 shared write; W: Q4_1 matrix [N, K] read; N: weight rows; rowBytes: bytes per weight row; n0: first row; kblk: block index along K.
// Block helper (all 256 threads call it), no launch geometry of its own.
__device__ __forceinline__ void mgt_moe_stageW_nat(unsigned short* sw, const unsigned char* W, int N, size_t rowBytes, int n0, int kblk) {
    const int lid = (int)threadIdx.x;
    const int r = lid >> 2, q = lid & 3;
    unsigned short* dst = sw + r * MGT_MOE_ST + q * 8;
    if (n0 + r >= N) {
        for (int i = 0; i < 8; i++) dst[i] = 0;
        return;
    }
    mgt_moe_dec8(W + (size_t)(n0 + r) * rowBytes + (size_t)kblk * 20, q, dst, 1);
}

// Weight tile for products dy . W (reduction along the weight column): weight rows nr0..nr0+31, columns k0..k0+63, into sw[k][nr]; columns >= inDim are zero.
// sw: [64, ST] bf16 shared write; W: Q4_1 matrix [rows, inDim] read; inDim: weight columns; rowBytes: bytes per weight row; nr0: first weight row; k0: first column.
// Block helper (all 256 threads call it), no launch geometry of its own.
__device__ __forceinline__ void mgt_moe_stageW_tr(unsigned short* sw, const unsigned char* W, int inDim, size_t rowBytes, int nr0, int k0) {
    const int lid = (int)threadIdx.x;
    const int nr = lid >> 3, q8 = lid & 7;
    const int b = q8 >> 2, part = q8 & 3;
    unsigned short* dst = sw + (b * 32 + part * 8) * MGT_MOE_ST + nr;
    if (k0 + b * 32 >= inDim) {
        for (int i = 0; i < 8; i++) dst[i * MGT_MOE_ST] = 0;
        return;
    }
    mgt_moe_dec8(W + (size_t)(nr0 + nr) * rowBytes + (size_t)((k0 >> 5) + b) * 20, part, dst, MGT_MOE_ST);
}

// Resolves this block's tile (blockIdx.y) to its expert and first row and loads the 128 pair ids of the tile into sPair (-1 past the expert's count). Returns false when the tile index is beyond *nTiles.
// counts: [NE] i32 read; pairs: [NE, T] i32 read; tiles: [2 * maxTiles] i32 read; nTiles: [1] i32 read; T: tokens; sPair: [128] i32 shared write; e, m0: outputs, expert and first row of the tile.
// Block helper (all 256 threads call it), no launch geometry of its own.
__device__ __forceinline__ bool mgt_moe_begin(const int* counts, const int* pairs, const int* tiles, const int* nTiles, int T, int* sPair, int& e, int& m0) {
    const int ti = (int)blockIdx.y;
    if (ti >= *nTiles) return false;
    e = tiles[2 * ti];
    m0 = tiles[2 * ti + 1];
    const int cnt = counts[e];
    for (int i = (int)threadIdx.x; i < MGT_MOE_BM; i += MGT_MOE_THREADS) sPair[i] = (m0 + i < cnt) ? pairs[(size_t)e * T + m0 + i] : -1;
    __syncthreads();
    return true;
}

// SiLU x / (1 + exp(-x)).
// x: input value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mgt_silu(float x) { return x / (1.0f + expf(-x)); }

// Gate/up projection of all experts: hg = x Wg^T, hu = x Wu^T, act = silu(hg) * hu per pair.
// X: [T, H] f32 read; WG, WU: Q4_1 stacks [NE, I, H] read; counts, pairs, tiles, nTiles: routing tables; hg, hu, act: [P, I] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(I / 64), maxTiles), 256 threads per block; blockIdx.y = tile.
extern "C" __global__ void moe_gate_up_fwd_kernel(const float* X, const unsigned char* WG, const unsigned char* WU, const int* counts, const int* pairs,
                                                    const int* tiles, const int* nTiles, float* hg, float* hu, float* act,
                                                    int T, int topK, int H, int I, unsigned long long matBytes) {
    __shared__ unsigned short sx[MGT_MOE_BM * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ unsigned short swg[MGT_MOE_BN * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ unsigned short swu[MGT_MOE_BN * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0)) return;
    const int n0 = (int)blockIdx.x * MGT_MOE_BN;
    const size_t rowBytes = (size_t)(H / 32) * 20;
    const unsigned char* wg = WG + (size_t)e * matBytes;
    const unsigned char* wu = WU + (size_t)e * matBytes;
    MgtMoeAcc ag, au;
    mgt_moe_zero(ag);
    mgt_moe_zero(au);
    for (int k0 = 0; k0 < H; k0 += 32) {
        mgt_moe_stageA<0>(sx, X, nullptr, sPair, topK, H, k0);
        mgt_moe_stageW_nat(swg, wg, I, rowBytes, n0, k0 >> 5);
        mgt_moe_stageW_nat(swu, wu, I, rowBytes, n0, k0 >> 5);
        __syncthreads();
        mgt_moe_mma(ag, sx, swg);
        mgt_moe_mma(au, sx, swu);
        __syncthreads();
    }
    mgt_moe_visit(ag, au, [&](int r, int c, float g, float u) {
        const int p = sPair[r];
        const int n = n0 + c;
        if (p < 0 || n >= I) return;
        const size_t o = (size_t)p * I + n;
        hg[o] = g;
        hu[o] = u;
        act[o] = mgt_silu(g) * u;
    });
}

// Down projection of all experts: y[p] = act[p] . Wd^T (Wd is [H, I]).
// A: [P, I] f32 read (act); WD: Q4_1 stack [NE, H, I] read; counts, pairs, tiles, nTiles: routing tables; y: [P, H] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(H / 64), maxTiles), 256 threads per block; blockIdx.y = tile.
extern "C" __global__ void moe_down_fwd_kernel(const float* A, const unsigned char* WD, const int* counts, const int* pairs, const int* tiles,
                                                  const int* nTiles, float* y, int T, int topK, int H, int I, unsigned long long matBytes) {
    __shared__ unsigned short sx[MGT_MOE_BM * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ unsigned short sw[MGT_MOE_BN * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0)) return;
    const int n0 = (int)blockIdx.x * MGT_MOE_BN;
    const size_t rowBytes = (size_t)(I / 32) * 20;
    const unsigned char* wd = WD + (size_t)e * matBytes;
    MgtMoeAcc acc, none;
    mgt_moe_zero(acc);
    mgt_moe_zero(none);
    for (int k0 = 0; k0 < I; k0 += 32) {
        mgt_moe_stageA<1>(sx, A, nullptr, sPair, topK, I, k0);
        mgt_moe_stageW_nat(sw, wd, H, rowBytes, n0, k0 >> 5);
        __syncthreads();
        mgt_moe_mma(acc, sx, sw);
        __syncthreads();
    }
    mgt_moe_visit(acc, none, [&](int r, int c, float v, float) {
        const int p = sPair[r];
        const int n = n0 + c;
        if (p >= 0 && n < H) y[(size_t)p * H + n] = v;
    });
}

// Combines expert outputs: out[t] = (shared ? shared[t] : 0) + sum_k wts[t*K + k] * y[t*K + k].
// y: [P, H] f32 read; wts: [P] f32 read; shared: [T, H] f32 read (used when hasShared); out: [T, H] f32 write; T: tokens; H: hidden size; K: experts per token; hasShared: nonzero if shared is valid.
// Launch: 1D over T * H, ceil(T * H / 256) blocks, 256 threads per block.
extern "C" __global__ void moe_combine_fwd_kernel(const float* y, const float* wts, const float* shared, float* out, int T, int H, int K, int hasShared) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const int t = (int)(i / H), h = (int)(i % H);
    float acc = hasShared ? shared[i] : 0.f;
    for (int k = 0; k < K; k++) acc += wts[t * K + k] * y[((size_t)t * K + k) * H + h];
    out[i] = acc;
}

// Down-projection backward: da = (w * dOut) . Wd (Wd is [H, I]), then dhg = da * hu * silu'(hg), dhu = da * silu(hg).
// dOut: [T, H] f32 read; wts: [P] f32 read; WD: Q4_1 stack [NE, H, I] read; hg, hu: [P, I] f32 read (forward); counts, pairs, tiles, nTiles: routing tables; dhg, dhu: [P, I] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(I / 64), maxTiles), 256 threads per block; blockIdx.y = tile.
extern "C" __global__ void moe_down_bwd_kernel(const float* dOut, const float* wts, const unsigned char* WD, const float* hg, const float* hu,
                                                  const int* counts, const int* pairs, const int* tiles, const int* nTiles, float* dhg, float* dhu,
                                                  int T, int topK, int H, int I, unsigned long long matBytes) {
    __shared__ unsigned short sx[MGT_MOE_BM * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ unsigned short sw[MGT_MOE_BN * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0)) return;
    const int k0 = (int)blockIdx.x * MGT_MOE_BN; // output columns (of I)
    const size_t rowBytes = (size_t)(I / 32) * 20;
    const unsigned char* wd = WD + (size_t)e * matBytes;
    MgtMoeAcc acc, none;
    mgt_moe_zero(acc);
    mgt_moe_zero(none);
    for (int nr0 = 0; nr0 < H; nr0 += 32) {
        mgt_moe_stageA<2>(sx, dOut, wts, sPair, topK, H, nr0);
        mgt_moe_stageW_tr(sw, wd, I, rowBytes, nr0, k0);
        __syncthreads();
        mgt_moe_mma(acc, sx, sw);
        __syncthreads();
    }
    mgt_moe_visit(acc, none, [&](int r, int c, float da, float) {
        const int p = sPair[r];
        const int k = k0 + c;
        if (p < 0 || k >= I) return;
        const size_t o = (size_t)p * I + k;
        const float g = hg[o], u = hu[o];
        const float s = 1.0f / (1.0f + expf(-g));
        dhg[o] = da * u * (s * (1.0f + g * (1.0f - s)));
        dhu[o] = da * g * s;
    });
}

// Gate/up backward w.r.t. the input: dxp[p] = dhg . Wg + dhu . Wu (Wg, Wu are [I, H]).
// dhg, dhu: [P, I] f32 read; WG, WU: Q4_1 stacks [NE, I, H] read; counts, pairs, tiles, nTiles: routing tables; dxp: [P, H] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(H / 64), maxTiles), 256 threads per block; blockIdx.y = tile.
extern "C" __global__ void moe_gate_up_bwd_kernel(const float* dhg, const float* dhu, const unsigned char* WG, const unsigned char* WU, const int* counts,
                                                    const int* pairs, const int* tiles, const int* nTiles, float* dxp,
                                                    int T, int topK, int H, int I, unsigned long long matBytes) {
    __shared__ unsigned short sx[MGT_MOE_BM * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ unsigned short sw[MGT_MOE_BN * MGT_MOE_ST] __attribute__((aligned(16)));
    __shared__ int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0)) return;
    const int k0 = (int)blockIdx.x * MGT_MOE_BN; // output columns (of H)
    const size_t rowBytes = (size_t)(H / 32) * 20;
    MgtMoeAcc acc, none;
    mgt_moe_zero(acc);
    mgt_moe_zero(none);
    for (int phase = 0; phase < 2; phase++) {
        const unsigned char* w = (phase == 0 ? WG : WU) + (size_t)e * matBytes;
        const float* A = phase == 0 ? dhg : dhu;
        for (int nr0 = 0; nr0 < I; nr0 += 32) {
            mgt_moe_stageA<1>(sx, A, nullptr, sPair, topK, I, nr0);
            mgt_moe_stageW_tr(sw, w, H, rowBytes, nr0, k0);
            __syncthreads();
            mgt_moe_mma(acc, sx, sw);
            __syncthreads();
        }
    }
    mgt_moe_visit(acc, none, [&](int r, int c, float v, float) {
        const int p = sPair[r];
        const int k = k0 + c;
        if (p >= 0 && k < H) dxp[(size_t)p * H + k] = v;
    });
}

// Gradient w.r.t. each combination weight: dw[p] = dot(dOut[t], y[p]).
// dOut: [T, H] f32 read; y: [P, H] f32 read; dw: [P] f32 write; H: hidden size; K: experts per token.
// Launch: P blocks (blockIdx.x = pair), 256 threads per block.
extern "C" __global__ void moe_dw_kernel(const float* dOut, const float* y, float* dw, int H, int K) {
    __shared__ float sRed[256];
    const int p = (int)blockIdx.x;
    const float* a = dOut + (size_t)(p / K) * H;
    const float* b = y + (size_t)p * H;
    float acc = 0.f;
    for (int h = (int)threadIdx.x; h < H; h += (int)blockDim.x) acc += a[h] * b[h];
    sRed[threadIdx.x] = acc;
    __syncthreads();
    for (int s = (int)blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sRed[threadIdx.x] += sRed[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) dw[p] = sRed[0];
}

// Sums the per-pair input gradients per token: dx[t] (+)= sum_k dxp[t*K + k].
// dxp: [P, H] f32 read; dx: [T, H] f32 write or accumulate; T: tokens; H: hidden size; K: experts per token; accumulate: nonzero adds into dx.
// Launch: 1D over T * H, ceil(T * H / 256) blocks, 256 threads per block.
extern "C" __global__ void moe_dxsum_kernel(const float* dxp, float* dx, int T, int H, int K, int accumulate) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const int t = (int)(i / H), h = (int)(i % H);
    float acc = accumulate ? dx[i] : 0.f;
    for (int k = 0; k < K; k++) acc += dxp[((size_t)t * K + k) * H + h];
    dx[i] = acc;
}

// Router logit gradient of the sigmoid gate: dlogit is zero except at the K selected experts of each token.
// logits: [T, NE] f32 read; ids: [P] i32 read; dw: [P] f32 read (gradient w.r.t. the combination weights); dlogit: [T, NE] f32 write; T: tokens; NE: experts; K: experts per token (<= 16); renorm: as moe_topk_kernel; scale: as moe_topk_kernel.
// Launch: T blocks (blockIdx.x = token), 64 threads per block; thread 0 does the per-token math.
extern "C" __global__ void moe_dlogit_kernel(const float* logits, const int* ids, const float* dw, float* dlogit, int T, int NE, int K, int renorm, float scale) {
    const int t = (int)blockIdx.x;
    for (int e = (int)threadIdx.x; e < NE; e += (int)blockDim.x) dlogit[(size_t)t * NE + e] = 0.f;
    __syncthreads();
    if (threadIdx.x != 0) return;
    float s[16], ds[16];
    float z = 0.f, cross = 0.f;
    for (int j = 0; j < K; j++) {
        s[j] = 1.0f / (1.0f + expf(-logits[(size_t)t * NE + ids[t * K + j]]));
        z += s[j];
    }
    for (int j = 0; j < K; j++) cross += dw[t * K + j] * s[j];
    for (int j = 0; j < K; j++) ds[j] = renorm ? scale * (dw[t * K + j] / z - cross / (z * z)) : scale * dw[t * K + j];
    for (int j = 0; j < K; j++) dlogit[(size_t)t * NE + ids[t * K + j]] = ds[j] * s[j] * (1.0f - s[j]);
}

#endif // TRAINING_MOE_HIP
