#include <metal_stdlib>
using namespace metal;

#define MGT_MOE_BM 128
#define MGT_MOE_BN 64
#define MGT_MOE_ST 40

typedef device const uchar* CU8;

// Router top-K: one thread per token takes the K largest raw logits (lowest index wins ties), applies sigmoid, optionally renormalises, and multiplies by scale.
// logits: [T, NE] f32 read; ids: [T*K] i32 write (expert per pair); wts: [T*K] f32 write (weight per pair); T: tokens; NE: experts; K: experts per token (<= 16); renorm: nonzero to renormalise the K scores; scale: weight multiplier.
// Launch: ceil(T / 128) threadgroups, 128 threads per threadgroup.
// File is a port of training_moe.hip (128-row tiles of one expert, Q4_1 stacks dequantised in the tile loader, bf16 operands, fp32 accumulation); UNVERIFIED on Apple hardware.
kernel void moe_topk_kernel(CF logits [[buffer(0)]], device int* ids [[buffer(1)]], DF wts [[buffer(2)]], KI T [[buffer(3)]], KI NE [[buffer(4)]],
                               KI K [[buffer(5)]], KI renorm [[buffer(6)]], KF scale [[buffer(7)]], MGT_IDS) {
    const int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;
    int selE[16];
    float selV[16];
    float total = 0.0f;
    for (int j = 0; j < K; j++) {
        float best = -INFINITY;
        int be = -1;
        for (int e = 0; e < NE; e++) {
            bool taken = false;
            for (int i = 0; i < j; i++) taken = taken || (selE[i] == e);
            if (taken) continue;
            const float v = logits[(ulong)t * NE + e];
            if (be < 0 || v > best) { best = v; be = e; }
        }
        selE[j] = be;
        selV[j] = 1.0f / (1.0f + precise::exp(-best));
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
// Launch: NE threadgroups (blockIdx.x = expert), 256 threads per threadgroup (sScan is sized 256).
kernel void moe_bucket_kernel(device const int* ids [[buffer(0)]], device int* counts [[buffer(1)]], device int* pairs [[buffer(2)]], KI T [[buffer(3)]],
                                 KI P [[buffer(4)]], MGT_IDS) {
    threadgroup int sScan[256];
    threadgroup int sBase;
    const int e = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (tid == 0) sBase = 0;
    MGT_BARRIER();
    for (int chunk = 0; chunk < P; chunk += 256) {
        const int p = chunk + tid;
        const int flag = (p < P && ids[p] == e) ? 1 : 0;
        sScan[tid] = flag;
        MGT_BARRIER();
        for (int off = 1; off < 256; off <<= 1) {
            const int v = tid >= off ? sScan[tid - off] : 0;
            MGT_BARRIER();
            sScan[tid] += v;
            MGT_BARRIER();
        }
        if (flag) pairs[(ulong)e * T + sBase + sScan[tid] - 1] = p;
        const int tot = sScan[255];
        MGT_BARRIER();
        if (tid == 0) sBase += tot;
        MGT_BARRIER();
    }
    if (tid == 0) counts[e] = sBase;
}

// Tile list for all experts: (expert, first row) of every 128-row tile, plus its length.
// counts: [NE] i32 read; tiles: [2 * maxTiles] i32 write ((expert, first row) pairs); nTiles: [1] i32 write; NE: experts (<= 512).
// Launch: 1 threadgroup, 256 threads.
kernel void moe_tiles_kernel(device const int* counts [[buffer(0)]], device int* tiles [[buffer(1)]], device int* nTiles [[buffer(2)]], KI NE [[buffer(3)]],
                                MGT_IDS) {
    threadgroup int sOff[513];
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
    MGT_BARRIER();
    for (int e = tid; e < NE; e += (int)blockDim.x) {
        const int n = sOff[e + 1] - sOff[e];
        for (int j = 0; j < n; j++) {
            tiles[2 * (sOff[e] + j)] = e;
            tiles[2 * (sOff[e] + j) + 1] = j * MGT_MOE_BM;
        }
    }
}

// acc += sx[128 x 32] . sw[64 x 32]^T for the rows this thread owns: thread (ty = tid / 8, tx = tid % 8) owns rows ty*4..+3 x columns tx*8..+7.
// acc: [4][8] f32 accumulator; sx: [128, ST] bf16 threadgroup activations tile; sw: [64, ST] bf16 threadgroup weights tile; tid: thread in threadgroup.
// Threadgroup helper (all 256 threads call it), no launch geometry of its own.
inline void mgt_moe_mma(thread float (&acc)[4][8], threadgroup const ushort* sx, threadgroup const ushort* sw, uint tid) {
    const int ty = (int)(tid >> 3), tx = (int)(tid & 7);
    for (int k = 0; k < 32; k++) {
        float av[4], bv[8];
        for (int i = 0; i < 4; i++) av[i] = mgt_bf16_to_float(sx[(ty * 4 + i) * MGT_MOE_ST + k]);
        for (int j = 0; j < 8; j++) bv[j] = mgt_bf16_to_float(sw[(tx * 8 + j) * MGT_MOE_ST + k]);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 8; j++) acc[i][j] += av[i] * bv[j];
    }
}

// Stages a 128 x 32 tile of an f32 matrix into sx as bf16. mode 0: row = p / topK (token rows); 1: row = p (pair rows); 2: token row scaled by wts[p]. Rows with sPair < 0 are zero.
// mode: row selection; sx: [128, ST] bf16 threadgroup write; A: f32 matrix read; wts: [P] f32 read (mode 2 only); sPair: [128] pair ids of the tile (-1 = none); topK: experts per token; lda: row stride of A; k0: first column; tid: thread in threadgroup.
// Threadgroup helper (all 256 threads call it), no launch geometry of its own.
inline void mgt_moe_stageA(int mode, threadgroup ushort* sx, CF A, CF wts, threadgroup const int* sPair, int topK, int lda, int k0, uint tid) {
    for (int it = 0; it < 4; it++) {
        const int idx = (int)tid + it * 256;
        const int ml = idx >> 3, kq = (idx & 7) * 4;
        const int p = sPair[ml];
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (p >= 0) {
            const ulong row = (mode == 1) ? (ulong)p : (ulong)(p / topK);
            for (int i = 0; i < 4; i++) f[i] = A[row * lda + k0 + kq + i];
            if (mode == 2) for (int i = 0; i < 4; i++) f[i] *= wts[p];
        }
        for (int i = 0; i < 4; i++) sx[ml * MGT_MOE_ST + kq + i] = mgt_bf16(f[i]);
    }
}

// Dequantises element e of a Q4_1 block: nibble * d + m (d, m are the block's f16 scale and min).
// blk: 20-byte Q4_1 block read; e: element 0..31 (low nibbles hold 0..15, high nibbles 16..31).
// Per-thread helper, no launch geometry.
inline float mgt_moe_dec1(CU8 blk, int e) {
    const uint dm = (uint)blk[0] | ((uint)blk[1] << 8) | ((uint)blk[2] << 16) | ((uint)blk[3] << 24);
    const float d = float(as_type<half>((ushort)(dm & 0xFFFFu)));
    const float m = float(as_type<half>((ushort)(dm >> 16)));
    const uint byte = blk[4 + (e & 15)];
    const uint nib = e >= 16 ? (byte >> 4) : (byte & 0xFu);
    return (float)nib * d + m;
}

// Weight tile for products x . W^T (reduction along the weight row): rows n0..n0+63 of the matrix, Q4_1 block kblk, into sw[n][k]; rows >= N are zero.
// sw: [64, ST] bf16 threadgroup write; W: Q4_1 matrix [N, K] read; N: weight rows; rowBytes: bytes per weight row; n0: first row; kblk: block index along K; tid: thread in threadgroup.
// Threadgroup helper (all 256 threads call it), no launch geometry of its own.
inline void mgt_moe_stageW_nat(threadgroup ushort* sw, CU8 W, int N, ulong rowBytes, int n0, int kblk, uint tid) {
    const int r = (int)(tid >> 2), q = (int)(tid & 3);
    for (int i = 0; i < 8; i++) {
        float v = 0.0f;
        if (n0 + r < N) v = mgt_moe_dec1(W + (ulong)(n0 + r) * rowBytes + (ulong)kblk * 20, q * 8 + i);
        sw[r * MGT_MOE_ST + q * 8 + i] = mgt_bf16(v);
    }
}

// Weight tile for products dy . W (reduction along the weight column): weight rows nr0..nr0+31, columns k0..k0+63, into sw[k][nr]; columns >= inDim are zero.
// sw: [64, ST] bf16 threadgroup write; W: Q4_1 matrix [rows, inDim] read; inDim: weight columns; rowBytes: bytes per weight row; nr0: first weight row; k0: first column; tid: thread in threadgroup.
// Threadgroup helper (all 256 threads call it), no launch geometry of its own.
inline void mgt_moe_stageW_tr(threadgroup ushort* sw, CU8 W, int inDim, ulong rowBytes, int nr0, int k0, uint tid) {
    const int nr = (int)(tid >> 3), q8 = (int)(tid & 7);
    const int b = q8 >> 2, part = q8 & 3;
    for (int i = 0; i < 8; i++) {
        float v = 0.0f;
        if (k0 + b * 32 < inDim) v = mgt_moe_dec1(W + (ulong)(nr0 + nr) * rowBytes + (ulong)((k0 >> 5) + b) * 20, part * 8 + i);
        sw[(b * 32 + part * 8 + i) * MGT_MOE_ST + nr] = mgt_bf16(v);
    }
}

// Resolves this threadgroup's tile (blockIdx.y) to its expert and first row and loads the 128 pair ids of the tile into sPair (-1 past the expert's count). Returns false when the tile index is beyond *nTiles.
// counts: [NE] i32 read; pairs: [NE, T] i32 read; tiles: [2 * maxTiles] i32 read; nTiles: [1] i32 read; T: tokens; sPair: [128] i32 threadgroup write; e, m0: outputs, expert and first row of the tile; blockIdx: threadgroup position; tid: thread in threadgroup.
// Threadgroup helper (all 256 threads call it), no launch geometry of its own.
inline bool mgt_moe_begin(device const int* counts, device const int* pairs, device const int* tiles, device const int* nTiles, int T,
                          threadgroup int* sPair, thread int& e, thread int& m0, uint3 blockIdx, uint tid) {
    const int ti = (int)blockIdx.y;
    if (ti >= *nTiles) return false;
    e = tiles[2 * ti];
    m0 = tiles[2 * ti + 1];
    const int cnt = counts[e];
    for (int i = (int)tid; i < MGT_MOE_BM; i += 256) sPair[i] = (m0 + i < cnt) ? pairs[(ulong)e * T + m0 + i] : -1;
    MGT_BARRIER();
    return true;
}

#define MGT_MOE_ZERO(a) for (int i_ = 0; i_ < 4; i_++) for (int j_ = 0; j_ < 8; j_++) a[i_][j_] = 0.0f

// Gate/up projection of all experts: hg = x Wg^T, hu = x Wu^T, act = silu(hg) * hu per pair.
// X: [T, H] f32 read; WG, WU: Q4_1 stacks [NE, I, H] read; counts, pairs, tiles, nTiles: routing tables; hg, hu, act: [P, I] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(I / 64), maxTiles), 256 threads per threadgroup; blockIdx.y = tile.
kernel void moe_gate_up_fwd_kernel(CF X [[buffer(0)]], CU8 WG [[buffer(1)]], CU8 WU [[buffer(2)]], device const int* counts [[buffer(3)]],
                                     device const int* pairs [[buffer(4)]], device const int* tiles [[buffer(5)]], device const int* nTiles [[buffer(6)]],
                                     DF hg [[buffer(7)]], DF hu [[buffer(8)]], DF act [[buffer(9)]], KI T [[buffer(10)]], KI topK [[buffer(11)]],
                                     KI H [[buffer(12)]], KI I [[buffer(13)]], constant ulong& matBytes [[buffer(14)]], MGT_IDS) {
    threadgroup ushort sx[MGT_MOE_BM * MGT_MOE_ST];
    threadgroup ushort swg[MGT_MOE_BN * MGT_MOE_ST];
    threadgroup ushort swu[MGT_MOE_BN * MGT_MOE_ST];
    threadgroup int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0, blockIdx, threadIdx.x)) return;
    const int n0 = (int)blockIdx.x * MGT_MOE_BN;
    const ulong rowBytes = (ulong)(H / 32) * 20;
    CU8 wg = WG + (ulong)e * matBytes;
    CU8 wu = WU + (ulong)e * matBytes;
    float ag[4][8], au[4][8];
    MGT_MOE_ZERO(ag);
    MGT_MOE_ZERO(au);
    for (int k0 = 0; k0 < H; k0 += 32) {
        mgt_moe_stageA(0, sx, X, X, sPair, topK, H, k0, threadIdx.x);
        mgt_moe_stageW_nat(swg, wg, I, rowBytes, n0, k0 >> 5, threadIdx.x);
        mgt_moe_stageW_nat(swu, wu, I, rowBytes, n0, k0 >> 5, threadIdx.x);
        MGT_BARRIER();
        mgt_moe_mma(ag, sx, swg, threadIdx.x);
        mgt_moe_mma(au, sx, swu, threadIdx.x);
        MGT_BARRIER();
    }
    const int ty = (int)(threadIdx.x >> 3), tx = (int)(threadIdx.x & 7);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++) {
            const int p = sPair[ty * 4 + i], n = n0 + tx * 8 + j;
            if (p < 0 || n >= I) continue;
            const float g = ag[i][j], u = au[i][j];
            const ulong o = (ulong)p * I + n;
            hg[o] = g;
            hu[o] = u;
            act[o] = g / (1.0f + precise::exp(-g)) * u;
        }
}

// Down projection of all experts: y[p] = act[p] . Wd^T (Wd is [H, I]).
// A: [P, I] f32 read (act); WD: Q4_1 stack [NE, H, I] read; counts, pairs, tiles, nTiles: routing tables; y: [P, H] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(H / 64), maxTiles), 256 threads per threadgroup; blockIdx.y = tile.
kernel void moe_down_fwd_kernel(CF A [[buffer(0)]], CU8 WD [[buffer(1)]], device const int* counts [[buffer(2)]], device const int* pairs [[buffer(3)]],
                                   device const int* tiles [[buffer(4)]], device const int* nTiles [[buffer(5)]], DF y [[buffer(6)]], KI T [[buffer(7)]],
                                   KI topK [[buffer(8)]], KI H [[buffer(9)]], KI I [[buffer(10)]], constant ulong& matBytes [[buffer(11)]], MGT_IDS) {
    threadgroup ushort sx[MGT_MOE_BM * MGT_MOE_ST];
    threadgroup ushort sw[MGT_MOE_BN * MGT_MOE_ST];
    threadgroup int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0, blockIdx, threadIdx.x)) return;
    const int n0 = (int)blockIdx.x * MGT_MOE_BN;
    const ulong rowBytes = (ulong)(I / 32) * 20;
    CU8 wd = WD + (ulong)e * matBytes;
    float acc[4][8];
    MGT_MOE_ZERO(acc);
    for (int k0 = 0; k0 < I; k0 += 32) {
        mgt_moe_stageA(1, sx, A, A, sPair, topK, I, k0, threadIdx.x);
        mgt_moe_stageW_nat(sw, wd, H, rowBytes, n0, k0 >> 5, threadIdx.x);
        MGT_BARRIER();
        mgt_moe_mma(acc, sx, sw, threadIdx.x);
        MGT_BARRIER();
    }
    const int ty = (int)(threadIdx.x >> 3), tx = (int)(threadIdx.x & 7);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++) {
            const int p = sPair[ty * 4 + i], n = n0 + tx * 8 + j;
            if (p >= 0 && n < H) y[(ulong)p * H + n] = acc[i][j];
        }
}

// Combines expert outputs: out[t] = (shared ? shared[t] : 0) + sum_k wts[t*K + k] * y[t*K + k].
// y: [P, H] f32 read; wts: [P] f32 read; shared: [T, H] f32 read (used when hasShared); out: [T, H] f32 write; T: tokens; H: hidden size; K: experts per token; hasShared: nonzero if shared is valid.
// Launch: 1D over T * H, ceil(T * H / 256) threadgroups, 256 threads per threadgroup.
kernel void moe_combine_fwd_kernel(CF y [[buffer(0)]], CF wts [[buffer(1)]], CF shared [[buffer(2)]], DF out [[buffer(3)]], KI T [[buffer(4)]], KI H [[buffer(5)]],
                                  KI K [[buffer(6)]], KI hasShared [[buffer(7)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)T * H) {
        const int t = (int)(i / H), h = (int)(i % H);
        float acc = hasShared ? shared[i] : 0.0f;
        for (int k = 0; k < K; k++) acc += wts[t * K + k] * y[((ulong)t * K + k) * H + h];
        out[i] = acc;
    }
}

// Down-projection backward: da = (w * dOut) . Wd (Wd is [H, I]), then dhg = da * hu * silu'(hg), dhu = da * silu(hg).
// dOut: [T, H] f32 read; wts: [P] f32 read; WD: Q4_1 stack [NE, H, I] read; hg, hu: [P, I] f32 read (forward); counts, pairs, tiles, nTiles: routing tables; dhg, dhu: [P, I] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(I / 64), maxTiles), 256 threads per threadgroup; blockIdx.y = tile.
kernel void moe_down_bwd_kernel(CF dOut [[buffer(0)]], CF wts [[buffer(1)]], CU8 WD [[buffer(2)]], CF hg [[buffer(3)]], CF hu [[buffer(4)]],
                                   device const int* counts [[buffer(5)]], device const int* pairs [[buffer(6)]], device const int* tiles [[buffer(7)]],
                                   device const int* nTiles [[buffer(8)]], DF dhg [[buffer(9)]], DF dhu [[buffer(10)]], KI T [[buffer(11)]], KI topK [[buffer(12)]],
                                   KI H [[buffer(13)]], KI I [[buffer(14)]], constant ulong& matBytes [[buffer(15)]], MGT_IDS) {
    threadgroup ushort sx[MGT_MOE_BM * MGT_MOE_ST];
    threadgroup ushort sw[MGT_MOE_BN * MGT_MOE_ST];
    threadgroup int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0, blockIdx, threadIdx.x)) return;
    const int k0 = (int)blockIdx.x * MGT_MOE_BN;
    const ulong rowBytes = (ulong)(I / 32) * 20;
    CU8 wd = WD + (ulong)e * matBytes;
    float acc[4][8];
    MGT_MOE_ZERO(acc);
    for (int nr0 = 0; nr0 < H; nr0 += 32) {
        mgt_moe_stageA(2, sx, dOut, wts, sPair, topK, H, nr0, threadIdx.x);
        mgt_moe_stageW_tr(sw, wd, I, rowBytes, nr0, k0, threadIdx.x);
        MGT_BARRIER();
        mgt_moe_mma(acc, sx, sw, threadIdx.x);
        MGT_BARRIER();
    }
    const int ty = (int)(threadIdx.x >> 3), tx = (int)(threadIdx.x & 7);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++) {
            const int p = sPair[ty * 4 + i], k = k0 + tx * 8 + j;
            if (p < 0 || k >= I) continue;
            const ulong o = (ulong)p * I + k;
            const float g = hg[o], u = hu[o], da = acc[i][j];
            const float s = 1.0f / (1.0f + precise::exp(-g));
            dhg[o] = da * u * (s * (1.0f + g * (1.0f - s)));
            dhu[o] = da * g * s;
        }
}

// Gate/up backward w.r.t. the input: dxp[p] = dhg . Wg + dhu . Wu (Wg, Wu are [I, H]).
// dhg, dhu: [P, I] f32 read; WG, WU: Q4_1 stacks [NE, I, H] read; counts, pairs, tiles, nTiles: routing tables; dxp: [P, H] f32 write; T: tokens; topK: experts per token; H: hidden size; I: expert intermediate size; matBytes: bytes per expert matrix.
// Launch: grid (ceil(H / 64), maxTiles), 256 threads per threadgroup; blockIdx.y = tile.
kernel void moe_gate_up_bwd_kernel(CF dhg [[buffer(0)]], CF dhu [[buffer(1)]], CU8 WG [[buffer(2)]], CU8 WU [[buffer(3)]],
                                     device const int* counts [[buffer(4)]], device const int* pairs [[buffer(5)]], device const int* tiles [[buffer(6)]],
                                     device const int* nTiles [[buffer(7)]], DF dxp [[buffer(8)]], KI T [[buffer(9)]], KI topK [[buffer(10)]], KI H [[buffer(11)]],
                                     KI I [[buffer(12)]], constant ulong& matBytes [[buffer(13)]], MGT_IDS) {
    threadgroup ushort sx[MGT_MOE_BM * MGT_MOE_ST];
    threadgroup ushort sw[MGT_MOE_BN * MGT_MOE_ST];
    threadgroup int sPair[MGT_MOE_BM];
    int e, m0;
    if (!mgt_moe_begin(counts, pairs, tiles, nTiles, T, sPair, e, m0, blockIdx, threadIdx.x)) return;
    const int k0 = (int)blockIdx.x * MGT_MOE_BN;
    const ulong rowBytes = (ulong)(H / 32) * 20;
    float acc[4][8];
    MGT_MOE_ZERO(acc);
    for (int phase = 0; phase < 2; phase++) {
        CU8 w = (phase == 0 ? WG : WU) + (ulong)e * matBytes;
        CF A = phase == 0 ? dhg : dhu;
        for (int nr0 = 0; nr0 < I; nr0 += 32) {
            mgt_moe_stageA(1, sx, A, A, sPair, topK, I, nr0, threadIdx.x);
            mgt_moe_stageW_tr(sw, w, H, rowBytes, nr0, k0, threadIdx.x);
            MGT_BARRIER();
            mgt_moe_mma(acc, sx, sw, threadIdx.x);
            MGT_BARRIER();
        }
    }
    const int ty = (int)(threadIdx.x >> 3), tx = (int)(threadIdx.x & 7);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++) {
            const int p = sPair[ty * 4 + i], k = k0 + tx * 8 + j;
            if (p >= 0 && k < H) dxp[(ulong)p * H + k] = acc[i][j];
        }
}

// Gradient w.r.t. each combination weight: dw[p] = dot(dOut[t], y[p]).
// dOut: [T, H] f32 read; y: [P, H] f32 read; dw: [P] f32 write; H: hidden size; K: experts per token.
// Launch: P threadgroups (blockIdx.x = pair), 256 threads per threadgroup.
kernel void moe_dw_kernel(CF dOut [[buffer(0)]], CF y [[buffer(1)]], DF dw [[buffer(2)]], KI H [[buffer(3)]], KI K [[buffer(4)]], MGT_IDS) {
    threadgroup float part[256];
    const int p = (int)blockIdx.x;
    float acc = 0.0f;
    for (int h = (int)threadIdx.x; h < H; h += (int)blockDim.x) acc += dOut[(ulong)(p / K) * H + h] * y[(ulong)p * H + h];
    part[threadIdx.x] = acc;
    MGT_BARRIER();
    for (int s = (int)blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) part[threadIdx.x] += part[threadIdx.x + s];
        MGT_BARRIER();
    }
    if (threadIdx.x == 0) dw[p] = part[0];
}

// Sums the per-pair input gradients per token: dx[t] (+)= sum_k dxp[t*K + k].
// dxp: [P, H] f32 read; dx: [T, H] f32 write or accumulate; T: tokens; H: hidden size; K: experts per token; accumulate: nonzero adds into dx.
// Launch: 1D over T * H, ceil(T * H / 256) threadgroups, 256 threads per threadgroup.
kernel void moe_dxsum_kernel(CF dxp [[buffer(0)]], DF dx [[buffer(1)]], KI T [[buffer(2)]], KI H [[buffer(3)]], KI K [[buffer(4)]], KI accumulate [[buffer(5)]],
                                MGT_IDS) {
    MGT_GRID_STRIDE(i, (ulong)T * H) {
        const int t = (int)(i / H), h = (int)(i % H);
        float acc = accumulate ? dx[i] : 0.0f;
        for (int k = 0; k < K; k++) acc += dxp[((ulong)t * K + k) * H + h];
        dx[i] = acc;
    }
}

// Router logit gradient of the sigmoid gate: dlogit is zero except at the K selected experts of each token.
// logits: [T, NE] f32 read; ids: [P] i32 read; dw: [P] f32 read (gradient w.r.t. the combination weights); dlogit: [T, NE] f32 write; T: tokens; NE: experts; K: experts per token (<= 16); renorm: as moe_topk_kernel; scale: as moe_topk_kernel.
// Launch: T threadgroups (blockIdx.x = token), 64 threads per threadgroup; thread 0 does the per-token math.
kernel void moe_dlogit_kernel(CF logits [[buffer(0)]], device const int* ids [[buffer(1)]], CF dw [[buffer(2)]], DF dlogit [[buffer(3)]], KI T [[buffer(4)]],
                                 KI NE [[buffer(5)]], KI K [[buffer(6)]], KI renorm [[buffer(7)]], KF scale [[buffer(8)]], MGT_IDS) {
    const int t = (int)blockIdx.x;
    for (int e = (int)threadIdx.x; e < NE; e += (int)blockDim.x) dlogit[(ulong)t * NE + e] = 0.0f;
    MGT_BARRIER();
    if (threadIdx.x != 0) return;
    float s[16], ds[16];
    float z = 0.0f, cross = 0.0f;
    for (int j = 0; j < K; j++) {
        s[j] = 1.0f / (1.0f + precise::exp(-logits[(ulong)t * NE + ids[t * K + j]]));
        z += s[j];
    }
    for (int j = 0; j < K; j++) cross += dw[t * K + j] * s[j];
    for (int j = 0; j < K; j++) ds[j] = renorm ? scale * (dw[t * K + j] / z - cross / (z * z)) : scale * dw[t * K + j];
    for (int j = 0; j < K; j++) dlogit[(ulong)t * NE + ids[t * K + j]] = ds[j] * s[j] * (1.0f - s[j]);
}
