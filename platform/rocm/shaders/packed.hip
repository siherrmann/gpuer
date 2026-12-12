#ifndef PACKED_HIP
#define PACKED_HIP

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>

typedef _Float16 mg_packed_half;
#define MG_PACKED_H2F(x) ((float)(x))
#define MG_PACKED_F2H(x) ((mg_packed_half)(x))
#define MG_PACKED_SUB 32  /* sub-group width of every wave kernel (independent of the hardware wave size) */
#define MG_PACKED_SHFL_XOR(v, o) __shfl_xor((v), (o), MG_PACKED_SUB)

// Sum of v across a fixed 32-lane sub-group; every lane receives the total (independent of the hardware wave size).
// v: per-lane partial value.
// Sub-group helper, no launch geometry.
__device__ __forceinline__ float mg_packed_wave_sum(float v) {
    for (int o = MG_PACKED_SUB / 2; o > 0; o >>= 1) v += MG_PACKED_SHFL_XOR(v, o);
    return v;
}
// Maximum of v across a fixed 32-lane sub-group; every lane receives the result.
// v: per-lane value.
// Sub-group helper, no launch geometry.
__device__ __forceinline__ float mg_packed_wave_max(float v) {
    for (int o = MG_PACKED_SUB / 2; o > 0; o >>= 1) v = fmaxf(v, MG_PACKED_SHFL_XOR(v, o));
    return v;
}
// DeBERTa log-bucketed relative position, the same bucket function as the shared disentangled_attention_kernel.
// relPos: key - query distance; bucketSize: number of buckets; maxPosition: largest distance mapped.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_packed_rel_bucket(int relPos, int bucketSize, int maxPosition) {
    int mid = bucketSize / 2;
    int absPos = (relPos < 0) ? -relPos : relPos;
    if (relPos < mid && relPos > -mid) absPos = mid - 1;
    if (absPos <= mid) return relPos;
    int sign = (relPos < 0) ? -1 : 1;
    float x = logf((float)absPos / (float)mid) / logf((float)(maxPosition - 1) / (float)mid) * (float)(mid - 1);
    int logPos = (int)ceilf(x) + mid;
    return logPos * sign;
}

// GLiNER span representation, first out_project layer factored over the concat: out[s,c] = relu(A[w,c] + Bm[e,c] + b1[c]) with s = w*MW + width and e = w + width if that word is in the same sequence (e < wordEnd[w]) else w.
// A, Bm: [words, mid] f32 read (per-word GEMM halves); b1: [mid] f32 read; out: [words*MW, mid] f32 write; wordEnd: [words] i32 read (end of the word's sequence); MW: max span width; mid: hidden width.
// Launch: words*MW blocks (one per span); threads stride over mid.
extern "C" __global__ void packed_span_hidden_kernel(
    const float* A, const float* Bm, const float* b1, float* out, const int* wordEnd, int MW, int mid)
{
    const int s = blockIdx.x;
    const int w = s / MW, width = s % MW;
    int e = w + width;
    if (e >= wordEnd[w]) e = w;
    const float* a = A + (size_t)w * mid;
    const float* b = Bm + (size_t)e * mid;
    float* o = out + (size_t)s * mid;
    for (int c = threadIdx.x; c < mid; c += blockDim.x) o[c] = fmaxf(a[c] + b[c] + b1[c], 0.f);
}
// Dot product of two rows of hd floats. With vec (hd a multiple of 4, both rows 16-byte aligned) it reads float4s, four
// independent partial sums; otherwise one float at a time, so any head dim works.
// Per-thread helper of the packed attention kernels, no launch geometry.
__device__ __forceinline__ float mg_packed_dot(const float* a, const float* b, int hd, bool vec) {
    if (vec) {
        const float4* a4 = (const float4*)a;
        const float4* b4 = (const float4*)b;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int d = 0; d < hd / 4; d++) {
            const float4 x = a4[d], y = b4[d];
            acc.x = fmaf(x.x, y.x, acc.x);
            acc.y = fmaf(x.y, y.y, acc.y);
            acc.z = fmaf(x.z, y.z, acc.z);
            acc.w = fmaf(x.w, y.w, acc.w);
        }
        return (acc.x + acc.y) + (acc.z + acc.w);
    }
    float acc = 0.f;
    for (int d = 0; d < hd; d++) acc += a[d] * b[d];
    return acc;
}

// Whether a device pointer is 16-byte aligned (float4 loads from it are allowed).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ bool mg_packed_al16(const float* p) { return (reinterpret_cast<unsigned long long>(p) & 15ull) == 0; }

// Disentangled (DeBERTa) self-attention, wave per query: a block holds four waves = four consecutive query tokens of one head; lane = key for the three dot products (q.k, q.pos_key[b], k.pos_query[b]) over 32-key chunks, softmax by wave shuffles, then lane = output dims for the probability-weighted V sum.
// Q, K, V, O: [T, hidden] f32 (O write); PK, PQ: [2R, hidden] f32 read (positional projections); tokStart, tokLen: [T] i32 read (sequence start and length of each token); T: tokens; hidden, hd: model width and head dim (<= 128); R, buckets, maxRel: relative-position span and bucket parameters; maxLen: longest sequence; scale: softmax scale; useC2P, useP2C: enable the positional terms.
// Launch: (ceil(T/4), heads) blocks of 128 threads; dynamic shared memory (4*hd + 4*maxLen) floats.
extern "C" __global__ void packed_deb_attn_wave_kernel(
    const float* Q, const float* K, const float* V, const float* PK, const float* PQ, float* O,
    const int* tokStart, const int* tokLen, int T,
    int hidden, int hd, int R, int buckets, int maxRel, int maxLen, float scale, int useC2P, int useP2C)
{
    extern __shared__ float sm[];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wave;
    const bool valid = i < T;
    float* sq = sm + wave * hd;
    float* sp = sm + 4 * hd + wave * maxLen;
    const int h = blockIdx.y;
    const size_t hoff = (size_t)h * hd;
    int start = 0, len = 0, li = 0;
    if (valid) {
        start = tokStart[i]; len = tokLen[i]; li = i - start;
        for (int d = lane; d < hd; d += 32) sq[d] = Q[(size_t)i * hidden + hoff + d];
    }
    __syncthreads();
    const float inv = 1.f / scale;
    // float4 rows when every row of K, PK and PQ starts 16-byte aligned (uniform over the dispatch).
    const bool vec = ((hd | hidden) & 3) == 0 && mg_packed_al16(K) && mg_packed_al16(PK) && mg_packed_al16(PQ);
    float mloc = -1e30f;
    for (int j0 = 0; j0 < len; j0 += 32) {
        const int j = j0 + lane;
        if (j < len) {
            const float* kj = K + (size_t)(start + j) * hidden + hoff;
            float s = mg_packed_dot(sq, kj, hd, vec);
            if (useC2P || useP2C) {
                const int b = mg_packed_rel_bucket(li - j, buckets, maxRel);
                const int pos = min(max(b + R, 0), 2 * R - 1);
                if (useC2P) s += mg_packed_dot(sq, PK + (size_t)pos * hidden + hoff, hd, vec);
                if (useP2C) s += mg_packed_dot(kj, PQ + (size_t)pos * hidden + hoff, hd, vec);
            }
            s *= inv;
            sp[j] = s;
            mloc = fmaxf(mloc, s);
        }
    }
    const float m = mg_packed_wave_max(mloc);
    float lloc = 0.f;
    for (int j = lane; j < len; j += 32) { float e = expf(sp[j] - m); sp[j] = e; lloc += e; }
    const float l = mg_packed_wave_sum(lloc);
    __syncthreads();
    if (!valid) return;
    // Round the lane-chunk count up and mask the tail, so a head dim that is not a multiple of 32 (or under 32) is
    // served too; every other loop here bounds itself by hd.
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const float* vb = V + (size_t)start * hidden + hoff + lane;
    const int nu = (hd + 31) / 32;
    int j = 0;
    for (; j + 4 <= len; j += 4) {
        const float p0 = sp[j], p1 = sp[j + 1], p2 = sp[j + 2], p3 = sp[j + 3];
        for (int u = 0; u < nu; u++) {
            if (lane + 32 * u < hd) {
                acc[u] += p0 * vb[(size_t)j * hidden + 32 * u] + p1 * vb[(size_t)(j + 1) * hidden + 32 * u]
                        + p2 * vb[(size_t)(j + 2) * hidden + 32 * u] + p3 * vb[(size_t)(j + 3) * hidden + 32 * u];
            }
        }
    }
    for (; j < len; j++) {
        const float p = sp[j];
        for (int u = 0; u < nu; u++) {
            if (lane + 32 * u < hd) acc[u] += p * vb[(size_t)j * hidden + 32 * u];
        }
    }
    const float il = 1.f / l;
    for (int u = 0; u < nu; u++) {
        if (lane + 32 * u < hd) O[(size_t)i * hidden + hoff + lane + 32 * u] = acc[u] * il;
    }
}


// One LSTM step's recurrent half for NS sequences: pre[s, r] = gx[s, t, r] + sum_k hhT[k, r] * hs[s, k] for the gate rows
// r this thread owns (r = tid, tid + bd, ...), k ascending per sequence. NS is a compile-time count so the per-sequence
// accumulators stay in registers; eight weight loads are issued before their FMAs, and for H % 4 == 0 the hidden
// states come from shared memory as float4 (a quarter of the loads). The same products are added in the same order on
// every path.
// hhT: [H, 4H] f32 read (one direction); g: [totalWords, 4H] f32 read (that direction's input projections); hs: [S, H]
// shared hidden states; pre: [S, 4H] shared write; wordStart, wordLen, s0, nSeq, H, step, dir: as packed_bilstm_kernel;
// tid, bd: thread index and count.
// Per-thread helper of packed_bilstm_kernel, no launch geometry of its own.
template <int NS>
__device__ __forceinline__ void mg_bilstm_rows(const float* hhT, const float* g, const float* hs, float* pre,
    const int* wordStart, const int* wordLen, int s0, int nSeq, int H, int step, int dir, int tid, int bd)
{
    const int H4 = 4 * H;
    const bool vec = (H & 3) == 0;
    for (int r = tid; r < H4; r += bd) {
        float acc[NS];
#pragma unroll
        for (int s = 0; s < NS; s++) acc[s] = 0.f;
        const float* wc = hhT + r;
        int k = 0;
        if (vec) {
            for (; k + 8 <= H; k += 8) {
                float w[8];
#pragma unroll
                for (int u = 0; u < 8; u++) w[u] = wc[(size_t)(k + u) * H4];
#pragma unroll
                for (int s = 0; s < NS; s++) {
                    const float4 h0 = *(const float4*)(hs + s * H + k);
                    const float4 h1 = *(const float4*)(hs + s * H + k + 4);
                    acc[s] += w[0] * h0.x; acc[s] += w[1] * h0.y; acc[s] += w[2] * h0.z; acc[s] += w[3] * h0.w;
                    acc[s] += w[4] * h1.x; acc[s] += w[5] * h1.y; acc[s] += w[6] * h1.z; acc[s] += w[7] * h1.w;
                }
            }
        } else {
            for (; k + 8 <= H; k += 8) {
                float w[8];
#pragma unroll
                for (int u = 0; u < 8; u++) w[u] = wc[(size_t)(k + u) * H4];
#pragma unroll
                for (int s = 0; s < NS; s++) {
#pragma unroll
                    for (int u = 0; u < 8; u++) acc[s] += w[u] * hs[s * H + k + u];
                }
            }
        }
        for (; k < H; k++) {
            const float w = wc[(size_t)k * H4];
#pragma unroll
            for (int s = 0; s < NS; s++) acc[s] += w * hs[s * H + k];
        }
#pragma unroll
        for (int s = 0; s < NS; s++) {
            if (s0 + s < nSeq && step < wordLen[s0 + s]) {
                const int n = wordLen[s0 + s];
                const int t = dir ? (n - 1 - step) : step;
                pre[s * H4 + r] = g[(size_t)(wordStart[s0 + s] + t) * H4 + r] + acc[s];
            }
        }
    }
}

// Bidirectional-LSTM recurrence for S sequences per block; each step reads W_hh^T once and applies it to all S hidden states. Gate order i,f,g,o.
// gx: [2][totalWords, 4H] f32 read (input projections incl. biases, from a GEMM before); hhTAll: [2][H, 4H] f32 read; out: [totalWords, outStride] f32 write (direction d writes columns d*H..); wordStart, wordLen: [nSeq] i32 read; nSeq: sequences; H: hidden size; outStride: output row stride; S: sequences per block (<= 8); gxStride: elements between the two directions of gx.
// Launch: (ceil(nSeq/S), 2 directions) blocks; dynamic shared memory S*6H floats.
extern "C" __global__ void packed_bilstm_kernel(
    const float* gx, const float* hhTAll, float* out, const int* wordStart, const int* wordLen,
    int nSeq, int H, int outStride, int S, int gxStride)
{
    extern __shared__ float sm[];
    float* hs = sm;
    float* cs = sm + S * H;
    float* pre = sm + 2 * S * H;
    const int tid = threadIdx.x, bd = blockDim.x, H4 = 4 * H;
    const int dir = blockIdx.y;
    const float* hhT = hhTAll + (size_t)dir * H * H4;
    const float* g = gx + (size_t)dir * (size_t)gxStride;
    const int s0 = blockIdx.x * S;
    int nmax = 0;
    for (int s = 0; s < S; s++) if (s0 + s < nSeq) nmax = max(nmax, wordLen[s0 + s]);
    for (int u = tid; u < S * H; u += bd) { hs[u] = 0.f; cs[u] = 0.f; }
    __syncthreads();
    for (int step = 0; step < nmax; step++) {
        switch (S) {
            case 1: mg_bilstm_rows<1>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
            case 2: mg_bilstm_rows<2>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
            case 3: mg_bilstm_rows<3>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
            case 4: mg_bilstm_rows<4>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
            case 5: mg_bilstm_rows<5>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
            case 6: mg_bilstm_rows<6>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
            case 7: mg_bilstm_rows<7>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
            default: mg_bilstm_rows<8>(hhT, g, hs, pre, wordStart, wordLen, s0, nSeq, H, step, dir, tid, bd); break;
        }
        __syncthreads();
        for (int idx = tid; idx < S * H; idx += bd) {
            const int s = idx / H, u = idx - s * H;
            if (s0 + s < nSeq && step < wordLen[s0 + s]) {
                const int n = wordLen[s0 + s];
                const int t = dir ? (n - 1 - step) : step;
                const float* p = pre + s * H4;
                const float ig = 1.f / (1.f + expf(-p[u]));
                const float fg = 1.f / (1.f + expf(-p[H + u]));
                const float gg = tanhf(p[2 * H + u]);
                const float og = 1.f / (1.f + expf(-p[3 * H + u]));
                const float cn = fg * cs[idx] + ig * gg;
                const float hn = og * tanhf(cn);
                cs[idx] = cn;
                hs[idx] = hn;
                out[(size_t)(wordStart[s0 + s] + t) * outStride + (size_t)dir * H + u] = hn;
            }
        }
        __syncthreads();
    }
}
// Disentangled self-attention, LDS-tiled: one block = 16 consecutive query tokens of one sequence x one head; K/V chunks of 32 keys and the 47 positional rows a chunk needs are staged once and shared by the 512 pairs, scores of the 16 queries stay in shared memory, softmax per row, then the V pass.
// Q, K, V, O: [T, hidden] f32 (O write); PK, PQ: [2R, hidden] f32 read; tileFirst: [nTiles] i32 read (first query token of each tile); tokStart, tokLen: [T] i32 read; hidden, hd: model width and head dim (multiple of 4, <= 128); R, buckets, maxRel, maxLen, scale, useC2P, useP2C: as packed_deb_attn_wave_kernel.
// Launch: (nTiles, heads) blocks of 256 threads; dynamic shared memory ((16 + 32 + 94) * (hd + 4) + 16 * maxLen + 16) floats.
extern "C" __global__ void packed_deb_attn_tiled_kernel(
    const float* Q, const float* K, const float* V, const float* PK, const float* PQ, float* O,
    const int* tileFirst, const int* tokStart, const int* tokLen,
    int hidden, int hd, int R, int buckets, int maxRel, int maxLen, float scale, int useC2P, int useP2C)
{
    extern __shared__ float sm[];
    const int ST = hd + 4;
    float* sq = sm;                 // [16][ST]
    float* sk = sq + 16 * ST;       // [32][ST]
    float* spk = sk + 32 * ST;      // [47][ST]
    float* spq = spk + 47 * ST;     // [47][ST]
    float* sp = spq + 47 * ST;      // [16][maxLen]
    float* sl = sp + 16 * maxLen;   // [16]
    const int tid = threadIdx.x, h = blockIdx.y;
    const size_t hoff = (size_t)h * hd;
    const int i0 = tileFirst[blockIdx.x];
    const int start = tokStart[i0], len = tokLen[i0], li0 = i0 - start;
    const int nq = min(16, len - li0);
    const int hd4 = hd / 4;
    for (int idx = tid; idx < 16 * hd4; idx += blockDim.x) {
        const int qi = idx / hd4, d4 = idx - qi * hd4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (qi < nq) v = *(const float4*)(Q + (size_t)(i0 + qi) * hidden + hoff + d4 * 4);
        *(float4*)(sq + qi * ST + d4 * 4) = v;
    }
    const float inv = 1.f / scale;
    for (int jc = 0; jc < len; jc += 32) {
        const int nk = min(32, len - jc);
        __syncthreads();
        for (int idx = tid; idx < nk * hd4; idx += blockDim.x) {
            const int jj = idx / hd4, d4 = idx - jj * hd4;
            *(float4*)(sk + jj * ST + d4 * 4) = *(const float4*)(K + (size_t)(start + jc + jj) * hidden + hoff + d4 * 4);
        }
        const int relmin = li0 - (jc + 31);
        if (useC2P || useP2C) {
            for (int idx = tid; idx < 47 * hd4; idx += blockDim.x) {
                const int ri = idx / hd4, d4 = idx - ri * hd4;
                const int b = mg_packed_rel_bucket(relmin + ri, buckets, maxRel);
                const int pos = min(max(b + R, 0), 2 * R - 1);
                if (useC2P) *(float4*)(spk + ri * ST + d4 * 4) = *(const float4*)(PK + (size_t)pos * hidden + hoff + d4 * 4);
                if (useP2C) *(float4*)(spq + ri * ST + d4 * 4) = *(const float4*)(PQ + (size_t)pos * hidden + hoff + d4 * 4);
            }
        }
        __syncthreads();
        for (int p = tid; p < 16 * 32; p += blockDim.x) {
            const int qi = p >> 5, jj = p & 31;
            if (qi < nq && jj < nk) {
                const int ri = (li0 + qi) - (jc + jj) - relmin;   // 0..46
                const float4* q4 = (const float4*)(sq + qi * ST);
                const float4* k4 = (const float4*)(sk + jj * ST);
                const float4* pk4 = (const float4*)(spk + ri * ST);
                const float4* pq4 = (const float4*)(spq + ri * ST);
                float s = 0.f;
                for (int d = 0; d < hd4; d++) {
                    const float4 a = q4[d], b = k4[d];
                    s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                    if (useC2P) { const float4 c = pk4[d]; s += a.x * c.x + a.y * c.y + a.z * c.z + a.w * c.w; }
                    if (useP2C) { const float4 c = pq4[d]; s += b.x * c.x + b.y * c.y + b.z * c.z + b.w * c.w; }
                }
                sp[qi * maxLen + jc + jj] = s * inv;
            }
        }
    }
    __syncthreads();
    // softmax: 8 waves, wave w owns query rows w and w + 8
    {
        const int wave = tid >> 5, lane = tid & 31;
        for (int qi = wave; qi < nq; qi += 8) {
            float* row = sp + qi * maxLen;
            float m = -1e30f;
            for (int j = lane; j < len; j += 32) m = fmaxf(m, row[j]);
            m = mg_packed_wave_max(m);
            float l = 0.f;
            for (int j = lane; j < len; j += 32) { float e = expf(row[j] - m); row[j] = e; l += e; }
            l = mg_packed_wave_sum(l);
            if (lane == 0) sl[qi] = l;
        }
    }
    // PV: thread = (query row, 4 output dims); hd/4 <= 16 threads per row, 16 rows -> <= 256 threads
    const int oq = tid / hd4, od = tid - oq * hd4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int jc = 0; jc < len; jc += 32) {
        const int nk = min(32, len - jc);
        __syncthreads();
        for (int idx = tid; idx < nk * hd4; idx += blockDim.x) {
            const int jj = idx / hd4, d4 = idx - jj * hd4;
            *(float4*)(sk + jj * ST + d4 * 4) = *(const float4*)(V + (size_t)(start + jc + jj) * hidden + hoff + d4 * 4);
        }
        __syncthreads();
        if (oq < nq) {
            const float* prow = sp + oq * maxLen + jc;
            for (int jj = 0; jj < nk; jj++) {
                const float p = prow[jj];
                const float4 v = *(const float4*)(sk + jj * ST + od * 4);
                acc.x += p * v.x; acc.y += p * v.y; acc.z += p * v.z; acc.w += p * v.w;
            }
        }
    }
    if (oq < 16 && oq < nq) {
        const float il = 1.f / sl[oq];
        *(float4*)(O + (size_t)(i0 + oq) * hidden + hoff + od * 4) = make_float4(acc.x * il, acc.y * il, acc.z * il, acc.w * il);
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#if (defined(__gfx1200__) || defined(__gfx1201__)) && __AMDGCN_WAVEFRONT_SIZE == 32  /* the WMMA builtin is wave32-only; a wave64 build (-mwavefrontsize64 test build, CDNA) uses the portable GEMM */
#pragma clang diagnostic pop
typedef _Float16 mg_packed_h8 __attribute__((ext_vector_type(8)));
typedef float mg_packed_f8 __attribute__((ext_vector_type(8)));
#define MG_PACKED_LDS 40

// Dense GEMM on the matrix units: C[M,N] = act(A[M,K] . W[N,K]^T + bias[N]); A fp32 converted to fp16 while staged, W resident fp16, fp32 accumulate, bias and activation fused. gfx12 / wave32 only; packed_gemm_f16_kernel serves other architectures.
// A: [M,K] f32 read; W: [N,K] f16 read; bias: [N] f32 read; C: [M,N] f32 write; M, K, N: shape (K % 32 == 0); act: 0 none, 1 GELU erf, 2 ReLU; hasBias: nonzero = add bias.
// Launch: (ceil(N/128), ceil(M/128)) blocks of 256 threads: 8 waves (2 x 4, 64x32 each) on a 128x128 tile, k step 32, double-buffered shared memory.
extern "C" __global__ void __launch_bounds__(256) packed_gemm_f16_wmma_kernel(
    const float* __restrict__ A, const _Float16* __restrict__ W, const float* __restrict__ bias, float* __restrict__ C,
    int M, int K, int N, int act, int hasBias)
{
    __shared__ _Float16 sA[2][128 * MG_PACKED_LDS] __attribute__((aligned(16)));
    __shared__ _Float16 sB[2][128 * MG_PACKED_LDS] __attribute__((aligned(16)));
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave >> 2, wn = wave & 3;
    const int bm = blockIdx.y * 128, bn = blockIdx.x * 128;
    float4 ra[4];
    uint4 rb[2];
    mg_packed_f8 acc[4][2];
#pragma unroll
    for (int a = 0; a < 4; a++)
#pragma unroll
        for (int b = 0; b < 2; b++) acc[a][b] = (mg_packed_f8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    auto loadG = [&](int k0) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int idx = tid + 256 * u, row = idx >> 3, c4 = idx & 7, gm = bm + row;
            ra[u] = gm < M ? *(const float4*)(A + (size_t)gm * K + k0 + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int idx = tid + 256 * u, row = idx >> 2, c8 = idx & 3, gn = bn + row;
            rb[u] = gn < N ? *(const uint4*)(W + (size_t)gn * K + k0 + c8 * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto storeS = [&](int buf) {
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const int idx = tid + 256 * u, row = idx >> 3, c4 = idx & 7;
            _Float16* d = &sA[buf][row * MG_PACKED_LDS + c4 * 4];
            d[0] = (_Float16)ra[u].x; d[1] = (_Float16)ra[u].y; d[2] = (_Float16)ra[u].z; d[3] = (_Float16)ra[u].w;
        }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int idx = tid + 256 * u, row = idx >> 2, c8 = idx & 3;
            *(uint4*)&sB[buf][row * MG_PACKED_LDS + c8 * 8] = rb[u];
        }
    };
    loadG(0);
    storeS(0);
    __syncthreads();
    const int nk = K >> 5;
    for (int kt = 0; kt < nk; kt++) {
        const int cur = kt & 1;
        if (kt + 1 < nk) loadG((kt + 1) << 5);
#pragma unroll
        for (int ks = 0; ks < 2; ks++) {
            const int kOff = ks * 16 + (lane >> 4) * 8;
            mg_packed_h8 af[4], bf[2];
#pragma unroll
            for (int mf = 0; mf < 4; mf++) af[mf] = *(const mg_packed_h8*)&sA[cur][(wm * 64 + mf * 16 + (lane & 15)) * MG_PACKED_LDS + kOff];
#pragma unroll
            for (int nf = 0; nf < 2; nf++) bf[nf] = *(const mg_packed_h8*)&sB[cur][(wn * 32 + nf * 16 + (lane & 15)) * MG_PACKED_LDS + kOff];
#pragma unroll
            for (int mf = 0; mf < 4; mf++)
#pragma unroll
                for (int nf = 0; nf < 2; nf++) acc[mf][nf] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[mf], bf[nf], acc[mf][nf]);
        }
        if (kt + 1 < nk) storeS(cur ^ 1);
        __syncthreads();
    }
#pragma unroll
    for (int nf = 0; nf < 2; nf++) {
        const int n = bn + wn * 32 + nf * 16 + (lane & 15);
        if (n >= N) continue;
        const float bv = hasBias ? bias[n] : 0.f;
#pragma unroll
        for (int mf = 0; mf < 4; mf++)
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int m = bm + wm * 64 + mf * 16 + (lane >> 4) * 8 + i;
                if (m >= M) continue;
                float v = acc[mf][nf][i] + bv;
                if (act == 1) v = 0.5f * v * (1.f + erff(v * 0.70710678118f));
                else if (act == 2) v = fmaxf(v, 0.f);
                C[(size_t)m * N + n] = v;
            }
    }
}

#endif // gfx12

// Portable GEMM (any K, any device): C[M,N] = act(A[M,K] . W[N,K]^T + bias[N]), fp32 accumulate.
// A: [M,K] f32 read; W: [N,K] f16 read; bias: [N] f32 read; C: [M,N] f32 write; M, K, N: shape; act: 0 none, 1 GELU erf, 2 ReLU; hasBias: nonzero = add bias.
// Launch: (ceil(N/64), ceil(M/64)) blocks of 256 threads (64x64 tile, k step 16, 4x4 outputs per thread).
extern "C" __global__ void __launch_bounds__(256) packed_gemm_f16_kernel(
    const float* __restrict__ A, const mg_packed_half* __restrict__ W, const float* __restrict__ bias, float* __restrict__ C,
    int M, int K, int N, int act, int hasBias)
{
    __shared__ float sA[16][68];
    __shared__ float sW[16][68];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int bm = blockIdx.y * 64, bn = blockIdx.x * 64;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int u = 0; u < 4; u++) {
            const int idx = tid + 256 * u, row = idx >> 4, kk = idx & 15;
            const int gm = bm + row, gn = bn + row, gk = k0 + kk;
            sA[kk][row] = (gm < M && gk < K) ? A[(size_t)gm * K + gk] : 0.f;
            sW[kk][row] = (gn < N && gk < K) ? MG_PACKED_H2F(W[(size_t)gn * K + gk]) : 0.f;
        }
        __syncthreads();
        for (int kk = 0; kk < 16; kk++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) { a[i] = sA[kk][ty * 4 + i]; b[i] = sW[kk][tx * 4 + i]; }
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int j = 0; j < 4; j++) {
        const int n = bn + tx * 4 + j;
        if (n >= N) continue;
        const float bv = hasBias ? bias[n] : 0.f;
        for (int i = 0; i < 4; i++) {
            const int m = bm + ty * 4 + i;
            if (m >= M) continue;
            float v = acc[i][j] + bv;
            if (act == 1) v = 0.5f * v * (1.f + erff(v * 0.70710678118f));
            else if (act == 2) v = fmaxf(v, 0.f);
            C[(size_t)m * N + n] = v;
        }
    }
}


// T5-style self-attention with a learned relative-position bias, wave per query like packed_deb_attn_wave_kernel: logit(i,j) = scale * q_i.k_j + Bias[(clamp(j - i, -D, D) + D) * heads + h].
// Q, K, V, O: [T, hidden] f32 (O write); Bias: [2D+1, heads] f32 read (bucket-embedding rows per relative distance); tokStart, tokLen: [T] i32 read; T: tokens; hidden, hd: model width and head dim (multiple of 32, <= 128); heads: head count; D: max relative distance; maxLen: longest sequence; scale: softmax scale.
// Launch: (ceil(T/4), heads) blocks of 128 threads (four waves = four query tokens of one head); dynamic shared memory (4*hd + 4*maxLen) floats.
extern "C" __global__ void packed_relbias_attn_wave_kernel(
    const float* Q, const float* K, const float* V, const float* Bias, float* O,
    const int* tokStart, const int* tokLen, int T,
    int hidden, int hd, int heads, int D, int maxLen, float scale)
{
    extern __shared__ float sm[];
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int i = blockIdx.x * 4 + wave;
    const bool valid = i < T;
    float* sq = sm + wave * hd;
    float* sp = sm + 4 * hd + wave * maxLen;
    const int h = blockIdx.y;
    const size_t hoff = (size_t)h * hd;
    int start = 0, len = 0, li = 0;
    if (valid) {
        start = tokStart[i]; len = tokLen[i]; li = i - start;
        for (int d = lane; d < hd; d += 32) sq[d] = Q[(size_t)i * hidden + hoff + d];
    }
    __syncthreads();
    float mloc = -1e30f;
    const float4* sq4 = (const float4*)sq;
    for (int j0 = 0; j0 < len; j0 += 32) {
        const int j = j0 + lane;
        if (j < len) {
            const float4* kj4 = (const float4*)(K + (size_t)(start + j) * hidden + hoff);
            float qk = 0.f;
            for (int d = 0; d < hd / 4; d++) { float4 a = sq4[d], b = kj4[d]; qk += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
            const int rel = min(max(j - li, -D), D) + D;
            const float s = qk * scale + Bias[(size_t)rel * heads + h];
            sp[j] = s;
            mloc = fmaxf(mloc, s);
        }
    }
    const float m = mg_packed_wave_max(mloc);
    float lloc = 0.f;
    for (int j = lane; j < len; j += 32) { float e = expf(sp[j] - m); sp[j] = e; lloc += e; }
    const float l = mg_packed_wave_sum(lloc);
    __syncthreads();
    if (!valid) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const float* vb = V + (size_t)start * hidden + hoff + lane;
    const int nu = hd / 32;
    int j = 0;
    for (; j + 4 <= len; j += 4) {
        const float p0 = sp[j], p1 = sp[j + 1], p2 = sp[j + 2], p3 = sp[j + 3];
        for (int u = 0; u < nu; u++) {
            acc[u] += p0 * vb[(size_t)j * hidden + 32 * u] + p1 * vb[(size_t)(j + 1) * hidden + 32 * u]
                    + p2 * vb[(size_t)(j + 2) * hidden + 32 * u] + p3 * vb[(size_t)(j + 3) * hidden + 32 * u];
        }
    }
    for (; j < len; j++) {
        const float p = sp[j];
        for (int u = 0; u < nu; u++) acc[u] += p * vb[(size_t)j * hidden + 32 * u];
    }
    const float il = 1.f / l;
    for (int u = 0; u < nu; u++) O[(size_t)i * hidden + hoff + lane + 32 * u] = acc[u] * il;
}


// Ranking of GLiNER spans in SpanNMS: score descending, then span index ascending.
// sj, j: score and index of the candidate; si, i: score and index of the incumbent.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ bool mg_packed_nms_beats(float sj, int j, float si, int i) { return sj > si || (sj == si && j < i); }

// SpanNMS: threshold + greedy non-maximum suppression of GLiNER span scores, computed in rounds: per span only its best label can be kept, a live span that outranks every overlapping live span is kept, then every live span overlapping a kept one dies; repeats until none is live. Equals the sequential greedy procedure.
// probs: [totalWords, MW, L] f32 read (sigmoid scores; span (w, width) exists when w+width < wordLen); wordStart, wordLen: [S] i32 read; work: [totalWords*MW*2] i32 scratch (best label | state bit0 live, bit1 kept); outSel: [totalWords*2] i32 write (label of the kept span starting at the word, else -1; its width); outScore: [totalWords] f32 write; MW: max span width; L: labels; totalSpans: spans per sequence batch; thr: threshold.
// Launch: one block per sequence; kept spans do not overlap, so at most one starts at any word.
extern "C" __global__ void packed_span_nms_kernel(
    const float* probs, const int* wordStart, const int* wordLen, int* work, int* outSel, float* outScore,
    int MW, int L, int totalSpans, float thr)
{
    __shared__ int anyLive;
    const int seq = blockIdx.x;
    const int w0 = wordStart[seq], nw = wordLen[seq];
    const int nSp = nw * MW;
    const int tid = threadIdx.x, bd = blockDim.x;
    int* bestC = work + (size_t)w0 * MW;
    int* state = work + (size_t)totalSpans + (size_t)w0 * MW;
    const float* pr = probs + (size_t)w0 * MW * L;
    for (int w = tid; w < nw; w += bd) { outSel[(size_t)(w0 + w) * 2] = -1; outSel[(size_t)(w0 + w) * 2 + 1] = 0; outScore[w0 + w] = 0.f; }
    for (int s = tid; s < nSp; s += bd) {
        int best = -1;
        if ((s / MW) + (s % MW) < nw) {
            float bs = thr;
            for (int c = 0; c < L; c++) { const float p = pr[(size_t)s * L + c]; if (p > bs) { bs = p; best = c; } }
        }
        bestC[s] = best;
        state[s] = best >= 0 ? 1 : 0;
    }
    __syncthreads();
    for (;;) {
        if (tid == 0) anyLive = 0;
        __syncthreads();
        // step A: live spans that beat every overlapping live span are kept (bit 1)
        for (int s = tid; s < nSp; s += bd) {
            if (!(state[s] & 1)) continue;
            const int a = s / MW, e = a + s % MW;
            const float ps = pr[(size_t)s * L + bestC[s]];
            bool ok = true;
            for (int w = max(0, a - MW + 1); ok && w <= e && w < nw; w++) {
                for (int wd = max(0, a - w); wd < MW && w + wd < nw; wd++) {
                    const int t = w * MW + wd;
                    if (t == s || !(state[t] & 1)) continue;
                    if (mg_packed_nms_beats(pr[(size_t)t * L + bestC[t]], t, ps, s)) { ok = false; break; }
                }
            }
            if (ok) state[s] = 3;
        }
        __syncthreads();
        // step B: kept spans leave the live set; live spans overlapping a kept span die
        for (int s = tid; s < nSp; s += bd) {
            const int st = state[s];
            if (!(st & 1)) continue;
            if (st & 2) { state[s] = 2; continue; }
            const int a = s / MW, e = a + s % MW;
            bool dead = false;
            for (int w = max(0, a - MW + 1); !dead && w <= e && w < nw; w++) {
                for (int wd = max(0, a - w); wd < MW && w + wd < nw; wd++) {
                    if (state[w * MW + wd] & 2) { dead = true; break; }
                }
            }
            if (dead) state[s] = 0; else anyLive = 1;
        }
        __syncthreads();
        const int live = anyLive;
        __syncthreads();
        if (!live) break;
    }
    for (int s = tid; s < nSp; s += bd) {
        if (state[s] & 2) {
            const int w = s / MW;
            outSel[(size_t)(w0 + w) * 2] = bestC[s];
            outSel[(size_t)(w0 + w) * 2 + 1] = s % MW;
            outScore[w0 + w] = pr[(size_t)s * L + bestC[s]];
        }
    }
}

// Ordered stream compaction of vals[0..n) > thr (GLiREL relation scores).
// vals: [n] f32 read; outIdx, outVal: [n] write (index and value of the i-th selected element in index order); count: [1] i32 write (number selected); n: element count; thr: threshold.
// Launch: one block of 1024 threads, chunked scan.
extern "C" __global__ void packed_threshold_compact_kernel(
    const float* vals, int* outIdx, float* outVal, int* count, int n, float thr)
{
    __shared__ int scan[1024];
    __shared__ int base;
    const int tid = threadIdx.x;
    if (tid == 0) base = 0;
    __syncthreads();
    for (int c0 = 0; c0 < n; c0 += 1024) {
        const int i = c0 + tid;
        float v = 0.f;
        int f = 0;
        if (i < n) { v = vals[i]; f = v > thr ? 1 : 0; }
        scan[tid] = f;
        __syncthreads();
        for (int o = 1; o < 1024; o <<= 1) {
            const int add = tid >= o ? scan[tid - o] : 0;
            __syncthreads();
            scan[tid] += add;
            __syncthreads();
        }
        if (f) { const int pos = base + scan[tid] - 1; outIdx[pos] = i; outVal[pos] = v; }
        __syncthreads();
        if (tid == 1023) base += scan[1023];
        __syncthreads();
    }
    if (tid == 0) count[0] = base;
}
#endif // PACKED_HIP
