#include <metal_stdlib>
using namespace metal;

// DeBERTa log-bucketed relative position, the same bucket function as the shared disentangled_attention_kernel.
// relPos: key - query distance; bucketSize: number of buckets; maxPosition: largest distance mapped.
// Per-thread helper, no launch geometry.
inline int mg_packed_rel_bucket(int relPos, int bucketSize, int maxPosition) {
    int mid = bucketSize / 2;
    int absPos = (relPos < 0) ? -relPos : relPos;
    if (relPos < mid && relPos > -mid) absPos = mid - 1;
    if (absPos <= mid) return relPos;
    int sgn = (relPos < 0) ? -1 : 1;
    float x = log((float)absPos / (float)mid) / log((float)(maxPosition - 1) / (float)mid) * (float)(mid - 1);
    int logPos = (int)ceil(x) + mid;
    return logPos * sgn;
}

// Portable GEMM (any K, any device): C[M,N] = act(A[M,K] . W[N,K]^T + bias[N]), fp32 accumulate.
// The 64x64 tile is computed on the fp32 simdgroup matrices: eight simdgroups of 32 rows x 16 columns (4 x 2 fragments of
// 8 x 8), a k step of 16 staged in threadgroup memory as contiguous 8 x 8 blocks (a fragment load is conflict free).
// A thread stages four consecutive k of one row: a float4 of A and a half4 of W when K % 4 == 0 and the rows are
// aligned, element by element with bound checks otherwise. Products and sums stay fp32 (W is exact in fp32).
// A: [M,K] f32 read; W: [N,K] f16 read; bias: [N] f32 read; C: [M,N] f32 write; M, K, N: shape; act: 0 none, 1 GELU erf, 2 ReLU; hasBias: nonzero = add bias.
// Launch: (ceil(N/64), ceil(M/64)) threadgroups of 256 threads.
kernel void packed_gemm_f16_kernel(
    device const float* A [[buffer(0)]],
    device const half* W [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& act [[buffer(7)]],
    constant int& hasBias [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // sA, sW: [8 row blocks][2 k blocks][8][8] during the k loop; reused as the 64 x 64 output tile afterwards.
    threadgroup float sm[64 * 64];
    threadgroup float* sA = sm;
    threadgroup float* sW = sm + 64 * 16;
    const int bm = (int)tg.y * 64, bn = (int)tg.x * 64;
    // Staging: thread tid owns row tid / 4 of both tiles and k offset (tid % 4) * 4 within the step.
    const int row = (int)tid >> 2, kq = ((int)tid & 3) * 4;
    const int gm = bm + row, gn = bn + row;
    const int sOff = ((row >> 3) * 2 + (kq >> 3)) * 64 + (row & 7) * 8 + (kq & 7);
    const bool vec = (K & 3) == 0 && (reinterpret_cast<ulong>(A) & 15ul) == 0 && (reinterpret_cast<ulong>(W) & 7ul) == 0;
    const int sm0 = ((int)sg >> 2) * 32, sn0 = ((int)sg & 3) * 16;
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        const int gk = k0 + kq;
        float4 av = 0.f, wv = 0.f;
        if (vec) {
            if (gm < M && gk < K) av = *(device const float4*)(A + (size_t)gm * K + gk);
            if (gn < N && gk < K) wv = float4(*(device const half4*)(W + (size_t)gn * K + gk));
        } else {
            for (int u = 0; u < 4; u++) {
                if (gm < M && gk + u < K) av[u] = A[(size_t)gm * K + gk + u];
                if (gn < N && gk + u < K) wv[u] = (float)W[(size_t)gn * K + gk + u];
            }
        }
        *(threadgroup float4*)(sA + sOff) = av;
        *(threadgroup float4*)(sW + sOff) = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kb = 0; kb < 2; kb++) {
            simdgroup_float8x8 af[4], wf[2];
            for (int i = 0; i < 4; i++) simdgroup_load(af[i], sA + (((sm0 >> 3) + i) * 2 + kb) * 64, 8);
            for (int j = 0; j < 2; j++) simdgroup_load(wf[j], sW + (((sn0 >> 3) + j) * 2 + kb) * 64, 8, ulong2(0, 0), true);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], af[i], wf[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], sm + (sm0 + 8 * i) * 64 + sn0 + 8 * j, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Output: thread tid writes column tid % 64 of rows tid / 64, + 4, ... (coalesced rows of C).
    const int cn = (int)tid & 63, n = bn + cn;
    if (n >= N) return;
    const float bv = hasBias ? bias[n] : 0.f;
    for (int r = (int)tid >> 6; r < 64; r += 4) {
        const int m = bm + r;
        if (m >= M) break;
        float v = sm[r * 64 + cn] + bv;
        if (act == 1) v = 0.5f * v * (1.f + mgt_erf(v * 0.70710678118f));
        else if (act == 2) v = max(v, 0.f);
        C[(size_t)m * N + n] = v;
    }
}

// GLiNER span representation, first out_project layer factored over the concat: out[s,c] = relu(A[w,c] + Bm[e,c] + b1[c]) with s = w*MW + width and e = w + width if that word is in the same sequence (e < wordEnd[w]) else w.
// A, Bm: [words, mid] f32 read (per-word GEMM halves); b1: [mid] f32 read; out: [words*MW, mid] f32 write; wordEnd: [words] i32 read (end of the word's sequence); MW: max span width; mid: hidden width.
// Launch: words*MW threadgroups (one per span); threads stride over mid.
kernel void packed_span_hidden_kernel(
    device const float* A [[buffer(0)]],
    device const float* Bm [[buffer(1)]],
    device const float* b1 [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const int* wordEnd [[buffer(4)]],
    constant int& MW [[buffer(5)]],
    constant int& mid [[buffer(6)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]])
{
    const int w = (int)s / MW, width = (int)s % MW;
    int e = w + width;
    if (e >= wordEnd[w]) e = w;
    device const float* a = A + (size_t)w * mid;
    device const float* b = Bm + (size_t)e * mid;
    device float* o = out + (size_t)s * mid;
    for (int c = (int)tid; c < mid; c += (int)tgSize) o[c] = max(a[c] + b[c] + b1[c], 0.f);
}

// Dot product of a threadgroup row a and a device row b of hd floats. With vec (hd a multiple of 4, both rows 16-byte
// aligned) it reads float4s, four independent partial sums; otherwise one float at a time. A lane per key runs this
// over its own key row, so the scalar form issued hd uncoalesced 4-byte loads one after another.
// Per-thread helper of the packed attention kernels, no launch geometry.
inline float mg_packed_dot(threadgroup const float* a, device const float* b, int hd, bool vec) {
    if (vec) {
        threadgroup const float4* a4 = (threadgroup const float4*)a;
        device const float4* b4 = (device const float4*)b;
        float4 acc = 0.f;
        for (int d = 0; d < hd / 4; d++) acc = fma(a4[d], b4[d], acc);
        return (acc.x + acc.y) + (acc.z + acc.w);
    }
    float acc = 0.f;
    for (int d = 0; d < hd; d++) acc += a[d] * b[d];
    return acc;
}

// Dot product of two device rows of hd floats, as mg_packed_dot.
// Per-thread helper of packed_deb_attn_wave_kernel, no launch geometry.
inline float mg_packed_dot_dev(device const float* a, device const float* b, int hd, bool vec) {
    if (vec) {
        device const float4* a4 = (device const float4*)a;
        device const float4* b4 = (device const float4*)b;
        float4 acc = 0.f;
        for (int d = 0; d < hd / 4; d++) acc = fma(a4[d], b4[d], acc);
        return (acc.x + acc.y) + (acc.z + acc.w);
    }
    float acc = 0.f;
    for (int d = 0; d < hd; d++) acc += a[d] * b[d];
    return acc;
}

// Whether a device pointer is 16-byte aligned (float4 loads from it are allowed).
// Per-thread helper, no launch geometry.
inline bool mg_packed_al16(device const float* p) { return (reinterpret_cast<ulong>(p) & 15ul) == 0; }

// Disentangled (DeBERTa) self-attention, wave per query: a threadgroup holds four waves = four consecutive query tokens of one head; lane = key for the three dot products (q.k, q.pos_key[b], k.pos_query[b]) over 32-key chunks, softmax by wave shuffles, then lane = output dims for the probability-weighted V sum.
// Q, K, V, O: [T, hidden] f32 (O write); PK, PQ: [2R, hidden] f32 read (positional projections); tokStart, tokLen: [T] i32 read (sequence start and length of each token); T: tokens; hidden, hd: model width and head dim (<= 128); R, buckets, maxRel: relative-position span and bucket parameters; maxLen: longest sequence; scale: softmax scale; useC2P, useP2C: enable the positional terms.
// Launch: (ceil(T/4), heads) threadgroups of 128 threads; threadgroup memory (4*hd + 4*maxLen) floats.
kernel void packed_deb_attn_wave_kernel(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* PK [[buffer(3)]],
    device const float* PQ [[buffer(4)]],
    device float* O [[buffer(5)]],
    device const int* tokStart [[buffer(6)]],
    device const int* tokLen [[buffer(7)]],
    constant int& T [[buffer(8)]],
    constant int& hidden [[buffer(9)]],
    constant int& hd [[buffer(10)]],
    constant int& R [[buffer(11)]],
    constant int& buckets [[buffer(12)]],
    constant int& maxRel [[buffer(13)]],
    constant int& maxLen [[buffer(14)]],
    constant float& scale [[buffer(15)]],
    constant int& useC2P [[buffer(16)]],
    constant int& useP2C [[buffer(17)]],
    threadgroup float* sm [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int wave = (int)(tid >> 5), lane = (int)(tid & 31);
    const int i = (int)tg.x * 4 + wave;
    const bool valid = i < T;
    threadgroup float* sq = sm + wave * hd;
    threadgroup float* sp = sm + 4 * hd + wave * maxLen;
    const int h = (int)tg.y;
    const size_t hoff = (size_t)h * hd;
    int start = 0, len = 0, li = 0;
    if (valid) {
        start = tokStart[i]; len = tokLen[i]; li = i - start;
        for (int d = lane; d < hd; d += 32) sq[d] = Q[(size_t)i * hidden + hoff + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.f / scale;
    // float4 rows when every row of K, PK and PQ starts 16-byte aligned (uniform over the dispatch).
    const bool vec = ((hd | hidden) & 3) == 0 && mg_packed_al16(K) && mg_packed_al16(PK) && mg_packed_al16(PQ);
    float mloc = -1e30f;
    for (int j0 = 0; j0 < len; j0 += 32) {
        const int j = j0 + lane;
        if (j < len) {
            device const float* kj = K + (size_t)(start + j) * hidden + hoff;
            float s = mg_packed_dot(sq, kj, hd, vec);
            if (useC2P || useP2C) {
                const int b = mg_packed_rel_bucket(li - j, buckets, maxRel);
                const int pos = min(max(b + R, 0), 2 * R - 1);
                if (useC2P) s += mg_packed_dot(sq, PK + (size_t)pos * hidden + hoff, hd, vec);
                if (useP2C) s += mg_packed_dot_dev(kj, PQ + (size_t)pos * hidden + hoff, hd, vec);
            }
            s *= inv;
            sp[j] = s;
            mloc = max(mloc, s);
        }
    }
    const float m = simd_max(mloc);
    float lloc = 0.f;
    for (int j = lane; j < len; j += 32) { float e = exp(sp[j] - m); sp[j] = e; lloc += e; }
    const float l = simd_sum(lloc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;
    // Round the lane-chunk count up and mask the tail: hd / 32 is 0 for a head dim under 32, which wrote no
    // output at all (the reason the host used to reject such a head dim outright). Every other loop here already
    // bounds itself by hd, so masking is all that is needed to serve any hd <= 128.
    const int nu = (hd + 31) / 32;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    device const float* vb = V + (size_t)start * hidden + hoff + lane;
    for (int j = 0; j < len; j++) {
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
// states come from threadgroup memory as float4 (a quarter of the loads). The same products are added in the same
// order on every path.
// hhT: [H, 4H] f32 read (one direction); g: [totalWords, 4H] f32 read (that direction's input projections); hs: [S, H]
// threadgroup hidden states; pre: [S, 4H] threadgroup write; wordStart, wordLen, s0, nSeq, H, step, dir: as
// packed_bilstm_kernel; tid, bd: thread index and count.
// Per-thread helper of packed_bilstm_kernel, no launch geometry of its own.
template <int NS>
inline void mg_bilstm_rows(device const float* hhT, device const float* g, threadgroup const float* hs, threadgroup float* pre,
    device const int* wordStart, device const int* wordLen, int s0, int nSeq, int H, int step, int dir, int tid, int bd)
{
    const int H4 = 4 * H;
    const bool vec = (H & 3) == 0;
    for (int r = tid; r < H4; r += bd) {
        float acc[NS];
        for (int s = 0; s < NS; s++) acc[s] = 0.f;
        device const float* wc = hhT + r;
        int k = 0;
        if (vec) {
            for (; k + 8 <= H; k += 8) {
                float w[8];
                for (int u = 0; u < 8; u++) w[u] = wc[(size_t)(k + u) * H4];
                for (int s = 0; s < NS; s++) {
                    const float4 h0 = *(threadgroup const float4*)(hs + s * H + k);
                    const float4 h1 = *(threadgroup const float4*)(hs + s * H + k + 4);
                    acc[s] += w[0] * h0.x; acc[s] += w[1] * h0.y; acc[s] += w[2] * h0.z; acc[s] += w[3] * h0.w;
                    acc[s] += w[4] * h1.x; acc[s] += w[5] * h1.y; acc[s] += w[6] * h1.z; acc[s] += w[7] * h1.w;
                }
            }
        } else {
            for (; k + 8 <= H; k += 8) {
                float w[8];
                for (int u = 0; u < 8; u++) w[u] = wc[(size_t)(k + u) * H4];
                for (int s = 0; s < NS; s++) {
                    for (int u = 0; u < 8; u++) acc[s] += w[u] * hs[s * H + k + u];
                }
            }
        }
        for (; k < H; k++) {
            const float w = wc[(size_t)k * H4];
            for (int s = 0; s < NS; s++) acc[s] += w * hs[s * H + k];
        }
        for (int s = 0; s < NS; s++) {
            if (s0 + s < nSeq && step < wordLen[s0 + s]) {
                const int n = wordLen[s0 + s];
                const int t = dir ? (n - 1 - step) : step;
                pre[s * H4 + r] = g[(size_t)(wordStart[s0 + s] + t) * H4 + r] + acc[s];
            }
        }
    }
}

// Bidirectional-LSTM recurrence for S sequences per threadgroup; each step reads W_hh^T once and applies it to all S hidden states. Gate order i,f,g,o.
// gx: [2][totalWords, 4H] f32 read (input projections incl. biases, from a GEMM before); hhTAll: [2][H, 4H] f32 read; out: [totalWords, outStride] f32 write (direction d writes columns d*H..); wordStart, wordLen: [nSeq] i32 read; nSeq: sequences; H: hidden size; outStride: output row stride; S: sequences per threadgroup (<= 8); gxStride: elements between the two directions of gx.
// Launch: (ceil(nSeq/S), 2 directions) threadgroups; threadgroup memory S*6H floats.
kernel void packed_bilstm_kernel(
    device const float* gx [[buffer(0)]],
    device const float* hhTAll [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const int* wordStart [[buffer(3)]],
    device const int* wordLen [[buffer(4)]],
    constant int& nSeq [[buffer(5)]],
    constant int& H [[buffer(6)]],
    constant int& outStride [[buffer(7)]],
    constant int& S [[buffer(8)]],
    constant int& gxStride [[buffer(9)]],
    threadgroup float* sm [[threadgroup(0)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint tidu [[thread_index_in_threadgroup]],
    uint2 bdu__v [[threads_per_threadgroup]])
{ const uint bdu = bdu__v.x;
    threadgroup float* hs = sm;
    threadgroup float* cs = sm + S * H;
    threadgroup float* pre = sm + 2 * S * H;
    const int tid = (int)tidu, bd = (int)bdu, H4 = 4 * H;
    const int dir = (int)tgp.y;
    device const float* hhT = hhTAll + (size_t)dir * H * H4;
    device const float* g = gx + (size_t)dir * (size_t)gxStride;
    const int s0 = (int)tgp.x * S;
    int nmax = 0;
    for (int s = 0; s < S; s++) if (s0 + s < nSeq) nmax = max(nmax, wordLen[s0 + s]);
    for (int u = tid; u < S * H; u += bd) { hs[u] = 0.f; cs[u] = 0.f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = tid; idx < S * H; idx += bd) {
            const int s = idx / H, u = idx - s * H;
            if (s0 + s < nSeq && step < wordLen[s0 + s]) {
                const int n = wordLen[s0 + s];
                const int t = dir ? (n - 1 - step) : step;
                threadgroup const float* p = pre + s * H4;
                const float ig = 1.f / (1.f + exp(-p[u]));
                const float fg = 1.f / (1.f + exp(-p[H + u]));
                const float gg = tanh(p[2 * H + u]);
                const float og = 1.f / (1.f + exp(-p[3 * H + u]));
                const float cn = fg * cs[idx] + ig * gg;
                const float hn = og * tanh(cn);
                cs[idx] = cn;
                hs[idx] = hn;
                out[(size_t)(wordStart[s0 + s] + t) * outStride + (size_t)dir * H + u] = hn;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// T5-style self-attention with a learned relative-position bias, wave per query like packed_deb_attn_wave_kernel: logit(i,j) = scale * q_i.k_j + Bias[(clamp(j - i, -D, D) + D) * heads + h].
// Q, K, V, O: [T, hidden] f32 (O write); Bias: [2D+1, heads] f32 read (bucket-embedding rows per relative distance); tokStart, tokLen: [T] i32 read; T: tokens; hidden, hd: model width and head dim (<= 128); heads: head count; D: max relative distance; maxLen: longest sequence; scale: softmax scale.
// Launch: (ceil(T/4), heads) threadgroups of 128 threads (four waves = four query tokens of one head); threadgroup memory (4*hd + 4*maxLen) floats.
kernel void packed_relbias_attn_wave_kernel(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* Bias [[buffer(3)]],
    device float* O [[buffer(4)]],
    device const int* tokStart [[buffer(5)]],
    device const int* tokLen [[buffer(6)]],
    constant int& T [[buffer(7)]],
    constant int& hidden [[buffer(8)]],
    constant int& hd [[buffer(9)]],
    constant int& heads [[buffer(10)]],
    constant int& D [[buffer(11)]],
    constant int& maxLen [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    threadgroup float* sm [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const int wave = (int)(tid >> 5), lane = (int)(tid & 31);
    const int i = (int)tg.x * 4 + wave;
    const bool valid = i < T;
    threadgroup float* sq = sm + wave * hd;
    threadgroup float* sp = sm + 4 * hd + wave * maxLen;
    const int h = (int)tg.y;
    const size_t hoff = (size_t)h * hd;
    int start = 0, len = 0, li = 0;
    if (valid) {
        start = tokStart[i]; len = tokLen[i]; li = i - start;
        for (int d = lane; d < hd; d += 32) sq[d] = Q[(size_t)i * hidden + hoff + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // float4 rows when every row of K starts 16-byte aligned (uniform over the dispatch).
    const bool vec = ((hd | hidden) & 3) == 0 && mg_packed_al16(K);
    float mloc = -1e30f;
    for (int j0 = 0; j0 < len; j0 += 32) {
        const int j = j0 + lane;
        if (j < len) {
            device const float* kj = K + (size_t)(start + j) * hidden + hoff;
            const float qk = mg_packed_dot(sq, kj, hd, vec);
            const int rel = min(max(j - li, -D), D) + D;
            const float s = qk * scale + Bias[(size_t)rel * heads + h];
            sp[j] = s;
            mloc = max(mloc, s);
        }
    }
    const float m = simd_max(mloc);
    float lloc = 0.f;
    for (int j = lane; j < len; j += 32) { float e = exp(sp[j] - m); sp[j] = e; lloc += e; }
    const float l = simd_sum(lloc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    device const float* vb = V + (size_t)start * hidden + hoff + lane;
    const int nu = hd / 32;
    for (int j = 0; j < len; j++) {
        const float p = sp[j];
        for (int u = 0; u < nu; u++) acc[u] += p * vb[(size_t)j * hidden + 32 * u];
    }
    const float il = 1.f / l;
    for (int u = 0; u < nu; u++) O[(size_t)i * hidden + hoff + lane + 32 * u] = acc[u] * il;
}

// Ranking of GLiNER spans in SpanNMS: score descending, then span index ascending.
// sj, j: score and index of the candidate; si, i: score and index of the incumbent.
// Per-thread helper, no launch geometry.
inline bool mg_packed_nms_beats(float sj, int j, float si, int i) { return sj > si || (sj == si && j < i); }

// SpanNMS: threshold + greedy non-maximum suppression of GLiNER span scores, computed in rounds: per span only its best label can be kept, a live span that outranks every overlapping live span is kept, then every live span overlapping a kept one dies; repeats until none is live. Equals the sequential greedy procedure.
// probs: [totalWords, MW, L] f32 read (sigmoid scores; span (w, width) exists when w+width < wordLen); wordStart, wordLen: [S] i32 read; work: [totalWords*MW*2] i32 scratch (best label | state bit0 live, bit1 kept); outSel: [totalWords*2] i32 write (label of the kept span starting at the word, else -1; its width); outScore: [totalWords] f32 write; MW: max span width; L: labels; totalSpans: spans per sequence batch; thr: threshold.
// Launch: one threadgroup per sequence; kept spans do not overlap, so at most one starts at any word.
kernel void packed_span_nms_kernel(
    device const float* probs [[buffer(0)]],
    device const int* wordStart [[buffer(1)]],
    device const int* wordLen [[buffer(2)]],
    device int* work [[buffer(3)]],
    device int* outSel [[buffer(4)]],
    device float* outScore [[buffer(5)]],
    constant int& MW [[buffer(6)]],
    constant int& L [[buffer(7)]],
    constant int& totalSpans [[buffer(8)]],
    constant float& thr [[buffer(9)]],
    uint sequ [[threadgroup_position_in_grid]],
    uint tidu [[thread_index_in_threadgroup]],
    uint bdu [[threads_per_threadgroup]])
{
    threadgroup int anyLive;
    const int seq = (int)sequ, tid = (int)tidu, bd = (int)bdu;
    const int w0 = wordStart[seq], nw = wordLen[seq];
    const int nSp = nw * MW;
    device int* bestC = work + (size_t)w0 * MW;
    device int* state = work + (size_t)totalSpans + (size_t)w0 * MW;
    device const float* pr = probs + (size_t)w0 * MW * L;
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
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (;;) {
        if (tid == 0) anyLive = 0;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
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
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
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
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const int live = anyLive;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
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
// Launch: one threadgroup of 1024 threads, chunked scan.
kernel void packed_threshold_compact_kernel(
    device const float* vals [[buffer(0)]],
    device int* outIdx [[buffer(1)]],
    device float* outVal [[buffer(2)]],
    device int* count [[buffer(3)]],
    constant int& n [[buffer(4)]],
    constant float& thr [[buffer(5)]],
    uint tidu [[thread_index_in_threadgroup]])
{
    threadgroup int scan[1024];
    threadgroup int base;
    const int tid = (int)tidu;
    if (tid == 0) base = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c0 = 0; c0 < n; c0 += 1024) {
        const int i = c0 + tid;
        float v = 0.f;
        int f = 0;
        if (i < n) { v = vals[i]; f = v > thr ? 1 : 0; }
        scan[tid] = f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int o = 1; o < 1024; o <<= 1) {
            const int add = tid >= o ? scan[tid - o] : 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            scan[tid] += add;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (f) { const int pos = base + scan[tid] - 1; outIdx[pos] = i; outVal[pos] = v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 1023) base += scan[1023];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) count[0] = base;
}
