#ifndef INKLING_HIP
#define INKLING_HIP

#include "common.hip"

#define MG_INKLING_MAX_STATES 8
#define MG_INKLING_MAX_QUERIES 4

// Sum of val across one 32-lane group via shuffle-xor; every lane of the group receives the total.
// val: per-lane partial value.
// Helper for one 32-lane group (width 32 on wave32 and wave64 parts), no launch geometry.
__device__ __forceinline__ float mg_inkling_group_sum(float val) {
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor(val, off, 32);
    }
    return val;
}

// Log-scaled position factor of the full-attention layers: 1 + alpha * log(max(1, (pos + 1) / floor)).
// pos: token position; alpha: slope; floor: positions up to floor - 1 keep factor 1.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_inkling_tau(int pos, float alpha, float floor) {
    float v = ((float)pos + 1.0f) / floor;
    return 1.0f + alpha * logf(fmaxf(v, 1.0f));
}

// Depth mix of one row: softmax over the RMS-normalized states (bank states, then cur) per query, out[q] = sum_s w_qs n_s.
// bank: nBank states of [rows, H] f32 read, stride bankStride; cur: [rows, H] f32 read; queries: [nQuery, H] f32 read; out: nQuery outputs of [rows, H] f32 write, stride outStride; rows, H, nBank (<= 7), nQuery (<= 4): shape; bankStride, outStride: floats; eps: norm epsilon; row: this block's row.
// Launch: 1D, one block per row, 256 threads per block.
__device__ __forceinline__ void mg_inkling_depth_mix_op(
    const float* bank,
    const float* cur,
    const float* queries,
    float* out,
    unsigned rows,
    unsigned H,
    unsigned nBank,
    unsigned nQuery,
    unsigned bankStride,
    unsigned outStride,
    float eps,
    unsigned row
) {
    if (row >= rows) return;
    unsigned ns = nBank + 1u;
    const float* st[MG_INKLING_MAX_STATES];
    for (unsigned s = 0; s < ns; s++) {
        st[s] = (s < nBank) ? bank + (size_t)s * bankStride + (size_t)row * H : cur + (size_t)row * H;
    }
    float inv[MG_INKLING_MAX_STATES];
    for (unsigned s = 0; s < ns; s++) {
        float ss = 0.0f;
        for (unsigned c = threadIdx.x; c < H; c += blockDim.x) ss += st[s][c] * st[s][c];
        ss = mg_block_reduce_sum(ss);
        inv[s] = rsqrtf(ss / (float)H + eps);
    }
    float invSqrtH = rsqrtf((float)H);
    for (unsigned q = 0; q < nQuery; q++) {
        const float* qw = queries + (size_t)q * H;
        float w[MG_INKLING_MAX_STATES];
        float mx = -1e30f;
        for (unsigned s = 0; s < ns; s++) {
            float d = 0.0f;
            for (unsigned c = threadIdx.x; c < H; c += blockDim.x) d += qw[c] * st[s][c];
            d = mg_block_reduce_sum(d);
            w[s] = d * inv[s] * invSqrtH;
            mx = fmaxf(mx, w[s]);
        }
        float sum = 0.0f;
        for (unsigned s = 0; s < ns; s++) {
            w[s] = expf(w[s] - mx);
            sum += w[s];
        }
        float invSum = 1.0f / sum;
        for (unsigned s = 0; s < ns; s++) w[s] *= inv[s] * invSum;
        float* o = out + (size_t)q * outStride + (size_t)row * H;
        for (unsigned c = threadIdx.x; c < H; c += blockDim.x) {
            float acc = 0.0f;
            for (unsigned s = 0; s < ns; s++) acc += w[s] * st[s][c];
            o[c] = acc;
        }
    }
}

// Depth mix (eager launch); see mg_inkling_depth_mix_op.
// bank, cur, queries, out: as mg_inkling_depth_mix_op; rows, H, nBank, nQuery, bankStride, outStride, eps: as mg_inkling_depth_mix_op.
// Launch: 1D, one block per row, 256 threads per block.
extern "C" __global__ void inkling_depth_mix_kernel(
    const float* bank,
    const float* cur,
    const float* queries,
    float* out,
    unsigned rows,
    unsigned H,
    unsigned nBank,
    unsigned nQuery,
    unsigned bankStride,
    unsigned outStride,
    float eps
) {
    mg_inkling_depth_mix_op(bank, cur, queries, out, rows, H, nBank, nQuery, bankStride, outStride, eps, blockIdx.x);
}

// ICB twin of inkling_depth_mix_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// bank, cur, queries, out: as the eager kernel; pRows, pH, pNBank, pNQuery, pBankStride, pOutStride, pEps: as the eager kernel.
// Launch: 1D, one block per row, 256 threads per block.
extern "C" __global__ void inkling_depth_mix_icb_kernel(
    const float* bank,
    const float* cur,
    const float* queries,
    float* out,
    const unsigned* pRows,
    const unsigned* pH,
    const unsigned* pNBank,
    const unsigned* pNQuery,
    const unsigned* pBankStride,
    const unsigned* pOutStride,
    const float* pEps
) {
    mg_inkling_depth_mix_op(bank, cur, queries, out, *pRows, *pH, *pNBank, *pNQuery, *pBankStride, *pOutStride, *pEps, blockIdx.x);
}

// Per-row L2 clip (x *= min(1, t / |x|)) or gamma-less RMS norm, after an optional per-head channel scale, with an optional log-scaled position factor; one 32-lane group per row.
// in: [rows, width] f32 read; out: [rows, width] f32 write (may alias in); scale: [heads, width] f32 read (flags & 1); rows, width (<= 512), heads: shape; flags: 1 scale, 2 position factor, 4 RMS norm; t: clip threshold or RMS epsilon; alpha, floor: position factor; seqPos: [rows / heads] i32 token positions read (flags & 2); group, nGroups: this group and the group count.
// Launch: 1D, any block count, block size a multiple of 32; rows grid-strided over the groups.
__device__ __forceinline__ void mg_inkling_row_clip_op(
    const float* in,
    float* out,
    const float* scale,
    unsigned rows,
    unsigned width,
    unsigned heads,
    unsigned flags,
    float t,
    float alpha,
    float floor,
    const int* seqPos,
    unsigned group,
    unsigned nGroups
) {
    unsigned lane = threadIdx.x & 31u;
    if (heads < 1u) heads = 1u;
    for (unsigned r = group; r < rows; r += nGroups) {
        const float* x = in + (size_t)r * width;
        const float* sc = scale + (size_t)(r % heads) * width;
        float v[16];
        float ss = 0.0f;
        for (unsigned i = 0; i < 16u; i++) {
            unsigned c = lane + i * 32u;
            v[i] = 0.0f;
            if (c < width) {
                v[i] = x[c] * ((flags & 1u) ? sc[c] : 1.0f);
                ss += v[i] * v[i];
            }
        }
        ss = mg_inkling_group_sum(ss);
        float k = (flags & 4u) ? rsqrtf(ss / (float)width + t) : t / fmaxf(sqrtf(ss), t);
        if (flags & 2u) k *= mg_inkling_tau(seqPos[r / heads], alpha, floor);
        float* o = out + (size_t)r * width;
        for (unsigned i = 0; i < 16u; i++) {
            unsigned c = lane + i * 32u;
            if (c < width) o[c] = v[i] * k;
        }
    }
}

// Row clip (eager launch); see mg_inkling_row_clip_op.
// in, out, scale: as mg_inkling_row_clip_op; rows, width, heads, flags, t, alpha, floor: as mg_inkling_row_clip_op; seqPos: token positions.
// Launch: 1D, any block count, block size a multiple of 32.
extern "C" __global__ void inkling_row_clip_kernel(
    const float* in,
    float* out,
    const float* scale,
    unsigned rows,
    unsigned width,
    unsigned heads,
    unsigned flags,
    float t,
    float alpha,
    float floor,
    const int* seqPos
) {
    unsigned perBlock = blockDim.x / 32u;
    mg_inkling_row_clip_op(in, out, scale, rows, width, heads, flags, t, alpha, floor, seqPos,
        blockIdx.x * perBlock + (threadIdx.x >> 5), gridDim.x * perBlock);
}

// ICB twin of inkling_row_clip_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// in, out, scale, seqPos: as the eager kernel; pRows, pWidth, pHeads, pFlags, pT, pAlpha, pFloor: as the eager kernel.
// Launch: 1D, any block count, block size a multiple of 32.
extern "C" __global__ void inkling_row_clip_icb_kernel(
    const float* in,
    float* out,
    const float* scale,
    const unsigned* pRows,
    const unsigned* pWidth,
    const unsigned* pHeads,
    const unsigned* pFlags,
    const float* pT,
    const float* pAlpha,
    const float* pFloor,
    const int* seqPos
) {
    unsigned perBlock = blockDim.x / 32u;
    mg_inkling_row_clip_op(in, out, scale, *pRows, *pWidth, *pHeads, *pFlags, *pT, *pAlpha, *pFloor, seqPos,
        blockIdx.x * perBlock + (threadIdx.x >> 5), gridDim.x * perBlock);
}

// Causal short convolution with residual and scale of one (row, channel): out = (x + sum_k w[c][k] x[p-K+1+k] + sum_l taps[p][head][l] x[p-l]) * scale; taps before the tile come from the history.
// x: [numRows, C] f32 read; w: [C, K] f32 read; history: [B, C, K-1] f32 read; taps: [numRows, heads, K] f32 read (heads > 0); out: [numRows, C] f32 write (must not alias x); seqPos: [numRows] i32 read; numRows, C, K (2..8), rowsPerSeq, heads (0 = static only): shape; scale: output scale; gid: global thread index (row * C + channel).
// Launch: 1D, at least numRows*C threads. Rows with a negative seqPos are padding: output 0.
__device__ __forceinline__ void mg_inkling_short_conv_op(
    const float* x,
    const float* w,
    const float* history,
    const float* taps,
    float* out,
    const int* seqPos,
    int numRows,
    int C,
    int K,
    int rowsPerSeq,
    int heads,
    float scale,
    unsigned gid
) {
    int r = (int)(gid / (unsigned)C);
    int c = (int)(gid % (unsigned)C);
    if (r >= numRows) return;
    int b = r / rowsPerSeq;
    int tileStart = b * rowsPerSeq;
    int p0 = seqPos[tileStart];
    int p = seqPos[r];
    size_t o = (size_t)r * (size_t)C + (size_t)c;
    if (p < 0) {
        out[o] = 0.0f;
        return;
    }
    const float* hist = history + (size_t)b * (size_t)C * (size_t)(K - 1);
    float tapX[8];
    for (int k = 0; k < K; k++) {
        int pTap = p - (K - 1) + k;
        int local = pTap - p0;
        float v = 0.0f;
        if (local >= 0 && local < rowsPerSeq) {
            v = x[(size_t)(tileStart + local) * (size_t)C + (size_t)c];
        } else if (pTap >= 0) {
            int j = local + (K - 1);
            if (j >= 0 && j < K - 1) v = hist[(size_t)c * (size_t)(K - 1) + (size_t)j];
        }
        tapX[k] = v;
    }
    float acc = x[o];
    for (int k = 0; k < K; k++) acc += w[(size_t)c * (size_t)K + (size_t)k] * tapX[k];
    if (heads > 0) {
        const float* tr = taps + ((size_t)r * (size_t)heads + (size_t)(c / (C / heads))) * (size_t)K;
        for (int l = 0; l < K; l++) acc += tr[l] * tapX[K - 1 - l];
    }
    out[o] = acc * scale;
}

// Short convolution (eager launch); the history is advanced by inkling_conv_history_kernel in a separate pass.
// x, w, history, taps, out, seqPos: as mg_inkling_short_conv_op; numRows, C, K, rowsPerSeq, heads, scale: as mg_inkling_short_conv_op.
// Launch: 1D, at least numRows*C threads, 256 threads per block.
extern "C" __global__ void inkling_short_conv_kernel(
    const float* x,
    const float* w,
    const float* history,
    const float* taps,
    float* out,
    const int* seqPos,
    unsigned numRows,
    unsigned C,
    unsigned K,
    unsigned rowsPerSeq,
    unsigned heads,
    float scale
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_inkling_short_conv_op(x, w, history, taps, out, seqPos, (int)numRows, (int)C, (int)K, (int)rowsPerSeq, (int)heads, scale, gid);
}

// ICB twin of inkling_short_conv_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// x, w, history, taps, out, seqPos: as the eager kernel; pNumRows, pC, pK, pRowsPerSeq, pHeads, pScale: as the eager kernel.
// Launch: 1D, at least numRows*C threads, 256 threads per block.
extern "C" __global__ void inkling_short_conv_icb_kernel(
    const float* x,
    const float* w,
    const float* history,
    const float* taps,
    float* out,
    const int* seqPos,
    const unsigned* pNumRows,
    const unsigned* pC,
    const unsigned* pK,
    const unsigned* pRowsPerSeq,
    const unsigned* pHeads,
    const float* pScale
) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    mg_inkling_short_conv_op(x, w, history, taps, out, seqPos, (int)*pNumRows, (int)*pC, (int)*pK, (int)*pRowsPerSeq, (int)*pHeads, *pScale, gid);
}

// Loop-controller input of one row: out = [x / rms(x), m / rms(m)].
// x, m: [rows, H] f32 read; out: [rows, 2H] f32 write; rows, H: shape; eps: norm epsilon; row: this block's row.
// Launch: 1D, one block per row, 256 threads per block.
__device__ __forceinline__ void mg_inkling_loop_prep_op(
    const float* x,
    const float* m,
    float* out,
    unsigned rows,
    unsigned H,
    float eps,
    unsigned row
) {
    if (row >= rows) return;
    const float* xr = x + (size_t)row * H;
    const float* mr = m + (size_t)row * H;
    float sx = 0.0f, sm = 0.0f;
    for (unsigned c = threadIdx.x; c < H; c += blockDim.x) {
        sx += xr[c] * xr[c];
        sm += mr[c] * mr[c];
    }
    sx = mg_block_reduce_sum(sx);
    sm = mg_block_reduce_sum(sm);
    float ix = rsqrtf(sx / (float)H + eps), im = rsqrtf(sm / (float)H + eps);
    float* o = out + (size_t)row * 2u * H;
    for (unsigned c = threadIdx.x; c < H; c += blockDim.x) {
        o[c] = xr[c] * ix;
        o[H + c] = mr[c] * im;
    }
}

// Loop-controller input (eager launch); see mg_inkling_loop_prep_op.
// x, m, out: as mg_inkling_loop_prep_op; rows, H, eps: as mg_inkling_loop_prep_op.
// Launch: 1D, one block per row, 256 threads per block.
extern "C" __global__ void inkling_loop_prep_kernel(
    const float* x,
    const float* m,
    float* out,
    unsigned rows,
    unsigned H,
    float eps
) {
    mg_inkling_loop_prep_op(x, m, out, rows, H, eps, blockIdx.x);
}

// ICB twin of inkling_loop_prep_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// x, m, out: as the eager kernel; pRows, pH, pEps: as the eager kernel.
// Launch: 1D, one block per row, 256 threads per block.
extern "C" __global__ void inkling_loop_prep_icb_kernel(
    const float* x,
    const float* m,
    float* out,
    const unsigned* pRows,
    const unsigned* pH,
    const float* pEps
) {
    mg_inkling_loop_prep_op(x, m, out, *pRows, *pH, *pEps, blockIdx.x);
}

// Loop-controller mix with a grid-stride loop: out = x - tanh(f) x + tanh(g) m.
// x, m, g, f: [n] f32 read; out: [n] f32 write (may alias x); n: element count; id: global thread index; totalThreads: grid width.
// Launch: 1D, any grid size, 256 threads per block.
__device__ __forceinline__ void mg_inkling_loop_mix_op(
    const float* x,
    const float* m,
    const float* g,
    const float* f,
    float* out,
    unsigned n,
    unsigned id,
    unsigned totalThreads
) {
    for (unsigned i = id; i < n; i += totalThreads) {
        float xv = x[i];
        out[i] = xv - tanhf(f[i]) * xv + tanhf(g[i]) * m[i];
    }
}

// Loop-controller mix (eager launch).
// x, m, g, f, out: as mg_inkling_loop_mix_op; n: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void inkling_loop_mix_kernel(
    const float* x,
    const float* m,
    const float* g,
    const float* f,
    float* out,
    unsigned n
) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_inkling_loop_mix_op(x, m, g, f, out, n, id, gridDim.x * blockDim.x);
}

// ICB twin of inkling_loop_mix_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// x, m, g, f, out: as the eager kernel; pN: element count.
// Launch: 1D, any grid size, 256 threads per block.
extern "C" __global__ void inkling_loop_mix_icb_kernel(
    const float* x,
    const float* m,
    const float* g,
    const float* f,
    float* out,
    const unsigned* pN
) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    mg_inkling_loop_mix_op(x, m, g, f, out, *pN, id, gridDim.x * blockDim.x);
}

#endif // INKLING_HIP
