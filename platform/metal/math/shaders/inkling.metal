#include <metal_stdlib>
using namespace metal;

#define MG_INKLING_MAX_STATES 8
#define MG_INKLING_MAX_SIMDS 32

// Sum of val across the threadgroup; every thread receives the total. Safe to call back to back (the scratch is read into a register and re-synced).
// val: per-thread partial value; scratch: [MG_INKLING_MAX_SIMDS] threadgroup floats; simdLane, simdId: lane and simdgroup of the thread; nSimds: simdgroups in the threadgroup.
// Helper for one threadgroup, called by every thread; threadgroup size a multiple of 32 and at most 1024.
inline float mg_inkling_tg_sum(float val, threadgroup float* scratch, uint simdLane, uint simdId, uint nSimds) {
    val = simd_sum(val);
    if (simdLane == 0) scratch[simdId] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint i = 0; i < nSimds; i++) tot += scratch[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return tot;
}

// Log-scaled position factor of the full-attention layers: 1 + alpha * log(max(1, (pos + 1) / floor)).
// pos: token position; alpha: slope; floor: positions up to floor - 1 keep factor 1.
// Per-thread helper, no launch geometry.
inline float mg_inkling_tau(int pos, float alpha, float floor) {
    float v = ((float)pos + 1.0f) / floor;
    return 1.0f + alpha * log(max(v, 1.0f));
}

// Depth mix of every row: softmax over the RMS-normalized states (bank states, then cur) per query, out[q] = sum_s w_qs n_s.
// bank: nBank states of [rows, H] f32 read, stride bankStride; cur: [rows, H] f32 read; queries: [nQuery, H] f32 read; out: nQuery outputs of [rows, H] f32 write, stride outStride; rows, H, nBank (<= 7), nQuery (<= 4): shape; bankStride, outStride: floats; eps: norm epsilon.
// Launch: 1D, one threadgroup of 256 threads per row.
kernel void inkling_depth_mix_kernel(
    device const float* bank [[buffer(0)]],
    device const float* cur [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint32_t& rows [[buffer(4)]],
    constant uint32_t& H [[buffer(5)]],
    constant uint32_t& nBank [[buffer(6)]],
    constant uint32_t& nQuery [[buffer(7)]],
    constant uint32_t& bankStride [[buffer(8)]],
    constant uint32_t& outStride [[buffer(9)]],
    constant float& eps [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float scratch[MG_INKLING_MAX_SIMDS];
    if (row >= rows) return;
    uint nSimds = max(1u, tgSize / 32u);
    uint ns = nBank + 1u;
    float inv[MG_INKLING_MAX_STATES];
    for (uint s = 0; s < ns; s++) {
        device const float* st = (s < nBank) ? bank + (size_t)s * bankStride + (size_t)row * H : cur + (size_t)row * H;
        float ss = 0.0f;
        for (uint c = tId; c < H; c += tgSize) ss += st[c] * st[c];
        ss = mg_inkling_tg_sum(ss, scratch, simdLane, simdId, nSimds);
        inv[s] = rsqrt(ss / (float)H + eps);
    }
    float invSqrtH = rsqrt((float)H);
    for (uint q = 0; q < nQuery; q++) {
        device const float* qw = queries + (size_t)q * H;
        float w[MG_INKLING_MAX_STATES];
        float mx = -1e30f;
        for (uint s = 0; s < ns; s++) {
            device const float* st = (s < nBank) ? bank + (size_t)s * bankStride + (size_t)row * H : cur + (size_t)row * H;
            float d = 0.0f;
            for (uint c = tId; c < H; c += tgSize) d += qw[c] * st[c];
            d = mg_inkling_tg_sum(d, scratch, simdLane, simdId, nSimds);
            w[s] = d * inv[s] * invSqrtH;
            mx = max(mx, w[s]);
        }
        float sum = 0.0f;
        for (uint s = 0; s < ns; s++) {
            w[s] = exp(w[s] - mx);
            sum += w[s];
        }
        float invSum = 1.0f / sum;
        for (uint s = 0; s < ns; s++) w[s] *= inv[s] * invSum;
        device float* o = out + (size_t)q * outStride + (size_t)row * H;
        for (uint c = tId; c < H; c += tgSize) {
            float acc = 0.0f;
            for (uint s = 0; s < ns; s++) {
                device const float* st = (s < nBank) ? bank + (size_t)s * bankStride + (size_t)row * H : cur + (size_t)row * H;
                acc += w[s] * st[c];
            }
            o[c] = acc;
        }
    }
}

// Per-row L2 clip (x *= min(1, t / |x|)) or gamma-less RMS norm, after an optional per-head channel scale, with an optional log-scaled position factor; one simdgroup per row.
// in: [rows, width] f32 read; out: [rows, width] f32 write (may alias in); scale: [heads, width] f32 read (flags & 1); rows, width (<= 512), heads: shape; flags: 1 scale, 2 position factor, 4 RMS norm; t: clip threshold or RMS epsilon; alpha, floor: position factor; seqPos: [rows / heads] i32 token positions read (flags & 2).
// Launch: 1D, any threadgroup count, threadgroup size a multiple of 32; rows grid-strided over the simdgroups.
kernel void inkling_row_clip_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    constant uint32_t& rows [[buffer(3)]],
    constant uint32_t& width [[buffer(4)]],
    constant uint32_t& heads [[buffer(5)]],
    constant uint32_t& flags [[buffer(6)]],
    constant float& t [[buffer(7)]],
    constant float& alpha [[buffer(8)]],
    constant float& floor [[buffer(9)]],
    device const int* seqPos [[buffer(10)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint numTGs [[threadgroups_per_grid]],
    uint tgSize [[threads_per_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    uint perTG = max(1u, tgSize / 32u);
    uint nh = max(1u, heads);
    for (uint r = tgId * perTG + simdId; r < rows; r += numTGs * perTG) {
        device const float* x = in + (size_t)r * width;
        device const float* sc = scale + (size_t)(r % nh) * width;
        float v[16];
        float ss = 0.0f;
        for (uint i = 0; i < 16u; i++) {
            uint c = simdLane + i * 32u;
            v[i] = 0.0f;
            if (c < width) {
                v[i] = x[c] * ((flags & 1u) ? sc[c] : 1.0f);
                ss += v[i] * v[i];
            }
        }
        ss = simd_sum(ss);
        float k = (flags & 4u) ? rsqrt(ss / (float)width + t) : t / max(sqrt(ss), t);
        if (flags & 2u) k *= mg_inkling_tau(seqPos[r / nh], alpha, floor);
        device float* o = out + (size_t)r * width;
        for (uint i = 0; i < 16u; i++) {
            uint c = simdLane + i * 32u;
            if (c < width) o[c] = v[i] * k;
        }
    }
}

// Causal short convolution with residual and scale of one (row, channel): out = (x + sum_k w[c][k] x[p-K+1+k] + sum_l taps[p][head][l] x[p-l]) * scale; taps before the tile come from the history (advanced by inkling_conv_history_kernel in a separate pass).
// x: [numRows, C] f32 read; w: [C, K] f32 read; history: [B, C, K-1] f32 read; taps: [numRows, heads, K] f32 read (heads > 0); out: [numRows, C] f32 write (must not alias x); seqPos: [numRows] i32 read; numRows, C, K (2..8), rowsPerSeq, heads (0 = static only): shape; scale: output scale.
// Launch: 1D, at least numRows*C threads, 256 threads per threadgroup. Rows with a negative seqPos are padding: output 0.
kernel void inkling_short_conv_kernel(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* history [[buffer(2)]],
    device const float* taps [[buffer(3)]],
    device float* out [[buffer(4)]],
    device const int* seqPos [[buffer(5)]],
    constant uint32_t& numRows [[buffer(6)]],
    constant uint32_t& C [[buffer(7)]],
    constant uint32_t& K [[buffer(8)]],
    constant uint32_t& rowsPerSeq [[buffer(9)]],
    constant uint32_t& heads [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    int r = (int)(gid / C);
    int c = (int)(gid % C);
    if (r >= (int)numRows) return;
    int kk = (int)K;
    int rps = (int)rowsPerSeq;
    int b = r / rps;
    int tileStart = b * rps;
    int p0 = seqPos[tileStart];
    int p = seqPos[r];
    size_t o = (size_t)r * (size_t)C + (size_t)c;
    if (p < 0) {
        out[o] = 0.0f;
        return;
    }
    device const float* hist = history + (size_t)b * (size_t)C * (size_t)(kk - 1);
    float tapX[8];
    for (int k = 0; k < kk; k++) {
        int pTap = p - (kk - 1) + k;
        int local = pTap - p0;
        float v = 0.0f;
        if (local >= 0 && local < rps) {
            v = x[(size_t)(tileStart + local) * (size_t)C + (size_t)c];
        } else if (pTap >= 0) {
            int j = local + (kk - 1);
            if (j >= 0 && j < kk - 1) v = hist[(size_t)c * (size_t)(kk - 1) + (size_t)j];
        }
        tapX[k] = v;
    }
    float acc = x[o];
    for (int k = 0; k < kk; k++) acc += w[(size_t)c * (size_t)kk + (size_t)k] * tapX[k];
    if (heads > 0u) {
        device const float* tr = taps + ((size_t)r * (size_t)heads + (size_t)((uint)c / (C / heads))) * (size_t)kk;
        for (int l = 0; l < kk; l++) acc += tr[l] * tapX[kk - 1 - l];
    }
    out[o] = acc * scale;
}

// Loop-controller input of every row: out = [x / rms(x), m / rms(m)].
// x, m: [rows, H] f32 read; out: [rows, 2H] f32 write; rows, H: shape; eps: norm epsilon.
// Launch: 1D, one threadgroup of 256 threads per row.
kernel void inkling_loop_prep_kernel(
    device const float* x [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint32_t& rows [[buffer(3)]],
    constant uint32_t& H [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tId [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float scratch[MG_INKLING_MAX_SIMDS];
    if (row >= rows) return;
    uint nSimds = max(1u, tgSize / 32u);
    device const float* xr = x + (size_t)row * H;
    device const float* mr = m + (size_t)row * H;
    float sx = 0.0f, sm = 0.0f;
    for (uint c = tId; c < H; c += tgSize) {
        sx += xr[c] * xr[c];
        sm += mr[c] * mr[c];
    }
    sx = mg_inkling_tg_sum(sx, scratch, simdLane, simdId, nSimds);
    sm = mg_inkling_tg_sum(sm, scratch, simdLane, simdId, nSimds);
    float ix = rsqrt(sx / (float)H + eps), im = rsqrt(sm / (float)H + eps);
    device float* o = out + (size_t)row * 2u * H;
    for (uint c = tId; c < H; c += tgSize) {
        o[c] = xr[c] * ix;
        o[H + c] = mr[c] * im;
    }
}

// Loop-controller mix with a grid-stride loop: out = x - tanh(f) x + tanh(g) m.
// x, m, g, f: [n] f32 read; out: [n] f32 write (may alias x); n: element count.
// Launch: 1D, any grid size, 256 threads per threadgroup.
kernel void inkling_loop_mix_kernel(
    device const float* x [[buffer(0)]],
    device const float* m [[buffer(1)]],
    device const float* g [[buffer(2)]],
    device const float* f [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint32_t& n [[buffer(5)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    for (uint i = id; i < n; i += total) {
        float xv = x[i];
        out[i] = xv - tanh(f[i]) * xv + tanh(g[i]) * m[i];
    }
}

// Inkling short-conv history update: each channel keeps the last kernelSize-1 real inputs of the tile; rows from the first negative position on are padding and never enter a history.
// mixedIn: [B*rowsPerSeq, convDim] f32 read; history: [B, convDim, kernelSize-1] f32 read/write; seqPos: [B*rowsPerSeq] i32 read; convDim, kernelSize (2..8), rowsPerSeq, batchB: shape.
// Launch: 1D, at least batchB*convDim threads, 256 threads per threadgroup; a separate dispatch from inkling_short_conv_kernel.
kernel void inkling_conv_history_kernel(
    device const float* mixedIn [[buffer(0)]],
    device float* history [[buffer(1)]],
    device const int* seqPos [[buffer(2)]],
    constant uint32_t& convDim [[buffer(3)]],
    constant uint32_t& kernelSize [[buffer(4)]],
    constant uint32_t& rowsPerSeq [[buffer(5)]],
    constant uint32_t& batchB [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (kernelSize <= 1 || kernelSize > 8) return;
    if (gid >= batchB * convDim) return;
    uint b = gid / convDim;
    uint c = gid % convDim;
    int tileStartRow = (int)(b * rowsPerSeq);
    device float* hist = history + (size_t)b * (size_t)convDim * (size_t)(kernelSize - 1);
    // Effective length of this tile: the leading rows at a real position, minus a tail whose position repeats the
    // row before it. A prefill tile pads by holding the last real row, so its padding rows carry that row's
    // position again rather than a negative one -- without the trim the history took the padded tail as real and
    // ended up holding the last real row K-1 times instead of the last K-1 real rows. An all-padding tile leaves
    // the history as it was. Same rule as the CPU backend's causalConvUpdateHistory.
    int eff = 0;
    while (eff < (int)rowsPerSeq && seqPos[tileStartRow + eff] >= 0) eff++;
    if (eff == 0) return;
    while (eff > 1 && seqPos[tileStartRow + eff - 1] == seqPos[tileStartRow + eff - 2]) eff--;
    float newHist[7];
    for (int j = 0; j < (int)kernelSize - 1; j++) {
        int lt = eff - ((int)kernelSize - 1) + j;
        if (lt >= 0) {
            newHist[j] = mixedIn[(size_t)(tileStartRow + lt) * (size_t)convDim + c];
        } else {
            int oldJ = lt + ((int)kernelSize - 1);
            newHist[j] = (oldJ >= 0) ? hist[c * (kernelSize - 1) + (uint)oldJ] : 0.0f;
        }
    }
    for (int j = 0; j < (int)kernelSize - 1; j++) {
        hist[c * (kernelSize - 1) + (uint)j] = newHist[j];
    }
}
