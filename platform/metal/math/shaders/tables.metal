#include <metal_stdlib>
using namespace metal;

// Grammar selection: per row, the best-ranked candidate that is a member of the row's sorted token set, else -1.
// topI: [rows, K] i32 candidates, best first, negative ids skipped; set: [rows, W] i32 sorted ids padded with INT_MAX; out: [rows] i32 write; K: candidates per row; W: set width; rows: row count.
// Launch: 1D, one thread per row, grid covers rows; the set is searched by bisection.
kernel void first_in_set_kernel(
    device const int* topI [[buffer(0)]],
    device const int* set [[buffer(1)]],
    device int* out [[buffer(2)]],
    constant int& K [[buffer(3)]],
    constant int& W [[buffer(4)]],
    constant int& rows [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const int r = (int)gid;
    if (r >= rows) return;
    device const int* s = set + (long)r * W;
    int res = -1;
    for (int j = 0; j < K; j++) {
        const int t = topI[(long)r * K + j];
        if (t < 0) continue;
        int lo = 0, hi = W - 1;
        bool found = false;
        while (lo <= hi) {
            const int mid = (lo + hi) >> 1;
            const int v = s[mid];
            if (v == t) { found = true; break; }
            if (v < t) lo = mid + 1; else hi = mid - 1;
        }
        if (found) { res = t; break; }
    }
    out[r] = res;
}

// Builds a sin/cos table with angles a_i = pos[r] * f_i; base > 0 gives f_i = exp(-ln(base) * i / denom), else f_i = freqs[i].
// out: [rows, 2*half] f32 write; pos: [rows] f32 read; freqs: [half] f32 read (used when base <= 0); rows: row count; half: angles per row; layout: 0 = [cos | sin], 1 = [sin | cos], 2 = interleaved sin, cos; base: frequency base; denom: exponent divisor.
// Launch: 1D, one thread per (row, angle), grid covers rows * half.
kernel void sincos_table_kernel(
    device float* out [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const float* freqs [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& half_ [[buffer(4)]],
    constant int& layout [[buffer(5)]],
    constant float& base [[buffer(6)]],
    constant float& denom [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    const int id = (int)gid;
    if (id >= rows * half_) return;
    const int r = id / half_, i = id - r * half_;
    const float f = base > 0.f ? metal::precise::exp(-metal::precise::log(base) * (float)i / denom) : freqs[i];
    const float a = pos[r] * f;
    const float s = metal::precise::sin(a), c = metal::precise::cos(a);
    device float* o = out + (long)r * 2 * half_;
    if (layout == 0) { o[i] = c; o[half_ + i] = s; }
    else if (layout == 1) { o[i] = s; o[half_ + i] = c; }
    else { o[2 * i] = s; o[2 * i + 1] = c; }
}

// Hann window: out[i] = 0.5 - 0.5 cos(2 pi i / denom).
// out: [n] f32 write; n: window length; denom: period.
// Launch: 1D, one thread per element, grid covers n.
kernel void hann_window_kernel(
    device float* out [[buffer(0)]],
    constant int& n [[buffer(1)]],
    constant float& denom [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const int i = (int)gid;
    if (i >= n) return;
    out[i] = 0.5f - 0.5f * metal::precise::cos(6.2831853071795864769f * (float)i / denom);
}

// Windowed DFT basis: cosB[k][n] = win[n] cos(2 pi ((k n) mod fft) / fft), sinB likewise with sin.
// win: [frameLen] f32 read; cosB, sinB: [bins, frameLen] f32 write; bins: frequency bins; frameLen: frame length; fft: transform size.
// Launch: 1D, one thread per (bin, sample), grid covers bins * frameLen.
kernel void dft_basis_kernel(
    device const float* win [[buffer(0)]],
    device float* cosB [[buffer(1)]],
    device float* sinB [[buffer(2)]],
    constant int& bins [[buffer(3)]],
    constant int& frameLen [[buffer(4)]],
    constant int& fft [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const int id = (int)gid;
    if (id >= bins * frameLen) return;
    const int k = id / frameLen, n = id - k * frameLen;
    const float w = win[n];
    const float ang = 6.2831853071795864769f * (float)(((long)k * n) % fft) / (float)fft;
    cosB[id] = w * metal::precise::cos(ang);
    sinB[id] = w * metal::precise::sin(ang);
}

// HTK mel filter bank: out[m][b] = max(0, min(down, up)) for triangle m at bin b.
// out: [mels, bins] f32 write; bins: frequency bins; mels: filter count; fLo, fHi: band edges in Hz; sr: sample rate.
// Launch: 1D, one thread per (mel, bin), grid covers bins * mels.
kernel void mel_filter_bank_kernel(
    device float* out [[buffer(0)]],
    constant int& bins [[buffer(1)]],
    constant int& mels [[buffer(2)]],
    constant float& fLo [[buffer(3)]],
    constant float& fHi [[buffer(4)]],
    constant int& sr [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const int id = (int)gid;
    if (id >= bins * mels) return;
    const int m = id / bins, b = id - m * bins;
    const float melMin = 2595.0f * metal::precise::log10(1.0f + fLo / 700.0f);
    const float melMax = 2595.0f * metal::precise::log10(1.0f + fHi / 700.0f);
    float fr[3];
    for (int j = 0; j < 3; j++) {
        const float mm = melMin + (melMax - melMin) * (float)(m + j) / (float)(mels + 1);
        fr[j] = 700.0f * (metal::precise::pow(10.0f, mm / 2595.0f) - 1.0f);
    }
    const float fft = (float)(sr / 2) * (float)b / (float)(bins - 1);
    const float down = -(fr[0] - fft) / (fr[1] - fr[0]);
    const float up = (fr[2] - fft) / (fr[2] - fr[1]);
    out[id] = metal::max(0.0f, metal::min(down, up));
}
