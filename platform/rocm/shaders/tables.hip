#ifndef TABLES_HIP
#define TABLES_HIP

// Grammar selection: per row, the best-ranked candidate that is a member of the row's sorted token set, else -1.
// topI: [rows, K] i32 candidates, best first, negative ids skipped; set: [rows, W] i32 sorted ids padded with INT_MAX; out: [rows] i32 write; K: candidates per row; W: set width; rows: row count.
// Launch: 1D, one thread per row, grid covers rows; the set is searched by bisection.
extern "C" __global__ void first_in_set_kernel(const int* topI, const int* set, int* out, int K, int W, int rows)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int* s = set + (long long)r * W;
    int res = -1;
    for (int j = 0; j < K; j++) {
        const int t = topI[(long long)r * K + j];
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
extern "C" __global__ void sincos_table_kernel(float* out, const float* pos, const float* freqs, int rows, int half, int layout, float base, float denom)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= rows * half) return;
    const int r = id / half, i = id - r * half;
    const double f = base > 0.f ? exp(-log((double)base) * (double)i / (double)denom) : (double)freqs[i];
    const double a = (double)pos[r] * f;
    const float s = (float)sin(a), c = (float)cos(a);
    float* o = out + (long long)r * 2 * half;
    if (layout == 0) { o[i] = c; o[half + i] = s; }
    else if (layout == 1) { o[i] = s; o[half + i] = c; }
    else { o[2 * i] = s; o[2 * i + 1] = c; }
}

// Hann window: out[i] = 0.5 - 0.5 cos(2 pi i / denom).
// out: [n] f32 write; n: window length; denom: period.
// Launch: 1D, one thread per element, grid covers n.
extern "C" __global__ void hann_window_kernel(float* out, int n, float denom)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (float)(0.5 - 0.5 * cos(6.283185307179586476925286766559 * (double)i / (double)denom));
}

// Windowed DFT basis: cosB[k][n] = win[n] cos(2 pi ((k n) mod fft) / fft), sinB likewise with sin.
// win: [frameLen] f32 read; cosB, sinB: [bins, frameLen] f32 write; bins: frequency bins; frameLen: frame length; fft: transform size.
// Launch: 1D, one thread per (bin, sample), grid covers bins * frameLen.
extern "C" __global__ void dft_basis_kernel(const float* win, float* cosB, float* sinB, int bins, int frameLen, int fft)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= bins * frameLen) return;
    const int k = id / frameLen, n = id - k * frameLen;
    const double w = (double)win[n];
    const double ang = 6.283185307179586476925286766559 * (double)(((long long)k * n) % fft) / (double)fft;
    cosB[id] = (float)(w * cos(ang));
    sinB[id] = (float)(w * sin(ang));
}

// HTK mel filter bank: out[m][b] = max(0, min(down, up)) for triangle m at bin b.
// out: [mels, bins] f32 write; bins: frequency bins; mels: filter count; fLo, fHi: band edges in Hz; sr: sample rate.
// Launch: 1D, one thread per (mel, bin), grid covers bins * mels.
extern "C" __global__ void mel_filter_bank_kernel(float* out, int bins, int mels, float fLo, float fHi, int sr)
{
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= bins * mels) return;
    const int m = id / bins, b = id - m * bins;
    const double melMin = 2595.0 * log10(1.0 + (double)fLo / 700.0);
    const double melMax = 2595.0 * log10(1.0 + (double)fHi / 700.0);
    double fr[3];
    for (int j = 0; j < 3; j++) {
        const double mm = melMin + (melMax - melMin) * (double)(m + j) / (double)(mels + 1);
        fr[j] = 700.0 * (pow(10.0, mm / 2595.0) - 1.0);
    }
    const double fft = (double)(sr / 2) * (double)b / (double)(bins - 1);
    const double down = -(fr[0] - fft) / (fr[1] - fr[0]);
    const double up = (fr[2] - fft) / (fr[2] - fr[1]);
    out[id] = (float)fmax(0.0, fmin(down, up));
}

#endif // TABLES_HIP
