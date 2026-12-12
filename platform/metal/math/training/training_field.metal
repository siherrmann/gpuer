#include <metal_stdlib>
using namespace metal;

// Neural radiance field kernels of the trainer: hash encoding, ray marching, SH encoding, volume rendering and its
// loss. Port of platform/rocm/shaders/training_field.hip.

// Table row of grid corner (x, y, z) in a level of side res + 1: dense while the level fits the table, hashed otherwise.
// x, y, z: corner coordinates in [0, res]; res: level resolution; tableSize: rows per level (a power of two).
// Per-thread helper, no launch geometry.
inline uint mgt_field_row(uint x, uint y, uint z, uint res, uint tableSize) {
    const uint side = res + 1u;
    if ((ulong)side * side * side <= (ulong)tableSize) return (z * side + y) * side + x;
    return (x ^ y * 2654435761u ^ z * 805459861u) & (tableSize - 1u);
}

// Base cell and fraction of p in a level: x = clamp(p, 0, 1) * res, b = min(floor(x), res - 1), f = x - b.
// p: coordinate in [0, 1]; res: level resolution as f32; b: base cell write; f: fraction write.
// Per-thread helper, no launch geometry.
inline void mgt_field_cell(float p, float res, thread uint& b, thread float& f) {
    const float x = min(max(p, 0.0f), 1.0f) * res;
    const float c = min(floor(x), res - 1.0f);
    b = (uint)c;
    f = x - c;
}

// Multiresolution hash encoding forward: feat[i, l*feats + c] = trilinear blend of the 8 corner rows of level l.
// pos: [n, 3] f32 read, in [0, 1]; table: [levels * 2^log2Table, feats] f32 read; levelRes: [levels] f32 read (integer resolutions); feat: [n, levels * feats] f32 write; n: point count; levels: level count; feats: features per level (<= 8); log2Table: log2 of the rows per level.
// Launch: 1D over n * levels, any grid size, 256 threads per threadgroup; grid-stride loop, index = point * levels + level.
kernel void hashgrid_fwd_kernel(CF pos [[buffer(0)]], CF table [[buffer(1)]], CF levelRes [[buffer(2)]], DF feat [[buffer(3)]], KI n [[buffer(4)]],
                                KI levels [[buffer(5)]], KI feats [[buffer(6)]], KI log2Table [[buffer(7)]], MGT_IDS) {
    const uint tableSize = 1u << log2Table;
    MGT_GRID_STRIDE(i, (ulong)n * levels) {
        const ulong p = i / levels;
        const int l = (int)(i - p * levels);
        const float res = levelRes[l];
        uint b[3];
        float f[3];
        for (int a = 0; a < 3; a++) mgt_field_cell(pos[p * 3 + a], res, b[a], f[a]);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < 8; k++) {
            const uint dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
            const float w = (dx ? f[0] : 1.0f - f[0]) * (dy ? f[1] : 1.0f - f[1]) * (dz ? f[2] : 1.0f - f[2]);
            const ulong row = (ulong)l * tableSize + mgt_field_row(b[0] + dx, b[1] + dy, b[2] + dz, (uint)res, tableSize);
            for (int c = 0; c < feats; c++) acc[c] += w * table[row * feats + c];
        }
        for (int c = 0; c < feats; c++) feat[p * (ulong)(levels * feats) + (ulong)l * feats + c] = acc[c];
    }
}

// Multiresolution hash encoding backward: dTable[corner row, c] += w * dFeat[i, l*feats + c] for the 8 corners of every level.
// pos: [n, 3] f32 read; dFeat: [n, levels * feats] f32 read; levelRes: [levels] f32 read; dTable: [levels * 2^log2Table, feats] f32 accumulate (atomic); n: point count; levels: level count; feats: features per level (<= 8); log2Table: log2 of the rows per level.
// Launch: 1D over n * levels, any grid size, 256 threads per threadgroup; grid-stride loop, index = point * levels + level.
kernel void hashgrid_bwd_kernel(CF pos [[buffer(0)]], CF dFeat [[buffer(1)]], CF levelRes [[buffer(2)]], device atomic_float* dTable [[buffer(3)]],
                                KI n [[buffer(4)]], KI levels [[buffer(5)]], KI feats [[buffer(6)]], KI log2Table [[buffer(7)]], MGT_IDS) {
    const uint tableSize = 1u << log2Table;
    MGT_GRID_STRIDE(i, (ulong)n * levels) {
        const ulong p = i / levels;
        const int l = (int)(i - p * levels);
        const float res = levelRes[l];
        uint b[3];
        float f[3];
        for (int a = 0; a < 3; a++) mgt_field_cell(pos[p * 3 + a], res, b[a], f[a]);
        CF g = dFeat + p * (ulong)(levels * feats) + (ulong)l * feats;
        for (int k = 0; k < 8; k++) {
            const uint dx = k & 1, dy = (k >> 1) & 1, dz = (k >> 2) & 1;
            const float w = (dx ? f[0] : 1.0f - f[0]) * (dy ? f[1] : 1.0f - f[1]) * (dz ? f[2] : 1.0f - f[2]);
            const ulong row = (ulong)l * tableSize + mgt_field_row(b[0] + dx, b[1] + dy, b[2] + dz, (uint)res, tableSize);
            for (int c = 0; c < feats; c++) atomic_fetch_add_explicit(&dTable[row * feats + c], w * g[c], memory_order_relaxed);
        }
    }
}

// Uniform sample offset in [0, 1) of ray r: 0.5 for seed 0, otherwise a PCG hash of (r, seed).
// r: ray index; seed: step seed.
// Per-thread helper, no launch geometry.
inline float mgt_field_jitter(uint r, uint seed) {
    if (seed == 0u) return 0.5f;
    uint h = r * 747796405u + seed * 2891336453u;
    h = ((h >> ((h >> 28) + 4u)) ^ h) * 277803737u;
    h = (h >> 22) ^ h;
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

// Marches every ray through the box [lo, lo + size]^3 in steps of size * sqrt(3) / steps and keeps up to samples steps whose occupancy cell is set.
// rayO: [rays, 3] f32 read; rayD: [rays, 3] f32 read (unit vectors); occ: [grid^3] f32 read (> 0.5 occupied, index (x*grid + y)*grid + z); pos: [rays, samples, 3] f32 write (box-local in [0, 1]); dir: [rays, samples, 3] f32 write; delta: [rays, samples] f32 write (0 in unused slots); rays: ray count; samples: slots per ray; steps: steps across the box diagonal; grid: occupancy edge; loX, loY, loZ: box corner; size: box edge; seed: jitter seed (0 = midpoints).
// Launch: 1D over rays, any grid size, 256 threads per threadgroup; one thread per ray.
kernel void ray_march_kernel(CF rayO [[buffer(0)]], CF rayD [[buffer(1)]], CF occ [[buffer(2)]], DF pos [[buffer(3)]], DF dir [[buffer(4)]],
                             DF delta [[buffer(5)]], KI rays [[buffer(6)]], KI samples [[buffer(7)]], KI steps [[buffer(8)]], KI grid [[buffer(9)]],
                             KF loX [[buffer(10)]], KF loY [[buffer(11)]], KF loZ [[buffer(12)]], KF size [[buffer(13)]], KU seed [[buffer(14)]], MGT_IDS) {
    MGT_GRID_STRIDE(r, rays) {
        const float o[3] = {rayO[r * 3], rayO[r * 3 + 1], rayO[r * 3 + 2]};
        const float d[3] = {rayD[r * 3], rayD[r * 3 + 1], rayD[r * 3 + 2]};
        const float lo[3] = {loX, loY, loZ};
        float tmin = -3.4e38f, tmax = 3.4e38f;
        for (int a = 0; a < 3; a++) {
            const float da = fabs(d[a]) < 1e-9f ? copysign(1e-9f, d[a]) : d[a];
            const float t0 = (lo[a] - o[a]) / da, t1 = (lo[a] + size - o[a]) / da;
            tmin = max(tmin, min(t0, t1));
            tmax = min(tmax, max(t0, t1));
        }
        const float tn = max(tmin, 0.0f);
        const float dt = size * 1.7320508f / (float)steps;
        float t = tn + mgt_field_jitter((uint)r, seed) * dt;
        int kept = 0;
        for (int k = 0; k < steps && kept < samples && t < tmax; k++, t += dt) {
            float q[3];
            int c[3];
            for (int a = 0; a < 3; a++) {
                q[a] = min(max((o[a] + t * d[a] - lo[a]) / size, 0.0f), 1.0f);
                c[a] = min((int)(q[a] * (float)grid), grid - 1);
            }
            if (occ[((ulong)c[0] * grid + c[1]) * grid + c[2]] <= 0.5f) continue;
            const ulong s = r * samples + kept;
            for (int a = 0; a < 3; a++) {
                pos[s * 3 + a] = q[a];
                dir[s * 3 + a] = d[a];
            }
            delta[s] = dt;
            kept++;
        }
        for (; kept < samples; kept++) {
            const ulong s = r * samples + kept;
            for (int a = 0; a < 3; a++) {
                pos[s * 3 + a] = 0.0f;
                dir[s * 3 + a] = d[a];
            }
            delta[s] = 0.0f;
        }
    }
}

// Real spherical harmonics of degree 4 (16 coefficients, the instant-ngp constants) of a unit direction.
// dir: [n, 3] f32 read; sh: [n, 16] f32 write; n: direction count.
// Launch: 1D over n, any grid size, 256 threads per threadgroup.
kernel void sh_encode_kernel(CF dir [[buffer(0)]], DF sh [[buffer(1)]], KI n [[buffer(2)]], MGT_IDS) {
    MGT_GRID_STRIDE(i, n) {
        const float x = dir[i * 3], y = dir[i * 3 + 1], z = dir[i * 3 + 2];
        const float xx = x * x, yy = y * y, zz = z * z;
        DF o = sh + i * 16;
        o[0] = 0.28209479177387814f;
        o[1] = -0.48860251190291987f * y;
        o[2] = 0.48860251190291987f * z;
        o[3] = -0.48860251190291987f * x;
        o[4] = 1.0925484305920792f * x * y;
        o[5] = -1.0925484305920792f * y * z;
        o[6] = 0.94617469575755997f * zz - 0.31539156525251999f;
        o[7] = -1.0925484305920792f * x * z;
        o[8] = 0.54627421529603959f * (xx - yy);
        o[9] = 0.59004358992664352f * y * (yy - 3.0f * xx);
        o[10] = 2.8906114426405538f * x * y * z;
        o[11] = 0.45704579946446572f * y * (1.0f - 5.0f * zz);
        o[12] = 0.3731763325901154f * z * (5.0f * zz - 3.0f);
        o[13] = 0.45704579946446572f * x * (1.0f - 5.0f * zz);
        o[14] = 1.4453057213202769f * z * (xx - yy);
        o[15] = 0.59004358992664352f * x * (3.0f * yy - xx);
    }
}

// Density and color of sample i of a ray: sigma = exp(min(raw, 15)), c = sigmoid(rgb raw).
// sigmaRaw: sample row read (column 0); rgbRaw: sample row read (columns 0..2); sigma, c: write.
// Per-thread helper, no launch geometry.
inline void mgt_field_sample(CF sigmaRaw, CF rgbRaw, thread float& sigma, thread float* c) {
    sigma = precise::exp(min(sigmaRaw[0], 15.0f));
    for (int a = 0; a < 3; a++) c[a] = 1.0f / (1.0f + precise::exp(-rgbRaw[a]));
}

// Front-to-back volume rendering: w_i = T_i * (1 - exp(-sigma_i * delta_i)), color = sum w_i c_i + bg * (1 - sum w_i).
// sigmaRaw: [rays * samples, ldSigma] f32 read (column 0); rgbRaw: [rays * samples, ldRgb] f32 read (columns 0..2); delta: [rays, samples] f32 read; bg: [rays, 3] f32 read; color: [rays, 3] f32 write; acc: [rays] f32 write (opacity); rays: ray count; samples: samples per ray; ldSigma, ldRgb: row strides.
// Launch: 1D over rays, any grid size, 256 threads per threadgroup; one thread per ray.
kernel void volume_render_fwd_kernel(CF sigmaRaw [[buffer(0)]], CF rgbRaw [[buffer(1)]], CF delta [[buffer(2)]], CF bg [[buffer(3)]], DF color [[buffer(4)]],
                                     DF acc [[buffer(5)]], KI rays [[buffer(6)]], KI samples [[buffer(7)]], KI ldSigma [[buffer(8)]], KI ldRgb [[buffer(9)]],
                                     MGT_IDS) {
    MGT_GRID_STRIDE(r, rays) {
        float T = 1.0f, A = 0.0f, C[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < samples; i++) {
            const ulong s = r * samples + i;
            float sigma, c[3];
            mgt_field_sample(sigmaRaw + s * ldSigma, rgbRaw + s * ldRgb, sigma, c);
            const float alpha = 1.0f - precise::exp(-sigma * delta[s]);
            const float w = T * alpha;
            for (int a = 0; a < 3; a++) C[a] += w * c[a];
            A += w;
            T *= 1.0f - alpha;
        }
        for (int a = 0; a < 3; a++) color[r * 3 + a] = C[a] + bg[r * 3 + a] * (1.0f - A);
        acc[r] = A;
    }
}

// Backward of volume_render_fwd_kernel through suffix sums: dC/dsigma_i = delta_i (T_{i+1} c_i - (Ctot - Cpre_i)), dA/dsigma_i = delta_i (T_{i+1} - (Atot - Apre_i)).
// sigmaRaw, rgbRaw, delta, bg: as the forward, read; dColor: [rays, 3] f32 read; dAcc: [rays] f32 read; dSigmaRaw: [rays * samples, ldSigma] f32 write (column 0 only); dRgbRaw: [rays * samples, ldRgb] f32 write (columns from 3 zero); rays, samples, ldSigma, ldRgb: as the forward.
// Launch: 1D over rays, any grid size, 256 threads per threadgroup; one thread per ray.
// The background enters as -bg * dA/dsigma; dSigmaRaw = g * sigma passes the gradient straight through the clamp at 15.
kernel void volume_render_bwd_kernel(CF sigmaRaw [[buffer(0)]], CF rgbRaw [[buffer(1)]], CF delta [[buffer(2)]], CF bg [[buffer(3)]], CF dColor [[buffer(4)]],
                                     CF dAcc [[buffer(5)]], DF dSigmaRaw [[buffer(6)]], DF dRgbRaw [[buffer(7)]], KI rays [[buffer(8)]], KI samples [[buffer(9)]],
                                     KI ldSigma [[buffer(10)]], KI ldRgb [[buffer(11)]], MGT_IDS) {
    MGT_GRID_STRIDE(r, rays) {
        float T = 1.0f, A = 0.0f, C[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < samples; i++) {
            const ulong s = r * samples + i;
            float sigma, c[3];
            mgt_field_sample(sigmaRaw + s * ldSigma, rgbRaw + s * ldRgb, sigma, c);
            const float alpha = 1.0f - precise::exp(-sigma * delta[s]);
            const float w = T * alpha;
            for (int a = 0; a < 3; a++) C[a] += w * c[a];
            A += w;
            T *= 1.0f - alpha;
        }
        const float dc[3] = {dColor[r * 3], dColor[r * 3 + 1], dColor[r * 3 + 2]};
        const float b[3] = {bg[r * 3], bg[r * 3 + 1], bg[r * 3 + 2]};
        const float da = dAcc[r];
        float Tp = 1.0f, Ap = 0.0f, Cp[3] = {0.0f, 0.0f, 0.0f};
        for (int i = 0; i < samples; i++) {
            const ulong s = r * samples + i;
            float sigma, c[3];
            mgt_field_sample(sigmaRaw + s * ldSigma, rgbRaw + s * ldRgb, sigma, c);
            const float alpha = 1.0f - precise::exp(-sigma * delta[s]);
            const float w = Tp * alpha;
            for (int a = 0; a < 3; a++) Cp[a] += w * c[a];
            Ap += w;
            Tp *= 1.0f - alpha;
            const float dA = delta[s] * (Tp - (A - Ap));
            float g = da * dA;
            for (int a = 0; a < 3; a++) {
                const float dC = delta[s] * (Tp * c[a] - (C[a] - Cp[a]));
                g += dc[a] * (dC - b[a] * dA);
                dRgbRaw[s * ldRgb + a] = dc[a] * w * c[a] * (1.0f - c[a]);
            }
            for (int a = 3; a < ldRgb; a++) dRgbRaw[s * ldRgb + a] = 0.0f;
            dSigmaRaw[s * ldSigma] = g * sigma;
        }
    }
}

// Photometric loss against straight-alpha targets composited on bg: mean squared color error over 3 * rays plus alphaWeight times the mean squared opacity error; writes the gradients and each ray's share of the loss.
// color: [rays, 3] f32 read; acc: [rays] f32 read; target: [rays, 4] f32 read (straight RGB, alpha); bg: [rays, 3] f32 read; dColor: [rays, 3] f32 write; dAcc: [rays] f32 write; loss: [rays] f32 write; rays: ray count; alphaWeight: opacity term weight.
// Launch: 1D over rays, any grid size, 256 threads per threadgroup.
kernel void volume_loss_kernel(CF color [[buffer(0)]], CF acc [[buffer(1)]], CF target [[buffer(2)]], CF bg [[buffer(3)]], DF dColor [[buffer(4)]],
                               DF dAcc [[buffer(5)]], DF loss [[buffer(6)]], KI rays [[buffer(7)]], KF alphaWeight [[buffer(8)]], MGT_IDS) {
    const float inv3 = 1.0f / (3.0f * (float)rays), inv = 1.0f / (float)rays;
    MGT_GRID_STRIDE(r, rays) {
        const float a = target[r * 4 + 3];
        float l = 0.0f;
        for (int c = 0; c < 3; c++) {
            const float e = color[r * 3 + c] - (target[r * 4 + c] * a + bg[r * 3 + c] * (1.0f - a));
            dColor[r * 3 + c] = 2.0f * e * inv3;
            l += e * e * inv3;
        }
        const float ea = acc[r] - a;
        dAcc[r] = 2.0f * alphaWeight * ea * inv;
        loss[r] = l + alphaWeight * ea * ea * inv;
    }
}
