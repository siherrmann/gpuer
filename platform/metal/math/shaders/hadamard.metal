#include <metal_stdlib>
using namespace metal;

#define MG_HAD_MAXBLOCK 1024
// Threads per threadgroup the transform is written for (the launch of hadamard_transform_kernel).
#define MG_HAD_THREADS 256

// Source index of element k of a row under the delta-net value-head permutation: the row is stored tiled as
// [hd, nk, rep] and read as [hd, rep, nk].
inline int mg_had_src(int k, bool doPerm, int hd, int nk, int rep) {
    if (!doPerm) return k;
    const int hdI = k % hd;
    const int r2 = k / hd;
    const int repI = r2 % rep;
    const int nkI = r2 / rep;
    return hdI + hd * (nkI + nk * repI);
}

// Walsh-Hadamard transform of block b of one row, block width 1 << N, in registers. Phase 1: thread t holds the E1
// consecutive elements t * E1 ..; the butterfly stages over the low bits run in registers, the next five (the lane bits)
// by simd_shuffle_xor. Phase 2, only when bits are left (blocks wider than 32 * E1): the block goes through threadgroup
// memory once, thread u takes the elements u + j * T2 and runs the remaining stages in registers. Every stage computes
// the same x + y / x - y of the same pairs in the same order as the classic in-place loop, so the result is the same.
// scale: 1 / sqrt(block); tid: thread in the MG_HAD_THREADS threadgroup; sh: [1 << N] threadgroup scratch.
template <int N>
inline void mg_hadamard_block(
    device const float* in, device float* out, device const float* signs, size_t base, int b,
    bool sBefore, bool sAfter, bool doPerm, int hd, int nk, int rep, float scale, uint tid, threadgroup float* sh
) {
    constexpr int BLK = 1 << N;
    constexpr int LE1 = N > 8 ? N - 8 : 0;
    constexpr int E1 = 1 << LE1;
    constexpr int T1 = BLK / E1;
    constexpr int P1 = N < LE1 + 5 ? N : LE1 + 5;
    constexpr int R = N - P1;
    constexpr int E2 = 1 << R;
    constexpr int T2 = BLK / E2;
    const uint lane = tid % 32;
    const int b0 = b * BLK;

    float v[E1];
    // Lanes of a partly used simdgroup still take part in the shuffles; their values are never read back.
    if ((int)tid < ((T1 + 31) & ~31)) {
        const bool active = (int)tid < T1;
        for (int e = 0; e < E1; ++e) {
            const int k = b0 + (int)tid * E1 + e;
            float x = active ? in[base + (size_t)mg_had_src(k, doPerm, hd, nk, rep)] : 0.0f;
            if (sBefore && active) x *= signs[k];
            v[e] = x;
        }
        for (int h = 1; h < E1; h <<= 1) {
            for (int e = 0; e < E1; ++e) {
                if ((e & h) == 0) {
                    const float x = v[e];
                    const float y = v[e + h];
                    v[e] = x + y;
                    v[e + h] = x - y;
                }
            }
        }
        for (uint m = 1; m < 32 && (int)m * E1 < BLK; m <<= 1) {
            for (int e = 0; e < E1; ++e) {
                const float p = simd_shuffle_xor(v[e], (ushort)m);
                v[e] = (lane & m) ? (p - v[e]) : (v[e] + p);
            }
        }
        if (R == 0) {
            if (active) {
                for (int e = 0; e < E1; ++e) {
                    const int k = b0 + (int)tid * E1 + e;
                    float x = v[e] * scale;
                    if (sAfter) x *= signs[k];
                    out[base + (size_t)k] = x;
                }
            }
        } else if (active) {
            for (int e = 0; e < E1; ++e) sh[(int)tid * E1 + e] = v[e];
        }
    }
    if (R == 0) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid >= T2) return;
    float w[E2];
    for (int j = 0; j < E2; ++j) w[j] = sh[(int)tid + j * T2];
    for (int h = 1; h < E2; h <<= 1) {
        for (int j = 0; j < E2; ++j) {
            if ((j & h) == 0) {
                const float x = w[j];
                const float y = w[j + h];
                w[j] = x + y;
                w[j + h] = x - y;
            }
        }
    }
    for (int j = 0; j < E2; ++j) {
        const int k = b0 + (int)tid + j * T2;
        float x = w[j] * scale;
        if (sAfter) x *= signs[k];
        out[base + (size_t)k] = x;
    }
}

// Blockwise normalized Walsh-Hadamard transform of activation rows, with optional sign flips and value-head permutation (eager launch).
// in, out: [rows, width] f32 (in may equal out only when perm == 0); signs: [width] f32; rows, width: matrix shape; block: transform width (power of two, <= MG_HAD_MAXBLOCK); mode: bit 0 = y = H(s*x), bit 1 = y = s*(H z); perm: hd | nk << 12 | rep << 22, 0 = none.
// Launch: (width / block, rows) threadgroups of MG_HAD_THREADS (256) threads; the block is transformed in registers (mg_hadamard_block).
// H[i][j] = (-1)^popcount(i & j) / sqrt(block). perm first reorders the row from the delta-net tiled layout [hd, nk, rep] to [hd, rep, nk].
kernel void hadamard_transform_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* signs [[buffer(2)]],
    constant uint32_t& rows [[buffer(3)]],
    constant uint32_t& width [[buffer(4)]],
    constant uint32_t& block [[buffer(5)]],
    constant uint32_t& mode [[buffer(6)]],
    constant uint32_t& perm [[buffer(7)]],
    uint2 groupPos [[threadgroup_position_in_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]]
) { const uint tid = tid__v.x;
    threadgroup float sh[MG_HAD_MAXBLOCK];
    const int b = (int)groupPos.x;
    const int row = (int)groupPos.y;
    const int blk = (int)block;
    // Threadgroup-uniform early exit (b, row, blk are the same for every thread), so the
    // barrier in mg_hadamard_block is never reached by only part of the group.
    if (blk <= 0 || blk > MG_HAD_MAXBLOCK || (blk & (blk - 1)) != 0 || row >= (int)rows || (b + 1) * blk > (int)width) return;
    const size_t base = (size_t)row * (size_t)width;
    const bool sBefore = (mode & 1u) != 0u;
    const bool sAfter = (mode & 2u) != 0u;
    const int hd = (int)(perm & 0xFFFu);
    const int nk = (int)((perm >> 12) & 0x3FFu);
    const int rep = (int)((perm >> 22) & 0x3FFu);
    const bool doPerm = perm != 0u && hd > 0 && nk > 0 && rep > 1;
    const float scale = 1.0f / sqrt((float)blk);
    switch (blk) {
        case 1:    mg_hadamard_block<0>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 2:    mg_hadamard_block<1>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 4:    mg_hadamard_block<2>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 8:    mg_hadamard_block<3>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 16:   mg_hadamard_block<4>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 32:   mg_hadamard_block<5>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 64:   mg_hadamard_block<6>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 128:  mg_hadamard_block<7>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 256:  mg_hadamard_block<8>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        case 512:  mg_hadamard_block<9>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
        default:   mg_hadamard_block<10>(in, out, signs, base, b, sBefore, sAfter, doPerm, hd, nk, rep, scale, tid, sh); break;
    }
}
