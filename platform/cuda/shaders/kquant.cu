#ifndef KQUANT_CU
#define KQUANT_CU

#include "common.cu"

// Lanes of the virtual simdgroup every kquant GEMV reduces over; the lane-to-slice mapping of each trait is 32-lane by construction, so wave32 and wave64 (two groups per wave, width-32 shuffles) give identical results.
#define MG_KQUANT_SG 32
// Largest batch column count (M) of the batched GEMVs; larger batches are clamped.
#define MG_KQUANT_GEMV_BATCH_MAXM 16

// Sum across one 32-lane virtual simdgroup; the total is valid in lane 0.
// v: per-lane partial value.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_kq_sum32(float v) {
    for (int off = MG_KQUANT_SG / 2; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off, MG_KQUANT_SG);
    }
    return v;
}

// Sum of the four components of a float4.
// a: input vector.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_kq_sum4(float4 a) { return a.x + a.y + a.z + a.w; }

// Dot product of two 4-element float arrays.
// a, b: [4] f32 read.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_kq_dot4(const float* a, const float* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

// Reads a half stored at a 2-byte aligned address and widens it to float.
// p: address of the half.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_kq_half_at(const unsigned char* p) {
    return mg_half_to_float(*(const unsigned short*)p);
}

// Q4_0 GEMV trait: block = half d | 16 nibble bytes (element j = low nibble of byte j, j+16 = high nibble), 18 B per 32 elements, 2 lanes per block; quants are only 2-byte aligned, so read as uint16.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; stage(xb, il, s): stages one block of activations; frag(blk, il): loads a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q4_0 {
    static constexpr int ELEMS = 32;
    static constexpr int BYTES = 18;
    static constexpr int LANES = 2;
    struct Stage { float yl[16]; float sumy; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float* yb = xb + 8u * il;
        s.sumy = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 8u; i += 2u) {
            float a = yb[i + 0u], b = yb[i + 1u];
            float c = yb[i + 16u], e = yb[i + 17u];
            s.sumy += a + b + c + e;
            s.yl[i + 0u] = a;
            s.yl[i + 1u] = b / 256.0f;
            s.yl[i + 8u] = c / 16.0f;
            s.yl[i + 9u] = e / 4096.0f;
        }
    }
    // Block stride is 18 B, so the quants are only 2-byte aligned: read uint16.
    struct Frag { float d; unsigned short q[4]; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        Frag f;
        f.d = mg_kq_half_at(blk);
        const unsigned short* qs = (const unsigned short*)(blk + 2 + 8u * il);
        f.q[0] = qs[0];
        f.q[1] = qs[1];
        f.q[2] = qs[2];
        f.q[3] = qs[3];
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned q = (unsigned)f.q[i];
            a0 += s.yl[2 * i + 0] * (float)(q & 0x000Fu);
            a1 += s.yl[2 * i + 1] * (float)(q & 0x0F00u);
            a2 += s.yl[2 * i + 8] * (float)(q & 0x00F0u);
            a3 += s.yl[2 * i + 9] * (float)(q & 0xF000u);
        }
        return f.d * (s.sumy * -8.0f + a0 + a1 + a2 + a3);
    }
    __device__ __forceinline__ static float blockdot(const unsigned char* blk, Stage& s, unsigned il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// Q4_1 GEMV trait: block = half d, half m | 16 nibble bytes, w = d*q + m, 20 B per 32 elements, 2 lanes per block; the 20 B stride keeps blocks 4-byte aligned (d, m one 32-bit load, a lane's quants two). Same lane mapping and nibble-scaling trick as Q4_0.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; stage(xb, il, s): stages one block of activations; frag(blk, il): loads a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q4_1 {
    static constexpr int ELEMS = 32;
    static constexpr int BYTES = 20;
    static constexpr int LANES = 2;
    struct Stage { float yl[16]; float sumy; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float* yb = xb + 8u * il;
        s.sumy = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 8u; i += 2u) {
            float a = yb[i + 0u], b = yb[i + 1u];
            float c = yb[i + 16u], e = yb[i + 17u];
            s.sumy += a + b + c + e;
            s.yl[i + 0u] = a;
            s.yl[i + 1u] = b / 256.0f;
            s.yl[i + 8u] = c / 16.0f;
            s.yl[i + 9u] = e / 4096.0f;
        }
    }
    struct Frag { float d, m; unsigned q[2]; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        Frag f;
        unsigned dm = *(const unsigned*)blk;
        f.d = mg_half_to_float((unsigned short)(dm & 0xFFFFu));
        f.m = mg_half_to_float((unsigned short)(dm >> 16));
        const unsigned* qs = (const unsigned*)(blk + 4 + 8u * il);
        f.q[0] = qs[0];
        f.q[1] = qs[1];
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned q = (f.q[i >> 1] >> (16u * (unsigned)(i & 1))) & 0xFFFFu;
            a0 += s.yl[2 * i + 0] * (float)(q & 0x000Fu);
            a1 += s.yl[2 * i + 1] * (float)(q & 0x0F00u);
            a2 += s.yl[2 * i + 8] * (float)(q & 0x00F0u);
            a3 += s.yl[2 * i + 9] * (float)(q & 0xF000u);
        }
        return f.d * (a0 + a1 + a2 + a3) + f.m * s.sumy;
    }
    __device__ __forceinline__ static float blockdot(const unsigned char* blk, Stage& s, unsigned il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// Q8_0 GEMV trait: block = half d | 32 int8, 34 B per 32 elements, 4 lanes per block; the quants sit at 2 mod 4, so they are read bytewise.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; stage(xb, il, s): stages one block of activations; frag(blk, il): loads a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q8_0 {
    static constexpr int ELEMS = 32;
    static constexpr int BYTES = 34;
    static constexpr int LANES = 4;
    struct Stage { float yl[8]; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float* yb = xb + 8u * il;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) s.yl[i] = yb[i];
    }
    // 34 B stride: quants sit at 2 mod 4, so byte reads (a vector load would be misaligned).
    struct Frag { float d; signed char q[8]; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        Frag f;
        f.d = mg_kq_half_at(blk);
        const signed char* qs = (const signed char*)(blk + 2 + 8u * il);
#pragma unroll
        for (int i = 0; i < 8; ++i) f.q[i] = qs[i];
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float q = (float)f.q[0] * s.yl[0] + (float)f.q[1] * s.yl[1]
                + (float)f.q[2] * s.yl[2] + (float)f.q[3] * s.yl[3]
                + (float)f.q[4] * s.yl[4] + (float)f.q[5] * s.yl[5]
                + (float)f.q[6] * s.yl[6] + (float)f.q[7] * s.yl[7];
        return q * f.d;
    }
    __device__ __forceinline__ static float blockdot(const unsigned char* blk, Stage& s, unsigned il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// PQ2_0 (Prism ternary g128) GEMV trait: block = half d | 32 B of 2-bit codes, weight j = (((qs[j/4] >> ((j%4)*2)) & 3) - 1) * d (00 = -1, 01 = 0, 10 = +1, 11 = +2), 34 B per 128 elements, 16 lanes per block with 8 weights (one uint16 of codes) each.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; stage(xb, il, s): stages one block of activations; frag(blk, il): loads a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_pq2_0 {
    static constexpr int ELEMS = 128;
    static constexpr int BYTES = 34;
    static constexpr int LANES = 16;
    struct Stage { float yl[8]; float sumy; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        const float4* yb = (const float4*)(xb + 8u * il);
        float4 a = yb[0], b = yb[1];
        s.yl[0] = a.x; s.yl[1] = a.y; s.yl[2] = a.z; s.yl[3] = a.w;
        s.yl[4] = b.x; s.yl[5] = b.y; s.yl[6] = b.z; s.yl[7] = b.w;
        s.sumy = (a.x + a.y) + (a.z + a.w) + ((b.x + b.y) + (b.z + b.w));
    }
    struct Frag { float d; unsigned short q; };
    __device__ __forceinline__ static Frag frag(const unsigned char* blk, unsigned il) {
        Frag f;
        f.d = mg_kq_half_at(blk);
        f.q = ((const unsigned short*)(blk + 2))[il];
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            a0 += (float)((f.q >> (2 * j)) & 3u) * s.yl[j];
            a1 += (float)((f.q >> (2 * j + 2)) & 3u) * s.yl[j + 1];
        }
        return f.d * (a0 + a1 - s.sumy);
    }
    __device__ __forceinline__ static float blockdot(const unsigned char* blk, Stage& s, unsigned il) {
        Frag f = frag(blk, il);
        return apply(f, s);
    }
};

// Per-lane scales and mins (d and dmin already applied) of the four sub-blocks (A, B, C, D) = {2iq, 2iq+1, 4+2iq, 5+2iq} that a Q4_K/Q5_K lane covers.
struct mg_q4k_sc { float scA, mA, scB, mB, scC, mC, scD, mD; };

// Decodes the get_scale_min_k4 6-bit packed scales and mins of a Q4_K/Q5_K block for lane group iq.
// scales: [12] bytes of packed scales/mins; d, dmin: block super-scales; iq: 0 or 1 (which half of the block's sub-blocks).
// Per-thread helper, no launch geometry.
__device__ __forceinline__ mg_q4k_sc mg_q4k_lane_scales(const unsigned char* scales, float d, float dmin, unsigned iq) {
    unsigned g0 = iq << 1;
    unsigned jj = iq << 1;
    mg_q4k_sc r;
    r.scA = d    * (float)(scales[g0]     & 0x3F);
    r.mA  = dmin * (float)(scales[g0 + 4] & 0x3F);
    r.scB = d    * (float)(scales[g0 + 1] & 0x3F);
    r.mB  = dmin * (float)(scales[g0 + 5] & 0x3F);
    r.scC = d    * (float)((scales[jj + 8] & 0x0F) | ((scales[jj]     >> 2) & 0x30));
    r.mC  = dmin * (float)((scales[jj + 8] >> 4)   | ((scales[jj + 4] >> 2) & 0x30));
    r.scD = d    * (float)((scales[jj + 9] & 0x0F) | ((scales[jj + 1] >> 2) & 0x30));
    r.mD  = dmin * (float)((scales[jj + 9] >> 4)   | ((scales[jj + 5] >> 2) & 0x30));
    return r;
}

// Activations staged for one Q4_K/Q5_K lane: yl and yh hold the 32 values of the four sub-block groups, sumy their four partial sums.
struct mg_kq_stage {
    float yl[16];
    float yh[16];
    float sumy[4];
};

// Loads four consecutive floats as one float4.
// p: 16-byte aligned address.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float4 mg_kq_load4(const float* p) { return *(const float4*)p; }

// Stages a Q4_K/Q5_K lane's 32 activations (groups at offsets 0, 32, 128, 160 of its 8-wide slot) and their partial sums.
// xb: [256] f32 activations of the block; it: lane index within the block (0..7); s: staged output.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ void mg_kq_stage_fill(const float* xb, unsigned it, mg_kq_stage& s) {
    unsigned iq = it >> 2, ir = it & 3;
    const float* y4 = xb + (iq << 6) + (ir << 3);
    float4 a0 = mg_kq_load4(y4);
    float4 a1 = mg_kq_load4(y4 + 4u);
    float4 b0 = mg_kq_load4(y4 + 32u);
    float4 b1 = mg_kq_load4(y4 + 36u);
    float4 c0 = mg_kq_load4(y4 + 128u);
    float4 c1 = mg_kq_load4(y4 + 132u);
    float4 e0 = mg_kq_load4(y4 + 160u);
    float4 e1 = mg_kq_load4(y4 + 164u);
    s.yl[0] = a0.x; s.yl[1] = a0.y; s.yl[2] = a0.z; s.yl[3] = a0.w;
    s.yl[4] = a1.x; s.yl[5] = a1.y; s.yl[6] = a1.z; s.yl[7] = a1.w;
    s.yl[8] = b0.x; s.yl[9] = b0.y; s.yl[10] = b0.z; s.yl[11] = b0.w;
    s.yl[12] = b1.x; s.yl[13] = b1.y; s.yl[14] = b1.z; s.yl[15] = b1.w;
    s.yh[0] = c0.x; s.yh[1] = c0.y; s.yh[2] = c0.z; s.yh[3] = c0.w;
    s.yh[4] = c1.x; s.yh[5] = c1.y; s.yh[6] = c1.z; s.yh[7] = c1.w;
    s.yh[8] = e0.x; s.yh[9] = e0.y; s.yh[10] = e0.z; s.yh[11] = e0.w;
    s.yh[12] = e1.x; s.yh[13] = e1.y; s.yh[14] = e1.z; s.yh[15] = e1.w;
    s.sumy[0] = mg_kq_sum4(a0) + mg_kq_sum4(a1);
    s.sumy[1] = mg_kq_sum4(b0) + mg_kq_sum4(b1);
    s.sumy[2] = mg_kq_sum4(c0) + mg_kq_sum4(c1);
    s.sumy[3] = mg_kq_sum4(e0) + mg_kq_sum4(e1);
}

// llama.cpp deferred-shift Q4_K core: nibbles are masked without shifting (left scaled by 1, 256, 16, 4096) and the scaling is undone once per group, then the mins are subtracted.
// sc: lane scales and mins; q1v, q2v: the lane's two 8-byte quant slices; yl, yh: [16] staged activations; sumy: [4] activation partial sums.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ float mg_q4k_deferred_fma(const mg_q4k_sc& sc, uint2 q1v, uint2 q2v,
                                                      const float* yl, const float* yh,
                                                      const float* sumy) {
    unsigned w1[4] = { q1v.x & 0xFFFFu, q1v.x >> 16, q1v.y & 0xFFFFu, q1v.y >> 16 };
    unsigned w2[4] = { q2v.x & 0xFFFFu, q2v.x >> 16, q2v.y & 0xFFFFu, q2v.y >> 16 };
    float acc1x = 0.0f, acc1y = 0.0f, acc1z = 0.0f, acc1w = 0.0f;
    float acc2x = 0.0f, acc2y = 0.0f, acc2z = 0.0f, acc2w = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
        unsigned a = w1[i];
        unsigned b = w2[i];
        acc1x += yl[2u * i + 0u] * (float)(a & 0x000Fu);
        acc1y += yl[2u * i + 1u] * (float)(a & 0x0F00u);
        acc1z += yl[2u * i + 8u] * (float)(a & 0x00F0u);
        acc1w += yl[2u * i + 9u] * (float)(a & 0xF000u);
        acc2x += yh[2u * i + 0u] * (float)(b & 0x000Fu);
        acc2y += yh[2u * i + 1u] * (float)(b & 0x0F00u);
        acc2z += yh[2u * i + 8u] * (float)(b & 0x00F0u);
        acc2w += yh[2u * i + 9u] * (float)(b & 0xF000u);
    }
    const float inv256 = 1.0f / 256.0f;
    const float inv16  = 1.0f / 16.0f;
    float s = (acc1x + acc1y * inv256) * sc.scA
            + (acc1z + acc1w * inv256) * sc.scB * inv16
            + (acc2x + acc2y * inv256) * sc.scC
            + (acc2z + acc2w * inv256) * sc.scD * inv16;
    s -= sumy[0] * sc.mA + sumy[1] * sc.mB + sumy[2] * sc.mC + sumy[3] * sc.mD;
    return s;
}

// Q4_K GEMV trait: block = half d, dmin | 12 B 6-bit scales/mins | 128 B nibbles, 144 B per 256 elements, 8 lanes per block.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; stage(xb, il, s): stages one block of activations; frag(blk, il): loads a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q4_K {
    static constexpr int ELEMS = 256;
    static constexpr int BYTES = 144;
    static constexpr int LANES = 8;
    typedef mg_kq_stage Stage;
    __device__ __forceinline__ static void stage(const float* xb, unsigned it, Stage& s) {
        mg_kq_stage_fill(xb, it, s);
    }
    struct Frag { mg_q4k_sc sc; uint2 q1, q2; };
    __device__ __forceinline__ static Frag frag(const unsigned char* sb, unsigned it) {
        Frag f;
        const unsigned short* dh = (const unsigned short*)sb;
        unsigned iq = it >> 2, ir = it & 3;
        f.sc = mg_q4k_lane_scales(sb + 4, mg_half_to_float(dh[0]), mg_half_to_float(dh[1]), iq);
        const unsigned char* q = sb + 16 + (iq << 5) + (ir << 3);
        f.q1 = *(const uint2*)q;
        f.q2 = *(const uint2*)(q + 64);
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        return mg_q4k_deferred_fma(f.sc, f.q1, f.q2, s.yl, s.yh, s.sumy);
    }
    __device__ __forceinline__ static float blockdot(const unsigned char* sb, Stage& s, unsigned it) {
        Frag f = frag(sb, it);
        return apply(f, s);
    }
};

// Q5_K GEMV trait: Q4_K geometry (176 B per 256 elements, 12 B scales, 128 B nibbles) plus a 5th bit per value in qh[32] (bit s of qh[l] for sub-block s, element l). The 5th-bit selectors are held as masks and masked in place (left scaled by 2^bit); hp folds the per-block correction 16/2^bit.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; stage(xb, il, s): stages one block of activations; frag(blk, il): loads a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q5_K {
    static constexpr int ELEMS = 256;
    static constexpr int BYTES = 176;
    static constexpr int LANES = 8;
    typedef mg_kq_stage Stage;
    __device__ __forceinline__ static void stage(const float* xb, unsigned it, Stage& s) {
        mg_kq_stage_fill(xb, it, s);
    }
    struct Frag { mg_q4k_sc sc; uint2 pa, pb, ph; unsigned mA, mB, mC, mD; float hp; };
    __device__ __forceinline__ static Frag frag(const unsigned char* sb, unsigned it) {
        Frag f;
        const unsigned short* dh = (const unsigned short*)sb;
        unsigned iq = it >> 2, ir = it & 3;
        f.sc = mg_q4k_lane_scales(sb + 4, mg_half_to_float(dh[0]), mg_half_to_float(dh[1]), iq);
        f.ph = *(const uint2*)(sb + 16 + (ir << 3));
        f.pa = *(const uint2*)(sb + 48 + (iq << 5) + (ir << 3));
        f.pb = *(const uint2*)(sb + 48 + ((2u + iq) << 5) + (ir << 3));
        f.mA = 1u << (iq << 1);
        f.mB = f.mA << 1;
        f.mC = f.mA << 4;
        f.mD = f.mA << 5;
        f.hp = (iq == 0u) ? 1.0f : 0.25f;
        return f;
    }
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        unsigned wa[2] = { f.pa.x, f.pa.y };
        unsigned wb[2] = { f.pb.x, f.pb.y };
        unsigned wh[2] = { f.ph.x, f.ph.y };
        float nA = 0.0f, nB = 0.0f, nC = 0.0f, nD = 0.0f;
        float hA = 0.0f, hB = 0.0f, hC = 0.0f, hD = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < 2u; ++k) {
            unsigned a = wa[k], b = wb[k], h = wh[k];
#pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                unsigned i  = (k << 2) + j;
                unsigned sh = j << 3;
                unsigned ab = a >> sh;
                unsigned bb = b >> sh;
                unsigned hb = h >> sh;
                float y0 = s.yl[i], y1 = s.yl[i + 8u];
                float y2 = s.yh[i], y3 = s.yh[i + 8u];
                nA += y0 * (float)(ab & 0x0Fu);
                nB += y1 * (float)(ab & 0xF0u);
                nC += y2 * (float)(bb & 0x0Fu);
                nD += y3 * (float)(bb & 0xF0u);
                hA += y0 * (float)(hb & f.mA);
                hB += y1 * (float)(hb & f.mB);
                hC += y2 * (float)(hb & f.mC);
                hD += y3 * (float)(hb & f.mD);
            }
        }
        const float inv16 = 1.0f / 16.0f;
        float r = (nA + hA * (16.0f * f.hp)) * f.sc.scA
                + (nB * inv16 + hB * (8.0f * f.hp)) * f.sc.scB
                + (nC + hC * f.hp) * f.sc.scC
                + (nD * inv16 + hD * (0.5f * f.hp)) * f.sc.scD;
        return r - (s.sumy[0] * f.sc.mA + s.sumy[1] * f.sc.mB
                  + s.sumy[2] * f.sc.mC + s.sumy[3] * f.sc.mD);
    }
    __device__ __forceinline__ static float blockdot(const unsigned char* sb, Stage& s, unsigned it) {
        Frag f = frag(sb, it);
        return apply(f, s);
    }
};

// Q6_K GEMV trait: block = 128 B ql | 64 B qh | 16 int8 scales | half d, 210 B per 256 elements in 16 sub-blocks, 6 bits per value (4 in ql, 2 in qh), no min; 8 lanes per block, each owning l = 4*il..4*il+3 in both halves; byte-aligned only, so scalar reads.
// ELEMS, BYTES, LANES: elements per block, bytes per block, lanes per block; stage(xb, il, s): stages one block of activations; frag(blk, il): loads a lane's weight slice; apply(frag, stage) / blockdot(blk, stage, il): lane partial dot, il = lane index within the block.
// Template argument Q of mg_gemv_unified and friends; no launch geometry.
struct mg_gemv_q6_K {
    static constexpr int ELEMS = 256;
    static constexpr int BYTES = 210;
    static constexpr int LANES = 8;
    struct Stage { float yv[8][4]; float sy[8]; };
    __device__ __forceinline__ static void stage(const float* xb, unsigned il, Stage& s) {
        unsigned base = il << 2;
#pragma unroll
        for (unsigned hb = 0; hb < 2u; ++hb) {
#pragma unroll
            for (unsigned t = 0; t < 4u; ++t) {
                const float* p = xb + (hb << 7) + (t << 5) + base;
                unsigned g = (hb << 2) + t;
                float v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
                s.yv[g][0] = v0; s.yv[g][1] = v1; s.yv[g][2] = v2; s.yv[g][3] = v3;
                s.sy[g] = v0 + v1 + v2 + v3;
            }
        }
    }
    // Holds BOTH halves: 4 low-nibble bytes, 4 paired bytes and 4 high-bit bytes per
    // half, plus the four scales with d folded in.
    struct Frag {
        unsigned A[2][4], B[2][4], H[2][4];
        float sc[2][4];
    };
    __device__ __forceinline__ static Frag frag(const unsigned char* sb, unsigned il) {
        Frag f;
        const unsigned char* ql = sb;
        const unsigned char* qh = sb + 128;
        const signed char* sc = (const signed char*)(sb + 192);
        float d = mg_kq_half_at(sb + 208);
        unsigned base = il << 2;
#pragma unroll
        for (unsigned hb = 0; hb < 2u; ++hb) {
            unsigned qlo = hb << 6;
            unsigned qho = hb << 5;
            unsigned is = (hb << 3) + (il >> 2);
#pragma unroll
            for (unsigned e = 0; e < 4u; ++e) {
                f.A[hb][e] = ql[qlo + base + e];
                f.B[hb][e] = ql[qlo + 32u + base + e];
                f.H[hb][e] = qh[qho + base + e];
            }
            f.sc[hb][0] = d * (float)sc[is + 0];
            f.sc[hb][1] = d * (float)sc[is + 2];
            f.sc[hb][2] = d * (float)sc[is + 4];
            f.sc[hb][3] = d * (float)sc[is + 6];
        }
        return f;
    }
    // The 6-bit value is assembled as an integer (low nibble | two high bits << 4) and converted once: one dot per group,
    // the -32 offset folded into the activation sum.
    __device__ __forceinline__ static float apply(const Frag& f, const Stage& s) {
        float acc = 0.0f;
#pragma unroll
        for (unsigned hb = 0; hb < 2u; ++hb) {
            float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                unsigned A = f.A[hb][e], B = f.B[hb][e], H = f.H[hb][e];
                q0[e] = (float)((A & 0x0Fu) | ((H << 4u) & 0x30u));
                q1[e] = (float)((B & 0x0Fu) | ((H << 2u) & 0x30u));
                q2[e] = (float)((A >> 4u) | (H & 0x30u));
                q3[e] = (float)((B >> 4u) | ((H >> 2u) & 0x30u));
            }
            unsigned g0 = hb << 2;
            acc += f.sc[hb][0] * (mg_kq_dot4(s.yv[g0 + 0u], q0) - 32.0f * s.sy[g0 + 0u]);
            acc += f.sc[hb][1] * (mg_kq_dot4(s.yv[g0 + 1u], q1) - 32.0f * s.sy[g0 + 1u]);
            acc += f.sc[hb][2] * (mg_kq_dot4(s.yv[g0 + 2u], q2) - 32.0f * s.sy[g0 + 2u]);
            acc += f.sc[hb][3] * (mg_kq_dot4(s.yv[g0 + 3u], q3) - 32.0f * s.sy[g0 + 3u]);
        }
        return acc;
    }
    __device__ __forceinline__ static float blockdot(const unsigned char* sb, Stage& s, unsigned il) {
        Frag f = frag(sb, il);
        return apply(f, s);
    }
};

// GEMV of NR rows for one 32-lane group: out[row] = dot(W[row], x) (+ residual[row]). Rows past outDim are clamped to the last valid row (duplicate work, not written); all byte offsets are size_t because weights can sit past 4 GB.
// x: [inDim] f32 read; w: quantised weight bytes [outDim, ceil(inDim/ELEMS)*BYTES]; out: [outDim] f32 write; residual: [outDim] f32 or null; inDim, outDim: matrix shape; firstRow: first row of this group; lane: lane 0..31.
// Launch: called by one 32-lane group; Q supplies the quant block traits.
template <typename Q, int NR>
__device__ __forceinline__ void mg_gemv_unified(const float* x, const unsigned char* w,
                                                float* out, const float* residual,
                                                int inDim, int outDim, int firstRow, unsigned lane) {
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const unsigned ix = lane / (unsigned)Q::LANES;
    const unsigned il = lane % (unsigned)Q::LANES;
    const int step = MG_KQUANT_SG / Q::LANES;

    const unsigned char* wr[NR];
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = firstRow + r;
        if (row > outDim - 1) row = outDim - 1;
        wr[r] = w + (size_t)row * rowStride;
        acc[r] = 0.0f;
    }

    for (int ib = (int)ix; ib < nb; ib += step) {
        typename Q::Stage st;
        Q::stage(x + (size_t)ib * (size_t)Q::ELEMS, il, st);
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r] += Q::blockdot(wr[r] + blkOff, st, il);
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        float tot = mg_kq_sum32(acc[r]);
        int row = firstRow + r;
        if (lane == 0u && row < outDim) out[row] = residual ? (tot + residual[row]) : tot;
    }
}

// Batched GEMV for MROWS columns (2 <= M <= 16): each weight block is decoded once into a Frag and reused across all columns, acc[NR][MROWS] stays in registers; columns past batchM are clamped onto the last real column and not written.
// x: [batchM, inDim] f32 read; w: quantised weight bytes; out: [batchM, outDim] f32 write; batchM: real column count; inDim, outDim: matrix shape; firstRow: first row of this group; lane: lane 0..31.
// Launch: called by one 32-lane group; Q supplies the quant block traits.
template <typename Q, int NR, int MROWS>
__device__ __forceinline__ void mg_gemv_batched_unified(const float* x, const unsigned char* w,
                                                        float* out, int batchM, int inDim,
                                                        int outDim, int firstRow, unsigned lane) {
    const int nb = (inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const unsigned ix = lane / (unsigned)Q::LANES;
    const unsigned il = lane % (unsigned)Q::LANES;
    const int step = MG_KQUANT_SG / Q::LANES;

    const unsigned char* wr[NR];
    float acc[NR][MROWS];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = firstRow + r;
        if (row > outDim - 1) row = outDim - 1;
        wr[r] = w + (size_t)row * rowStride;
#pragma unroll
        for (int m = 0; m < MROWS; ++m) acc[r][m] = 0.0f;
    }

    for (int ib = (int)ix; ib < nb; ib += step) {
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
        typename Q::Frag f[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) f[r] = Q::frag(wr[r] + blkOff, il);
#pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            int mc = m < batchM - 1 ? m : batchM - 1;
            typename Q::Stage st;
            Q::stage(x + (size_t)mc * (size_t)inDim + (size_t)ib * (size_t)Q::ELEMS, il, st);
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][m] += Q::apply(f[r], st);
        }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = firstRow + r;
#pragma unroll
        for (int m = 0; m < MROWS; ++m) {
            float tot = mg_kq_sum32(acc[r][m]);
            if (lane == 0u && row < outDim && m < batchM) {
                out[(size_t)m * (size_t)outDim + row] = tot;
            }
        }
    }
}

// Shared body of the gemv_<fmt> kernels: two virtual simdgroups per block, NR rows each; adds residual when non-null.
// x: [inDim] f32 read; w: quantised weight bytes; out: [outDim] f32 write; residual: [outDim] f32 or null; inDim, outDim: matrix shape.
// Launch: 1D, ceil(outDim / (2*NR)) blocks of 64 threads.
template <typename Q, int NR>
__device__ __forceinline__ void mg_gemv_entry(const float* x, const unsigned char* w, float* out,
                                              const float* residual, unsigned inDim, unsigned outDim) {
    unsigned simdGroupId = threadIdx.x / MG_KQUANT_SG;
    unsigned lane = threadIdx.x % MG_KQUANT_SG;
    int firstRow = (int)(blockIdx.x * (2u * (unsigned)NR) + simdGroupId * (unsigned)NR);
    if (firstRow >= (int)outDim) return;
    mg_gemv_unified<Q, NR>(x, w, out, residual, (int)inDim, (int)outDim, firstRow, lane);
}

// Shared body of the gemv_batched_<fmt> kernels: batched GEMV with batchM clamped to 1..16 and rounded up to the next of 1, 2, 3, 4, 6, 8, 12, 16 (surplus columns clamped and discarded).
// x: [batchM, inDim] f32 read; w: quantised weight bytes; out: [batchM, outDim] f32 write; batchM: column count; inDim, outDim: matrix shape.
// Launch: 1D, ceil(outDim / (2*NR)) blocks of 64 threads.
template <typename Q, int NR>
__device__ __forceinline__ void mg_gemv_batched_entry(const float* x, const unsigned char* w, float* out,
                                                      unsigned batchM, unsigned inDim, unsigned outDim) {
    unsigned simdGroupId = threadIdx.x / MG_KQUANT_SG;
    unsigned lane = threadIdx.x % MG_KQUANT_SG;
    int firstRow = (int)(blockIdx.x * (2u * (unsigned)NR) + simdGroupId * (unsigned)NR);
    if (firstRow >= (int)outDim) return;
    int M = (int)batchM; if (M < 1) M = 1; if (M > MG_KQUANT_GEMV_BATCH_MAXM) M = MG_KQUANT_GEMV_BATCH_MAXM;
    if (M <= 1) {
        mg_gemv_batched_unified<Q, NR, 1>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    } else if (M <= 2) {
        mg_gemv_batched_unified<Q, NR, 2>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    } else if (M <= 3) {
        mg_gemv_batched_unified<Q, NR, 3>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    } else if (M <= 4) {
        mg_gemv_batched_unified<Q, NR, 4>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    } else if (M <= 6) {
        mg_gemv_batched_unified<Q, NR, 6>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    } else if (M <= 8) {
        mg_gemv_batched_unified<Q, NR, 8>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    } else if (M <= 12) {
        mg_gemv_batched_unified<Q, NR, 12>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    } else {
        mg_gemv_batched_unified<Q, NR, 16>(x, w, out, M, (int)inDim, (int)outDim, firstRow, lane);
    }
}

// Instantiates NAME_kernel and NAME_icb_kernel for single-vector GEMV with quant traits TRAITS and NR rows per group. ICB twin: scalars are const T* p<Name>.
// inA: [inDim] f32 read; inB_bytes: quantised weight bytes; out: [outDim] f32 write; inDim, outDim: matrix shape.
// Launch: 1D, ceil(outDim / (2*NR)) blocks of 64 threads.
#define MG_KQUANT_DEFINE_GEMV_KERNEL(NAME, TRAITS, NR)                                      \
extern "C" __global__ void NAME##_kernel(                                              \
    const float* inA, const unsigned char* inB_bytes, float* out,                      \
    unsigned inDim, unsigned outDim) {                                                 \
    mg_gemv_entry<TRAITS, NR>(inA, inB_bytes, out, nullptr, inDim, outDim);            \
}                                                                                      \
extern "C" __global__ void NAME##_icb_kernel(                                          \
    const float* inA, const unsigned char* inB_bytes, float* out,                      \
    const unsigned* pInDim, const unsigned* pOutDim) {                                 \
    mg_gemv_entry<TRAITS, NR>(inA, inB_bytes, out, nullptr, *pInDim, *pOutDim);        \
}

MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q4_0, mg_gemv_q4_0, 4)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q4_1, mg_gemv_q4_1, 4)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_pq2_0, mg_gemv_pq2_0, 4)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q8_0, mg_gemv_q8_0, 4)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q4_K, mg_gemv_q4_K, 2)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q5_K, mg_gemv_q5_K, 2)
MG_KQUANT_DEFINE_GEMV_KERNEL(gemv_q6_K, mg_gemv_q6_K, 2)

// Three GEMVs sharing the input vector (Q/K/V projections) in one launch: row g of the concatenated output space belongs to matrix 0, 1 or 2; each segment length must be a multiple of NR.
// x: [inDim] f32 read; w0, w1, w2: quantised weight bytes; o0, o1, o2: [n0], [n1], [n2] f32 write; inDim: input width; n0, n1, n2: output rows per matrix.
// Launch: 1D, ceil((n0+n1+n2) / (2*NR)) blocks of 64 threads.
template <typename Q, int NR>
__device__ __forceinline__ void mg_gemv3_entry(
    const float* x, const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
    float* o0, float* o1, float* o2, unsigned inDim, unsigned n0, unsigned n1, unsigned n2
) {
    unsigned simdGroupId = threadIdx.x / MG_KQUANT_SG;
    unsigned lane = threadIdx.x % MG_KQUANT_SG;
    unsigned g = blockIdx.x * (2u * (unsigned)NR) + simdGroupId * (unsigned)NR;
    if (g >= n0 + n1 + n2) return;
    if (g < n0) {
        mg_gemv_unified<Q, NR>(x, w0, o0, nullptr, (int)inDim, (int)n0, (int)g, lane);
    } else if (g < n0 + n1) {
        mg_gemv_unified<Q, NR>(x, w1, o1, nullptr, (int)inDim, (int)n1, (int)(g - n0), lane);
    } else {
        mg_gemv_unified<Q, NR>(x, w2, o2, nullptr, (int)inDim, (int)n2, (int)(g - n0 - n1), lane);
    }
}

// Fused SwiGLU projections: out[row] = silu(Wg[row].x) * Wu[row].x in one launch.
// x: [inDim] f32 read; wg, wu: quantised gate / up weight bytes; out: [outDim] f32 write; inDim, outDim: matrix shape.
// Launch: 1D, ceil(outDim / (2*NR)) blocks of 64 threads.
template <typename Q, int NR>
__device__ __forceinline__ void mg_gemv_gateup_entry(
    const float* x, const unsigned char* wg, const unsigned char* wu, float* out, unsigned inDim, unsigned outDim
) {
    unsigned simdGroupId = threadIdx.x / MG_KQUANT_SG;
    unsigned lane = threadIdx.x % MG_KQUANT_SG;
    int firstRow = (int)(blockIdx.x * (2u * (unsigned)NR) + simdGroupId * (unsigned)NR);
    if (firstRow >= (int)outDim) return;
    const int nb = ((int)inDim + Q::ELEMS - 1) / Q::ELEMS;
    const size_t rowStride = (size_t)nb * (size_t)Q::BYTES;
    const unsigned ix = lane / (unsigned)Q::LANES;
    const unsigned il = lane % (unsigned)Q::LANES;
    const int step = MG_KQUANT_SG / Q::LANES;
    const unsigned char* rg[NR];
    const unsigned char* ru[NR];
    float ag[NR], au[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = firstRow + r;
        if (row > (int)outDim - 1) row = (int)outDim - 1;
        rg[r] = wg + (size_t)row * rowStride;
        ru[r] = wu + (size_t)row * rowStride;
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    for (int ib = (int)ix; ib < nb; ib += step) {
        typename Q::Stage st;
        Q::stage(x + (size_t)ib * (size_t)Q::ELEMS, il, st);
        const size_t blkOff = (size_t)ib * (size_t)Q::BYTES;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            ag[r] += Q::blockdot(rg[r] + blkOff, st, il);
            au[r] += Q::blockdot(ru[r] + blkOff, st, il);
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) {
        float g = mg_kq_sum32(ag[r]);
        float u = mg_kq_sum32(au[r]);
        int row = firstRow + r;
        if (lane == 0u && row < (int)outDim) out[row] = u * (g / (1.0f + expf(-g)));
    }
}

// Instantiates gemv_x3_<FMT>_kernel and gemv_gate_up_<FMT>_kernel plus their _icb_kernel twins (scalars as const T* p<Name>) for quant traits TRAITS with NR rows per group.
// Arguments: see mg_gemv3_entry and mg_gemv_gateup_entry.
// Launch: 1D, 64 threads per block, grid as the entry helpers.
#define MG_KQUANT_DEFINE_FUSED_KERNELS(FMT, TRAITS, NR)                                                          \
extern "C" __global__ void gemv_x3_##FMT##_kernel(                                                           \
    const float* x, const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,             \
    float* o0, float* o1, float* o2, unsigned inDim, unsigned n0, unsigned n1, unsigned n2) {              \
    mg_gemv3_entry<TRAITS, NR>(x, w0, w1, w2, o0, o1, o2, inDim, n0, n1, n2);                              \
}                                                                                                          \
extern "C" __global__ void gemv_x3_##FMT##_icb_kernel(                                                       \
    const float* x, const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,             \
    float* o0, float* o1, float* o2, const unsigned* pIn, const unsigned* pN0, const unsigned* pN1,        \
    const unsigned* pN2) {                                                                                 \
    mg_gemv3_entry<TRAITS, NR>(x, w0, w1, w2, o0, o1, o2, *pIn, *pN0, *pN1, *pN2);                         \
}                                                                                                          \
extern "C" __global__ void gemv_gate_up_##FMT##_kernel(                                                     \
    const float* x, const unsigned char* wg, const unsigned char* wu, float* out, unsigned inDim,          \
    unsigned outDim) {                                                                                     \
    mg_gemv_gateup_entry<TRAITS, NR>(x, wg, wu, out, inDim, outDim);                                       \
}                                                                                                          \
extern "C" __global__ void gemv_gate_up_##FMT##_icb_kernel(                                                 \
    const float* x, const unsigned char* wg, const unsigned char* wu, float* out, const unsigned* pIn,     \
    const unsigned* pOut) {                                                                                \
    mg_gemv_gateup_entry<TRAITS, NR>(x, wg, wu, out, *pIn, *pOut);                                         \
}

MG_KQUANT_DEFINE_FUSED_KERNELS(q4_1, mg_gemv_q4_1, 4)

// Q4_K GEMV with the residual add fused: out[row] = dot(W[row], inA) + residual[row] (out may alias residual).
// inA: [inDim] f32 read; inB_bytes: Q4_K weight bytes; out: [outDim] f32 write; residual: [outDim] f32 read; inDim, outDim: matrix shape.
// Launch: 1D, ceil(outDim / 4) blocks of 64 threads.
extern "C" __global__ void gemv_residual_q4_K_kernel(
    const float* inA, const unsigned char* inB_bytes, float* out, const float* residual,
    unsigned inDim, unsigned outDim) {
    mg_gemv_entry<mg_gemv_q4_K, 2>(inA, inB_bytes, out, residual, inDim, outDim);
}
// ICB twin of gemv_residual_q4_K_kernel. core/engine/compile binds every argument as a device pointer, so scalars are const T* p<Name>.
// inA, inB_bytes, out, residual: as the eager kernel; pInDim, pOutDim: inDim, outDim.
// Launch: as gemv_residual_q4_K_kernel.
extern "C" __global__ void gemv_residual_q4_K_icb_kernel(
    const float* inA, const unsigned char* inB_bytes, float* out, const float* residual,
    const unsigned* pInDim, const unsigned* pOutDim) {
    mg_gemv_entry<mg_gemv_q4_K, 2>(inA, inB_bytes, out, residual, *pInDim, *pOutDim);
}

// Instantiates NAME_kernel and NAME_icb_kernel for batched GEMV (M = 2..16 columns) with quant traits TRAITS and NR rows per group. ICB twin: scalars are const T* p<Name>.
// inA: [batchM, inDim] f32 read; inB_bytes: quantised weight bytes; out: [batchM, outDim] f32 write; batchM: column count; inDim, outDim: matrix shape.
// Launch: 1D, ceil(outDim / (2*NR)) blocks of 64 threads.
#define MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(NAME, TRAITS, NR)                               \
extern "C" __global__ void NAME##_kernel(                                              \
    const float* inA, const unsigned char* inB_bytes, float* out,                      \
    unsigned batchM, unsigned inDim, unsigned outDim) {                                \
    mg_gemv_batched_entry<TRAITS, NR>(inA, inB_bytes, out, batchM, inDim, outDim);     \
}                                                                                      \
extern "C" __global__ void NAME##_icb_kernel(                                          \
    const float* inA, const unsigned char* inB_bytes, float* out,                      \
    const unsigned* pBatchM, const unsigned* pInDim, const unsigned* pOutDim) {        \
    mg_gemv_batched_entry<TRAITS, NR>(inA, inB_bytes, out, *pBatchM, *pInDim, *pOutDim); \
}

MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q4_0, mg_gemv_q4_0, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q4_1, mg_gemv_q4_1, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_pq2_0, mg_gemv_pq2_0, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q8_0, mg_gemv_q8_0, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q4_K, mg_gemv_q4_K, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q5_K, mg_gemv_q5_K, 2)
MG_KQUANT_DEFINE_GEMV_BATCHED_KERNEL(gemv_batched_q6_K, mg_gemv_q6_K, 1)

#endif // KQUANT_CU
