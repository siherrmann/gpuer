#include <metal_stdlib>
using namespace metal;

#ifndef MGT_ERF_DEFINED
#define MGT_ERF_DEFINED
// MSL has no erf. Abramowitz & Stegun 7.1.26, |error| < 1.5e-7.
inline float mgt_erf(float x) {
    float s = x < 0.0f ? -1.0f : 1.0f;
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-a * a);
    return s * y;
}
#endif

// Forward declarations of the RoPE helpers defined in rope.metal, so earlier concatenated files can call them.
inline void mg_rope_pairwise_op(device float* q, device float* k, int nHeads, int nKVHeads, int headDim, int rotaryDim, int pos, float theta, uint id, uint threadsPerGrid);
inline void mg_rope_neox_op(device float* q, device float* k, int nHeads, int nKVHeads, int headDim, int rotaryDim, int pos, float theta, uint id, uint threadsPerGrid, device float* kCache, int kCacheMaxSeqLen, int kCacheTokenPos, int kCacheWindowSize, bool kCacheCircular);
inline void mg_rope_2d_spatial_op(device float* q, device float* k, int nHeads, int nKVHeads, int headDim, int rotaryDim, int pos, int spatialH, int spatialW, float theta, uint id);

#ifndef M_PI_F
#define M_PI_F 3.14159265358979323846f
#endif

// Decodes a raw IEEE-754 binary16 bit pattern (GGUF block scales) to f32.
// val: binary16 bit pattern.
// Per-thread helper, no launch geometry.
inline float mg_half_to_float(ushort val) {
    return (float)as_type<half>(val);
}

// Dequantizes one weight of a Q4_K super-block (144 bytes, 256 weights).
// sbPtr: super-block bytes read; inSb: weight index 0..255 inside the super-block.
// Per-thread helper, no launch geometry.
inline float mg_q4k_weight(device const uchar* sbPtr, int inSb) {
    ushort d_u16 = (ushort)sbPtr[0] | ((ushort)sbPtr[1] << 8);
    ushort m_u16 = (ushort)sbPtr[2] | ((ushort)sbPtr[3] << 8);
    float d = mg_half_to_float(d_u16);
    float dmin = mg_half_to_float(m_u16);
    device const uchar* scales = sbPtr + 4;
    device const uchar* qs = sbPtr + 16;

    int b = inSb / 32; // 0..7 (Block index)
    int l = inSb % 32; // 0..31 (Lane index)

    float sc, m_val;
    if (b < 4) {
        sc = d * (float)(scales[b] & 0x3F);
        m_val = dmin * (float)(scales[4 + b] & 0x3F);
    } else {
        int j = b - 4;
        sc = d * (float)((scales[8 + j] & 0x0F) | ((scales[j] >> 2) & 0x30));
        m_val = dmin * (float)((scales[8 + j] >> 4) | ((scales[4 + j] >> 2) & 0x30));
    }

    int pair = b / 2; // 0..3 (32-byte chunk of qs)
    uchar qByte = qs[pair * 32 + l];
    uchar q = ((b % 2) == 0) ? (qByte & 0x0F) : (qByte >> 4);
    return (float)q * sc - m_val;
}

// Dequantizes one weight of a Q6_K super-block (210 bytes, 256 weights).
// sbPtr: super-block bytes read; inSb: weight index 0..255 inside the super-block.
// Per-thread helper, no launch geometry.
inline float mg_q6k_weight(device const uchar* sbPtr, int inSb) {
    device const uchar* ql = sbPtr;
    device const uchar* qh = sbPtr + 128;
    device const int8_t* scales = (device const int8_t*)(sbPtr + 192);
    ushort d_u16 = (ushort)sbPtr[208] | ((ushort)sbPtr[209] << 8);
    float d = mg_half_to_float(d_u16);

    int n = (inSb / 128) * 128;
    int rem = inSb % 128;
    int group32 = rem / 32;
    int lane = rem % 32;

    int ql_off = n / 2;
    int qh_off = n / 4;
    int sc_off = n / 16;
    int is = sc_off + lane / 16;

    int q = 0;
    int sc_idx = 0;
    if (group32 == 0) {
        q = (int)((ql[ql_off + lane] & 0x0F) | (((qh[qh_off + lane] >> 0) & 3) << 4)) - 32;
        sc_idx = is + 0;
    } else if (group32 == 1) {
        q = (int)((ql[ql_off + lane + 32] & 0x0F) | (((qh[qh_off + lane] >> 2) & 3) << 4)) - 32;
        sc_idx = is + 2;
    } else if (group32 == 2) {
        q = (int)((ql[ql_off + lane] >> 4) | (((qh[qh_off + lane] >> 4) & 3) << 4)) - 32;
        sc_idx = is + 4;
    } else {
        q = (int)((ql[ql_off + lane + 32] >> 4) | (((qh[qh_off + lane] >> 6) & 3) << 4)) - 32;
        sc_idx = is + 6;
    }
    return d * (float)scales[sc_idx] * (float)q;
}

// Dequantizes one weight of a Q5_K super-block (176 bytes, 256 weights).
// sbPtr: super-block bytes read; inSb: weight index 0..255 inside the super-block.
// Per-thread helper, no launch geometry.
inline float mg_q5k_weight(device const uchar* sbPtr, int inSb) {
    ushort d_u16 = (ushort)sbPtr[0] | ((ushort)sbPtr[1] << 8);
    ushort m_u16 = (ushort)sbPtr[2] | ((ushort)sbPtr[3] << 8);
    float d = mg_half_to_float(d_u16);
    float dmin = mg_half_to_float(m_u16);
    device const uchar* scales = sbPtr + 4;
    device const uchar* qh = sbPtr + 16;
    device const uchar* qs = sbPtr + 48;

    int b = inSb / 32; // 0..7
    int l = inSb % 32; // 0..31

    float sc, m_val;
    if (b < 4) {
        sc = d * (float)(scales[b] & 0x3F);
        m_val = dmin * (float)(scales[4 + b] & 0x3F);
    } else {
        int j = b - 4;
        sc = d * (float)((scales[8 + j] & 0x0F) | ((scales[j] >> 2) & 0x30));
        m_val = dmin * (float)((scales[8 + j] >> 4) | ((scales[4 + j] >> 2) & 0x30));
    }

    int qsBlock = b / 2;
    int offset = qsBlock * 32 + l;
    uchar qByte = qs[offset];
    uchar hByte = qh[l];
    int q = ((b % 2) == 0) ? ((int)(qByte & 0x0F) | (((int)((hByte >> b) & 1)) << 4))
                           : ((int)(qByte >> 4)    | (((int)((hByte >> b) & 1)) << 4));
    return (float)q * sc - m_val;
}


// Axis (0 T, 1 H, 2 W) that frequency i of a three-axis rotation takes its position from: T H W T H W ... until an axis has all its frequencies, then T.
// i: frequency index; pairsH, pairsW: frequencies of the H and the W axis (both 0 = everything on axis 0).
// Per-thread helper, no launch geometry.
inline uint mg_rope_axis(uint i, uint pairsH, uint pairsW) {
    const uint m = i % 3u;
    return (m == 1u && i < 3u * pairsH) ? 1u : (m == 2u && i < 3u * pairsW) ? 2u : 0u;
}
