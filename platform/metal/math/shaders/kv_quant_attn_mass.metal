#include <metal_stdlib>
using namespace metal;

// attn_block_mass for a quantized K cache (q8_0 / q4_1 blocks of 32 values, dequantized per float4 as consumed): the dot-product overloads and the two kernels.
// Needs mg_attn_blk_* / mg_attn_dequant4 of kv_quant.metal and the body of attn_mass.metal, hence the file name (alphabetical concatenation order, sources.go).

// Dot product of the query with key row `row` of a quantized K cache.
// sq: query, hd/4 float4; kc: quantized cache; row: key row index; hd: head dim (multiple of 32).
// Per-thread helper, no launch geometry.
template <typename BLK>
inline float mg_am_dot_q(threadgroup const float4* sq, device const BLK* kc, ulong row, uint hd) {
    device const BLK* b = kc + row * (ulong)(hd / 32u);
    float a = 0.0f;
    for (uint d = 0; d < hd / 4u; d++) a += dot(sq[d], mg_attn_dequant4(b + (d >> 3), (int)((d & 7u) * 4u)));
    return a;
}

// q8_0 overload of mg_am_dot used by MG_ATTN_MASS_DEFINE_KERNEL: forwards to mg_am_dot_q.
// sq: query, hd/4 float4; kc: q8_0 K cache; row: key row index; hd: head dim (multiple of 32).
// Per-thread helper, no launch geometry.
inline float mg_am_dot(threadgroup const float4* sq, device const mg_attn_blk_q8_0* kc, ulong row, uint hd) { return mg_am_dot_q(sq, kc, row, hd); }

// q4_1 overload of mg_am_dot used by MG_ATTN_MASS_DEFINE_KERNEL: forwards to mg_am_dot_q.
// sq: query, hd/4 float4; kc: q4_1 K cache; row: key row index; hd: head dim (multiple of 32).
// Per-thread helper, no launch geometry.
inline float mg_am_dot(threadgroup const float4* sq, device const mg_attn_blk_q4_1* kc, ulong row, uint hd) { return mg_am_dot_q(sq, kc, row, hd); }

MG_ATTN_MASS_DEFINE_KERNEL(attn_block_mass_q8_0_kernel, mg_attn_blk_q8_0)
MG_ATTN_MASS_DEFINE_KERNEL(attn_block_mass_q4_1_kernel, mg_attn_blk_q4_1)
