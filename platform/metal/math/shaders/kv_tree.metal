#include <metal_stdlib>
using namespace metal;

// Tree-verification KV compaction: moves the K/V rows of each row's accepted path from their scratch slots to the contiguous slots the next step expects. Each thread owns a fixed (head, dim) element and applies the moves in order; dst slot j is never the source of a later move, so reading before overwriting is safe.
// kv: f32 KV pool read/write; table: [regions, 5] i64 {float offset in the row's KV block, kv heads, head dim, slots per head, ring length (0 = linear)}; moves: [rows, 1 + 2 * maxMoves] i32 (move count, then (src slot, dst slot) pairs in path order); maxMoves: moves per row; perSeqFloats: float count of one row's KV block.
// Launch: 2D, (regions, rows) threadgroups of 256 threads; tgid.x = region (one per layer and plane), tgid.y = row.
kernel void kv_tree_compact_kernel(
    device float* kv [[buffer(0)]],
    device const long* table [[buffer(1)]],
    device const int* moves [[buffer(2)]],
    constant int& maxMoves [[buffer(3)]],
    constant ulong& perSeqFloats [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]],
    uint2 tgSize__v [[threads_per_threadgroup]]
) { const uint tid = tid__v.x; const uint tgSize = tgSize__v.x;
    device const long* ent = table + (size_t)tgid.x * 5u;
    const int row = (int)tgid.y;
    device const int* mv = moves + (size_t)row * (size_t)(1 + 2 * maxMoves);
    const int nMoves = mv[0];
    if (nMoves <= 0) return;
    const size_t off = (size_t)ent[0];
    const int nKV = (int)ent[1];
    const int hd = (int)ent[2];
    const size_t headSlots = (size_t)ent[3];
    const int ring = (int)ent[4];
    device float* base = kv + (size_t)row * (size_t)perSeqFloats + off;
    const int total = nKV * hd;
    for (int idx = (int)tid; idx < total; idx += (int)tgSize) {
        const int h = idx / hd;
        const int d = idx - h * hd;
        device float* head = base + (size_t)h * headSlots * (size_t)hd + (size_t)d;
        for (int j = 0; j < nMoves; j++) {
            int src = mv[1 + 2 * j];
            int dst = mv[2 + 2 * j];
            if (src == dst) continue;
            if (ring > 0) { src %= ring; dst %= ring; }
            head[(size_t)dst * (size_t)hd] = head[(size_t)src * (size_t)hd];
        }
    }
}

// Quantized-pool variant of kv_tree_compact_kernel: the table still holds FLOAT offsets and slot geometry (float offset f maps to word offset f / 32 * blockBytes / 4, every row of a head is hd / 32 blocks); 4-byte words are copied.
// kv: quantized KV pool as u32 words, read/write; table: [regions, 5] i64 {float offset in the row's KV block, kv heads, head dim, slots per head, ring length (0 = linear)}; moves: [rows, 1 + 2 * maxMoves] i32 (move count, then (src slot, dst slot) pairs); maxMoves: moves per row; perSeqFloats: float count of one row's KV block; blockBytes: bytes per 32-value quant block.
// Launch: 2D, (regions, rows) threadgroups of 256 threads; tgid.x = region, tgid.y = row.
kernel void kv_tree_compact_quant_kernel(
    device uint* kv [[buffer(0)]],
    device const long* table [[buffer(1)]],
    device const int* moves [[buffer(2)]],
    constant int& maxMoves [[buffer(3)]],
    constant ulong& perSeqFloats [[buffer(4)]],
    constant int& blockBytes [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]],
    uint2 tgSize__v [[threads_per_threadgroup]]
) { const uint tid = tid__v.x; const uint tgSize = tgSize__v.x;
    device const long* ent = table + (size_t)tgid.x * 5u;
    const int row = (int)tgid.y;
    device const int* mv = moves + (size_t)row * (size_t)(1 + 2 * maxMoves);
    const int nMoves = mv[0];
    if (nMoves <= 0) return;
    const size_t wordsPerBlock = (size_t)blockBytes / 4u;
    const size_t off = ((size_t)ent[0] / 32u) * wordsPerBlock;
    const int nKV = (int)ent[1];
    const size_t rowWords = ((size_t)ent[2] / 32u) * wordsPerBlock;
    const size_t headSlots = (size_t)ent[3];
    const int ring = (int)ent[4];
    device uint* base = kv + (size_t)row * ((size_t)(perSeqFloats / 32u) * wordsPerBlock) + off;
    const int total = nKV * (int)rowWords;
    for (int idx = (int)tid; idx < total; idx += (int)tgSize) {
        const int h = idx / (int)rowWords;
        const int w = idx - h * (int)rowWords;
        device uint* head = base + (size_t)h * headSlots * rowWords + (size_t)w;
        for (int j = 0; j < nMoves; j++) {
            int src = mv[1 + 2 * j];
            int dst = mv[2 + 2 * j];
            if (src == dst) continue;
            if (ring > 0) { src %= ring; dst %= ring; }
            head[(size_t)dst * rowWords] = head[(size_t)src * rowWords];
        }
    }
}
