#ifndef KV_CACHE_CU
#define KV_CACHE_CU

#include "common.cu"

// Resolves the store slot: the absolute token position, or its modulo windowSize when the layer uses a circular sliding-window ring. Single source of the wraparound formula for all K/V cache writers.
// tokenPos: absolute position; windowSize: ring length; circular: ring mode.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ int mg_kv_cache_slot_pos(int tokenPos, int windowSize, bool circular) {
    if (windowSize > 0 && circular) {
        return tokenPos % windowSize;
    }
    return tokenPos;
}

// Float index of (head h, dim d) at the resolved store slot of a [heads, maxSeqLen, headDim] KV cache, or -1 when it does not fit; ring mode (windowSize > 0 and circular) strides heads by windowSize.
// h: head; d: dim; headDim: head width; tokenPos: absolute position; maxSeqLen: cache length; windowSize: ring length; circular: ring mode.
// Per-thread helper, no launch geometry.
__device__ __forceinline__ long long mg_kv_cache_slot_offset(
    int h, int d, int headDim, int tokenPos, int maxSeqLen, int windowSize, bool circular
) {
    int storePos = (windowSize > 0 && circular) ? (tokenPos % windowSize) : tokenPos;
    // Ring mode (circular && windowSize>0): windowSize is the ring length R; heads stride by R slots.
    int headStride = maxSeqLen;
    if (windowSize > 0 && circular) {
        headStride = windowSize;
    } else if (storePos >= maxSeqLen) {
        return -1;
    }
    return ((long long)h * (long long)headStride + (long long)storePos) * (long long)headDim + (long long)d;
}

// Stores one token's K/V rows (nKVHeads * headDim floats each) at the resolved slot; flags bit0 = circular ring, in which case windowSize is the ring length and the per-head stride.
// k, v: [nKVHeads, headDim] f32 read; keyCache, valueCache: [nKVHeads, maxSeqLen, headDim] f32 write (either may be null); nKVHeads, headDim: shape; tokenPos: absolute position; maxSeqLen: cache length; windowSize: ring length; flags: bit0 = circular; id, totalThreads: thread index and grid width.
// Per-thread helper, no launch geometry. totalThreads == 0: one thread per element (id < nKVHeads * headDim); otherwise grid-stride copy. Scalar copies, so no alignment assumption on the pointers.
__device__ __forceinline__ void mg_kv_cache_store_advanced(
    const float* k,
    const float* v,
    float* keyCache,
    float* valueCache,
    int nKVHeads,
    int headDim,
    int tokenPos,
    int maxSeqLen,
    int windowSize,
    unsigned int flags,
    unsigned int id,
    unsigned int totalThreads
) {
    bool circular = (flags & 1) != 0;
    int storePos = mg_kv_cache_slot_pos(tokenPos, windowSize, circular);
    // Ring mode: windowSize is the ring length R; heads are strided by R slots.
    if (windowSize > 0 && circular) maxSeqLen = windowSize;
    if (storePos >= maxSeqLen) return;

    unsigned int totalElements = (unsigned int)(nKVHeads * headDim);
    unsigned int stride = (totalThreads == 0) ? totalElements + 1u : totalThreads;
    for (unsigned int i = id; i < totalElements; i += stride) {
        int h = (int)i / headDim;
        int d = (int)i % headDim;
        size_t cacheOffset = ((size_t)h * (size_t)maxSeqLen + (size_t)storePos) * (size_t)headDim + (size_t)d;
        if (keyCache) keyCache[cacheOffset] = k[i];
        if (valueCache) valueCache[cacheOffset] = v[i];
    }
}

#define MG_KV_STORE_BATCHED_DECODE 2u

// Rows of mg_kv_store_rows whose loads are issued before their stores.
#define MG_KV_STORE_ROWS 2

// The multi-row modes of kv_store_kernel: every thread copies its own elements (e = id, id + total, ...) of every row,
// MG_KV_STORE_ROWS rows at a time with their loads ahead of the stores. A thread keeps an element for all rows and
// stores them in row order, so where two rows hit the same slot (a ring shorter than the tile) the later row still
// wins, as in the row-by-row copy. Scalar copies, so no alignment assumption on the pointers.
// k, v, keyCache, valueCache, state, seqPos: as kv_store_kernel; nKVHeads, headDim: shape; tokenPos, maxSeqLen, windowSize, flags, activeBatch: from kv_store_kernel's prologue; id, total: thread index and grid width.
// Per-thread helper, launch as kv_store_kernel.
// Row modes: flags & MG_KV_STORE_BATCHED_DECODE maps row bt to sequence bt / state[13] (region stride state[12]) at
// position seqPos[bt] (tree verification: slot seqPos[activeBatch + bt]; a negative position is padding and stores
// nothing); otherwise row b goes to position tokenPos + b of the one sequence.
__device__ __forceinline__ void mg_kv_store_rows(
    const float* k, const float* v, float* keyCache, float* valueCache,
    const unsigned int* state, int nKVHeads, int headDim, int tokenPos, int maxSeqLen, int windowSize, unsigned int flags,
    const int* seqPos, int activeBatch, unsigned int id, unsigned int total
) {
    const bool batched = (flags & MG_KV_STORE_BATCHED_DECODE) != 0u;
    const bool ring = windowSize > 0 && (flags & 1u) != 0u;
    const int headStride = ring ? windowSize : maxSeqLen;
    const size_t perSeqStride = (batched && state) ? (size_t)state[12] : 0;
    int T = (batched && state) ? (int)state[13] : 1;
    if (T < 1) T = 1;
    const bool tree = batched && seqPos && state && state[14] != 0u;
    const unsigned int rowElems = (unsigned int)(nKVHeads * headDim);
    const unsigned int stride = total > 0u ? total : 1u;

    for (int bt0 = 0; bt0 < activeBatch; bt0 += MG_KV_STORE_ROWS) {
        // Cache offset of each row's element 0 at its slot, -1 where the row stores nothing.
        long long base[MG_KV_STORE_ROWS];
#pragma unroll
        for (int r = 0; r < MG_KV_STORE_ROWS; r++) {
            const int bt = bt0 + r;
            base[r] = -1;
            if (bt >= activeBatch) continue;
            int pos = tokenPos + bt;
            if (batched) {
                pos = seqPos ? (tree ? seqPos[activeBatch + bt] : seqPos[bt]) : tokenPos;
                if (seqPos && pos < 0) continue;
            }
            const int slot = mg_kv_cache_slot_pos(pos, windowSize, ring);
            if (slot >= headStride) continue;
            base[r] = (long long)((size_t)(bt / T) * perSeqStride) + (long long)slot * (long long)headDim;
        }
        for (unsigned int e = id; e < rowElems; e += stride) {
            const int h = (int)e / headDim;
            const long long eOff = (long long)h * (long long)headStride * (long long)headDim + (long long)((int)e - h * headDim);
            float kx[MG_KV_STORE_ROWS], vx[MG_KV_STORE_ROWS];
#pragma unroll
            for (int r = 0; r < MG_KV_STORE_ROWS; r++) {
                // only a row that stores is read: k and v may end at the last such row
                const size_t src = (size_t)(bt0 + r) * (size_t)rowElems + e;
                kx[r] = base[r] >= 0 ? k[src] : 0.0f;
                vx[r] = base[r] >= 0 ? v[src] : 0.0f;
            }
#pragma unroll
            for (int r = 0; r < MG_KV_STORE_ROWS; r++) {
                if (base[r] < 0) continue;
                if (keyCache) keyCache[base[r] + eOff] = kx[r];
                if (valueCache) valueCache[base[r] + eOff] = vx[r];
            }
        }
    }
}

// Stores the current token's K/V rows into the KV cache. flags bit0 = circular SWA ring, bit1 = batched decode (B sequences, each into its own KV region of stride state[12] floats; row bt belongs to sequence bt / state[13]); the store position is seqPos[row] when bound, else state[0]. Tree verification (state[14] != 0) stores at slot seqPos[activeBatch + row]. Scalars are device pointers (compiled-plan binding), so this is also the ICB entry.
// k, v: [activeBatch, nKVHeads, headDim] f32 read; keyCache, valueCache: [nKVHeads, maxSeqLen, headDim] f32 write (sequence-0 per-layer base; either may be null); state: u32 (0 = tokenPos, 1 = maxSeqLen, 3 = activeBatch, 12 = per-sequence stride, 13 = T, 14 = tree flag) or null; pNKVHeads, pHeadDim: shape; pWindowSize: ring length (0 = none, f32); pFlags: store flags; seqPos: [activeBatch] i32 positions or null.
// Launch: 1D, any grid size, 256 threads per block; id = global thread index, totalThreads = grid width.
extern "C" __global__ void kv_store_kernel(
    const float* k,
    const float* v,
    float* keyCache,
    float* valueCache,
    const unsigned int* state,
    const unsigned int* pNKVHeads,
    const unsigned int* pHeadDim,
    const float* pWindowSize,
    const unsigned int* pFlags,
    const int* seqPos
) {
    unsigned int nKVHeads = *pNKVHeads;
    unsigned int headDim = *pHeadDim;
    unsigned int flags = *pFlags;
    unsigned int id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int totalThreads = gridDim.x * blockDim.x;
    int tokenPos = state ? (int)state[0] : 0;
    int maxSeqLen = state ? (int)state[1] : 4096;
    int activeBatch = state ? (int)state[3] : 1;
    int winSize = (int)(*pWindowSize);
    if (activeBatch <= 1) {
        mg_kv_cache_store_advanced(k, v, keyCache, valueCache, (int)nKVHeads, (int)headDim, tokenPos, maxSeqLen, winSize, flags, id, totalThreads);
    } else {
        mg_kv_store_rows(k, v, keyCache, valueCache, state, (int)nKVHeads, (int)headDim, tokenPos, maxSeqLen, winSize, flags,
                         seqPos, activeBatch, id, totalThreads);
    }
}

// Tree-verification KV compaction: moves the K/V rows of each row's accepted path from their scratch slots to the contiguous slots the next step expects. Each thread owns a fixed (head, dim) element and applies the moves in order; dst slot j is never the source of a later move, so reading before overwriting is safe.
// kv: f32 KV pool read/write; table: [regions, 5] i64 {float offset in the row's KV block, kv heads, head dim, slots per head, ring length (0 = linear)}; moves: [rows, 1 + 2 * maxMoves] i32 (move count, then (src slot, dst slot) pairs in path order); maxMoves: moves per row; perSeqFloats: float count of one row's KV block.
// Launch: 2D, (regions, rows) blocks of 256 threads; blockIdx.x = region (one per layer and plane), blockIdx.y = row.
extern "C" __global__ void kv_tree_compact_kernel(
    float* kv, const long long* table, const int* moves,
    int maxMoves, unsigned long long perSeqFloats
) {
    const long long* ent = table + (size_t)blockIdx.x * 5u;
    const int row = (int)blockIdx.y;
    const int* mv = moves + (size_t)row * (size_t)(1 + 2 * maxMoves);
    const int nMoves = mv[0];
    if (nMoves <= 0) return;
    const size_t off = (size_t)ent[0];
    const int nKV = (int)ent[1];
    const int hd = (int)ent[2];
    const size_t headSlots = (size_t)ent[3];
    const int ring = (int)ent[4];
    float* base = kv + (size_t)row * (size_t)perSeqFloats + off;
    const int total = nKV * hd;
    for (int idx = (int)threadIdx.x; idx < total; idx += (int)blockDim.x) {
        const int h = idx / hd;
        const int d = idx - h * hd;
        float* head = base + (size_t)h * headSlots * (size_t)hd + (size_t)d;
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
// Launch: 2D, (regions, rows) blocks of 256 threads; blockIdx.x = region, blockIdx.y = row.
extern "C" __global__ void kv_tree_compact_quant_kernel(
    unsigned int* kv, const long long* table, const int* moves,
    int maxMoves, unsigned long long perSeqFloats, int blockBytes
) {
    const long long* ent = table + (size_t)blockIdx.x * 5u;
    const int row = (int)blockIdx.y;
    const int* mv = moves + (size_t)row * (size_t)(1 + 2 * maxMoves);
    const int nMoves = mv[0];
    if (nMoves <= 0) return;
    const size_t wordsPerBlock = (size_t)blockBytes / 4u;
    const size_t off = ((size_t)ent[0] / 32u) * wordsPerBlock;
    const int nKV = (int)ent[1];
    const size_t rowWords = ((size_t)ent[2] / 32u) * wordsPerBlock;
    const size_t headSlots = (size_t)ent[3];
    const int ring = (int)ent[4];
    unsigned int* base = kv + (size_t)row * ((size_t)(perSeqFloats / 32u) * wordsPerBlock) + off;
    const int total = nKV * (int)rowWords;
    for (int idx = (int)threadIdx.x; idx < total; idx += (int)blockDim.x) {
        const int h = idx / (int)rowWords;
        const int w = idx - h * (int)rowWords;
        unsigned int* head = base + (size_t)h * headSlots * rowWords + (size_t)w;
        for (int j = 0; j < nMoves; j++) {
            int src = mv[1 + 2 * j];
            int dst = mv[2 + 2 * j];
            if (src == dst) continue;
            if (ring > 0) { src %= ring; dst %= ring; }
            head[(size_t)dst * rowWords] = head[(size_t)src * rowWords];
        }
    }
}


#define MG_KV_SHIFT_MAX_HD 1024

// Rotates the K vectors of a KV-pool region forward by delta positions, in place, in the pool format. K stored post-RoPE at position p becomes K at p + delta by one more rotation (NeoX pairs i with i + hd/2, interleaved pairs 2i with 2i + 1; arithmetic mirrors rope.hip); q8_0 vectors are re-quantised (scale = amax / 127, round half away from zero). backend.KShiftParams.
// base: byte pointer to one layer K plane (one sequence region), read/write; slot0: first slot to rotate; n: consecutive slots; headStrideVecs: vectors between the first slots of consecutive heads; hd: head dim; rot: rotary dim (<= hd); neox: 1 = NeoX pairing, 0 = interleaved; theta: RoPE base; delta: positions to rotate forward (may be negative); fmt: 0 = fp32, 1 = q8_0 (36-byte blocks of 32 values: fp32 scale + 32 int8).
// Launch: 2D, (n, heads) blocks of 256 threads; blockIdx.x = slot, blockIdx.y = head.
extern "C" __global__ void kv_shift_k_kernel(
    unsigned char* base,
    int slot0,
    int n,
    int headStrideVecs,
    int hd,
    int rot,
    int neox,
    float theta,
    int delta,
    int fmt
) {
    __shared__ float v[MG_KV_SHIFT_MAX_HD];
    const int slot = blockIdx.x;
    const int head = blockIdx.y;
    if (slot >= n) return;
    const long long vecBytes = (fmt == 0) ? (long long)hd * 4 : (long long)(hd / 32) * 36;
    unsigned char* p = base + ((long long)head * headStrideVecs + slot0 + slot) * vecBytes;
    const int tid = threadIdx.x;

    for (int i = tid; i < hd; i += blockDim.x) {
        if (fmt == 0) {
            v[i] = ((const float*)p)[i];
        } else {
            const unsigned char* blk = p + (long long)(i / 32) * 36;
            const float scale = *(const float*)blk;
            v[i] = (float)((const signed char*)(blk + 4))[i % 32] * scale;
        }
    }
    __syncthreads();

    const int half = rot / 2;
    const int halfHead = hd / 2;
    for (int i = tid; i < half; i += blockDim.x) {
        const float freq = (float)delta / powf(theta, (float)(2 * i) / (float)rot);
        const float c = cosf(freq);
        const float s = sinf(freq);
        const int a = neox ? i : 2 * i;
        const int b = neox ? i + halfHead : 2 * i + 1;
        const float x = v[a];
        const float y = v[b];
        v[a] = x * c - y * s;
        v[b] = x * s + y * c;
    }
    __syncthreads();

    if (fmt == 0) {
        for (int i = tid; i < hd; i += blockDim.x) ((float*)p)[i] = v[i];
        return;
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    for (int b = warp; b < hd / 32; b += nwarps) {
        const float val = v[b * 32 + lane];
        float amax = fabsf(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off, 32));
        const float scale = amax / 127.0f;
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int q = (int)roundf(val * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        unsigned char* blk = p + (long long)b * 36;
        ((signed char*)(blk + 4))[lane] = (signed char)q;
        if (lane == 0) *(float*)blk = scale;
    }
}

#endif // KV_CACHE_CU
