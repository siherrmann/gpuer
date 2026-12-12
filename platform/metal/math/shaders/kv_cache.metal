#include <metal_stdlib>
using namespace metal;

// Resolves the store slot: the absolute token position, or its modulo windowSize when the layer uses a circular sliding-window ring. Single source of the wraparound formula for all K/V cache writers.
// tokenPos: absolute position; windowSize: ring length; circular: ring mode.
// Per-thread helper, no launch geometry.
inline int mg_kv_cache_slot_pos(int tokenPos, int windowSize, bool circular) {
    if (windowSize > 0 && circular) {
        return tokenPos % windowSize;
    }
    return tokenPos;
}

// Float index of (head h, dim d) at the resolved store slot of a [heads, maxSeqLen, headDim] cache, or -1 when the position does not fit; ring mode strides heads by windowSize. Shared by the RoPE-fused K write and the QKV-norm-fused V write.
// h: head; d: dim; headDim: head width; tokenPos: absolute position; maxSeqLen: cache length; windowSize: ring length; circular: ring mode.
// Per-thread helper, no launch geometry.
inline long mg_kv_cache_slot_offset(int h, int d, int headDim, int tokenPos, int maxSeqLen, int windowSize, bool circular) {
    int storePos = mg_kv_cache_slot_pos(tokenPos, windowSize, circular);
    // Ring mode (windowSize > 0 && circular): windowSize is the ring length R,
    // per-head stride is R slots and every slot (< R) fits.
    int headStride = maxSeqLen;
    if (windowSize > 0 && circular) {
        headStride = windowSize;
    } else if (storePos >= maxSeqLen) {
        return -1;
    }
    return ((long)h * (long)headStride + (long)storePos) * (long)headDim + (long)d;
}

// Stores one token's K/V rows (nKVHeads * headDim floats each) at the resolved slot; flags bit0 = circular ring, in which case windowSize is the ring length and the per-head stride.
// k, v: [nKVHeads, headDim] f32 read; keyCache, valueCache: [nKVHeads, maxSeqLen, headDim] f32 write (either may be null); nKVHeads, headDim: shape; tokenPos: absolute position; maxSeqLen: cache length; windowSize: ring length; flags: bit0 = circular; id, totalThreads: thread index and grid width.
// Per-thread helper, no launch geometry. totalThreads == 0: one thread per element (id < nKVHeads * headDim); otherwise float4 grid-stride copy (headDim is a multiple of 4, so a group never crosses a head).
inline void mg_kv_cache_store_advanced(
    device const float* k,
    device const float* v,
    device float* keyCache,
    device float* valueCache,
    int nKVHeads,
    int headDim,
    int tokenPos,
    int maxSeqLen,
    int windowSize,
    uint flags,
    uint id,
    uint totalThreads = 0
) {
    bool circular = (flags & 1) != 0;
    int storePos = mg_kv_cache_slot_pos(tokenPos, windowSize, circular);
    // Ring mode: windowSize is the ring length R (per-head stride R, slot < R).
    int headStride = maxSeqLen;
    if (windowSize > 0 && circular) {
        headStride = windowSize;
    } else if (storePos >= maxSeqLen) {
        return;
    }

    int totalElements = nKVHeads * headDim;
    if (totalThreads == 0) {
        if (id < (uint)totalElements) {
            int h = id / headDim;
            int d = id % headDim;
            size_t cacheOffset = ((size_t)h * (size_t)headStride + (size_t)storePos) * (size_t)headDim + (size_t)d;
            if (keyCache) keyCache[cacheOffset] = k[id];
            if (valueCache) valueCache[cacheOffset] = v[id];
        }
    } else {
        // headDim is always a multiple of 4 for every shape this model uses
        // (same assumption as Round 67's mg_flash_decode_partial), so
        // totalElements = nKVHeads*headDim is too — a group of 4 consecutive
        // i's never crosses a head boundary, so their cache offsets are
        // always 4 consecutive floats too (d is the offset's linear last
        // term). Pure copy, so vectorizing is a straightforward 4x fewer
        // load/store instructions with no remainder handling needed.
        uint totalElements4 = (uint)totalElements / 4;
        device const float4* k4 = (device const float4*)k;
        device const float4* v4 = (device const float4*)v;
        for (uint i4 = id; i4 < totalElements4; i4 += totalThreads) {
            uint i = i4 * 4;
            int h = (int)i / headDim;
            int d = (int)i % headDim;
            size_t cacheOffset = ((size_t)h * (size_t)headStride + (size_t)storePos) * (size_t)headDim + (size_t)d;
            if (keyCache) *(device float4*)(keyCache + cacheOffset) = k4[i4];
            if (valueCache) *(device float4*)(valueCache + cacheOffset) = v4[i4];
        }
    }
}

// Copies the K/V rows of seqLen positions out of the cache into contiguous buffers (ring slot = pos % windowSize when windowSize > 0).
// keyCache, valueCache: [nKVHeads, maxSeqLen, headDim] f32 read; gatheredK, gatheredV: [seqLen, nKVHeads, headDim] f32 write (either may be null); nKVHeads, headDim: shape; startPos: first position; seqLen: positions to gather; maxSeqLen: cache length; windowSize: ring length (0 = linear); id: global thread index.
// Launch: 1D, seqLen * nKVHeads * headDim threads; no stride loop. Metal only, no current caller.
inline void mg_kv_cache_gather(
    device const float* keyCache,
    device const float* valueCache,
    device float* gatheredK,
    device float* gatheredV,
    int nKVHeads,
    int headDim,
    int startPos,
    int seqLen,
    int maxSeqLen,
    int windowSize,
    uint id
) {
    int totalPerStep = nKVHeads * headDim;
    int totalElements = seqLen * totalPerStep;
    if ((int)id >= totalElements) return;

    int s = (int)id / totalPerStep;
    int rem = (int)id % totalPerStep;
    int h = rem / headDim;
    int d = rem % headDim;

    int pos = startPos + s;
    int slot = (windowSize > 0) ? (pos % windowSize) : pos;
    size_t cacheOffset = ((size_t)h * (size_t)maxSeqLen + (size_t)slot) * (size_t)headDim + (size_t)d;

    if (gatheredK && keyCache) gatheredK[id] = keyCache[cacheOffset];
    if (gatheredV && valueCache) gatheredV[id] = valueCache[cacheOffset];
}

#define MG_KV_STORE_BATCHED_DECODE 2u

// Rows of mg_kv_store_rows whose loads are issued before their stores.
#define MG_KV_STORE_ROWS 2

// The multi-row modes of kv_store_kernel: every thread copies its own float4 elements (e4 = id, id + total, ...) of
// every row, MG_KV_STORE_ROWS rows at a time with their loads ahead of the stores (headDim is a multiple of 4, as for
// the single-row copy). The row-by-row float4 copy took 0.46 ms for a 512-row tile of 2 x 256-wide KV heads on the
// one threadgroup the compiler launches, this 0.36 ms; more rows per step cost registers, and at 4 the pipeline no
// longer takes the 1024 threads the compiler asks for wider KV rows. A thread keeps an element for all rows and stores
// them in row order, so where two rows hit the same slot (a ring shorter than the tile) the later row still wins, as
// in the row-by-row copy.
// Row modes: flags & MG_KV_STORE_BATCHED_DECODE maps row bt to sequence bt / state[13] (region stride state[12]) at
// position seqPos[bt] (tree verification: slot seqPos[activeBatch + bt]; a negative position is padding and stores
// nothing); otherwise row b goes to position tokenPos + b of the one sequence.
// Arguments as kv_store_kernel's after its prologue; id, total: thread index and grid width.
// Per-thread helper, launch as kv_store_kernel.
inline void mg_kv_store_rows(
    device const float* k, device const float* v, device float* keyCache, device float* valueCache,
    device const uint32_t* state, int nKVHeads, int headDim, int tokenPos, int maxSeqLen, int windowSize, uint flags,
    device const int* seqPos, int activeBatch, uint id, uint total
) {
    const bool batched = (flags & MG_KV_STORE_BATCHED_DECODE) != 0u;
    const bool ring = windowSize > 0 && (flags & 1u) != 0u;
    const int headStride = ring ? windowSize : maxSeqLen;
    const size_t perSeqStride = (batched && state) ? (size_t)state[12] : 0;
    int T = (batched && state) ? (int)state[13] : 1;
    if (T < 1) T = 1;
    const bool tree = batched && seqPos && state && state[14] != 0u;
    const int rowElems = nKVHeads * headDim;
    const uint stride = max(total, 1u);

    for (int bt0 = 0; bt0 < activeBatch; bt0 += MG_KV_STORE_ROWS) {
        // Cache offset of each row's element 0 at its slot, -1 where the row stores nothing.
        long base[MG_KV_STORE_ROWS];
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
            if (!ring && slot >= maxSeqLen) continue;
            base[r] = (long)((size_t)(bt / T) * perSeqStride) + (long)slot * (long)headDim;
        }
        for (uint e4 = id; e4 < (uint)rowElems / 4u; e4 += stride) {
            const int e = (int)e4 * 4;
            const int h = e / headDim;
            const long eOff = (long)h * (long)headStride * (long)headDim + (long)(e - h * headDim);
            float4 kx[MG_KV_STORE_ROWS], vx[MG_KV_STORE_ROWS];
#pragma unroll
            for (int r = 0; r < MG_KV_STORE_ROWS; r++) {
                const size_t src = (size_t)min(bt0 + r, activeBatch - 1) * (size_t)(rowElems / 4) + e4;
                kx[r] = ((device const float4*)k)[src];
                vx[r] = ((device const float4*)v)[src];
            }
#pragma unroll
            for (int r = 0; r < MG_KV_STORE_ROWS; r++) {
                if (base[r] < 0) continue;
                if (keyCache) *(device float4*)(keyCache + base[r] + eOff) = kx[r];
                if (valueCache) *(device float4*)(valueCache + base[r] + eOff) = vx[r];
            }
        }
    }
}

// Stores the current token's K/V rows into the KV cache (eager launch). flags bit0 = circular SWA ring, bit1 = batched decode (B sequences, each into its own KV region of stride state[12] floats; row bt belongs to sequence bt / state[13]); the store position is seqPos[row] when bound, else state[0]. Tree verification (state[14] != 0) stores at slot seqPos[activeBatch + row].
// k, v: [activeBatch, nKVHeads, headDim] f32 read; keyCache, valueCache: [nKVHeads, maxSeqLen, headDim] f32 write (sequence-0 per-layer base; either may be null); state: u32 (0 = tokenPos, 1 = maxSeqLen, 3 = activeBatch, 12 = per-sequence stride, 13 = T, 14 = tree flag) or null; nKVHeads, headDim: shape; windowSize: ring length (0 = none); flags: store flags; seqPos: [activeBatch] i32 positions or null.
// Launch: 1D, any grid size, 256 threads per threadgroup; id = global thread index, total = grid width.
kernel void kv_store_kernel(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device float* keyCache [[buffer(2)]],
    device float* valueCache [[buffer(3)]],
    device const uint32_t* state [[buffer(4)]],
    constant uint32_t& nKVHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant float& windowSize [[buffer(7)]],
    constant uint32_t& flags [[buffer(8)]],
    device const int* seqPos [[buffer(9)]],
    uint id [[thread_position_in_grid]],
    uint total [[threads_per_grid]]
) {
    int tokenPos = state ? (int)state[0] : 0;
    int maxSeqLen = state ? (int)state[1] : 4096;
    int activeBatch = state ? (int)state[3] : 1;
    int winSize = (int)windowSize;
    if (activeBatch <= 1) {
        mg_kv_cache_store_advanced(k, v, keyCache, valueCache, (int)nKVHeads, (int)headDim, tokenPos, maxSeqLen, winSize, flags, id, total);
    } else {
        mg_kv_store_rows(k, v, keyCache, valueCache, state, (int)nKVHeads, (int)headDim, tokenPos, maxSeqLen, winSize, flags,
                         seqPos, activeBatch, id, total);
    }
}


#define MG_KV_SHIFT_MAX_HD 1024

// Rotates the K vectors of a KV-pool region forward by delta positions, in place, in the pool format. K stored post-RoPE at position p becomes K at p + delta by one more rotation (NeoX pairs i with i + hd/2, interleaved pairs 2i with 2i + 1; arithmetic mirrors rope.metal); q8_0 vectors are re-quantised (scale = amax / 127, round half away from zero). backend.KShiftParams.
// base: byte pointer to one layer K plane (one sequence region), read/write; slot0: first slot to rotate; n: consecutive slots; headStrideVecs: vectors between the first slots of consecutive heads; hd: head dim; rot: rotary dim (<= hd); neox: 1 = NeoX pairing, 0 = interleaved; theta: RoPE base; delta: positions to rotate forward (may be negative); fmt: 0 = fp32, 1 = q8_0 (36-byte blocks of 32 values: fp32 scale + 32 int8).
// Launch: 2D, (n, heads) threadgroups of 256 threads; tgid.x = slot, tgid.y = head.
kernel void kv_shift_k_kernel(
    device uchar* base [[buffer(0)]],
    constant int& slot0 [[buffer(1)]],
    constant int& n [[buffer(2)]],
    constant int& headStrideVecs [[buffer(3)]],
    constant int& hd [[buffer(4)]],
    constant int& rot [[buffer(5)]],
    constant int& neox [[buffer(6)]],
    constant float& theta [[buffer(7)]],
    constant int& delta [[buffer(8)]],
    constant int& fmt [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid__v [[thread_position_in_threadgroup]],
    uint2 tgSize__v [[threads_per_threadgroup]]
) { const uint tid = tid__v.x; const uint tgSize = tgSize__v.x;
    threadgroup float v[MG_KV_SHIFT_MAX_HD];
    const int slot = (int)tgid.x;
    const int head = (int)tgid.y;
    if (slot >= n) return;
    const long vecBytes = (fmt == 0) ? (long)hd * 4 : (long)(hd / 32) * 36;
    device uchar* p = base + ((long)head * headStrideVecs + slot0 + slot) * vecBytes;

    for (int i = (int)tid; i < hd; i += (int)tgSize) {
        if (fmt == 0) {
            v[i] = ((device const float*)p)[i];
        } else {
            device const uchar* blk = p + (long)(i / 32) * 36;
            const float scale = *(device const float*)blk;
            v[i] = (float)((device const char*)(blk + 4))[i % 32] * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int halfRot = rot / 2;
    const int halfHead = hd / 2;
    for (int i = (int)tid; i < halfRot; i += (int)tgSize) {
        const float freq = (float)delta / precise::pow(theta, (float)(2 * i) / (float)rot);
        const float c = precise::cos(freq);
        const float s = precise::sin(freq);
        const int a = neox ? i : 2 * i;
        const int b = neox ? i + halfHead : 2 * i + 1;
        const float x = v[a];
        const float y = v[b];
        v[a] = x * c - y * s;
        v[b] = x * s + y * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (fmt == 0) {
        for (int i = (int)tid; i < hd; i += (int)tgSize) ((device float*)p)[i] = v[i];
        return;
    }
    const int lane = (int)(tid & 31u);
    const int warp = (int)(tid >> 5);
    const int nwarps = (int)(tgSize >> 5);
    for (int b = warp; b < hd / 32; b += nwarps) {
        const float val = v[b * 32 + lane];
        float amax = fabs(val);
        for (int off = 16; off > 0; off >>= 1) amax = fmax(amax, simd_shuffle_xor(amax, (ushort)off));
        const float scale = amax / 127.0f;
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        int q = (int)round(val * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        device uchar* blk = p + (long)b * 36;
        ((device char*)(blk + 4))[lane] = (char)q;
        if (lane == 0) *(device float*)blk = scale;
    }
}
