#include <metal_stdlib>
using namespace metal;

// Depthwise causal conv1d + SiLU over the concatenated Q/K/V projection of a Gated DeltaNet layer; taps before this tile come from the per-sequence history.
// mixedIn: [numRows, convDim] f32 read (pre-conv attn_qkv output, numRows = B*rowsPerSeq); convWeight: [convDim, kernelSize] f32 read; history: [B, convDim, kernelSize-1] f32 read; mixedOut: [numRows, convDim] f32 write (must not alias mixedIn when rowsPerSeq > 1); seqPos: [numRows] i32 read (absolute positions, from a runtime buffer because one compiled program is replayed for every tile); numRows, convDim, kernelSize, rowsPerSeq: shape; gid: global thread index (row * convDim + channel).
// Launch: 1D, at least numRows*convDim threads.
inline void mg_causal_conv1d_silu_op(
    device const float* mixedIn,
    device const float* convWeight,
    device const float* history,
    device float* mixedOut,
    device const int* seqPos,
    int numRows,
    int convDim,
    int kernelSize,
    int rowsPerSeq,
    uint gid
) {
    int r = (int)(gid / (uint)convDim);
    int c = (int)(gid % (uint)convDim);
    if (r >= numRows) return;

    int b = r / rowsPerSeq;
    int tileStartRow = b * rowsPerSeq;
    int p = seqPos[r];
    if (p < 0) { // a padding row (see PadRowSkip): no output, no state
        mixedOut[r * convDim + c] = 0.0f;
        return;
    }
    int p0 = seqPos[tileStartRow];  // this sequence's tile-start absolute position
    device const float* hist = history + (size_t)b * convDim * (kernelSize - 1);

    float sum = 0.0f;
    if (kernelSize == 4 && p - p0 >= 3 && p - p0 < rowsPerSeq) {
        // Every tap inside this tile (all but a tile's first rows, Qwen3.5's kernel of 4): no history, no branches.
        size_t base = (size_t)(tileStartRow + (p - 3 - p0)) * (size_t)convDim + (size_t)c;
        float x0 = mixedIn[base], x1 = mixedIn[base + convDim], x2 = mixedIn[base + 2 * (size_t)convDim], x3 = mixedIn[base + 3 * (size_t)convDim];
        device const float* w = convWeight + (size_t)c * 4;
        sum = x0 * w[0];
        sum += x1 * w[1];
        sum += x2 * w[2];
        sum += x3 * w[3];
        mixedOut[r * convDim + c] = sum / (1.0f + exp(-sum));
        return;
    }
    for (int kk = 0; kk < kernelSize; kk++) {
        int pTap = p - (kernelSize - 1) + kk;      // absolute position this tap needs
        int localOff = pTap - p0;                   // offset within THIS tile
        float x;
        if (localOff >= 0 && localOff < rowsPerSeq) {
            x = mixedIn[(tileStartRow + localOff) * convDim + c];
        } else if (pTap >= 0) {
            // Before this tile, but a real (non-padding) position -- from
            // history. Slot j holds absolute position (p0-(kernelSize-1)+j).
            int j = localOff + (kernelSize - 1);
            x = (j >= 0 && j < kernelSize - 1) ? hist[c * (kernelSize - 1) + j] : 0.0f;
        } else {
            x = 0.0f; // genuine causal zero-padding at the start of the sequence
        }
        sum += x * convWeight[c * kernelSize + kk];
    }
    float silu = sum / (1.0f + exp(-sum));
    mixedOut[r * convDim + c] = silu;
}

// Causal depthwise conv1d + SiLU (eager launch); history is read only here, causal_conv1d_update_history_kernel updates it in a separate pass.
// mixedIn: [numRows, convDim] f32 read; convWeight: [convDim, kernelSize] f32 read; history: [B, convDim, kernelSize-1] f32 read; mixedOut: [numRows, convDim] f32 write; seqPos: [numRows] i32 read; numRows, convDim, kernelSize, rowsPerSeq: shape.
// Launch: 1D, at least numRows*convDim threads, 256 threads per threadgroup.
kernel void causal_conv1d_silu_kernel(
    device const float* mixedIn [[buffer(0)]],
    device const float* convWeight [[buffer(1)]],
    device const float* history [[buffer(2)]],
    device float* mixedOut [[buffer(3)]],
    device const int* seqPos [[buffer(4)]],
    constant uint32_t& numRows [[buffer(5)]],
    constant uint32_t& convDim [[buffer(6)]],
    constant uint32_t& kernelSize [[buffer(7)]],
    constant uint32_t& rowsPerSeq [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    mg_causal_conv1d_silu_op(mixedIn, convWeight, history, mixedOut, seqPos,
        (int)numRows, (int)convDim, (int)kernelSize, (int)rowsPerSeq, gid);
}

// Conv history update (eager launch).
// mixedIn: [B*rowsPerSeq, convDim] f32 read; history: [B, convDim, kernelSize-1] f32 read/write; convDim, kernelSize, rowsPerSeq, batchB: shape; seqPos: [B*rowsPerSeq] i32 row positions read, or null.
// With seqPos bound only the leading real rows of a tile reach the history: rows at a negative position are
// padding, and so is a tail that repeats the position before it (a ragged prefill tile pads by holding the last
// real row). An all-padding tile leaves the history as it was. Null seqPos keeps the whole tile, which is what an
// eager caller that never pads wants. Same rule as the CPU backend's causalConvUpdateHistory.
// Launch: 1D, at least batchB*convDim threads, 256 threads per threadgroup.
kernel void causal_conv1d_update_history_kernel(
    device const float* mixedIn [[buffer(0)]],
    device float* history [[buffer(1)]],
    constant uint32_t& convDim [[buffer(2)]],
    constant uint32_t& kernelSize [[buffer(3)]],
    constant uint32_t& rowsPerSeq [[buffer(4)]],
    constant uint32_t& batchB [[buffer(5)]],
    device const int* seqPos [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (kernelSize <= 1) return;
    uint totalBC = batchB * convDim;
    if (gid >= totalBC) return;
    uint b = gid / convDim;
    uint c = gid % convDim;
    int tileStartRow = (int)(b * rowsPerSeq);
    device float* hist = history + (size_t)b * (size_t)convDim * (size_t)(kernelSize - 1);

    int eff = (int)rowsPerSeq;
    if (seqPos != nullptr) {
        eff = 0;
        while (eff < (int)rowsPerSeq && seqPos[tileStartRow + eff] >= 0) eff++;
        if (eff == 0) return; // the whole tile is padding: the history stays as it was
        while (eff > 1 && seqPos[tileStartRow + eff - 1] == seqPos[tileStartRow + eff - 2]) eff--;
    }

    if (kernelSize > 16) return;
    float newHist[15]; // kernelSize-1 <= 15: conv kernels up to 16 taps (a dilated kernel is stored with its zero taps)
    for (int j = 0; j < (int)kernelSize - 1; j++) {
        int lt = eff - ((int)kernelSize - 1) + j; // local index within this tile
        if (lt >= 0) {
            newHist[j] = mixedIn[(size_t)(tileStartRow + lt) * (size_t)convDim + c];
        } else {
            int oldJ = lt + ((int)kernelSize - 1);
            newHist[j] = (oldJ >= 0 && oldJ < (int)kernelSize - 1) ? hist[c * (kernelSize - 1) + (uint)oldJ] : 0.0f;
        }
    }
    for (int j = 0; j < (int)kernelSize - 1; j++) {
        hist[c * (kernelSize - 1) + (uint)j] = newHist[j];
    }
}

// Per-head L2 normalisation of Q or K (eager launch).
// qk: [seqLen, numHeads, headDim] f32 read/write; seqLen, numHeads, headDim: shape; eps: epsilon.
// Launch: any 1D grid of threadgroups with a 32-lane group per row; rows are strided over the grid.
kernel void l2norm_qk_kernel(
    device float* qk [[buffer(0)]],
    constant uint32_t& seqLen [[buffer(1)]],
    constant uint32_t& numHeads [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint groupId [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]],
    uint numGroups [[threadgroups_per_grid]]
) {
    uint totalRows = seqLen * numHeads;
    if (headDim == 128u) {
        // Four rows per step with all their loads issued first (a group walks totalRows / numGroups rows, 8 at a
        // prefill tile); per row the same sums in the same order as below.
        uint row = groupId;
        for (; row + 3u * numGroups < totalRows; row += 4u * numGroups) {
            device float* v0 = qk + (size_t)row * 128u + laneId;
            device float* v1 = v0 + (size_t)numGroups * 128u;
            device float* v2 = v1 + (size_t)numGroups * 128u;
            device float* v3 = v2 + (size_t)numGroups * 128u;
            float4 x0 = float4(v0[0], v0[32], v0[64], v0[96]);
            float4 x1 = float4(v1[0], v1[32], v1[64], v1[96]);
            float4 x2 = float4(v2[0], v2[32], v2[64], v2[96]);
            float4 x3 = float4(v3[0], v3[32], v3[64], v3[96]);
            float s0 = x0.x * x0.x; s0 += x0.y * x0.y; s0 += x0.z * x0.z; s0 += x0.w * x0.w;
            float s1 = x1.x * x1.x; s1 += x1.y * x1.y; s1 += x1.z * x1.z; s1 += x1.w * x1.w;
            float s2 = x2.x * x2.x; s2 += x2.y * x2.y; s2 += x2.z * x2.z; s2 += x2.w * x2.w;
            float s3 = x3.x * x3.x; s3 += x3.y * x3.y; s3 += x3.z * x3.z; s3 += x3.w * x3.w;
            x0 *= 1.0f / sqrt(simd_sum(s0) + eps);
            x1 *= 1.0f / sqrt(simd_sum(s1) + eps);
            x2 *= 1.0f / sqrt(simd_sum(s2) + eps);
            x3 *= 1.0f / sqrt(simd_sum(s3) + eps);
            v0[0] = x0.x; v0[32] = x0.y; v0[64] = x0.z; v0[96] = x0.w;
            v1[0] = x1.x; v1[32] = x1.y; v1[64] = x1.z; v1[96] = x1.w;
            v2[0] = x2.x; v2[32] = x2.y; v2[64] = x2.z; v2[96] = x2.w;
            v3[0] = x3.x; v3[32] = x3.y; v3[64] = x3.z; v3[96] = x3.w;
        }
        for (; row < totalRows; row += numGroups) {
            device float* v0 = qk + (size_t)row * 128u + laneId;
            float4 x0 = float4(v0[0], v0[32], v0[64], v0[96]);
            float s0 = x0.x * x0.x; s0 += x0.y * x0.y; s0 += x0.z * x0.z; s0 += x0.w * x0.w;
            x0 *= 1.0f / sqrt(simd_sum(s0) + eps);
            v0[0] = x0.x; v0[32] = x0.y; v0[64] = x0.z; v0[96] = x0.w;
        }
        return;
    }
    for (uint row = groupId; row < totalRows; row += numGroups) {
        device float* v = qk + (size_t)row * (size_t)headDim;
        float sumSq = 0.0f;
        for (uint i = laneId; i < headDim; i += 32) {
            float x = v[i];
            sumSq += x * x;
        }
        sumSq = simd_sum(sumSq);
        float invNorm = 1.0f / sqrt(sumSq + eps);
        for (uint i = laneId; i < headDim; i += 32) {
            v[i] = v[i] * invNorm;
        }
    }
}

// Sum of one value across the whole threadgroup, broadcast to every thread; the leading barrier protects the reused scratch from a fast thread overwriting a slot still being summed (a race that made outputs differ run to run).
// v: per-thread value; tid: thread in threadgroup; tgSize: threads per threadgroup; redBuf: threadgroup scratch of tgSize/32 floats (32 is ample).
// Threadgroup-wide helper, every thread must call it.
inline float mg_dn_tg_sum(float v, uint tid, uint tgSize, threadgroup float* redBuf) {
    float sg = simd_sum(v);
    uint nsg = (tgSize + 31u) / 32u;
    if (nsg <= 1u) return sg;
    // Barrier BEFORE the write: redBuf is reused by every call (k.q and the RMSNorm sum, per row) and the
    // read loop below has no trailing barrier, so a fast thread could overwrite a slot another thread is
    // still summing. That race made Qwen3.5/3.8 output differ run to run at temperature 0.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) redBuf[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < nsg; i++) total += redBuf[i];
    return total;
}


// Rows per chunk of the chunked gated delta rule (mg_gated_delta_rule_chunk) over multi-row tiles.
#define MG_DN_CHUNK 8

// gated_delta_rule_kernel for headDim == HD == threads per threadgroup, C rows at a time (the chunked form of the
// recurrence): with G_t the product of the decays of chunk rows 0..t and S0 the state before the chunk,
//   kvMem_t = G_t S0^T k_t + sum_{j<t} (G_t/G_j)(k_j.k_t) delta_j,   delta_t = beta_t (v_t - kvMem_t),
//   out_t   = G_t S0^T q_t + sum_{j<=t} (G_t/G_j)(k_j.q_t) delta_j,  S = G_C S0 + sum_j (G_C/G_j) k_j (x) delta_j,
// so the state is read twice and written once per chunk instead of per row. Thread c owns state column c; the C x C
// decay-weighted Gram matrices are formed once per chunk by the simdgroups. G_t/G_j = exp(sum of the log decays of
// rows j+1..t), at most 1. Padding rows get beta 0 and log decay 0 (no effect on the state), their output follows
// the generic path's rule. Same arithmetic as the per-row form up to rounding, in a fixed order (deterministic).
// Arguments as gated_delta_rule_kernel; stateHead: this (sequence, head)'s state; rowBase: its first row; tg: the
// threadgroup scratch (2*C*(HD+4) + 2*C*C + 2*C + 4*C floats).
template <uint HD, uint C>
inline void mg_gated_delta_rule_chunk(
    device float* stateHead,
    device const float* q, device const float* k, device const float* v,
    device const float* betaRaw, device const float* alphaRaw, device const float* z,
    device const float* normWeight, device float* out,
    uint rowsPerSeq, uint numVHeads, uint numKHeads, float normEps, uint gate,
    float dtB, float aSsm, device const int* seqPos,
    uint rowBase, uint vHead, uint kHead, uint tid, uint sg, uint lane,
    threadgroup float* tg
) {
    constexpr uint LD = HD + 4; // padded row: the Gram simdgroups read different rows at the same column
    constexpr uint NSG = HD / 32;
    threadgroup float* kS = tg;                  // [C][LD]
    threadgroup float* qS = kS + C * LD;         // [C][LD]
    threadgroup float* aKK = qS + C * LD;        // [j][t] (G_t/G_j) k_j.k_t, j < t
    threadgroup float* aKQ = aKK + C * C;        // [j][t] (G_t/G_j) k_j.q_t, j <= t
    threadgroup float* lgS = aKQ + C * C;        // [C] log decay of each row (0 for padding)
    threadgroup float* betaS = lgS + C;          // [C] beta (0 for padding)
    threadgroup float* redS = betaS + C;         // [C][NSG] RMS partials
    device float* sCol = stateHead + tid;
    const float nw = normWeight[tid];
    float prevOut = 0.0f; // this column's output of the row before, for repeated-position padding rows

    for (uint t0 = 0; t0 < rowsPerSeq; t0 += C) {
        const uint cnt = min(C, rowsPerSeq - t0);
        // Stage the chunk's q and k, the per-row scalars, and this column's v and z.
        float vC[C], zC[C];
#pragma unroll
        for (uint t = 0; t < C; t++) {
            if (t < cnt) {
                uint row = rowBase + t0 + t;
                size_t kIdx = ((size_t)row * numKHeads + kHead) * HD + tid;
                size_t vIdx = ((size_t)row * numVHeads + vHead) * HD + tid;
                kS[t * LD + tid] = k[kIdx];
                qS[t * LD + tid] = q[kIdx];
                vC[t] = v[vIdx];
                zC[t] = z[vIdx];
            } else {
                kS[t * LD + tid] = 0.0f;
                qS[t * LD + tid] = 0.0f;
                vC[t] = 0.0f;
                zC[t] = 0.0f;
            }
        }
        if (tid < C) {
            uint t = tid;
            float lg = 0.0f, beta = 0.0f;
            if (t < cnt) {
                uint row = rowBase + t0 + t;
                bool pad = seqPos != nullptr && (seqPos[row] < 0 || (t0 + t > 0u && seqPos[row] == seqPos[row - 1]));
                if (!pad) {
                    beta = 1.0f / (1.0f + exp(-betaRaw[(size_t)row * numVHeads + vHead]));
                    float aVal = alphaRaw[(size_t)row * numVHeads + vHead] + dtB;
                    float softplusA = (aVal > 20.0f) ? aVal : log(1.0f + exp(aVal));
                    lg = softplusA * aSsm;
                }
            }
            lgS[t] = lg;
            betaS[t] = beta;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Decay-weighted Gram matrices: one (j, t) pair per simdgroup step, a float4 of the head per lane.
        for (uint p = sg; p < C * C; p += NSG) {
            uint j = p / C, t = p % C;
            float kk = 0.0f, kq = 0.0f;
            for (uint i = lane * 4; i < HD; i += 128) {
                float4 kj = *(threadgroup const float4*)(kS + j * LD + i);
                kk += dot(kj, *(threadgroup const float4*)(kS + t * LD + i));
                kq += dot(kj, *(threadgroup const float4*)(qS + t * LD + i));
            }
            kk = simd_sum(kk);
            kq = simd_sum(kq);
            if (lane == 0u) {
                float l = 0.0f;
                for (uint u = j + 1; u <= t; u++) l += lgS[u];
                float r = exp(l);
                aKK[p] = j < t ? r * kk : 0.0f;
                aKQ[p] = j <= t ? r * kq : 0.0f;
            }
        }

        // S0^T k_t and S0^T q_t for this column: one pass over the state.
        float kvS[C], aqS[C];
#pragma unroll
        for (uint t = 0; t < C; t++) { kvS[t] = 0.0f; aqS[t] = 0.0f; }
#pragma unroll(4)
        for (uint i = 0; i < HD; i += 4) {
            float4 s4 = float4(sCol[i * HD], sCol[(i + 1) * HD], sCol[(i + 2) * HD], sCol[(i + 3) * HD]);
#pragma unroll
            for (uint t = 0; t < C; t++) {
                kvS[t] += dot(s4, *(threadgroup const float4*)(kS + t * LD + i));
                aqS[t] += dot(s4, *(threadgroup const float4*)(qS + t * LD + i));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The chunk's deltas in row order, then its outputs.
        float delta[C], o[C];
        float lcum = 0.0f;
#pragma unroll
        for (uint t = 0; t < C; t++) {
            lcum += lgS[t];
            float gT = exp(lcum);
            float kv = gT * kvS[t];
            float ot = gT * aqS[t];
#pragma unroll
            for (uint j = 0; j < t; j++) {
                kv += aKK[j * C + t] * delta[j];
                ot += aKQ[j * C + t] * delta[j];
            }
            delta[t] = betaS[t] * (vC[t] - kv);
            o[t] = ot + aKQ[t * C + t] * delta[t];
            float part = simd_sum(o[t] * o[t]);
            if (lane == 0u) redS[t * NSG + sg] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint t = 0; t < C; t++) {
            if (t < cnt) {
                uint row = rowBase + t0 + t;
                size_t vIdx = ((size_t)row * numVHeads + vHead) * HD + tid;
                float res;
                if (seqPos != nullptr && seqPos[row] < 0) {
                    res = 0.0f;
                } else if (seqPos != nullptr && t0 + t > 0u && seqPos[row] == seqPos[row - 1]) {
                    res = prevOut;
                } else {
                    float sumSq = 0.0f;
#pragma unroll
                    for (uint w = 0; w < NSG; w++) sumSq += redS[t * NSG + w];
                    float invRMS = 1.0f / sqrt(sumSq / (float)HD + normEps);
                    float gateVal = zC[t];
                    float gateAct = gate == 1u ? 1.0f / (1.0f + exp(-gateVal)) : gateVal / (1.0f + exp(-gateVal));
                    res = o[t] * invRMS * nw * gateAct;
                }
                out[vIdx] = res;
                prevOut = res;
            }
        }

        // S = G_C S0 + sum_j (G_C/G_j) k_j (x) delta_j: the second pass over the state.
        float w[C];
        float lrest = 0.0f;
#pragma unroll
        for (uint t = C; t-- > 0;) {
            w[t] = exp(lrest) * delta[t];
            lrest += lgS[t];
        }
        float gC = exp(lrest);
#pragma unroll(4)
        for (uint i = 0; i < HD; i += 4) {
            float4 s4 = float4(sCol[i * HD], sCol[(i + 1) * HD], sCol[(i + 2) * HD], sCol[(i + 3) * HD]) * gC;
#pragma unroll
            for (uint t = 0; t < C; t++) s4 += *(threadgroup const float4*)(kS + t * LD + i) * w[t];
            sCol[i * HD] = s4.x;
            sCol[(i + 1) * HD] = s4.y;
            sCol[(i + 2) * HD] = s4.z;
            sCol[(i + 3) * HD] = s4.w;
        }
        // The next chunk overwrites the staged rows and scalars.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Gated delta rule recurrent scan plus fused RMSNormGated output: beta = sigmoid(betaRaw), decay = exp(softplus(alphaRaw + dtBias) * ssmA); S' = S*decay, delta_c = beta*(v_c - sum_i S'[i][c]*k[i]), S'' = S' + k (x) delta, out_c = sum_i S''[i][c]*q[i], then RMSNorm * normWeight * act(z), act = silu (gate 0, backend.DELTANET_GATE_SILU) or sigmoid (gate 1, backend.DELTANET_GATE_SIGMOID).
// state: [B, numVHeads, headDim, headDim] f32 read/write (persistent recurrent memory); q, k: [B*rowsPerSeq, numKHeads, headDim] f32 read (L2-normalised, q pre-scaled by 1/sqrt(headDim)); v, z, out: [B*rowsPerSeq, numVHeads, headDim] f32; betaRaw, alphaRaw: [B*rowsPerSeq, numVHeads] f32 raw projections; normWeight: [headDim] f32; dtBias, ssmA: [numVHeads] f32 (ssmA = -exp(A_log) precomputed, used as is); rowsPerSeq, numVHeads, numKHeads, headDim, batchB: shape; normEps: epsilon; gate: backend.DeltaNetGate of the output gate; seqPos: [B*rowsPerSeq] i32 read or null.
// Launch: batchB*numVHeads threadgroups of headDim threads (headDim <= 512), one thread per state column; a threadgroup walks its sequence's rows in order. Head dim 128 runs the chunked form (mg_gated_delta_rule_chunk: two passes over S per 8 rows); other head dims run per row, where the out_c = A_c + delta_c*(k.q) identity gives one streaming pass over S for kvMem and A, a second for the update (coalesced, no spill).
kernel void gated_delta_rule_kernel(
    device float* state [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* betaRaw [[buffer(4)]],
    device const float* alphaRaw [[buffer(5)]],
    device const float* z [[buffer(6)]],
    device const float* normWeight [[buffer(7)]],
    device float* out [[buffer(8)]],
    constant uint32_t& rowsPerSeq [[buffer(9)]],
    constant uint32_t& numVHeads [[buffer(10)]],
    constant uint32_t& numKHeads [[buffer(11)]],
    constant uint32_t& headDim [[buffer(12)]],
    constant float& normEps [[buffer(13)]],
    constant uint32_t& batchB [[buffer(14)]],
    constant uint32_t& gate [[buffer(15)]],
    device const float* dtBias [[buffer(16)]],
    device const float* ssmA [[buffer(17)]],
    device const int* seqPos [[buffer(18)]],
    uint bh [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (bh >= batchB * numVHeads) return;
    uint b = bh / numVHeads;
    uint vHead = bh % numVHeads;
    // TILE (modulo), not repeat-interleave -- matches llama.cpp's
    // ggml_repeat_4d broadcast, dst[h] = src[h % src_ne]. Using
    // repeat-interleave here silently pairs the wrong K/Q head with the wrong
    // V head for most heads while staying numerically finite.
    uint kHead = vHead % numKHeads;
    uint rowBase = b * rowsPerSeq;

    // One scratch for both forms: the chunked form's staged rows and Gram matrices (2288 floats at C = 8), or the
    // generic form's q and k (512 each) and reduction slots (32).
    constexpr uint chunkScratch = 2 * MG_DN_CHUNK * (128 + 4) + 2 * MG_DN_CHUNK * MG_DN_CHUNK + 6 * MG_DN_CHUNK;
    threadgroup float tgScratch[chunkScratch > 1056 ? chunkScratch : 1056];
    threadgroup float* qShared = tgScratch;
    threadgroup float* kShared = tgScratch + 512;
    threadgroup float* redBuf = tgScratch + 1024;

    device float* stateHead = state + ((size_t)b * numVHeads + vHead) * headDim * headDim;

    // Head dim 128 (Qwen3.5) takes the chunked form; a decode step (one row per sequence) its one-row instance, which
    // does not carry a chunk's masked rows.
    if (headDim == 128u && tgSize == 128u) {
        if (rowsPerSeq == 1u) {
            mg_gated_delta_rule_chunk<128, 1>(stateHead, q, k, v, betaRaw, alphaRaw, z, normWeight, out, rowsPerSeq,
                numVHeads, numKHeads, normEps, gate, dtBias[vHead], ssmA[vHead], seqPos, rowBase, vHead, kHead, tid,
                sg, lane, tgScratch);
        } else {
            mg_gated_delta_rule_chunk<128, MG_DN_CHUNK>(stateHead, q, k, v, betaRaw, alphaRaw, z, normWeight, out,
                rowsPerSeq, numVHeads, numKHeads, normEps, gate, dtBias[vHead], ssmA[vHead], seqPos, rowBase, vHead,
                kHead, tid, sg, lane, tgScratch);
        }
        return;
    }

    for (uint t = 0; t < rowsPerSeq; t++) {
        uint row = rowBase + t;
        // Ragged prefill tiles pad with rows the state must not see (see PadRowSkip): a negative position is a
        // padding row, which produces nothing, and a position repeating the row before it re-emits that row's
        // output. Neither advances the recurrent state. Same rule as the CPU backend's kGatedDeltaRule.
        if (seqPos != nullptr) {
            if (seqPos[row] < 0) {
                if (tid < headDim) out[((size_t)row * numVHeads + vHead) * headDim + tid] = 0.0f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            if (t > 0u && seqPos[row] == seqPos[row - 1]) {
                if (tid < headDim) {
                    out[((size_t)row * numVHeads + vHead) * headDim + tid] =
                        out[((size_t)(row - 1) * numVHeads + vHead) * headDim + tid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
        }
        device const float* qRow = q + ((size_t)row * numKHeads + kHead) * headDim;
        device const float* kRow = k + ((size_t)row * numKHeads + kHead) * headDim;
        device const float* vRow = v + ((size_t)row * numVHeads + vHead) * headDim;

        for (uint i = tid; i < headDim; i += tgSize) {
            qShared[i] = qRow[i];
            kShared[i] = kRow[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float betaT = 1.0f / (1.0f + exp(-betaRaw[(size_t)row * numVHeads + vHead]));
        float aVal = alphaRaw[(size_t)row * numVHeads + vHead] + dtBias[vHead];
        float softplusA = (aVal > 20.0f) ? aVal : log(1.0f + exp(aVal));
        float decayT = exp(softplusA * ssmA[vHead]);

        // k . q, shared by every column of this head.
        float kqPart = 0.0f;
        for (uint i = tid; i < headDim; i += tgSize) kqPart += kShared[i] * qShared[i];
        float kq = mg_dn_tg_sum(kqPart, tid, tgSize, redBuf);

        // Pass A: one streaming read of the state per column.
        float kvMem = 0.0f, aAcc = 0.0f;
        if (tid < headDim) {
            for (uint i = 0; i < headDim; i++) {
                float sdec = stateHead[(size_t)i * headDim + tid] * decayT;
                kvMem += sdec * kShared[i];
                aAcc += sdec * qShared[i];
            }
        }

        float outC = 0.0f, deltaC = 0.0f;
        if (tid < headDim) {
            deltaC = betaT * (vRow[tid] - kvMem);
            outC = aAcc + deltaC * kq;
        }

        // Pass B: apply the decay and the rank-1 update.
        if (tid < headDim) {
            for (uint i = 0; i < headDim; i++) {
                size_t idx = (size_t)i * headDim + tid;
                stateHead[idx] = stateHead[idx] * decayT + kShared[i] * deltaC;
            }
        }

        // RMSNormGated over the whole headDim output for this position.
        float sumSq = mg_dn_tg_sum((tid < headDim) ? outC * outC : 0.0f, tid, tgSize, redBuf);
        float invRMS = 1.0f / sqrt(sumSq / (float)headDim + normEps);

        if (tid < headDim) {
            device const float* zRow = z + ((size_t)row * numVHeads + vHead) * headDim;
            device float* outRow = out + ((size_t)row * numVHeads + vHead) * headDim;
            float gateVal = zRow[tid];
            float gateAct = gate == 1u ? 1.0f / (1.0f + exp(-gateVal)) : gateVal / (1.0f + exp(-gateVal));
            outRow[tid] = outC * invRMS * normWeight[tid] * gateAct;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// Splits a doubled-width per-head projection into two buffers (eager launch).
// in: [seqLen, numHeads, 2*headDim] f32 read; outA, outB: [seqLen, numHeads, headDim] f32 write; seqLen, numHeads, headDim: shape.
// Launch: 1D, at least seqLen*numHeads*headDim threads, 256 threads per threadgroup.
kernel void deinterleave_halves_kernel(
    device const float* in [[buffer(0)]],
    device float* outA [[buffer(1)]],
    device float* outB [[buffer(2)]],
    constant uint32_t& seqLen [[buffer(3)]],
    constant uint32_t& numHeads [[buffer(4)]],
    constant uint32_t& headDim [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint totalOut = seqLen * numHeads * headDim;
    if (gid >= totalOut) return;
    uint d = gid % headDim;
    uint rest = gid / headDim;
    uint h = rest % numHeads;
    uint row = rest / numHeads;

    size_t inBase = ((size_t)row * numHeads + h) * (2 * headDim);
    outA[gid] = in[inBase + d];
    outB[gid] = in[inBase + headDim + d];
}

// Interleaved-QKV to planar-QKV reshape (eager launch).
// in: [rows, 2*keyDim + valueDim] f32 read; out: planar Q, K, V blocks f32 write; rows, keyDim, valueDim: shape.
// Launch: 1D, at least rows*convDim threads, 256 threads per threadgroup.
kernel void deinterleave_qkv_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint32_t& rows [[buffer(2)]],
    constant uint32_t& keyDim [[buffer(3)]],
    constant uint32_t& valueDim [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint convDim = 2 * keyDim + valueDim;
    uint totalOut = rows * convDim;
    if (gid >= totalOut) return;

    uint row = gid / convDim;
    uint c = gid % convDim;
    float v = in[(size_t)row * convDim + c];

    size_t qBase = 0;
    size_t kBase = (size_t)rows * keyDim;
    size_t vBase = kBase + (size_t)rows * keyDim;

    if (c < keyDim) {
        out[qBase + (size_t)row * keyDim + c] = v;
    } else if (c < 2 * keyDim) {
        out[kBase + (size_t)row * keyDim + (c - keyDim)] = v;
    } else {
        out[vBase + (size_t)row * valueDim + (c - 2 * keyDim)] = v;
    }
}
