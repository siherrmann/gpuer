#include <metal_stdlib>
using namespace metal;


// Output channels of one threadgroup slot of conv2d_kernel; a threadgroup owns 4 slots (also the z-tiling of
// core/engine/compile.compileConv2D and the Metal math engine's Conv2D).
constant int MG_CONV_OC_TILE = 8;

// Reduction indices (k = ic * kH * kW + kh * kW + kw, the weight's own inner order) one step of mg_conv2d_mma stages.
constant int MG_CONV_KC = 8;

// Weights and input values one thread stages per step.
constant int MG_CONV_AV = MG_CONV_KC / 8;
constant int MG_CONV_BV = MG_CONV_KC / 4;

// Floats between two staged 8x8 blocks: 64 plus 8 of padding, so the four blocks one simdgroup's staging stores
// write fall into different threadgroup memory banks.
constant int MG_CONV_BLK = 72;

// Floats of the weight tile (4 slots x KC / 8 blocks) and of the input tile (KC / 8 x 8 blocks); the input tile also
// holds the bias tile before the reduction and each simdgroup's 8x8 store scratch after it.
constant int MG_CONV_SA = 4 * (MG_CONV_KC / 8) * MG_CONV_BLK;
constant int MG_CONV_SB = 8 * (MG_CONV_KC / 8) * MG_CONV_BLK;

// Loads thread lid's values of the reduction step at k0 into registers and advances its k rows to the next step:
// its MG_CONV_AV weights (zero past K or for a row past outChan) and the input value of each of its MG_CONV_BV k rows at
// its pixel (zero outside the image, past inChan, or for a pixel outside the output).
// inB: the batch's input; wRow: the thread's first weight; k0: the step; aOK: whether the weight row exists; aK: the
// thread's first k within a step; K: inChan * kH * kW; pixIn: whether the pixel is an output pixel; ih0, iw0: its
// input coordinate at tap (0, 0); inChan, inH, inW, inHW, kH, kW: geometry; dIc, dKh, dKw: one step of k as (ic, kh,
// kw); ic, kh, kw: the thread's k rows, advanced in place; av, bv: the loaded values.
// Launch: per thread of mg_conv2d_mma's threadgroup.
inline void mg_conv2d_mma_load(
    device const float* inB, device const float* wRow, int k0, bool aOK, int aK, int K, bool pixIn, int ih0, int iw0,
    int inChan, int inH, int inW, int inHW, int kH, int kW, int dIc, int dKh, int dKw,
    thread int* ic, thread int* kh, thread int* kw, thread float* av, thread float* bv
) {
#pragma unroll
    for (int t = 0; t < MG_CONV_AV; t++) {
        av[t] = (aOK && k0 + aK + t < K) ? wRow[k0 + t] : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < MG_CONV_BV; i++) {
        int ih = ih0 + kh[i];
        int iw = iw0 + kw[i];
        bool ok = pixIn && ic[i] < inChan && ih >= 0 && ih < inH && iw >= 0 && iw < inW;
        bv[i] = ok ? inB[(size_t)ic[i] * (size_t)inHW + (size_t)(ih * inW + iw)] : 0.0f;
        kw[i] += dKw;
        if (kw[i] >= kW) { kw[i] -= kW; kh[i]++; }
        kh[i] += dKh;
        if (kh[i] >= kH) { kh[i] -= kH; ic[i]++; }
        ic[i] += dIc;
    }
}

// Implicit-GEMM 2D convolution (NCHW) on the fp32 simdgroup matrices: out[oc, pixel] = bias[oc] + sum over k of
// weight[oc, k] * in[ic, pixel shifted by (kh, kw)] for k = (ic, kh, kw), the input patch gathered on the fly (no
// im2col buffer). A threadgroup owns an 8 x 8 output pixel tile and 4 slots of MG_CONV_OC_TILE output channels; the
// reduction runs MG_CONV_KC consecutive k per step through threadgroup tiles (weights read as contiguous row pieces),
// the next step's values loaded into registers while this step's MMAs run. Every thread walks its k rows by
// increments, so no step divides. Products and sums are fp32.
// in: [batch, inChan, inH, inW] f32 read; weight: [outChan, inChan, kH, kW] f32 read; bias: [outChan] f32 read or
// null; out: [batch, outChan, outH, outW] f32 write; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv
// geometry (stride s, padding p); tgid: threadgroup position (x, y: output tile column and row, z: slot group); lid,
// simdId: thread and simdgroup index; sa, sb: threadgroup tiles (MG_CONV_SA and MG_CONV_SB floats), sb also
// collects the output tile.
// Launch: 3D grid of threadgroups (ceil(outW / 8), ceil(outH / 8), ceil(batch * ceil(outChan / MG_CONV_OC_TILE) / 4)),
// 8 x 8 x 4 = 256 threads (8 simdgroups); slot z * 4 + i is batch (z * 4 + i) / ocTiles, channel tile
// (z * 4 + i) % ocTiles.
inline void mg_conv2d_mma(
    device const float* in, device const float* weight, device const float* bias, device float* out,
    int batch, int inChan, int outChan, int inH, int inW, int kH, int kW, int sH, int sW, int pH, int pW,
    uint3 tgid, uint lid, uint simdId, threadgroup float* sa, threadgroup float* sb
) {
    int outW = (inW - kW + 2 * pW) / sW + 1;
    int outH = (inH - kH + 2 * pH) / sH + 1;
    int ocTiles = (outChan + MG_CONV_OC_TILE - 1) / MG_CONV_OC_TILE;
    int slot0 = (int)tgid.z * 4;
    int bFirst = slot0 / ocTiles;
    int bLast = min((slot0 + 3) / ocTiles, batch - 1);
    if (bFirst > bLast) return;

    int inHW = inH * inW;
    int kHW = kH * kW;
    int K = inChan * kHW;

    // This thread's weights while staging: row lid / 8 (slot lid / 64, its channel (lid / 8) % 8), the MG_CONV_AV
    // consecutive k from (lid % 8) * MG_CONV_AV.
    int aSlot = slot0 + (int)(lid >> 6);
    int aOC = (aSlot % ocTiles) * MG_CONV_OC_TILE + (int)((lid >> 3) & 7u);
    bool aOK = aSlot / ocTiles < batch && aOC < outChan;
    int aK = (int)(lid & 7u) * MG_CONV_AV;
    device const float* wRow = weight + (aOK ? (size_t)aOC * (size_t)K : 0) + aK;
    threadgroup float* aDst = sa + ((int)(lid >> 6) * (MG_CONV_KC / 8) + (aK >> 3)) * MG_CONV_BLK + (int)((lid >> 3) & 7u) * 8 + (aK & 7);

    // This thread's input values while staging: pixel lid % 64, k rows lid / 64 + 4 * i.
    int p = (int)(lid & 63u);
    int oh = (int)tgid.y * 8 + (p >> 3);
    int ow = (int)tgid.x * 8 + (p & 7);
    bool pixIn = oh < outH && ow < outW;
    int ih0 = oh * sH - pH;
    int iw0 = ow * sW - pW;
    int krb = (int)(lid >> 6);
    threadgroup float* bDst = sb + (p >> 3) * MG_CONV_BLK + (p & 7);

    // One step's advance of k, split as the k rows walk it.
    int dIc = MG_CONV_KC / kHW;
    int dKh = (MG_CONV_KC - dIc * kHW) / kW;
    int dKw = MG_CONV_KC - dIc * kHW - dKh * kW;

    // The simdgroup's fragments: slot simdId / 2, pixel rows (simdId % 2) * 4 .. + 3.
    int mySlot = (int)(simdId >> 1);
    int myB = (slot0 + mySlot) / ocTiles;
    int rowQ = (int)(simdId & 1u) * 4;
    // Accumulators start at the bias: an 8x8 tile per slot whose row r is bias[slot's channel r].
    {
        int bSlot = slot0 + (int)(lid >> 6);
        int bOC = (bSlot % ocTiles) * MG_CONV_OC_TILE + (int)((lid >> 3) & 7u);
        sb[lid] = (bias && bSlot / ocTiles < batch && bOC < outChan) ? bias[bOC] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[4];
    simdgroup_load(acc[0], sb + mySlot * 64, 8);
#pragma unroll
    for (int j = 1; j < 4; j++) acc[j] = acc[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // A slot group spans two (or, below 4 channel tiles, more) batches only where one batch's channel tiles end;
    // each batch's input is staged in a pass of its own and only that batch's simdgroups multiply in it.
    for (int g = bFirst; g <= bLast; g++) {
        device const float* inB = in + (size_t)g * (size_t)inChan * (size_t)inHW;
        int ic[MG_CONV_BV], kh[MG_CONV_BV], kw[MG_CONV_BV];
#pragma unroll
        for (int i = 0; i < MG_CONV_BV; i++) {
            int k = krb + 4 * i;
            ic[i] = k / kHW;
            kh[i] = (k - ic[i] * kHW) / kW;
            kw[i] = k - ic[i] * kHW - kh[i] * kW;
        }
        float av[MG_CONV_AV], bv[MG_CONV_BV];
        mg_conv2d_mma_load(inB, wRow, 0, aOK, aK, K, pixIn, ih0, iw0, inChan, inH, inW, inHW, kH, kW, dIc, dKh, dKw, ic, kh, kw, av, bv);
        for (int k0 = 0; k0 < K; k0 += MG_CONV_KC) {
#pragma unroll
            for (int t = 0; t < MG_CONV_AV; t++) aDst[t] = av[t];
#pragma unroll
            for (int i = 0; i < MG_CONV_BV; i++) {
                int kr = krb + 4 * i;
                bDst[(kr >> 3) * 8 * MG_CONV_BLK + (kr & 7) * 8] = bv[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // The next step's values are loaded while this step's MMAs run.
            if (k0 + MG_CONV_KC < K) {
                mg_conv2d_mma_load(inB, wRow, k0 + MG_CONV_KC, aOK, aK, K, pixIn, ih0, iw0, inChan, inH, inW, inHW, kH, kW, dIc, dKh, dKw, ic, kh, kw, av, bv);
            }

            if (myB == g) {
#pragma unroll
                for (int ik = 0; ik < MG_CONV_KC / 8; ik++) {
                    simdgroup_float8x8 fA;
                    simdgroup_load(fA, sa + (mySlot * (MG_CONV_KC / 8) + ik) * MG_CONV_BLK, 8);
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        simdgroup_float8x8 fB;
                        simdgroup_load(fB, sb + (ik * 8 + rowQ + j) * MG_CONV_BLK, 8);
                        simdgroup_multiply_accumulate(acc[j], fA, fB, acc[j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // A fragment (8 channels x 8 pixels of one output row) inside the output is stored straight to device memory;
    // one at an edge goes through this simdgroup's scratch, element by element.
    int slot = slot0 + mySlot;
    int oc0 = (slot % ocTiles) * MG_CONV_OC_TILE;
    if (myB >= batch) return;
    size_t outHW = (size_t)outH * (size_t)outW;
    device float* outS = out + ((size_t)myB * (size_t)outChan + (size_t)oc0) * outHW;
    int ow0 = (int)tgid.x * 8;
    bool fullCols = ow0 + 8 <= outW && oc0 + 8 <= outChan;
    threadgroup float* scratch = sb + simdId * 64;
    uint lane = lid & 31u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int ohj = (int)tgid.y * 8 + rowQ + j;
        if (ohj >= outH) continue;
        device float* dst = outS + (size_t)ohj * (size_t)outW + (size_t)ow0;
        if (fullCols) {
            simdgroup_store(acc[j], dst, outHW);
        } else {
            simdgroup_store(acc[j], scratch, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = lane; e < 64u; e += 32u) {
                int r = (int)(e >> 3);
                int c = (int)(e & 7u);
                if (oc0 + r < outChan && ow0 + c < outW) dst[(size_t)r * outHW + (size_t)c] = scratch[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 2D convolution (eager launch and ICB), mg_conv2d_mma.
// in, weight, bias, out: as mg_conv2d_mma; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry.
// Launch: as mg_conv2d_mma, threadgroups of exactly 8 x 8 x 4 threads.
kernel void conv2d_kernel(
    device const float* in [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& batch [[buffer(4)]],
    constant int32_t& inChan [[buffer(5)]],
    constant int32_t& outChan [[buffer(6)]],
    constant int32_t& inH [[buffer(7)]],
    constant int32_t& inW [[buffer(8)]],
    constant int32_t& kH [[buffer(9)]],
    constant int32_t& kW [[buffer(10)]],
    constant int32_t& sH [[buffer(11)]],
    constant int32_t& sW [[buffer(12)]],
    constant int32_t& pH [[buffer(13)]],
    constant int32_t& pW [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float convSA[MG_CONV_SA];
    threadgroup float convSB[MG_CONV_SB];
    mg_conv2d_mma(in, weight, bias, out, (int)batch, (int)inChan, (int)outChan, (int)inH, (int)inW, (int)kH, (int)kW,
                  (int)sH, (int)sW, (int)pH, (int)pW, tgid, lid, simdId, convSA, convSB);
}

// Depthwise 2D convolution (NCHW), one thread per output element with asymmetric top/left padding.
// in: [channels, inH, inW] f32 read; weight: [channels, kH, kW] f32 read; bias: [channels] f32 read or null; out: [channels, outH, outW] f32 write; channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW: geometry; ow, oh, c: output column, row and channel.
// Launch: 3D grid; x = output column, y = output row, z = channel.
inline void mg_depthwise_conv2d_op(device const float* in, device const float* weight, device const float* bias, device float* out, int channels, int inH, int inW, int kH, int kW, int sH, int sW, int padTop, int padLeft, int outH, int outW, uint3 id) {
    int ow = id.x;
    int oh = id.y;
    int c = id.z;

    if (ow >= outW || oh >= outH || c >= channels) return;

    float val = bias ? bias[c] : 0.0f;

    int inHW = inH * inW;
    int kHW = kH * kW;
    int inBase = c * inHW;
    int wBase = c * kHW;

    for (int kh = 0; kh < kH; kh++) {
        int ih = oh * sH - padTop + kh;
        if (ih < 0 || ih >= inH) continue;
        for (int kw = 0; kw < kW; kw++) {
            int iw = ow * sW - padLeft + kw;
            if (iw < 0 || iw >= inW) continue;
            val += in[inBase + ih * inW + iw] * weight[wBase + kh * kW + kw];
        }
    }

    out[(c * outH + oh) * outW + ow] = val;
}

// Depthwise 2D convolution (eager launch).
// in, weight, bias, out: as mg_depthwise_conv2d_op; channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW: geometry.
// Launch: 3D grid; x = output column, y = output row, z = channel.
kernel void depthwise_conv2d_kernel(
    device const float* in [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& channels [[buffer(4)]],
    constant int32_t& inH [[buffer(5)]],
    constant int32_t& inW [[buffer(6)]],
    constant int32_t& kH [[buffer(7)]],
    constant int32_t& kW [[buffer(8)]],
    constant int32_t& sH [[buffer(9)]],
    constant int32_t& sW [[buffer(10)]],
    constant int32_t& padTop [[buffer(11)]],
    constant int32_t& padLeft [[buffer(12)]],
    constant int32_t& outH [[buffer(13)]],
    constant int32_t& outW [[buffer(14)]],
    uint3 id [[thread_position_in_grid]]
) {
    mg_depthwise_conv2d_op(in, weight, bias, out, (int)channels, (int)inH, (int)inW, (int)kH, (int)kW, (int)sH, (int)sW, (int)padTop, (int)padLeft, (int)outH, (int)outW, id);
}

// 2D transposed convolution (NCHW), one thread per output element. ob = b*outChan + oc.
// in: [batch, inChan, inH, inW] f32 read; weight: [inChan, outChan, kH, kW] f32 read; bias: [outChan] f32 read or null; out: [batch, outChan, outH, outW] f32 write; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry (stride s, padding p); ox, oy, ob: output column, row and batch*channel index.
// Launch: 3D grid; x = output column, y = output row, z = batch*outChan + channel.
inline void mg_conv_transpose2d_op(device const float* in , device const float* weight , device const float* bias , device float* out , int batch , int inChan , int outChan , int inH , int inW , int kH , int kW , int sH , int sW , int pH , int pW , uint3 id) {

    int ow = id.x;
    int oh = id.y;
    int oc_b = id.z;

    int outH = (inH-1)*sH - 2*pH + kH;
    int outW = (inW-1)*sW - 2*pW + kW;

    int oc = oc_b % outChan;
    int b = oc_b / outChan;

    if (ow >= outW || oh >= outH || b >= batch) return;

    float val = 0.0;
    if (bias) {
        val = bias[oc];
    }

    for (int ic = 0; ic < inChan; ic++) {
        for (int kh = 0; kh < kH; kh++) {
            int ih_num = oh + pH - kh;
            if (ih_num % sH != 0) continue;
            int ih = ih_num / sH;
            if (ih < 0 || ih >= inH) continue;

            for (int kw = 0; kw < kW; kw++) {
                int iw_num = ow + pW - kw;
                if (iw_num % sW != 0) continue;
                int iw = iw_num / sW;
                if (iw < 0 || iw >= inW) continue;

                int inIdx = ((b*inChan + ic)*inH + ih)*inW + iw;
                int wIdx = ((ic*outChan + oc)*kH + kh)*kW + kw;
                val += in[inIdx] * weight[wIdx];
            }
        }
    }

    int outIdx = ((b*outChan + oc)*outH + oh)*outW + ow;
    out[outIdx] = val;
}

// 2D transposed convolution (eager launch).
// in, weight, bias, out: as mg_conv_transpose2d_op; batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW: conv geometry.
// Launch: 3D grid; x = output column, y = output row, z = batch*outChan + channel.
kernel void conv_transpose2d_kernel(
    device const float* in [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& batch [[buffer(4)]],
    constant int32_t& inChan [[buffer(5)]],
    constant int32_t& outChan [[buffer(6)]],
    constant int32_t& inH [[buffer(7)]],
    constant int32_t& inW [[buffer(8)]],
    constant int32_t& kH [[buffer(9)]],
    constant int32_t& kW [[buffer(10)]],
    constant int32_t& sH [[buffer(11)]],
    constant int32_t& sW [[buffer(12)]],
    constant int32_t& pH [[buffer(13)]],
    constant int32_t& pW [[buffer(14)]],
    uint3 id [[thread_position_in_grid]]
) {
    mg_conv_transpose2d_op(in, weight, bias, out, (int)batch, (int)inChan, (int)outChan, (int)inH, (int)inW, (int)kH, (int)kW, (int)sH, (int)sW, (int)pH, (int)pW, id);
}

// 2D max or average pooling (NCHW), one thread per output element. ob = b*chanCount + channel.
// in: [batch, chanCount, inH, inW] f32 read; out: [batch, chanCount, outH, outW] f32 write; batch, chanCount, inH, inW, kH, kW, sH, sW, pH, pW: geometry (stride s, padding p); isMax: nonzero = max pooling, else average; ox, oy, ob: output column, row and batch*channel index.
// Launch: 3D grid; x = output column, y = output row, z = batch*chanCount + channel.
inline void mg_pool2d_op(device const float* in , device float* out , int batch , int chanCount , int inH , int inW , int kH , int kW , int sH , int sW , int pH , int pW , int isMax , uint3 id) {

    int ow = id.x;
    int oh = id.y;
    int oc_b = id.z;

    int outW = (inW - kW + 2*pW)/sW + 1;
    int outH = (inH - kH + 2*pH)/sH + 1;

    int c = oc_b % chanCount;
    int b = oc_b / chanCount;

    if (ow >= outW || oh >= outH || b >= batch) return;

    float val = isMax ? -1e30 : 0.0;
    int count = 0;

    for (int kh = 0; kh < kH; kh++) {
        int ih = oh*sH - pH + kh;
        if (ih < 0 || ih >= inH) continue;
        for (int kw = 0; kw < kW; kw++) {
            int iw = ow*sW - pW + kw;
            if (iw < 0 || iw >= inW) continue;

            int inIdx = ((b*chanCount + c)*inH + ih)*inW + iw;
            float inVal = in[inIdx];
            if (isMax) {
                if (inVal > val) val = inVal;
            } else {
                val += inVal;
                count++;
            }
        }
    }

    if (!isMax && count > 0) {
        val /= float(count);
    }

    int outIdx = ((b*chanCount + c)*outH + oh)*outW + ow;
    out[outIdx] = val;
}

// 2D max / average pooling (eager launch).
// in, out: as mg_pool2d_op; batch, chanCount, inH, inW, kH, kW, sH, sW, pH, pW, isMax: geometry and mode.
// Launch: 3D grid; x = output column, y = output row, z = batch*chanCount + channel.
kernel void pool2d_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& batch [[buffer(2)]],
    constant int32_t& chanCount [[buffer(3)]],
    constant int32_t& inH [[buffer(4)]],
    constant int32_t& inW [[buffer(5)]],
    constant int32_t& kH [[buffer(6)]],
    constant int32_t& kW [[buffer(7)]],
    constant int32_t& sH [[buffer(8)]],
    constant int32_t& sW [[buffer(9)]],
    constant int32_t& pH [[buffer(10)]],
    constant int32_t& pW [[buffer(11)]],
    constant int32_t& isMax [[buffer(12)]],
    uint3 id [[thread_position_in_grid]]
) {
    mg_pool2d_op(in, out, (int)batch, (int)chanCount, (int)inH, (int)inW, (int)kH, (int)kW, (int)sH, (int)sW, (int)pH, (int)pW, (int)isMax, id);
}

// General transpose of up to 4 dims: out[outIdx] = in[inIdx] for the permutation perm over the given strides.
// in: [totalSize] f32 read; out: [totalSize] f32 write; ndims: dimension count (<= 4); totalSize: element count; inStrides, outStrides, perm: [ndims] i32 read; id: global thread index.
// Launch: 1D, at least totalSize threads.
inline void mg_transpose_permute_op(device const float* in , device float* out , int ndims , int totalSize , int4 inStrides , int4 outStrides , int4 perm , uint id) {

    if (id >= (uint)totalSize) return;

    int idx = id;
    int inOffset = 0;

    // A compile-time trip count with the ndims guard inside: the coordinates stay in registers instead of a
    // runtime-indexed local array.
    for (int d = 0; d < 4; d++) {
        if (d < ndims) {
            int s = outStrides[d];
            int c = idx / s;
            idx %= s;
            inOffset += c * inStrides[perm[d]];
        }
    }

    out[id] = in[inOffset];
}

// Permuted transpose of up to 4 dims (eager launch, strides and permutation passed by value).
// in: [totalSize] f32 read; out: [totalSize] f32 write; ndims, totalSize: shape; inS0..inS3, outS0..outS3: strides; p0..p3: permutation.
// Launch: 1D, at least totalSize threads, 256 threads per threadgroup.
kernel void transpose_permute_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& ndims [[buffer(2)]],
    constant int32_t& totalSize [[buffer(3)]],
    constant int4& inStrides [[buffer(4)]],
    constant int4& outStrides [[buffer(5)]],
    constant int4& perm [[buffer(6)]],
    uint id [[thread_position_in_grid]]
) {
    mg_transpose_permute_op(in, out, (int)ndims, (int)totalSize, inStrides, outStrides, perm, id);
}

// Idefics3 pixel-shuffle merge of the vision grid: folds each scaleFactor x scaleFactor patch neighbourhood into the channel dimension.
// in: [gridH*gridW, channels] f32 read, row-major over the patch grid; out: [(gridH/scaleFactor)*(gridW/scaleFactor), channels*scaleFactor^2] f32 write; gridH, gridW: patch grid; scaleFactor: merge factor; channels: per-patch width; id: global thread index.
// Launch: 1D, at least one thread per output element.
inline void mg_idefics3_merge_op(device const float* in , device float* out , int gridH , int gridW , int scaleFactor , int channels , uint id) {
    int groupW = gridW / scaleFactor;
    int mergedDim = scaleFactor * scaleFactor * channels;
    int totalElements = (gridH / scaleFactor) * groupW * mergedDim;
    if (id >= (uint)totalElements) return;

    // Output token (gy, gx) holds its scaleFactor x scaleFactor patches row by row: patch (sy, sx) at channel offset
    // (sy * scaleFactor + sx) * channels, the Hugging Face Idefics3Connector.pixel_shuffle order.
    int tok = (int)id / mergedDim;
    int d = (int)id % mergedDim;
    int gy = tok / groupW;
    int gx = tok % groupW;
    int c = d % channels;
    int sub = d / channels;
    int sy = sub / scaleFactor;
    int sx = sub % scaleFactor;

    int inPixel = (gy * scaleFactor + sy) * gridW + gx * scaleFactor + sx;
    out[id] = in[inPixel * channels + c];
}

// Idefics3 pixel-shuffle merge (eager launch).
// in, out: as mg_idefics3_merge_op; gridH, gridW, scaleFactor, channels: geometry.
// Launch: 1D, at least one thread per output element, 256 threads per threadgroup.
kernel void idefics3_merge_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& gridH [[buffer(2)]],
    constant int32_t& gridW [[buffer(3)]],
    constant int32_t& scaleFactor [[buffer(4)]],
    constant int32_t& channels [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    mg_idefics3_merge_op(in, out, (int)gridH, (int)gridW, (int)scaleFactor, (int)channels, id);
}

// Complex STFT with a Hann window (real and imaginary parts interleaved): one thread per (batch, frame, frequency) bin.
// in: [batch, signalLen] f32 read; out: [batch, numFrames, fftSize/2 + 1, 2] f32 write (numFrames = (signalLen - windowSize) / hopSize + 1); batch, signalLen, fftSize, hopSize, windowSize: geometry; b, frameIdx, freqIdx: thread batch, frame and frequency bin.
// Launch: 3D grid; x = frequency bin, y = frame, z = batch.
inline void mg_stft_op(
    device const float* in,
    device float* out,
    int batch,
    int signalLen,
    int fftSize,
    int hopSize,
    int windowSize,
    int b,
    int frameIdx,
    int freqIdx
) {
    int numFrames = (signalLen - windowSize) / hopSize + 1;
    int fftBins = fftSize / 2 + 1;
    if (b >= batch || frameIdx >= numFrames || freqIdx >= fftBins) return;

    float realPart = 0.0f;
    float imagPart = 0.0f;
    int startSample = frameIdx * hopSize;

    for (int n = 0; n < windowSize; n++) {
        int sampleIdx = startSample + n;
        float x = (sampleIdx < signalLen) ? in[(size_t)b * (size_t)signalLen + (size_t)sampleIdx] : 0.0f;
        float w = 0.5f * (1.0f - cos(2.0f * M_PI_F * (float)n / (float)windowSize));
        float angle = -2.0f * M_PI_F * (float)(freqIdx * n) / (float)fftSize;
        realPart += x * w * cos(angle);
        imagPart += x * w * sin(angle);
    }

    size_t outIdx = (((size_t)b * (size_t)numFrames + (size_t)frameIdx) * (size_t)fftBins + (size_t)freqIdx) * 2;
    out[outIdx] = realPart;
    out[outIdx + 1] = imagPart;
}

// Hann-window complex STFT (eager launch).
// in: [batch, signalLen] f32 read; out: [batch, numFrames, fftSize/2 + 1, 2] f32 write; batch, signalLen, fftSize, hopSize, windowSize: geometry.
// Launch: 3D grid; x = frequency bin, y = frame, z = batch.
kernel void stft_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& signalLen [[buffer(2)]],
    constant int32_t& fftSize [[buffer(3)]],
    constant int32_t& hopSize [[buffer(4)]],
    constant int32_t& windowSize [[buffer(5)]],
    constant int32_t& batch [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    mg_stft_op(in, out, (int)batch, (int)signalLen, (int)fftSize, (int)hopSize, (int)windowSize,
            (int)gid.z, (int)gid.x, (int)gid.y);
}

// Complex STFT with a caller-supplied window (real and imaginary parts interleaved): one thread per (batch, frame,
// frequency) bin, the contract of the other platforms' stft_custom_window_kernel.
// in: [batch, signalLen] f32 read; window: [windowSize] f32 read; out: [batch, numFrames, fftSize/2 + 1, 2] f32 write; batch, signalLen, fftSize, hopSize, windowSize: geometry.
// Launch: 3D grid of threads; x = frequency bin, y = frame, z = batch; threads past the bins return.
kernel void stft_custom_window_kernel(
    device const float* in [[buffer(0)]],
    device const float* window [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& batch [[buffer(3)]],
    constant int32_t& signalLen [[buffer(4)]],
    constant int32_t& fftSize [[buffer(5)]],
    constant int32_t& hopSize [[buffer(6)]],
    constant int32_t& windowSize [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const int b = (int)gid.z, frameIdx = (int)gid.y, freqIdx = (int)gid.x;
    const int numFrames = (signalLen - windowSize) / hopSize + 1;
    const int fftBins = fftSize / 2 + 1;
    if (b >= batch || frameIdx >= numFrames || freqIdx >= fftBins) return;

    float realPart = 0.0f;
    float imagPart = 0.0f;
    const int startSample = frameIdx * hopSize;
    for (int n = 0; n < windowSize; n++) {
        const int sampleIdx = startSample + n;
        const float x = (sampleIdx < signalLen) ? in[(size_t)b * (size_t)signalLen + (size_t)sampleIdx] : 0.0f;
        const float angle = -2.0f * M_PI_F * (float)(freqIdx * n) / (float)fftSize;
        realPart += x * window[n] * cos(angle);
        imagPart += x * window[n] * sin(angle);
    }

    const size_t outIdx = (((size_t)b * (size_t)numFrames + (size_t)frameIdx) * (size_t)fftBins + (size_t)freqIdx) * 2;
    out[outIdx] = realPart;
    out[outIdx + 1] = imagPart;
}

// Concatenates two tensors along the inner dimension: out[o] = [A[o,:], B[o,:]].
// A: [outerDim, innerDimA] f32 read; B: [outerDim, innerDimB] f32 read; out: [outerDim, innerDimA + innerDimB] f32 write; outerDim, innerDimA, innerDimB: shape; id: global thread index.
// Launch: 1D, at least outerDim*(innerDimA + innerDimB) threads.
inline void mg_concat_op(device const float* A , device const float* B , device float* out , int outerDim , int innerDimA , int innerDimB , uint id) {

    int totalElements = outerDim * (innerDimA + innerDimB);
    if (totalElements <= 0 || id >= (uint)totalElements) return;

    int outInner = innerDimA + innerDimB;
    int o = id / outInner;
    int i = id % outInner;

    if (i < innerDimA) {
        out[id] = A[o * innerDimA + i];
    } else {
        out[id] = B[o * innerDimB + (i - innerDimA)];
    }
}

// Slices the inner dimension: out[o, i] = in[o, sliceStart + i].
// in: [outerDim, innerDim] f32 read; out: [outerDim, sliceLen] f32 write; outerDim, innerDim: shape; sliceStart, sliceLen: slice range; id: global thread index.
// Launch: 1D, at least outerDim*sliceLen threads.
inline void mg_slice_op(device const float* in , device float* out , int outerDim , int innerDim , int sliceStart , int sliceLen , uint id) {

    int totalElements = outerDim * sliceLen;
    if ((int)id >= totalElements) return;

    int o = id / sliceLen;
    int i = id % sliceLen;

    out[id] = in[o * innerDim + sliceStart + i];
}

// Nearest-neighbour 2D upsampling by an integer factor (NCHW).
// in: [batch, channels, inH, inW] f32 read; out: [batch, channels, inH*scaleFactor, inW*scaleFactor] f32 write; batch, channels, inH, inW: shape; scaleFactor: integer factor; id: global thread index.
// Launch: 1D, at least batch*channels*inH*inW*scaleFactor^2 threads.
inline void mg_nearest_upsample2d_op(device const float* in , device float* out , int batch , int channels , int inH , int inW , int scaleFactor , uint id) {

    int outH = inH * scaleFactor;
    int outW = inW * scaleFactor;
    int totalElements = batch * channels * outH * outW;
    if ((int)id >= totalElements) return;

    int w = id % outW;
    int rem = id / outW;
    int h = rem % outH;
    rem = rem / outH;
    int c = rem % channels;
    int b = rem / channels;

    int srcY = max(0, min(h / scaleFactor, inH - 1));
    int srcX = max(0, min(w / scaleFactor, inW - 1));

    int inIdx = ((b * channels + c) * inH + srcY) * inW + srcX;
    out[id] = in[inIdx];
}

// Concatenation along the inner dimension (eager launch).
// A: [outerDim, innerDimA] f32 read; B: [outerDim, innerDimB] f32 read; out: [outerDim, innerDimA + innerDimB] f32 write; outerDim, innerDimA, innerDimB: shape.
// Launch: 1D, at least outerDim*(innerDimA + innerDimB) threads, 256 threads per threadgroup.
kernel void concat_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& outerDim [[buffer(3)]],
    constant int32_t& innerDimA [[buffer(4)]],
    constant int32_t& innerDimB [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    mg_concat_op(A, B, out, (int)outerDim, (int)innerDimA, (int)innerDimB, id);
}

// Inner-dimension slice (eager launch).
// in: [outerDim, innerDim] f32 read; out: [outerDim, sliceLen] f32 write; outerDim, innerDim: shape; sliceStart, sliceLen: slice range.
// Launch: 1D, at least outerDim*sliceLen threads, 256 threads per threadgroup.
kernel void slice_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& outerDim [[buffer(2)]],
    constant int32_t& innerDim [[buffer(3)]],
    constant int32_t& sliceStart [[buffer(4)]],
    constant int32_t& sliceLen [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    mg_slice_op(in, out, (int)outerDim, (int)innerDim, (int)sliceStart, (int)sliceLen, id);
}

// Nearest-neighbour upsampling (eager launch).
// in: [batch, channels, inH, inW] f32 read; out: upsampled f32 write; batch, channels, inH, inW: shape; scaleFactor: integer factor.
// Launch: 1D, at least one thread per output element, 256 threads per threadgroup.
kernel void nearest_upsample2d_kernel(
    device const float* in [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& batch [[buffer(2)]],
    constant int32_t& channels [[buffer(3)]],
    constant int32_t& inH [[buffer(4)]],
    constant int32_t& inW [[buffer(5)]],
    constant int32_t& scaleFactor [[buffer(6)]],
    uint id [[thread_position_in_grid]]
) {
    mg_nearest_upsample2d_op(in, out, (int)batch, (int)channels, (int)inH, (int)inW, (int)scaleFactor, id);
}

// Classifier-free guidance mix: out[id] = uncond[id] + scale * (cond[id] - uncond[id]).
// cond, uncond: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; scale: guidance scale; id: global thread index.
// Launch: 1D, at least numElements threads.
inline void mg_cfg_guidance_op(device const float* cond , device const float* uncond , device float* out , int numElements , float guidanceScale , uint id) {

    if (id >= (uint)numElements) return;
    float cn = cond[id];
    float un = uncond[id];
    out[id] = un + guidanceScale * (cn - un);
}



// Round 4 kernel audit: gpu_sample_kernel / gpu_sample_batch_kernel and their
// mg_* inlines were deleted here, along with backend.samplingOps' GPUSample /
// GPUSampleBatch.
//
// They had no callers outside each backend's own math_test.go, and both scanned
// the ENTIRE vocabulary in a single threadgroup — the same shape that made the
// top-K filter cost 31 ms of a 62 ms decode step before it was parallelised
// into topk_stage1/stage2_kernel. Production sampling goes through
// GPUTopKBatch plus a host sampler.



// Order-preserving key of a logit: a larger float gives a larger key, -0 is folded onto +0 so the two tie as they do
// under a float compare.
// v: logit.
// Per-thread helper, no launch geometry.
static inline uint mg_topk_key(float v) {
    uint b = as_type<uint>(v);
    if ((b & 0x7fffffffu) == 0u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Whether a logit can be selected: neither NaN nor -inf (both read as "no candidate"); a bit test, since fast math
// may fold a float NaN test away.
// v: logit.
// Per-thread helper, no launch geometry.
static inline bool mg_topk_valid(float v) {
    uint b = as_type<uint>(v);
    return (b & 0x7fffffffu) <= 0x7f800000u && b != 0xff800000u;
}

// Top K of V[lo, hi) into outV/outI (descending by value, ties by lowest position), masking every winner in V to
// -inf; slots past the valid entries get (-inf, -1). Works in blocks of 256 ranks: per block an 8-bit radix select
// finds the threshold key (four histogram passes over the range instead of one pass per rank), the entries above it
// and the lowest-position ties at it are gathered, and a rank sort places them. A block of one rank is a plain
// arg max. The reported index of position j is ids[j] when useIds, j otherwise.
// V: [hi] f32 read/write; ids: [hi] i32 read when useIds; lo, hi: range; K: results; outV, outI: [K] write;
// s_hist: 8 x 256 per-simdgroup histograms; s_cnt: gather counter; s_cc: [256] gathered (key << 32 | ~position);
// s_red: [16] per-simdgroup scratch; s_ctl: [4] scratch; tId: thread index (0..255).
// Launch: called by all 256 threads of the threadgroup; contains threadgroup barriers.
static inline void mg_topk_range(
    device float* V, device const int32_t* ids, bool useIds, uint lo, uint hi, uint K,
    device float* outV, device int32_t* outI,
    threadgroup atomic_uint* s_hist, threadgroup atomic_uint* s_cnt, threadgroup ulong* s_cc,
    threadgroup uint* s_red, threadgroup uint* s_ctl, uint tId
) {
    const uint sg = tId / 32u, lane = tId % 32u;
    for (uint done = 0; done < K; done += 256u) {
        const uint kb = min(256u, K - done);
        if (kb == 1u) {
            uint bk = 0u, bj = 0xffffffffu;
            for (uint i = lo + tId; i < hi; i += 256u) {
                const float v = V[i];
                const uint k = mg_topk_key(v);
                if (mg_topk_valid(v) && k > bk) { bk = k; bj = i; }
            }
            const uint mk = simd_max(bk);
            const uint mj = simd_min(bk == mk ? bj : 0xffffffffu);
            if (lane == 0u) { s_red[sg] = mk; s_red[8u + sg] = mj; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tId == 0u) {
                uint ck = 0u, cj = 0xffffffffu;
                for (uint s = 0; s < 8u; s++) {
                    const uint k = s_red[s], j = s_red[8u + s];
                    if (k > ck || (k == ck && j < cj)) { ck = k; cj = j; }
                }
                if (ck != 0u) {
                    outV[done] = V[cj];
                    outI[done] = useIds ? ids[cj] : (int32_t)cj;
                    V[cj] = -INFINITY;
                } else {
                    outV[done] = -INFINITY;
                    outI[done] = -1;
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            continue;
        }

        // Radix select: after the four passes prefix is the kb-th largest key, gt the entries above it, need the ties
        // at it to take and ties all of them. takeAll when the range holds no more than kb valid entries.
        uint prefix = 0u, need = kb, gt = 0u, ties = 0u;
        bool takeAll = false;
        for (int shift = 24; shift >= 0; shift -= 8) {
            const uint hiMask = shift == 24 ? 0u : (0xffffffffu << (uint)(shift + 8));
            for (uint b = tId; b < 2048u; b += 256u) atomic_store_explicit(&s_hist[b], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup atomic_uint* h = s_hist + sg * 256u;
            for (uint i = lo + tId; i < hi; i += 256u) {
                const float v = V[i];
                const uint k = mg_topk_key(v);
                if (mg_topk_valid(v) && (k & hiMask) == prefix) atomic_fetch_add_explicit(&h[(k >> (uint)shift) & 255u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Thread t holds bin 255 - t, so the inclusive prefix over threads counts the entries at or above a bin.
            const uint bin = 255u - tId;
            uint c = 0u;
            for (uint s = 0; s < 8u; s++) c += atomic_load_explicit(&s_hist[s * 256u + bin], memory_order_relaxed);
            uint incl = simd_prefix_inclusive_sum(c);
            if (lane == 31u) s_red[sg] = incl;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint total = 0u;
            for (uint s = 0; s < 8u; s++) {
                const uint r = s_red[s];
                if (s < sg) incl += r;
                total += r;
            }
            if (shift == 24 && total <= kb) {
                takeAll = true;
                break;
            }
            if (incl >= need && incl - c < need) { s_ctl[0] = bin; s_ctl[1] = incl - c; s_ctl[2] = c; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint d = s_ctl[0], above = s_ctl[1];
            ties = s_ctl[2];
            gt += above;
            need -= above;
            prefix |= d << (uint)shift;
        }

        if (tId == 0u) atomic_store_explicit(s_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool allTies = takeAll || ties == need;
        for (uint i = lo + tId; i < hi; i += 256u) {
            const float v = V[i];
            const uint k = mg_topk_key(v);
            if (mg_topk_valid(v) && (takeAll || k > prefix || (allTies && k == prefix))) {
                const uint p = atomic_fetch_add_explicit(s_cnt, 1u, memory_order_relaxed);
                s_cc[p] = ((ulong)k << 32) | (ulong)(~i);
            }
        }
        if (!allTies) {
            // More ties at the threshold than ranks left: take them in position order, one 256-wide tile at a time.
            uint taken = 0u;
            for (uint base = lo; base < hi && taken < need; base += 256u) {
                const uint i = base + tId;
                bool t = false;
                if (i < hi) {
                    const float v = V[i];
                    t = mg_topk_valid(v) && mg_topk_key(v) == prefix;
                }
                const uint p = simd_prefix_exclusive_sum((uint)t);
                if (lane == 31u) s_red[sg] = p + (uint)t;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint off = 0u, tot = 0u;
                for (uint s = 0; s < 8u; s++) {
                    const uint r = s_red[s];
                    if (s < sg) off += r;
                    tot += r;
                }
                if (t && taken + off + p < need) s_cc[gt + taken + off + p] = ((ulong)prefix << 32) | (ulong)(~i);
                taken += tot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint cnt = takeAll ? atomic_load_explicit(s_cnt, memory_order_relaxed) : kb;
        if (tId < cnt) {
            const ulong c = s_cc[tId];
            uint rank = 0u;
            for (uint u = 0; u < cnt; u++) rank += (uint)(s_cc[u] > c);
            const uint j = ~(uint)c;
            outV[done + rank] = V[j];
            outI[done + rank] = useIds ? ids[j] : (int32_t)j;
            V[j] = -INFINITY;
        } else if (tId < kb) {
            outV[done + tId] = -INFINITY;
            outI[done + tId] = -1;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (cnt < kb) {
            for (uint r = done + kb + tId; r < K; r += 256u) {
                outV[r] = -INFINITY;
                outI[r] = -1;
            }
            return;
        }
    }
}

// Two-stage top-K, stage 1: each (group, row) block extracts the top K of its vocab chunk (mg_topk_range), masking winners in place.
// logits: [B, vocab] f32 read/write; partV: [B, G, K] f32 write; partI: [B, G, K] i32 write; vocabSize: row length; K: candidates per group; G: groups per row.
// Launch: (G, B) threadgroups of 256 threads.
kernel void topk_stage1_kernel(
    device float*   logits  [[buffer(0)]],   // [B x vocab] — masked in place
    device float*   partV   [[buffer(1)]],   // [B x G x K]
    device int32_t* partI   [[buffer(2)]],   // [B x G x K]
    constant uint&  vocabSize [[buffer(3)]],
    constant uint&  K         [[buffer(4)]],
    constant uint&  G         [[buffer(5)]],
    // MSL requires every grid-position attribute in one kernel to have the same
    // dimensionality, so these are all uint2 even though only gid uses .y.
    uint2 gid    [[threadgroup_position_in_grid]],
    uint2 tId2   [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint s_hist[2048];
    threadgroup atomic_uint s_cnt;
    threadgroup ulong s_cc[256];
    threadgroup uint s_red[16], s_ctl[4];

    uint g   = gid.x;
    uint row = gid.y;
    uint chunk = (vocabSize + G - 1u) / G;
    uint lo = g * chunk;
    if (lo >= vocabSize) lo = vocabSize;
    uint hi = lo + chunk;
    if (hi > vocabSize) hi = vocabSize;

    device float* L = logits + (size_t)row * (size_t)vocabSize;
    size_t outBase = ((size_t)row * (size_t)G + (size_t)g) * (size_t)K;
    // Chunks are disjoint, so masking here cannot affect another group.
    mg_topk_range(L, nullptr, false, lo, hi, K, partV + outBase, partI + outBase, s_hist, &s_cnt, s_cc, s_red, s_ctl, tId2.x);
}

// Two-stage top-K, stage 2: merges the G*K stage-1 candidates of each row into the final top K (mg_topk_range; ties by candidate position, which is vocab order).
// partV: [B, G*K] f32 read/write (winners masked); partI: [B, G*K] i32 read; outVals: [B, K] f32 write (descending); outIdx: [B, K] i32 write; nCand: G*K; K: results per row.
// Launch: one threadgroup of 256 threads per row.
kernel void topk_stage2_kernel(
    device float*   partV   [[buffer(0)]],   // [B x G*K] — masked in place
    device int32_t* partI   [[buffer(1)]],
    device float*   outVals [[buffer(2)]],   // [B x K] descending
    device int32_t* outIdx  [[buffer(3)]],
    constant uint&  nCand   [[buffer(4)]],   // G*K
    constant uint&  K       [[buffer(5)]],
    uint row    [[threadgroup_position_in_grid]],
    uint tId    [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint s_hist[2048];
    threadgroup atomic_uint s_cnt;
    threadgroup ulong s_cc[256];
    threadgroup uint s_red[16], s_ctl[4];
    mg_topk_range(partV + (size_t)row * (size_t)nCand, partI + (size_t)row * (size_t)nCand, true, 0u, nCand, K,
                  outVals + (size_t)row * (size_t)K, outIdx + (size_t)row * (size_t)K, s_hist, &s_cnt, s_cc, s_red, s_ctl, tId);
}

// Single-pass top-K per row (mg_topk_range over the whole row), masking each winner in place.
// logits: [B, vocab] f32 read/write (winners masked); outVals: [B, K] f32 write (descending); outIdx: [B, K] i32 write; vocabSize: row length; K: results per row.
// Launch: one threadgroup of 256 threads per row.
kernel void topk_batch_kernel(
    device float*   logits  [[buffer(0)]],   // [B x vocab] — masked in place
    device float*   outVals [[buffer(1)]],   // [B x K] descending
    device int32_t* outIdx  [[buffer(2)]],   // [B x K]
    constant uint&  vocabSize [[buffer(3)]],
    constant uint&  K         [[buffer(4)]],
    uint row   [[threadgroup_position_in_grid]],
    uint tId   [[thread_position_in_threadgroup]]
) {
    threadgroup atomic_uint s_hist[2048];
    threadgroup atomic_uint s_cnt;
    threadgroup ulong s_cc[256];
    threadgroup uint s_red[16], s_ctl[4];
    mg_topk_range(logits + (size_t)row * (size_t)vocabSize, nullptr, false, 0u, vocabSize, K,
                  outVals + (size_t)row * (size_t)K, outIdx + (size_t)row * (size_t)K, s_hist, &s_cnt, s_cc, s_red, s_ctl, tId);
}

// GroupNorm of one (group, batch) pair by a threadgroup: two-pass mean then variance via simd_sum + scratch, then out = (in - mean) * rsqrt(var + eps) * gamma[c] + beta[c].
// in: [batch, channels, height, width] f32 read; gamma, beta: [channels] f32 read when hasGamma/hasBeta; out: same shape f32 write; batch, channels, height, width: shape; numGroups: groups; eps: epsilon; hasGamma, hasBeta: nonzero to apply gamma/beta; groupIdx: (group, batch); tId, tgSize: thread and size in threadgroup (x used, at most 1024); s_scratch: 32 floats; s_mean, s_invStd: threadgroup scalars.
// Threadgroup-wide helper, every thread must call it; the threads stride every pass, the output write included, so one dispatch costs three reads and one write of the tensor.
inline void mg_group_norm(
    device const float* in,
    device const float* gamma,
    device const float* beta,
    device float* out,
    int batch,
    int channels,
    int height,
    int width,
    int numGroups,
    float eps,
    int hasGamma,
    int hasBeta,
    uint2 groupIdx,
    uint2 tId,
    uint2 tgSize,
    threadgroup float* s_scratch,
    threadgroup float* s_mean,
    threadgroup float* s_invStd
) {
    uint g = groupIdx.x;
    uint b = groupIdx.y;
    if (g >= numGroups || b >= batch) return;

    uint tid = tId.x;
    uint totalThreads = tgSize.x;

    int spatial = height * width;
    int channelsPerGroup = channels / numGroups;
    if (channelsPerGroup < 1) channelsPerGroup = 1;
    int groupSize = channelsPerGroup * spatial;
    int groupOffset = (b * channels + g * channelsPerGroup) * spatial;

    float localSum = 0.0f;
    for (int i = (int)tid; i < groupSize; i += (int)totalThreads) {
        localSum += in[groupOffset + i];
    }
    float sum = simd_sum(localSum);

    uint lane = tid % 32;
    uint wid = tid / 32;
    if (lane == 0) {
        s_scratch[wid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint numWarps = (totalThreads + 31) / 32;
        float total = 0.0f;
        for (uint w = 0; w < numWarps; w++) {
            total += s_scratch[w];
        }
        *s_mean = total / (float)groupSize;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = *s_mean;

    float localVar = 0.0f;
    for (int i = (int)tid; i < groupSize; i += (int)totalThreads) {
        float diff = in[groupOffset + i] - mean;
        localVar += diff * diff;
    }
    float varSum = simd_sum(localVar);
    if (lane == 0) {
        s_scratch[wid] = varSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint numWarps = (totalThreads + 31) / 32;
        float totalVar = 0.0f;
        for (uint w = 0; w < numWarps; w++) {
            totalVar += s_scratch[w];
        }
        float variance = totalVar / (float)groupSize;
        *s_invStd = rsqrt(max(0.0f, variance) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invStd = *s_invStd;

    for (int cInG = 0; cInG < channelsPerGroup; cInG++) {
        int c = g * channelsPerGroup + cInG;
        float scale = invStd * ((hasGamma != 0) ? gamma[c] : 1.0f);
        float shift = (hasBeta != 0) ? beta[c] : 0.0f;

        int chanOffset = (b * channels + c) * spatial;
        for (int i = (int)tid; i < spatial; i += (int)totalThreads) {
            out[chanOffset + i] = (in[chanOffset + i] - mean) * scale + shift;
        }
    }
}

// GroupNorm over [batch, channels, height, width] (eager launch); gamma/beta are skipped when hasGamma/hasBeta is 0.
// in: f32 read; gamma, beta: [channels] f32 read; out: f32 write; batch, channels, height, width: shape; numGroups: groups; eps: epsilon; hasGamma, hasBeta: flags.
// Launch: (numGroups, batch) threadgroups of backend.GroupNormThreads threads; threadgroup = one (group, batch) pair.
kernel void groupnorm_kernel(
    device const float* in [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& batch [[buffer(4)]],
    constant int32_t& channels [[buffer(5)]],
    constant int32_t& height [[buffer(6)]],
    constant int32_t& width [[buffer(7)]],
    constant int32_t& numGroups [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant int32_t& hasGamma [[buffer(10)]],
    constant int32_t& hasBeta [[buffer(11)]],
    uint2 groupIdx [[threadgroup_position_in_grid]],
    uint2 tId [[thread_position_in_threadgroup]],
    uint2 tgSize [[threads_per_threadgroup]]
) {
    threadgroup float s_scratch[32];
    threadgroup float s_mean;
    threadgroup float s_invStd;
    mg_group_norm(in, gamma, beta, out, (int)batch, (int)channels, (int)height, (int)width, (int)numGroups, eps, (int)hasGamma, (int)hasBeta, groupIdx, tId, tgSize, s_scratch, &s_mean, &s_invStd);
}

// Inference BatchNorm1d over [channels, length]: out = (in - mean) / sqrt(var + eps) * gamma + beta.
// in: [channels, length] f32 read; gamma, beta, mean, var: [channels] f32 read; out: [channels, length] f32 write; channels, length: shape; eps: epsilon; id: global thread index.
// Launch: 1D, at least channels*length threads.
inline void mg_batch_norm1d_op(
    device const float* in,
    device const float* gamma,
    device const float* beta,
    device const float* mean,
    device const float* var,
    device float* out,
    int channels,
    int length,
    float eps,
    uint id
) {
    if (id >= (uint)(channels * length)) return;
    int c = (int)(id / (uint)length);
    float invStd = rsqrt(var[c] + eps);
    out[id] = (in[id] - mean[c]) * invStd * gamma[c] + beta[c];
}

// Inference BatchNorm1d (eager launch).
// in: [channels, length] f32 read; gamma, beta, mean, var: [channels] f32 read; out: [channels, length] f32 write; channels, length: shape; eps: epsilon.
// Launch: 1D, at least channels*length threads, 256 threads per threadgroup.
kernel void batchnorm1d_kernel(
    device const float* in [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* var [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant int32_t& channels [[buffer(6)]],
    constant int32_t& length [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint id [[thread_position_in_grid]]
) {
    mg_batch_norm1d_op(in, gamma, beta, mean, var, out, (int)channels, (int)length, eps, id);
}

// Euler scheduler step: prevSample = sample + modelOutput * dtCoeff; one element per thread.
// sample, modelOutput: [numElements] f32 read; prevSample: [numElements] f32 write; numElements: element count; sqrtOneMinusAlpha, sqrtAlpha, sigmaT: per-step coefficients (unused by this update); dtCoeff: step coefficient; id: global thread index.
// Launch: 1D, at least numElements threads.
inline void mg_euler_step_op(
    device const float* sample,
    device const float* modelOutput,
    device float* prevSample,
    int numElements,
    float sqrtOneMinusAlpha,
    float sqrtAlpha,
    float sigmaT,
    float dtCoeff,
    uint id
) {
    if (id >= (uint)numElements) return;
    float s = sample[id];
    float m = modelOutput[id];
    prevSample[id] = s + m * dtCoeff;
}

// Euler scheduler step (eager launch).
// sample, modelOutput: [numElements] f32 read; prevSample: [numElements] f32 write; numElements: element count; sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff: per-step coefficients.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
kernel void euler_step_kernel(
    device const float* sample [[buffer(0)]],
    device const float* modelOutput [[buffer(1)]],
    device float* prevSample [[buffer(2)]],
    constant int32_t& numElements [[buffer(3)]],
    constant float& sqrtOneMinusAlpha [[buffer(4)]],
    constant float& sqrtAlpha [[buffer(5)]],
    constant float& sigmaT [[buffer(6)]],
    constant float& dtCoeff [[buffer(7)]],
    uint id [[thread_position_in_grid]]
) {
    mg_euler_step_op(sample, modelOutput, prevSample, (int)numElements, sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff, id);
}

// Concatenates two embedding streams per token: out[token] = [emb1[token], emb2[token]] (text-encoder dual embeddings).
// emb1: [contextLen, dim1] f32 read; emb2: [contextLen, dim2] f32 read; out: [contextLen, dim1 + dim2] f32 write; contextLen, dim1, dim2: shape; tokenIdx, dimIdx: thread token and output dimension.
// Launch: 2D grid; x = token, y = output dimension.
inline void mg_concat_dual_emb_op(
    device const float* emb1,
    device const float* emb2,
    device float* out,
    int contextLen,
    int dim1,
    int dim2,
    uint2 id
) {
    uint tokenIdx = id.x;
    uint channelIdx = id.y;
    int totalDim = dim1 + dim2;
    if (tokenIdx >= (uint)contextLen || channelIdx >= (uint)totalDim) return;
    uint outIdx = tokenIdx * totalDim + channelIdx;
    if (channelIdx < (uint)dim1) {
        out[outIdx] = emb1[tokenIdx * dim1 + channelIdx];
    } else {
        out[outIdx] = emb2[tokenIdx * dim2 + (channelIdx - dim1)];
    }
}

// Broadcasts embedding rows for a batch of LM-head tokens: out[b, d] = table[tokenID[b], d].
// tokenIDPtr: [batchTokens] i32 read; table: [vocab, embDim] f32 read; out: [batchTokens, embDim] f32 write; embDim: row width; batchTokens: tokens; id: global thread index.
// Launch: 1D, at least batchTokens*embDim threads.
inline void mg_lm_head_broadcast_embed_op(
    device const int32_t* tokenIDPtr,
    device const float* table,
    device float* out,
    int embDim,
    int batchTokens,
    uint id
) {
    if (id >= (uint)(batchTokens * embDim)) return;
    int b = id / embDim;
    int d = id % embDim;
    int tokenID = tokenIDPtr[b];
    out[id] = table[tokenID * embDim + d];
}
// Gemma-4 per-layer-embedding update: for each (position, layer) a pleDim-wide slice of hidden . W^T (x projScale) is RMS-normalised with gamma, the dequantised token-embedding slice (x sqrt(pleDim)) is added and the sum is scaled by 1/sqrt(2).
// tokIds: [batch] i32 read; fallbackTok: token used when tokIds is null; inABase: hidden rows f32 read; pleEmbdPtr: token-embedding table (quant type in flags & 0xFF) or null; pleModelProjPtr: [dimM*dimN, dimK] f32 projection; pleProjNormPtr: [dimN] f32 gamma or null; out: [dimM, batch, dimN] f32 write; dimM, dimN, dimK: layers, pleDim, hidden size; projScale: projection scale; flags: embedding quant type; remaining arguments: threadgroup/wave indices and scratch.
// Launch: see ple_update_batched_kernel.
inline void mg_ple_update_batched_op(
    device const int* tokIds,
    int fallbackTok,
    device const float* inABase,
    device const uchar* pleEmbdPtr,
    device const float* pleModelProjPtr,
    device const float* pleProjNormPtr,
    device float* out,
    int dimM, int dimN, int dimK,
    float projScale,
    uint flags,
    uint groupIdx,
    uint simdGroupId,
    uint simdLaneId,
    uint tgSize,
    uint totalGroups,
    int batchSize
) {
    if (totalGroups == 0) totalGroups = 1;
    if (batchSize < 1) batchSize = 1;
    float invSqrt2 = 0.7071067811865475f;
    float tokScale = sqrt(float(dimN));
    int totalElements = dimM * dimN;
    int k4 = dimK & ~3;

    int numSimdPerGroup = (int)tgSize / 32;
    if (numSimdPerGroup == 0) numSimdPerGroup = 1;
    int totalSimd = (int)totalGroups * numSimdPerGroup;
    int mySimd = (int)(groupIdx * numSimdPerGroup + simdGroupId);

    int nItems = batchSize * dimM;
    for (int item = mySimd; item < nItems; item += totalSimd) {
        int tokIdx   = item / dimM;
        int layerIdx = item % dimM;
        int curTok = (tokIds != nullptr) ? tokIds[tokIdx] : fallbackTok;
        if (curTok < 0) curTok = 0;
        if (curTok >= 262144) curTok = 0;

        device const float* inA  = inABase + (size_t)tokIdx * (size_t)dimK;
        device const float4* inA4 = (device const float4*)inA;

        float localProj[8] = {0.0f};
        float sumSq = 0.0f;
        for (int e = 0; e < 8; e++) {
            int pe = (int)simdLaneId + e * 32;
            if (pe < dimN) {
                int globalElem = layerIdx * dimN + pe;
                float dotSum = 0.0f;
                if (pleModelProjPtr != nullptr) {
                    device const float* wRow  = pleModelProjPtr + (size_t)globalElem * (size_t)dimK;
                    device const float4* wRow4 = (device const float4*)wRow;
                    float4 acc4 = float4(0.0f);
                    for (int k = 0; k < k4; k += 4) {
                        acc4 = fma(inA4[k >> 2], wRow4[k >> 2], acc4);
                    }
                    dotSum = acc4.x + acc4.y + acc4.z + acc4.w;
                    for (int k = k4; k < dimK; k++) {
                        dotSum += inA[k] * wRow[k];
                    }
                }
                float pVal = dotSum * projScale;
                localProj[e] = pVal;
                sumSq += pVal * pVal;
            }
        }

        float totalSumSq = simd_sum(sumSq);
        float invScale = rsqrt(totalSumSq / float(dimN) + 1e-6f);

        for (int e = 0; e < 8; e++) {
            int pe = (int)simdLaneId + e * 32;
            if (pe < dimN) {
                int globalElem = layerIdx * dimN + pe;
                float gamma = (pleProjNormPtr != nullptr) ? pleProjNormPtr[pe] : 1.0f;
                float normedProj = localProj[e] * invScale * gamma;

                float tokVal = 0.0f;
                if (pleEmbdPtr != nullptr) {
                    uint qType = flags & 0xFF;
                    if (qType == 2 || qType == 12) { // Q4_K
                        int numSB = (totalElements + 255) / 256;
                        device const uchar* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 144);
                        uint sb = (uint)globalElem / 256;
                        uint l = (uint)globalElem % 256;
                        tokVal = mg_q4k_weight(rowPtr + sb * 144, (int)l);
                    } else if (qType == 6 || qType == 13) { // Q5_K
                        int numSB = (totalElements + 255) / 256;
                        device const uchar* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 176);
                        uint sb = (uint)globalElem / 256;
                        uint l = (uint)globalElem % 256;
                        tokVal = mg_q5k_weight(rowPtr + sb * 176, (int)l);
                    } else if (qType == 4 || qType == 14) { // Q6_K
                        int numSB = (totalElements + 255) / 256;
                        device const uchar* rowPtr = pleEmbdPtr + (size_t)curTok * (size_t)(numSB * 210);
                        uint sb = (uint)globalElem / 256;
                        uint l = (uint)globalElem % 256;
                        tokVal = mg_q6k_weight(rowPtr + sb * 210, (int)l);
                    } else if (qType == 3 || qType == 8) { // Q8_0 (UNTESTED on hardware)
                        device const uchar* bp = pleEmbdPtr + (size_t)curTok * (size_t)(totalElements / 32) * 34 + (size_t)(globalElem / 32) * 34;
                        tokVal = (float)(char)bp[2 + (globalElem % 32)] * mg_half_to_float((ushort)bp[0] | ((ushort)bp[1] << 8));
                    } else if (qType == 5 || qType == 30) { // BF16
                        device const ushort* rowPtr = (device const ushort*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                        uint u32 = (uint)rowPtr[globalElem] << 16;
                        tokVal = as_type<float>(u32);
                    } else if (qType == 1) { // FP16
                        device const half* rowPtr = (device const half*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                        tokVal = float(rowPtr[globalElem]);
                    } else { // FP32
                        device const float* rowPtr = (device const float*)pleEmbdPtr + (size_t)curTok * (size_t)totalElements;
                        tokVal = rowPtr[globalElem];
                    }
                }
                size_t outOffset = ((size_t)layerIdx * (size_t)batchSize + (size_t)tokIdx) * (size_t)dimN + (size_t)pe;
                out[outOffset] = (normedProj + tokVal * tokScale) * invSqrt2;
            }
        }
    }
}

// Gemma-4 per-layer-embedding update (eager launch): one threadgroup per (layer, position) slice.
// tokIds: [batch] i32 read; inABase: hidden rows f32 read; pleEmbdPtr: token-embedding table or null; pleModelProjPtr: f32 projection; pleProjNormPtr: [dimN] f32 gamma or null; out: [dimM, batch, dimN] f32 write; dStatePtr: runtime state words (batch = word 3) or null; dimM, dimN, dimK: layers, pleDim, hidden size; projScale: projection scale; flags: embedding quant type in the low byte.
// Launch: (dimM, batch rows strided over the grid) threadgroups.
kernel void ple_update_batched_kernel(
    device const int* tokIds [[buffer(0)]],
    device const float* inABase [[buffer(1)]],
    device const uchar* pleEmbdPtr [[buffer(2)]],
    device const float* pleModelProjPtr [[buffer(3)]],
    device const float* pleProjNormPtr [[buffer(4)]],
    device float* out [[buffer(5)]],
    device atomic_uint* dStatePtr [[buffer(6)]],
    constant int32_t& dimM [[buffer(7)]],
    constant int32_t& dimN [[buffer(8)]],
    constant int32_t& dimK [[buffer(9)]],
    constant float& projScale [[buffer(10)]],
    constant uint32_t& flags [[buffer(11)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint simdGroupId [[simdgroup_index_in_threadgroup]],
    uint simdLaneId [[thread_index_in_simdgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint totalGroups [[threadgroups_per_grid]]
) {
    // fallbackTok is 0: tokIds is always non-null in production (KernelBuilder.PLEUpdateWithScale
    // sets tokenIdsOffset every token via OP_ADVANCE_POS), so this fallback path is unreachable.
    // batchSize comes from VMRuntimeState word 3 (ActiveBatchSize), not a baked-in constant, so
    // this dispatch is correct for both decode (batchSize=1) and batched prefill (batchSize=
    // prompt length). See CompileProgramToICB's OpPLEUpdate case.
    int batchSize = dStatePtr ? (int)atomic_load_explicit(dStatePtr + 3, memory_order_relaxed) : 1;
    mg_ple_update_batched_op(tokIds, 0, inABase, pleEmbdPtr, pleModelProjPtr, pleProjNormPtr, out,
        dimM, dimN, dimK, projScale, flags, groupIdx, simdGroupId, simdLaneId, tgSize, totalGroups, batchSize);
}

// Dual-embedding concatenation (eager launch).
// emb1: [contextLen, dim1] f32 read; emb2: [contextLen, dim2] f32 read; out: [contextLen, dim1 + dim2] f32 write; contextLen, dim1, dim2: shape.
// Launch: 2D grid; x = token, y = output dimension.
kernel void concat_dual_emb_kernel(
    device const float* emb1 [[buffer(0)]],
    device const float* emb2 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& contextLen [[buffer(3)]],
    constant int32_t& dim1 [[buffer(4)]],
    constant int32_t& dim2 [[buffer(5)]],
    uint2 id [[thread_position_in_grid]]
) {
    mg_concat_dual_emb_op(emb1, emb2, out, (int)contextLen, (int)dim1, (int)dim2, id);
}

// Guidance rescale (eager launch).
// cond: [numElements] f32 read; out: [numElements] f32 read/write; numElements: element count; rescaleFactor: mix weight.
// Launch: a single threadgroup.
kernel void cfg_rescale_kernel(
    device const float* cond [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int32_t& numElements [[buffer(2)]],
    constant float& rescaleFactor [[buffer(3)]],
    uint tId [[thread_position_in_threadgroup]],
    uint simdLane [[thread_index_in_simdgroup]],
    uint simdId [[simdgroup_index_in_threadgroup]]
) {
    const uint kThreads = 256u;
    const uint kSimds = 8u; // kThreads / 32
    threadgroup float partC[kSimds];
    threadgroup float partO[kSimds];
    threadgroup float shared[2];

    int n = numElements;
    if (n <= 0) {
        return;
    }

    // Phase 1: means.
    float sumC = 0.0f, sumO = 0.0f;
    for (int i = (int)tId; i < n; i += (int)kThreads) {
        sumC += cond[i];
        sumO += out[i];
    }
    sumC = simd_sum(sumC);
    sumO = simd_sum(sumO);
    if (simdLane == 0u) {
        partC[simdId] = sumC;
        partO[simdId] = sumO;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tId == 0u) {
        float tc = 0.0f, to = 0.0f;
        for (uint i = 0; i < kSimds; ++i) {
            tc += partC[i];
            to += partO[i];
        }
        shared[0] = tc / (float)n;
        shared[1] = to / (float)n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float meanC = shared[0], meanO = shared[1];

    // Phase 2: standard deviations.
    float sqC = 0.0f, sqO = 0.0f;
    for (int i = (int)tId; i < n; i += (int)kThreads) {
        float dc = cond[i] - meanC;
        float d0 = out[i] - meanO;
        sqC += dc * dc;
        sqO += d0 * d0;
    }
    sqC = simd_sum(sqC);
    sqO = simd_sum(sqO);
    if (simdLane == 0u) {
        partC[simdId] = sqC;
        partO[simdId] = sqO;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tId == 0u) {
        float tc = 0.0f, to = 0.0f;
        for (uint i = 0; i < kSimds; ++i) {
            tc += partC[i];
            to += partO[i];
        }
        float stdC = sqrt(tc / (float)n);
        float stdO = sqrt(to / (float)n);
        // Matches the host implementation exactly, including the guard: a
        // degenerate CFG stddev leaves the ratio at 1 rather than exploding.
        float ratio = 1.0f;
        if (stdO > 1e-8f) {
            ratio = stdC / stdO;
        }
        shared[0] = rescaleFactor * ratio + (1.0f - rescaleFactor);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float factor = shared[0];

    // Phase 3: apply.
    for (int i = (int)tId; i < n; i += (int)kThreads) {
        out[i] = out[i] * factor;
    }
}

// Classifier-free guidance mix (eager launch).
// cond, uncond: [numElements] f32 read; out: [numElements] f32 write; numElements: element count; scale: guidance scale.
// Launch: 1D, at least numElements threads, 256 threads per threadgroup.
kernel void cfg_guidance_kernel(
    device const float* cond [[buffer(0)]],
    device const float* uncond [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& numElements [[buffer(3)]],
    constant float& scale [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    mg_cfg_guidance_op(cond, uncond, out, (int)numElements, scale, id);
}

// Builds the Euler scheduler tables on the device for numInferenceSteps evenly spaced timesteps (scaled-linear betas from betaStart to betaEnd, interpolated sigmas, sqrt(1-alpha_cumprod) and sqrt(alpha_cumprod) per step; numTrainTimesteps <= 1024, numInferenceSteps <= 255).
// outTimesteps: [numInferenceSteps] i32 write or null; outSigmas: [numInferenceSteps + 1] f32 write (last entry 0); outDtCoeffs (sigma[i+1] - sigma[i]), outSqrtOneMinusAlpha, outSqrtAlpha: [numInferenceSteps] f32 write (every output may be null); numTrainTimesteps, numInferenceSteps: counts; betaStart, betaEnd: beta range; tgAlphasCumprod [1024], tgAllSigmas [1024], tgSigmas [256]: threadgroup scratch.
// Launch: one threadgroup; threads stride over the steps.
inline void mg_compute_euler_schedule_op(
    device int* outTimesteps,
    device float* outSigmas,
    device float* outDtCoeffs,
    device float* outSqrtOneMinusAlpha,
    device float* outSqrtAlpha,
    int numTrainTimesteps,
    int numInferenceSteps,
    float betaStart,
    float betaEnd,
    uint tId,
    uint tgSize,
    threadgroup float* tgAlphasCumprod,
    threadgroup float* tgAllSigmas,
    threadgroup float* tgSigmas
) {
    if (numTrainTimesteps <= 0 || numInferenceSteps <= 0) return;
    if (numTrainTimesteps > 1024) numTrainTimesteps = 1024;
    if (numInferenceSteps > 255) numInferenceSteps = 255;

    float sqrtBetaStart = sqrt(betaStart);
    float sqrtBetaEnd = sqrt(betaEnd);

    if (tId == 0) {
        float prod = 1.0f;
        float invTrain = (numTrainTimesteps > 1) ? (1.0f / (float)(numTrainTimesteps - 1)) : 0.0f;
        for (int k = 0; k < numTrainTimesteps; k++) {
            float sqrtBeta = sqrtBetaStart + (float)k * invTrain * (sqrtBetaEnd - sqrtBetaStart);
            float beta = sqrtBeta * sqrtBeta;
            float alpha = 1.0f - beta;
            prod *= alpha;
            tgAlphasCumprod[k] = prod;
            tgAllSigmas[k] = sqrt((1.0f - prod) / prod);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float invInf = (numInferenceSteps > 1) ? (1.0f / (float)(numInferenceSteps - 1)) : 0.0f;
    for (int i = (int)tId; i < numInferenceSteps; i += (int)tgSize) {
        float tF = (float)(numTrainTimesteps - 1);
        if (numInferenceSteps > 1) {
            tF -= (float)i * (float)(numTrainTimesteps - 1) * invInf;
        }
        int tInt = (int)round(tF);
        if (tInt < 0) tInt = 0;
        if (tInt >= numTrainTimesteps) tInt = numTrainTimesteps - 1;

        if (outTimesteps != nullptr) {
            outTimesteps[i] = tInt;
        }

        int lowIdx = (int)floor(tF);
        int highIdx = (int)ceil(tF);
        if (lowIdx < 0) lowIdx = 0;
        if (highIdx >= numTrainTimesteps) highIdx = numTrainTimesteps - 1;
        float weight = tF - (float)lowIdx;
        float s = tgAllSigmas[lowIdx] * (1.0f - weight) + tgAllSigmas[highIdx] * weight;
        tgSigmas[i] = s;

        if (outSigmas != nullptr) {
            outSigmas[i] = s;
        }

        float ac = tgAlphasCumprod[tInt];
        if (outSqrtOneMinusAlpha != nullptr) {
            outSqrtOneMinusAlpha[i] = sqrt(1.0f - ac);
        }
        if (outSqrtAlpha != nullptr) {
            outSqrtAlpha[i] = sqrt(ac);
        }
    }

    if (tId == 0) {
        tgSigmas[numInferenceSteps] = 0.0f;
        if (outSigmas != nullptr) {
            outSigmas[numInferenceSteps] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tId; i < numInferenceSteps; i += (int)tgSize) {
        if (outDtCoeffs != nullptr) {
            outDtCoeffs[i] = tgSigmas[i + 1] - tgSigmas[i];
        }
    }
}

// Euler schedule tables (eager launch).
// outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha: as mg_compute_euler_schedule_op; numTrainTimesteps, numInferenceSteps, betaStart, betaEnd: schedule parameters.
// Launch: a single threadgroup.
kernel void euler_schedule_kernel(
    device int* outTimesteps [[buffer(0)]],
    device float* outSigmas [[buffer(1)]],
    device float* outDtCoeffs [[buffer(2)]],
    device float* outSqrtOneMinusAlpha [[buffer(3)]],
    device float* outSqrtAlpha [[buffer(4)]],
    constant int32_t& numTrainTimesteps [[buffer(5)]],
    constant int32_t& numInferenceSteps [[buffer(6)]],
    constant float& betaStart [[buffer(7)]],
    constant float& betaEnd [[buffer(8)]],
    uint tId [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    threadgroup float tgAlphasCumprod[1024];
    threadgroup float tgAllSigmas[1024];
    threadgroup float tgSigmas[256];
    mg_compute_euler_schedule_op(
        outTimesteps,
        outSigmas,
        outDtCoeffs,
        outSqrtOneMinusAlpha,
        outSqrtAlpha,
        (int)numTrainTimesteps,
        (int)numInferenceSteps,
        betaStart,
        betaEnd,
        tId,
        tgSize,
        tgAlphasCumprod,
        tgAllSigmas,
        tgSigmas
    );
}


// Gathers selected logits per token: out[b, i] = logits[b, indices[b*n + i]], or -INFINITY for an out-of-range index (the buffer is addressed by model output, so it is bounds-checked).
// logits: [batchTokens, vocabSize] f32 read; indices: [batchTokens*n] i32 read; out: [batchTokens*n] f32 write; n: indices per token; vocabSize: row length; batchTokens: tokens; id: global thread index.
// Launch: 1D, at least batchTokens*n threads.
inline void mg_gather_logits_op(device const float* logits , device const int* indices , device float* out , int n , int vocabSize , int batchTokens , uint id) {

    int total = batchTokens * n;
    if (n <= 0 || total <= 0 || id >= (uint)total) return;

    int b = (int)id / n;
    int token = indices[id];

    if (token < 0 || token >= vocabSize || b >= batchTokens) {
        out[id] = -INFINITY;
        return;
    }
    out[id] = logits[(long)b * (long)vocabSize + (long)token];
}

// Gathers selected logits per token (eager launch).
// logits: [batchTokens, vocabSize] f32 read; indices: [batchTokens*n] i32 read; out: [batchTokens*n] f32 write; n, vocabSize, batchTokens: shape.
// Launch: 1D, at least batchTokens*n threads, 256 threads per threadgroup.
kernel void gather_logits_kernel(
    device const float* logits [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int32_t& n [[buffer(3)]],
    constant int32_t& vocabSize [[buffer(4)]],
    constant int32_t& batchTokens [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    mg_gather_logits_op(logits, indices, out, (int)n, (int)vocabSize, (int)batchTokens, id);
}

// 1D convolution without padding (Mimi / SEANet audio codec convs keep their own streaming left context, so a pad here would double up with it); grouped and dilated.
// in: [inChan, inT] f32 read; weight: [outChan, inChan/groups, kernelSize] f32 read; bias: [outChan] f32 read or null; out: [outChan, outT] f32 write; inChan, outChan, inT, kernelSize, stride, dilation, groups, outT: geometry; t, oc: output time step and channel.
// Launch: 2D grid; x = output time step, y = output channel.
inline void mg_conv1d_op(
    device const float* in,
    device const float* weight,
    device const float* bias,
    device float* out,
    int inChan,
    int outChan,
    int inT,
    int kernelSize,
    int stride,
    int dilation,
    int groups,
    int outT,
    uint2 id
) {
    int t = (int)id.x;
    int oc = (int)id.y;
    if (t >= outT || oc >= outChan) return;

    int icPerGroup = inChan / groups;
    int ocPerGroup = outChan / groups;
    int g = (ocPerGroup > 0) ? (oc / ocPerGroup) : 0;
    int icStart = g * icPerGroup;

    float val = bias ? bias[oc] : 0.0f;
    int wBase = oc * icPerGroup * kernelSize;

    for (int k = 0; k < kernelSize; k++) {
        int ti = t * stride + k * dilation;
        if (ti < 0 || ti >= inT) continue;
        device const float* ip = in + icStart * inT + ti;
        device const float* wp = weight + wBase + k;
        int icl = 0;
        // Eight input / weight pairs loaded before their FMAs (one pair in flight made the channel walk latency bound);
        // the products are added in the same channel order.
        for (; icl + 8 <= icPerGroup; icl += 8) {
            float x[8], w[8];
            for (int u = 0; u < 8; u++) {
                x[u] = ip[(icl + u) * inT];
                w[u] = wp[(icl + u) * kernelSize];
            }
            for (int u = 0; u < 8; u++) val += x[u] * w[u];
        }
        for (; icl < icPerGroup; icl++) {
            val += ip[icl * inT] * wp[icl * kernelSize];
        }
    }
    out[oc * outT + t] = val;
}

// 1D convolution (eager launch).
// in, weight, bias, out: as mg_conv1d_op; inChan, outChan, inT, kernelSize, stride, dilation, groups, outT: geometry.
// Launch: 2D grid; x = output time step, y = output channel.
kernel void conv1d_kernel(
    device const float* in [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& inChan [[buffer(4)]],
    constant int32_t& outChan [[buffer(5)]],
    constant int32_t& inT [[buffer(6)]],
    constant int32_t& kernelSize [[buffer(7)]],
    constant int32_t& stride [[buffer(8)]],
    constant int32_t& dilation [[buffer(9)]],
    constant int32_t& groups [[buffer(10)]],
    constant int32_t& outT [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]]
) {
    mg_conv1d_op(in, weight, bias, out, (int)inChan, (int)outChan, (int)inT,
              (int)kernelSize, (int)stride, (int)dilation, (int)groups, (int)outT, gid);
}

// 1D transposed convolution without padding (see mg_conv1d_op); grouped.
// in: [inChan, inT] f32 read; weight: [inChan, outChan/groups, kernelSize] f32 read; bias: [outChan] f32 read or null; out: [outChan, outT] f32 write; inChan, outChan, inT, kernelSize, stride, groups, outT: geometry; t, oc: output time step and channel.
// Launch: 2D grid; x = output time step, y = output channel.
inline void mg_conv_transpose1d_op(
    device const float* in,
    device const float* weight,
    device const float* bias,
    device float* out,
    int inChan,
    int outChan,
    int inT,
    int kernelSize,
    int stride,
    int groups,
    int outT,
    uint2 id
) {
    int t = (int)id.x;
    int oc = (int)id.y;
    if (t >= outT || oc >= outChan) return;

    int icPerGroup = inChan / groups;
    int ocPerGroup = outChan / groups;
    int g = (ocPerGroup > 0) ? (oc / ocPerGroup) : 0;
    int ocl = (ocPerGroup > 0) ? (oc % ocPerGroup) : 0;
    int icStart = g * icPerGroup;

    float val = bias ? bias[oc] : 0.0f;

    for (int k = 0; k < kernelSize; k++) {
        int d = t - k;
        if (d < 0) break;              // k only grows, so every later k is worse
        if (d % stride != 0) continue;
        int ti = d / stride;
        if (ti >= inT) continue;
        device const float* ip = in + icStart * inT + ti;
        device const float* wp = weight + (icStart * ocPerGroup + ocl) * kernelSize + k;
        const int wStride = ocPerGroup * kernelSize;
        int icl = 0;
        // Eight pairs in flight, same channel order (as mg_conv1d_op).
        for (; icl + 8 <= icPerGroup; icl += 8) {
            float x[8], w[8];
            for (int u = 0; u < 8; u++) {
                x[u] = ip[(icl + u) * inT];
                w[u] = wp[(icl + u) * wStride];
            }
            for (int u = 0; u < 8; u++) val += x[u] * w[u];
        }
        for (; icl < icPerGroup; icl++) {
            val += ip[icl * inT] * wp[icl * wStride];
        }
    }
    out[oc * outT + t] = val;
}

// 1D transposed convolution (eager launch).
// in, weight, bias, out: as mg_conv_transpose1d_op; inChan, outChan, inT, kernelSize, stride, groups, outT: geometry.
// Launch: 2D grid; x = output time step, y = output channel.
kernel void conv_transpose1d_kernel(
    device const float* in [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int32_t& inChan [[buffer(4)]],
    constant int32_t& outChan [[buffer(5)]],
    constant int32_t& inT [[buffer(6)]],
    constant int32_t& kernelSize [[buffer(7)]],
    constant int32_t& stride [[buffer(8)]],
    constant int32_t& groups [[buffer(9)]],
    constant int32_t& outT [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    mg_conv_transpose1d_op(in, weight, bias, out, (int)inChan, (int)outChan, (int)inT,
                        (int)kernelSize, (int)stride, (int)groups, (int)outT, gid);
}
