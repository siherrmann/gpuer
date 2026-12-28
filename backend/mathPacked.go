package backend

import (
	"fmt"

	"github.com/siherrmann/gpuer/core/intconv"
)

// ActKind selects the activation fused into the epilogue of GemmBiasAct.
type ActKind int32

const (
	ACT_NONE ActKind = 0 // no activation
	ACT_GELU ActKind = 1 // erf GELU: 0.5 x (1 + erf(x / sqrt 2))
	ACT_RELU ActKind = 2 // max(x, 0)
)

// PackedLayout describes a batch of variable-length sequences packed back to back on one padding-free token axis (the layout
// the extract encoders use). All arrays are int32 device buffers owned by the layout; free them with Free.
//
//	TokStart[i], TokLen[i]  first token and length of the sequence token i belongs to ([T] each)
//	Tiles[t]                first query token of 16-query tile t; tiles never cross a sequence ([NTiles]); a platform that does
//	                        not tile attention ignores it
type PackedLayout struct {
	TokStart, TokLen, Tiles DevicePtr
	T, NTiles, MaxLen       int
}

// PackedTileQueries is the number of consecutive query tokens of one PackedLayout tile.
const PackedTileQueries = 16

// NewPackedLayout uploads the layout arrays of the sequences with the given lengths (all > 0).
func NewPackedLayout(drv GPUDriver, seqLens []int) (*PackedLayout, error) {
	var start, length, tiles []int32
	off := 0
	l := &PackedLayout{}
	for _, n := range seqLens {
		if n <= 0 {
			return nil, fmt.Errorf("PackedLayout: sequence length %d", n)
		}
		for q := 0; q < n; q++ {
			start = append(start, int32(off))
			length = append(length, intconv.To[int32](n))
		}
		for q := 0; q < n; q += PackedTileQueries {
			tiles = append(tiles, int32(off+q))
		}
		off += n
		l.MaxLen = max(l.MaxLen, n)
	}
	if off == 0 {
		return nil, fmt.Errorf("PackedLayout: no tokens")
	}
	l.T, l.NTiles = off, len(tiles)
	var err error
	if l.TokStart, err = AllocSlice(drv, start); err != nil {
		return nil, err
	}
	if l.TokLen, err = AllocSlice(drv, length); err != nil {
		l.Free(drv)
		return nil, err
	}
	if l.Tiles, err = AllocSlice(drv, tiles); err != nil {
		l.Free(drv)
		return nil, err
	}
	return l, nil
}

// Free releases the layout's device buffers.
func (l *PackedLayout) Free(drv GPUDriver) {
	for _, p := range []DevicePtr{l.TokStart, l.TokLen, l.Tiles} {
		if p != nil {
			_ = drv.Free(p)
		}
	}
	l.TokStart, l.TokLen, l.Tiles = nil, nil, nil
}

// packedOps are the operations of the GLiNER / GLiREL extract path (and any padding-free packed encoder): one implementation per
// platform (cpu, rocm, cuda, metal), no host fallback.
type packedOps interface {
	// GemmWeightType is the weight element type GemmBiasAct computes fastest with on this platform: QUANT_FP_16 where matrix
	// units / fp16 weight streaming pay off (rocm, cuda, metal), QUANT_FP_32 on the CPU. Every platform accepts QUANT_FP_16 weights
	// produced by ConvertF32ToF16; the GPU platforms accept only QUANT_FP_16.
	GemmWeightType() QuantType

	// ConvertF32ToF16 converts n float32 values to IEEE half precision (weights are converted once at load time).
	ConvertF32ToF16(ctx DriverContext, in, out DevicePtr, n int) error

	// GemmBiasAct: c[m,n] = act(a[m,k] . w[n,k]^T + bias[n]); a and c are float32 row-major, w is [n,k] row-major in wType
	// (QUANT_FP_32 or QUANT_FP_16), accumulation in float32, any k. bias may be nil (no bias). One fused kernel: no separate
	// bias / activation passes.
	GemmBiasAct(ctx DriverContext, a, w, bias, c DevicePtr, m, k, n int, act ActKind, wType QuantType) error

	// DisentangledAttentionPacked: DeBERTa-v2/v3 disentangled self-attention over the packed sequences of lay, softmax inside the
	// kernel, no padding. q, k, v, out are [T, nHeads*headDim] (head h in columns h*headDim..), posKey / posQuery are the
	// [2*posEbdSize, nHeads*headDim] pos_key / pos_query projections of the layer-normed relative embedding. scale is the
	// attention divisor sqrt(headDim * (1 + c2p + p2c)).
	DisentangledAttentionPacked(ctx DriverContext, q, k, v, posKey, posQuery, out DevicePtr, lay *PackedLayout,
		nHeads, headDim, posEbdSize, positionBuckets, maxRelativePositions int, scale float32, useC2P, useP2C bool) error

	// RelBiasAttentionPacked: T5-style self-attention over the packed sequences of lay with a learned relative-position bias per
	// head, softmax inside the kernel, no padding. q, k, v, out are [T, nHeads*headDim]. bias is [2*maxDist+1, nHeads] float32:
	// the logit of query i and key j (of the same sequence) is scale * q_i.k_j + bias[clamp(j-i, -maxDist, maxDist)+maxDist][h]
	// (T5 passes scale = 1: no 1/sqrt(d) scaling; the bias rows are the bucket embedding rows gathered per relative distance).
	RelBiasAttentionPacked(ctx DriverContext, q, k, v, bias, out DevicePtr, lay *PackedLayout, nHeads, headDim, maxDist int, scale float32) error

	// BiLSTMPacked runs a single-layer LSTM over nSeq sequences packed on one word axis, bidirectional (dirs = 2) or forward only
	// (dirs = 1, a plain unidirectional LSTM) (sequence s covers
	// words wordStart[s] .. wordStart[s]+wordLen[s]-1; int32 device arrays). gx = [dirs][totalWords, 4H] are the gate inputs
	// x W_ih^T + b_ih + b_hh of the forward (and, with dirs = 2, the backward) direction (a GemmBiasAct each), hhT = [dirs][H, 4H] the
	// transposed recurrent weights W_hh^T. out is [totalWords, dirs*H]: the forward hidden states in columns 0..H-1, the backward
	// ones (processed from each sequence's end, written at their original positions) in H..2H-1. PyTorch gate order i, f, g, o.
	BiLSTMPacked(ctx DriverContext, gx, hhT, out, wordStart, wordLen DevicePtr, nSeq, totalWords, hiddenDim, dirs int) error

	// SpanNMS decodes the GLiNER span scores on the device: threshold + greedy non-maximum suppression, one result list per
	// sequence. probs is [totalWords, maxWidth, nLabels] float32 (sigmoid scores; sequence s covers the words wordStart[s] ..
	// wordStart[s]+wordLen[s]-1, int32 device arrays; the span (w, width) covers the words w..w+width and exists when w+width <
	// wordLen). The result equals the sequential greedy procedure: candidates (span, label) with p > threshold sorted by p
	// descending (ties by generation order start, width, label), a candidate is kept when it overlaps no kept candidate. work is an
	// int32 scratch buffer of 2*totalWords*maxWidth elements. Outputs per global word w: outSel[2w] = label of the kept span that
	// starts at w (-1 if none), outSel[2w+1] = its width, outScore[w] = its score (kept spans never overlap, so at most one span
	// starts at a word).
	SpanNMS(ctx DriverContext, probs, wordStart, wordLen, work, outSel, outScore DevicePtr, nSeq, totalWords, maxWidth, nLabels int, threshold float32) error

	// ThresholdCompact is an ordered stream compaction: the elements vals[i] > threshold (i < n) are written in index order as
	// outIdx[k] = i (int32) and outVal[k] = vals[i]; count[0] (int32) is their number. outIdx / outVal need room for n elements.
	ThresholdCompact(ctx DriverContext, vals, outIdx, outVal, count DevicePtr, n int, threshold float32) error

	// SpanHiddenPacked is the first layer of the GLiNER span representation, factorised over the concatenation (exact algebra
	// relu(cat(S,E)) W1^T + b1 = relu(S) W1a^T + relu(E) W1b^T + b1): a and b are the per-word [nWords, mid] products
	// relu(S) W1a^T and relu(E) W1b^T; out[s, :] = relu(a[w] + b[e] + bias) for span s = w*maxWidth + width, end word
	// e = w + width when e < wordEnd[w] (the end of w's sequence, int32 device array [nWords]) else e = w. out is [nWords*maxWidth, mid].
	SpanHiddenPacked(ctx DriverContext, a, b, bias, out, wordEnd DevicePtr, nWords, maxWidth, mid int) error
}
