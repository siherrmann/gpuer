package shaders

import (
	"fmt"
	"math"
	"sort"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPackedBilstm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("BiLSTMPacked_MatchesTorch", func(t *testing.T) {
		type cfg struct {
			name               string
			seq, inDim, hidden int
		}
		cases := []cfg{
			{"seq1 hid1", 1, 3, 1},
			{"seq1 hid4", 1, 5, 4},
			{"seq5 hid4", 5, 3, 4},
			{"seq16 hid16", 16, 8, 16},
			{"seq9 hid33 (ragged wave)", 9, 13, 33},
			{"seq20 hid64", 20, 32, 64},
			{"seq12 hid65", 12, 7, 65},
			{"seq10 hid128", 10, 40, 128},
			{"seq6 hid256", 6, 64, 256},
		}

		var tab []int32
		var params []float32
		dirs := make([][2]pkLSTMDir, len(cases))
		xs := make([][]float32, len(cases))
		outOff := make([]int, len(cases))
		total := 0
		for i, c := range cases {
			tab = append(tab, int32(c.seq), int32(c.inDim), int32(c.hidden))
			s := float32(2.0 / math.Sqrt(float64(c.hidden)))
			for d := 0; d < 2; d++ {
				seed := int64(6000 + 10*i + d)
				dp := pkLSTMDir{
					wih: harness.GenerateRandomFloats(seed*7+1, 4*c.hidden*c.inDim, -s, s),
					whh: harness.GenerateRandomFloats(seed*7+2, 4*c.hidden*c.hidden, -s, s),
					bih: harness.GenerateRandomFloats(seed*7+3, 4*c.hidden, -0.5, 0.5),
					bhh: harness.GenerateRandomFloats(seed*7+4, 4*c.hidden, -0.5, 0.5),
				}
				dirs[i][d] = dp
				params = append(params, dp.wih...)
				params = append(params, dp.whh...)
				params = append(params, dp.bih...)
				params = append(params, dp.bhh...)
			}
			xs[i] = audioRefSignal(int64(6900+i), 1, c.seq*c.inDim)
			for j := range xs[i] {
				xs[i][j] *= 2 // drive the gates into their non-linear range
			}
			params = append(params, xs[i]...)
			outOff[i] = total
			total += 2 * c.seq * c.hidden
		}
		want := harness.RunPyTorchReference(t, lstmRef, map[string]any{"cases": tab, "params": params})
		require.Len(t, want, total)

		for i, c := range cases {
			n := c.seq * c.hidden
			H := c.hidden
			gx, hhT := pkBiLSTMGates(dirs[i], xs[i], c.inDim, H)
			for _, nd := range []int{2, 1} {
				t.Run(fmt.Sprintf("%s/dirs%d", c.name, nd), func(t *testing.T) {
					dGx := h.AllocAndUploadFloats(t, gx)
					defer func() { _ = h.Driver.Free(dGx) }()
					dHH := h.AllocAndUploadFloats(t, hhT)
					defer func() { _ = h.Driver.Free(dHH) }()
					dStart := h.AllocAndUploadBytes(t, []byte{0, 0, 0, 0})
					defer func() { _ = h.Driver.Free(dStart) }()
					ln := int32(c.seq)
					dLen := h.AllocAndUploadBytes(t, []byte{byte(ln), byte(ln >> 8), byte(ln >> 16), byte(ln >> 24)})
					defer func() { _ = h.Driver.Free(dLen) }()
					dOut := h.AllocDevice(t, int64(nd*n*4))
					defer func() { _ = h.Driver.Free(dOut) }()
					require.NoError(t, h.MathEng.BiLSTMPacked(h.Ctx, dGx, dHH, dOut, dStart, dLen, 1, c.seq, H, nd))
					h.Synchronize(t)
					got := h.DownloadFloats(t, dOut, nd*n)
					// out is [seq, nd*H]: forward in columns 0..H-1, backward in H..2H-1; fp32 vs float64 reference accumulates error over the recurrence.
					for d := 0; d < nd; d++ {
						col := make([]float32, 0, n)
						for tt := 0; tt < c.seq; tt++ {
							col = append(col, got[tt*nd*H+d*H:tt*nd*H+(d+1)*H]...)
						}
						audioRefAssertClose(t, col, want[outOff[i]+d*n:outOff[i]+(d+1)*n], 2e-4, 1e-4)
					}
				})
			}
		}
	})

	// Several words share one threadgroup (S = 8 at H 64, S = 3 at H 384), each stopping at its own length; every word
	// is an independent LSTM over its tokens with the shared weights.
	t.Run("BiLSTMPacked_SeveralSequencesMatchTorch", func(t *testing.T) {
		const inDim = 16
		wordLens := []int{5, 9, 3, 7}
		for _, H := range []int{64, 384} {
			total := 0
			var starts, lens []int32
			for _, n := range wordLens {
				starts, lens = append(starts, int32(total)), append(lens, int32(n))
				total += n
			}
			s := float32(2.0 / math.Sqrt(float64(H)))
			var dps [2]pkLSTMDir
			for d := range dps {
				seed := int64(6500 + 10*H + d)
				dps[d] = pkLSTMDir{
					wih: harness.GenerateRandomFloats(seed*7+1, 4*H*inDim, -s, s),
					whh: harness.GenerateRandomFloats(seed*7+2, 4*H*H, -s, s),
					bih: harness.GenerateRandomFloats(seed*7+3, 4*H, -0.5, 0.5),
					bhh: harness.GenerateRandomFloats(seed*7+4, 4*H, -0.5, 0.5),
				}
			}
			x := audioRefSignal(int64(6990+H), 1, total*inDim)
			for j := range x {
				x[j] *= 2 // drive the gates into their non-linear range
			}
			var tab []int32
			var params []float32
			for w, n := range wordLens {
				tab = append(tab, int32(n), inDim, int32(H))
				for _, dp := range dps {
					params = append(append(append(append(params, dp.wih...), dp.whh...), dp.bih...), dp.bhh...)
				}
				params = append(params, x[int(starts[w])*inDim:(int(starts[w])+n)*inDim]...)
			}
			want := harness.RunPyTorchReference(t, lstmRef, map[string]any{"cases": tab, "params": params})
			require.Len(t, want, 2*total*H)
			gx, hhT := pkBiLSTMGates(dps, x, inDim, H)

			for _, nd := range []int{2, 1} {
				t.Run(fmt.Sprintf("hid%d/dirs%d", H, nd), func(t *testing.T) {
					dGx := h.AllocAndUploadFloats(t, gx)
					defer func() { _ = h.Driver.Free(dGx) }()
					dHH := h.AllocAndUploadFloats(t, hhT)
					defer func() { _ = h.Driver.Free(dHH) }()
					dStart := h.AllocAndUploadBytes(t, int32Bytes(starts))
					defer func() { _ = h.Driver.Free(dStart) }()
					dLen := h.AllocAndUploadBytes(t, int32Bytes(lens))
					defer func() { _ = h.Driver.Free(dLen) }()
					dOut := h.AllocDevice(t, int64(nd*total*H*4))
					defer func() { _ = h.Driver.Free(dOut) }()
					require.NoError(t, h.MathEng.BiLSTMPacked(h.Ctx, dGx, dHH, dOut, dStart, dLen, len(wordLens), total, H, nd))
					h.Synchronize(t)
					got := h.DownloadFloats(t, dOut, nd*total*H)
					// the reference holds per word its forward then its backward [n, H] block
					off := 0
					for w, n := range wordLens {
						for d := 0; d < nd; d++ {
							col := make([]float32, 0, n*H)
							for tt := int(starts[w]); tt < int(starts[w])+n; tt++ {
								col = append(col, got[tt*nd*H+d*H:tt*nd*H+(d+1)*H]...)
							}
							audioRefAssertClose(t, col, want[off+d*n*H:off+(d+1)*n*H], 2e-4, 1e-4)
						}
						off += 2 * n * H
					}
				})
			}
		}
	})
}

// pkLSTMDir is one direction of an LSTM layer in PyTorch's layout: W_ih [4H, in], W_hh [4H, H], both biases [4H].
type pkLSTMDir struct{ wih, whh, bih, bhh []float32 }

// pkBiLSTMGates is the host side of the packed BiLSTM tests: gate inputs gx = x W_ih^T + b_ih + b_hh per direction
// ([2][tokens, 4H]) and the transposed recurrent weights W_hh^T per direction ([2][H, 4H]).
func pkBiLSTMGates(dps [2]pkLSTMDir, x []float32, inDim, H int) (gx, hhT []float32) {
	tokens := len(x) / inDim
	gx = make([]float32, 0, 2*tokens*4*H)
	hhT = make([]float32, 0, 2*H*4*H)
	for _, dp := range dps {
		for tt := 0; tt < tokens; tt++ {
			for r := 0; r < 4*H; r++ {
				sum := float64(dp.bih[r]) + float64(dp.bhh[r])
				for k := 0; k < inDim; k++ {
					sum += float64(x[tt*inDim+k]) * float64(dp.wih[r*inDim+k])
				}
				gx = append(gx, float32(sum))
			}
		}
		for k := 0; k < H; k++ {
			for r := 0; r < 4*H; r++ {
				hhT = append(hhT, dp.whh[r*H+k])
			}
		}
	}
	return gx, hhT
}

const lstmRef = `
import torch.nn as nn
n = cases.numel() // 3
cur = 0
def take(cnt):
    global cur
    v = params[cur:cur+cnt]; cur += cnt
    return v
res = []
for i in range(n):
    seq, inp, hid = [int(v) for v in cases[i*3:(i+1)*3]]
    lstm = nn.LSTM(inp, hid, num_layers=1, bidirectional=True, batch_first=False).double()
    with torch.no_grad():
        for suffix in ("", "_reverse"):
            getattr(lstm, "weight_ih_l0" + suffix).copy_(take(4*hid*inp).view(4*hid, inp).double())
            getattr(lstm, "weight_hh_l0" + suffix).copy_(take(4*hid*hid).view(4*hid, hid).double())
            getattr(lstm, "bias_ih_l0" + suffix).copy_(take(4*hid).double())
            getattr(lstm, "bias_hh_l0" + suffix).copy_(take(4*hid).double())
        x = take(seq*inp).view(seq, 1, inp).double()
        y, _ = lstm(x)
    y = y[:, 0, :].float()
    res.append(y[:, :hid].reshape(-1))
    res.append(y[:, hid:].reshape(-1))
result = torch.cat(res).numpy()
`

func TestPackedF32ToF16(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name string
		n    int
	}{
		{"Single", 1},
		{"NotMultipleOfBlock", 1001},
		{"GridStrideBeyondMaxBlocks", 1100000},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := harness.GenerateRandomFloats(401, tc.n, -100, 100)
			dIn := pkF32(t, h, in)
			dOut := h.AllocDevice(t, int64(tc.n*2))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.ConvertF32ToF16(h.Ctx, dIn, dOut, tc.n))
			h.Synchronize(t)

			got := pkReadHalf(t, h, dOut, tc.n)
			for i, x := range in {
				assert.InDelta(t, x, got[i], math.Abs(float64(x))*5e-4+1e-4, fmt.Sprintf("index %d", i))
			}
		})
	}
}

func TestPackedGemmF16(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []pkGemmCase{
		{"NoActBias", 5, 45, 7, backend.ACT_NONE, true},
		{"GeluOddShape", 33, 70, 65, backend.ACT_GELU, true},
		{"ReluMultiTile", 130, 64, 130, backend.ACT_RELU, true},
		{"NoBias", 9, 16, 12, backend.ACT_NONE, false},
		{"SingleRow", 1, 33, 9, backend.ACT_GELU, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			pkGemmRun(t, h, tc, false, func(c pkGemmCase, p pkGemmBufs) error {
				return h.MathEng.DispatchKernel(h.Ctx, "packed_gemm_f16_kernel", [3]uint32{uint32((c.n + 63) / 64), uint32((c.m + 63) / 64), 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{p.a, p.w, p.bias, p.c}, []any{int32(c.m), int32(c.k), int32(c.n), int32(c.act), c.hasBias()})
			})
		})
	}

	// GemmBiasAct takes the matrix-unit kernel (packed_gemm_f16_wmma_kernel, which stages A as fp16) where the device has it
	// and k is a multiple of 32, the portable kernel otherwise; the oracle allows for A staged as fp16 so both paths pass.
	for _, tc := range []pkGemmCase{
		{"GemmBiasActGelu", 40, 48, 50, backend.ACT_GELU, true},
		{"GemmBiasActMatrixUnitShape", 40, 64, 70, backend.ACT_GELU, true},
		{"GemmBiasActMatrixUnitMultiTile", 130, 96, 135, backend.ACT_RELU, true},
		{"GemmBiasActMatrixUnitNoBias", 17, 32, 33, backend.ACT_NONE, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pkGemmRun(t, h, tc, true, func(c pkGemmCase, p pkGemmBufs) error {
				return h.MathEng.GemmBiasAct(h.Ctx, p.a, p.w, p.bias, p.c, c.m, c.k, c.n, c.act, backend.QUANT_FP_16)
			})
		})
	}

	t.Run("GemmBiasActRejectsFP32Weights", func(t *testing.T) {
		d := pkF32(t, h, make([]float32, 64))
		assert.Error(t, h.MathEng.GemmBiasAct(h.Ctx, d, d, nil, d, 2, 4, 4, backend.ACT_NONE, backend.QUANT_FP_32))
	})
}

func TestPackedSpanHidden(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name     string
		wordEnd  []int32
		maxWidth int
		mid      int
	}{
		{"TwoSequences", []int32{3, 3, 3, 7, 7, 7, 7}, 4, 10},
		{"WideMid", []int32{2, 2}, 3, 300},
		{"SingleWord", []int32{1}, 5, 8},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nW := len(tc.wordEnd)
			a := harness.GenerateRandomFloats(411, nW*tc.mid, -1, 1)
			b := harness.GenerateRandomFloats(412, nW*tc.mid, -1, 1)
			bias := harness.GenerateRandomFloats(413, tc.mid, -0.5, 0.5)
			dA, dB, dBias, dEnd := pkF32(t, h, a), pkF32(t, h, b), pkF32(t, h, bias), pkI32(t, h, tc.wordEnd)
			dOut := h.AllocDevice(t, int64(nW*tc.maxWidth*tc.mid*4))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.SpanHiddenPacked(h.Ctx, dA, dB, dBias, dOut, dEnd, nW, tc.maxWidth, tc.mid))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, nW*tc.maxWidth*tc.mid)
			for w := 0; w < nW; w++ {
				for width := 0; width < tc.maxWidth; width++ {
					e := w + width
					if e >= int(tc.wordEnd[w]) {
						e = w
					}
					for c := 0; c < tc.mid; c++ {
						want := math.Max(0, float64(a[w*tc.mid+c])+float64(b[e*tc.mid+c])+float64(bias[c]))
						assert.InDelta(t, want, got[(w*tc.maxWidth+width)*tc.mid+c], 1e-6, fmt.Sprintf("word %d width %d col %d", w, width, c))
					}
				}
			}
		})
	}
}

func TestPackedDebAttnTiled(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []pkDebCase{
		{name: "BothTerms", seqLens: []int{5, 20, 33}, nHeads: 2, headDim: 32, useC2P: true, useP2C: true},
		{name: "C2POnly", seqLens: []int{17}, nHeads: 1, headDim: 16, useC2P: true},
		{name: "P2COnly", seqLens: []int{9, 40}, nHeads: 2, headDim: 64, useP2C: true},
		{name: "NoPositionalTerms", seqLens: []int{12}, nHeads: 1, headDim: 32},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { pkDebRun(t, h, tc) })
	}
}

func TestPackedDebAttnWave(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	// head dims above 64 are served by the wave kernel only
	cases := []pkDebCase{
		{name: "Head128BothTerms", seqLens: []int{7, 40}, nHeads: 2, headDim: 128, useC2P: true, useP2C: true},
		{name: "Head96C2P", seqLens: []int{25}, nHeads: 1, headDim: 96, useC2P: true},
		{name: "Head128NoTerms", seqLens: []int{3, 5}, nHeads: 1, headDim: 128},
		// a head dim that is not a multiple of 4 takes the scalar dot products instead of the float4 ones
		{name: "Head6BothTermsScalarDots", seqLens: []int{7, 40}, nHeads: 3, headDim: 6, useC2P: true, useP2C: true},
		{name: "Head30BothTermsScalarDots", seqLens: []int{25, 9}, nHeads: 2, headDim: 30, useC2P: true, useP2C: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) { pkDebRun(t, h, tc) })
	}
}

func TestPackedRelBiasAttnWave(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name    string
		seqLens []int
		nHeads  int
		headDim int
		maxDist int
		scale   float32
		// kOff4 binds K four bytes into its buffer
		kOff4 bool
	}{
		{"T5NoScale", []int{6, 21}, 2, 32, 8, 1, false},
		{"DistanceClamped", []int{40}, 1, 64, 4, 0.125, false},
		{"Head128", []int{9}, 2, 128, 16, 0.088, false},
		// the head dim has to be a multiple of 32, so only a K that is not 16-byte aligned takes the scalar dot product
		{"UnalignedKScalarDots", []int{6, 21}, 2, 32, 8, 0.177, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			lay, err := backend.NewPackedLayout(h.Driver, tc.seqLens)
			require.NoError(t, err)
			defer lay.Free(h.Driver)
			hidden := tc.nHeads * tc.headDim
			rng := 2*tc.maxDist + 1
			q := harness.GenerateRandomFloats(421, lay.T*hidden, -0.5, 0.5)
			k := harness.GenerateRandomFloats(422, lay.T*hidden, -0.5, 0.5)
			v := harness.GenerateRandomFloats(423, lay.T*hidden, -1, 1)
			bias := harness.GenerateRandomFloats(424, rng*tc.nHeads, -1, 1)
			dQ, dK, dV, dBias := pkF32(t, h, q), pkF32(t, h, k), pkF32(t, h, v), pkF32(t, h, bias)
			if tc.kOff4 {
				dK = pkF32(t, h, append([]float32{0}, k...)).Offset(4, int64(len(k))*4)
			}
			dOut := h.AllocDevice(t, int64(lay.T*hidden*4))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.RelBiasAttentionPacked(h.Ctx, dQ, dK, dV, dBias, dOut, lay, tc.nHeads, tc.headDim, tc.maxDist, tc.scale))
			h.Synchronize(t)

			want := make([]float32, lay.T*hidden)
			off := 0
			for _, n := range tc.seqLens {
				for i := 0; i < n; i++ {
					for hh := 0; hh < tc.nHeads; hh++ {
						logits := make([]float64, n)
						for j := 0; j < n; j++ {
							var s float64
							for d := 0; d < tc.headDim; d++ {
								s += float64(q[(off+i)*hidden+hh*tc.headDim+d]) * float64(k[(off+j)*hidden+hh*tc.headDim+d])
							}
							rel := min(max(j-i, -tc.maxDist), tc.maxDist) + tc.maxDist
							logits[j] = float64(tc.scale)*s + float64(bias[rel*tc.nHeads+hh])
						}
						pkSoftmaxWeighted(logits, func(j, d int) float64 { return float64(v[(off+j)*hidden+hh*tc.headDim+d]) }, tc.headDim, want[(off+i)*hidden+hh*tc.headDim:])
					}
				}
				off += n
			}
			assertCloseF32(t, h.DownloadFloats(t, dOut, len(want)), want, 2e-4, "relbias attention")
		})
	}
}

func TestPackedSpanNMS(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name     string
		wordLens []int
		maxWidth int
		labels   int
		thr      float32
		quantize bool
	}{
		{"SingleSequence", []int{8}, 4, 3, 0.5, false},
		{"BatchWithShortSequences", []int{6, 1, 9, 2}, 4, 2, 0.4, false},
		{"ExactTies", []int{10, 7}, 3, 3, 0.5, true},
		{"NothingAboveThreshold", []int{5}, 3, 2, 0.999, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var wStart, wLen []int32
			total := 0
			for _, n := range tc.wordLens {
				wStart = append(wStart, int32(total))
				wLen = append(wLen, int32(n))
				total += n
			}
			probs := harness.GenerateRandomFloats(431, total*tc.maxWidth*tc.labels, 0, 1)
			if tc.quantize {
				for i := range probs {
					probs[i] = float32(math.Floor(float64(probs[i])*5) / 5)
				}
			}
			dProbs, dStart, dLen := pkF32(t, h, probs), pkI32(t, h, wStart), pkI32(t, h, wLen)
			dWork := h.AllocDevice(t, int64(2*total*tc.maxWidth*4))
			dSel := h.AllocDevice(t, int64(2*total*4))
			dScore := h.AllocDevice(t, int64(total*4))
			defer func() {
				_ = h.Driver.Free(dWork)
				_ = h.Driver.Free(dSel)
				_ = h.Driver.Free(dScore)
			}()

			require.NoError(t, h.MathEng.SpanNMS(h.Ctx, dProbs, dStart, dLen, dWork, dSel, dScore, len(tc.wordLens), total, tc.maxWidth, tc.labels, tc.thr))
			h.Synchronize(t)

			wantSel, wantScore := pkSpanNMSOracle(probs, tc.wordLens, tc.maxWidth, tc.labels, tc.thr)
			assert.Equal(t, wantSel, h.DownloadInts(t, dSel, 2*total))
			assert.Equal(t, wantScore, h.DownloadFloats(t, dScore, total))
		})
	}
}

func TestPackedThresholdCompact(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name string
		n    int
		thr  float32
	}{
		{"Single", 1, -1},
		{"NoneSelected", 100, 2},
		{"AllSelected", 100, -2},
		{"SeveralChunks", 5000, 0.3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vals := harness.GenerateRandomFloats(441, tc.n, -1, 1)
			dVals := pkF32(t, h, vals)
			dIdx, dVal, dCount := h.AllocDevice(t, int64(tc.n*4)), h.AllocDevice(t, int64(tc.n*4)), h.AllocDevice(t, 4)
			defer func() {
				_ = h.Driver.Free(dIdx)
				_ = h.Driver.Free(dVal)
				_ = h.Driver.Free(dCount)
			}()

			require.NoError(t, h.MathEng.ThresholdCompact(h.Ctx, dVals, dIdx, dVal, dCount, tc.n, tc.thr))
			h.Synchronize(t)

			var wantIdx []int32
			var wantVal []float32
			for i, v := range vals {
				if v > tc.thr {
					wantIdx = append(wantIdx, int32(i))
					wantVal = append(wantVal, v)
				}
			}
			count := int(h.DownloadInts(t, dCount, 1)[0])
			require.Equal(t, len(wantIdx), count)
			if count > 0 {
				assert.Equal(t, wantIdx, h.DownloadInts(t, dIdx, count))
				assert.Equal(t, wantVal, h.DownloadFloats(t, dVal, count))
			}
		})
	}
}

type pkGemmCase struct {
	name    string
	m, k, n int
	act     backend.ActKind
	bias    bool
}

func (c pkGemmCase) hasBias() int32 {
	if c.bias {
		return 1
	}
	return 0
}

type pkGemmBufs struct{ a, w, bias, c backend.DevicePtr }

// pkGemmRun uploads random operands (fp16 weights), runs launch and compares C = act(A . W^T + bias) with a float64 oracle.
// With mayHalfA the kernel may stage A as fp16, so the tolerance grows by the most that rounding A can move each sum.
func pkGemmRun(t *testing.T, h *harness.Harness, c pkGemmCase, mayHalfA bool, launch func(pkGemmCase, pkGemmBufs) error) {
	a := harness.GenerateRandomFloats(451, c.m*c.k, -1, 1)
	w := harness.GenerateRandomFloats(452, c.n*c.k, -1, 1)
	bias := harness.GenerateRandomFloats(453, c.n, -1, 1)
	wb := make([]byte, 2*len(w))
	for i, x := range w {
		u := f32ToF16(x)
		wb[2*i], wb[2*i+1] = byte(u), byte(u>>8)
		w[i] = f16ToF32(u)
	}
	p := pkGemmBufs{a: pkF32(t, h, a), w: pkBytes(t, h, wb), bias: pkF32(t, h, bias), c: h.AllocDevice(t, int64(c.m*c.n*4))}
	defer h.Driver.Free(p.c)
	if !c.bias {
		p.bias = nil
	}

	require.NoError(t, launch(c, p))
	h.Synchronize(t)

	got := h.DownloadFloats(t, p.c, c.m*c.n)
	for i := 0; i < c.m; i++ {
		for j := 0; j < c.n; j++ {
			s, halfErr := 0.0, 0.0
			if c.bias {
				s = float64(bias[j])
			}
			for kk := 0; kk < c.k; kk++ {
				x, y := float64(a[i*c.k+kk]), float64(w[j*c.k+kk])
				s += x * y
				if mayHalfA {
					halfErr += math.Abs(x-float64(f16ToF32(f32ToF16(float32(x))))) * math.Abs(y)
				}
			}
			switch c.act {
			case backend.ACT_GELU:
				s = 0.5 * s * (1 + math.Erf(s/math.Sqrt2))
			case backend.ACT_RELU:
				s = math.Max(s, 0)
			}
			// both activations have slope at most about 1.13, so the staging error scales by no more than that
			assert.InDelta(t, s, got[i*c.n+j], 2e-3+1.13*halfErr, fmt.Sprintf("C[%d,%d]", i, j))
		}
	}
}

type pkDebCase struct {
	name            string
	seqLens         []int
	nHeads, headDim int
	useC2P, useP2C  bool
}

// pkDebRun runs DisentangledAttentionPacked on random inputs and compares with a float64 DeBERTa disentangled-attention oracle.
func pkDebRun(t *testing.T, h *harness.Harness, c pkDebCase) {
	const posEbd, buckets, maxRel = 16, 16, 64
	lay, err := backend.NewPackedLayout(h.Driver, c.seqLens)
	require.NoError(t, err)
	defer lay.Free(h.Driver)
	hidden := c.nHeads * c.headDim
	scale := float32(math.Sqrt(float64(c.headDim) * 3))
	q := harness.GenerateRandomFloats(461, lay.T*hidden, -0.5, 0.5)
	k := harness.GenerateRandomFloats(462, lay.T*hidden, -0.5, 0.5)
	v := harness.GenerateRandomFloats(463, lay.T*hidden, -1, 1)
	pk := harness.GenerateRandomFloats(464, 2*posEbd*hidden, -0.5, 0.5)
	pq := harness.GenerateRandomFloats(465, 2*posEbd*hidden, -0.5, 0.5)
	dQ, dK, dV, dPK, dPQ := pkF32(t, h, q), pkF32(t, h, k), pkF32(t, h, v), pkF32(t, h, pk), pkF32(t, h, pq)
	dOut := h.AllocDevice(t, int64(lay.T*hidden*4))
	defer h.Driver.Free(dOut)

	require.NoError(t, h.MathEng.DisentangledAttentionPacked(h.Ctx, dQ, dK, dV, dPK, dPQ, dOut, lay, c.nHeads, c.headDim, posEbd, buckets, maxRel, scale, c.useC2P, c.useP2C))
	h.Synchronize(t)

	want := make([]float32, lay.T*hidden)
	off := 0
	for _, n := range c.seqLens {
		for i := 0; i < n; i++ {
			for hh := 0; hh < c.nHeads; hh++ {
				base := hh * c.headDim
				logits := make([]float64, n)
				for j := 0; j < n; j++ {
					pos := min(max(pkRelBucket(i-j, buckets, maxRel)+posEbd, 0), 2*posEbd-1)
					var s float64
					for d := 0; d < c.headDim; d++ {
						qd, kd := float64(q[(off+i)*hidden+base+d]), float64(k[(off+j)*hidden+base+d])
						s += qd * kd
						if c.useC2P {
							s += qd * float64(pk[pos*hidden+base+d])
						}
						if c.useP2C {
							s += kd * float64(pq[pos*hidden+base+d])
						}
					}
					logits[j] = s / float64(scale)
				}
				pkSoftmaxWeighted(logits, func(j, d int) float64 { return float64(v[(off+j)*hidden+base+d]) }, c.headDim, want[(off+i)*hidden+base:])
			}
		}
		off += n
	}
	assertCloseF32(t, h.DownloadFloats(t, dOut, len(want)), want, 2e-4, "disentangled attention")
}

// pkRelBucket is the DeBERTa log-bucketed relative position.
func pkRelBucket(relPos, bucketSize, maxPosition int) int {
	mid := bucketSize / 2
	abs := relPos
	if abs < 0 {
		abs = -abs
	}
	if relPos < mid && relPos > -mid {
		abs = mid - 1
	}
	if abs <= mid {
		return relPos
	}
	sign := 1
	if relPos < 0 {
		sign = -1
	}
	x := float32(math.Log(float64(float32(abs)/float32(mid)))) / float32(math.Log(float64(float32(maxPosition-1)/float32(mid)))) * float32(mid-1)
	return (int(math.Ceil(float64(x))) + mid) * sign
}

// pkSoftmaxWeighted writes out[d] = sum_j softmax(logits)[j] * value(j, d) for d < dim.
func pkSoftmaxWeighted(logits []float64, value func(j, d int) float64, dim int, out []float32) {
	mx := math.Inf(-1)
	for _, l := range logits {
		mx = math.Max(mx, l)
	}
	var sum float64
	acc := make([]float64, dim)
	for j, l := range logits {
		e := math.Exp(l - mx)
		sum += e
		for d := 0; d < dim; d++ {
			acc[d] += e * value(j, d)
		}
	}
	for d := 0; d < dim; d++ {
		out[d] = float32(acc[d] / sum)
	}
}

// pkSpanNMSOracle is the sequential greedy decode: best label per span above thr, spans by score descending (ties by span order), kept when no kept span overlaps.
func pkSpanNMSOracle(probs []float32, wordLens []int, maxWidth, labels int, thr float32) (sel []int32, score []float32) {
	total := 0
	for _, n := range wordLens {
		total += n
	}
	sel, score = make([]int32, 2*total), make([]float32, total)
	for i := 0; i < total; i++ {
		sel[2*i] = -1
	}
	w0 := 0
	for _, nw := range wordLens {
		type cand struct {
			w, width, label int
			p               float32
		}
		var cands []cand
		for w := 0; w < nw; w++ {
			for width := 0; width < maxWidth && w+width < nw; width++ {
				best, bp := -1, thr
				for c := 0; c < labels; c++ {
					if p := probs[((w0+w)*maxWidth+width)*labels+c]; p > bp {
						best, bp = c, p
					}
				}
				if best >= 0 {
					cands = append(cands, cand{w, width, best, bp})
				}
			}
		}
		sort.SliceStable(cands, func(i, j int) bool { return cands[i].p > cands[j].p })
		var kept []cand
		for _, c := range cands {
			overlap := false
			for _, k := range kept {
				if c.w <= k.w+k.width && k.w <= c.w+c.width {
					overlap = true
					break
				}
			}
			if !overlap {
				kept = append(kept, c)
				sel[2*(w0+c.w)], sel[2*(w0+c.w)+1], score[w0+c.w] = int32(c.label), int32(c.width), c.p
			}
		}
		w0 += nw
	}
	return sel, score
}

func pkBytes(t *testing.T, h *harness.Harness, b []byte) backend.DevicePtr {
	p := h.AllocAndUploadBytes(t, b)
	t.Cleanup(func() { _ = h.Driver.Free(p) })
	return p
}

func pkF32(t *testing.T, h *harness.Harness, v []float32) backend.DevicePtr {
	return pkBytes(t, h, f32Bytes(v))
}

func pkI32(t *testing.T, h *harness.Harness, v []int32) backend.DevicePtr {
	return pkBytes(t, h, i32Bytes(v))
}

func pkReadHalf(t *testing.T, h *harness.Harness, p backend.DevicePtr, n int) []float32 {
	b := make([]byte, 2*n)
	require.NoError(t, h.Driver.MemcpyD2H(b, p))
	out := make([]float32, n)
	for i := range out {
		out[i] = f16ToF32(uint16(b[2*i]) | uint16(b[2*i+1])<<8)
	}
	return out
}
