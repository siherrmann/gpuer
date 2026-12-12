package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const tablesSetPad = int32(0x7fffffff)

func TestFirstInSet(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name  string
		k     int
		width int
		topI  []int32
		sets  [][]int32
		want  []int32
	}{
		{"FirstMemberWins", 4, 3, []int32{9, 5, 7, 2}, [][]int32{{2, 5, 7}}, []int32{5}},
		{"NoMemberGivesMinusOne", 3, 2, []int32{1, 2, 3}, [][]int32{{10, 20}}, []int32{-1}},
		{"NegativeCandidatesSkipped", 4, 2, []int32{-1, -1, 8, 4}, [][]int32{{4, 8}}, []int32{8}},
		{"PaddedSetAndSeveralRows", 3, 4, []int32{3, 4, 5, 6, 7, 8, 1, 1, 1}, [][]int32{{4, 5, tablesSetPad, tablesSetPad}, {tablesSetPad, tablesSetPad, tablesSetPad, tablesSetPad}, {1, 2, 3, 4}}, []int32{4, -1, 1}},
		{"EmptySetRow", 2, 1, []int32{0, 1}, [][]int32{{tablesSetPad}}, []int32{-1}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rows := len(tc.sets)
			var flat []int32
			for _, s := range tc.sets {
				flat = append(flat, s...)
			}
			dTop := h.AllocAndUploadBytes(t, i32Bytes(tc.topI))
			dSet := h.AllocAndUploadBytes(t, i32Bytes(flat))
			dOut := h.AllocDevice(t, int64(rows*4))
			defer func() {
				_ = h.Driver.Free(dTop)
				_ = h.Driver.Free(dSet)
				_ = h.Driver.Free(dOut)
			}()

			require.NoError(t, h.MathEng.FirstInSet(h.Ctx, dTop, dSet, dOut, rows, tc.k, tc.width))
			h.Synchronize(t)

			assert.Equal(t, tc.want, h.DownloadInts(t, dOut, rows))
		})
	}
}

func TestSinCosTable(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name        string
		rows, half  int
		layout      backend.SinCosLayout
		base, denom float32
	}{
		{"CosSinBase", 4, 8, backend.SINCOS_COS_SIN, 10000, 8},
		{"SinCosBase", 3, 16, backend.SINCOS_SIN_COS, 10000, 15},
		{"PairsBase", 5, 6, backend.SINCOS_SIN_COS_PAIRS, 1000, 6},
		{"ExplicitFreqs", 4, 7, backend.SINCOS_COS_SIN, 0, 0},
		{"ExplicitFreqsPairs", 2, 5, backend.SINCOS_SIN_COS_PAIRS, -1, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			pos := harness.GenerateRandomFloats(301, tc.rows, 0, 50)
			freqs := harness.GenerateRandomFloats(302, tc.half, 0.01, 2)
			dOut := h.AllocDevice(t, int64(tc.rows*2*tc.half*4))
			dPos, dFreq := h.AllocAndUploadFloats(t, pos), h.AllocAndUploadFloats(t, freqs)
			defer func() {
				_ = h.Driver.Free(dOut)
				_ = h.Driver.Free(dPos)
				_ = h.Driver.Free(dFreq)
			}()

			require.NoError(t, h.MathEng.SinCosTable(h.Ctx, dOut, dPos, dFreq, tc.rows, tc.half, tc.layout, tc.base, tc.denom))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.rows*2*tc.half)
			for r := 0; r < tc.rows; r++ {
				for i := 0; i < tc.half; i++ {
					f := float64(freqs[i])
					if tc.base > 0 {
						f = math.Exp(-math.Log(float64(tc.base)) * float64(i) / float64(tc.denom))
					}
					s, c := math.Sincos(float64(pos[r]) * f)
					o := got[r*2*tc.half:]
					switch tc.layout {
					case backend.SINCOS_COS_SIN:
						assert.InDelta(t, c, o[i], 1e-5, fmt.Sprintf("cos r%d i%d", r, i))
						assert.InDelta(t, s, o[tc.half+i], 1e-5, fmt.Sprintf("sin r%d i%d", r, i))
					case backend.SINCOS_SIN_COS:
						assert.InDelta(t, s, o[i], 1e-5, fmt.Sprintf("sin r%d i%d", r, i))
						assert.InDelta(t, c, o[tc.half+i], 1e-5, fmt.Sprintf("cos r%d i%d", r, i))
					default:
						assert.InDelta(t, s, o[2*i], 1e-5, fmt.Sprintf("sin r%d i%d", r, i))
						assert.InDelta(t, c, o[2*i+1], 1e-5, fmt.Sprintf("cos r%d i%d", r, i))
					}
				}
			}
		})
	}
}

func TestHannWindow(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name  string
		n     int
		denom float32
	}{
		{"Periodic400", 400, 400},
		{"Symmetric400", 400, 399},
		{"Periodic1024", 1024, 1024},
		{"Short", 5, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dOut := h.AllocDevice(t, int64(tc.n*4))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.HannWindow(h.Ctx, dOut, tc.n, tc.denom))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.n)
			for i := range got {
				assert.InDelta(t, 0.5-0.5*math.Cos(2*math.Pi*float64(i)/float64(tc.denom)), got[i], 1e-6, fmt.Sprintf("index %d", i))
			}
		})
	}
}

func TestDftBasis(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                string
		bins, frameLen, fft int
	}{
		{"Small", 5, 8, 16},
		{"WhisperLike", 201, 400, 400},
		{"FrameShorterThanFFT", 33, 48, 64},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			win := harness.GenerateRandomFloats(311, tc.frameLen, 0, 1)
			n := tc.bins * tc.frameLen
			dWin, dCos, dSin := h.AllocAndUploadFloats(t, win), h.AllocDevice(t, int64(n*4)), h.AllocDevice(t, int64(n*4))
			defer func() {
				_ = h.Driver.Free(dWin)
				_ = h.Driver.Free(dCos)
				_ = h.Driver.Free(dSin)
			}()

			require.NoError(t, h.MathEng.DftBasis(h.Ctx, dWin, dCos, dSin, tc.bins, tc.frameLen, tc.fft))
			h.Synchronize(t)

			gotC, gotS := h.DownloadFloats(t, dCos, n), h.DownloadFloats(t, dSin, n)
			for k := 0; k < tc.bins; k++ {
				for i := 0; i < tc.frameLen; i++ {
					s, c := math.Sincos(2 * math.Pi * float64((k*i)%tc.fft) / float64(tc.fft))
					w := float64(win[i])
					assert.InDelta(t, w*c, gotC[k*tc.frameLen+i], 1e-6, fmt.Sprintf("cos k%d n%d", k, i))
					assert.InDelta(t, w*s, gotS[k*tc.frameLen+i], 1e-6, fmt.Sprintf("sin k%d n%d", k, i))
				}
			}
		})
	}
}

func TestMelFilterBank(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name       string
		bins, mels int
		fmin, fmax float32
		sampleRate int
	}{
		{"Whisper80", 201, 80, 0, 8000, 16000},
		{"Band125To7600", 129, 40, 125, 7600, 16000},
		{"Tiny", 9, 3, 0, 4000, 8000},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dOut := h.AllocDevice(t, int64(tc.bins*tc.mels*4))
			defer h.Driver.Free(dOut)

			require.NoError(t, h.MathEng.MelFilterBank(h.Ctx, dOut, tc.bins, tc.mels, tc.fmin, tc.fmax, tc.sampleRate))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, tc.bins*tc.mels)
			want := melFilterBankOracle(tc.bins, tc.mels, float64(tc.fmin), float64(tc.fmax), tc.sampleRate)
			for i := range want {
				assert.InDelta(t, want[i], got[i], 2e-5, fmt.Sprintf("filter %d bin %d", i/tc.bins, i%tc.bins))
			}
		})
	}
}

// melFilterBankOracle follows transformers mel_filter_bank(norm=None, mel_scale="htk"): [mels, bins].
func melFilterBankOracle(bins, mels int, fmin, fmax float64, sampleRate int) []float64 {
	hzToMel := func(f float64) float64 { return 2595 * math.Log10(1+f/700) }
	melToHz := func(m float64) float64 { return 700 * (math.Pow(10, m/2595) - 1) }
	lo, hi := hzToMel(fmin), hzToMel(fmax)
	edges := make([]float64, mels+2)
	for i := range edges {
		edges[i] = melToHz(lo + (hi-lo)*float64(i)/float64(mels+1))
	}
	out := make([]float64, mels*bins)
	for m := 0; m < mels; m++ {
		for b := 0; b < bins; b++ {
			f := float64(sampleRate/2) * float64(b) / float64(bins-1)
			down := -(edges[m] - f) / (edges[m+1] - edges[m])
			up := (edges[m+2] - f) / (edges[m+2] - edges[m+1])
			out[m*bins+b] = math.Max(0, math.Min(down, up))
		}
	}
	return out
}
