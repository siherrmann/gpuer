package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

type trChunkCase struct {
	name                          string
	t, nH, r0, k0, kr, ld, window int
	bidir, useSeg                 bool
	scale, capV                   float32
}

var trChunkCases = []trChunkCase{
	{"Causal", 8, 2, 0, 0, 8, 8, 0, false, false, 0.35, 0},
	{"SlidingWindow", 8, 2, 0, 0, 8, 8, 3, false, false, 0.35, 0},
	{"Bidirectional", 8, 2, 0, 0, 8, 8, 0, true, false, 0.35, 0},
	{"Softcap", 8, 2, 0, 0, 8, 8, 0, false, false, 0.35, 3},
	{"ChunkOffset", 10, 3, 4, 2, 7, 8, 0, false, false, 0.5, 0},
	{"PackedSegments", 8, 2, 0, 0, 8, 8, 0, false, true, 0.35, 0},
}

// trChunkSeg is the segment start per row used by the packed-batch cases (two segments, rows 0..4 and 5..).
func trChunkSeg(t int) []float32 {
	seg := make([]float32, t)
	for i := range seg {
		if i >= 5 {
			seg[i] = 5
		}
	}
	return seg
}

// trChunkRef returns P and lse of one softmax chunk; with lse != nil it recomputes P from that lse (mode 1).
func trChunkRef(tc trChunkCase, s, seg []float32, rows int, lse []float64) (p []float64, outLse []float64) {
	hs := rows * tc.ld
	p = make([]float64, tc.nH*hs)
	outLse = make([]float64, tc.t*tc.nH)
	score := func(raw float32) float64 {
		v := float64(raw) * float64(tc.scale)
		if tc.capV > 0 {
			v = float64(tc.capV) * math.Tanh(v/float64(tc.capV))
		}
		return v
	}
	for h := 0; h < tc.nH; h++ {
		for ri := 0; ri < rows; ri++ {
			i := tc.r0 + ri
			lo, hi := 0, i+1
			if tc.bidir {
				hi = tc.t
			} else if tc.window > 0 && i-tc.window+1 > 0 {
				lo = i - tc.window + 1
			}
			if tc.useSeg && !tc.bidir {
				lo = max(lo, int(seg[i]))
			}
			lo, hi = max(lo, tc.k0), min(hi, tc.k0+tc.kr)
			row := s[h*hs+ri*tc.ld:]
			var L float64
			if lse == nil {
				m := math.Inf(-1)
				for j := lo; j < hi; j++ {
					m = math.Max(m, score(row[j-tc.k0]))
				}
				var l float64
				for j := lo; j < hi; j++ {
					l += math.Exp(score(row[j-tc.k0]) - m)
				}
				L = m + math.Log(l)
				outLse[i*tc.nH+h] = L
			} else {
				L = lse[i*tc.nH+h]
			}
			for j := lo; j < hi; j++ {
				p[h*hs+ri*tc.ld+j-tc.k0] = math.Exp(score(row[j-tc.k0]) - L)
			}
		}
	}
	return p, outLse
}

func TestAttnChunkSoftmaxKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trChunkCases {
		for _, mode := range []int{0, 1} {
			t.Run(fmt.Sprintf("%s/Mode%d", tc.name, mode), func(t *testing.T) {
				rows := tc.t - tc.r0
				hs := rows * tc.ld
				s := trSeq(161, tc.nH*hs, -4, 4)
				seg := trChunkSeg(tc.t)
				wantP, wantLse := trChunkRef(tc, s, seg, rows, nil)

				lseIn := make([]float32, tc.t*tc.nH)
				if mode == 1 {
					for i, v := range wantLse {
						lseIn[i] = float32(v)
					}
				}
				dS, dP, dLse, dSeg := trUp(t, h, s), trZeros(t, h, tc.nH*hs*4), trUp(t, h, lseIn), trUp(t, h, seg)
				trRun(t, h, "attn_chunk_softmax_kernel", [3]uint32{uint32(rows), uint32(tc.nH), 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dS, dP, dLse, dSeg}, int32(tc.t), int32(tc.nH), int32(tc.r0), int32(tc.k0), int32(tc.kr), int32(tc.ld),
					uint64(hs), int32(tc.window), trFlag(tc.bidir), tc.scale, tc.capV, int32(mode), trFlag(tc.useSeg))

				trNear(t, h.DownloadFloats(t, dP, tc.nH*hs), wantP, 1e-5, 1e-4, "P")
				if mode == 0 {
					// only the rows of this chunk are written
					got := h.DownloadFloats(t, dLse, tc.t*tc.nH)
					trNear(t, got[tc.r0*tc.nH:], wantLse[tc.r0*tc.nH:], 1e-4, 1e-5, "lse")
				}
			})
		}
	}
}

func TestAttnChunkDsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []trChunkCase{trChunkCases[0], trChunkCases[3], trChunkCases[4]} {
		t.Run(tc.name, func(t *testing.T) {
			rows := tc.t - tc.r0
			hs := rows * tc.ld
			s := trSeq(162, tc.nH*hs, -4, 4)
			p, _ := trChunkRef(tc, s, trChunkSeg(tc.t), rows, nil)
			pf := make([]float32, len(p))
			for i, v := range p {
				pf[i] = float32(v)
			}
			dp, delta := trSeq(163, tc.nH*hs, -1, 1), trSeq(164, tc.t*tc.nH, -1, 1)

			dS, dPf, dDp, dDelta := trUp(t, h, s), trUp(t, h, pf), trUp(t, h, dp), trUp(t, h, delta)
			trRun(t, h, "attn_chunk_ds_kernel", [3]uint32{uint32(rows), uint32(tc.nH), 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dS, dPf, dDp, dDelta}, int32(tc.t), int32(tc.nH), int32(tc.r0), int32(tc.k0), int32(tc.kr), int32(tc.ld),
				uint64(hs), tc.scale, tc.capV)

			want := make([]float64, len(dp))
			for hd := 0; hd < tc.nH; hd++ {
				for ri := 0; ri < rows; ri++ {
					for j := 0; j < tc.kr; j++ {
						idx := hd*hs + ri*tc.ld + j
						pv := float64(pf[idx])
						g := pv * (float64(dp[idx]) - float64(delta[(tc.r0+ri)*tc.nH+hd]))
						if tc.capV > 0 && pv != 0 {
							r := float64(tc.capV) * math.Tanh(float64(s[idx])*float64(tc.scale)/float64(tc.capV)) / float64(tc.capV)
							g *= 1 - r*r
						}
						want[idx] = g * float64(tc.scale)
					}
				}
			}
			got := h.DownloadFloats(t, dDp, len(dp))
			// columns past kr in the padded row are not part of the chunk and stay as uploaded
			for hd := 0; hd < tc.nH; hd++ {
				for ri := 0; ri < rows; ri++ {
					for j := tc.kr; j < tc.ld; j++ {
						idx := hd*hs + ri*tc.ld + j
						want[idx] = float64(dp[idx])
					}
				}
			}
			trNear(t, got, want, 1e-5, 1e-4, "dS")
		})
	}
}

func TestAttnSinkFixKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []trChunkCase{trChunkCases[0], trChunkCases[4]} {
		t.Run(tc.name, func(t *testing.T) {
			rows := tc.t - tc.r0
			hs := rows * tc.ld
			s := trSeq(165, tc.nH*hs, -4, 4)
			p, lse := trChunkRef(tc, s, trChunkSeg(tc.t), rows, nil)
			pf, lsef := make([]float32, len(p)), make([]float32, len(lse))
			for i, v := range p {
				pf[i] = float32(v)
			}
			for i, v := range lse {
				lsef[i] = float32(v)
			}
			sinks := trSeq(166, tc.nH, -2, 2)

			dP, dLse, dSinks := trUp(t, h, pf), trUp(t, h, lsef), trUp(t, h, sinks)
			trRun(t, h, "attn_sink_fix_kernel", [3]uint32{uint32(rows), uint32(tc.nH), 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dP, dLse, dSinks}, int32(tc.t), int32(tc.nH), int32(tc.r0), int32(tc.kr), int32(tc.ld), uint64(hs))

			wantP, wantLse := make([]float64, len(p)), make([]float64, len(lse))
			copy(wantLse, lse)
			for i := range p {
				wantP[i] = p[i]
			}
			for hd := 0; hd < tc.nH; hd++ {
				for ri := 0; ri < rows; ri++ {
					i := tc.r0 + ri
					L, z := float64(lsef[i*tc.nH+hd]), float64(sinks[hd])
					ln := math.Max(L, z) + math.Log(math.Exp(L-math.Max(L, z))+math.Exp(z-math.Max(L, z)))
					wantLse[i*tc.nH+hd] = ln
					for j := 0; j < tc.kr; j++ {
						wantP[hd*hs+ri*tc.ld+j] = float64(pf[hd*hs+ri*tc.ld+j]) * math.Exp(L-ln)
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dP, len(p)), wantP, 1e-5, 1e-4, "P")
			trNear(t, h.DownloadFloats(t, dLse, len(lse)), wantLse, 1e-5, 1e-5, "lse")
		})
	}
}
