package shaders

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// trMoe is a routed-expert setup: ids/tables for T tokens, K experts per token and Q4_1 stacks WG, WU [NE, I, H] and WD [NE, H, I] with their dequantised values.
type trMoe struct {
	t, k, ne, h, i            int
	ids, counts, pairs, tiles []int32
	nTiles                    int
	wg, wu, wd                []byte
	dg, du, dd                []float32
	matBytes                  uint64
}

// trMoeBuild routes every token to expert 0 plus one of experts 1 and 2, so expert 0 fills two 128-row tiles.
func trMoeBuild() *trMoe {
	m := &trMoe{t: 140, k: 2, ne: 3, h: 64, i: 96}
	p := m.t * m.k
	m.ids = make([]int32, p)
	for t := 0; t < m.t; t++ {
		m.ids[t*2] = 0
		m.ids[t*2+1] = int32(1 + t%2)
	}
	m.counts, m.pairs, m.tiles, m.nTiles = trMoeTables(m.ids, m.t, m.ne)
	m.matBytes = uint64(m.i * (m.h / 32) * 20)
	m.wg, m.dg = trQ4Stack(201, m.ne, m.i, m.h)
	m.wu, m.du = trQ4Stack(202, m.ne, m.i, m.h)
	m.wd, m.dd = trQ4Stack(203, m.ne, m.h, m.i)
	return m
}

// trMoeTables builds counts, per-expert pair lists, the tile list and its length.
func trMoeTables(ids []int32, t, ne int) (counts, pairs, tiles []int32, nTiles int) {
	counts = make([]int32, ne)
	pairs = make([]int32, ne*t)
	for p, e := range ids {
		pairs[int(e)*t+int(counts[e])] = int32(p)
		counts[e]++
	}
	for e := 0; e < ne; e++ {
		for j := 0; j < (int(counts[e])+127)/128; j++ {
			tiles = append(tiles, int32(e), int32(j*128))
			nTiles++
		}
	}
	return counts, pairs, tiles, nTiles
}

// trQ4Stack quantises ne random rows x cols matrices to Q4_1 (f16 d, f16 m, 16 nibble bytes per 32 values) and returns the bytes and the values the kernels decode.
func trQ4Stack(seed int64, ne, rows, cols int) ([]byte, []float32) {
	vals := trSeq(seed, ne*rows*cols, -0.5, 0.5)
	out := make([]byte, 0, len(vals)/32*20)
	deq := make([]float32, len(vals))
	for b := 0; b < len(vals)/32; b++ {
		blk := vals[b*32 : (b+1)*32]
		lo, hi := blk[0], blk[0]
		for _, v := range blk {
			lo, hi = float32(math.Min(float64(lo), float64(v))), float32(math.Max(float64(hi), float64(v)))
		}
		dh, mh := trF16Bits((hi-lo)/15), trF16Bits(lo)
		d, m := trF16Val(dh), trF16Val(mh)
		var q [32]int
		for i, v := range blk {
			if d != 0 {
				q[i] = min(max(int(math.Round(float64((v-m)/d))), 0), 15)
			}
			deq[b*32+i] = d*float32(q[i]) + m
		}
		out = append(out, byte(dh), byte(dh>>8), byte(mh), byte(mh>>8))
		for j := 0; j < 16; j++ {
			out = append(out, byte(q[j]|q[j+16]<<4))
		}
	}
	return out, deq
}

func (m *trMoe) upload(t *testing.T, h *harness.Harness) (counts, pairs, tiles, nTiles backend.DevicePtr) {
	maxTiles := m.nTiles + 2
	tl := make([]int32, 2*maxTiles)
	copy(tl, m.tiles)
	return trUpI32(t, h, m.counts), trUpI32(t, h, m.pairs), trUpI32(t, h, tl), trUpI32(t, h, []int32{int32(m.nTiles)})
}

func (m *trMoe) grid(cols int) [3]uint32 {
	return [3]uint32{uint32((cols + 63) / 64), uint32(m.nTiles + 2), 1}
}

// weight is element (n, k) of expert e's dequantised [rows, cols] matrix rounded to bf16.
func trMoeW(deq []float32, e, rows, cols, n, k int) float64 {
	return float64(trBF16Round(deq[(e*rows+n)*cols+k]))
}

func TestMoeTrTopkKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name          string
		renorm        bool
		scale         float32
		ties          bool
		tokens, ne, k int
	}{{"Plain", false, 1, false, 9, 8, 3}, {"Renorm", true, 1, false, 9, 8, 3}, {"RenormScaled", true, 2.5, false, 9, 8, 3}, {"TiesPickLowestIndex", false, 1, true, 4, 6, 2}, {"WholeRowSelected", true, 1, false, 3, 4, 4}} {
		t.Run(tc.name, func(t *testing.T) {
			logits := trSeq(211, tc.tokens*tc.ne, -3, 3)
			if tc.ties {
				for i := range logits {
					logits[i] = float32(i % 2)
				}
			}
			dL, dIds, dW := trUp(t, h, logits), trZeros(t, h, tc.tokens*tc.k*4), trZeros(t, h, tc.tokens*tc.k*4)
			trRun(t, h, "moe_topk_kernel", [3]uint32{uint32((tc.tokens + 127) / 128), 1, 1}, [3]uint32{128, 1, 1}, []backend.DevicePtr{dL, dIds, dW},
				int32(tc.tokens), int32(tc.ne), int32(tc.k), trFlag(tc.renorm), tc.scale)

			wantIds, wantW := make([]int32, tc.tokens*tc.k), make([]float64, tc.tokens*tc.k)
			for r := 0; r < tc.tokens; r++ {
				taken := map[int]bool{}
				var total float64
				sel := make([]float64, tc.k)
				for j := 0; j < tc.k; j++ {
					best := -1
					for e := 0; e < tc.ne; e++ {
						if !taken[e] && (best < 0 || logits[r*tc.ne+e] > logits[r*tc.ne+best]) {
							best = e
						}
					}
					taken[best] = true
					wantIds[r*tc.k+j] = int32(best)
					sel[j] = 1 / (1 + math.Exp(-float64(logits[r*tc.ne+best])))
					total += sel[j]
				}
				for j := range sel {
					norm := 1.0
					if tc.renorm {
						norm = 1 / total
					}
					wantW[r*tc.k+j] = sel[j] * norm * float64(tc.scale)
				}
			}
			assert.Equal(t, wantIds, h.DownloadInts(t, dIds, len(wantIds)), "ids")
			trNear(t, h.DownloadFloats(t, dW, len(wantW)), wantW, 1e-6, 1e-5, "wts")
		})
	}
}

func TestMoeTrBucketKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name          string
		tokens, k, ne int
	}{{"SingleChunk", 20, 2, 4}, {"MultipleChunks", 130, 2, 5}, {"ExpertWithoutPairs", 6, 1, 8}} {
		t.Run(tc.name, func(t *testing.T) {
			p := tc.tokens * tc.k
			ids := make([]int32, p)
			for i := range ids {
				ids[i] = int32((i * 7 / 3) % min(tc.ne, 5))
			}
			wantCounts, wantPairs, _, _ := trMoeTables(ids, tc.tokens, tc.ne)
			dIds, dCounts, dPairs := trUpI32(t, h, ids), trZeros(t, h, tc.ne*4), trZeros(t, h, tc.ne*tc.tokens*4)
			trRun(t, h, "moe_bucket_kernel", [3]uint32{uint32(tc.ne), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dIds, dCounts, dPairs},
				int32(tc.tokens), int32(p))
			gotCounts, gotPairs := h.DownloadInts(t, dCounts, tc.ne), h.DownloadInts(t, dPairs, tc.ne*tc.tokens)
			assert.Equal(t, wantCounts, gotCounts, "counts")
			for e := 0; e < tc.ne; e++ {
				n := int(wantCounts[e])
				assert.Equal(t, wantPairs[e*tc.tokens:e*tc.tokens+n], gotPairs[e*tc.tokens:e*tc.tokens+n], "pairs of expert %d", e)
			}
		})
	}
}

func TestMoeTrTilesKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name   string
		counts []int32
	}{{"Mixed", []int32{130, 0, 5, 128, 129}}, {"AllEmpty", []int32{0, 0, 0}}, {"Single", []int32{1}}} {
		t.Run(tc.name, func(t *testing.T) {
			var want []int32
			for e, c := range tc.counts {
				for j := 0; j < int((c+127)/128); j++ {
					want = append(want, int32(e), int32(j*128))
				}
			}
			dCounts, dTiles, dN := trUpI32(t, h, tc.counts), trZeros(t, h, (len(want)+8)*4), trZeros(t, h, 4)
			trRun(t, h, "moe_tiles_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dCounts, dTiles, dN}, int32(len(tc.counts)))
			require.Equal(t, []int32{int32(len(want) / 2)}, h.DownloadInts(t, dN, 1), "nTiles")
			if len(want) > 0 {
				assert.Equal(t, want, h.DownloadInts(t, dTiles, len(want)), "tiles")
			}
		})
	}
}

func TestMoeTrGateupFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("RoutedExperts", func(t *testing.T) {
		m := trMoeBuild()
		p := m.t * m.k
		x := trSeq(221, m.t*m.h, -1, 1)
		counts, pairs, tiles, nTiles := m.upload(t, h)
		dX, dWG, dWU := trUp(t, h, x), trUpBytes(t, h, m.wg), trUpBytes(t, h, m.wu)
		dHg, dHu, dAct := trZeros(t, h, p*m.i*4), trZeros(t, h, p*m.i*4), trZeros(t, h, p*m.i*4)
		trRun(t, h, "moe_gate_up_fwd_kernel", m.grid(m.i), [3]uint32{256, 1, 1},
			[]backend.DevicePtr{dX, dWG, dWU, counts, pairs, tiles, nTiles, dHg, dHu, dAct}, int32(m.t), int32(m.k), int32(m.h), int32(m.i), m.matBytes)

		wantG, wantU, wantA := make([]float64, p*m.i), make([]float64, p*m.i), make([]float64, p*m.i)
		for pi := 0; pi < p; pi++ {
			e, tok := int(m.ids[pi]), pi/m.k
			for n := 0; n < m.i; n++ {
				var g, u float64
				for k := 0; k < m.h; k++ {
					xv := float64(trBF16Round(x[tok*m.h+k]))
					g += xv * trMoeW(m.dg, e, m.i, m.h, n, k)
					u += xv * trMoeW(m.du, e, m.i, m.h, n, k)
				}
				wantG[pi*m.i+n], wantU[pi*m.i+n], wantA[pi*m.i+n] = g, u, trAct(g, 0)*u
			}
		}
		trNear(t, h.DownloadFloats(t, dHg, p*m.i), wantG, 2e-3, 1e-3, "hg")
		trNear(t, h.DownloadFloats(t, dHu, p*m.i), wantU, 2e-3, 1e-3, "hu")
		trNear(t, h.DownloadFloats(t, dAct, p*m.i), wantA, 2e-3, 1e-3, "act")
	})
}

func TestMoeTrDownFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("RoutedExperts", func(t *testing.T) {
		m := trMoeBuild()
		p := m.t * m.k
		act := trSeq(222, p*m.i, -1, 1)
		counts, pairs, tiles, nTiles := m.upload(t, h)
		dA, dWD, dY := trUp(t, h, act), trUpBytes(t, h, m.wd), trZeros(t, h, p*m.h*4)
		trRun(t, h, "moe_down_fwd_kernel", m.grid(m.h), [3]uint32{256, 1, 1},
			[]backend.DevicePtr{dA, dWD, counts, pairs, tiles, nTiles, dY}, int32(m.t), int32(m.k), int32(m.h), int32(m.i), m.matBytes)
		want := make([]float64, p*m.h)
		for pi := 0; pi < p; pi++ {
			e := int(m.ids[pi])
			for n := 0; n < m.h; n++ {
				for k := 0; k < m.i; k++ {
					want[pi*m.h+n] += float64(trBF16Round(act[pi*m.i+k])) * trMoeW(m.dd, e, m.h, m.i, n, k)
				}
			}
		}
		trNear(t, h.DownloadFloats(t, dY, p*m.h), want, 2e-3, 1e-3, "y")
	})
}

func TestMoeTrCombineKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name      string
		hasShared bool
	}{{"WithShared", true}, {"WithoutShared", false}} {
		t.Run(tc.name, func(t *testing.T) {
			const tokens, hid, k = 7, 33, 3
			y, wts, shared := trSeq(231, tokens*k*hid, -1, 1), trSeq(232, tokens*k, 0, 1), trSeq(233, tokens*hid, -1, 1)
			dY, dW, dS, dOut := trUp(t, h, y), trUp(t, h, wts), trUp(t, h, shared), trZeros(t, h, tokens*hid*4)
			trRun(t, h, "moe_combine_fwd_kernel", trG1(tokens*hid), [3]uint32{256, 1, 1}, []backend.DevicePtr{dY, dW, dS, dOut},
				int32(tokens), int32(hid), int32(k), trFlag(tc.hasShared))
			want := make([]float64, tokens*hid)
			for tok := 0; tok < tokens; tok++ {
				for c := 0; c < hid; c++ {
					if tc.hasShared {
						want[tok*hid+c] = float64(shared[tok*hid+c])
					}
					for j := 0; j < k; j++ {
						want[tok*hid+c] += float64(wts[tok*k+j]) * float64(y[(tok*k+j)*hid+c])
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dOut, len(want)), want, 1e-5, 1e-5, "out")
		})
	}
}

func TestMoeTrDownBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("RoutedExperts", func(t *testing.T) {
		m := trMoeBuild()
		p := m.t * m.k
		dOut, wts := trSeq(241, m.t*m.h, -1, 1), trSeq(242, p, 0, 1)
		hg, hu := trSeq(243, p*m.i, -2, 2), trSeq(244, p*m.i, -1, 1)
		counts, pairs, tiles, nTiles := m.upload(t, h)
		dDo, dW, dWD, dHg, dHu := trUp(t, h, dOut), trUp(t, h, wts), trUpBytes(t, h, m.wd), trUp(t, h, hg), trUp(t, h, hu)
		oHg, oHu := trZeros(t, h, p*m.i*4), trZeros(t, h, p*m.i*4)
		trRun(t, h, "moe_down_bwd_kernel", m.grid(m.i), [3]uint32{256, 1, 1},
			[]backend.DevicePtr{dDo, dW, dWD, dHg, dHu, counts, pairs, tiles, nTiles, oHg, oHu}, int32(m.t), int32(m.k), int32(m.h), int32(m.i), m.matBytes)

		wantG, wantU := make([]float64, p*m.i), make([]float64, p*m.i)
		for pi := 0; pi < p; pi++ {
			e, tok := int(m.ids[pi]), pi/m.k
			for k := 0; k < m.i; k++ {
				var da float64
				for n := 0; n < m.h; n++ {
					a := trBF16Round(dOut[tok*m.h+n] * wts[pi])
					da += float64(a) * trMoeW(m.dd, e, m.h, m.i, n, k)
				}
				g, u := float64(hg[pi*m.i+k]), float64(hu[pi*m.i+k])
				wantG[pi*m.i+k] = da * u * trActGrad(g, 0)
				wantU[pi*m.i+k] = da * trAct(g, 0)
			}
		}
		trNear(t, h.DownloadFloats(t, oHg, p*m.i), wantG, 3e-3, 2e-3, "dhg")
		trNear(t, h.DownloadFloats(t, oHu, p*m.i), wantU, 3e-3, 2e-3, "dhu")
	})
}

func TestMoeTrGateupBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("RoutedExperts", func(t *testing.T) {
		m := trMoeBuild()
		p := m.t * m.k
		dhg, dhu := trSeq(251, p*m.i, -1, 1), trSeq(252, p*m.i, -1, 1)
		counts, pairs, tiles, nTiles := m.upload(t, h)
		dG, dU, dWG, dWU, dXp := trUp(t, h, dhg), trUp(t, h, dhu), trUpBytes(t, h, m.wg), trUpBytes(t, h, m.wu), trZeros(t, h, p*m.h*4)
		trRun(t, h, "moe_gate_up_bwd_kernel", m.grid(m.h), [3]uint32{256, 1, 1},
			[]backend.DevicePtr{dG, dU, dWG, dWU, counts, pairs, tiles, nTiles, dXp}, int32(m.t), int32(m.k), int32(m.h), int32(m.i), m.matBytes)
		want := make([]float64, p*m.h)
		for pi := 0; pi < p; pi++ {
			e := int(m.ids[pi])
			for k := 0; k < m.h; k++ {
				for n := 0; n < m.i; n++ {
					want[pi*m.h+k] += float64(trBF16Round(dhg[pi*m.i+n]))*trMoeW(m.dg, e, m.i, m.h, n, k) +
						float64(trBF16Round(dhu[pi*m.i+n]))*trMoeW(m.du, e, m.i, m.h, n, k)
				}
			}
		}
		trNear(t, h.DownloadFloats(t, dXp, p*m.h), want, 3e-3, 2e-3, "dxp")
	})
}

func TestMoeTrDwKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		hid  int
	}{{"Narrow", 40}, {"WiderThanBlock", 300}} {
		t.Run(tc.name, func(t *testing.T) {
			const tokens, k = 5, 3
			dOut, y := trSeq(261, tokens*tc.hid, -1, 1), trSeq(262, tokens*k*tc.hid, -1, 1)
			dDo, dY, dDw := trUp(t, h, dOut), trUp(t, h, y), trZeros(t, h, tokens*k*4)
			trRun(t, h, "moe_dw_kernel", [3]uint32{tokens * k, 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dDo, dY, dDw}, int32(tc.hid), int32(k))
			want := make([]float64, tokens*k)
			for p := range want {
				for c := 0; c < tc.hid; c++ {
					want[p] += float64(dOut[(p/k)*tc.hid+c]) * float64(y[p*tc.hid+c])
				}
			}
			trNear(t, h.DownloadFloats(t, dDw, len(want)), want, 1e-4, 1e-5, "dw")
		})
	}
}

func TestMoeTrDxsumKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, accumulate := range []bool{false, true} {
		name := "Overwrite"
		if accumulate {
			name = "Accumulate"
		}
		t.Run(name, func(t *testing.T) {
			const tokens, hid, k = 6, 37, 3
			dxp, dx0 := trSeq(271, tokens*k*hid, -1, 1), trSeq(272, tokens*hid, -1, 1)
			dP, dX := trUp(t, h, dxp), trUp(t, h, dx0)
			trRun(t, h, "moe_dxsum_kernel", trG1(tokens*hid), [3]uint32{256, 1, 1}, []backend.DevicePtr{dP, dX},
				int32(tokens), int32(hid), int32(k), trFlag(accumulate))
			want := make([]float64, tokens*hid)
			for tok := 0; tok < tokens; tok++ {
				for c := 0; c < hid; c++ {
					if accumulate {
						want[tok*hid+c] = float64(dx0[tok*hid+c])
					}
					for j := 0; j < k; j++ {
						want[tok*hid+c] += float64(dxp[(tok*k+j)*hid+c])
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dX, len(want)), want, 1e-5, 1e-5, "dx")
		})
	}
}

func TestMoeTrDlogitKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name   string
		renorm bool
		scale  float32
	}{{"Plain", false, 1}, {"Renorm", true, 1}, {"RenormScaled", true, 2.5}} {
		t.Run(tc.name, func(t *testing.T) {
			const tokens, ne, k = 5, 70, 3
			logits := trSeq(281, tokens*ne, -3, 3)
			ids := make([]int32, tokens*k)
			for i := range ids {
				ids[i] = int32((i/k*5 + i%k*23) % ne)
			}
			dw := trSeq(282, tokens*k, -1, 1)
			dL, dIds, dDw, dOut := trUp(t, h, logits), trUpI32(t, h, ids), trUp(t, h, dw), trUp(t, h, trSeq(283, tokens*ne, 5, 6))
			trRun(t, h, "moe_dlogit_kernel", [3]uint32{tokens, 1, 1}, [3]uint32{64, 1, 1}, []backend.DevicePtr{dL, dIds, dDw, dOut},
				int32(tokens), int32(ne), int32(k), trFlag(tc.renorm), tc.scale)

			want := make([]float64, tokens*ne)
			for tok := 0; tok < tokens; tok++ {
				s := make([]float64, k)
				var z, cross float64
				for j := 0; j < k; j++ {
					s[j] = 1 / (1 + math.Exp(-float64(logits[tok*ne+int(ids[tok*k+j])])))
					z += s[j]
				}
				for j := 0; j < k; j++ {
					cross += float64(dw[tok*k+j]) * s[j]
				}
				for j := 0; j < k; j++ {
					ds := float64(tc.scale) * float64(dw[tok*k+j])
					if tc.renorm {
						ds = float64(tc.scale) * (float64(dw[tok*k+j])/z - cross/(z*z))
					}
					want[tok*ne+int(ids[tok*k+j])] = ds * s[j] * (1 - s[j])
				}
			}
			trNear(t, h.DownloadFloats(t, dOut, len(want)), want, 1e-5, 1e-4, "dlogit")
		})
	}
}
