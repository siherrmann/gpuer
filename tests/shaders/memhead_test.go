package shaders

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/memhead"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMemHead(t *testing.T) {
	t.Run("MemHeadMatchesTheFormula", func(t *testing.T) {
		h := harness.New(t)
		t.Cleanup(h.Close)
		const d, V, dp, n, m = 48, 300, 256, 200, 5
		p := memhead.Params{KbE: 6, GammaE: 1.3, GammaC: 0.7, Kappa: 0.5, Eps: 0.02}
		head, err := memhead.New(h.Driver, h.MathEng, memhead.Config{Dim: d, Vocab: V, Dp: dp, KbC: 1.5, Seed: 3, Softcap: 30, Params: p, RowsMax: 4})
		require.NoError(t, err)
		t.Cleanup(func() { head.Close() })
		rng := rand.New(rand.NewSource(1))
		rows, toks := mhData(rng, n, d)
		orc := newOracle(d, V, dp, 1.5, 3, p, 30)
		orc.add(rows, toks)
		toks[n-1] = -1 // the last position has no successor
		orc.toks[n-1] = -1
		require.NoError(t, head.Write(h.Ctx, backend.MemHeadBatch{Keys: h.AllocAndUploadFloats(t, flat(rows)), N: n, Tokens: i32s(toks)}, 7, +1))
		places, _ := head.Len()
		require.EqualValues(t, n-1, places)

		// queries: a few stored rows (exact matches), a perturbed row and a far-away row
		var q [][]float32
		q = append(q, rows[3], rows[40], rows[150])
		pert := append([]float32(nil), rows[10]...)
		for i := range pert {
			pert[i] += float32(rng.NormFloat64()) * 0.3
		}
		q = append(q, pert)
		far := make([]float32, d)
		for i := range far {
			far[i] = float32(rng.NormFloat64()) * 5
		}
		q = append(q, far)
		logits := make([]float32, m*V)
		for i := range logits {
			logits[i] = float32(rng.NormFloat64() * 4)
		}
		dQ := h.AllocAndUploadFloats(t, flat(q))
		dL := h.AllocAndUploadFloats(t, logits)
		require.NoError(t, head.Apply(h.Ctx, dQ, dL, m, V))
		h.Synchronize(t)
		got := h.DownloadFloats(t, dL, m*V)
		touched := 0
		for r := 0; r < m; r++ {
			want, active := orc.apply(q[r], logits[r*V:(r+1)*V])
			if !active {
				require.Equal(t, logits[r*V:(r+1)*V], got[r*V:(r+1)*V], "row %d has no evidence: untouched, bit for bit", r)
				continue
			}
			touched++
			maxd := 0.0
			for v := 0; v < V; v++ {
				maxd = math.Max(maxd, math.Abs(float64(got[r*V+v])-want[v]))
			}
			require.Less(t, maxd, 5e-3, "row %d", r)
		}
		require.GreaterOrEqual(t, touched, 3)

		// retract restores the model's own logits for a store that is empty again
		require.NoError(t, head.Retract(h.Ctx, 7))
		places, _ = head.Len()
		require.EqualValues(t, 0, places)
		dL2 := h.AllocAndUploadFloats(t, logits)
		require.NoError(t, head.Apply(h.Ctx, dQ, dL2, m, V))
		h.Synchronize(t)
		require.Equal(t, logits, h.DownloadFloats(t, dL2, m*V), "empty store: identity, bit for bit")

		// restore brings the old behaviour back
		require.NoError(t, head.Restore(h.Ctx, 7))
		dL3 := h.AllocAndUploadFloats(t, logits)
		require.NoError(t, head.Apply(h.Ctx, dQ, dL3, m, V))
		h.Synchronize(t)
		got3 := h.DownloadFloats(t, dL3, m*V)
		maxd := 0.0
		for i := range got {
			maxd = math.Max(maxd, math.Abs(float64(got[i]-got3[i])))
		}
		require.Less(t, maxd, 2e-3, "retract + restore returns to the same distribution")
	})

	t.Run("MemHeadMergeAndMarshal", func(t *testing.T) {
		h := harness.New(t)
		t.Cleanup(h.Close)
		const d, V, dp = 32, 120, 128
		cfg := memhead.Config{Dim: d, Vocab: V, Dp: dp, KbC: 1.5, Seed: 9, Params: memhead.Params{KbE: 5, GammaE: 1, GammaC: 0.5, Kappa: 0.5, Eps: 0.02}, RowsMax: 4}
		rng := rand.New(rand.NewSource(5))
		rowsA, toksA := mhData(rng, 120, d)
		rowsB, toksB := mhData(rng, 90, d)
		mk := func() *memhead.TwoScale {
			x, err := memhead.New(h.Driver, h.MathEng, cfg)
			require.NoError(t, err)
			t.Cleanup(func() { x.Close() })
			return x
		}
		write := func(x *memhead.TwoScale, rows [][]float32, toks []int, tag uint64) {
			require.NoError(t, x.Write(h.Ctx, backend.MemHeadBatch{Keys: h.AllocAndUploadFloats(t, flat(rows)), N: len(rows), Tokens: i32s(toks)}, tag, +1))
		}
		// order independence: A then B against B then A (same centring vector: both start from A's mean, so write A first in both and compare B-first with a shared mu through merge)
		full := mk()
		write(full, rowsA, toksA, 1)
		write(full, rowsB, toksB, 2)
		a := mk()
		write(a, rowsA, toksA, 1)
		b := mk()
		write(b, rowsA, toksA, 100) // fixes mu = mean(A), as in `full`
		require.NoError(t, b.Retract(h.Ctx, 100))
		write(b, rowsB, toksB, 2)
		require.NoError(t, a.Merge(h.Ctx, b))
		require.Error(t, a.Merge(h.Ctx, b), "same tags twice")
		q := flat(rowsB[:3])
		logits := make([]float32, 3*V)
		for i := range logits {
			logits[i] = float32(rng.NormFloat64() * 3)
		}
		run := func(x *memhead.TwoScale) []float32 {
			dL := h.AllocAndUploadFloats(t, logits)
			require.NoError(t, x.Apply(h.Ctx, h.AllocAndUploadFloats(t, q), dL, 3, V))
			h.Synchronize(t)
			return h.DownloadFloats(t, dL, 3*V)
		}
		g1, g2 := run(full), run(a)
		for i := range g1 {
			require.InDelta(t, g1[i], g2[i], 2e-3)
		}
		// marshal round trip
		var buf bytes.Buffer
		require.NoError(t, full.Marshal(&buf))
		re := mk()
		require.NoError(t, re.Unmarshal(h.Ctx, &buf))
		g3 := run(re)
		for i := range g1 {
			require.InDelta(t, g1[i], g3[i], 2e-3)
		}
		// a head of another fingerprint is refused
		cfg2 := cfg
		cfg2.Seed = 10
		other, err := memhead.New(h.Driver, h.MathEng, cfg2)
		require.NoError(t, err)
		t.Cleanup(func() { other.Close() })
		write(other, rowsA, toksA, 1)
		require.Error(t, full.Merge(h.Ctx, other))
	})
}

func newOracle(d, V, dp int, kbC float64, seed int64, p memhead.Params, cap float64) *mhOracle {
	rng := rand.New(rand.NewSource(seed))
	om := make([]float64, dp*d)
	for i := range om {
		om[i] = float64(float32(rng.NormFloat64()))
	}
	return &mhOracle{d: d, V: V, dp: dp, kbC: kbC, omega: om, p: p, cap: cap}
}

func mhData(rng *rand.Rand, n, d int) ([][]float32, []int) {
	// clustered head inputs: a few centres plus noise, so that kernels have structure
	centres := make([][]float32, 6)
	for c := range centres {
		centres[c] = make([]float32, d)
		for i := range centres[c] {
			centres[c][i] = float32(rng.NormFloat64()) * 2
		}
	}
	rows := make([][]float32, n)
	toks := make([]int, n)
	for i := range rows {
		c := rng.Intn(len(centres))
		rows[i] = make([]float32, d)
		for j := range rows[i] {
			rows[i][j] = centres[c][j] + float32(rng.NormFloat64())*0.5 + 3
		}
		toks[i] = 5*c + rng.Intn(5)
	}
	return rows, toks
}

func flat(rows [][]float32) []float32 {
	var o []float32
	for _, r := range rows {
		o = append(o, r...)
	}
	return o
}

func i32s(x []int) []int32 {
	o := make([]int32, len(x))
	for i, v := range x {
		o[i] = int32(v)
	}
	return o
}

func TestMemHeadScatter(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	ops := memHeadOpsOf(t, h)

	cases := []struct {
		name        string
		m, n, vocab int
		kb          float32
	}{
		{"SingleRow", 1, 40, 16, 4},
		{"ManyPlacesAcrossBlocks", 3, 700, 50, 6},
		{"SharpKernel", 2, 300, 10, 30},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			scores := harness.GenerateRandomFloats(1701, tc.m*tc.n, 0, 1)
			wt := harness.GenerateRandomFloats(1702, tc.n, 0.1, 2)
			tok := make([]int32, tc.n)
			for i := range tok {
				tok[i] = int32((i * 7) % tc.vocab)
			}
			// invalid places are ignored: token outside the vocabulary and non-positive weight
			tok[1], wt[3] = -1, 0
			tok[tc.n-1] = int32(tc.vocab)
			dScores, dTok, dWt := h.AllocAndUploadFloats(t, scores), h.AllocAndUploadBytes(t, i32Bytes(tok)), h.AllocAndUploadFloats(t, wt)
			dR := h.AllocAndUploadFloats(t, make([]float32, tc.m*tc.vocab))
			dZe := h.AllocAndUploadFloats(t, make([]float32, tc.m))
			defer func() {
				for _, p := range []backend.DevicePtr{dScores, dTok, dWt, dR, dZe} {
					_ = h.Driver.Free(p)
				}
			}()

			require.NoError(t, ops.MemHeadScatter(h.Ctx, dScores, dTok, dWt, dR, dZe, tc.m, tc.n, tc.vocab, tc.kb))
			h.Synchronize(t)

			wantR, wantZe := make([]float64, tc.m*tc.vocab), make([]float64, tc.m)
			for r := 0; r < tc.m; r++ {
				for i := 0; i < tc.n; i++ {
					if tok[i] < 0 || int(tok[i]) >= tc.vocab || wt[i] <= 0 {
						continue
					}
					w := float64(wt[i]) * math.Exp(float64(tc.kb)*(float64(scores[r*tc.n+i])-1))
					wantR[r*tc.vocab+int(tok[i])] += w
					wantZe[r] += w
				}
			}
			assertCloseRMS(t, h.DownloadFloats(t, dR, tc.m*tc.vocab), f64To32(wantR), 1e-5, "R")
			assertCloseRMS(t, h.DownloadFloats(t, dZe, tc.m), f64To32(wantZe), 1e-5, "Ze")
		})
	}
}

func TestMemHeadDictAdd(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	ops := memHeadOpsOf(t, h)

	cases := []struct {
		name           string
		n, dp, dictCap int
		sign           float32
	}{
		{"Add", 30, 64, 8, 1},
		{"Remove", 20, 300, 6, -1},
		{"SingleFeatureBlock", 5, 256, 3, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			phi := harness.GenerateRandomFloats(1711, tc.n*tc.dp, -1, 1)
			didx := make([]int32, tc.n)
			for i := range didx {
				didx[i] = int32(i%tc.dictCap) - 1 // -1 and 0 are skipped
			}
			start := harness.GenerateRandomFloats(1712, tc.dictCap*tc.dp, -1, 1)
			dS, dPhi, dIdx := h.AllocAndUploadFloats(t, start), h.AllocAndUploadFloats(t, phi), h.AllocAndUploadBytes(t, i32Bytes(didx))
			defer func() {
				for _, p := range []backend.DevicePtr{dS, dPhi, dIdx} {
					_ = h.Driver.Free(p)
				}
			}()

			require.NoError(t, ops.MemHeadDictAdd(h.Ctx, dS, dPhi, dIdx, tc.sign, tc.n, tc.dp))
			h.Synchronize(t)

			want := make([]float64, len(start))
			for i, v := range start {
				want[i] = float64(v)
			}
			for i := 0; i < tc.n; i++ {
				if didx[i] < 1 {
					continue
				}
				for j := 0; j < tc.dp; j++ {
					v := float64(tc.sign) * float64(phi[i*tc.dp+j])
					want[int(didx[i])*tc.dp+j] += v
					want[j] += v
				}
			}
			assertCloseF64(t, h.DownloadFloats(t, dS, len(start)), want, 1e-5, "S")
		})
	}
}

func TestMemHeadMix(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	ops := memHeadOpsOf(t, h)

	const vocab, dictCap = 64, 8
	cases := []struct {
		name       string
		m          int
		softcap    float32
		withStats  bool
		noEvidence bool
	}{
		{"MixesRows", 3, 0, true, false},
		{"SoftcappedLogits", 2, 30, true, false},
		{"WithoutStats", 2, 0, false, false},
		{"NegligibleEvidenceKeepsLogits", 2, 0, true, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const kappa, eps, gE, gC, nLive = 0.5, 0.02, 1.3, 0.7, 40
			logits := harness.GenerateRandomFloats(1721, tc.m*vocab, -6, 6)
			R := harness.GenerateRandomFloats(1722, tc.m*vocab, 0, 0.5)
			Ze := make([]float32, tc.m)
			for r := range Ze {
				for v := 0; v < vocab; v++ {
					Ze[r] += R[r*vocab+v]
				}
			}
			N := harness.GenerateRandomFloats(1723, tc.m*dictCap, 0, 3)
			dictIdx := make([]int32, vocab)
			for v := range dictIdx {
				dictIdx[v] = int32(v % dictCap)
			}
			if tc.noEvidence {
				for i := range R {
					R[i] = 0
				}
				for i := range Ze {
					Ze[i] = 0
				}
				for r := 0; r < tc.m; r++ {
					N[r*dictCap] = 0
				}
			}
			params := []float32{tc.softcap, kappa, eps, gE, gC, nLive, 0, 0}
			dLogits, dR, dZe := h.AllocAndUploadFloats(t, logits), h.AllocAndUploadFloats(t, R), h.AllocAndUploadFloats(t, Ze)
			dN, dIdx, dParams := h.AllocAndUploadFloats(t, N), h.AllocAndUploadBytes(t, i32Bytes(dictIdx)), h.AllocAndUploadFloats(t, params)
			dStats := h.AllocAndUploadFloats(t, make([]float32, tc.m*8))
			defer func() {
				for _, p := range []backend.DevicePtr{dLogits, dR, dZe, dN, dIdx, dParams, dStats} {
					_ = h.Driver.Free(p)
				}
			}()
			var stats backend.DevicePtr
			if tc.withStats {
				stats = dStats
			}

			require.NoError(t, ops.MemHeadMix(h.Ctx, dLogits, dR, dZe, dN, dIdx, dParams, stats, tc.m, vocab, dictCap))
			h.Synchronize(t)

			got := h.DownloadFloats(t, dLogits, tc.m*vocab)
			gotStats := h.DownloadFloats(t, dStats, tc.m*8)
			for r := 0; r < tc.m; r++ {
				x := make([]float64, vocab)
				mx := math.Inf(-1)
				for v := range x {
					x[v] = float64(logits[r*vocab+v])
					if tc.softcap > 0 {
						x[v] = float64(tc.softcap) * math.Tanh(x[v]/float64(tc.softcap))
					}
					mx = math.Max(mx, x[v])
				}
				var sum float64
				for _, xv := range x {
					sum += math.Exp(xv - mx)
				}
				lse := mx + math.Log(sum)
				pmax := 1 / sum
				c0 := kappa / math.Max(1-pmax+eps, 1e-6)
				zc := math.Max(float64(N[r*dictCap]), 0)
				wE, wC := gE*float64(Ze[r]), gC*zc/nLive
				active := wE+wC > 1e-9*c0
				for v := 0; v < vocab; v++ {
					want := float64(logits[r*vocab+v])
					if active {
						cn := 0.0
						if dictIdx[v] >= 1 {
							cn = math.Max(float64(N[r*dictCap+int(dictIdx[v])]), 0)
						}
						num := c0*math.Exp(x[v]-lse) + gE*float64(R[r*vocab+v]) + gC/nLive*cn
						want = math.Log(math.Max(num/(c0+wE+wC), 1e-30))
					}
					assert.InDelta(t, want, got[r*vocab+v], 2e-4, fmt.Sprintf("row %d vocab %d", r, v))
				}
				if tc.withStats {
					assert.InDelta(t, float64(Ze[r]), gotStats[r*8], 1e-5, "stats Ze")
					assert.InDelta(t, zc/nLive, gotStats[r*8+1], 1e-5, "stats N0/n")
					assert.InDelta(t, pmax, gotStats[r*8+2], 1e-5, "stats max p")
					assert.InDelta(t, c0, gotStats[r*8+3], 1e-4, "stats c0")
					assert.InDelta(t, lse, gotStats[r*8+5], 1e-4, "stats lse")
				}
			}
			assert.Equal(t, make([]float32, tc.m*vocab), h.DownloadFloats(t, dR, tc.m*vocab), "R cleared")
			assert.Equal(t, make([]float32, tc.m), h.DownloadFloats(t, dZe, tc.m), "Ze cleared")
		})
	}
}

func f64To32(v []float64) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(x)
	}
	return out
}

func memHeadOpsOf(t *testing.T, h *harness.Harness) backend.MemHeadOps {
	ops, ok := h.MathEng.(backend.MemHeadOps)
	require.True(t, ok, "every math engine implements backend.MemHeadOps")
	return ops
}
