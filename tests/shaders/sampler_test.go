package shaders

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/spec/tree"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/require"
)

func TestSamplerRound(t *testing.T) {
	t.Run("SamplerRound_GreedyExact", func(t *testing.T) {
		e := newSmpEnv(t)
		rng := rand.New(rand.NewSource(11))
		const rows, K, histCap = 96, 64, 40
		in := newSmpIn(rows, 1, K, histCap)
		cfgs := make([]smpCfg, rows)
		hists := make([][]int32, rows)
		for s := 0; s < rows; s++ {
			randRow(rng, in.topV[s*K:(s+1)*K], in.topI[s*K:(s+1)*K], 50, s%2 == 0, s%5)
			cfgs[s] = smpGreedyCfgs[s%len(smpGreedyCfgs)]
			hl := rng.Intn(histCap + 1)
			for j := 0; j < hl; j++ {
				h := int32(rng.Intn(50))
				hists[s] = append(hists[s], h)
				in.hist[s*histCap+j] = h
			}
			in.setMeta(s, 0, cfgs[s], hl, 0, 0, int32(s))
		}
		// an all-unused row decides token 0
		for j := 0; j < K; j++ {
			in.topV[0*K+j], in.topI[0*K+j] = float32(math.Inf(-1)), -1
		}
		out := e.run(in)
		stride := backend.SamplerOutStride(1)
		for s := 0; s < rows; s++ {
			want := refArgmax(in.topV[s*K:(s+1)*K], in.topI[s*K:(s+1)*K], hists[s], cfgs[s])
			require.Equal(t, int32(0), out[s*stride], "row %d accepted", s)
			require.Equal(t, int32(1), out[s*stride+1], "row %d emitted", s)
			require.Equal(t, want, out[s*stride+2], "row %d (cfg %+v)", s, cfgs[s])
		}
	})

	t.Run("SamplerRound_GreedyTree", func(t *testing.T) {
		e := newSmpEnv(t)
		rng := rand.New(rand.NewSource(12))
		const rows, T, K, histCap = 64, 9, 32, 24
		in := newSmpIn(rows, T, K, histCap)
		trees := make([]*tree.Tree, rows)
		cfgs := make([]smpCfg, rows)
		hists := make([][]int32, rows)
		for s := 0; s < rows; s++ {
			nn := 1 + rng.Intn(T-1)
			if s%4 == 0 { // a chain
				trees[s] = &tree.Tree{Nodes: make([]tree.Node, nn)}
				for i := range trees[s].Nodes {
					trees[s].Nodes[i] = tree.Node{Parent: int32(i - 1), Weight: 1}
				}
			} else {
				trees[s] = randTree(rng, nn)
			}
			cfgs[s] = smpGreedyCfgs[s%len(smpGreedyCfgs)]
			for j := 0; j < rng.Intn(histCap); j++ {
				h := int32(rng.Intn(20))
				hists[s] = append(hists[s], h)
				in.hist[s*histCap+j] = h
			}
			for slot := 0; slot < T; slot++ {
				r := (s*T + slot) * K
				randRow(rng, in.topV[r:r+K], in.topI[r:r+K], 20, s%3 == 0, 0)
			}
			// Give every node the token the model picks at its parent slot with some probability so paths get accepted.
			for i := range trees[s].Nodes {
				ps := int(trees[s].Nodes[i].Parent) + 1
				r := (s*T + ps) * K
				tok := refArgmax(in.topV[r:r+K], in.topI[r:r+K], hists[s], cfgs[s])
				if rng.Intn(3) == 0 {
					tok = in.topI[r+rng.Intn(K)]
				}
				trees[s].Nodes[i].Token = tok
				in.tree[s*2*T+i], in.tree[s*2*T+T+i] = tok, int32(ps)
			}
			in.setMeta(s, 0, cfgs[s], len(hists[s]), len(trees[s].Nodes), 100, int32(s))
		}
		out := e.run(in)
		stride := backend.SamplerOutStride(T)
		accepted := 0
		for s := 0; s < rows; s++ {
			nn := len(trees[s].Nodes)
			choice := make([]int32, nn+1)
			for slot := 0; slot <= nn; slot++ {
				r := (s*T + slot) * K
				choice[slot] = refArgmax(in.topV[r:r+K], in.topI[r:r+K], hists[s], cfgs[s])
			}
			wantAcc, wantBonus := trees[s].AcceptGreedy(choice)
			o := out[s*stride : (s+1)*stride]
			require.Equal(t, int32(len(wantAcc)), o[0], "row %d accepted count", s)
			require.Equal(t, int32(len(wantAcc)+1), o[1], "row %d emitted count", s)
			for j, nd := range wantAcc {
				require.Equal(t, int32(nd), o[2+T+j], "row %d path node %d", s, j)
				require.Equal(t, trees[s].Nodes[nd].Token, o[2+j], "row %d emitted %d", s, j)
			}
			require.Equal(t, wantBonus, o[2+len(wantAcc)], "row %d bonus", s)
			for k := 0; k <= nn; k++ {
				require.Equal(t, choice[k], o[2+2*T+k], "row %d choice %d", s, k)
			}
			accepted += len(wantAcc)
		}
		require.Greater(t, accepted, rows/2, "the test must exercise accepted paths")
	})

	t.Run("SamplerRound_Distribution", func(t *testing.T) {
		e := newSmpEnv(t)
		const N, K, histCap = 40000, 24, 16
		rng := rand.New(rand.NewSource(13))
		vals, ids := make([]float32, K), make([]int32, K)
		randRow(rng, vals, ids, 40, false, 2)
		hist := []int32{ids[0], ids[0], ids[3], ids[5], 7}
		cfgs := []smpCfg{
			{temp: 1}, {temp: 0.7}, {temp: 1.6, topK: 6}, {temp: 1, topP: 0.8}, {temp: 1, minP: 0.1},
			{temp: 0.9, topP: 0.9, topK: 12, minP: 0.02}, {temp: 1, topP: 0.01}, // top-p smaller than the max probability
			{temp: 1, rep: 1.5, freq: 0.3, pres: 0.2}, {temp: 0.8, rep: 2.0, topP: 0.95},
		}
		for ci, cfg := range cfgs {
			in := newSmpIn(N, 1, K, histCap)
			in.seed = uint64(1000 + ci)
			for s := 0; s < N; s++ {
				copy(in.topV[s*K:], vals)
				copy(in.topI[s*K:], ids)
				copy(in.hist[s*histCap:], hist)
				in.setMeta(s, 0, cfg, len(hist), 0, 5, int32(s))
			}
			out := e.run(in)
			stride := backend.SamplerOutStride(1)
			counts := map[int32]int{}
			for s := 0; s < N; s++ {
				require.Equal(t, int32(1), out[s*stride+1])
				counts[out[s*stride+2]]++
			}
			support := refDist(vals, ids, hist, cfg)
			stat, df := chi2(t, counts, support, N)
			t.Logf("cfg %d %+v: support %d, chi2 %.1f / %d dof", ci, cfg, len(support), stat, df)
			requireChi2(t, "distribution", stat, df)
			if cfg.topP == 0.01 {
				require.Len(t, support, 1)
				require.Equal(t, N, counts[support[0].id], "top-p below the max probability keeps only the best token")
			}
		}
	})

	t.Run("SamplerRound_Edges", func(t *testing.T) {
		e := newSmpEnv(t)
		const rows, K = 5, 8
		in := newSmpIn(rows, 1, K, 4)
		in.gWidth = 4
		in.gScores, in.gIdx = make([]float32, rows*4), make([]int32, rows*4)
		for s := 0; s < rows; s++ {
			for j := 0; j < K; j++ {
				in.topV[s*K+j], in.topI[s*K+j] = float32(K-j), int32(100+j)
			}
			in.setMeta(s, 0, smpCfg{temp: 1}, 0, 0, 0, int32(s))
		}
		// row 0: every candidate unused -> token 0
		for j := 0; j < K; j++ {
			in.topV[j], in.topI[j] = float32(math.Inf(-1)), -1
		}
		in.setMeta(1, backend.SamplerFlagSkip, smpCfg{temp: 1}, 0, 0, 0, 1)
		in.setMeta(2, backend.SamplerFlagGrammar, smpCfg{temp: 1}, 0, 0, 0, 2)
		copy(in.gScores[2*4:], []float32{0.5, 3.5, 3.5, -1})
		copy(in.gIdx[2*4:], []int32{10, 20, 30, -1})
		in.setMeta(3, 0, smpCfg{temp: 0}, 0, 0, 0, 3) // greedy over exact ties: the first candidate
		in.setMeta(4, 0, smpCfg{temp: 1, topK: 1}, 0, 0, 0, 4)
		for j := 0; j < K; j++ { // row 3: all equal logits
			in.topV[3*K+j] = 1
		}
		out := e.run(in)
		stride := backend.SamplerOutStride(1)
		require.Equal(t, []int32{0, 1, 0}, out[0:3], "all-masked row")
		require.Equal(t, int32(0), out[stride+1], "skipped row emits nothing")
		require.Equal(t, []int32{0, 1, 20}, out[2*stride:2*stride+3], "grammar pick: best gathered score, first on ties")
		require.Equal(t, int32(100), out[3*stride+2], "greedy ties resolve to the first candidate")
		require.Equal(t, int32(100), out[4*stride+2], "top-k 1")
	})

	t.Run("SamplerRound_DeterministicAndBatchIndependent", func(t *testing.T) {
		e := newSmpEnv(t)
		const rows, K, T = 24, 16, 4
		rng := rand.New(rand.NewSource(14))
		in := newSmpIn(rows, T, K, 4)
		in.seed = 77
		cfg := smpCfg{temp: 1}
		for s := 0; s < rows; s++ {
			for slot := 0; slot < T; slot++ {
				r := (s*T + slot) * K
				randRow(rng, in.topV[r:r+K], in.topI[r:r+K], 30, false, 0)
			}
			for i := 0; i < 3; i++ {
				in.tree[s*2*T+i], in.tree[s*2*T+T+i] = in.topI[(s*T+i)*K], int32(i)
			}
			in.setMeta(s, 0, cfg, 0, 3, int32(40+s), int32(s))
		}
		a, b := e.run(in), e.run(in)
		require.Equal(t, a, b, "same seed, same results")
		in2 := *in
		in2.seed = 78
		require.NotEqual(t, a, e.run(&in2), "a different seed changes the stream")
		// sequence 7 alone gives the same record as inside the batch
		solo := newSmpIn(1, T, K, 4)
		solo.seed = in.seed
		copy(solo.topV, in.topV[7*T*K:8*T*K])
		copy(solo.topI, in.topI[7*T*K:8*T*K])
		copy(solo.tree, in.tree[7*2*T:8*2*T])
		solo.setMeta(0, 0, cfg, 0, 3, 47, 7)
		stride := backend.SamplerOutStride(T)
		require.Equal(t, a[7*stride:8*stride], e.run(solo), "results do not depend on how rows are batched")
	})

	t.Run("SamplerRound_SpeculativeExact", func(t *testing.T) {
		e := newSmpEnv(t)
		const N, K, T, histCap = 60000, 12, 5, 8
		for ci, cfg := range []smpCfg{{temp: 1}, {temp: 0.8, topP: 0.9, rep: 1.4, freq: 0.1}, {temp: 1.2, topK: 8, minP: 0.05}} {
			rng := rand.New(rand.NewSource(int64(20 + ci)))
			vals, ids := make([][]float32, T), make([][]int32, T)
			for s := range vals {
				vals[s], ids[s] = make([]float32, K), make([]int32, K)
				randRow(rng, vals[s], ids[s], 14, false, 1)
			}
			hist := []int32{ids[0][1], 3}
			// Tree: n0=a, n1=b (root children), n2=c (child of n0), n3=d (child of n2); slots 0 root, 1 n0, 2 n1, 3 n2, 4 n3.
			a, b := ids[0][0], ids[0][1]
			c := ids[1][0]
			d := ids[3][0]
			toks := []int32{a, b, c, d}
			par := []int32{0, 0, 1, 3}
			in := newSmpIn(N, T, K, histCap)
			in.seed = uint64(500 + ci)
			for s := 0; s < N; s++ {
				for slot := 0; slot < T; slot++ {
					copy(in.topV[(s*T+slot)*K:], vals[slot])
					copy(in.topI[(s*T+slot)*K:], ids[slot])
				}
				copy(in.tree[s*2*T:], toks)
				copy(in.tree[s*2*T+T:], par)
				copy(in.hist[s*histCap:], hist)
				in.setMeta(s, 0, cfg, len(hist), 4, 9, int32(s))
			}
			out := e.run(in)
			stride := backend.SamplerOutStride(T)
			// slot distributions given the path so far
			dist := func(slot int, path []int32) []smpCand {
				return refDist(vals[slot], ids[slot], append(append([]int32(nil), hist...), path...), cfg)
			}
			c0 := map[int32]int{}
			var c1a, c1b, c2 map[int32]int = map[int32]int{}, map[int32]int{}, map[int32]int{}
			n1a, n1b, n2 := 0, 0, 0
			accepted := 0
			for s := 0; s < N; s++ {
				o := out[s*stride : (s+1)*stride]
				c0[o[2]]++
				accepted += int(o[0])
				switch {
				case o[2] == a: // n0 accepted: next token is drawn at slot 1 given path [a]
					require.GreaterOrEqual(t, o[1], int32(2))
					c1a[o[3]]++
					n1a++
					if o[3] == c && o[1] >= 3 { // n2 accepted: next at slot 3 given [a, c]
						c2[o[4]]++
						n2++
					}
				case o[2] == b: // n1 accepted: leaf, bonus at slot 2 given [b]
					require.Equal(t, int32(2), o[1])
					c1b[o[3]]++
					n1b++
				}
			}
			st, df := chi2(t, c0, dist(0, nil), N)
			t.Logf("cfg %d first token: chi2 %.1f / %d, mean accepted nodes %.2f", ci, st, df, float64(accepted)/N)
			requireChi2(t, "first token marginal", st, df)
			st, df = chi2(t, c1a, dist(1, []int32{a}), n1a)
			requireChi2(t, "second token after a", st, df)
			st, df = chi2(t, c1b, dist(2, []int32{b}), n1b)
			requireChi2(t, "second token after b", st, df)
			if n2 > 2000 {
				st, df = chi2(t, c2, dist(3, []int32{a, c}), n2)
				requireChi2(t, "third token after a,c", st, df)
			}
			require.Greater(t, accepted, N/10, "drafts must be accepted sometimes")
		}
	})
}

type smpCand struct {
	id int32
	p  float64
}

func refPenalized(v float32, id int32, hist []int32, c smpCfg) float32 {
	if len(hist) == 0 || !(c.rep > 1.0 || c.freq != 0 || c.pres != 0) {
		return v
	}
	cnt := 0
	for _, h := range hist {
		if h == id {
			cnt++
		}
	}
	if cnt == 0 {
		return v
	}
	if c.rep > 1.0 {
		if v > 0 {
			v /= c.rep
		} else {
			v *= c.rep
		}
	}
	if c.freq != 0 || c.pres != 0 {
		v -= float32(cnt)*c.freq + c.pres
	}
	return v
}

func refArgmax(vals []float32, ids []int32, hist []int32, c smpCfg) int32 {
	var best int32
	var bv float32
	have := false
	for i := range vals {
		if ids[i] < 0 || math.IsInf(float64(vals[i]), -1) {
			continue
		}
		l := refPenalized(vals[i], ids[i], hist, c)
		if !have || l > bv {
			best, bv, have = ids[i], l, true
		}
	}
	return best
}

func refDist(vals []float32, ids []int32, hist []int32, c smpCfg) []smpCand {
	type cl struct {
		id int32
		l  float32
		i  int
	}
	var cs []cl
	for i := range vals {
		if ids[i] < 0 || math.IsInf(float64(vals[i]), -1) {
			continue
		}
		l := refPenalized(vals[i], ids[i], hist, c)
		if c.temp != 1.0 {
			l *= 1.0 / c.temp
		}
		cs = append(cs, cl{ids[i], l, i})
	}
	sort.SliceStable(cs, func(a, b int) bool { return cs[a].l > cs[b].l })
	if c.topK > 0 && c.topK < len(cs) {
		cs = cs[:c.topK]
	}
	if len(cs) == 0 {
		return nil
	}
	out := make([]smpCand, len(cs))
	var sum float64
	for i := range cs {
		out[i] = smpCand{cs[i].id, math.Exp(float64(cs[i].l - cs[0].l))}
		sum += out[i].p
	}
	for i := range out {
		out[i].p /= sum
	}
	cut := len(out)
	if c.minP > 0 {
		for i := 1; i < len(out); i++ {
			if out[i].p < float64(c.minP)*out[0].p {
				cut = i
				break
			}
		}
	}
	useP := c.topP > 0 && c.topP < 1
	if useP {
		var cum float64
		for i := 0; i < cut; i++ {
			cum += out[i].p
			if cum >= float64(c.topP) {
				cut = i + 1
				break
			}
		}
	}
	out = out[:cut]
	if cut < len(cs) || useP {
		sum = 0
		for _, o := range out {
			sum += o.p
		}
		for i := range out {
			out[i].p /= sum
		}
	}
	return out
}

func newSmpEnv(t *testing.T) *smpEnv {
	bh := harness.NewRaw(t)
	rs, ok := bh.Me.(backend.RoundSampler)
	require.True(t, ok, "every math engine implements backend.RoundSampler")
	if ks, ok := bh.Me.(backend.KernelSupport); ok {
		require.True(t, ks.HasKernel("sampler_round_kernel"), "sampler_round_kernel is not loaded")
	}
	t.Cleanup(bh.Close)
	return &smpEnv{t: t, bh: bh, rs: rs}
}

func newSmpIn(rows, tile, k, histCap int) *smpIn {
	return &smpIn{rows: rows, tile: tile, k: k, histCap: histCap,
		topV: make([]float32, rows*tile*k), topI: make([]int32, rows*tile*k),
		meta: make([]int32, rows*backend.SamplerMetaInts), tree: make([]int32, rows*2*tile),
		hist: make([]int32, rows*max(histCap, 1)), gWidth: 1,
		gScores: make([]float32, rows), gIdx: make([]int32, rows)}
}

func randRow(rng *rand.Rand, vals []float32, ids []int32, vocab int, ties bool, unused int) {
	k := len(vals)
	perm := rng.Perm(vocab)
	type pr struct {
		v  float32
		id int32
	}
	ps := make([]pr, k)
	for i := range ps {
		v := float32(rng.NormFloat64() * 2)
		if ties {
			v = float32(math.Round(float64(v)*2) / 2)
		}
		ps[i] = pr{v, int32(perm[i%vocab])}
	}
	sort.SliceStable(ps, func(a, b int) bool { return ps[a].v > ps[b].v })
	for i := range ps {
		vals[i], ids[i] = ps[i].v, ps[i].id
	}
	for i := k - unused; i < k; i++ {
		vals[i], ids[i] = float32(math.Inf(-1)), -1
	}
}

var smpGreedyCfgs = []smpCfg{
	{temp: 0}, {temp: 0, rep: 1.7}, {temp: 0, freq: 0.6}, {temp: 0, pres: 1.1}, {temp: 0, rep: 1.3, freq: 0.25, pres: 0.4},
	{temp: -1, rep: 2.5},
}

// randTree builds a random draft tree of n nodes (parents precede children).
func randTree(rng *rand.Rand, n int) *tree.Tree {
	tr := &tree.Tree{Nodes: make([]tree.Node, n)}
	for i := range tr.Nodes {
		tr.Nodes[i] = tree.Node{Parent: int32(rng.Intn(i+1) - 1), Weight: 1}
	}
	return tr
}

func chi2(t *testing.T, counts map[int32]int, support []smpCand, n int) (float64, int) {
	in := map[int32]bool{}
	var stat float64
	var restE, restO float64
	df := 0
	for _, c := range support {
		in[c.id] = true
		exp := c.p * float64(n)
		if exp < 5 {
			restE += exp
			restO += float64(counts[c.id])
			continue
		}
		d := float64(counts[c.id]) - exp
		stat += d * d / exp
		df++
	}
	if restE >= 5 {
		d := restO - restE
		stat += d * d / restE
		df++
	}
	for id, c := range counts {
		require.True(t, in[id] || c == 0, "token %d sampled %d times but is outside the support", id, c)
	}
	return stat, df - 1
}

func requireChi2(t *testing.T, name string, stat float64, df int) {
	if df < 1 {
		return
	}
	limit := float64(df) + 6*math.Sqrt(2*float64(df)) + 10
	require.Lessf(t, stat, limit, "%s: chi2 %.1f with %d dof exceeds %.1f", name, stat, df, limit)
}
