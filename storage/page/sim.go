package page

import (
	"math"
	"math/rand"
	"sort"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Workload is a layout-independent list of record accesses per query: Adj nodes (adjacency read during
// spreading activation) and Res nodes (unit text read for the final result).
type Workload struct {
	Off    []int32 // per query: [Off[q],Off[q+1]) into Nodes
	Nodes  []int32 // records touched (adjacency reads then result reads)
	Useful []int32 // per query: useful bytes (adjacency of expanded + text of results)
	NAdj   []int32 // per query: how many leading Nodes are adjacency reads (the rest are result-text reads)
	UAdj   []int32 // per query: useful bytes of the adjacency reads
}

// Q is the number of queries.
func (w *Workload) Q() int { return len(w.Off) - 1 }

// WorkloadOpts configures query generation.
type WorkloadOpts struct {
	Queries    int
	Keep       int     // nodes kept per spreading round
	TopN       int     // result units whose text is read
	ZipfS      float64 // popularity skew of fresh targets (over a random node permutation)
	Stay       float64 // P(next target is taken from the previous query's expanded set): temporal/topic locality
	Recent     float64 // P(target drawn from the newest RecentFrac of the nodes)
	RecentFrac float64
	Topics     [][]int32 // optional topic member lists: fresh targets pick a Zipf-popular topic, then a random member
	TopicS     float64
	Seed       int64
}

// DefaultWorkload is the standard systems benchmark workload.
func DefaultWorkload(q int) WorkloadOpts {
	return WorkloadOpts{Queries: q, Keep: 30, TopN: 12, ZipfS: 1.1, TopicS: 1.1, Stay: 0.55, Recent: 0.15, RecentFrac: 0.02, Seed: 1}
}

// SeedFn returns the seed nodes (similarity / lexical hits) for a target node.
type SeedFn func(target int32, rng *rand.Rand) []int32

// GenWorkload simulates k seeds + 2-hop spreading activation (top Keep per round) + reading TopN unit texts.
// textBytes[v] / adjBytes derive the useful bytes (nil sizes: 1 each).
func GenWorkload(g *graph.Graph, seeds SeedFn, textBytes []uint32, o WorkloadOpts) *Workload {
	n := g.N()
	rng := rand.New(rand.NewSource(o.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	perm := RandomOrder(n, o.Seed+11)
	var tz *rand.Zipf
	var tperm []int32
	if len(o.Topics) > 1 {
		tz = rand.NewZipf(rng, math.Max(o.TopicS, 1.0001), 1, intconv.To[uint64](len(o.Topics)-1))
		tperm = RandomOrder(len(o.Topics), o.Seed+12)
	}
	zipf := rand.NewZipf(rng, math.Max(o.ZipfS, 1.0001), 1, intconv.To[uint64](n-1))
	wdeg := make([]float32, n)
	for u := 0; u < n; u++ {
		_, w := g.Row(int32(u))
		for _, x := range w {
			wdeg[u] += x
		}
	}
	w := &Workload{Off: []int32{0}}
	var prev []int32
	type kv struct {
		v int32
		a float32
	}
	// Map iteration order would change which nodes a round keeps (float32
	// accumulation is not associative) and in which order the adjacency reads
	// are recorded, so the frontier is walked in node order.
	keys := func(m map[int32]float32) []int32 {
		k := make([]int32, 0, len(m))
		for id := range m {
			k = append(k, id)
		}
		sort.Slice(k, func(i, j int) bool { return k[i] < k[j] })
		return k
	}
	for q := 0; q < o.Queries; q++ {
		var t int32
		switch r := rng.Float64(); {
		case len(prev) > 0 && r < o.Stay:
			t = prev[rng.Intn(len(prev))]
		case r < o.Stay+o.Recent:
			lo := int(float64(n) * (1 - o.RecentFrac))
			t = intconv.To[int32](lo + rng.Intn(n-lo))
		default:
			if tz != nil {
				m := o.Topics[tperm[tz.Uint64()]]
				t = m[rng.Intn(len(m))]
			} else {
				t = perm[zipf.Uint64()]
			}
		}
		sd := seeds(t, rng)
		act := map[int32]float32{}
		cur := map[int32]float32{}
		for _, s := range sd {
			act[s] += 1
			cur[s] = 1
		}
		var adj []int32
		for hop := 0; hop < 2; hop++ {
			nx := map[int32]float32{}
			for _, u := range keys(cur) {
				a := cur[u]
				adj = append(adj, u)
				to, wt := g.Row(u)
				du := wdeg[u]
				for i, v := range to {
					nx[v] += 0.7 * a * wt[i] / float32(math.Sqrt(float64(du*wdeg[v]))+1e-9)
				}
			}
			if len(nx) > o.Keep {
				all := make([]kv, 0, len(nx))
				for k, v := range nx {
					all = append(all, kv{k, v})
				}
				sort.Slice(all, func(i, j int) bool { return all[i].a > all[j].a || (all[i].a == all[j].a && all[i].v < all[j].v) })
				nx = map[int32]float32{}
				for _, x := range all[:o.Keep] {
					nx[x.v] = x.a
				}
			}
			for k, v := range nx {
				act[k] += v
			}
			cur = nx
		}
		all := make([]kv, 0, len(act))
		for k, v := range act {
			all = append(all, kv{k, v})
		}
		sort.Slice(all, func(i, j int) bool { return all[i].a > all[j].a || (all[i].a == all[j].a && all[i].v < all[j].v) })
		topn := min(o.TopN, len(all))
		prev = prev[:0]
		var useful int64
		for _, u := range adj {
			useful += int64(g.Deg(u)) * 8
		}
		uadj := useful
		w.NAdj = append(w.NAdj, intconv.To[int32](len(adj)))
		w.UAdj = append(w.UAdj, int32(uadj))
		w.Nodes = append(w.Nodes, adj...)
		for _, x := range all[:topn] {
			w.Nodes = append(w.Nodes, x.v)
			if textBytes != nil {
				useful += int64(textBytes[x.v])
			} else {
				useful += 600
			}
		}
		for _, x := range all {
			prev = append(prev, x.v)
		}
		w.Off = append(w.Off, intconv.To[int32](len(w.Nodes)))
		w.Useful = append(w.Useful, int32(useful))
	}
	return w
}

// Report summarises one layout on one workload.
type Report struct {
	PagesP50, PagesP99, PagesMean float64
	ReadAmp                       float64   // bytes of distinct pages / useful bytes (cold, per query)
	CacheFrac                     []float64 // cache sizes as fractions of all pages
	HitRate                       []float64 // page hit rate per cache size (policy as given)
	MissPerQ                      []float64 // page misses per query per cache size
}

// Eval maps the workload onto the layout and simulates page caches (cache sizes as fractions of the page
// count; mk builds a cache of the given capacity; first 20% of the queries warm up).
func Eval(l Layout, w *Workload, pageBytes int, fracs []float64, mk func(cap int) Cache) Report {
	nq := w.Q()
	cnt := make([]int, nq)
	var seq [][]int32
	seq = make([][]int32, nq)
	var amp, ampN float64
	for q := 0; q < nq; q++ {
		var ps []int32
		for _, v := range w.Nodes[w.Off[q]:w.Off[q+1]] {
			p := l.Page[v]
			dup := false
			for _, x := range ps {
				if x == p {
					dup = true
					break
				}
			}
			if !dup {
				ps = append(ps, p)
			}
		}
		seq[q] = ps
		cnt[q] = len(ps)
		if w.Useful[q] > 0 {
			amp += float64(len(ps)*pageBytes) / float64(w.Useful[q])
			ampN++
		}
	}
	s := append([]int(nil), cnt...)
	sort.Ints(s)
	r := Report{PagesP50: float64(s[nq/2]), PagesP99: float64(s[nq*99/100]), CacheFrac: fracs}
	var sum int
	for _, c := range cnt {
		sum += c
	}
	r.PagesMean = float64(sum) / float64(nq)
	r.ReadAmp = amp / math.Max(ampN, 1)
	for _, f := range fracs {
		c := mk(max(int(f*float64(l.NPages)), 1))
		var hit, miss, mq int
		for q := 0; q < nq; q++ {
			warm := q < nq/5
			for _, p := range seq[q] {
				h := c.Access(p)
				if warm {
					continue
				}
				if h {
					hit++
				} else {
					miss++
				}
			}
			if !warm {
				mq++
			}
		}
		r.HitRate = append(r.HitRate, float64(hit)/math.Max(float64(hit+miss), 1))
		r.MissPerQ = append(r.MissPerQ, float64(miss)/math.Max(float64(mq), 1))
	}
	return r
}

// Part returns the workload restricted to the adjacency reads (adj) and/or the result-text reads (res): used to
// evaluate designs that keep the topology resident in RAM or in separate compact pages from the unit texts.
func (w *Workload) Part(adj, res bool) *Workload {
	o := &Workload{Off: []int32{0}}
	for q := 0; q < w.Q(); q++ {
		ns := w.Nodes[w.Off[q]:w.Off[q+1]]
		na := int(w.NAdj[q])
		var u int32
		if adj {
			o.Nodes = append(o.Nodes, ns[:na]...)
			u += w.UAdj[q]
		}
		if res {
			o.Nodes = append(o.Nodes, ns[na:]...)
			u += w.Useful[q] - w.UAdj[q]
		}
		o.Off = append(o.Off, intconv.To[int32](len(o.Nodes)))
		o.Useful = append(o.Useful, u)
		o.NAdj = append(o.NAdj, 0)
		o.UAdj = append(o.UAdj, 0)
	}
	return o
}
