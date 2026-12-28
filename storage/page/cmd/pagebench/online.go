package main

import (
	"fmt"
	"math/rand"
	"runtime"
	"sort"
	"time"

	"github.com/siherrmann/gpuer/core/graph"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/page"
)

// online simulates a stream of appended nodes (arrival order = id order; the back-edges of a node are the edges to
// smaller ids, known at insert time) and compares maintenance policies by the quality of the layout at checkpoints.
func online(n, pb, queries, dim int, seed int64) {
	p := page.DefaultSynth(n)
	p.Seed, p.Dim = seed, 0
	p.Burst, p.Active = burstF, activeF
	s := page.GenSynth(p)
	g := s.G
	fmt.Printf("ONLINE: synthetic n=%d nnz=%d, page %d KiB (SYSTEMS benchmark, not training data)\n\n", g.N(), g.NNZ(), pb>>10)
	for _, l := range s.Leaf {
		sort.Slice(l, func(i, j int) bool { return l[i] < l[j] })
	}
	par := map[int32][]int32{}
	for v := 0; v < n; v++ {
		par[s.Lab[1][v]] = append(par[s.Lab[1][v]], int32(v))
	}
	cuts := []int{n / 4, n / 2, n}
	var tot int64
	for _, x := range s.Size {
		tot += int64(x)
	}
	ppn := int(int64(pb) * int64(n) / tot)
	batch := n / 16
	type strat struct {
		name string
		lay  func(p int) page.Layout
		cost string
	}
	// incremental strategies are advanced as the stream grows
	ldg := page.NewOnline(g, s.Size, pb, 0.85, 1)
	rep := page.NewOnline(g, s.Size, pb, 0.85, 1)
	lab := page.NewOnlineLabel(g, s.Size, pb, 1.0)
	repair := n / 40
	inserted := 0
	var tail1, tail4 []int32
	var sealed1, sealed4 [][]int32
	var tLou1, tLou4 time.Duration
	var pages1, pages4 int
	var pageOf1, pageOf4 []int32
	pageOf1, pageOf4 = make([]int32, n), make([]int32, n)
	pageOfT := make([]int32, n)
	type run struct{ lo, hi, lvl int }
	var runs []run
	var tTier time.Duration
	var rewrittenT, insertedT int64
	seal := func(lo, hi int, pageOf []int32, base int, f func(sub *graph.Graph) []int32) int {
		sub := page.SubGraph(g, lo, hi)
		ord := f(sub)
		sz := make([]uint32, hi-lo)
		copy(sz, s.Size[lo:hi])
		l := page.PackOrder(ord, sz, pb)
		for v := 0; v < hi-lo; v++ {
			pageOf[lo+v] = intconv.To[int32](base) + l.Page[v]
		}
		return base + l.NPages
	}
	louvain := func(sub *graph.Graph) []int32 { return graph.DendrogramOrder(graph.Louvain(sub, 1, 1), sub.N()) }
	sealedTo := 0
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	fmt.Println("| nodes | strategy | pages | edge cut | pages/q mean | p99 | read amp | miss/q @1% | maintenance cost |")
	fmt.Println("|---|---|---|---|---|---|---|---|---|")
	for _, cp := range cuts {
		// advance incremental strategies
		t0 := time.Now()
		var repTime time.Duration
		for v := inserted; v < cp; v++ {
			ldg.Insert(int32(v))
			rep.Insert(int32(v))
			lab.Insert(int32(v))
			if (v+1)%repair == 0 {
				t1 := time.Now()
				rep.Repair(max(0, v+1-4*repair), v+1)
				repTime += time.Since(t1)
			}
		}
		_ = t0
		inserted = cp
		// tail compaction strategies: seal full batches
		for sealedTo+batch <= cp {
			t1 := time.Now()
			pages1 = seal(sealedTo, sealedTo+batch, pageOf1, pages1, louvain)
			tLou1 += time.Since(t1)
			t1 = time.Now()
			lo4 := max(0, sealedTo+batch-4*batch)
			// window of the last 4 batches re-laid out together (earlier pages of that window are rewritten)
			pages4 = rewrite(g, s.Size, pb, lo4, sealedTo+batch, pageOf4, sealedBase(lo4, batch), louvain)
			tLou4 += time.Since(t1)
			t1 = time.Now()
			pageOfT = pageOfT[:n]
			rewrite(g, s.Size, pb, sealedTo, sealedTo+batch, pageOfT, 0, louvain)
			runs = append(runs, run{sealedTo, sealedTo + batch, 0})
			for v := sealedTo; v < sealedTo+batch; v++ {
				insertedT += int64(s.Size[v])
			}
			for len(runs) >= 4 {
				q := runs[len(runs)-4:]
				if q[0].lvl != q[3].lvl || q[0].lvl != q[1].lvl || q[0].lvl != q[2].lvl {
					break
				}
				lo, hi := q[0].lo, q[3].hi
				rewrite(g, s.Size, pb, lo, hi, pageOfT, 0, louvain)
				for v := lo; v < hi; v++ {
					rewrittenT += int64(s.Size[v])
				}
				runs = append(runs[:len(runs)-4], run{lo, hi, q[0].lvl + 1})
			}
			tTier += time.Since(t1)
			sealedTo += batch
		}
		_ = tail1
		_ = tail4
		_ = sealed1
		_ = sealed4
		// prefix workload
		sub := page.SubGraph(g, 0, cp)
		topics := make([][]int32, 0, len(s.Leaf))
		for _, l := range s.Leaf {
			k := sort.Search(len(l), func(i int) bool { return int(l[i]) >= cp })
			if k > 0 {
				topics = append(topics, l[:k])
			}
		}
		seeds := func(t int32, rng *rand.Rand) []int32 {
			out := []int32{t}
			for len(out) < 5 {
				var c []int32
				switch r := rng.Float64(); {
				case r < 0.75:
					c = s.Leaf[s.Lab[0][t]]
				case r < 0.9:
					c = par[s.Lab[1][t]]
				}
				if c == nil {
					out = append(out, intconv.To[int32](rng.Intn(cp)))
					continue
				}
				k := sort.Search(len(c), func(i int) bool { return int(c[i]) >= cp })
				out = append(out, c[rng.Intn(k)])
			}
			return out
		}
		wo := page.DefaultWorkload(queries)
		wo.Topics, wo.Seed = topics, seed
		w := page.GenWorkload(sub, seeds, s.Text[:cp], wo)
		report := func(name string, l page.Layout, cost string) {
			l.Page = l.Page[:cp]
			r := page.Eval(l, w, pb, []float64{0.01}, page.NewTinyLFU)
			fmt.Printf("| %d | %s | %d | %.3f | %.1f | %.0f | %.1f | %.1f | %s |\n", cp, name, l.NPages, page.EdgeCut(sub, l), r.PagesMean, r.PagesP99, r.ReadAmp, r.MissPerQ[0], cost)
		}
		report("arrival (never re-layout)", page.PackOrder(page.ArrivalOrder(cp), s.Size, pb), "none; 1 page write per ~"+fmt.Sprint(ppn)+" inserts")
		report("online LDG (fill .85), no repair", sliceLayout(ldg.Layout(), cp), fmt.Sprintf("%.1f nbr-scans/insert, %.2f pages opened per 1k inserts", float64(ldg.Scans)/float64(cp), float64(ldg.Opened)*1000/float64(cp)))
		report("online label-affinity (open page per label)", sliceLayout(lab.Layout(), cp), fmt.Sprintf("%d labels = open partly filled pages (space overhead), 1 map op per back-edge", lab.OpenPages()))
		report("online LDG + local repair (restream 4 windows)", sliceLayout(rep.Layout(), cp), fmt.Sprintf("%.2f moves/insert, repair cpu %.1fs total", float64(rep.Moves)/float64(cp), repTime.Seconds()))
		// tail: sealed batches by Louvain, remaining nodes in arrival order
		report("tail + seal batch by Louvain (batch n/16)", tailLayout(pageOf1, pages1, sealedTo, cp, s.Size, pb), fmt.Sprintf("%.2fs per sealed batch (cpu)", tLou1.Seconds()/float64(max(sealedTo/batch, 1))))
		report("tail + sliding window of 4 batches re-laid", tailLayout(pageOf4, pages4, sealedTo, cp, s.Size, pb), fmt.Sprintf("%.2fs per compaction (cpu), rewrites 4x data", tLou4.Seconds()/float64(max(sealedTo/batch, 1))))
		t2 := time.Now()
		ord := graph.BisectOrder(sub, graph.DendrogramOrder(graph.Louvain(sub, 1, 1), cp), ppn, 6)
		report("tiered LSM compaction (merge 4 runs by Louvain)", tailLayout(pageOfT, 0, sealedTo, cp, s.Size, pb), fmt.Sprintf("write amplification %.2fx of the sealed bytes, %.2fs cpu total", 1+float64(rewrittenT)/float64(max(insertedT, 1)), tTier.Seconds()))
		report("full re-layout (Louvain + bisection), offline", page.PackOrder(ord, s.Size, pb), fmt.Sprintf("%.1fs (cpu, all data rewritten)", time.Since(t2).Seconds()))
		fmt.Printf("| %d | (old pages dirtied per insert: arrival %.2f, LDG %.2f) | | | | | | | |\n", cp, dirtied(g, page.PackOrder(page.ArrivalOrder(cp), s.Size, pb), cp), dirtied(g, sliceLayout(ldg.Layout(), cp), cp))
	}
	runtime.ReadMemStats(&m1)
}

func sealedBase(lo, batch int) int { return 0 }

// rewrite re-lays out nodes lo..hi-1 together; their pages get fresh numbers after all older pages.
func rewrite(g *graph.Graph, size []uint32, pb, lo, hi int, pageOf []int32, _ int, f func(sub *graph.Graph) []int32) int {
	base := 0
	for v := 0; v < lo; v++ {
		if int(pageOf[v])+1 > base {
			base = int(pageOf[v]) + 1
		}
	}
	sub := page.SubGraph(g, lo, hi)
	ord := f(sub)
	sz := make([]uint32, hi-lo)
	copy(sz, size[lo:hi])
	l := page.PackOrder(ord, sz, pb)
	for v := 0; v < hi-lo; v++ {
		pageOf[lo+v] = int32(base) + l.Page[v]
	}
	mx := 0
	for v := 0; v < hi; v++ {
		if int(pageOf[v])+1 > mx {
			mx = int(pageOf[v]) + 1
		}
	}
	return mx
}

func sliceLayout(l page.Layout, p int) page.Layout {
	return page.Layout{Page: l.Page[:p], NPages: l.NPages}
}

// tailLayout combines sealed pages (nodes < sealedTo) with arrival-order tail pages for the rest.
func tailLayout(pageOf []int32, pages, sealedTo, cp int, size []uint32, pb int) page.Layout {
	out := make([]int32, cp)
	mx := 0
	for v := 0; v < sealedTo; v++ {
		out[v] = pageOf[v]
		if int(pageOf[v])+1 > mx {
			mx = int(pageOf[v]) + 1
		}
	}
	// compact page numbers (the window strategy leaves holes where pages were rewritten)
	used := map[int32]int32{}
	for v := 0; v < sealedTo; v++ {
		if _, ok := used[out[v]]; !ok {
			used[out[v]] = intconv.To[int32](len(used))
		}
		out[v] = used[out[v]]
	}
	np := len(used)
	if cp > sealedTo {
		t := page.PackOrder(page.ArrivalOrder(cp-sealedTo), size[sealedTo:cp], pb)
		for v := 0; v < cp-sealedTo; v++ {
			out[sealedTo+v] = intconv.To[int32](np) + t.Page[v]
		}
		np += t.NPages
	}
	return page.Layout{Page: out, NPages: np}
}

// dirtied is the mean number of distinct OLD pages whose adjacency record must be updated when a node is inserted
// (one per distinct page of its back-neighbours other than its own page).
func dirtied(g *graph.Graph, l page.Layout, p int) float64 {
	var tot int
	var seen []int32
	for v := 0; v < p; v++ {
		seen = seen[:0]
		to, _ := g.Row(int32(v))
		for _, u := range to {
			if int(u) >= v {
				continue
			}
			pu := l.Page[u]
			if pu == l.Page[v] {
				continue
			}
			f := false
			for _, x := range seen {
				if x == pu {
					f = true
					break
				}
			}
			if !f {
				seen = append(seen, pu)
			}
		}
		tot += len(seen)
	}
	return float64(tot) / float64(p)
}

var burstF, activeF = 40.0, 8
