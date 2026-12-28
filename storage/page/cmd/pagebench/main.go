// pagebench compares page layouts of a unit graph on a query workload (distinct pages per query, read
// amplification, cache hit rates). Modes: synth (LFR-style hierarchical synthetic graph: a SYSTEMS benchmark, not
// training data) and online (tail placement + sealing). The mode that feeds this repository's code into the emergent memory
// (real) lives in modelrunner/memory/internal/cmd/pagebench_emergent.
package main

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"strings"
	"time"

	"github.com/siherrmann/gpuer/core/graph"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/page"
)

// Ctx is everything a layout may use.
type Ctx struct {
	G         *graph.Graph
	Size      []uint32
	PageBytes int
	PPN       int       // average nodes per page
	Vec       []float32 // n x D embedding (nil when absent)
	D         int
	Hier      [][]int32 // hierarchy labels, finest first (nil when absent)
	Text      []uint32
}

func (c *Ctx) coords3() []float32 {
	if c.Vec == nil {
		return nil
	}
	if c.D == 3 {
		return c.Vec
	}
	return page.PCA3(c.Vec, c.D)
}

func noisy(h [][]int32, frac float64, seed int64) [][]int32 {
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	n := len(h[0])
	out := make([][]int32, len(h))
	for l := range h {
		out[l] = append([]int32(nil), h[l]...)
	}
	for v := 0; v < n; v++ {
		if rng.Float64() < frac {
			u := rng.Intn(n)
			for l := range h {
				out[l][v] = h[l][u]
			}
		}
	}
	return out
}

// build returns the layout for a name.
func build(name string, c *Ctx) (page.Layout, bool) {
	n := c.G.N()
	pack := func(o []int32) page.Layout { return page.PackOrder(o, c.Size, c.PageBytes) }
	switch name {
	case "arrival":
		return pack(page.ArrivalOrder(n)), true
	case "random":
		return pack(page.RandomOrder(n, 1)), true
	case "morton-pca":
		if c.Vec == nil {
			return page.Layout{}, false
		}
		return pack(page.CurveOrder(c.coords3(), false)), true
	case "hilbert-pca":
		if c.Vec == nil {
			return page.Layout{}, false
		}
		return pack(page.CurveOrder(c.coords3(), true)), true
	case "hilbert-randproj":
		if c.Vec == nil {
			return page.Layout{}, false
		}
		return pack(page.CurveOrder(page.RandProj3(c.Vec, c.D, 1), true)), true
	case "spectral-1d":
		return pack(page.SpectralOrder(c.G, 1, 60)), true
	case "spectral-3d-hilbert":
		return pack(page.SpectralOrder(c.G, 3, 60)), true
	case "louvain-dendro":
		return pack(graph.DendrogramOrder(graph.Louvain(c.G, 1, 1), n)), true
	case "bisect":
		return pack(graph.BisectOrder(c.G, nil, c.PPN, 8)), true
	case "bisect20":
		return pack(graph.BisectOrder(c.G, nil, c.PPN, 20)), true
	case "bisect-spectral":
		return pack(graph.BisectOrder(c.G, page.SpectralOrder(c.G, 1, 60), c.PPN, 12)), true
	case "bisect-from-louvain":
		lv := graph.Louvain(c.G, 1, 1)
		return pack(graph.BisectOrder(c.G, graph.DendrogramOrder(lv, n), c.PPN, 6)), true
	case "stream-ldg-online":
		return page.StreamPlace(c.G, page.ArrivalOrder(n), c.Size, page.StreamOpts{PageBytes: c.PageBytes, Fill: 0.85, Passes: 1, Gamma: 1}), true
	case "stream-restream4":
		return page.StreamPlace(c.G, page.ArrivalOrder(n), c.Size, page.StreamOpts{PageBytes: c.PageBytes, Fill: 0.85, Passes: 4, Gamma: 1}), true
	case "hier-follow":
		if c.Hier == nil {
			return page.Layout{}, false
		}
		return pack(graph.DendrogramOrder(c.Hier, n)), true
	case "hier-follow-noisy25":
		if c.Hier == nil {
			return page.Layout{}, false
		}
		return pack(graph.DendrogramOrder(noisy(c.Hier, 0.25, 1), n)), true
	case "hier+bisect":
		if c.Hier == nil {
			return page.Layout{}, false
		}
		return pack(graph.BisectOrder(c.G, graph.DendrogramOrder(c.Hier, n), c.PPN, 6)), true
	}
	return page.Layout{}, false
}

func main() {
	mode := flag.String("mode", "synth", "synth|online|openbench")
	n := flag.Int("n", 200000, "synthetic nodes")
	pageList := flag.String("page-kib", "64", "page sizes in KiB (comma list)")
	queries := flag.Int("queries", 5000, "queries")
	lay := flag.String("layouts", "arrival,random,morton-pca,hilbert-pca,hilbert-randproj,spectral-1d,spectral-3d-hilbert,louvain-dendro,bisect,bisect-from-louvain,stream-ldg-online,stream-restream4,hier-follow,hier-follow-noisy25,hier+bisect", "comma list")
	dim := flag.Int("dim", 16, "latent dimension (synth)")
	procs := flag.Int("procs", 12, "GOMAXPROCS")
	seed := flag.Int64("seed", 1, "seed")
	dir := flag.String("dir", os.TempDir(), "scratch directory (openbench)")
	burst := flag.Float64("burst", 40, "synth: mean arrival burst length (nodes of one community in a row)")
	active := flag.Int("active", 8, "synth: communities active at the same time during arrival")
	part := flag.String("part", "all", "all|adj|text: lay out whole records, adjacency-only records, or unit-text-only records and count only those reads")
	flag.Parse()
	runtime.GOMAXPROCS(*procs)
	graph.Workers = *procs
	pb := 64 << 10
	var c *Ctx
	var w *page.Workload
	t0 := time.Now()
	switch *mode {
	case "synth":
		p := page.DefaultSynth(*n)
		p.Dim, p.Seed = *dim, *seed
		p.Burst, p.Active = *burst, *active
		s := page.GenSynth(p)
		fmt.Printf("synthetic LFR-style graph: n=%d nnz=%d leaves=%d, gen %.1fs (SYSTEMS benchmark, not training data)\n", s.G.N(), s.G.NNZ(), len(s.Leaf), time.Since(t0).Seconds())
		c = &Ctx{G: s.G, Size: s.Size, PageBytes: pb, Vec: s.Coords, D: s.Dim, Hier: s.Lab, Text: s.Text}
		wo := page.DefaultWorkload(*queries)
		wo.Topics, wo.Seed = s.Leaf, *seed
		w = page.GenWorkload(s.G, s.SeedFn(5), s.Text, wo)
	case "openbench":
		openbench(*n, *dir, pageKiBOf(*pageList))
		return
	case "online":
		burstF, activeF = *burst, *active
		online(*n, pb, *queries, *dim, *seed)
		return
	}
	if *part != "all" {
		c, w = applyPart(c, w, *part)
	}
	tables(c, w, *pageList, *lay, t0)
}

func applyPart(c *Ctx, w *page.Workload, part string) (*Ctx, *page.Workload) {
	switch part {
	case "adj":
		sz := make([]uint32, c.G.N())
		for v := range sz {
			sz[v] = 16 + intconv.To[uint32](c.G.Deg(int32(v)))*8
		}
		c.Size, w = sz, w.Part(true, false)
	case "text":
		c.Size, w = c.Text, w.Part(false, true)
	}
	return c, w
}

func tables(c *Ctx, w *page.Workload, pageList, lay string, t0 time.Time) {
	for _, ps := range strings.Split(pageList, ",") {
		var pk int
		if _, err := fmt.Sscan(ps, &pk); err != nil {
			panic(err)
		}
		pb := pk << 10
		c.PageBytes = pb
		var tot int64
		for _, s := range c.Size {
			tot += int64(s)
		}
		c.PPN = max(int(int64(pb)*int64(c.G.N())/tot), 2)
		fmt.Printf("records %d, %.1f MiB total, avg %d B, page %d KiB = %d nodes/page, %d queries (elapsed %.1fs)\n\n", c.G.N(), float64(tot)/(1<<20), tot/int64(c.G.N()), pk, c.PPN, w.Q(), time.Since(t0).Seconds())
		fracs := []float64{0.001, 0.01, 0.1}
		fmt.Println("| layout | build s | pages | edge cut | pages/q p50 | p99 | mean | read amp | miss/q @0.1% | @1% | @10% | hit @1% (W-TinyLFU) | hit % (LRU) | adj-only pages/q | text-only pages/q | in-page links | top-8 page links |")
		fmt.Println("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
		for _, name := range strings.Split(lay, ",") {
			t1 := time.Now()
			l, ok := build(name, c)
			if !ok {
				continue
			}
			bs := time.Since(t1).Seconds()
			r := page.Eval(l, w, pb, fracs, page.NewWTinyLFU)
			rl := page.Eval(l, w, pb, []float64{0.01}, page.NewLRU)
			ra := page.Eval(l, w.Part(true, false), pb, []float64{0.01}, page.NewLRU)
			rt := page.Eval(l, w.Part(false, true), pb, []float64{0.01}, page.NewLRU)
			var in8, top8 float64
			if c.G.N() <= 2000000 {
				in8, top8 = page.PageLinkCover(c.G, l, 8)
			}
			fmt.Printf("| %s | %.1f | %d | %.3f | %.0f | %.0f | %.1f | %.1f | %.1f | %.1f | %.1f | %.3f | %.3f | %.1f | %.1f | %.2f | %.2f |\n", name, bs, l.NPages, page.EdgeCut(c.G, l),
				r.PagesP50, r.PagesP99, r.PagesMean, r.ReadAmp, r.MissPerQ[0], r.MissPerQ[1], r.MissPerQ[2], r.HitRate[1], rl.HitRate[0], ra.PagesMean, rt.PagesMean, in8, top8)
			_ = os.Stdout.Sync()
		}
	}
}

func pageKiBOf(s string) int {
	var k int
	if _, err := fmt.Sscan(strings.Split(s, ",")[0], &k); err != nil {
		panic(err)
	}
	return k
}
