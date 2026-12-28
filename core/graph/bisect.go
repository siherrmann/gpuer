package graph

import (
	"sync"

	"github.com/siherrmann/gpuer/core/intconv"
)

// BisectOrder is recursive balanced graph bisection (Kernighan-Lin style move/swap by cut gain, in the spirit of
// the BP ordering of Dhulipala et al., KDD'16, with the plain edge-cut objective). pagesNodes is the target
// number of nodes per leaf (page); iters refinement rounds per split. init is the starting order (arrival or a
// curve order; nil = arrival). The result is a node order whose consecutive runs of pagesNodes are the pages.
func BisectOrder(g *Graph, init []int32, pageNodes, iters int) []int32 {
	n := g.N()
	ord := make([]int32, n)
	if init != nil {
		copy(ord, init)
	} else {
		copy(ord, arrivalOrder(n))
	}
	pos := make([]int32, n)
	for i, v := range ord {
		pos[v] = int32(i)
	}
	b := &bisector{g: g, ord: ord, pos: pos, pn: pageNodes, iters: iters, sem: make(chan struct{}, Workers)}
	var wg sync.WaitGroup
	b.rec(0, n, &wg, 0)
	wg.Wait()
	return ord
}

type bisector struct {
	g     *Graph
	ord   []int32
	pos   []int32
	pn    int
	iters int
	sem   chan struct{}
}

func (b *bisector) rec(lo, hi int, wg *sync.WaitGroup, depth int) {
	if hi-lo <= b.pn {
		return
	}
	pages := (hi - lo + b.pn - 1) / b.pn
	mid := lo + (pages/2)*b.pn
	b.split(lo, mid, hi)
	if depth < 6 {
		select {
		case b.sem <- struct{}{}:
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer func() { <-b.sem }()
				var w2 sync.WaitGroup
				b.rec(lo, mid, &w2, depth+1)
				w2.Wait()
			}()
			b.rec(mid, hi, wg, depth+1)
			return
		default:
		}
	}
	b.rec(lo, mid, wg, depth+1)
	b.rec(mid, hi, wg, depth+1)
}

// split refines ord[lo:hi] so that ord[lo:mid] and ord[mid:hi] have few edges between them.
func (b *bisector) split(lo, mid, hi int) {
	g := b.g
	const clip = 255
	gain := func(v int32, left bool) int32 {
		to, w := g.Row(v)
		var s float32
		for i, u := range to {
			p := int(b.pos[u])
			if p < lo || p >= hi {
				continue
			}
			if (p < mid) == left {
				s -= w[i]
			} else {
				s += w[i]
			}
		}
		x := int32(s * 4)
		if x > clip {
			x = clip
		}
		if x < -clip {
			x = -clip
		}
		return x
	}
	for it := 0; it < b.iters; it++ {
		// bucket both sides by gain (counting sort, descending)
		left := bucket(b, lo, mid, true, gain)
		right := bucket(b, mid, hi, false, gain)
		m := min(len(left), len(right))
		swaps := 0
		for i := 0; i < m; i++ {
			if gainOf(b, left[i], true, gain)+gainOf(b, right[i], false, gain) <= 0 {
				break
			}
			a, c := left[i], right[i]
			pa, pc := b.pos[a], b.pos[c]
			b.ord[pa], b.ord[pc] = c, a
			b.pos[a], b.pos[c] = pc, pa
			swaps++
		}
		if swaps == 0 {
			break
		}
	}
}

func gainOf(b *bisector, v int32, left bool, gain func(int32, bool) int32) int32 {
	return gain(v, left)
}

// bucket returns the nodes of ord[lo:hi] sorted by descending gain (only the ones with gain > -clip are useful).
func bucket(b *bisector, lo, hi int, left bool, gain func(int32, bool) int32) []int32 {
	const clip = 255
	cnt := make([]int32, 2*clip+2)
	gs := make([]int16, hi-lo)
	for i := lo; i < hi; i++ {
		x := gain(b.ord[i], left)
		gs[i-lo] = intconv.Wrap[int16](x)
		cnt[clip-x+1]++ // descending
	}
	for i := 1; i < len(cnt); i++ {
		cnt[i] += cnt[i-1]
	}
	out := make([]int32, hi-lo)
	for i := lo; i < hi; i++ {
		x := int32(gs[i-lo])
		out[cnt[clip-x]] = b.ord[i]
		cnt[clip-x]++
	}
	return out
}
