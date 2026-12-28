package page

import (
	"math/rand"

	"github.com/siherrmann/gpuer/core/graph"
)

// Layout assigns every node to a page.
type Layout struct {
	Page   []int32 // node -> page
	NPages int
}

// PackOrder fills pages of pageBytes sequentially in the given node order. size[v] is the record size of node v
// in bytes (nil = 1 for every node, then pageBytes is the node count per page). A record larger than a page
// gets a page of its own.
func PackOrder(order []int32, size []uint32, pageBytes int) Layout {
	l := Layout{Page: make([]int32, len(order))}
	used, p := 0, 0
	for _, v := range order {
		s := 1
		if size != nil {
			s = int(size[v])
		}
		if used > 0 && used+s > pageBytes {
			p++
			used = 0
		}
		l.Page[v] = int32(p)
		used += s
	}
	l.NPages = p + 1
	if len(order) == 0 {
		l.NPages = 0
	}
	return l
}

// Order is the inverse view: nodes sorted by page then by id.
func (l Layout) Order() []int32 {
	cnt := make([]int32, l.NPages+1)
	for _, p := range l.Page {
		cnt[p+1]++
	}
	for i := 1; i < len(cnt); i++ {
		cnt[i] += cnt[i-1]
	}
	out := make([]int32, len(l.Page))
	for v, p := range l.Page {
		out[cnt[p]] = int32(v)
		cnt[p]++
	}
	return out
}

// ArrivalOrder is the identity order (today's layout: append order).
func ArrivalOrder(n int) []int32 {
	o := make([]int32, n)
	for i := range o {
		o[i] = int32(i)
	}
	return o
}

// RandomOrder is a random permutation (lower bound of locality).
func RandomOrder(n int, seed int64) []int32 {
	o := ArrivalOrder(n)
	rand.New(rand.NewSource(seed)).Shuffle(n, func(i, j int) { o[i], o[j] = o[j], o[i] }) // #nosec G404 -- seeded so that a run can be repeated, not security
	return o
}

// EdgeCut returns the fraction of the edge weight whose endpoints live on different pages (lower is better).
func EdgeCut(g *graph.Graph, l Layout) float64 {
	var cut, tot float64
	for u := 0; u < g.N(); u++ {
		to, w := g.Row(int32(u))
		for i, v := range to {
			tot += float64(w[i])
			if l.Page[u] != l.Page[v] {
				cut += float64(w[i])
			}
		}
	}
	if tot == 0 {
		return 0
	}
	return cut / tot
}

// PageLinkCover measures how well a small per-page header (the k heaviest neighbour pages with their weights) summarises
// the edges of the graph: the share of the edge weight that stays inside the page and the share that is inside the
// page or goes to one of its k heaviest neighbour pages. Graph-affine layouts concentrate links, so headers carry
// the cluster-level link statistics and overview queries can be answered from headers alone.
func PageLinkCover(g *graph.Graph, l Layout, k int) (inside, topK float64) {
	nb := make([]map[int32]float32, l.NPages)
	var tot, in float64
	for u := 0; u < g.N(); u++ {
		pu := l.Page[u]
		to, w := g.Row(int32(u))
		for i, v := range to {
			tot += float64(w[i])
			if l.Page[v] == pu {
				in += float64(w[i])
				continue
			}
			if nb[pu] == nil {
				nb[pu] = map[int32]float32{}
			}
			nb[pu][l.Page[v]] += w[i]
		}
	}
	cov := in
	for _, m := range nb {
		if len(m) == 0 {
			continue
		}
		ws := make([]float32, 0, len(m))
		for _, x := range m {
			ws = append(ws, x)
		}
		for j := 0; j < k && len(ws) > 0; j++ { // partial selection
			bi := 0
			for q := range ws {
				if ws[q] > ws[bi] {
					bi = q
				}
			}
			cov += float64(ws[bi])
			ws[bi] = ws[len(ws)-1]
			ws = ws[:len(ws)-1]
		}
	}
	if tot == 0 {
		return 0, 0
	}
	return in / tot, cov / tot
}
