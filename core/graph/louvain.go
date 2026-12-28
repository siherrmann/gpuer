package graph

import (
	"math/rand"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Louvain runs multilevel modularity optimisation (resolution gamma) and returns the node->community labels of
// every level, finest first. Labels are dense per level and nested: the level-l label of a node determines its
// level-(l+1) label.
func Louvain(g *Graph, gamma float64, seed int64) [][]int32 {
	n := g.N()
	cur := g
	loops := make([]float64, n) // weight inside each node of cur, both directions
	// map from original node to node of the current aggregated graph
	nodeOf := arrivalOrder(n)
	var levels [][]int32
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	for lvl := 0; lvl < 12; lvl++ {
		comm, moved := localMove(cur, loops, gamma, rng)
		if !moved && lvl > 0 {
			break
		}
		// dense relabel
		remap := map[int32]int32{}
		for _, c := range comm {
			if _, ok := remap[c]; !ok {
				remap[c] = intconv.To[int32](len(remap))
			}
		}
		for i := range comm {
			comm[i] = remap[comm[i]]
		}
		lab := make([]int32, n)
		for v := 0; v < n; v++ {
			lab[v] = comm[nodeOf[v]]
		}
		levels = append(levels, lab)
		if len(remap) == cur.N() {
			break
		}
		cur, loops = aggregate(cur, loops, comm, len(remap))
		for v := 0; v < n; v++ {
			nodeOf[v] = lab[v]
		}
		if cur.N() <= 1 {
			break
		}
	}
	return levels
}

// localMove moves nodes into the community of a neighbour as long as that raises the modularity. The weight inside a node counts
// for its degree.
func localMove(g *Graph, loops []float64, gamma float64, rng *rand.Rand) ([]int32, bool) {
	n := g.N()
	comm := make([]int32, n)
	k := make([]float64, n) // weighted degree
	var m2 float64
	for u := 0; u < n; u++ {
		_, w := g.Row(int32(u))
		for _, x := range w {
			k[u] += float64(x)
		}
		k[u] += loops[u]
		m2 += k[u]
		comm[u] = int32(u)
	}
	if m2 == 0 {
		return comm, false
	}
	tot := append([]float64(nil), k...)
	order := arrivalOrder(n)
	rng.Shuffle(n, func(i, j int) { order[i], order[j] = order[j], order[i] })
	wc := make([]float64, n)
	touched := make([]int32, 0, 64)
	any := false
	for pass := 0; pass < 12; pass++ {
		moves := 0
		for _, u := range order {
			to, w := g.Row(u)
			touched = touched[:0]
			for i, v := range to {
				c := comm[v]
				if wc[c] == 0 {
					touched = append(touched, c)
				}
				wc[c] += float64(w[i])
			}
			old := comm[u]
			tot[old] -= k[u]
			best, bg := old, wc[old]-gamma*tot[old]*k[u]/m2
			for _, c := range touched {
				if g := wc[c] - gamma*tot[c]*k[u]/m2; g > bg+1e-12 {
					best, bg = c, g
				}
			}
			for _, c := range touched {
				wc[c] = 0
			}
			wc[old] = 0
			comm[u] = best
			tot[best] += k[u]
			if best != old {
				moves++
				any = true
			}
		}
		if moves == 0 || float64(moves) < 0.001*float64(n) {
			break
		}
	}
	return comm, any
}

// aggregate makes every community a node: the edges between two communities become one, those inside its loop.
func aggregate(g *Graph, loops []float64, comm []int32, nc int) (*Graph, []float64) {
	b, inside := NewBuilder(nc), make([]float64, nc)
	for u := 0; u < g.N(); u++ {
		inside[comm[u]] += loops[u]
		to, w := g.Row(int32(u))
		for i, v := range to {
			if comm[u] == comm[v] {
				inside[comm[u]] += float64(w[i])
			} else if int32(u) < v { // each undirected edge once
				b.Add(comm[u], comm[v], w[i])
			}
		}
	}
	return b.Build(), inside
}

// DendrogramOrder sorts nodes lexicographically by their labels from the coarsest level down to the finest, ties
// by arrival (id): communities become contiguous runs, sibling communities adjacent. levels is finest first.
func DendrogramOrder(levels [][]int32, n int) []int32 {
	o := arrivalOrder(n)
	for l := 0; l < len(levels); l++ { // LSD: finest first, stable
		lab := levels[l]
		mx := int32(0)
		for _, c := range lab {
			if c > mx {
				mx = c
			}
		}
		cnt := make([]int32, mx+2)
		for _, v := range o {
			cnt[lab[v]+1]++
		}
		for i := 1; i < len(cnt); i++ {
			cnt[i] += cnt[i-1]
		}
		out := make([]int32, n)
		for _, v := range o {
			out[cnt[lab[v]]] = v
			cnt[lab[v]]++
		}
		o = out
	}
	return o
}
