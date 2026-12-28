package graph

import (
	"math"
	"slices"
	"sort"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Edge is a weighted untyped link.
type Edge struct {
	To int32
	W  float32
}

// Dyn is a sparse symmetric weighted graph with a per-node degree cap: the
// weakest edge of a node is evicted when the cap is exceeded, so memory is
// O(nodes * MaxDeg) and every update is O(MaxDeg).
type Dyn struct {
	MaxDeg int
	adj    [][]Edge
	edges  int
}

// NewDyn creates a graph with the given degree cap.
func NewDyn(maxDeg int) *Dyn { return &Dyn{MaxDeg: maxDeg} }

// Grow ensures node ids < n exist.
func (g *Dyn) Grow(n int) {
	for len(g.adj) < n {
		g.adj = append(g.adj, nil)
	}
}

// N is the node count.
func (g *Dyn) N() int { return len(g.adj) }

// Edges is the number of directed adjacency entries.
func (g *Dyn) Edges() int { return g.edges }

// Neighbors returns the adjacency of u (do not modify).
func (g *Dyn) Neighbors(u int32) []Edge { return g.adj[u] }

// Weight returns w(u,v) (0 if absent).
func (g *Dyn) Weight(u, v int32) float32 {
	for _, e := range g.adj[u] {
		if e.To == v {
			return e.W
		}
	}
	return 0
}

func (g *Dyn) addDir(u, v int32, w float32) {
	a := g.adj[u]
	for i := range a {
		if a[i].To == v {
			a[i].W += w
			if a[i].W < 0 {
				a[i].W = 0
			}
			return
		}
	}
	if w <= 0 {
		return
	}
	if len(a) >= g.MaxDeg {
		mi, mw := 0, a[0].W
		for i := range a {
			if a[i].W < mw {
				mi, mw = i, a[i].W
			}
		}
		if mw >= w {
			return
		}
		a[mi] = Edge{v, w}
		return
	}
	g.adj[u] = append(a, Edge{v, w})
	g.edges++
}

// Add accumulates w onto the undirected edge (u,v).
func (g *Dyn) Add(u, v int32, w float32) {
	if u == v {
		return
	}
	g.Grow(int(max32(u, v)) + 1)
	g.addDir(u, v, w)
	g.addDir(v, u, w)
}

func max32(a, b int32) int32 {
	if a > b {
		return a
	}
	return b
}

// Decay multiplies every weight by f and drops edges below eps.
func (g *Dyn) Decay(f, eps float32) {
	for u := range g.adj {
		a := g.adj[u][:0]
		for _, e := range g.adj[u] {
			e.W *= f
			if e.W >= eps {
				a = append(a, e)
			} else {
				g.edges--
			}
		}
		g.adj[u] = a
	}
}

// Remove deletes all edges of node u (forgetting). It looks at every row: the degree cap of u may have evicted an edge its
// neighbour still has.
func (g *Dyn) Remove(u int32) {
	g.edges -= len(g.adj[u])
	g.adj[u] = nil
	for v, a := range g.adj {
		if i := slices.IndexFunc(a, func(e Edge) bool { return e.To == u }); i >= 0 {
			a[i] = a[len(a)-1]
			g.adj[v] = a[:len(a)-1]
			g.edges--
		}
	}
}

// CSR32 is the compact device layout: Off[n+1], To[nnz] int32, W[nnz] float32.
type CSR32 struct {
	Off []int32
	To  []int32
	W   []float32
}

// CSR exports the graph, each row sorted by descending weight.
func (g *Dyn) CSR() CSR32 {
	c := CSR32{Off: make([]int32, len(g.adj)+1)}
	for u, a := range g.adj {
		row := append([]Edge(nil), a...)
		sort.Slice(row, func(i, j int) bool { return row[i].W > row[j].W })
		for _, e := range row {
			c.To = append(c.To, e.To)
			c.W = append(c.W, e.W)
		}
		c.Off[u+1] = intconv.To[int32](len(c.To))
	}
	return c
}

// PageRank returns a damped centrality (power iteration, iters rounds over
// the degree-normalised graph).
func (g *Dyn) PageRank(iters int, damp float64) []float64 {
	n := len(g.adj)
	pr := make([]float64, n)
	if n == 0 {
		return pr
	}
	for i := range pr {
		pr[i] = 1 / float64(n)
	}
	deg := make([]float64, n)
	for u, a := range g.adj {
		for _, e := range a {
			deg[u] += float64(e.W)
		}
	}
	for it := 0; it < iters; it++ {
		nx := make([]float64, n)
		for u, a := range g.adj {
			if deg[u] == 0 {
				continue
			}
			for _, e := range a {
				nx[e.To] += pr[u] * float64(e.W) / deg[u]
			}
		}
		var s float64
		for i := range nx {
			nx[i] = (1-damp)/float64(n) + damp*nx[i]
			s += nx[i]
		}
		for i := range nx {
			nx[i] /= s
		}
		pr = nx
	}
	return pr
}

// Spread runs bounded spreading activation. seeds maps node -> initial
// activation. Each of `steps` rounds propagates a fraction `decay` of the
// activation along the degree-normalised edges (1/sqrt(deg_u*deg_v) damps
// hubs) and keeps only the `keep` most active nodes. It returns the summed
// activation over all rounds (including the seeds).
func (g *Dyn) Spread(seeds map[int32]float32, steps int, decay float32, keep int) map[int32]float32 {
	total := map[int32]float32{}
	cur := map[int32]float32{}
	for k, v := range seeds {
		cur[k] = v
		total[k] += v
	}
	deg := func(u int32) float32 {
		var s float32
		for _, e := range g.adj[u] {
			s += e.W
		}
		return s
	}
	for s := 0; s < steps; s++ {
		nx := map[int32]float32{}
		for u, a := range cur {
			du := deg(u)
			if du == 0 {
				continue
			}
			for _, e := range g.adj[u] {
				dv := deg(e.To)
				nx[e.To] += decay * a * e.W / float32(math.Sqrt(float64(du*dv))+1e-9)
			}
		}
		if len(nx) > keep {
			type kv struct {
				k int32
				v float32
			}
			all := make([]kv, 0, len(nx))
			for k, v := range nx {
				all = append(all, kv{k, v})
			}
			sort.Slice(all, func(i, j int) bool { return all[i].v > all[j].v })
			nx = map[int32]float32{}
			for _, x := range all[:keep] {
				nx[x.k] = x.v
			}
		}
		for k, v := range nx {
			total[k] += v
		}
		cur = nx
	}
	return total
}
