package affinity

import (
	"math"
	"slices"
	"sort"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/intconv"
)

// row is one node's adjacency: len(to) edges, x holds len(to)*C channel values
// (edge i at x[i*C:(i+1)*C]). A published row is never modified.
type row struct {
	to []int32
	x  []float32
}

func (r *row) clone(c, extra int) *row {
	n := &row{to: make([]int32, len(r.to), len(r.to)+extra), x: make([]float32, len(r.x), len(r.x)+extra*c)}
	copy(n.to, r.to)
	copy(n.x, r.x)
	return n
}

// Row is a read-only view of one node's adjacency.
type Row struct {
	To []int32   // neighbours, in insertion order (evictions replace in place)
	X  []float32 // channel values, len(To)*C, edge i at X[i*C:(i+1)*C]
	C  int
}

// Len is the degree.
func (r Row) Len() int { return len(r.To) }

// Channels returns the channel values of edge i.
func (r Row) Channels(i int) []float32 { return r.X[i*r.C : (i+1)*r.C] }

// View is the read side of a Graph. A View obtained from Graph.Snapshot is
// immutable and safe for concurrent readers while the writer continues.
type View struct {
	c    int
	w    Weights
	rows []*row
}

// N is the node count.
func (v *View) N() int { return len(v.rows) }

// C is the channel count.
func (v *View) C() int { return v.c }

// Weights returns the weights this view scores with.
func (v *View) Weights() Weights { return v.w }

// Row returns the adjacency of u.
func (v *View) Row(u int32) Row {
	r := v.rows[u]
	if r == nil {
		return Row{C: v.c}
	}
	return Row{To: r.to, X: r.x, C: v.c}
}

func (v *View) score(r *row, i int) float32 {
	return v.w.Score(r.x[i*v.c : (i+1)*v.c])
}

// Weight is A(u,v) under the view's weights (0 if absent).
func (v *View) Weight(u, w int32) float32 {
	if r := v.rows[u]; r != nil {
		for i, t := range r.to {
			if t == w {
				return v.score(r, i)
			}
		}
	}
	return 0
}

// Channels returns a copy of the channel values of the edge (u,w), or nil.
func (v *View) Channels(u, w int32) []float32 {
	if r := v.rows[u]; r != nil {
		for i, t := range r.to {
			if t == w {
				return append([]float32(nil), r.x[i*v.c:(i+1)*v.c]...)
			}
		}
	}
	return nil
}

// Neighbors returns the adjacency of u with A as weight (like graph.Dyn.Neighbors).
func (v *View) Neighbors(u int32) []graph.Edge {
	r := v.rows[u]
	if r == nil {
		return nil
	}
	out := make([]graph.Edge, len(r.to))
	for i, t := range r.to {
		out[i] = graph.Edge{To: t, W: v.score(r, i)}
	}
	return out
}

// CSR32 exports the device layout of graph.Dyn.CSR: rows sorted by descending
// weight (ties by neighbour id, so the export is deterministic).
func (v *View) CSR32() graph.CSR32 {
	c := graph.CSR32{Off: make([]int32, len(v.rows)+1)}
	for u := range v.rows {
		row := v.Neighbors(int32(u))
		sort.SliceStable(row, func(i, j int) bool {
			if row[i].W != row[j].W {
				return row[i].W > row[j].W
			}
			return row[i].To < row[j].To
		})
		for _, e := range row {
			c.To = append(c.To, e.To)
			c.W = append(c.W, e.W)
		}
		c.Off[u+1] = intconv.To[int32](len(c.To))
	}
	return c
}

// CSR builds the symmetric CSR graph used by Louvain and the layouts. Edges
// with A <= 0 are dropped. The adjacency can be asymmetric after evictions; an
// edge present in only one row is kept, and an edge present in both takes the
// weight of the row of its smaller endpoint.
func (v *View) CSR() *graph.Graph {
	b := graph.NewBuilder(len(v.rows))
	for u := range v.rows {
		r := v.rows[u]
		if r == nil {
			continue
		}
		for i, t := range r.to {
			s := v.score(r, i)
			if s <= 0 || t == int32(u) {
				continue
			}
			if int32(u) < t || !v.has(t, int32(u)) {
				b.Add(int32(u), t, s)
			}
		}
	}
	return b.Build()
}

func (v *View) has(u, w int32) bool {
	if r := v.rows[u]; r != nil {
		for _, t := range r.to {
			if t == w {
				return true
			}
		}
	}
	return false
}

// ToDyn projects the view onto a scalar graph.Dyn (PageRank, ...). Edges present in one row only are mirrored.
func (v *View) ToDyn(maxDeg int) *graph.Dyn {
	d := graph.NewDyn(maxDeg)
	d.Grow(len(v.rows))
	for u := range v.rows {
		r := v.rows[u]
		if r == nil {
			continue
		}
		for i, t := range r.to {
			s := v.score(r, i)
			if s <= 0 || t == int32(u) {
				continue
			}
			if int32(u) < t || !v.has(t, int32(u)) {
				d.Add(int32(u), t, s)
			}
		}
	}
	return d
}

// Spread is bounded spreading activation with the semantics of
// graph.Dyn.Spread (degree-normalised propagation damped by 1/sqrt(du*dv),
// `keep` most active nodes per round, summed activation returned), but with a
// fixed iteration order so the float sums are reproducible.
func (v *View) Spread(seeds map[int32]float32, steps int, decay float32, keep int) map[int32]float32 {
	deg := make([]float32, len(v.rows))
	for u, r := range v.rows {
		if r == nil {
			continue
		}
		for i := range r.to {
			deg[u] += v.score(r, i)
		}
	}
	keys := func(m map[int32]float32) []int32 {
		k := make([]int32, 0, len(m))
		for id := range m {
			k = append(k, id)
		}
		sort.Slice(k, func(i, j int) bool { return k[i] < k[j] })
		return k
	}
	total := map[int32]float32{}
	cur := map[int32]float32{}
	for _, k := range keys(seeds) {
		cur[k] = seeds[k]
		total[k] += seeds[k]
	}
	for s := 0; s < steps; s++ {
		nx := map[int32]float32{}
		for _, u := range keys(cur) {
			du := deg[u]
			if du == 0 {
				continue
			}
			r := v.rows[u]
			for i, t := range r.to {
				nx[t] += decay * cur[u] * v.score(r, i) / float32(math.Sqrt(float64(du*deg[t]))+1e-9)
			}
		}
		if len(nx) > keep {
			type kv struct {
				k int32
				v float32
			}
			all := make([]kv, 0, len(nx))
			for _, k := range keys(nx) {
				all = append(all, kv{k, nx[k]})
			}
			sort.SliceStable(all, func(i, j int) bool { return all[i].v > all[j].v })
			nx = map[int32]float32{}
			for _, x := range all[:keep] {
				nx[x.k] = x.v
			}
		}
		for _, k := range keys(nx) {
			total[k] += nx[k]
		}
		cur = nx
	}
	return total
}

// Graph is the writable affinity graph. It is not safe for concurrent use;
// take a Snapshot for concurrent readers.
type Graph struct {
	View
	// MaxDeg caps the degree of every node; the weakest edge is evicted.
	MaxDeg int
	// KeepZero stores a new edge even if its score under the current weights
	// is 0 (a channel with weight 0 then still records its values). Default
	// false, like graph.Dyn, which ignores non-positive additions.
	KeepZero bool
	edges    int
}

// New creates a graph with the given degree cap scoring with w.
func New(maxDeg int, w Weights) *Graph {
	return &Graph{View: View{c: len(w.W), w: w}, MaxDeg: maxDeg}
}

// Edges is the number of directed adjacency entries.
func (g *Graph) Edges() int { return g.edges }

// Grow ensures node ids < n exist.
func (g *Graph) Grow(n int) {
	for len(g.rows) < n {
		g.rows = append(g.rows, nil)
	}
}

// SetWeights switches the scoring weights (e.g. after Combiner.Fit). All edge
// scores change at once; no stored data is touched.
func (g *Graph) SetWeights(w Weights) {
	if len(w.W) != g.c {
		panic("affinity: channel count mismatch")
	}
	g.w = w
}

// Snapshot returns an immutable view of the current rows and weights (O(N)
// pointer copy; rows are shared, they are never mutated).
func (g *Graph) Snapshot() *View {
	v := g.View
	v.rows = append([]*row(nil), g.rows...)
	return &v
}

// Add accumulates x onto channel ch of the undirected edge (u,v).
func (g *Graph) Add(u, v int32, ch int, x float32) {
	if u == v {
		return
	}
	if ch < 0 || ch >= g.c {
		panic("affinity: channel out of range")
	}
	if u > v {
		g.Grow(int(u) + 1)
	} else {
		g.Grow(int(v) + 1)
	}
	g.addDir(u, v, ch, x)
	g.addDir(v, u, ch, x)
}

func (g *Graph) addDir(u, v int32, ch int, x float32) {
	c := g.c
	r := g.rows[u]
	if r != nil {
		for i, t := range r.to {
			if t != v {
				continue
			}
			nr := r.clone(c, 0)
			p := &nr.x[i*c+ch]
			*p += x
			if *p < 0 {
				*p = 0
			}
			g.rows[u] = nr
			return
		}
	}
	if x <= 0 {
		return
	}
	s := float32(g.w.W[ch]) * x
	if s <= 0 && !g.KeepZero {
		return
	}
	if r != nil && len(r.to) >= g.MaxDeg {
		mi, mw := 0, g.score(r, 0)
		for i := 1; i < len(r.to); i++ {
			if sc := g.score(r, i); sc < mw {
				mi, mw = i, sc
			}
		}
		if mw >= s {
			return
		}
		nr := r.clone(c, 0)
		nr.to[mi] = v
		xs := nr.x[mi*c : (mi+1)*c]
		for k := range xs {
			xs[k] = 0
		}
		xs[ch] = x
		g.rows[u] = nr
		return
	}
	var nr *row
	if r == nil {
		nr = &row{}
	} else {
		nr = r.clone(c, 1)
	}
	nr.to = append(nr.to, v)
	nr.x = append(nr.x, make([]float32, c)...)
	nr.x[(len(nr.to)-1)*c+ch] = x
	g.rows[u] = nr
	g.edges++
}

// Decay multiplies every channel value by f and drops edges whose score falls
// below eps.
func (g *Graph) Decay(f, eps float32) {
	c := g.c
	for u, r := range g.rows {
		if r == nil {
			continue
		}
		nr := &row{to: make([]int32, 0, len(r.to)), x: make([]float32, 0, len(r.x))}
		for i, t := range r.to {
			xs := make([]float32, c)
			for k := range xs {
				xs[k] = r.x[i*c+k] * f
			}
			if g.w.Score(xs) >= eps {
				nr.to = append(nr.to, t)
				nr.x = append(nr.x, xs...)
			} else {
				g.edges--
			}
		}
		if len(nr.to) == 0 {
			nr = nil
		}
		g.rows[u] = nr
	}
}

// Remove deletes all edges of node u (forgetting). It looks at every row: the degree cap of u may have evicted an edge its
// neighbour still has.
func (g *Graph) Remove(u int32) {
	if r := g.rows[u]; r != nil {
		g.edges -= len(r.to)
		g.rows[u] = nil
	}
	c := g.c
	for t, o := range g.rows {
		if o == nil {
			continue
		}
		i := slices.Index(o.to, u)
		if i < 0 {
			continue
		}
		nr := &row{to: make([]int32, 0, len(o.to)-1), x: make([]float32, 0, len(o.x)-c)}
		nr.to = append(append(nr.to, o.to[:i]...), o.to[i+1:]...)
		nr.x = append(append(nr.x, o.x[:i*c]...), o.x[(i+1)*c:]...)
		if len(nr.to) == 0 {
			nr = nil
		}
		g.rows[t] = nr
		g.edges--
	}
}
