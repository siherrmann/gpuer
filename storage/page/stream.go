package page

import (
	"math"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/intconv"
)

// StreamOpts configures streaming placement (LDG / Fennel style, with optional restreaming).
type StreamOpts struct {
	PageBytes int
	Fill      float64 // target fill fraction of a page (slack for later inserts and repairs), e.g. 0.85
	Passes    int     // 1 = pure online (only already-placed neighbours), >1 = restreaming over all neighbours
	Gamma     float64 // exponent of the balance penalty (1 = LDG)
}

// Online is an incremental placer: Insert places one new node by edge affinity (LDG), Repair re-places existing
// nodes (restreaming) with all neighbours placed so far. The graph may be larger than what was inserted: only
// placed neighbours (pg >= 0) count, so the same structure serves the offline simulation and a live store.
type Online struct {
	g      *graph.Graph
	size   []uint32
	capB   int
	gamma  float64
	pg     []int32
	used   []int
	open   int
	cs     []cand
	Moves  int64 // nodes moved by Repair
	Scans  int64 // neighbour entries inspected (insertion / repair cost)
	Opened int64 // pages opened
}

type cand struct {
	p int32
	w float32
}

// NewOnline creates a placer over g (record sizes size, nil = 1) with pages of pageBytes filled up to fill.
func NewOnline(g *graph.Graph, size []uint32, pageBytes int, fill, gamma float64) *Online {
	o := &Online{g: g, size: size, capB: int(float64(pageBytes) * fill), gamma: gamma, pg: make([]int32, g.N()), open: -1}
	for i := range o.pg {
		o.pg[i] = -1
	}
	if o.gamma == 0 {
		o.gamma = 1
	}
	return o
}

func (o *Online) sz(v int32) int {
	if o.size == nil {
		return 1
	}
	return int(o.size[v])
}

// place (re)places v: the page with the most neighbour weight x (1-fill)^gamma that has room, else the open page.
func (o *Online) place(v int32) {
	s := o.sz(v)
	if o.pg[v] >= 0 {
		o.used[o.pg[v]] -= s
	}
	o.cs = o.cs[:0]
	to, w := o.g.Row(v)
	o.Scans += int64(len(to))
	for i, u := range to {
		p := o.pg[u]
		if p < 0 {
			continue
		}
		found := false
		for j := range o.cs {
			if o.cs[j].p == p {
				o.cs[j].w += w[i]
				found = true
				break
			}
		}
		if !found {
			o.cs = append(o.cs, cand{p, w[i]})
		}
	}
	best, bs := int32(-1), 0.0
	for _, c := range o.cs {
		if o.used[c.p]+s > o.capB {
			continue
		}
		f := float64(o.used[c.p]) / float64(o.capB)
		if sc := float64(c.w) * math.Pow(1-f, o.gamma); sc > bs {
			best, bs = c.p, sc
		}
	}
	if best < 0 {
		if old := o.pg[v]; old >= 0 && (o.used[old] == 0 || o.used[old]+s <= o.capB) { // a record larger than a page keeps the one it has to itself
			best = old
		} else {
			if o.open < 0 || o.used[o.open]+s > o.capB {
				o.used = append(o.used, 0)
				o.open = len(o.used) - 1
				o.Opened++
			}
			best = intconv.To[int32](o.open)
		}
	}
	if o.pg[v] >= 0 && o.pg[v] != best {
		o.Moves++
	}
	o.pg[v] = best
	o.used[best] += s
}

// Insert places a new node (its already placed neighbours are the back-edges known at insert time).
func (o *Online) Insert(v int32) { o.place(v) }

// Repair re-places the nodes lo..hi-1 once (one restreaming pass over a window) and returns the moves done.
func (o *Online) Repair(lo, hi int) int64 {
	m0 := o.Moves
	for v := lo; v < hi; v++ {
		if o.pg[v] >= 0 {
			o.place(intconv.To[int32](v))
		}
	}
	return o.Moves - m0
}

// Layout returns the current assignment (only placed nodes have a page >= 0).
func (o *Online) Layout() Layout { return Layout{Page: o.pg, NPages: len(o.used)} }

// StreamPlace places all nodes in the given arrival order with Passes passes (offline simulation of the above).
func StreamPlace(g *graph.Graph, order []int32, size []uint32, op StreamOpts) Layout {
	o := NewOnline(g, size, op.PageBytes, op.Fill, op.Gamma)
	for pass := 0; pass < max(op.Passes, 1); pass++ {
		for _, v := range order {
			o.place(v)
		}
	}
	return o.Layout()
}

// SubGraph returns the graph induced on nodes lo..hi-1 (ids shifted by lo). With lo=0 it is the prefix graph.
func SubGraph(g *graph.Graph, lo, hi int) *graph.Graph {
	n := hi - lo
	out := &graph.Graph{Off: make([]int64, n+1)}
	for u := lo; u < hi; u++ {
		to, w := g.Row(intconv.To[int32](u))
		for i, v := range to {
			if int(v) >= lo && int(v) < hi {
				out.To = append(out.To, v-intconv.To[int32](lo))
				out.W = append(out.W, w[i])
			}
		}
		out.Off[u-lo+1] = int64(len(out.To))
	}
	return out
}

// OnlineLabel is streaming placement with one open page per emergent label (write buffer per cluster): a new node
// takes the label that dominates the weight of its already placed neighbours (online label propagation; a node
// without placed neighbours opens a new label) and is appended to that label's open page; a full page is sealed and
// a fresh one opened. Pages hold label-coherent nodes without any global pass; the price is one partly filled open
// page per live label (reported by OpenPages / space overhead via Layout().NPages).
type OnlineLabel struct {
	g     *graph.Graph
	size  []uint32
	capB  int
	label []int32
	pg    []int32
	used  []int
	open  map[int32]int32
	nlab  int32
	acc   map[int32]float32
}

// NewOnlineLabel creates the placer (fill is the fraction of a page that is filled before it is sealed).
func NewOnlineLabel(g *graph.Graph, size []uint32, pageBytes int, fill float64) *OnlineLabel {
	o := &OnlineLabel{g: g, size: size, capB: int(float64(pageBytes) * fill), label: make([]int32, g.N()), pg: make([]int32, g.N()), open: map[int32]int32{}, acc: map[int32]float32{}}
	for i := range o.pg {
		o.pg[i], o.label[i] = -1, -1
	}
	return o
}

// Insert places v.
func (o *OnlineLabel) Insert(v int32) {
	to, w := o.g.Row(v)
	clear(o.acc)
	for i, u := range to {
		if l := o.label[u]; l >= 0 {
			o.acc[l] += w[i]
		}
	}
	best, bw := int32(-1), float32(0)
	for l, x := range o.acc {
		if x > bw || (x == bw && l < best) {
			best, bw = l, x
		}
	}
	if best < 0 {
		best = o.nlab
		o.nlab++
	}
	s := 1
	if o.size != nil {
		s = int(o.size[v])
	}
	p, ok := o.open[best]
	if !ok || o.used[p]+s > o.capB {
		o.used = append(o.used, 0)
		p = intconv.To[int32](len(o.used) - 1)
		o.open[best] = p
	}
	o.label[v], o.pg[v] = best, p
	o.used[p] += s
}

// Layout returns the assignment.
func (o *OnlineLabel) Layout() Layout { return Layout{Page: o.pg, NPages: len(o.used)} }

// OpenPages is the number of labels (each holds one partly filled open page).
func (o *OnlineLabel) OpenPages() int { return len(o.open) }
