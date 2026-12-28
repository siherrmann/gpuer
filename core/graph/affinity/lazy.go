package affinity

import (
	"container/list"
	"math"
	"sort"
)

// Backing supplies the rows of a Lazy graph that are not resident (typically a sorted run on disk, newest run wins). Rows it returns are copied; the
// slices may be reused by the caller afterwards.
type Backing interface {
	// LoadRow returns the stored row of u; ok is false when u has no row. The two slices have len(to) and len(to)*C elements.
	LoadRow(u int32) (to []int32, x []float32, ok bool)
}

// Op is one recorded Add call (the unit of the write-ahead record: replaying the Adds in order on the same backing rows reproduces every row exactly).
type Op struct {
	U, V int32
	Ch   int
	X    float32
}

// Lazy is the writable affinity graph whose rows live in a Backing store: only the rows that were modified since the last Clean (dirty) and a bounded cache
// of recently read rows are resident, so the memory of the graph is O(dirty rows + cache), not O(nodes). Semantics are those of Graph: symmetric Adds,
// per-node cap MaxDeg (the weakest edge by score is evicted, a new edge that is not stronger than the weakest one is dropped), A = sum_k w_k * ch_k.
// Rows are copy-on-write (a published row is never modified), so a Row returned by Row stays valid while the graph changes.
//
// Not safe for concurrent use. Decay and Remove are not offered: a global decay would have to rewrite every stored row (use Graph for that).
type Lazy struct {
	MaxDeg   int
	KeepZero bool

	c     int
	w     Weights
	back  Backing
	dirty map[int32]*row
	cache map[int32]*list.Element
	lru   *list.List // of *cached, most recent first
	capN  int

	track bool
	ops   []Op
	hit   int64
	miss  int64
}

type cached struct {
	u int32
	r *row // nil: the backing store has no row for u
}

// NewLazy creates a graph scoring with w. cacheRows bounds the number of clean rows kept after a read (0: 4096).
func NewLazy(maxDeg int, w Weights, back Backing, cacheRows int) *Lazy {
	if cacheRows <= 0 {
		cacheRows = 4096
	}
	return &Lazy{MaxDeg: maxDeg, c: len(w.W), w: w, back: back, dirty: map[int32]*row{}, cache: map[int32]*list.Element{}, lru: list.New(), capN: cacheRows}
}

// C is the channel count.
func (g *Lazy) C() int { return g.c }

// Weights returns the scoring weights.
func (g *Lazy) Weights() Weights { return g.w }

// SetBacking replaces the backing store (after a seal: the new runs) and drops the clean cache, which may hold rows the new backing answers differently.
func (g *Lazy) SetBacking(b Backing) {
	g.back = b
	g.cache = map[int32]*list.Element{}
	g.lru.Init()
}

// Track switches the recording of Add calls on or off (the write-ahead record of the store).
func (g *Lazy) Track(on bool) { g.track = on }

// TakeOps returns the Add calls since the last call (while tracking) and clears the record.
func (g *Lazy) TakeOps() []Op {
	out := g.ops
	g.ops = nil
	return out
}

// HasOps reports whether recorded Adds are waiting.
func (g *Lazy) HasOps() bool { return len(g.ops) > 0 }

// Dirty returns the nodes whose row was modified since the last Clean, ascending.
func (g *Lazy) Dirty() []int32 {
	out := make([]int32, 0, len(g.dirty))
	for u := range g.dirty {
		out = append(out, u)
	}
	sort.Slice(out, func(i, j int) bool { return out[i] < out[j] })
	return out
}

// NDirty is the number of modified rows.
func (g *Lazy) NDirty() int { return len(g.dirty) }

// Clean declares the dirty rows persisted (they are in the backing store now): they move into the clean cache and the dirty set is empty.
func (g *Lazy) Clean() {
	for u, r := range g.dirty {
		g.put(u, r)
	}
	g.dirty = map[int32]*row{}
}

// CacheStats returns the cache hits and misses (backing loads) so far.
func (g *Lazy) CacheStats() (hit, miss int64) { return g.hit, g.miss }

func (g *Lazy) put(u int32, r *row) {
	if e, ok := g.cache[u]; ok {
		e.Value.(*cached).r = r
		g.lru.MoveToFront(e)
		return
	}
	g.cache[u] = g.lru.PushFront(&cached{u, r})
	for g.lru.Len() > g.capN {
		e := g.lru.Back()
		delete(g.cache, e.Value.(*cached).u)
		g.lru.Remove(e)
	}
}

// get returns the current row of u (dirty, cached or loaded), nil if it has none.
func (g *Lazy) get(u int32) *row {
	if r, ok := g.dirty[u]; ok {
		return r
	}
	if e, ok := g.cache[u]; ok {
		g.lru.MoveToFront(e)
		g.hit++
		return e.Value.(*cached).r
	}
	g.miss++
	var r *row
	if g.back != nil {
		if to, x, ok := g.back.LoadRow(u); ok && len(to) > 0 {
			r = &row{to: append([]int32(nil), to...), x: append([]float32(nil), x...)}
		}
	}
	g.put(u, r)
	return r
}

// Row returns the adjacency of u (a read-only view).
func (g *Lazy) Row(u int32) Row {
	r := g.get(u)
	if r == nil {
		return Row{C: g.c}
	}
	return Row{To: r.to, X: r.x, C: g.c}
}

func (g *Lazy) score(r *row, i int) float32 { return g.w.Score(r.x[i*g.c : (i+1)*g.c]) }

// Weight is A(u,v) (0 if absent).
func (g *Lazy) Weight(u, v int32) float32 {
	if r := g.get(u); r != nil {
		for i, t := range r.to {
			if t == v {
				return g.score(r, i)
			}
		}
	}
	return 0
}

// Degree is the sum of the scores of the row of u.
func (g *Lazy) Degree(u int32) float32 {
	r := g.get(u)
	if r == nil {
		return 0
	}
	var s float32
	for i := range r.to {
		s += g.score(r, i)
	}
	return s
}

// Add accumulates x onto channel ch of the undirected edge (u,v).
func (g *Lazy) Add(u, v int32, ch int, x float32) {
	if u == v {
		return
	}
	if ch < 0 || ch >= g.c {
		panic("affinity: channel out of range")
	}
	if g.track {
		g.ops = append(g.ops, Op{u, v, ch, x})
	}
	g.addDir(u, v, ch, x)
	g.addDir(v, u, ch, x)
}

func (g *Lazy) addDir(u, v int32, ch int, x float32) {
	c := g.c
	r := g.get(u)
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
			g.dirty[u] = nr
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
		g.dirty[u] = nr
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
	g.dirty[u] = nr
}

// SetRow installs a complete row as dirty (replaying a stored row). to/x are copied.
func (g *Lazy) SetRow(u int32, to []int32, x []float32) {
	if len(to) == 0 {
		g.dirty[u] = nil
		return
	}
	g.dirty[u] = &row{to: append([]int32(nil), to...), x: append([]float32(nil), x...)}
}

// Spread is bounded spreading activation with the semantics of View.Spread (degree-normalised propagation damped by 1/sqrt(du*dv), the `keep` most
// active nodes per round, summed activation returned, fixed iteration order), reading rows through the cache.
func (g *Lazy) Spread(seeds map[int32]float32, steps int, decay float32, keep int) map[int32]float32 {
	deg := map[int32]float32{}
	degOf := func(u int32) float32 {
		if d, ok := deg[u]; ok {
			return d
		}
		d := g.Degree(u)
		deg[u] = d
		return d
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
			du := degOf(u)
			if du == 0 {
				continue
			}
			r := g.get(u)
			if r == nil {
				continue
			}
			// the row can be evicted from the cache while the neighbours' rows are read: keep a reference
			for i, t := range r.to {
				nx[t] += decay * cur[u] * g.score(r, i) / float32(math.Sqrt(float64(du*degOf(t)))+1e-9)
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

// Channels returns a copy of the channel values of the edge (u,v), or nil.
func (g *Lazy) Channels(u, v int32) []float32 {
	if r := g.get(u); r != nil {
		for i, t := range r.to {
			if t == v {
				return append([]float32(nil), r.x[i*g.c:(i+1)*g.c]...)
			}
		}
	}
	return nil
}

// Remove deletes all edges of node u (forgetting; the unit was purged). The removal is recorded as an Op with Ch = -1 and V = -1 while tracking, so a replay
// of the recorded sequence reproduces the rows. A row that kept u while u had dropped it (its row was full) still names u: finding it would mean reading
// every stored row, so the caller must not treat an id in a row as a live node.
func (g *Lazy) Remove(u int32) {
	if g.track {
		g.ops = append(g.ops, Op{U: u, V: -1, Ch: -1})
	}
	r := g.get(u)
	if r == nil {
		return
	}
	c := g.c
	for _, t := range r.to {
		o := g.get(t)
		if o == nil {
			continue
		}
		for i, w := range o.to {
			if w != u {
				continue
			}
			nr := &row{to: make([]int32, 0, len(o.to)-1), x: make([]float32, 0, len(o.x)-c)}
			nr.to = append(append(nr.to, o.to[:i]...), o.to[i+1:]...)
			nr.x = append(append(nr.x, o.x[:i*c]...), o.x[(i+1)*c:]...)
			if len(nr.to) == 0 {
				nr = nil
			}
			g.dirty[t] = nr
			break
		}
	}
	g.dirty[u] = nil
}

// Apply replays one recorded op (an Add or a Remove).
func (g *Lazy) Apply(o Op) {
	if o.Ch < 0 {
		g.Remove(o.U)
		return
	}
	g.Add(o.U, o.V, o.Ch, o.X)
}

// SetWeights replaces the channel weights (same channel count): every edge is scored with them from now on. Rows hold channel values only, so no
// row changes; callers drop what they cached from scores (communities, summaries).
func (g *Lazy) SetWeights(w Weights) {
	if len(w.W) != g.c {
		panic("affinity: channel count mismatch")
	}
	g.w = w
}

// ChannelSum returns the total of channel ch over all directed edges of the given rows (a convenience for tests and reports).
func (g *Lazy) ChannelSum(ch int, units []int32) float64 {
	var s float64
	for _, u := range units {
		r := g.Row(u)
		for i := range r.To {
			s += float64(r.Channels(i)[ch])
		}
	}
	return s
}
