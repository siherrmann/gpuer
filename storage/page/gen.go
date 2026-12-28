package page

import (
	"math"
	"math/rand"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/intconv"
)

// SynthParams configures the LFR-style hierarchical synthetic graph. These graphs are SYSTEMS benchmarks (layout,
// paging, cache behaviour); they are not training data and carry no semantics.
type SynthParams struct {
	N        int
	AvgDeg   float64 // mean degree
	Fanout   int     // leaf communities per parent group (hierarchy fanout)
	Levels   int     // hierarchy levels above the leaves
	MinComm  int     // leaf community size range (power law exponent 3)
	MaxComm  int
	PLeaf    float64 // edge scope probabilities: within leaf, within parent, within grand-parent, anywhere
	PParent  float64
	PGrand   float64
	DegAlpha float64 // Pareto exponent of the degree distribution
	MaxDeg   int
	Burst    float64 // mean arrival burst length (nodes of one leaf community arriving together)
	Active   int     // leaf communities active at the same time during arrival
	TextMean float64 // mean unit text bytes
	Dim      int     // latent coordinate dimension (0 = none)
	Seed     int64
}

// DefaultSynth returns parameters in the regime of the emergent memory graph (mean degree ~10, hub tail).
func DefaultSynth(n int) SynthParams {
	return SynthParams{N: n, AvgDeg: 10, Fanout: 8, Levels: 3, MinComm: 30, MaxComm: 3000, PLeaf: 0.62, PParent: 0.2, PGrand: 0.1,
		DegAlpha: 2.5, MaxDeg: 100, Burst: 40, Active: 8, TextMean: 600, Dim: 0, Seed: 1}
}

// Synth is a generated graph in ARRIVAL id order (id = arrival rank) with its planted ground truth.
type Synth struct {
	G      *graph.Graph
	Size   []uint32  // record bytes (header + adjacency + text)
	Text   []uint32  // text bytes
	Lab    [][]int32 // planted labels, finest first: Lab[0] leaf community, Lab[1] parent group, ...
	Leaf   [][]int32 // members of every leaf community (arrival ids)
	Coords []float32 // n x Dim latent coordinates (nil when Dim == 0)
	Dim    int
}

// GenSynth builds the graph. Arrival order is a bursty interleaving of popular communities (temporal locality
// of a real stream: what was written together is related), so arrival layout is a fair baseline.
func GenSynth(p SynthParams) *Synth {
	rng := rand.New(rand.NewSource(p.Seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	n := p.N
	var csz []int
	for tot := 0; tot < n; {
		u := rng.Float64()
		s := int(float64(p.MinComm) / math.Sqrt(1-u*(1-float64(p.MinComm)/float64(p.MaxComm))))
		s = min(max(s, p.MinComm), p.MaxComm)
		if tot+s > n {
			s = n - tot
		}
		csz = append(csz, s)
		tot += s
	}
	nl := len(csz)
	start := make([]int, nl+1)
	for i, s := range csz {
		start[i+1] = start[i] + s
	}
	lab := make([][]int32, p.Levels+1)
	for l := range lab {
		lab[l] = make([]int32, n)
	}
	leafOf := make([]int32, n)
	for c := 0; c < nl; c++ {
		for v := start[c]; v < start[c+1]; v++ {
			leafOf[v] = int32(c)
			g := c
			lab[0][v] = int32(c)
			for l := 1; l <= p.Levels; l++ {
				g /= p.Fanout
				lab[l][v] = intconv.To[int32](g)
			}
		}
	}
	scope := func(v int, level int) (int, int) {
		c := int(leafOf[v])
		if level == 0 {
			return start[c], start[c+1]
		}
		span := 1
		for i := 0; i < level; i++ {
			span *= p.Fanout
		}
		g0 := c / span * span
		return start[g0], start[min(g0+span, nl)]
	}
	deg := make([]float64, n)
	var sum float64
	for i := range deg {
		d := 2 * math.Pow(1-rng.Float64(), -1/(p.DegAlpha-1))
		deg[i] = math.Min(d, float64(p.MaxDeg))
		sum += deg[i]
	}
	scl := p.AvgDeg * float64(n) / sum
	for i := range deg {
		deg[i] = math.Min(math.Max(deg[i]*scl, 1), float64(p.MaxDeg))
	}
	arr := arrivalPerm(p, rng, start, csz)
	b := graph.NewBuilder(n)
	for v := 0; v < n; v++ {
		stubs := int(deg[v]/2 + rng.Float64())
		for s := 0; s < stubs; s++ {
			r := rng.Float64()
			lv := 99
			switch {
			case r < p.PLeaf:
				lv = 0
			case r < p.PLeaf+p.PParent:
				lv = 1
			case r < p.PLeaf+p.PParent+p.PGrand:
				lv = 2
			}
			var u int
			if lv == 99 {
				u = rng.Intn(n)
			} else {
				lo, hi := scope(v, min(lv, p.Levels))
				u = lo + rng.Intn(hi-lo)
				if u2 := lo + rng.Intn(hi-lo); deg[u2] > deg[u] { // mild preferential bias
					u = u2
				}
			}
			b.Add(intconv.To[int32](arr[v]), intconv.To[int32](arr[u]), 1)
		}
	}
	s := &Synth{G: b.Build(), Size: make([]uint32, n), Text: make([]uint32, n), Lab: make([][]int32, p.Levels+1), Leaf: make([][]int32, nl), Dim: p.Dim}
	for l := range s.Lab {
		s.Lab[l] = make([]int32, n)
	}
	for v := 0; v < n; v++ {
		a := arr[v]
		for l := range s.Lab {
			s.Lab[l][a] = lab[l][v]
		}
		s.Leaf[leafOf[v]] = append(s.Leaf[leafOf[v]], intconv.To[int32](a))
		t := math.Exp(rng.NormFloat64()*0.7) * p.TextMean / math.Exp(0.245)
		s.Text[a] = uint32(math.Min(math.Max(t, 64), 8000))
	}
	for v := 0; v < n; v++ {
		s.Size[v] = 16 + intconv.To[uint32](s.G.Deg(int32(v)))*8 + s.Text[v]
	}
	if p.Dim > 0 {
		s.Coords = make([]float32, n*p.Dim)
		cen := make([]map[int32][]float32, p.Levels+1)
		for l := range cen {
			cen[l] = map[int32][]float32{}
		}
		for v := 0; v < n; v++ {
			for l := p.Levels; l >= 0; l-- {
				c := s.Lab[l][v]
				if cen[l][c] == nil {
					x := make([]float32, p.Dim)
					for j := range x {
						x[j] = float32(rng.NormFloat64() * math.Pow(0.55, float64(p.Levels-l)))
					}
					cen[l][c] = x
				}
				for j := 0; j < p.Dim; j++ {
					s.Coords[v*p.Dim+j] += cen[l][c][j]
				}
			}
			for j := 0; j < p.Dim; j++ {
				s.Coords[v*p.Dim+j] += float32(rng.NormFloat64() * 0.25)
			}
		}
	}
	return s
}

func arrivalPerm(p SynthParams, rng *rand.Rand, start, csz []int) []int {
	nl := len(csz)
	n := p.N
	rank := rng.Perm(nl)
	pop := make([]float64, nl)
	var mx float64
	for c := range pop {
		pop[c] = 1 / math.Pow(float64(rank[c]+1), 0.9)
		mx = math.Max(mx, pop[c])
	}
	queue := make([][]int, nl)
	left := make([]int, nl)
	nonEmpty := make([]int, 0, nl)
	for c := 0; c < nl; c++ {
		q := make([]int, csz[c])
		for i := range q {
			q[i] = start[c] + i
		}
		rng.Shuffle(len(q), func(i, j int) { q[i], q[j] = q[j], q[i] })
		queue[c] = q
		left[c] = len(q)
		nonEmpty = append(nonEmpty, c)
	}
	draw := func() int {
		for {
			c := nonEmpty[rng.Intn(len(nonEmpty))]
			if rng.Float64()*mx < pop[c] {
				return c
			}
		}
	}
	active := make([]int, 0, p.Active)
	for len(active) < p.Active {
		active = append(active, draw())
	}
	arr := make([]int, n)
	next, bursts := 0, 0
	for next < n {
		ai := rng.Intn(len(active))
		c := active[ai]
		for bl := 1 + int(rng.ExpFloat64()*p.Burst); bl > 0 && left[c] > 0; bl-- {
			left[c]--
			arr[queue[c][left[c]]] = next
			next++
		}
		if left[c] == 0 {
			for i, x := range nonEmpty {
				if x == c {
					nonEmpty[i] = nonEmpty[len(nonEmpty)-1]
					nonEmpty = nonEmpty[:len(nonEmpty)-1]
					break
				}
			}
			if len(nonEmpty) == 0 {
				break
			}
			active[ai] = draw()
		}
		bursts++
		if bursts%300 == 0 { // topic drift
			active[rng.Intn(len(active))] = draw()
		}
	}
	return arr
}

// SeedFn returns the similarity/lexical seed nodes for a target node.
// (type declared in sim.go)

// SeedFn builds a SeedFn: the target plus k-1 seeds from its leaf community (75%), parent group (15%) or
// anywhere (10%): the neighbourhood a similarity / lexical search would return.
func (s *Synth) SeedFn(k int) SeedFn {
	n := s.G.N()
	parent := map[int32][]int32{}
	if len(s.Lab) > 1 {
		for v := 0; v < n; v++ {
			parent[s.Lab[1][v]] = append(parent[s.Lab[1][v]], int32(v))
		}
	}
	return func(t int32, rng *rand.Rand) []int32 {
		out := []int32{t}
		for len(out) < k {
			r := rng.Float64()
			var c []int32
			switch {
			case r < 0.75:
				c = s.Leaf[s.Lab[0][t]]
			case r < 0.9 && len(s.Lab) > 1:
				c = parent[s.Lab[1][t]]
			}
			if c == nil {
				out = append(out, intconv.To[int32](rng.Intn(n)))
			} else {
				out = append(out, c[rng.Intn(len(c))])
			}
		}
		return out
	}
}
