package affinity

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

// The channel set and the hand weighting of the production configuration; the
// numbers are fabricated where a test needs a known distribution.
var chNames = []string{"seq", "sim", "ref", "use"}

// handW is the hand weighting the learner starts from (the "use" channel
// starts at zero: it records values without scoring).
var handW = []float64{1, 0.6, 0.5, 0}

const (
	chSeq = iota
	chSim
	chRef
	chUse
)

func handWeights() Weights { return Weights{Names: chNames, W: handW} }

// addOp is one channel addition of the ingest sequence.
type addOp struct {
	u, v int32
	ch   int
	x    float32
}

// ingest generates the Add sequence a memory of n units produces: one sequence
// edge, up to four similarity edges to earlier units, and reference edges to up
// to eight earlier units per rare token. Units come in topical bursts, so some
// nodes become hubs and their rows overflow.
func ingest(seed int64, n int) []addOp {
	r := rand.New(rand.NewSource(seed))
	var ops []addOp
	posting := map[int][]int32{} // rare token -> units
	for id := int32(0); id < int32(n); id++ {
		if id > 0 {
			ops = append(ops, addOp{id - 1, id, chSeq, 1})
		}
		if id > 4 {
			for k := 0; k < 4; k++ {
				var o int32
				if r.Intn(3) > 0 { // mostly nearby, inside the same topical burst
					o = id - 1 - int32(r.Intn(min(int(id), 40)))
				} else {
					o = int32(r.Intn(int(id)))
				}
				ops = append(ops, addOp{id, o, chSim, 0.25 + 0.75*r.Float32()})
			}
		}
		for t := 0; t < 2; t++ {
			tok := r.Intn(n/20 + 1)
			p := posting[tok]
			if len(p) > 8 {
				p = p[len(p)-8:]
			}
			idf := float32(math.Log(float64(id+1) / float64(len(posting[tok])+1)))
			for _, o := range p {
				ops = append(ops, addOp{id, o, chRef, idf / float32(math.Log(float64(id+2)))})
			}
			posting[tok] = append(posting[tok], id)
		}
	}
	return ops
}

// buildPair plays the ingest sequence into a scalar graph.Dyn and an affinity
// graph of the same degree cap, so the two can be compared.
func buildPair(maxDeg int, ops []addOp) (*Graph, *graph.Dyn) {
	d := graph.NewDyn(maxDeg)
	g := New(maxDeg, handWeights())
	for _, op := range ops {
		d.Add(op.u, op.v, float32(handW[op.ch])*op.x)
		g.Add(op.u, op.v, op.ch, op.x)
	}
	return g, d
}

func sortedNeighbors(e []graph.Edge) []graph.Edge {
	e = append([]graph.Edge(nil), e...)
	sort.Slice(e, func(i, j int) bool { return e[i].To < e[j].To })
	return e
}

// compareToDyn returns the number of node rows whose neighbour sets differ and
// the largest relative weight difference over the matching edges.
func compareToDyn(g *Graph, d *graph.Dyn) (setDiff int, maxRel float64) {
	for u := int32(0); u < int32(d.N()); u++ {
		a, b := sortedNeighbors(d.Neighbors(u)), sortedNeighbors(g.Neighbors(u))
		same := len(a) == len(b)
		for i := 0; same && i < len(a); i++ {
			if a[i].To != b[i].To {
				same = false
				break
			}
			den := math.Max(math.Abs(float64(a[i].W)), 1e-6)
			maxRel = math.Max(maxRel, math.Abs(float64(a[i].W-b[i].W))/den)
		}
		if !same {
			setDiff++
		}
	}
	return setDiff, maxRel
}

// synth draws a sparse non-negative channel vector and a label from the
// generating mixture (trueW, trueB).
func synth(r *rand.Rand, trueW []float64, trueB float64) Sample {
	x := make([]float32, len(trueW))
	z := trueB
	for k := range x {
		if r.Float64() < 0.6 {
			x[k] = r.Float32()
			z += trueW[k] * float64(x[k])
		}
	}
	y := float32(0)
	if r.Float64() < sigmoid(z) {
		y = 1
	}
	return Sample{X: x, Y: y}
}

// fitStream fits batches batches of bs samples from the generating mixture.
func fitStream(c *Combiner, seed int64, trueW []float64, trueB float64, batches, bs int, lr float64) {
	r := rand.New(rand.NewSource(seed))
	for i := 0; i < batches; i++ {
		b := make([]Sample, bs)
		for j := range b {
			b[j] = synth(r, trueW, trueB)
		}
		c.Fit(b, lr)
	}
}

// memBacking is a Backing over a snapshot of a Graph: the "disk" of these tests.
type memBacking struct{ v *View }

func (b memBacking) LoadRow(u int32) ([]int32, []float32, bool) {
	if int(u) >= b.v.N() {
		return nil, nil, false
	}
	r := b.v.Row(u)
	if r.Len() == 0 {
		return nil, nil, false
	}
	return r.To, r.X, true
}

// rowsEqual checks that two rows hold the same neighbours, in the same order,
// with the same channel values.
func rowsEqual(t *testing.T, a, b Row, what string) {
	t.Helper()
	require.Equalf(t, a.Len(), b.Len(), "%s: degree", what)
	require.Equalf(t, a.To, b.To, "%s: neighbours", what)
	require.Equalf(t, a.X, b.X, "%s: channel values", what)
}
