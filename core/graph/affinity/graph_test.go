package affinity

import (
	"bytes"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

// star is a graph whose node 0 is joined to 1, 2 and 3 on the similarity
// channel with rising values, under a generous degree cap.
func star() *Graph {
	g := New(8, handWeights())
	g.Add(0, 1, chSim, 0.2)
	g.Add(0, 2, chSim, 0.5)
	g.Add(0, 3, chSim, 0.9)
	return g
}

func TestRow_clone(t *testing.T) {
	t.Run("copies the neighbours and the channel values", func(t *testing.T) {
		r := &row{to: []int32{1, 2}, x: []float32{1, 2, 3, 4}}
		n := r.clone(2, 0)
		assert.Equal(t, r.to, n.to)
		assert.Equal(t, r.x, n.x)
	})

	t.Run("does not share memory with the row it copies", func(t *testing.T) {
		r := &row{to: []int32{1}, x: []float32{1, 2}}
		n := r.clone(2, 0)
		n.to[0], n.x[0] = 9, 9
		assert.Equal(t, int32(1), r.to[0])
		assert.Equal(t, float32(1), r.x[0])
	})

	t.Run("reserves room for the extra edges", func(t *testing.T) {
		r := &row{to: []int32{1}, x: []float32{1, 2}}
		n := r.clone(2, 3)
		assert.Equal(t, 4, cap(n.to))
		assert.Equal(t, 8, cap(n.x))
	})
}

func TestRow_Len(t *testing.T) {
	t.Run("is the degree", func(t *testing.T) {
		assert.Equal(t, 3, star().Row(0).Len())
	})

	t.Run("is zero for a node without edges", func(t *testing.T) {
		g := star()
		g.Grow(10)
		assert.Zero(t, g.Row(9).Len())
	})
}

func TestRow_Channels(t *testing.T) {
	t.Run("is the channel values of that edge", func(t *testing.T) {
		r := star().Row(0)
		for i, want := range []float32{0.2, 0.5, 0.9} {
			assert.Equalf(t, want, r.Channels(i)[chSim], "edge %d", i)
			assert.Lenf(t, r.Channels(i), len(chNames), "edge %d", i)
		}
	})

	t.Run("leaves the untouched channels at zero", func(t *testing.T) {
		assert.Zero(t, star().Row(0).Channels(0)[chRef])
	})
}

func TestView_N(t *testing.T) {
	t.Run("is the highest node plus one", func(t *testing.T) {
		assert.Equal(t, 4, star().N())
	})

	t.Run("is zero for an untouched graph", func(t *testing.T) {
		assert.Zero(t, New(8, handWeights()).N())
	})
}

func TestView_C(t *testing.T) {
	t.Run("is the channel count of the weights", func(t *testing.T) {
		assert.Equal(t, len(chNames), star().C())
	})
}

func TestView_Weights(t *testing.T) {
	t.Run("is the weight vector the view scores with", func(t *testing.T) {
		assert.Equal(t, handWeights(), star().Weights())
	})

	t.Run("follows SetWeights on the graph", func(t *testing.T) {
		g := star()
		w := Weights{Version: 4, Names: chNames, W: []float64{1, 1, 1, 1}}
		g.SetWeights(w)
		assert.Equal(t, w, g.Weights())
	})
}

func TestView_Row(t *testing.T) {
	t.Run("is the adjacency with its channel values", func(t *testing.T) {
		r := star().Row(0)
		assert.Equal(t, []int32{1, 2, 3}, r.To)
		assert.Len(t, r.X, 3*len(chNames))
	})

	t.Run("is an empty row of the right width for a node without edges", func(t *testing.T) {
		g := star()
		g.Grow(10)
		r := g.Row(9)
		assert.Empty(t, r.To)
		assert.Equal(t, len(chNames), r.C)
	})
}

func TestView_score(t *testing.T) {
	t.Run("is the weighted sum of the channels of that edge", func(t *testing.T) {
		g := star()
		r := g.rows[0]
		assert.InDelta(t, 0.6*0.2, g.score(r, 0), 1e-6)
	})
}

func TestView_Weight(t *testing.T) {
	g := star()

	t.Run("is the affinity of an edge the graph holds", func(t *testing.T) {
		assert.InDelta(t, 0.6*0.9, g.Weight(0, 3), 1e-6)
	})

	t.Run("is symmetric", func(t *testing.T) {
		assert.Equal(t, g.Weight(0, 3), g.Weight(3, 0))
	})

	t.Run("is zero for an edge it does not hold", func(t *testing.T) {
		assert.Zero(t, g.Weight(1, 2))
	})
}

func TestView_Channels(t *testing.T) {
	g := star()

	t.Run("is the channel values of the edge", func(t *testing.T) {
		assert.Equal(t, float32(0.9), g.Channels(0, 3)[chSim])
	})

	t.Run("is nil for an edge it does not hold", func(t *testing.T) {
		assert.Nil(t, g.Channels(1, 2))
	})

	t.Run("is a copy, so a caller cannot change the row", func(t *testing.T) {
		c := g.Channels(0, 3)
		c[chSim] = 99
		assert.Equal(t, float32(0.9), g.Channels(0, 3)[chSim])
	})
}

func TestView_Neighbors(t *testing.T) {
	g := star()

	t.Run("is the adjacency with the affinity as weight", func(t *testing.T) {
		got := sortedNeighbors(g.Neighbors(0))
		require.Len(t, got, 3)
		assert.Equal(t, int32(1), got[0].To)
		assert.InDelta(t, 0.6*0.2, got[0].W, 1e-6)
	})

	t.Run("is nil for a node without edges", func(t *testing.T) {
		g.Grow(10)
		assert.Nil(t, g.Neighbors(9))
	})
}

func TestView_CSR32(t *testing.T) {
	g := star()

	t.Run("orders every row by descending weight", func(t *testing.T) {
		c := g.CSR32()
		row := c.To[c.Off[0]:c.Off[1]]
		assert.Equal(t, []int32{3, 2, 1}, row)
	})

	t.Run("the offsets end at the entry count", func(t *testing.T) {
		c := g.CSR32()
		assert.Equal(t, int32(len(c.To)), c.Off[len(c.Off)-1])
		assert.Len(t, c.W, len(c.To))
	})

	t.Run("is deterministic over a large ingest", func(t *testing.T) {
		ops := ingest(4, 2000)
		build := func() []byte {
			g := New(8, handWeights())
			for _, op := range ops {
				g.Add(op.u, op.v, op.ch, op.x)
			}
			var b bytes.Buffer
			c := g.CSR32()
			for i, v := range c.To {
				b.WriteByte(byte(v))
				b.WriteByte(byte(v >> 8))
				b.WriteByte(byte(math.Float32bits(c.W[i]) >> 24))
				b.WriteByte(byte(math.Float32bits(c.W[i]) >> 3))
			}
			for _, o := range c.Off {
				b.WriteByte(byte(o))
				b.WriteByte(byte(o >> 8))
			}
			return b.Bytes()
		}
		assert.Equal(t, build(), build())
	})
}

func TestView_CSR(t *testing.T) {
	t.Run("builds a symmetric graph of the node count", func(t *testing.T) {
		csr := plantedCommunities(t).CSR()
		require.Equal(t, 40, csr.N())
		for u := int32(0); u < 40; u++ {
			to, w := csr.Row(u)
			for i, v := range to {
				rt, rw := csr.Row(v)
				found := false
				for j := range rt {
					if rt[j] == u && rw[j] == w[i] {
						found = true
					}
				}
				require.Truef(t, found, "edge %d-%d is not symmetric", u, v)
			}
		}
	})

	t.Run("the communities it exports are the planted ones", func(t *testing.T) {
		levels := graph.Louvain(plantedCommunities(t).CSR(), 1, 1)
		require.NotEmpty(t, levels)
		found := false
		for _, comm := range levels {
			a, b := comm[0], comm[39]
			ok := a != b
			for i := 0; ok && i < 20; i++ {
				ok = comm[i] == a && comm[20+i] == b
			}
			found = found || ok
		}
		assert.True(t, found, "no level matched the planted split")
	})

	t.Run("drops an edge whose affinity is not positive", func(t *testing.T) {
		g := New(8, handWeights())
		g.KeepZero = true
		g.Add(0, 1, chUse, 1) // weight-zero channel: affinity 0
		assert.Zero(t, g.CSR().NNZ())
	})
}

// plantedCommunities is two cliques of 20 nodes joined by one weak edge.
func plantedCommunities(t *testing.T) *Graph {
	t.Helper()
	g := New(32, handWeights())
	r := rand.New(rand.NewSource(3))
	for c := 0; c < 2; c++ {
		for i := 0; i < 20; i++ {
			for j := i + 1; j < 20; j++ {
				if r.Intn(10) < 9 {
					g.Add(int32(c*20+i), int32(c*20+j), chSim, 0.5+r.Float32()/2)
				}
			}
		}
	}
	g.Add(3, 25, chSim, 0.05)
	return g
}

func TestView_has(t *testing.T) {
	g := star()

	t.Run("finds an edge of the row", func(t *testing.T) {
		assert.True(t, g.has(0, 2))
	})

	t.Run("does not find one the row lacks", func(t *testing.T) {
		assert.False(t, g.has(1, 2))
	})

	t.Run("does not find one in a row that does not exist", func(t *testing.T) {
		g.Grow(10)
		assert.False(t, g.has(9, 0))
	})
}

func TestView_ToDyn(t *testing.T) {
	t.Run("carries every positive edge over", func(t *testing.T) {
		d := star().ToDyn(8)
		assert.Equal(t, 4, d.N())
		assert.InDelta(t, 0.6*0.9, d.Weight(0, 3), 1e-6)
		assert.InDelta(t, 0.6*0.9, d.Weight(3, 0), 1e-6)
	})

	t.Run("drops an edge whose affinity is not positive", func(t *testing.T) {
		g := New(8, handWeights())
		g.KeepZero = true
		g.Add(0, 1, chUse, 1)
		assert.Zero(t, g.ToDyn(8).Edges())
	})

	t.Run("obeys the degree cap it is given", func(t *testing.T) {
		g := star()
		d := g.ToDyn(1)
		assert.LessOrEqual(t, len(d.Neighbors(0)), 1)
	})
}

func TestView_Spread(t *testing.T) {
	t.Run("agrees with the scalar graph on the heavy part", func(t *testing.T) {
		g, d := buildPair(32, ingest(2, 3000))
		seeds := map[int32]float32{10: 1, 500: 0.5}
		a := d.Spread(seeds, 3, 0.7, 50)
		b := g.Spread(seeds, 3, 0.7, 50)
		var diff, tot float64
		for k, v := range a {
			tot += math.Abs(float64(v))
			diff += math.Abs(float64(v - b[k]))
		}
		assert.LessOrEqual(t, diff, 1e-3*tot)
	})

	t.Run("is reproducible bit for bit", func(t *testing.T) {
		g, _ := buildPair(32, ingest(2, 500))
		seeds := map[int32]float32{10: 1}
		assert.Equal(t, g.Spread(seeds, 3, 0.7, 50), g.Spread(seeds, 3, 0.7, 50))
	})

	t.Run("keeps the seed activation and reaches the neighbours", func(t *testing.T) {
		got := star().Spread(map[int32]float32{0: 1}, 1, 0.5, 10)
		assert.GreaterOrEqual(t, got[0], float32(1))
		assert.Positive(t, got[3])
	})

	t.Run("keeps at most the requested number of nodes per round", func(t *testing.T) {
		got := star().Spread(map[int32]float32{0: 1}, 1, 1, 2)
		assert.Len(t, got, 3, "the seed plus the two strongest neighbours")
	})

	t.Run("no steps gives the seeds back", func(t *testing.T) {
		assert.Equal(t, map[int32]float32{0: 1}, star().Spread(map[int32]float32{0: 1}, 0, 0.5, 10))
	})
}

func TestNew(t *testing.T) {
	t.Run("takes the channel count from the weights", func(t *testing.T) {
		g := New(8, handWeights())
		assert.Equal(t, len(handW), g.C())
		assert.Equal(t, 8, g.MaxDeg)
	})

	t.Run("starts empty and does not keep zero-score edges", func(t *testing.T) {
		g := New(8, handWeights())
		assert.Zero(t, g.N())
		assert.Zero(t, g.Edges())
		assert.False(t, g.KeepZero)
	})
}

func TestGraph_Edges(t *testing.T) {
	t.Run("counts every edge in both directions", func(t *testing.T) {
		assert.Equal(t, 6, star().Edges())
	})

	t.Run("does not grow when an edge is only accumulated", func(t *testing.T) {
		g := star()
		g.Add(0, 1, chSim, 0.1)
		assert.Equal(t, 6, g.Edges())
	})
}

func TestGraph_Grow(t *testing.T) {
	t.Run("makes the node ids below n exist", func(t *testing.T) {
		g := New(8, handWeights())
		g.Grow(5)
		assert.Equal(t, 5, g.N())
		assert.Zero(t, g.Row(4).Len())
	})

	t.Run("never shrinks", func(t *testing.T) {
		g := New(8, handWeights())
		g.Grow(5)
		g.Grow(2)
		assert.Equal(t, 5, g.N())
	})
}

func TestGraph_SetWeights(t *testing.T) {
	t.Run("re-scores every edge at once", func(t *testing.T) {
		g := New(8, handWeights())
		g.Add(0, 1, chSim, 1)
		before := g.Weight(0, 1)
		g.SetWeights(Weights{Version: 1, Names: chNames, W: []float64{1, 1.2, 0.5, 0}})
		assert.InDelta(t, 2*float64(before), float64(g.Weight(0, 1)), 1e-6)
	})

	t.Run("touches no stored channel value", func(t *testing.T) {
		g := star()
		before := g.Channels(0, 3)
		g.SetWeights(Weights{Version: 1, Names: chNames, W: []float64{2, 2, 2, 2}})
		assert.Equal(t, before, g.Channels(0, 3))
	})

	t.Run("panics on a channel count mismatch", func(t *testing.T) {
		g := star()
		assert.PanicsWithValue(t, "affinity: channel count mismatch", func() {
			g.SetWeights(Weights{Names: []string{"a"}, W: []float64{1}})
		})
	})
}

func TestGraph_Snapshot(t *testing.T) {
	t.Run("stays stable while the writer continues", func(t *testing.T) {
		g := New(4, handWeights())
		for i := int32(0); i < 50; i++ {
			g.Add(i, i+1, chSeq, 1)
			g.Add(i, i+2, chSim, 0.5)
		}
		snap := g.Snapshot()
		var before [][]graph.Edge
		for u := int32(0); u < int32(snap.N()); u++ {
			before = append(before, snap.Neighbors(u))
		}
		for i := int32(0); i < 50; i++ { // more edges, evictions, decay, remove
			g.Add(i, i+3, chRef, 2)
			g.Add(i, i+1, chSeq, 1)
		}
		g.Decay(0.5, 0.1)
		g.Remove(10)
		g.SetWeights(Weights{Version: 9, Names: chNames, W: []float64{2, 2, 2, 2}})
		for u := int32(0); u < int32(snap.N()); u++ {
			require.Equalf(t, before[u], snap.Neighbors(u), "snapshot row %d changed", u)
		}
	})

	t.Run("keeps the weights it was taken with", func(t *testing.T) {
		g := star()
		snap := g.Snapshot()
		g.SetWeights(Weights{Version: 9, Names: chNames, W: []float64{2, 2, 2, 2}})
		assert.Zero(t, snap.Weights().Version)
	})
}

func TestGraph_Add(t *testing.T) {
	t.Run("adds the edge in both directions and grows the graph", func(t *testing.T) {
		g := New(8, handWeights())
		g.Add(2, 5, chSim, 1)
		assert.Equal(t, 6, g.N())
		assert.Equal(t, g.Weight(2, 5), g.Weight(5, 2))
		assert.Equal(t, 2, g.Edges())
	})

	t.Run("ignores a self loop", func(t *testing.T) {
		g := New(8, handWeights())
		g.Add(1, 1, chSim, 1)
		assert.Zero(t, g.Edges())
	})

	t.Run("accumulates onto the channel of an edge it holds", func(t *testing.T) {
		g := New(8, handWeights())
		g.Add(0, 1, chSim, 0.2)
		g.Add(0, 1, chSim, 0.3)
		assert.InDelta(t, 0.5, g.Channels(0, 1)[chSim], 1e-6)
	})

	t.Run("panics on a channel outside the set", func(t *testing.T) {
		g := New(8, handWeights())
		assert.PanicsWithValue(t, "affinity: channel out of range", func() { g.Add(0, 1, 99, 1) })
		assert.PanicsWithValue(t, "affinity: channel out of range", func() { g.Add(0, 1, -1, 1) })
	})

	t.Run("holds the same rows as the scalar graph, cap after cap", func(t *testing.T) {
		ops := ingest(1, 12228)
		for _, maxDeg := range []int{32, 8, 3} {
			g, d := buildPair(maxDeg, ops)
			setDiff, maxRel := compareToDyn(g, d)
			require.Zerof(t, setDiff, "MaxDeg %d: %d rows differ", maxDeg, setDiff)
			require.Equalf(t, d.Edges(), g.Edges(), "MaxDeg %d", maxDeg)
			// Both sum a handful of positive float32 terms in different
			// orders, so a few ulps are expected and more is a real divergence.
			require.LessOrEqualf(t, maxRel, 1e-6, "MaxDeg %d: weights differ by %.2e", maxDeg, maxRel)
		}
	})
}

func TestGraph_addDir(t *testing.T) {
	t.Run("a weaker edge does not displace one of a full row", func(t *testing.T) {
		g := New(2, handWeights())
		g.Add(0, 1, chSeq, 1)  // 1.0
		g.Add(0, 2, chSim, 1)  // 0.6
		g.Add(0, 3, chSim, .5) // 0.3: the row is full and this is weaker
		assert.Zero(t, g.Weight(0, 3))
		assert.NotZero(t, g.Weight(0, 2))
	})

	t.Run("a stronger edge evicts the weakest", func(t *testing.T) {
		g := New(2, handWeights())
		g.Add(0, 1, chSeq, 1)
		g.Add(0, 2, chSim, 1)
		g.Add(0, 3, chRef, 4) // 2.0
		assert.Zero(t, g.Weight(0, 2))
		assert.InDelta(t, 2.0, g.Weight(0, 3), 1e-6)
		assert.NotZero(t, g.Weight(2, 0), "the reverse entry of an evicted edge stays")
	})

	t.Run("a zero-weight channel records its value without scoring", func(t *testing.T) {
		g := New(2, handWeights())
		g.Add(0, 1, chSeq, 1)
		g.Add(0, 1, chUse, 5)
		assert.InDelta(t, 1.0, g.Weight(0, 1), 1e-6)
		assert.Equal(t, float32(5), g.Channels(0, 1)[chUse])
	})

	t.Run("a new edge that scores zero is ignored by default", func(t *testing.T) {
		g := New(2, handWeights())
		g.Add(5, 6, chUse, 1)
		assert.Zero(t, g.Edges())
		assert.Zero(t, g.Weight(5, 6))
	})

	t.Run("KeepZero stores it with its channel value", func(t *testing.T) {
		g := New(2, handWeights())
		g.KeepZero = true
		g.Add(5, 6, chUse, 1)
		assert.Equal(t, 2, g.Edges())
		assert.Zero(t, g.Weight(5, 6))
		assert.Equal(t, float32(1), g.Channels(5, 6)[chUse])
	})

	t.Run("clamps an accumulated channel value at zero", func(t *testing.T) {
		g := New(8, handWeights())
		g.Add(0, 1, chSim, 1)
		g.Add(0, 1, chSim, -10)
		assert.Zero(t, g.Channels(0, 1)[chSim])
	})

	t.Run("ignores a new edge of value zero or less", func(t *testing.T) {
		g := New(8, handWeights())
		g.Add(0, 1, chSim, 0)
		g.Add(0, 1, chSim, -1)
		assert.Zero(t, g.Edges())
	})
}

func TestGraph_Decay(t *testing.T) {
	t.Run("scales every channel value", func(t *testing.T) {
		g := star()
		g.Decay(0.5, 0)
		assert.InDelta(t, 0.45, g.Channels(0, 3)[chSim], 1e-6)
	})

	t.Run("drops the edges whose affinity falls below eps", func(t *testing.T) {
		g := star()
		g.Decay(0.5, 0.2)
		assert.Zero(t, g.Weight(0, 1), "0.6*0.1 is below the floor")
		assert.Zero(t, g.Weight(0, 2), "and so is 0.6*0.25")
		assert.NotZero(t, g.Weight(0, 3))
		assert.Equal(t, 2, g.Edges())
	})

	t.Run("a factor of zero empties the graph", func(t *testing.T) {
		g := star()
		g.Decay(0, 0.001)
		assert.Zero(t, g.Edges())
		for u := int32(0); u < int32(g.N()); u++ {
			assert.Zerof(t, g.Row(u).Len(), "node %d", u)
		}
	})

	t.Run("stays equal to the scalar graph", func(t *testing.T) {
		g, d := buildPair(32, ingest(1, 3000))
		d.Decay(0.9, 0.05)
		g.Decay(0.9, 0.05)
		setDiff, maxRel := compareToDyn(g, d)
		assert.Zero(t, setDiff)
		assert.Equal(t, d.Edges(), g.Edges())
		assert.LessOrEqual(t, maxRel, 1e-6)
	})
}

func TestGraph_Remove(t *testing.T) {
	t.Run("drops every edge of the node, in both directions", func(t *testing.T) {
		g := star()
		g.Remove(0)
		assert.Zero(t, g.Row(0).Len())
		assert.Zero(t, g.Weight(1, 0))
		assert.Zero(t, g.Edges())
	})

	t.Run("leaves the other edges alone", func(t *testing.T) {
		g := star()
		g.Add(1, 2, chSim, 0.4)
		g.Remove(0)
		assert.NotZero(t, g.Weight(1, 2))
	})

	t.Run("removing a node without edges changes nothing", func(t *testing.T) {
		g := star()
		g.Grow(10)
		before := g.Edges()
		g.Remove(9)
		assert.Equal(t, before, g.Edges())
	})

	t.Run("stays equal to the scalar graph", func(t *testing.T) {
		g, d := buildPair(32, ingest(1, 3000))
		for _, u := range []int32{5, 700, 2000} {
			d.Remove(u)
			g.Remove(u)
		}
		setDiff, maxRel := compareToDyn(g, d)
		assert.Zero(t, setDiff)
		assert.Equal(t, d.Edges(), g.Edges())
		assert.LessOrEqual(t, maxRel, 1e-6)
	})

	t.Run("drops an edge only the neighbour still has", func(t *testing.T) {
		g := star()
		g.edges -= len(g.rows[0].to)
		g.rows[0] = nil // as if the degree cap had evicted them
		g.Remove(0)
		assert.Zero(t, g.Weight(1, 0))
		assert.Zero(t, g.Edges())
	})
}
