package graph

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// dynPath is a weighted path 0-1-2-3 with room for four neighbours per node.
func dynPath() *Dyn {
	g := NewDyn(4)
	g.Add(0, 1, 1)
	g.Add(1, 2, 2)
	g.Add(2, 3, 3)
	return g
}

func TestNewDyn(t *testing.T) {
	t.Run("starts empty with the degree cap it was given", func(t *testing.T) {
		g := NewDyn(8)
		require.NotNil(t, g)
		assert.Equal(t, 8, g.MaxDeg)
		assert.Zero(t, g.N())
		assert.Zero(t, g.Edges())
	})
}

func TestDyn_Grow(t *testing.T) {
	t.Run("makes the node ids below n exist", func(t *testing.T) {
		g := NewDyn(4)
		g.Grow(3)
		assert.Equal(t, 3, g.N())
		assert.Empty(t, g.Neighbors(2))
	})

	t.Run("never shrinks", func(t *testing.T) {
		g := NewDyn(4)
		g.Grow(5)
		g.Grow(2)
		assert.Equal(t, 5, g.N())
	})
}

func TestDyn_N(t *testing.T) {
	t.Run("is the highest node the graph has seen plus one", func(t *testing.T) {
		assert.Equal(t, 4, dynPath().N())
	})

	t.Run("is zero for an untouched graph", func(t *testing.T) {
		assert.Zero(t, NewDyn(4).N())
	})
}

func TestDyn_Edges(t *testing.T) {
	t.Run("counts every edge in both directions", func(t *testing.T) {
		assert.Equal(t, 6, dynPath().Edges())
	})

	t.Run("does not grow when an edge is only accumulated", func(t *testing.T) {
		g := dynPath()
		g.Add(0, 1, 5)
		assert.Equal(t, 6, g.Edges())
	})
}

func TestDyn_Neighbors(t *testing.T) {
	t.Run("is the adjacency of the node", func(t *testing.T) {
		assert.Equal(t, []Edge{{To: 0, W: 1}, {To: 2, W: 2}}, dynPath().Neighbors(1))
	})

	t.Run("is empty for a node without edges", func(t *testing.T) {
		g := NewDyn(4)
		g.Grow(2)
		assert.Empty(t, g.Neighbors(1))
	})
}

func TestDyn_Weight(t *testing.T) {
	g := dynPath()

	t.Run("is the weight of an edge the graph has", func(t *testing.T) {
		assert.Equal(t, float32(2), g.Weight(1, 2))
		assert.Equal(t, float32(2), g.Weight(2, 1), "the graph is symmetric")
	})

	t.Run("is zero for an edge it does not have", func(t *testing.T) {
		assert.Zero(t, g.Weight(0, 3))
	})
}

func TestDyn_addDir(t *testing.T) {
	t.Run("accumulates onto an edge that is there", func(t *testing.T) {
		g := dynPath()
		g.addDir(0, 1, 4)
		assert.Equal(t, float32(5), g.Weight(0, 1))
	})

	t.Run("clamps an accumulated weight at zero", func(t *testing.T) {
		g := dynPath()
		g.addDir(0, 1, -10)
		assert.Zero(t, g.Weight(0, 1))
	})

	t.Run("ignores a new edge of weight zero or less", func(t *testing.T) {
		g := NewDyn(4)
		g.Grow(2)
		g.addDir(0, 1, 0)
		g.addDir(0, 1, -1)
		assert.Empty(t, g.Neighbors(0))
	})

	t.Run("evicts the weakest edge once the cap is reached", func(t *testing.T) {
		g := NewDyn(2)
		g.Grow(4)
		g.addDir(0, 1, 1)
		g.addDir(0, 2, 5)
		g.addDir(0, 3, 3)
		assert.Zero(t, g.Weight(0, 1), "the weakest edge went")
		assert.Equal(t, float32(3), g.Weight(0, 3))
		assert.Len(t, g.Neighbors(0), 2)
	})

	t.Run("keeps the cap when the new edge is not stronger than the weakest", func(t *testing.T) {
		g := NewDyn(2)
		g.Grow(4)
		g.addDir(0, 1, 5)
		g.addDir(0, 2, 5)
		g.addDir(0, 3, 1)
		assert.Zero(t, g.Weight(0, 3))
		assert.Len(t, g.Neighbors(0), 2)
	})
}

func TestDyn_Add(t *testing.T) {
	t.Run("adds the edge in both directions and grows the graph", func(t *testing.T) {
		g := NewDyn(4)
		g.Add(2, 5, 1.5)
		assert.Equal(t, 6, g.N())
		assert.Equal(t, float32(1.5), g.Weight(2, 5))
		assert.Equal(t, float32(1.5), g.Weight(5, 2))
		assert.Equal(t, 2, g.Edges())
	})

	t.Run("ignores a self loop", func(t *testing.T) {
		g := NewDyn(4)
		g.Add(1, 1, 5)
		assert.Zero(t, g.Edges())
	})

	t.Run("accumulates a repeated edge", func(t *testing.T) {
		g := dynPath()
		g.Add(0, 1, 2)
		assert.Equal(t, float32(3), g.Weight(0, 1))
		assert.Equal(t, float32(3), g.Weight(1, 0))
	})
}

func TestMax32(t *testing.T) {
	t.Run("is the larger of the two", func(t *testing.T) {
		assert.Equal(t, int32(5), max32(3, 5))
		assert.Equal(t, int32(5), max32(5, 3))
	})

	t.Run("is either of two equal values", func(t *testing.T) {
		assert.Equal(t, int32(4), max32(4, 4))
	})

	t.Run("handles negatives", func(t *testing.T) {
		assert.Equal(t, int32(-1), max32(-3, -1))
	})
}

func TestDyn_Decay(t *testing.T) {
	t.Run("scales every weight", func(t *testing.T) {
		g := dynPath()
		g.Decay(0.5, 0)
		assert.Equal(t, float32(0.5), g.Weight(0, 1))
		assert.Equal(t, float32(1), g.Weight(1, 2))
	})

	t.Run("drops the edges that fall below eps and counts them out", func(t *testing.T) {
		g := dynPath()
		g.Decay(0.5, 1.0)
		assert.Zero(t, g.Weight(0, 1), "0.5 is below the floor")
		assert.Equal(t, float32(1), g.Weight(1, 2))
		assert.Equal(t, 4, g.Edges())
	})

	t.Run("a factor of zero empties the graph", func(t *testing.T) {
		g := dynPath()
		g.Decay(0, 0.001)
		assert.Zero(t, g.Edges())
		for u := int32(0); u < int32(g.N()); u++ {
			assert.Emptyf(t, g.Neighbors(u), "node %d", u)
		}
	})
}

func TestDyn_Remove(t *testing.T) {
	t.Run("drops every edge of the node, in both directions", func(t *testing.T) {
		g := dynPath()
		g.Remove(1)
		assert.Empty(t, g.Neighbors(1))
		assert.Zero(t, g.Weight(0, 1))
		assert.Zero(t, g.Weight(2, 1))
		assert.Equal(t, float32(3), g.Weight(2, 3), "the other edges stay")
		assert.Equal(t, 2, g.Edges())
	})

	t.Run("removing a node without edges changes nothing", func(t *testing.T) {
		g := dynPath()
		before := g.Edges()
		g.Grow(5)
		g.Remove(4)
		assert.Equal(t, before, g.Edges())
	})

	t.Run("removing twice is harmless", func(t *testing.T) {
		g := dynPath()
		g.Remove(1)
		after := g.Edges()
		g.Remove(1)
		assert.Equal(t, after, g.Edges())
	})

	t.Run("drops an edge only the neighbour still has", func(t *testing.T) {
		g := dynPath()
		g.edges -= len(g.adj[1])
		g.adj[1] = nil // as if the degree cap had evicted them
		g.Remove(1)
		assert.Zero(t, g.Weight(0, 1))
		assert.Zero(t, g.Weight(2, 1))
		assert.Equal(t, 2, g.Edges())
	})
}

func TestDyn_CSR(t *testing.T) {
	t.Run("exports one row per node, ordered by descending weight", func(t *testing.T) {
		g := NewDyn(4)
		g.Add(0, 1, 1)
		g.Add(0, 2, 5)
		g.Add(0, 3, 3)
		c := g.CSR()
		require.Len(t, c.Off, g.N()+1)
		row := c.To[c.Off[0]:c.Off[1]]
		assert.Equal(t, []int32{2, 3, 1}, row)
		assert.Equal(t, []float32{5, 3, 1}, c.W[c.Off[0]:c.Off[1]])
	})

	t.Run("the offsets end at the entry count", func(t *testing.T) {
		c := dynPath().CSR()
		assert.Equal(t, int32(len(c.To)), c.Off[len(c.Off)-1])
		assert.Len(t, c.W, len(c.To))
	})

	t.Run("does not change the graph it exports", func(t *testing.T) {
		g := dynPath()
		before := g.Neighbors(1)
		g.CSR()
		assert.Equal(t, before, g.Neighbors(1))
	})

	t.Run("an empty graph exports one offset", func(t *testing.T) {
		c := NewDyn(4).CSR()
		assert.Equal(t, []int32{0}, c.Off)
		assert.Empty(t, c.To)
	})
}

func TestDyn_PageRank(t *testing.T) {
	t.Run("is a distribution over the nodes", func(t *testing.T) {
		pr := dynPath().PageRank(30, 0.85)
		require.Len(t, pr, 4)
		var sum float64
		for _, v := range pr {
			assert.Positive(t, v)
			sum += v
		}
		assert.InDelta(t, 1.0, sum, 1e-9)
	})

	t.Run("ranks the better connected node of a star highest", func(t *testing.T) {
		g := NewDyn(8)
		for v := int32(1); v <= 5; v++ {
			g.Add(0, v, 1)
		}
		pr := g.PageRank(50, 0.85)
		for v := 1; v <= 5; v++ {
			assert.Greaterf(t, pr[0], pr[v], "the hub must outrank leaf %d", v)
		}
	})

	t.Run("is uniform without iterations", func(t *testing.T) {
		pr := dynPath().PageRank(0, 0.85)
		for _, v := range pr {
			assert.InDelta(t, 0.25, v, 1e-12)
		}
	})

	t.Run("is empty for a graph without nodes", func(t *testing.T) {
		assert.Empty(t, NewDyn(4).PageRank(10, 0.85))
	})
}

func TestDyn_Spread(t *testing.T) {
	g := dynPath()

	t.Run("keeps the seed activation and reaches the neighbours", func(t *testing.T) {
		got := g.Spread(map[int32]float32{0: 1}, 2, 0.5, 10)
		// The graph is undirected, so some activation comes back to the seed:
		// its total is the seed plus whatever returned.
		assert.GreaterOrEqual(t, got[0], float32(1))
		assert.Positive(t, got[1])
		assert.Positive(t, got[2], "two steps reach the second ring")
	})

	t.Run("no steps gives the seeds back", func(t *testing.T) {
		assert.Equal(t, map[int32]float32{0: 1}, g.Spread(map[int32]float32{0: 1}, 0, 0.5, 10))
	})

	t.Run("keeps at most the requested number of nodes per round", func(t *testing.T) {
		star := NewDyn(8)
		for v := int32(1); v <= 6; v++ {
			star.Add(0, v, float32(v))
		}
		got := star.Spread(map[int32]float32{0: 1}, 1, 1, 2)
		assert.Len(t, got, 3, "the seed plus the two strongest neighbours")
	})

	t.Run("a seed without edges spreads nothing", func(t *testing.T) {
		lone := NewDyn(4)
		lone.Grow(2)
		assert.Equal(t, map[int32]float32{1: 1}, lone.Spread(map[int32]float32{1: 1}, 3, 0.5, 10))
	})
}
