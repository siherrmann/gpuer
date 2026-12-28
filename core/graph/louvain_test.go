package graph

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// twoCliques is two cliques of size k joined by one weak edge: the community
// structure a community finder has to recover.
func twoCliques(k int) *Graph {
	b := NewBuilder(2 * k)
	for i := 0; i < k; i++ {
		for j := i + 1; j < k; j++ {
			b.Add(int32(i), int32(j), 1)
			b.Add(int32(k+i), int32(k+j), 1)
		}
	}
	b.Add(0, int32(k), 0.01)
	return b.Build()
}

func TestLouvain(t *testing.T) {
	t.Run("finds the two cliques", func(t *testing.T) {
		const k = 8
		levels := Louvain(twoCliques(k), 1, 1)
		require.NotEmpty(t, levels)
		lab := levels[0] // the finest level, where the cliques are still apart
		require.Len(t, lab, 2*k)
		for i := 1; i < k; i++ {
			assert.Equalf(t, lab[0], lab[i], "node %d left its clique", i)
			assert.Equalf(t, lab[k], lab[k+i], "node %d left its clique", k+i)
		}
		assert.NotEqual(t, lab[0], lab[k], "the two cliques must not merge")
	})

	t.Run("labels are dense on every level", func(t *testing.T) {
		for _, lab := range Louvain(twoCliques(6), 1, 2) {
			seen := map[int32]bool{}
			max := int32(-1)
			for _, c := range lab {
				seen[c] = true
				if c > max {
					max = c
				}
			}
			assert.Equal(t, len(seen), int(max)+1, "the labels of a level must be 0..n-1")
		}
	})

	t.Run("the levels nest: one label of a level has one label above it", func(t *testing.T) {
		levels := Louvain(twoCliques(8), 1, 3)
		for l := 0; l+1 < len(levels); l++ {
			up := map[int32]int32{}
			for v := range levels[l] {
				c, parent := levels[l][v], levels[l+1][v]
				if have, ok := up[c]; ok {
					require.Equalf(t, have, parent, "level %d community %d is split above", l, c)
					continue
				}
				up[c] = parent
			}
		}
	})

	t.Run("a graph without edges has no level with a move", func(t *testing.T) {
		levels := Louvain(NewBuilder(5).Build(), 1, 1)
		for _, lab := range levels {
			assert.Len(t, lab, 5)
		}
	})
}

func TestLocalMove(t *testing.T) {
	t.Run("moves the nodes of a clique together", func(t *testing.T) {
		comm, moved := localMove(twoCliques(6), make([]float64, 12), 1, rand.New(rand.NewSource(1)))
		require.True(t, moved)
		for i := 1; i < 6; i++ {
			assert.Equalf(t, comm[0], comm[i], "node %d", i)
		}
	})

	t.Run("reports no move for a graph without edges", func(t *testing.T) {
		comm, moved := localMove(NewBuilder(4).Build(), make([]float64, 4), 1, rand.New(rand.NewSource(1)))
		assert.False(t, moved)
		assert.Equal(t, []int32{0, 1, 2, 3}, comm, "every node stays its own community")
	})

	t.Run("a high resolution keeps the communities small", func(t *testing.T) {
		g := twoCliques(8)
		coarse, _ := localMove(g, make([]float64, g.N()), 0.5, rand.New(rand.NewSource(1)))
		fine, _ := localMove(g, make([]float64, g.N()), 20, rand.New(rand.NewSource(1)))
		count := func(c []int32) int {
			seen := map[int32]bool{}
			for _, x := range c {
				seen[x] = true
			}
			return len(seen)
		}
		assert.GreaterOrEqual(t, count(fine), count(coarse))
	})

	t.Run("the weight inside the nodes keeps two heavy ones apart", func(t *testing.T) {
		b := NewBuilder(2)
		b.Add(0, 1, 1)
		g := b.Build()
		joined, _ := localMove(g, make([]float64, 2), 1, rand.New(rand.NewSource(1)))
		assert.Equal(t, joined[0], joined[1])
		apart, moved := localMove(g, []float64{100, 100}, 1, rand.New(rand.NewSource(1)))
		assert.False(t, moved)
		assert.NotEqual(t, apart[0], apart[1])
	})
}

func TestAggregate(t *testing.T) {
	t.Run("builds one node per community and keeps the edges between them", func(t *testing.T) {
		g := twoCliques(4)
		comm := make([]int32, g.N())
		for i := range comm {
			if i >= 4 {
				comm[i] = 1
			}
		}
		a, inside := aggregate(g, make([]float64, g.N()), comm, 2)
		assert.Equal(t, 2, a.N())
		assert.InDelta(t, 0.01, a.W[0], 1e-6, "only the weak edge crosses")
		assert.Equal(t, inside[0], inside[1], "the cliques weigh the same")
		assert.Positive(t, inside[0])
	})

	t.Run("the edges inside a community become its loop, both directions", func(t *testing.T) {
		g := twoCliques(4)
		comm := make([]int32, g.N())
		a, inside := aggregate(g, make([]float64, g.N()), comm, 1)
		assert.Equal(t, 1, a.N())
		assert.Zero(t, a.NNZ())
		var sum float64
		for _, w := range g.W {
			sum += float64(w)
		}
		assert.InDelta(t, sum, inside[0], 1e-6)
	})
}

func TestDendrogramOrder(t *testing.T) {
	t.Run("makes every community a contiguous run", func(t *testing.T) {
		levels := [][]int32{{0, 1, 0, 1}}
		got := DendrogramOrder(levels, 4)
		require.Len(t, got, 4)
		assert.Equal(t, []int32{0, 2, 1, 3}, got)
	})

	t.Run("sorts by the coarsest level first", func(t *testing.T) {
		// Fine labels split the two coarse communities {0,1} and {2,3}.
		levels := [][]int32{{1, 0, 1, 0}, {0, 0, 1, 1}}
		got := DendrogramOrder(levels, 4)
		assert.Equal(t, []int32{1, 0, 3, 2}, got)
	})

	t.Run("breaks ties by node id", func(t *testing.T) {
		levels := [][]int32{{0, 0, 0}}
		assert.Equal(t, []int32{0, 1, 2}, DendrogramOrder(levels, 3))
	})

	t.Run("without levels it is the arrival order", func(t *testing.T) {
		assert.Equal(t, []int32{0, 1, 2}, DendrogramOrder(nil, 3))
	})

	t.Run("is a permutation of the nodes", func(t *testing.T) {
		levels := Louvain(twoCliques(8), 1, 7)
		got := DendrogramOrder(levels, 16)
		seen := make([]bool, 16)
		for _, v := range got {
			require.Falsef(t, seen[v], "node %d appears twice", v)
			seen[v] = true
		}
	})
}
