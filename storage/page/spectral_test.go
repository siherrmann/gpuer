package page

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

// path10 is a path graph of 10 nodes: its Fiedler vector orders the nodes along
// the path, which is what SpectralOrder must reproduce up to the sign.
func path10() *graph.Graph {
	b := graph.NewBuilder(10)
	for i := int32(0); i < 9; i++ {
		b.Add(i, i+1, 1)
	}
	return b.Build()
}

func TestSpectralEmbed(t *testing.T) {
	g := clique2()

	t.Run("is k coordinates per node", func(t *testing.T) {
		assert.Len(t, SpectralEmbed(g, 3, 20, 1), g.N()*3)
	})

	t.Run("separates the planted communities on the first coordinate", func(t *testing.T) {
		e := SpectralEmbed(g, 1, 60, 1)
		for i := 1; i < 6; i++ {
			require.Equal(t, e[0] > 0, e[i] > 0, "the first clique has one sign")
		}
		for i := 6; i < 12; i++ {
			require.NotEqual(t, e[0] > 0, e[i] > 0, "the second clique has the other")
		}
	})

	t.Run("is smooth: joined nodes get close coordinates", func(t *testing.T) {
		e := SpectralEmbed(path10(), 1, 200, 1)
		var joined, apart float64
		for i := 0; i < 9; i++ {
			joined += math.Abs(float64(e[i] - e[i+1]))
		}
		for i := 0; i < 5; i++ {
			apart += math.Abs(float64(e[i] - e[i+5]))
		}
		assert.Less(t, joined/9, apart/5)
	})

	t.Run("the same seed gives the same embedding", func(t *testing.T) {
		assert.Equal(t, SpectralEmbed(g, 2, 20, 7), SpectralEmbed(g, 2, 20, 7))
	})

	t.Run("a node without edges is no division by zero", func(t *testing.T) {
		b := graph.NewBuilder(5)
		b.Add(0, 1, 1)
		e := SpectralEmbed(b.Build(), 1, 20, 1)
		require.Len(t, e, 5)
		for i, x := range e {
			require.Falsef(t, math.IsNaN(float64(x)), "node %d", i)
		}
	})

	t.Run("no iteration still returns an orthonormalised start", func(t *testing.T) {
		e := SpectralEmbed(g, 2, 0, 1)
		require.Len(t, e, g.N()*2)
		for i, x := range e {
			require.Falsef(t, math.IsNaN(float64(x)), "coordinate %d", i)
		}
	})
}

func TestSpectralOrder(t *testing.T) {
	t.Run("is a permutation", func(t *testing.T) {
		g := synthN(2000).G
		assert.True(t, isPerm(SpectralOrder(g, 1, 20)))
		assert.True(t, isPerm(SpectralOrder(g, 3, 20)))
	})

	t.Run("dim 1 walks a path from one end to the other", func(t *testing.T) {
		o := SpectralOrder(path10(), 1, 300)
		rank := make([]int, 10)
		for i, v := range o {
			rank[v] = i
		}
		asc := rank[0] < rank[9]
		for i := 0; i < 9; i++ {
			require.Equalf(t, asc, rank[i] < rank[i+1], "step %d of the path", i)
		}
	})

	t.Run("dim 3 keeps the planted communities together", func(t *testing.T) {
		s := synthN(2000)
		cut := func(o []int32) float64 { return EdgeCut(s.G, PackOrder(o, nil, 32)) }
		assert.Less(t, cut(SpectralOrder(s.G, 3, 30)), cut(RandomOrder(s.G.N(), 1)))
	})

	t.Run("is deterministic", func(t *testing.T) {
		g := clique2()
		assert.Equal(t, SpectralOrder(g, 3, 20), SpectralOrder(g, 3, 20))
	})
}
