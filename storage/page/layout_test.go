package page

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

func TestPackOrder(t *testing.T) {
	t.Run("without sizes pageBytes is the node count per page", func(t *testing.T) {
		l := PackOrder(ArrivalOrder(10), nil, 4)
		assert.Equal(t, 3, l.NPages)
		assert.Equal(t, []int32{0, 0, 0, 0, 1, 1, 1, 1, 2, 2}, l.Page)
	})

	t.Run("fills pages in the given order", func(t *testing.T) {
		l := PackOrder([]int32{2, 0, 1, 3}, nil, 2)
		assert.Equal(t, []int32{0, 1, 0, 1}, l.Page, "2 and 0 share the first page")
	})

	t.Run("cuts a page when the next record does not fit", func(t *testing.T) {
		l := PackOrder(ArrivalOrder(3), []uint32{60, 50, 10}, 100)
		assert.Equal(t, []int32{0, 1, 1}, l.Page)
		assert.Equal(t, 2, l.NPages)
	})

	t.Run("a record larger than a page gets a page of its own", func(t *testing.T) {
		l := PackOrder(ArrivalOrder(3), []uint32{10, 500, 10}, 100)
		assert.Equal(t, []int32{0, 1, 2}, l.Page)
	})

	t.Run("an empty order is an empty layout", func(t *testing.T) {
		l := PackOrder(nil, nil, 64)
		assert.Zero(t, l.NPages)
		assert.Empty(t, l.Page)
	})

	t.Run("every node of a shuffled order keeps a page", func(t *testing.T) {
		l := PackOrder(RandomOrder(1000, 1), nil, 64)
		require.Equal(t, 16, l.NPages)
		assert.True(t, isPerm(l.Order()))
	})
}

func TestLayout_Order(t *testing.T) {
	t.Run("sorts nodes by page, then by id", func(t *testing.T) {
		l := PackOrder([]int32{3, 1, 2, 0}, nil, 2)
		assert.Equal(t, []int32{1, 3, 0, 2}, l.Order())
	})

	t.Run("is a permutation of the nodes", func(t *testing.T) {
		assert.True(t, isPerm(PackOrder(RandomOrder(500, 7), nil, 33).Order()))
	})

	t.Run("an empty layout has an empty order", func(t *testing.T) {
		assert.Empty(t, PackOrder(nil, nil, 4).Order())
	})
}

func TestArrivalOrder(t *testing.T) {
	t.Run("is the identity", func(t *testing.T) {
		assert.Equal(t, []int32{0, 1, 2, 3}, ArrivalOrder(4))
	})

	t.Run("of nothing is empty", func(t *testing.T) {
		assert.Empty(t, ArrivalOrder(0))
	})
}

func TestRandomOrder(t *testing.T) {
	t.Run("is a permutation", func(t *testing.T) {
		assert.True(t, isPerm(RandomOrder(1000, 1)))
	})

	t.Run("the same seed gives the same order", func(t *testing.T) {
		assert.Equal(t, RandomOrder(100, 3), RandomOrder(100, 3))
	})

	t.Run("another seed gives another order", func(t *testing.T) {
		assert.NotEqual(t, RandomOrder(100, 3), RandomOrder(100, 4))
	})

	t.Run("it does shuffle", func(t *testing.T) {
		assert.NotEqual(t, ArrivalOrder(1000), RandomOrder(1000, 1))
	})
}

func TestEdgeCut(t *testing.T) {
	g := clique2()

	t.Run("is nothing when every edge stays on its page", func(t *testing.T) {
		assert.Zero(t, EdgeCut(g, Layout{Page: make([]int32, 12), NPages: 1}))
	})

	t.Run("is everything when no edge stays on its page", func(t *testing.T) {
		// Both endpoints of every edge of a clique land on different pages when
		// each node has its own.
		l := PackOrder(ArrivalOrder(12), nil, 1)
		assert.Equal(t, 1.0, EdgeCut(g, l))
	})

	t.Run("the planted split cuts only the bridge", func(t *testing.T) {
		l := PackOrder(ArrivalOrder(12), nil, 6)
		assert.InDelta(t, 0.02/(4*15+0.02), EdgeCut(g, l), 1e-6)
	})

	t.Run("a graph without edges is not cut", func(t *testing.T) {
		assert.Zero(t, EdgeCut(graph.NewBuilder(4).Build(), PackOrder(ArrivalOrder(4), nil, 2)))
	})

	t.Run("a graph-affine layout beats random", func(t *testing.T) {
		s := synthN(20000)
		g := s.G
		require.Equal(t, 20000, g.N())
		require.NotZero(t, g.NNZ())
		const ppn = 32
		cut := func(o []int32) float64 {
			require.True(t, isPerm(o))
			return EdgeCut(g, PackOrder(o, nil, ppn))
		}
		rnd := cut(RandomOrder(g.N(), 1))
		lou := cut(graph.DendrogramOrder(graph.Louvain(g, 1, 1), g.N()))
		bis := cut(graph.BisectOrder(g, nil, ppn, 6))
		hil := cut(CurveOrder(PCA3(s.Coords, s.Dim), true))
		str := EdgeCut(g, StreamPlace(g, ArrivalOrder(g.N()), nil, StreamOpts{PageBytes: ppn, Fill: 1, Passes: 2, Gamma: 1}))
		for name, c := range map[string]float64{"louvain": lou, "bisect": bis, "stream": str} {
			assert.LessOrEqualf(t, c, rnd*0.8, "%s cut %.3f is not clearly below random %.3f", name, c, rnd)
		}
		assert.LessOrEqual(t, hil, rnd, "hilbert over the latent coordinates must not be worse than random")
	})
}

func TestPageLinkCover(t *testing.T) {
	g := clique2()

	t.Run("one page holds every edge inside it", func(t *testing.T) {
		in, top := PageLinkCover(g, Layout{Page: make([]int32, 12), NPages: 1}, 2)
		assert.Equal(t, 1.0, in)
		assert.Equal(t, 1.0, top)
	})

	t.Run("the planted split keeps all but the bridge inside", func(t *testing.T) {
		in, top := PageLinkCover(g, PackOrder(ArrivalOrder(12), nil, 6), 1)
		assert.InDelta(t, 1-0.02/(4*15+0.02), in, 1e-6)
		assert.InDelta(t, 1.0, top, 1e-6, "the one neighbour page covers the bridge")
	})

	t.Run("more neighbour pages never cover less", func(t *testing.T) {
		l := PackOrder(RandomOrder(12, 2), nil, 3)
		_, c1 := PageLinkCover(g, l, 1)
		_, c2 := PageLinkCover(g, l, 2)
		_, c3 := PageLinkCover(g, l, 3)
		assert.LessOrEqual(t, c1, c2)
		assert.LessOrEqual(t, c2, c3)
		// The shares are summed from float32 edge weights, so a full cover can
		// land a few ulps past 1.
		assert.LessOrEqual(t, c3, 1.0+1e-6)
	})

	t.Run("without neighbour pages the cover is what stays inside", func(t *testing.T) {
		l := PackOrder(RandomOrder(12, 2), nil, 3)
		in, top := PageLinkCover(g, l, 0)
		assert.Equal(t, in, top)
	})

	t.Run("a graph without edges covers nothing", func(t *testing.T) {
		in, top := PageLinkCover(graph.NewBuilder(4).Build(), PackOrder(ArrivalOrder(4), nil, 2), 2)
		assert.Zero(t, in)
		assert.Zero(t, top)
	})

	t.Run("a graph-affine layout concentrates the links", func(t *testing.T) {
		s := synthN(5000)
		const ppn = 32
		rndIn, rndTop := PageLinkCover(s.G, PackOrder(RandomOrder(s.G.N(), 1), nil, ppn), 8)
		louIn, louTop := PageLinkCover(s.G, PackOrder(graph.DendrogramOrder(graph.Louvain(s.G, 1, 1), s.G.N()), nil, ppn), 8)
		assert.Greater(t, louIn, rndIn)
		assert.Greater(t, louTop, rndTop)
	})
}
