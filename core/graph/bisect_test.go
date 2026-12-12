package graph

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newBisector is a bisector over g with the arrival order and one page of pn
// nodes, ready for split or rec.
func newBisector(g *Graph, pn, iters int) *bisector {
	ord := arrivalOrder(g.N())
	pos := make([]int32, g.N())
	for i, v := range ord {
		pos[v] = int32(i)
	}
	return &bisector{g: g, ord: ord, pos: pos, pn: pn, iters: iters, sem: make(chan struct{}, Workers)}
}

// cutOf counts the weight of the edges of g that cross the boundary at mid.
func cutOf(g *Graph, ord []int32, mid int) float32 {
	side := make([]bool, g.N())
	for i, v := range ord {
		side[v] = i >= mid
	}
	var cut float32
	for u := int32(0); u < int32(g.N()); u++ {
		to, w := g.Row(u)
		for i, v := range to {
			if side[u] != side[v] {
				cut += w[i]
			}
		}
	}
	return cut / 2
}

// swappedPair is the order of twoCliques(k) with one node of each clique on
// the wrong side of the boundary at k.
func swappedPair(k int) []int32 {
	ord := make([]int32, 0, 2*k)
	for v := 0; v < k-1; v++ {
		ord = append(ord, int32(v))
	}
	ord = append(ord, int32(k)) // one node of the second clique on the left
	ord = append(ord, int32(k-1))
	for v := k + 1; v < 2*k; v++ {
		ord = append(ord, int32(v))
	}
	return ord
}

// isPermutation reports whether ord holds every node of n exactly once.
func isPermutation(ord []int32, n int) bool {
	if len(ord) != n {
		return false
	}
	seen := make([]bool, n)
	for _, v := range ord {
		if v < 0 || int(v) >= n || seen[v] {
			return false
		}
		seen[v] = true
	}
	return true
}

func TestBisectOrder(t *testing.T) {
	t.Run("returns a permutation of the nodes", func(t *testing.T) {
		g := twoCliques(16)
		assert.True(t, isPermutation(BisectOrder(g, nil, 8, 4), g.N()))
	})

	t.Run("cuts fewer edges than the order it started from", func(t *testing.T) {
		// One node of each clique sits on the wrong side: swapping that pair is
		// the move with the highest gain, so one pass has to find it.
		const k = 8
		g := twoCliques(k)
		start := swappedPair(k)
		before := cutOf(g, start, k)
		after := cutOf(g, BisectOrder(g, start, k, 8), k)
		assert.Less(t, after, before)
	})

	t.Run("starts from the arrival order when it is given none", func(t *testing.T) {
		g := NewBuilder(4).Build() // no edges: nothing to improve
		assert.Equal(t, []int32{0, 1, 2, 3}, BisectOrder(g, nil, 4, 2))
	})

	t.Run("a graph that fits one page is left as it is", func(t *testing.T) {
		g := twoCliques(4)
		start := arrivalOrder(g.N())
		assert.Equal(t, start, BisectOrder(g, start, g.N(), 4))
	})
}

func TestBisector_rec(t *testing.T) {
	t.Run("leaves a range that fits one page", func(t *testing.T) {
		b := newBisector(twoCliques(4), 8, 4)
		before := append([]int32(nil), b.ord...)
		var wg sync.WaitGroup
		b.rec(0, 8, &wg, 0)
		wg.Wait()
		assert.Equal(t, before, b.ord)
	})

	t.Run("keeps the order a permutation while it recurses", func(t *testing.T) {
		g := twoCliques(16)
		b := newBisector(g, 4, 4)
		var wg sync.WaitGroup
		b.rec(0, g.N(), &wg, 0)
		wg.Wait()
		assert.True(t, isPermutation(b.ord, g.N()))
	})

	t.Run("keeps ord and pos in step", func(t *testing.T) {
		g := twoCliques(16)
		b := newBisector(g, 4, 4)
		var wg sync.WaitGroup
		b.rec(0, g.N(), &wg, 0)
		wg.Wait()
		for i, v := range b.ord {
			require.Equalf(t, int32(i), b.pos[v], "node %d", v)
		}
	})
}

func TestBisector_split(t *testing.T) {
	t.Run("swaps the pair that sits on the wrong side", func(t *testing.T) {
		const k = 8
		g := twoCliques(k)
		b := newBisector(g, k, 8)
		copy(b.ord, swappedPair(k))
		for i, v := range b.ord {
			b.pos[v] = int32(i)
		}
		before := cutOf(g, b.ord, k)
		b.split(0, k, 2*k)
		assert.Less(t, cutOf(g, b.ord, k), before)
		assert.True(t, isPermutation(b.ord, g.N()))
	})

	t.Run("leaves an order it cannot improve", func(t *testing.T) {
		g := twoCliques(8)
		b := newBisector(g, 8, 8)
		before := append([]int32(nil), b.ord...)
		b.split(0, 8, 16)
		assert.Equal(t, before, b.ord, "the cliques are already on their own sides")
	})
}

func TestGainOf(t *testing.T) {
	t.Run("is what the gain function says", func(t *testing.T) {
		b := newBisector(twoCliques(4), 4, 1)
		gain := func(v int32, left bool) int32 {
			if left {
				return int32(v)
			}
			return -int32(v)
		}
		assert.Equal(t, int32(3), gainOf(b, 3, true, gain))
		assert.Equal(t, int32(-3), gainOf(b, 3, false, gain))
	})
}

func TestBucket(t *testing.T) {
	b := newBisector(twoCliques(4), 4, 1)

	t.Run("orders the nodes by descending gain", func(t *testing.T) {
		got := bucket(b, 0, 4, true, func(v int32, left bool) int32 { return int32(v) })
		assert.Equal(t, []int32{3, 2, 1, 0}, got)
	})

	t.Run("returns one entry per node of the range", func(t *testing.T) {
		got := bucket(b, 1, 4, true, func(v int32, left bool) int32 { return 0 })
		assert.Len(t, got, 3)
		assert.ElementsMatch(t, []int32{1, 2, 3}, got)
	})

	t.Run("clamped gains keep their order", func(t *testing.T) {
		got := bucket(b, 0, 4, true, func(v int32, left bool) int32 {
			if v < 2 {
				return -255
			}
			return 255
		})
		assert.ElementsMatch(t, []int32{2, 3}, got[:2])
		assert.ElementsMatch(t, []int32{0, 1}, got[2:])
	})

	t.Run("an empty range gives no nodes", func(t *testing.T) {
		assert.Empty(t, bucket(b, 2, 2, true, func(v int32, left bool) int32 { return 0 }))
	})
}
