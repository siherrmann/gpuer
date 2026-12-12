package graph

import (
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// triangle is the CSR graph of a weighted triangle over three nodes plus one
// isolated node.
func triangle() *Graph {
	b := NewBuilder(4)
	b.Add(0, 1, 1)
	b.Add(1, 2, 2)
	b.Add(0, 2, 3)
	return b.Build()
}

func TestGraph_N(t *testing.T) {
	t.Run("is the node count the builder was made for", func(t *testing.T) {
		assert.Equal(t, 4, triangle().N())
	})

	t.Run("counts a node without edges", func(t *testing.T) {
		assert.Equal(t, 5, NewBuilder(5).Build().N())
	})
}

func TestGraph_NNZ(t *testing.T) {
	t.Run("counts every edge in both directions", func(t *testing.T) {
		assert.Equal(t, int64(6), triangle().NNZ())
	})

	t.Run("is zero for a graph without edges", func(t *testing.T) {
		assert.Zero(t, NewBuilder(3).Build().NNZ())
	})
}

func TestGraph_Row(t *testing.T) {
	g := triangle()

	t.Run("is the neighbours and their weights, sorted by id", func(t *testing.T) {
		to, w := g.Row(0)
		assert.Equal(t, []int32{1, 2}, to)
		assert.Equal(t, []float32{1, 3}, w)
	})

	t.Run("is empty for a node without edges", func(t *testing.T) {
		to, w := g.Row(3)
		assert.Empty(t, to)
		assert.Empty(t, w)
	})

	t.Run("the two slices have the same length", func(t *testing.T) {
		for u := int32(0); u < int32(g.N()); u++ {
			to, w := g.Row(u)
			require.Lenf(t, w, len(to), "node %d", u)
		}
	})
}

func TestGraph_Deg(t *testing.T) {
	g := triangle()

	t.Run("is the neighbour count", func(t *testing.T) {
		assert.Equal(t, 2, g.Deg(0))
		assert.Equal(t, 2, g.Deg(1))
		assert.Equal(t, 2, g.Deg(2))
	})

	t.Run("is zero for a node without edges", func(t *testing.T) {
		assert.Zero(t, g.Deg(3))
	})

	t.Run("sums to the adjacency entries", func(t *testing.T) {
		var sum int64
		for u := int32(0); u < int32(g.N()); u++ {
			sum += int64(g.Deg(u))
		}
		assert.Equal(t, g.NNZ(), sum)
	})
}

func TestNewBuilder(t *testing.T) {
	t.Run("starts with no edges", func(t *testing.T) {
		b := NewBuilder(3)
		require.NotNil(t, b)
		assert.Empty(t, b.src)
		assert.Equal(t, 3, b.n)
	})
}

func TestBuilder_Add(t *testing.T) {
	t.Run("records the edge in both directions", func(t *testing.T) {
		b := NewBuilder(2)
		b.Add(0, 1, 1.5)
		assert.Equal(t, []int32{0, 1}, b.src)
		assert.Equal(t, []int32{1, 0}, b.dst)
		assert.Equal(t, []float32{1.5, 1.5}, b.w)
	})

	t.Run("ignores a self loop", func(t *testing.T) {
		b := NewBuilder(2)
		b.Add(1, 1, 5)
		assert.Empty(t, b.src)
	})
}

func TestBuilder_Build(t *testing.T) {
	t.Run("builds a symmetric graph", func(t *testing.T) {
		g := triangle()
		for u := int32(0); u < int32(g.N()); u++ {
			to, w := g.Row(u)
			for i, v := range to {
				vto, vw := g.Row(v)
				found := false
				for j, back := range vto {
					if back == u {
						found = true
						assert.Equalf(t, w[i], vw[j], "edge %d-%d has different weights", u, v)
					}
				}
				require.Truef(t, found, "edge %d-%d is missing in the other direction", u, v)
			}
		}
	})

	t.Run("sorts every row by neighbour id", func(t *testing.T) {
		b := NewBuilder(4)
		b.Add(0, 3, 1)
		b.Add(0, 1, 1)
		b.Add(0, 2, 1)
		to, _ := b.Build().Row(0)
		assert.Equal(t, []int32{1, 2, 3}, to)
	})

	t.Run("sums duplicate edges into one entry", func(t *testing.T) {
		b := NewBuilder(2)
		b.Add(0, 1, 1)
		b.Add(0, 1, 2)
		b.Add(1, 0, 4)
		g := b.Build()
		to, w := g.Row(0)
		assert.Equal(t, []int32{1}, to)
		assert.Equal(t, []float32{7}, w)
	})

	t.Run("empties the builder, so a second Build is empty", func(t *testing.T) {
		b := NewBuilder(2)
		b.Add(0, 1, 1)
		require.Equal(t, int64(2), b.Build().NNZ())
		assert.Zero(t, b.Build().NNZ())
	})

	t.Run("builds a graph without edges", func(t *testing.T) {
		g := NewBuilder(3).Build()
		assert.Equal(t, 3, g.N())
		assert.Zero(t, g.NNZ())
	})

	t.Run("builds the same graph over the parallel path", func(t *testing.T) {
		// Par only splits from 4096 nodes on, so this exercises the other branch.
		const n = 5000
		b := NewBuilder(n)
		for u := int32(0); u < n-1; u++ {
			b.Add(u, u+1, float32(u))
		}
		g := b.Build()
		assert.Equal(t, n, g.N())
		assert.Equal(t, int64(2*(n-1)), g.NNZ())
		to, w := g.Row(1)
		assert.Equal(t, []int32{0, 2}, to)
		assert.Equal(t, []float32{0, 1}, w)
	})
}

func TestRowSorter_Len(t *testing.T) {
	t.Run("is the neighbour count of the row", func(t *testing.T) {
		assert.Equal(t, 3, rowSorter{to: []int32{3, 1, 2}, w: []float32{1, 2, 3}}.Len())
	})
}

func TestRowSorter_Less(t *testing.T) {
	r := rowSorter{to: []int32{3, 1}, w: []float32{1, 2}}

	t.Run("orders by neighbour id", func(t *testing.T) {
		assert.True(t, r.Less(1, 0))
		assert.False(t, r.Less(0, 1))
	})

	t.Run("equal ids are not less than each other", func(t *testing.T) {
		e := rowSorter{to: []int32{2, 2}, w: []float32{1, 2}}
		assert.False(t, e.Less(0, 1))
		assert.False(t, e.Less(1, 0))
	})
}

func TestRowSorter_Swap(t *testing.T) {
	t.Run("moves the weight with its neighbour", func(t *testing.T) {
		r := rowSorter{to: []int32{3, 1}, w: []float32{10, 20}}
		r.Swap(0, 1)
		assert.Equal(t, []int32{1, 3}, r.to)
		assert.Equal(t, []float32{20, 10}, r.w)
	})
}

func TestPar(t *testing.T) {
	t.Run("covers the range exactly once", func(t *testing.T) {
		for _, n := range []int{1, 100, 4095, 4096, 100003} {
			hits := make([]int32, n)
			Par(n, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					atomic.AddInt32(&hits[i], 1)
				}
			})
			for i, h := range hits {
				require.Equalf(t, int32(1), h, "n=%d index %d", n, i)
			}
		}
	})

	t.Run("runs a small range on the calling goroutine", func(t *testing.T) {
		var calls int
		Par(100, func(lo, hi int) { calls++ })
		assert.Equal(t, 1, calls)
	})

	t.Run("calls f once with the empty range for n of zero", func(t *testing.T) {
		got := [][2]int{}
		Par(0, func(lo, hi int) { got = append(got, [2]int{lo, hi}) })
		assert.Equal(t, [][2]int{{0, 0}}, got)
	})

	t.Run("splits a large range over at most Workers goroutines", func(t *testing.T) {
		var calls atomic.Int32
		Par(100000, func(lo, hi int) { calls.Add(1) })
		assert.LessOrEqual(t, int(calls.Load()), Workers)
	})
}

func TestArrivalOrder(t *testing.T) {
	t.Run("is the identity order", func(t *testing.T) {
		assert.Equal(t, []int32{0, 1, 2, 3}, arrivalOrder(4))
	})

	t.Run("is empty for no nodes", func(t *testing.T) {
		assert.Empty(t, arrivalOrder(0))
	})
}
