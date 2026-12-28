package page

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

// newOnlineClique2 is a placer over clique2 with pages of 6 nodes, filled whole.
func newOnlineClique2() *Online { return NewOnline(clique2(), nil, 6, 1, 1) }

func TestNewOnline(t *testing.T) {
	t.Run("nothing is placed yet", func(t *testing.T) {
		o := newOnlineClique2()
		assert.Equal(t, 12, len(o.pg))
		for v, p := range o.pg {
			require.Equalf(t, int32(-1), p, "node %d", v)
		}
		assert.Zero(t, o.Layout().NPages)
	})

	t.Run("the capacity is the fill fraction of a page", func(t *testing.T) {
		assert.Equal(t, 85, NewOnline(clique2(), nil, 100, 0.85, 1).capB)
	})

	t.Run("a balance exponent of zero means LDG", func(t *testing.T) {
		assert.Equal(t, 1.0, NewOnline(clique2(), nil, 6, 1, 0).gamma)
	})
}

func TestOnline_sz(t *testing.T) {
	t.Run("without sizes every record counts as one", func(t *testing.T) {
		assert.Equal(t, 1, newOnlineClique2().sz(3))
	})

	t.Run("is the record size when sizes are given", func(t *testing.T) {
		size := make([]uint32, 12)
		size[3] = 77
		assert.Equal(t, 77, NewOnline(clique2(), size, 100, 1, 1).sz(3))
	})
}

func TestOnline_place(t *testing.T) {
	t.Run("the first node opens a page", func(t *testing.T) {
		o := newOnlineClique2()
		o.place(0)
		assert.Zero(t, o.pg[0])
		assert.Equal(t, int64(1), o.Opened)
	})

	t.Run("a node follows the page of its heaviest placed neighbours", func(t *testing.T) {
		o := NewOnline(clique2(), nil, 3, 1, 1)
		o.place(0)
		o.place(6) // no room next to 0's clique mates? the bridge is weak, so a fresh page
		o.place(1)
		assert.Equal(t, o.pg[0], o.pg[1], "1 joins its clique mate")
	})

	t.Run("a full page does not take another node", func(t *testing.T) {
		o := NewOnline(clique2(), nil, 2, 1, 1)
		for v := int32(0); v < 6; v++ {
			o.place(v)
		}
		for p, used := range o.used {
			require.LessOrEqualf(t, used, 2, "page %d", p)
		}
		assert.Equal(t, 3, len(o.used), "six nodes in pages of two")
	})

	t.Run("counts the neighbour entries it inspected", func(t *testing.T) {
		o := newOnlineClique2()
		o.place(0)
		assert.Equal(t, int64(o.g.Deg(0)), o.Scans)
	})

	t.Run("re-placing a node frees its old page and counts a move", func(t *testing.T) {
		o := NewOnline(clique2(), nil, 6, 1, 1)
		for v := int32(0); v < 12; v++ {
			o.place(v)
		}
		moves, used := o.Moves, append([]int(nil), o.used...)
		o.place(0)
		assert.Equal(t, moves, o.Moves, "nothing better to move to")
		assert.Equal(t, used, o.used, "its own page keeps the record")
	})

	t.Run("a node whose page is gone is placed on the open one", func(t *testing.T) {
		o := NewOnline(clique2(), nil, 1, 1, 1)
		o.place(0)
		o.place(1)
		assert.NotEqual(t, o.pg[0], o.pg[1], "a page of one record is full")
	})
}

func TestOnline_Insert(t *testing.T) {
	t.Run("places the node", func(t *testing.T) {
		o := newOnlineClique2()
		o.Insert(5)
		assert.Zero(t, o.pg[5])
	})

	t.Run("only the back edges known at insert time count", func(t *testing.T) {
		// 11 arrives before its clique mates, so it cannot follow them.
		o := NewOnline(clique2(), nil, 6, 1, 1)
		o.Insert(11)
		o.Insert(0)
		assert.Equal(t, o.pg[11], o.pg[0], "the open page takes both")
	})
}

func TestOnline_Repair(t *testing.T) {
	t.Run("moves nothing in a window with nothing placed", func(t *testing.T) {
		o := newOnlineClique2()
		assert.Zero(t, o.Repair(0, 12))
	})

	t.Run("re-places the window and reports the moves", func(t *testing.T) {
		// Arrival order interleaves the two cliques, so the first pass mixes
		// them and a repair pass pulls them apart -- but only with slack: pages
		// of exactly 6 are full, and a full page cannot take a moved record.
		g := clique2()
		order := []int32{0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11}
		o := NewOnline(g, nil, 8, 1, 1)
		for _, v := range order {
			o.Insert(v)
		}
		before := EdgeCut(g, o.Layout())
		moves := o.Repair(0, 12)
		assert.Equal(t, int64(6), moves)
		assert.Equal(t, moves, o.Moves)
		assert.Less(t, EdgeCut(g, o.Layout()), before)
	})

	t.Run("a layout without slack cannot be repaired", func(t *testing.T) {
		g := clique2()
		o := NewOnline(g, nil, 6, 1, 1)
		for _, v := range []int32{0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11} {
			o.Insert(v)
		}
		assert.Zero(t, o.Repair(0, 12), "both pages are exactly full")
	})

	t.Run("leaves the nodes outside the window alone", func(t *testing.T) {
		o := NewOnline(clique2(), nil, 8, 1, 1)
		for v := int32(0); v < 12; v++ {
			o.Insert(v)
		}
		want := o.pg[8]
		o.Repair(0, 4)
		assert.Equal(t, want, o.pg[8])
	})

	t.Run("a record larger than a page keeps the one it has to itself", func(t *testing.T) {
		o := NewOnline(clique2(), []uint32{10, 10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 4, 1, 1)
		o.Insert(0)
		o.Insert(1)
		require.Equal(t, 2, o.Layout().NPages)
		assert.Zero(t, o.Repair(0, 2))
		assert.Equal(t, 2, o.Layout().NPages)
	})
}

func TestOnline_Layout(t *testing.T) {
	t.Run("is the assignment so far", func(t *testing.T) {
		o := newOnlineClique2()
		for v := int32(0); v < 12; v++ {
			o.Insert(v)
		}
		l := o.Layout()
		assert.Equal(t, 2, l.NPages)
		assert.Len(t, l.Page, 12)
	})

	t.Run("a node that was never placed has no page", func(t *testing.T) {
		o := newOnlineClique2()
		o.Insert(0)
		assert.Equal(t, int32(-1), o.Layout().Page[5])
	})
}

func TestStreamPlace(t *testing.T) {
	g := clique2()

	t.Run("places every node", func(t *testing.T) {
		l := StreamPlace(g, ArrivalOrder(12), nil, StreamOpts{PageBytes: 6, Fill: 1, Passes: 1, Gamma: 1})
		for v, p := range l.Page {
			require.GreaterOrEqualf(t, p, int32(0), "node %d", v)
		}
		assert.Equal(t, 2, l.NPages)
	})

	t.Run("no pass is one pass", func(t *testing.T) {
		a := StreamPlace(g, ArrivalOrder(12), nil, StreamOpts{PageBytes: 6, Fill: 1, Passes: 0, Gamma: 1})
		b := StreamPlace(g, ArrivalOrder(12), nil, StreamOpts{PageBytes: 6, Fill: 1, Passes: 1, Gamma: 1})
		assert.Equal(t, a, b)
	})

	t.Run("restreaming does not cut more", func(t *testing.T) {
		order := []int32{0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11}
		one := EdgeCut(g, StreamPlace(g, order, nil, StreamOpts{PageBytes: 6, Fill: 1, Passes: 1, Gamma: 1}))
		two := EdgeCut(g, StreamPlace(g, order, nil, StreamOpts{PageBytes: 6, Fill: 1, Passes: 3, Gamma: 1}))
		assert.LessOrEqual(t, two, one)
	})

	t.Run("respects the record sizes", func(t *testing.T) {
		size := make([]uint32, 12)
		for i := range size {
			size[i] = 40
		}
		l := StreamPlace(g, ArrivalOrder(12), size, StreamOpts{PageBytes: 100, Fill: 1, Passes: 1, Gamma: 1})
		assert.Equal(t, 6, l.NPages, "two records of 40 bytes per 100-byte page")
	})

	t.Run("beats random on a planted graph", func(t *testing.T) {
		s := synthN(5000)
		str := StreamPlace(s.G, ArrivalOrder(s.G.N()), nil, StreamOpts{PageBytes: 32, Fill: 1, Passes: 2, Gamma: 1})
		assert.Less(t, EdgeCut(s.G, str), EdgeCut(s.G, PackOrder(RandomOrder(s.G.N(), 1), nil, 32)))
	})
}

func TestSubGraph(t *testing.T) {
	g := clique2()

	t.Run("keeps only the edges inside the window", func(t *testing.T) {
		s := SubGraph(g, 0, 6)
		assert.Equal(t, 6, s.N())
		assert.Equal(t, int64(30), s.NNZ(), "the clique, without the bridge")
	})

	t.Run("shifts the ids by the window start", func(t *testing.T) {
		s := SubGraph(g, 6, 12)
		to, _ := s.Row(0)
		assert.Equal(t, []int32{1, 2, 3, 4, 5}, to)
	})

	t.Run("the prefix graph is the window from zero", func(t *testing.T) {
		s := SubGraph(g, 0, 12)
		assert.Equal(t, g.N(), s.N())
		assert.Equal(t, g.NNZ(), s.NNZ())
	})

	t.Run("an empty window is an empty graph", func(t *testing.T) {
		s := SubGraph(g, 3, 3)
		assert.Zero(t, s.N())
		assert.Zero(t, s.NNZ())
	})
}

func TestNewOnlineLabel(t *testing.T) {
	t.Run("nothing is placed or labelled yet", func(t *testing.T) {
		o := NewOnlineLabel(clique2(), nil, 6, 1)
		for v := range o.pg {
			require.Equalf(t, int32(-1), o.pg[v], "node %d", v)
			require.Equalf(t, int32(-1), o.label[v], "node %d", v)
		}
		assert.Zero(t, o.OpenPages())
	})

	t.Run("the capacity is the fill fraction of a page", func(t *testing.T) {
		assert.Equal(t, 85, NewOnlineLabel(clique2(), nil, 100, 0.85).capB)
	})
}

func TestOnlineLabel_Insert(t *testing.T) {
	t.Run("a node without placed neighbours opens a label", func(t *testing.T) {
		o := NewOnlineLabel(clique2(), nil, 6, 1)
		o.Insert(0)
		assert.Zero(t, o.label[0])
		assert.Equal(t, 1, o.OpenPages())
	})

	t.Run("a node takes the label of its heaviest placed neighbours", func(t *testing.T) {
		o := NewOnlineLabel(clique2(), nil, 6, 1)
		o.Insert(0)
		o.Insert(1)
		assert.Equal(t, o.label[0], o.label[1])
		assert.Equal(t, o.pg[0], o.pg[1])
	})

	t.Run("communities without an edge between them become separate labels", func(t *testing.T) {
		o := NewOnlineLabel(cliquesDisjoint(), nil, 6, 1)
		for v := int32(0); v < 12; v++ {
			o.Insert(v)
		}
		for v := int32(1); v < 6; v++ {
			require.Equalf(t, o.label[0], o.label[v], "node %d", v)
		}
		for v := int32(7); v < 12; v++ {
			require.Equalf(t, o.label[6], o.label[v], "node %d", v)
		}
		assert.NotEqual(t, o.label[0], o.label[6])
	})

	t.Run("one placed neighbour decides, however weak the edge", func(t *testing.T) {
		// Online label propagation has no second chance: node 6 arrives with
		// only the 0.01 bridge placed, so the two cliques of clique2 share one
		// label. Pulling them apart needs a pass that can move a node (Online).
		o := NewOnlineLabel(clique2(), nil, 6, 1)
		for v := int32(0); v < 12; v++ {
			o.Insert(v)
		}
		assert.Equal(t, o.label[0], o.label[6])
		assert.Equal(t, 1, o.OpenPages())
	})

	t.Run("a full page of a label is sealed and a fresh one opened", func(t *testing.T) {
		o := NewOnlineLabel(clique2(), nil, 3, 1)
		for v := int32(0); v < 6; v++ {
			o.Insert(v)
		}
		assert.Equal(t, 2, o.Layout().NPages)
		assert.Equal(t, 1, o.OpenPages(), "one label, one open page at a time")
	})

	t.Run("ties go to the lower label", func(t *testing.T) {
		// 0 and 6 carry different labels and both join 3 with weight 1 and 0.01,
		// so the heavier one wins; with equal weight the lower label does.
		b := graph.NewBuilder(3)
		b.Add(0, 2, 1)
		b.Add(1, 2, 1)
		o := NewOnlineLabel(b.Build(), nil, 6, 1)
		o.Insert(0)
		o.Insert(1)
		require.NotEqual(t, o.label[0], o.label[1])
		o.Insert(2)
		assert.Equal(t, min(o.label[0], o.label[1]), o.label[2])
	})
}

func TestOnlineLabel_Layout(t *testing.T) {
	t.Run("is the assignment so far", func(t *testing.T) {
		o := NewOnlineLabel(clique2(), nil, 6, 1)
		for v := int32(0); v < 12; v++ {
			o.Insert(v)
		}
		l := o.Layout()
		assert.Equal(t, 2, l.NPages)
		assert.Equal(t, PackOrder(ArrivalOrder(12), nil, 6).Page, l.Page,
			"one label, filled in arrival order")
	})

	t.Run("a node that was never placed has no page", func(t *testing.T) {
		o := NewOnlineLabel(clique2(), nil, 6, 1)
		o.Insert(0)
		assert.Equal(t, int32(-1), o.Layout().Page[5])
	})
}

func TestOnlineLabel_OpenPages(t *testing.T) {
	t.Run("is one page per live label", func(t *testing.T) {
		o := NewOnlineLabel(cliquesDisjoint(), nil, 6, 1)
		for v := int32(0); v < 12; v++ {
			o.Insert(v)
		}
		assert.Equal(t, 2, o.OpenPages())
	})

	t.Run("grows with the labels a graph of many clusters opens", func(t *testing.T) {
		s := synthN(2000)
		o := NewOnlineLabel(s.G, s.Size, 8192, 0.9)
		for v := int32(0); v < int32(s.G.N()); v++ {
			o.Insert(v)
		}
		assert.Positive(t, o.OpenPages())
		assert.LessOrEqual(t, o.OpenPages(), o.Layout().NPages, "an open page is one of the pages")
	})
}
