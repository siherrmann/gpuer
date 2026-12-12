package page

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

// genSmall is the workload of q queries over the planted graph of n nodes.
func genSmall(n, q int) (*Synth, *Workload) {
	s := synthN(n)
	return s, GenWorkload(s.G, s.SeedFn(5), s.Text, DefaultWorkload(q))
}

func TestWorkload_Q(t *testing.T) {
	t.Run("is the number of queries", func(t *testing.T) {
		_, w := genSmall(2000, 50)
		assert.Equal(t, 50, w.Q())
	})

	t.Run("an empty workload has no query", func(t *testing.T) {
		assert.Zero(t, (&Workload{Off: []int32{0}}).Q())
	})
}

func TestDefaultWorkload(t *testing.T) {
	t.Run("carries the query count and the standard parameters", func(t *testing.T) {
		o := DefaultWorkload(300)
		assert.Equal(t, 300, o.Queries)
		assert.Equal(t, 30, o.Keep)
		assert.Equal(t, 12, o.TopN)
		assert.Equal(t, int64(1), o.Seed)
	})
}

func TestGenWorkload(t *testing.T) {
	t.Run("every query touches records and reports its useful bytes", func(t *testing.T) {
		s, w := genSmall(2000, 100)
		require.Equal(t, 100, w.Q())
		require.Len(t, w.Useful, 100)
		require.Len(t, w.NAdj, 100)
		require.Len(t, w.UAdj, 100)
		for q := 0; q < w.Q(); q++ {
			nodes := w.Nodes[w.Off[q]:w.Off[q+1]]
			require.NotEmptyf(t, nodes, "query %d", q)
			require.Positivef(t, w.Useful[q], "query %d", q)
			require.LessOrEqualf(t, w.NAdj[q], int32(len(nodes)), "query %d", q)
			for _, v := range nodes {
				require.Lessf(t, int(v), s.G.N(), "query %d touches node %d", q, v)
			}
		}
	})

	t.Run("the offsets rise and end at the record count", func(t *testing.T) {
		_, w := genSmall(2000, 50)
		for q := 0; q < w.Q(); q++ {
			require.LessOrEqualf(t, w.Off[q], w.Off[q+1], "query %d", q)
		}
		assert.Equal(t, int32(len(w.Nodes)), w.Off[w.Q()])
	})

	t.Run("the same seed gives the same workload", func(t *testing.T) {
		s := synthN(2000)
		a := GenWorkload(s.G, s.SeedFn(5), s.Text, DefaultWorkload(40))
		b := GenWorkload(s.G, s.SeedFn(5), s.Text, DefaultWorkload(40))
		assert.Equal(t, a, b)
	})

	t.Run("keeps at most Keep nodes per round", func(t *testing.T) {
		s := synthN(2000)
		o := DefaultWorkload(40)
		o.Keep = 5
		w := GenWorkload(s.G, s.SeedFn(5), s.Text, o)
		for q := 0; q < w.Q(); q++ {
			// 5 seeds expanded plus at most Keep per hop: the adjacency reads of
			// a query are bounded by the rounds, not by the graph.
			require.LessOrEqualf(t, int(w.NAdj[q]), 5+o.Keep, "query %d", q)
		}
	})

	t.Run("reads at most TopN result texts per query", func(t *testing.T) {
		s := synthN(2000)
		o := DefaultWorkload(40)
		o.TopN = 3
		w := GenWorkload(s.G, s.SeedFn(5), s.Text, o)
		for q := 0; q < w.Q(); q++ {
			n := int(w.Off[q+1]-w.Off[q]) - int(w.NAdj[q])
			require.LessOrEqualf(t, n, 3, "query %d", q)
		}
	})

	t.Run("without text sizes every result counts as 600 bytes", func(t *testing.T) {
		s := synthN(2000)
		o := DefaultWorkload(20)
		w := GenWorkload(s.G, s.SeedFn(1), nil, o)
		for q := 0; q < w.Q(); q++ {
			res := int(w.Off[q+1]-w.Off[q]) - int(w.NAdj[q])
			require.Equalf(t, w.UAdj[q]+int32(res*600), w.Useful[q], "query %d", q)
		}
	})

	t.Run("the topics drive the fresh targets when they are given", func(t *testing.T) {
		s := synthN(2000)
		o := DefaultWorkload(60)
		o.Stay, o.Recent = 0, 0 // every target is fresh
		o.Topics = s.Leaf
		w := GenWorkload(s.G, s.SeedFn(5), s.Text, o)
		plain := DefaultWorkload(60)
		plain.Stay, plain.Recent = 0, 0
		assert.NotEqual(t, GenWorkload(s.G, s.SeedFn(5), s.Text, plain).Nodes, w.Nodes)
	})
}

func TestEval(t *testing.T) {
	fracs := []float64{0.01, 0.1}

	t.Run("reports the pages per query and the read amplification", func(t *testing.T) {
		s, w := genSmall(5000, 300)
		l := PackOrder(RandomOrder(5000, 1), s.Size, 4096)
		r := Eval(l, w, 4096, fracs, NewLRU)
		assert.Positive(t, r.PagesMean)
		assert.Positive(t, r.ReadAmp)
		assert.LessOrEqual(t, r.PagesP50, r.PagesP99)
		assert.Equal(t, fracs, r.CacheFrac)
	})

	t.Run("a bigger cache hits more and misses less", func(t *testing.T) {
		s, w := genSmall(5000, 300)
		l := PackOrder(RandomOrder(5000, 1), s.Size, 4096)
		for _, mk := range []func(int) Cache{NewLRU, NewTinyLFU, NewWTinyLFU} {
			r := Eval(l, w, 4096, fracs, mk)
			require.Len(t, r.HitRate, len(fracs))
			require.GreaterOrEqual(t, r.HitRate[1], r.HitRate[0])
			require.LessOrEqual(t, r.MissPerQ[1], r.MissPerQ[0])
		}
	})

	t.Run("a graph-affine layout touches fewer pages per query", func(t *testing.T) {
		s, w := genSmall(5000, 300)
		rnd := Eval(PackOrder(RandomOrder(5000, 1), s.Size, 4096), w, 4096, fracs[:1], NewLRU)
		good := PackOrder(graph.DendrogramOrder(graph.Louvain(s.G, 1, 1), 5000), s.Size, 4096)
		lou := Eval(good, w, 4096, fracs[:1], NewLRU)
		assert.Less(t, lou.PagesMean, rnd.PagesMean)
		assert.Less(t, lou.ReadAmp, rnd.ReadAmp)
	})

	t.Run("without cache sizes it reports only the page counts", func(t *testing.T) {
		s, w := genSmall(2000, 50)
		r := Eval(PackOrder(ArrivalOrder(2000), s.Size, 4096), w, 4096, nil, NewLRU)
		assert.Empty(t, r.HitRate)
		assert.Empty(t, r.MissPerQ)
		assert.Positive(t, r.PagesMean)
	})

	t.Run("one page per node means one page per distinct record", func(t *testing.T) {
		s, w := genSmall(2000, 50)
		l := PackOrder(ArrivalOrder(2000), nil, 1)
		r := Eval(l, w, 1, nil, NewLRU)
		var distinct float64
		for q := 0; q < w.Q(); q++ {
			seen := map[int32]bool{}
			for _, v := range w.Nodes[w.Off[q]:w.Off[q+1]] {
				seen[v] = true
			}
			distinct += float64(len(seen))
		}
		_ = s
		assert.InDelta(t, distinct/float64(w.Q()), r.PagesMean, 1e-9)
	})
}

func TestWorkload_Part(t *testing.T) {
	t.Run("the adjacency part keeps the leading reads of every query", func(t *testing.T) {
		_, w := genSmall(2000, 50)
		p := w.Part(true, false)
		require.Equal(t, w.Q(), p.Q())
		for q := 0; q < w.Q(); q++ {
			require.Equalf(t, w.NAdj[q], p.Off[q+1]-p.Off[q], "query %d", q)
			require.Equalf(t, w.UAdj[q], p.Useful[q], "query %d", q)
		}
	})

	t.Run("the result part keeps the text reads", func(t *testing.T) {
		_, w := genSmall(2000, 50)
		p := w.Part(false, true)
		for q := 0; q < w.Q(); q++ {
			n := (w.Off[q+1] - w.Off[q]) - w.NAdj[q]
			require.Equalf(t, n, p.Off[q+1]-p.Off[q], "query %d", q)
			require.Equalf(t, w.Useful[q]-w.UAdj[q], p.Useful[q], "query %d", q)
		}
	})

	t.Run("both parts together are the whole workload", func(t *testing.T) {
		_, w := genSmall(2000, 50)
		p := w.Part(true, true)
		assert.Equal(t, w.Nodes, p.Nodes)
		assert.Equal(t, w.Off, p.Off)
		assert.Equal(t, w.Useful, p.Useful)
	})

	t.Run("neither part is an empty workload of the same length", func(t *testing.T) {
		_, w := genSmall(2000, 20)
		p := w.Part(false, false)
		assert.Equal(t, w.Q(), p.Q())
		assert.Empty(t, p.Nodes)
		for q := 0; q < p.Q(); q++ {
			require.Zerof(t, p.Useful[q], "query %d", q)
		}
	})

	t.Run("a part reports no adjacency of its own", func(t *testing.T) {
		_, w := genSmall(2000, 20)
		p := w.Part(true, false)
		for q := 0; q < p.Q(); q++ {
			require.Zerof(t, p.NAdj[q], "query %d", q)
			require.Zerof(t, p.UAdj[q], "query %d", q)
		}
	})
}
