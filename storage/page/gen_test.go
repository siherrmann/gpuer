package page

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

func TestDefaultSynth(t *testing.T) {
	t.Run("carries the node count and the memory-graph regime", func(t *testing.T) {
		p := DefaultSynth(1234)
		assert.Equal(t, 1234, p.N)
		assert.Equal(t, 10.0, p.AvgDeg)
		assert.Equal(t, 3, p.Levels)
		assert.Zero(t, p.Dim, "latent coordinates are opt-in")
	})
}

func TestGenSynth(t *testing.T) {
	t.Run("builds a graph of the requested size", func(t *testing.T) {
		s := GenSynth(DefaultSynth(3000))
		assert.Equal(t, 3000, s.G.N())
		assert.NotZero(t, s.G.NNZ())
		assert.Len(t, s.Size, 3000)
		assert.Len(t, s.Text, 3000)
	})

	t.Run("hits the mean degree it was asked for", func(t *testing.T) {
		p := DefaultSynth(5000)
		s := GenSynth(p)
		got := float64(s.G.NNZ()) / float64(s.G.N())
		assert.InDelta(t, p.AvgDeg, got, p.AvgDeg*0.4)
	})

	t.Run("no node is over the degree cap by much", func(t *testing.T) {
		p := DefaultSynth(5000)
		s := GenSynth(p)
		// Stubs are drawn per node and land on a partner, so a hub collects
		// incoming ones too: the cap bounds what a node draws, not its degree.
		hubs := 0
		for v := int32(0); v < int32(s.G.N()); v++ {
			if s.G.Deg(v) > p.MaxDeg {
				hubs++
			}
		}
		assert.Less(t, float64(hubs)/float64(s.G.N()), 0.05)
	})

	t.Run("the planted labels are a hierarchy", func(t *testing.T) {
		p := DefaultSynth(3000)
		s := GenSynth(p)
		require.Len(t, s.Lab, p.Levels+1)
		for l := 1; l <= p.Levels; l++ { // a coarser level never splits a finer group
			groups := map[int32]map[int32]bool{}
			for v := 0; v < s.G.N(); v++ {
				if groups[s.Lab[l-1][v]] == nil {
					groups[s.Lab[l-1][v]] = map[int32]bool{}
				}
				groups[s.Lab[l-1][v]][s.Lab[l][v]] = true
			}
			for fine, coarse := range groups {
				require.Lenf(t, coarse, 1, "level %d: group %d sits in several parents", l, fine)
			}
		}
	})

	t.Run("every leaf community lists its members", func(t *testing.T) {
		s := GenSynth(DefaultSynth(3000))
		seen := map[int32]bool{}
		for c, members := range s.Leaf {
			for _, v := range members {
				require.Equalf(t, int32(c), s.Lab[0][v], "node %d", v)
				require.Falsef(t, seen[v], "node %d is in two communities", v)
				seen[v] = true
			}
		}
		assert.Len(t, seen, 3000)
	})

	t.Run("the planted communities are denser than the graph", func(t *testing.T) {
		s := GenSynth(DefaultSynth(5000))
		inside, total := 0, 0
		for u := int32(0); u < int32(s.G.N()); u++ {
			to, _ := s.G.Row(u)
			for _, v := range to {
				total++
				if s.Lab[0][u] == s.Lab[0][v] {
					inside++
				}
			}
		}
		assert.Greater(t, float64(inside)/float64(total), 0.5)
	})

	t.Run("the record size is header, adjacency and text", func(t *testing.T) {
		s := GenSynth(DefaultSynth(2000))
		for v := int32(0); v < int32(s.G.N()); v++ {
			require.Equalf(t, 16+uint32(s.G.Deg(v))*8+s.Text[v], s.Size[v], "node %d", v)
			require.GreaterOrEqualf(t, s.Text[v], uint32(64), "node %d", v)
			require.LessOrEqualf(t, s.Text[v], uint32(8000), "node %d", v)
		}
	})

	t.Run("no latent coordinates unless a dimension is asked for", func(t *testing.T) {
		assert.Nil(t, GenSynth(DefaultSynth(500)).Coords)
	})

	t.Run("the latent coordinates follow the hierarchy", func(t *testing.T) {
		p := DefaultSynth(3000)
		p.Dim = 8
		s := GenSynth(p)
		require.Len(t, s.Coords, 3000*8)
		assert.Equal(t, 8, s.Dim)
		// A Hilbert order over them must beat random on edge cut, which it only
		// can if nearby coordinates mean related nodes.
		hil := EdgeCut(s.G, PackOrder(CurveOrder(PCA3(s.Coords, s.Dim), true), nil, 32))
		assert.Less(t, hil, EdgeCut(s.G, PackOrder(RandomOrder(s.G.N(), 1), nil, 32)))
	})

	t.Run("the same seed gives the same graph", func(t *testing.T) {
		p := DefaultSynth(1000)
		p.Dim = 4
		a, b := GenSynth(p), GenSynth(p)
		assert.Equal(t, a.G, b.G)
		assert.Equal(t, a.Size, b.Size)
		assert.Equal(t, a.Lab, b.Lab)
		assert.Equal(t, a.Coords, b.Coords)
	})

	t.Run("another seed gives another graph", func(t *testing.T) {
		p := DefaultSynth(1000)
		a := GenSynth(p)
		p.Seed = 99
		assert.NotEqual(t, a.G.To, GenSynth(p).G.To)
	})

	t.Run("arrival order is bursty, so it is a fair baseline", func(t *testing.T) {
		// Nodes of one community arrive together, so plain arrival order already
		// has locality: a layout has to beat it, not just beat random.
		s := GenSynth(DefaultSynth(5000))
		arrival := EdgeCut(s.G, PackOrder(ArrivalOrder(s.G.N()), nil, 32))
		random := EdgeCut(s.G, PackOrder(RandomOrder(s.G.N(), 1), nil, 32))
		assert.Less(t, arrival, random)
		louvain := EdgeCut(s.G, PackOrder(graph.DendrogramOrder(graph.Louvain(s.G, 1, 1), s.G.N()), nil, 32))
		assert.Less(t, louvain, arrival)
	})
}

func TestArrivalPerm(t *testing.T) {
	p := DefaultSynth(2000)
	rng := rand.New(rand.NewSource(p.Seed))
	csz := []int{500, 500, 500, 500}
	start := []int{0, 500, 1000, 1500, 2000}
	perm := arrivalPerm(p, rng, start, csz)

	t.Run("is a permutation of the nodes", func(t *testing.T) {
		seen := make([]bool, 2000)
		require.Len(t, perm, 2000)
		for _, a := range perm {
			require.GreaterOrEqual(t, a, 0)
			require.Less(t, a, 2000)
			require.Falsef(t, seen[a], "arrival rank %d twice", a)
			seen[a] = true
		}
	})

	t.Run("nodes of one community arrive in bursts", func(t *testing.T) {
		// The mean run length of one community in arrival order must be well
		// above 1: that is what makes arrival order a locality baseline.
		rank := make([]int, 2000)
		for v, a := range perm {
			rank[a] = v
		}
		comm := func(v int) int { return v / 500 }
		runs := 1
		for a := 1; a < 2000; a++ {
			if comm(rank[a]) != comm(rank[a-1]) {
				runs++
			}
		}
		assert.Greater(t, 2000.0/float64(runs), 5.0)
	})

	t.Run("the same generator state gives the same order", func(t *testing.T) {
		a := arrivalPerm(p, rand.New(rand.NewSource(7)), start, csz)
		b := arrivalPerm(p, rand.New(rand.NewSource(7)), start, csz)
		assert.Equal(t, a, b)
	})
}

func TestSynth_SeedFn(t *testing.T) {
	s := synthN(2000)
	rng := rand.New(rand.NewSource(1))

	t.Run("returns the target and k-1 more seeds", func(t *testing.T) {
		sd := s.SeedFn(5)(100, rng)
		require.Len(t, sd, 5)
		assert.Equal(t, int32(100), sd[0])
	})

	t.Run("every seed is a node of the graph", func(t *testing.T) {
		f := s.SeedFn(8)
		for i := 0; i < 50; i++ {
			for _, v := range f(int32(i*37), rng) {
				require.GreaterOrEqual(t, v, int32(0))
				require.Less(t, int(v), s.G.N())
			}
		}
	})

	t.Run("most seeds come from the target's own community", func(t *testing.T) {
		f := s.SeedFn(10)
		same, all := 0, 0
		for i := 0; i < 200; i++ {
			t0 := int32(rng.Intn(s.G.N()))
			for _, v := range f(t0, rng)[1:] {
				all++
				if s.Lab[0][v] == s.Lab[0][t0] {
					same++
				}
			}
		}
		assert.Greater(t, float64(same)/float64(all), 0.5)
	})

	t.Run("one seed is the target alone", func(t *testing.T) {
		assert.Equal(t, []int32{7}, s.SeedFn(1)(7, rng))
	})
}
