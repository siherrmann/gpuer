package affinity

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// lazyStar is a Lazy graph without a backing store, holding the edges of star().
func lazyStar() *Lazy {
	g := NewLazy(8, handWeights(), nil, 0)
	g.Add(0, 1, chSim, 0.2)
	g.Add(0, 2, chSim, 0.5)
	g.Add(0, 3, chSim, 0.9)
	return g
}

// lazyOver plays the first split ops of the ingest sequence into a Graph that
// stands in for the persisted history, the rest into a Lazy over it, and
// returns the Lazy next to a Graph that holds the whole sequence. cacheRows is
// kept small so evictions happen; they must not change an answer.
func lazyOver(ops []addOp, split, cacheRows int) (*Lazy, *Graph) {
	ref := New(32, handWeights())
	ref.KeepZero = true
	for _, o := range ops {
		ref.Add(o.u, o.v, o.ch, o.x)
	}
	first := New(32, handWeights())
	first.KeepZero = true
	for _, o := range ops[:split] {
		first.Add(o.u, o.v, o.ch, o.x)
	}
	lz := NewLazy(32, handWeights(), memBacking{first.Snapshot()}, cacheRows)
	lz.KeepZero = true
	for _, o := range ops[split:] {
		lz.Add(o.u, o.v, o.ch, o.x)
	}
	return lz, ref
}

func TestNewLazy(t *testing.T) {
	t.Run("takes the channel count and the weights", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 16)
		assert.Equal(t, len(handW), g.C())
		assert.Equal(t, handWeights(), g.Weights())
		assert.Equal(t, 8, g.MaxDeg)
	})

	t.Run("starts clean and untracked", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 16)
		assert.Zero(t, g.NDirty())
		assert.False(t, g.HasOps())
		assert.False(t, g.KeepZero)
	})

	t.Run("a cache size of zero or less means the default", func(t *testing.T) {
		assert.Equal(t, 4096, NewLazy(8, handWeights(), nil, 0).capN)
		assert.Equal(t, 4096, NewLazy(8, handWeights(), nil, -3).capN)
	})
}

func TestLazy_C(t *testing.T) {
	t.Run("is the channel count of the weights", func(t *testing.T) {
		assert.Equal(t, len(chNames), lazyStar().C())
	})
}

func TestLazy_Weights(t *testing.T) {
	t.Run("is the weight vector it scores with", func(t *testing.T) {
		assert.Equal(t, handWeights(), lazyStar().Weights())
	})

	t.Run("follows SetWeights", func(t *testing.T) {
		g := lazyStar()
		w := Weights{Version: 2, Names: chNames, W: []float64{1, 1, 1, 1}}
		g.SetWeights(w)
		assert.Equal(t, w, g.Weights())
	})
}

func TestLazy_SetBacking(t *testing.T) {
	ops := ingest(11, 300)

	t.Run("later reads come from the new store", func(t *testing.T) {
		_, ref := lazyOver(ops, len(ops), 64)
		lz := NewLazy(32, handWeights(), memBacking{New(32, handWeights()).Snapshot()}, 64)
		assert.Zero(t, lz.Row(7).Len(), "the empty initial store has no row")
		lz.SetBacking(memBacking{ref.Snapshot()})
		rowsEqual(t, lz.Row(7), ref.Row(7), "after SetBacking")
	})

	t.Run("drops the clean cache", func(t *testing.T) {
		lz, ref := lazyOver(ops, len(ops)/2, 64)
		lz.Row(3) // a read fills the cache
		lz.SetBacking(memBacking{ref.Snapshot()})
		assert.Empty(t, lz.cache)
		assert.Zero(t, lz.lru.Len())
	})

	t.Run("keeps the dirty rows", func(t *testing.T) {
		lz, ref := lazyOver(ops, len(ops)/2, 64)
		dirty := lz.Dirty()
		require.NotEmpty(t, dirty)
		lz.SetBacking(memBacking{ref.Snapshot()})
		assert.Equal(t, dirty, lz.Dirty())
	})
}

func TestLazy_Track(t *testing.T) {
	t.Run("records nothing while it is off", func(t *testing.T) {
		g := lazyStar()
		assert.False(t, g.HasOps())
	})

	t.Run("records every Add while it is on", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Track(true)
		g.Add(0, 1, chSim, 0.5)
		assert.Equal(t, []Op{{0, 1, chSim, 0.5}}, g.TakeOps())
	})

	t.Run("stops recording again", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Track(true)
		g.Add(0, 1, chSim, 0.5)
		g.Track(false)
		g.Add(0, 2, chSim, 0.5)
		assert.Len(t, g.TakeOps(), 1)
	})

	t.Run("records one op per Add, self loops excepted", func(t *testing.T) {
		ops := ingest(11, 300)
		lz := NewLazy(32, handWeights(), nil, 64)
		lz.KeepZero = true
		lz.Track(true)
		want := 0
		for _, o := range ops {
			lz.Add(o.u, o.v, o.ch, o.x)
			if o.u != o.v {
				want++
			}
		}
		assert.Len(t, lz.TakeOps(), want)
	})
}

func TestLazy_TakeOps(t *testing.T) {
	g := NewLazy(8, handWeights(), nil, 0)
	g.Track(true)
	g.Add(0, 1, chSim, 0.5)

	t.Run("returns the record so far", func(t *testing.T) {
		assert.Len(t, g.TakeOps(), 1)
	})

	t.Run("clears it, so the next call sees only what came after", func(t *testing.T) {
		g.Add(0, 2, chSim, 0.5)
		assert.Equal(t, []Op{{0, 2, chSim, 0.5}}, g.TakeOps())
		assert.Empty(t, g.TakeOps())
	})
}

func TestLazy_HasOps(t *testing.T) {
	g := NewLazy(8, handWeights(), nil, 0)
	g.Track(true)

	t.Run("is false with an empty record", func(t *testing.T) {
		assert.False(t, g.HasOps())
	})

	t.Run("is true once an Add was recorded", func(t *testing.T) {
		g.Add(0, 1, chSim, 1)
		assert.True(t, g.HasOps())
	})

	t.Run("is false again after TakeOps", func(t *testing.T) {
		g.TakeOps()
		assert.False(t, g.HasOps())
	})
}

func TestLazy_Dirty(t *testing.T) {
	t.Run("is the nodes whose row was modified, ascending", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(5, 1, chSim, 1)
		g.Add(3, 9, chSim, 1)
		assert.Equal(t, []int32{1, 3, 5, 9}, g.Dirty())
	})

	t.Run("is empty for a graph nothing was written to", func(t *testing.T) {
		assert.Empty(t, NewLazy(8, handWeights(), nil, 0).Dirty())
	})

	t.Run("a read does not make a row dirty", func(t *testing.T) {
		ops := ops300()
		lz, _ := lazyOver(ops, len(ops), 64)
		lz.Row(3)
		lz.Weight(3, 4)
		assert.Empty(t, lz.Dirty())
	})
}

// ops300 is the ingest sequence the Lazy tests share.
func ops300() []addOp { return ingest(11, 300) }

func TestLazy_NDirty(t *testing.T) {
	t.Run("counts the modified rows", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(5, 1, chSim, 1)
		assert.Equal(t, 2, g.NDirty())
	})

	t.Run("agrees with Dirty", func(t *testing.T) {
		lz, _ := lazyOver(ops300(), 100, 64)
		assert.Equal(t, len(lz.Dirty()), lz.NDirty())
	})
}

func TestLazy_Clean(t *testing.T) {
	ops := ops300()

	t.Run("empties the dirty set", func(t *testing.T) {
		lz, _ := lazyOver(ops, len(ops)/2, 64)
		require.NotZero(t, lz.NDirty())
		lz.Clean()
		assert.Zero(t, lz.NDirty())
	})

	t.Run("the rows read the same afterwards", func(t *testing.T) {
		lz, ref := lazyOver(ops, len(ops)/2, 64)
		lz.SetBacking(memBacking{ref.Snapshot()}) // the seal wrote the dirty rows
		lz.Clean()
		for u := int32(0); u < 300; u++ {
			rowsEqual(t, lz.Row(u), ref.Row(u), "after Clean")
		}
	})

	t.Run("puts them in the clean cache", func(t *testing.T) {
		lz, _ := lazyOver(ops, len(ops)/2, 4096)
		dirty := lz.Dirty()
		lz.Clean()
		for _, u := range dirty {
			require.Containsf(t, lz.cache, u, "row %d", u)
		}
	})
}

func TestLazy_CacheStats(t *testing.T) {
	t.Run("starts at nothing", func(t *testing.T) {
		hit, miss := NewLazy(8, handWeights(), nil, 0).CacheStats()
		assert.Zero(t, hit)
		assert.Zero(t, miss)
	})

	t.Run("counts the backing loads and the cache hits", func(t *testing.T) {
		lz, ref := lazyOver(ops300(), 0, 4096)
		lz.SetBacking(memBacking{ref.Snapshot()})
		lz.Clean()
		lz.Row(7)
		_, miss := lz.CacheStats()
		lz.Row(7)
		hit2, miss2 := lz.CacheStats()
		assert.Equal(t, miss, miss2, "the second read loads nothing")
		assert.Positive(t, hit2)
	})

	t.Run("a dirty row is neither a hit nor a miss", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(0, 1, chSim, 1)
		before, beforeMiss := g.CacheStats()
		g.Row(0)
		hit, miss := g.CacheStats()
		assert.Equal(t, before, hit)
		assert.Equal(t, beforeMiss, miss)
	})
}

func TestLazy_put(t *testing.T) {
	t.Run("evicts the least recently used row past the cache size", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 2)
		g.put(1, &row{})
		g.put(2, &row{})
		g.put(3, &row{})
		assert.Equal(t, 2, g.lru.Len())
		assert.NotContains(t, g.cache, int32(1))
	})

	t.Run("a second put of the same node replaces the row and refreshes it", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 2)
		g.put(1, &row{})
		g.put(2, &row{})
		r := &row{to: []int32{9}}
		g.put(1, r)
		assert.Equal(t, 2, g.lru.Len())
		assert.Same(t, r, g.cache[1].Value.(*cached).r)
		g.put(3, &row{})
		assert.Contains(t, g.cache, int32(1), "node 1 was the most recent, so node 2 goes")
		assert.NotContains(t, g.cache, int32(2))
	})
}

func TestLazy_get(t *testing.T) {
	t.Run("prefers the dirty row", func(t *testing.T) {
		lz, ref := lazyOver(ops300(), 0, 64)
		lz.SetBacking(memBacking{ref.Snapshot()}) // the backing now disagrees with the dirty rows
		u := lz.Dirty()[0]
		assert.Same(t, lz.dirty[u], lz.get(u))
	})

	t.Run("loads a row the backing holds and caches it", func(t *testing.T) {
		_, ref := lazyOver(ops300(), 0, 64)
		lz := NewLazy(32, handWeights(), memBacking{ref.Snapshot()}, 64)
		r := lz.get(7)
		require.NotNil(t, r)
		assert.Equal(t, ref.Row(7).To, r.to)
		assert.Contains(t, lz.cache, int32(7))
	})

	t.Run("copies the row the backing returns", func(t *testing.T) {
		_, ref := lazyOver(ops300(), 0, 64)
		lz := NewLazy(32, handWeights(), memBacking{ref.Snapshot()}, 64)
		r := lz.get(7)
		r.to[0] = -5
		assert.NotEqual(t, int32(-5), ref.Row(7).To[0])
	})

	t.Run("is nil for a node no store holds, and the miss is cached", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 4)
		assert.Nil(t, g.get(9))
		assert.Contains(t, g.cache, int32(9))
	})
}

func TestLazy_Row(t *testing.T) {
	t.Run("is the adjacency with its channel values", func(t *testing.T) {
		r := lazyStar().Row(0)
		assert.Equal(t, []int32{1, 2, 3}, r.To)
		assert.Equal(t, len(chNames), r.C)
	})

	t.Run("is an empty row of the right width for a node without edges", func(t *testing.T) {
		r := lazyStar().Row(9)
		assert.Empty(t, r.To)
		assert.Equal(t, len(chNames), r.C)
	})

	t.Run("holds what the in-RAM graph holds, over the whole history", func(t *testing.T) {
		ops := ops300()
		for _, split := range []int{0, len(ops) / 3, len(ops) * 2 / 3, len(ops)} {
			lz, ref := lazyOver(ops, split, 64)
			for u := int32(0); u < 300; u++ {
				rowsEqual(t, lz.Row(u), ref.Row(u), "split row")
			}
		}
	})
}

func TestLazy_score(t *testing.T) {
	t.Run("is the weighted sum of the channels of that edge", func(t *testing.T) {
		g := lazyStar()
		assert.InDelta(t, 0.6*0.2, g.score(g.get(0), 0), 1e-6)
	})
}

func TestLazy_Weight(t *testing.T) {
	g := lazyStar()

	t.Run("is the affinity of an edge it holds", func(t *testing.T) {
		assert.InDelta(t, 0.6*0.9, g.Weight(0, 3), 1e-6)
	})

	t.Run("is symmetric", func(t *testing.T) {
		assert.Equal(t, g.Weight(0, 3), g.Weight(3, 0))
	})

	t.Run("is zero for an edge it does not hold", func(t *testing.T) {
		assert.Zero(t, g.Weight(1, 2))
		assert.Zero(t, g.Weight(99, 1))
	})
}

func TestLazy_Degree(t *testing.T) {
	t.Run("is the sum of the scores of the row", func(t *testing.T) {
		assert.InDelta(t, 0.6*(0.2+0.5+0.9), lazyStar().Degree(0), 1e-6)
	})

	t.Run("is zero for a node without a row", func(t *testing.T) {
		assert.Zero(t, lazyStar().Degree(9))
	})
}

func TestLazy_Add(t *testing.T) {
	t.Run("adds the edge in both directions", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(2, 5, chSim, 1)
		assert.Equal(t, g.Weight(2, 5), g.Weight(5, 2))
		assert.Equal(t, []int32{5}, g.Row(2).To)
	})

	t.Run("ignores a self loop", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(1, 1, chSim, 1)
		assert.Zero(t, g.NDirty())
	})

	t.Run("accumulates onto the channel of an edge it holds", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(0, 1, chSim, 0.2)
		g.Add(0, 1, chSim, 0.3)
		assert.InDelta(t, 0.5, g.Channels(0, 1)[chSim], 1e-6)
	})

	t.Run("accumulates onto a row that came from the backing store", func(t *testing.T) {
		_, ref := lazyOver(ops300(), 0, 64)
		g := NewLazy(32, handWeights(), memBacking{ref.Snapshot()}, 64)
		v := ref.Row(7).To[0]
		before := g.Channels(7, v)[chSim]
		g.Add(7, v, chSim, 0.25)
		assert.InDelta(t, float64(before)+0.25, g.Channels(7, v)[chSim], 1e-6)
		assert.Equal(t, ref.Row(7).X[chSim], before, "the stored row is untouched")
	})

	t.Run("panics on a channel outside the set", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		assert.PanicsWithValue(t, "affinity: channel out of range", func() { g.Add(0, 1, 99, 1) })
		assert.PanicsWithValue(t, "affinity: channel out of range", func() { g.Add(0, 1, -1, 1) })
	})
}

func TestLazy_addDir(t *testing.T) {
	t.Run("a weaker edge does not displace one of a full row", func(t *testing.T) {
		g := NewLazy(2, handWeights(), nil, 0)
		g.Add(0, 1, chSeq, 1)
		g.Add(0, 2, chSim, 1)
		g.Add(0, 3, chSim, 0.5)
		assert.Zero(t, g.Weight(0, 3))
		assert.NotZero(t, g.Weight(0, 2))
	})

	t.Run("a stronger edge evicts the weakest", func(t *testing.T) {
		g := NewLazy(2, handWeights(), nil, 0)
		g.Add(0, 1, chSeq, 1)
		g.Add(0, 2, chSim, 1)
		g.Add(0, 3, chRef, 4)
		assert.Zero(t, g.Weight(0, 2))
		assert.InDelta(t, 2.0, g.Weight(0, 3), 1e-6)
		assert.NotZero(t, g.Weight(2, 0), "the reverse entry of an evicted edge stays")
	})

	t.Run("the evicting write clears the channels of the slot it takes", func(t *testing.T) {
		g := NewLazy(1, handWeights(), nil, 0)
		g.Add(0, 1, chSim, 1)
		g.Add(0, 1, chUse, 7)
		g.Add(0, 2, chSeq, 1)
		assert.Equal(t, []float32{1, 0, 0, 0}, g.Channels(0, 2))
	})

	t.Run("a new edge that scores zero is ignored by default", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(5, 6, chUse, 1)
		assert.Zero(t, g.Row(5).Len())
	})

	t.Run("KeepZero stores it with its channel value", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.KeepZero = true
		g.Add(5, 6, chUse, 1)
		assert.Zero(t, g.Weight(5, 6))
		assert.Equal(t, float32(1), g.Channels(5, 6)[chUse])
	})

	t.Run("clamps an accumulated channel value at zero", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(0, 1, chSim, 1)
		g.Add(0, 1, chSim, -10)
		assert.Zero(t, g.Channels(0, 1)[chSim])
	})

	t.Run("ignores a new edge of value zero or less", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Add(0, 1, chSim, 0)
		g.Add(0, 1, chSim, -1)
		assert.Zero(t, g.NDirty())
	})

	t.Run("leaves the published row untouched, so a Row stays valid", func(t *testing.T) {
		g := lazyStar()
		held := g.Row(0)
		before := append([]float32(nil), held.X...)
		g.Add(0, 1, chSim, 5)
		assert.Equal(t, before, held.X)
	})
}

func TestLazy_SetRow(t *testing.T) {
	t.Run("installs the row as dirty", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.SetRow(4, []int32{1, 2}, []float32{1, 0, 0, 0, 0, 1, 0, 0})
		assert.Equal(t, []int32{4}, g.Dirty())
		assert.Equal(t, []int32{1, 2}, g.Row(4).To)
		assert.InDelta(t, 0.6, g.Weight(4, 2), 1e-6)
	})

	t.Run("copies the slices it is given", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		to, x := []int32{1}, []float32{1, 0, 0, 0}
		g.SetRow(4, to, x)
		to[0], x[0] = 9, 9
		assert.Equal(t, []int32{1}, g.Row(4).To)
		assert.Equal(t, float32(1), g.Row(4).X[0])
	})

	t.Run("an empty row hides what the backing store holds", func(t *testing.T) {
		_, ref := lazyOver(ops300(), 0, 64)
		g := NewLazy(32, handWeights(), memBacking{ref.Snapshot()}, 64)
		require.NotZero(t, g.Row(7).Len())
		g.SetRow(7, nil, nil)
		assert.Zero(t, g.Row(7).Len())
	})
}

func TestLazy_Spread(t *testing.T) {
	seeds := map[int32]float32{3: 0.5, 200: 0.3, 250: 0.2}

	t.Run("agrees with the in-RAM graph", func(t *testing.T) {
		ops := ops300()
		for _, split := range []int{0, len(ops) / 2, len(ops)} {
			lz, ref := lazyOver(ops, split, 64)
			a := lz.Spread(seeds, 3, 0.5, 16)
			b := ref.Snapshot().Spread(seeds, 3, 0.5, 16)
			require.Lenf(t, a, len(b), "split %d", split)
			for k, v := range a {
				require.InDeltaf(t, b[k], v, 1e-5, "split %d, node %d", split, k)
			}
		}
	})

	t.Run("is reproducible bit for bit", func(t *testing.T) {
		lz, _ := lazyOver(ops300(), 150, 64)
		assert.Equal(t, lz.Spread(seeds, 3, 0.5, 16), lz.Spread(seeds, 3, 0.5, 16))
	})

	t.Run("keeps the seed activation and reaches the neighbours", func(t *testing.T) {
		got := lazyStar().Spread(map[int32]float32{0: 1}, 1, 0.5, 10)
		assert.GreaterOrEqual(t, got[0], float32(1))
		assert.Positive(t, got[3])
	})

	t.Run("keeps at most the requested number of nodes per round", func(t *testing.T) {
		assert.Len(t, lazyStar().Spread(map[int32]float32{0: 1}, 1, 1, 2), 3,
			"the seed plus the two strongest neighbours")
	})

	t.Run("no steps gives the seeds back", func(t *testing.T) {
		assert.Equal(t, map[int32]float32{0: 1}, lazyStar().Spread(map[int32]float32{0: 1}, 0, 0.5, 10))
	})

	t.Run("a seed without edges spreads nothing", func(t *testing.T) {
		assert.Equal(t, map[int32]float32{9: 1}, lazyStar().Spread(map[int32]float32{9: 1}, 2, 0.5, 10))
	})
}

func TestLazy_Channels(t *testing.T) {
	g := lazyStar()

	t.Run("is the channel values of the edge", func(t *testing.T) {
		assert.Equal(t, float32(0.9), g.Channels(0, 3)[chSim])
		assert.Len(t, g.Channels(0, 3), len(chNames))
	})

	t.Run("is nil for an edge it does not hold", func(t *testing.T) {
		assert.Nil(t, g.Channels(1, 2))
		assert.Nil(t, g.Channels(99, 1))
	})

	t.Run("is a copy, so a caller cannot change the row", func(t *testing.T) {
		c := g.Channels(0, 3)
		c[chSim] = 99
		assert.Equal(t, float32(0.9), g.Channels(0, 3)[chSim])
	})
}

func TestLazy_Remove(t *testing.T) {
	t.Run("drops every edge of the node, in both directions", func(t *testing.T) {
		g := lazyStar()
		g.Remove(0)
		assert.Zero(t, g.Row(0).Len())
		for _, u := range []int32{1, 2, 3} {
			assert.Zerof(t, g.Weight(u, 0), "node %d still points to the removed node", u)
		}
	})

	t.Run("reaches the rows of the backing store", func(t *testing.T) {
		_, ref := lazyOver(ops300(), 0, 16)
		g := NewLazy(32, handWeights(), memBacking{ref.Snapshot()}, 16)
		g.KeepZero = true
		victim := int32(100)
		nb := append([]int32(nil), g.Row(victim).To...)
		require.NotEmpty(t, nb)
		g.Remove(victim)
		assert.Zero(t, g.Row(victim).Len())
		for _, n := range nb {
			assert.NotContainsf(t, g.Row(n).To, victim, "node %d", n)
		}
	})

	t.Run("leaves the other edges alone", func(t *testing.T) {
		g := lazyStar()
		g.Add(1, 2, chSim, 0.4)
		g.Remove(0)
		assert.NotZero(t, g.Weight(1, 2))
	})

	t.Run("removing a node without edges changes nothing", func(t *testing.T) {
		g := lazyStar()
		g.Remove(9)
		assert.Equal(t, 3, g.Row(0).Len())
	})

	t.Run("is recorded as an op of its own while tracking", func(t *testing.T) {
		g := lazyStar()
		g.Track(true)
		g.Remove(0)
		assert.Equal(t, []Op{{U: 0, V: -1, Ch: -1}}, g.TakeOps())
	})
}

func TestLazy_Apply(t *testing.T) {
	t.Run("replays an Add", func(t *testing.T) {
		g := NewLazy(8, handWeights(), nil, 0)
		g.Apply(Op{0, 1, chSim, 0.5})
		assert.InDelta(t, 0.3, g.Weight(0, 1), 1e-6)
	})

	t.Run("replays a Remove", func(t *testing.T) {
		g := lazyStar()
		g.Apply(Op{U: 0, V: -1, Ch: -1})
		assert.Zero(t, g.Row(0).Len())
	})

	t.Run("a replay of the record reproduces every dirty row", func(t *testing.T) {
		ops := ops300()
		base := New(32, handWeights())
		base.KeepZero = true
		for _, o := range ops[:len(ops)/2] {
			base.Add(o.u, o.v, o.ch, o.x)
		}
		snap := base.Snapshot()
		live := NewLazy(32, handWeights(), memBacking{snap}, 128)
		live.KeepZero = true
		live.Track(true)
		for _, o := range ops[len(ops)/2:] {
			live.Add(o.u, o.v, o.ch, o.x)
		}
		live.Remove(100)
		live.Add(3, 150, chSeq, 1)

		re := NewLazy(32, handWeights(), memBacking{snap}, 8) // a tiny cache: evictions change nothing
		re.KeepZero = true
		for _, o := range live.TakeOps() {
			re.Apply(o)
		}
		require.Equal(t, live.Dirty(), re.Dirty())
		for _, u := range live.Dirty() {
			rowsEqual(t, live.Row(u), re.Row(u), "replayed row")
		}
	})
}

func TestLazy_SetWeights(t *testing.T) {
	t.Run("re-scores every edge at once", func(t *testing.T) {
		g := lazyStar()
		before := g.Weight(0, 3)
		g.SetWeights(Weights{Version: 1, Names: chNames, W: []float64{1, 1.2, 0.5, 0}})
		assert.InDelta(t, 2*float64(before), float64(g.Weight(0, 3)), 1e-6)
	})

	t.Run("touches no stored channel value", func(t *testing.T) {
		g := lazyStar()
		before := g.Channels(0, 3)
		g.SetWeights(Weights{Version: 1, Names: chNames, W: []float64{2, 2, 2, 2}})
		assert.Equal(t, before, g.Channels(0, 3))
	})

	t.Run("makes no row dirty", func(t *testing.T) {
		lz, _ := lazyOver(ops300(), 300, 64)
		before := lz.Dirty()
		lz.SetWeights(Weights{Version: 1, Names: chNames, W: []float64{2, 2, 2, 2}})
		assert.Equal(t, before, lz.Dirty())
	})

	t.Run("panics on a channel count mismatch", func(t *testing.T) {
		g := lazyStar()
		assert.PanicsWithValue(t, "affinity: channel count mismatch", func() {
			g.SetWeights(Weights{Names: []string{"a"}, W: []float64{1}})
		})
	})
}

func TestLazy_ChannelSum(t *testing.T) {
	t.Run("totals the channel over the rows it is given", func(t *testing.T) {
		g := lazyStar()
		assert.InDelta(t, 0.2+0.5+0.9, g.ChannelSum(chSim, []int32{0}), 1e-6)
	})

	t.Run("counts both directions when both ends are listed", func(t *testing.T) {
		g := lazyStar()
		assert.InDelta(t, 2*(0.2+0.5+0.9), g.ChannelSum(chSim, []int32{0, 1, 2, 3}), 1e-6)
	})

	t.Run("is zero for a channel nothing was written to", func(t *testing.T) {
		assert.Zero(t, lazyStar().ChannelSum(chRef, []int32{0, 1, 2, 3}))
	})

	t.Run("is zero for nodes without edges", func(t *testing.T) {
		assert.Zero(t, lazyStar().ChannelSum(chSim, []int32{9, 10}))
	})
}
