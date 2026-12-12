package chunkstore

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStore_maintain(t *testing.T) {
	t.Run("a pinned chunk survives eviction pressure", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 3, 2, 32, 4096, 0, 0)
		m := testModel(g, "pinned")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 5, 512)
		k := PrefixKeys(m.FP, toks[:512])[0]
		require.NoError(t, s.Pin(k, TierHost))
		s.cfg.MaxDiskBytes = 1
		s.maintain()
		assert.NotNil(t, s.ix.get(k), "the pinned chunk is exempt")
	})

	t.Run("without a disk budget nothing is evicted", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "nobudget")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		putSeq(t, s, m, 1, 1024)
		s.maintain()
		assert.Zero(t, s.Stats().Evicted)
	})
}

func TestStore_evict(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)

	t.Run("removes the chunk from the index and the live bytes", func(t *testing.T) {
		m := testModel(g, "evict")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		live := s.Stats().LiveBytes
		e := s.ix.get(PrefixKeys(m.FP, toks[:512])[0])
		require.NotNil(t, e)
		s.evict(e)
		assert.Nil(t, s.ix.get(e.Key))
		assert.Less(t, s.Stats().LiveBytes, live)
		assert.Equal(t, int64(1), s.Stats().Evicted)
	})

	t.Run("the state record goes with it", func(t *testing.T) {
		m := testModel(g, "evictstate")
		m.Hybrid = true
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(2, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: []byte("state")}))
		keys := PrefixKeys(m.FP, toks[:512])
		live := s.Stats().LiveBytes
		s.evict(s.ix.get(keys[1]))
		assert.Less(t, s.Stats().LiveBytes, live)
		_, err := s.LoadState(ChunkHit{Key: keys[1]})
		assert.Error(t, err)
	})

	t.Run("the host tier forgets its blocks", func(t *testing.T) {
		m := testModel(g, "evicthost")
		s := openTest(t, t.TempDir(), func(c *Config) { c.HostBudgetBytes = 8 << 20 })
		defer s.Close()
		toks := putSeq(t, s, m, 3, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		loadAll(t, s, m, pm.Hits, NewRegionBuffer(g), LoadOpts{})
		k := pm.Hits[0].Key
		require.Positive(t, s.host.resident(k))
		s.evict(s.ix.get(k))
		assert.Zero(t, s.host.resident(k))
	})

	t.Run("evicting twice counts once", func(t *testing.T) {
		m := testModel(g, "evicttwice")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 4, 512)
		e := s.ix.get(PrefixKeys(m.FP, toks[:512])[0])
		s.evict(e)
		s.evict(e)
		assert.Equal(t, int64(1), s.Stats().Evicted)
	})
}

func TestStore_evictToBudget(t *testing.T) {
	t.Run("keeps the disk budget, evicts leaves first and spares the hot chain", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 4, 2, 64, 4096, 0, 0)
		m := testModel(g, "budget")
		perChunk := int64(2*4*2*256*g.VecBytes(0)) + 4096*3
		s := openTest(t, t.TempDir(), func(c *Config) {
			c.MaxDiskBytes = 20 * perChunk
			c.SegmentBytes = 1 << 20
		})
		defer s.Close()

		hot := putSeq(t, s, m, 1, 1024)
		for i := 0; i < 5; i++ {
			pm := s.LookupPrefix(m, hot, len(hot)-1)
			loadAll(t, s, m, pm.Hits, NewRegionBuffer(g), LoadOpts{})
		}
		var cold [][]int32
		for i := 0; i < 8; i++ {
			cold = append(cold, putSeq(t, s, m, int64(100+i), 1024))
		}

		st := s.Stats()
		assert.LessOrEqual(t, st.LiveBytes, 20*perChunk)
		assert.Positive(t, st.Evicted)
		assert.Equal(t, 1024, s.LookupPrefix(m, hot, len(hot)-1).Tokens, "the hot prefix stayed")

		// Every stored chain must be intact from the front: a hole behind an
		// evicted chunk would orphan everything after it, since a lookup walks
		// the chain from position 0.
		for ci, c := range cold {
			missing := false
			for i, k := range PrefixKeys(m.FP, c[:1024]) {
				e := s.ix.get(k)
				if e == nil {
					missing = true
				} else {
					require.Falsef(t, missing, "chain %d: chunk %d is an orphan behind an evicted one", ci, i)
				}
			}
		}
	})

	t.Run("a budget nothing can satisfy stops rather than loop", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "tiny")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		for _, k := range PrefixKeys(m.FP, toks[:512]) {
			require.NoError(t, s.Pin(k, TierDisk))
		}
		s.cfg.MaxDiskBytes = 1
		done := make(chan struct{})
		go func() { s.evictToBudget(); close(done) }()
		select {
		case <-done:
		case <-time.After(10 * time.Second):
			t.Fatal("evictToBudget did not return")
		}
		assert.Zero(t, s.Stats().Evicted)
	})
}

func TestStore_Compact(t *testing.T) {
	t.Run("reclaims the segments the evicted chunks left behind", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 3, 2, 64, 4096, 0, 0)
		m := testModel(g, "gc")
		s := openTest(t, t.TempDir(), func(c *Config) { c.SegmentBytes = 256 << 10 })
		defer s.Close()
		var keep []int32
		var keepSrc *RegionBuffer
		var all [][]int32
		for i := 0; i < 12; i++ {
			toks := randTokens(int64(i+10), 520)
			src := NewRegionBuffer(g)
			fillRegion(src, toks, 520)
			require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
			all = append(all, toks)
			if i == 5 {
				keep, keepSrc = toks, src
			}
		}
		for i, toks := range all {
			if i == 5 {
				continue
			}
			for _, k := range PrefixKeys(m.FP, toks[:512]) {
				if e := s.ix.get(k); e != nil {
					s.evict(e)
				}
			}
		}

		before := s.log.Stats().DiskBytes
		n, err := s.Compact(0.5)
		require.NoError(t, err)
		assert.Positive(t, n)
		assert.Less(t, s.log.Stats().DiskBytes, before)
		assert.Equal(t, int64(n), s.Stats().Compacted)

		pm := s.LookupPrefix(m, keep, 519)
		require.Equal(t, 512, pm.Tokens, "the kept chain survived the compaction")
		dst := NewRegionBuffer(g)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, keepSrc, dst, 0, 512, func(int) (int, int) { return 0, 512 })
	})

	t.Run("a store with nothing dead reclaims nothing", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "nodead")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		putSeq(t, s, m, 1, 512)
		n, err := s.Compact(0.5)
		require.NoError(t, err)
		assert.Zero(t, n)
	})

	t.Run("an empty store reclaims nothing", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		n, err := s.Compact(0.5)
		require.NoError(t, err)
		assert.Zero(t, n)
	})
}

func TestStore_compact(t *testing.T) {
	t.Run("swallows the error, as the maintenance pass must not fail a write", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		assert.NotPanics(t, func() { s.compact(0.5) })
	})
}

func TestStore_compactErr(t *testing.T) {
	t.Run("a relocated chunk is still findable at its new place", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "reloc")
		s := openTest(t, t.TempDir(), func(c *Config) { c.SegmentBytes = 200 << 10 })
		defer s.Close()
		keep := randTokens(1, 600)
		keepSrc := NewRegionBuffer(g)
		fillRegion(keepSrc, keep, 600)
		require.NoError(t, s.Put(m, keep, keepSrc, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))

		src := NewRegionBuffer(g)
		for i := 0; i < 10; i++ {
			j := randTokens(int64(200+i), 520)
			fillRegion(src, j, 520)
			require.NoError(t, s.Put(m, j, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
			for _, k := range PrefixKeys(m.FP, j[:512]) {
				if e := s.ix.get(k); e != nil {
					s.evict(e)
				}
			}
		}
		n, err := s.compactErr(0.9)
		require.NoError(t, err)
		require.Positive(t, n)
		// Wherever the record ended up, the index points at it and the data is
		// the data: a relocation that lost the link would fail the load.
		pm := s.LookupPrefix(m, keep, 599)
		require.Equal(t, 512, pm.Tokens)
		dst := NewRegionBuffer(g)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, keepSrc, dst, 0, 512, func(int) (int, int) { return 0, 512 })
	})
}
