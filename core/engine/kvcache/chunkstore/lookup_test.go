package chunkstore

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStore_LookupPrefix(t *testing.T) {
	t.Run("finds the stored prefix of a prompt, for every KV format", func(t *testing.T) {
		for _, quant := range []string{QuantFP32, QuantQ8_0, QuantQ4_1} {
			g := testGeom(quant, 0, 6, 2, 64, 4096, 0, 0)
			m := testModel(g, "lin")
			toks := randTokens(1, 1100)
			src := NewRegionBuffer(g)
			fillRegion(src, toks, 1100)
			s := openTest(t, t.TempDir(), nil)
			require.NoError(t, s.Put(m, toks, src, Span{0, 1024}, KindPrefix, PutOpts{Written: 1100, Sync: true}))

			pm := s.LookupPrefix(m, toks, len(toks)-1)
			require.Equalf(t, 1024, pm.Tokens, "format %q", quant)
			require.Lenf(t, pm.Hits, 4, "format %q", quant)
			assert.Equal(t, 4, pm.Chained)
			assert.False(t, pm.Rejected)

			dst := NewRegionBuffer(g)
			loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
			equalPositions(t, src, dst, 0, 1024, func(int) (int, int) { return 0, 1024 })
			require.NoError(t, s.Close())
		}
	})

	t.Run("an edit matches only the chunks before it", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 4, 2, 32, 4096, 0, 0)
		m := testModel(g, "edit")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 1024)
		edit := append([]int32(nil), toks...)
		edit[600]++
		assert.Equal(t, 512, s.LookupPrefix(m, edit, len(edit)-1).Tokens)
	})

	t.Run("a longer prompt with the same prefix matches it", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 4, 2, 32, 4096, 0, 0)
		m := testModel(g, "longer")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 1024)
		other := append(append([]int32(nil), toks[:1024]...), randTokens(9, 50)...)
		assert.Equal(t, 1024, s.LookupPrefix(m, other, len(other)-1).Tokens)
	})

	t.Run("another model fingerprint matches nothing", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 4, 2, 32, 4096, 0, 0)
		m := testModel(g, "mine")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 1024)
		assert.Zero(t, s.LookupPrefix(testModel(g, "other"), toks, len(toks)-1).Tokens)
	})

	t.Run("a prompt under one chunk matches nothing", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "short")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		putSeq(t, s, m, 1, 512)
		assert.Zero(t, s.LookupPrefix(m, randTokens(1, 10), 9).Tokens)
	})

	t.Run("a model without a geometry matches nothing", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "nogeom")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		m.Geom = nil
		assert.Zero(t, s.LookupPrefix(m, toks, len(toks)-1).Tokens)
	})

	t.Run("maxTokens bounds what is considered", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 4, 2, 32, 4096, 0, 0)
		m := testModel(g, "bound")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 1024)
		assert.Equal(t, 512, s.LookupPrefix(m, toks, 600).Tokens)
	})

	t.Run("a slow disk makes recompute win, a fast one makes the load win", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 4, 2, 64, 4096, 0, 0)
		m := testModel(g, "admit")
		toks := randTokens(7, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)

		s := openTest(t, t.TempDir(), func(c *Config) { c.GPUFlops = 1e15; c.DiskBps = 1e3 })
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		pm := s.LookupPrefix(m, toks, 599)
		assert.Zero(t, pm.Tokens)
		assert.True(t, pm.Rejected)
		assert.Equal(t, 2, pm.Chained, "the chunks are there, the rule refused them")
		dir := s.cfg.Dir
		require.NoError(t, s.Close())

		s = openTest(t, dir, func(c *Config) { c.GPUFlops = 1e12; c.DiskBps = 3e9 })
		defer s.Close()
		assert.Equal(t, 512, s.LookupPrefix(m, toks, 599).Tokens)

		// an observed prefill speed calibrates C_GPU and flips the decision back
		s.ObservePrefill(m, 0, 512, 10*time.Microsecond)
		s.ObservePrefill(m, 0, 512, 10*time.Microsecond)
		assert.Zero(t, s.LookupPrefix(m, toks, 599).Tokens)
		assert.Positive(t, s.Stats().AdmissionRejected)
	})

	t.Run("a hybrid prefix resumes only at a state checkpoint", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "hybrid")
		m.Hybrid = true
		toks := randTokens(8, 1100)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1100)
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, 768}, KindPrefix, PutOpts{Sync: true}))
		assert.Zero(t, s.LookupPrefix(m, toks, 1099).Tokens, "no checkpoint anywhere")

		state := make([]byte, 100000)
		for i := range state {
			state[i] = byte(i * 7)
		}
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: state}))
		pm := s.LookupPrefix(m, toks, 1099)
		require.Equal(t, 512, pm.Tokens, "the checkpointed chunk is where it can resume")
		got, err := s.LoadState(pm.Hits[len(pm.Hits)-1])
		require.NoError(t, err)
		assert.Equal(t, state, got)
	})

	t.Run("the first load puts the chunk in the host tier", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 4, 2, 64, 4096, 0, 0)
		m := testModel(g, "host")
		toks := randTokens(9, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		s := openTest(t, t.TempDir(), func(c *Config) { c.HostBudgetBytes = 64 << 20 })
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))

		pm := s.LookupPrefix(m, toks, 599)
		require.Equal(t, TierDisk, pm.Hits[0].Tier)
		first := loadAll(t, s, m, pm.Hits, NewRegionBuffer(g), LoadOpts{})

		pm = s.LookupPrefix(m, toks, 599)
		require.Equal(t, TierHost, pm.Hits[0].Tier)
		dst := NewRegionBuffer(g)
		second := loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		assert.Positive(t, first.BytesRead)
		assert.Zero(t, second.BytesRead, "the second load touches no disk")
		assert.Positive(t, second.BytesHost)
		equalPositions(t, src, dst, 0, 512, func(int) (int, int) { return 0, 512 })
	})
}

func TestStore_resumable(t *testing.T) {
	t.Run("a model without ring layers always resumes", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "lin")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 1024)
		assert.Equal(t, 1024, s.LookupPrefix(m, toks, len(toks)-1).Tokens)
	})

	t.Run("ring layers that hold the resume window resume", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 2, 2, 2, 64, 4096, 1536, 512)
		m := testModel(g, "ring")
		toks := randTokens(3, 1300)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1300)
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, 1280}, KindPrefix, PutOpts{Sync: true}))
		assert.Equal(t, 1280, s.LookupPrefix(m, toks, 1299).Tokens)
	})

	t.Run("a chunk whose ring data is gone cuts the match", func(t *testing.T) {
		g := testGeom(QuantFP32, 1, 1, 2, 32, 4096, 512, 256)
		m := testModel(g, "lostring")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 1024)
		require.Equal(t, 1024, s.LookupPrefix(m, toks, len(toks)-1).Tokens)

		// The last chunk now claims to hold no position before its end, so
		// resuming at 1024 is out. Nor does a shorter prefix help: the chunks
		// before it were stored out of one prefill whose ring had already
		// dropped their positions, so nothing resumes at all.
		keys := PrefixKeys(m.FP, toks[:1024])
		last := *s.ix.get(keys[len(keys)-1])
		last.RingFrom = 1024
		s.ix.put(&last)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		assert.Zero(t, pm.Tokens)
		assert.Equal(t, 4, pm.Chained, "the chunks are all there")
	})
}

func TestStore_hitOf(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
	m := testModel(g, "hit")

	t.Run("describes the chunk and where it goes", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		require.Len(t, pm.Hits, 2)
		h := pm.Hits[1]
		assert.Equal(t, KindPrefix, h.Kind)
		assert.Equal(t, ChunkTokens, h.Start)
		assert.Equal(t, ChunkTokens, h.Tokens)
		assert.Equal(t, ChunkTokens, h.StoredStart, "an exact chunk was computed where it sits")
		assert.Positive(t, h.Bytes)
		assert.True(t, h.Admit)
		assert.False(t, h.HasState)
	})

	t.Run("a chunk mostly resident in RAM is a host hit", func(t *testing.T) {
		s := openTest(t, t.TempDir(), func(c *Config) { c.HostBudgetBytes = 8 << 20 })
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		loadAll(t, s, m, pm.Hits, NewRegionBuffer(g), LoadOpts{})
		assert.Equal(t, TierHost, s.LookupPrefix(m, toks, len(toks)-1).Hits[0].Tier)
	})

	t.Run("a chunk with a checkpoint says so", func(t *testing.T) {
		hm := testModel(g, "state")
		hm.Hybrid = true
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(hm, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: []byte("x")}))
		pm := s.LookupPrefix(hm, toks, 599)
		require.NotEmpty(t, pm.Hits)
		assert.True(t, pm.Hits[len(pm.Hits)-1].HasState)
	})
}

func TestStore_LookupFree(t *testing.T) {
	g := testGeom(QuantFP32, 0, 3, 2, 32, 4096, 0, 0)
	m := testModel(g, "free")

	// withDoc stores a free chunk of 300 tokens and returns it.
	withDoc := func(t *testing.T) (*Store, []int32) {
		t.Helper()
		s := openTest(t, t.TempDir(), nil)
		t.Cleanup(func() { s.Close() })
		doc := randTokens(77, 300)
		src := NewRegionBuffer(g)
		fillRegion(src, doc, 300)
		require.NoError(t, s.Put(m, doc, src, Span{0, 300}, KindFree, PutOpts{Sync: true}))
		return s, doc
	}

	t.Run("finds a stored span wherever it sits in the prompt", func(t *testing.T) {
		s, doc := withDoc(t)
		prompt := append(randTokens(1, 512), doc...)
		got := s.LookupFree(m, prompt, [][2]int{{512, 812}})
		require.Len(t, got, 1)
		assert.Equal(t, KindFree, got[0].Kind)
		assert.Equal(t, 512, got[0].Start)
		assert.Equal(t, 300, got[0].Tokens)
		assert.Zero(t, got[0].StoredStart, "a free chunk was computed at position 0")
	})

	t.Run("a span the store does not hold is not a hit", func(t *testing.T) {
		s, doc := withDoc(t)
		prompt := append(randTokens(1, 512), doc...)
		assert.Empty(t, s.LookupFree(m, prompt, [][2]int{{0, 300}}))
	})

	t.Run("a span of a different length is not a hit", func(t *testing.T) {
		s, doc := withDoc(t)
		prompt := append(randTokens(1, 512), doc...)
		assert.Empty(t, s.LookupFree(m, prompt, [][2]int{{512, 811}}))
	})

	t.Run("spans outside the prompt are skipped", func(t *testing.T) {
		s, doc := withDoc(t)
		assert.Empty(t, s.LookupFree(m, doc, [][2]int{{5, 5}, {0, 10000}}))
	})

	t.Run("without spans it chunks the prompt itself", func(t *testing.T) {
		s, doc := withDoc(t)
		assert.NotPanics(t, func() { s.LookupFree(m, doc, nil) })
	})

	t.Run("an exact chunk is not a free hit", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		assert.Empty(t, s.LookupFree(m, toks, [][2]int{{0, ChunkTokens}}))
	})
}

func TestStore_Lookup(t *testing.T) {
	g := testGeom(QuantFP32, 0, 3, 2, 32, 4096, 0, 0)

	t.Run("the exact mode returns the prefix only", func(t *testing.T) {
		m := testModel(g, "modes")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		prefix := putSeq(t, s, m, 5, 512)
		hits := s.Lookup(m, prefix, ModeExact)
		require.Len(t, hits, 2)
		assert.Equal(t, KindPrefix, hits[0].Kind)
	})

	t.Run("free reuse needs the model's rotary parameters", func(t *testing.T) {
		m := testModel(g, "modes")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		prefix := putSeq(t, s, m, 5, 512)
		doc := randTokens(77, 300)
		src := NewRegionBuffer(g)
		fillRegion(src, doc, 300)
		require.NoError(t, s.Put(m, doc, src, Span{0, 300}, KindFree, PutOpts{Sync: true}))
		prompt := append(append([]int32(nil), prefix[:512]...), doc...)

		m.RopeFor = nil
		assert.Len(t, s.Lookup(m, prompt, ModeBoth), 2, "without it only the exact prefix is reused")
	})

	t.Run("a free hit inside the exact prefix is dropped", func(t *testing.T) {
		m := testModel(g, "overlap")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 5, 512)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 522)
		// the same tokens also stored as a free chunk, inside the exact prefix
		require.NoError(t, s.Put(m, toks[:ChunkTokens], src, Span{0, ChunkTokens}, KindFree, PutOpts{Sync: true}))
		for _, h := range s.Lookup(m, toks, ModeBoth) {
			if h.Kind == KindFree {
				require.GreaterOrEqualf(t, h.Start, 512, "a free hit under the prefix was kept")
			}
		}
	})

	t.Run("a store with nothing in it returns nothing", func(t *testing.T) {
		m := testModel(g, "empty")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		assert.Empty(t, s.Lookup(m, randTokens(1, 600), ModeBoth))
	})
}

func BenchmarkStore_LookupPrefix(b *testing.B) {
	s, m, toks, _ := benchStore(b, 5400)
	defer s.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = s.LookupPrefix(m, toks, len(toks)-1)
	}
}
