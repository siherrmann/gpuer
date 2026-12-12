package chunkstore

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStore_Put(t *testing.T) {
	g := testGeom(QuantFP32, 0, 3, 2, 32, 4096, 0, 0)
	m := testModel(g, "put")

	t.Run("stores the chunks of a prefix span", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		assert.Equal(t, 2, s.Stats().Chunks)
		assert.Equal(t, 512, s.LookupPrefix(m, toks, 599).Tokens)
	})

	t.Run("stores a free chunk at the position it was computed", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		doc := randTokens(2, 300)
		src := NewRegionBuffer(g)
		fillRegion(src, doc, 300)
		require.NoError(t, s.Put(m, doc, src, Span{0, 300}, KindFree, PutOpts{Sync: true}))
		got := s.LookupFree(m, doc, [][2]int{{0, 300}})
		require.Len(t, got, 1)
		assert.Equal(t, KindFree, got[0].Kind)
	})

	t.Run("a chunk that is already stored is not stored again", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(3, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		bytes := s.Stats().PutBytes
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		assert.Equal(t, bytes, s.Stats().PutBytes, "nothing more was written")
		assert.Positive(t, s.Stats().PutDup)
	})

	t.Run("a free chunk that is already stored is not stored again", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		doc := randTokens(4, 300)
		src := NewRegionBuffer(g)
		fillRegion(src, doc, 300)
		require.NoError(t, s.Put(m, doc, src, Span{0, 300}, KindFree, PutOpts{Sync: true}))
		require.NoError(t, s.Put(m, doc, src, Span{0, 300}, KindFree, PutOpts{Sync: true}))
		assert.Positive(t, s.Stats().PutDup)
	})

	t.Run("refuses a prefix span that is not chunk aligned", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(5, 600)
		src := NewRegionBuffer(g)
		for _, sp := range []Span{{1, 512}, {0, 500}, {512, 512}, {0, 1024}} {
			require.Errorf(t, s.Put(m, toks, src, sp, KindPrefix, PutOpts{Sync: true}), "span %+v", sp)
		}
	})

	t.Run("refuses a free span that does not cover its tokens", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		doc := randTokens(6, 100)
		src := NewRegionBuffer(g)
		for _, sp := range []Span{{0, 99}, {-1, 99}} {
			require.Errorf(t, s.Put(m, doc, src, sp, KindFree, PutOpts{Sync: true}), "span %+v", sp)
		}
		require.Error(t, s.Put(m, nil, src, Span{0, 0}, KindFree, PutOpts{Sync: true}))
	})

	t.Run("refuses a kind it does not know", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		src := NewRegionBuffer(g)
		assert.ErrorContains(t, s.Put(m, randTokens(7, 300), src, Span{0, 300}, 99, PutOpts{Sync: true}), "bad chunk kind")
	})

	t.Run("refuses a geometry the store cannot use", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		bad := testModel(&Geometry{}, "bad")
		assert.Error(t, s.Put(bad, randTokens(8, 300), NewRegionBuffer(g), Span{0, 300}, KindFree, PutOpts{Sync: true}))
	})

	t.Run("a closed store stores nothing", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		require.NoError(t, s.Close())
		assert.ErrorContains(t, s.Put(m, randTokens(9, 300), NewRegionBuffer(g), Span{0, 300}, KindFree, PutOpts{}), "closed")
	})

	t.Run("a ring layer stores only the positions its ring still holds", func(t *testing.T) {
		rg := testGeom(QuantFP32, 1, 1, 2, 32, 4096, 512, 256)
		rm := testModel(rg, "ring")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(10, 1100)
		src := NewRegionBuffer(rg)
		fillRegion(src, toks, 1100)
		require.NoError(t, s.Put(rm, toks, src, Span{0, 1024}, KindPrefix, PutOpts{Written: 1100, Sync: true}))
		keys := PrefixKeys(rm.FP, toks[:1024])
		e := s.ix.get(keys[0])
		require.NotNil(t, e)
		assert.Equal(t, int32(1100-512), e.RingFrom, "the ring had dropped everything older")
	})

	t.Run("without ring layers the stored ring position is zero", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(11, 1100)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1100)
		require.NoError(t, s.Put(m, toks, src, Span{0, 1024}, KindPrefix, PutOpts{Written: 1100, Sync: true}))
		e := s.ix.get(PrefixKeys(m.FP, toks[:1024])[0])
		require.NotNil(t, e)
		assert.Zero(t, e.RingFrom)
	})

	t.Run("a write-behind put is visible after a flush", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(12, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{}))
		require.NoError(t, s.Flush())
		assert.Equal(t, 512, s.LookupPrefix(m, toks, 599).Tokens)
	})
}

func TestRfFor(t *testing.T) {
	t.Run("is the ring position of a model with rings", func(t *testing.T) {
		g := testGeom(QuantFP32, 1, 1, 2, 32, 4096, 512, 256)
		assert.Equal(t, 100, rfFor(g, 100))
	})

	t.Run("is nothing for a model without them", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		assert.Zero(t, rfFor(g, 100))
	})
}

func BenchmarkStore_Put(b *testing.B) {
	g := gemmaGeom()
	m := testModel(g, "benchput")
	toks := randTokens(2, 2600)
	src := NewRegionBuffer(g)
	fillRegion(src, toks, 2600)
	s := openTest(b, b.TempDir(), nil)
	defer s.Close()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		t2 := append([]int32(nil), toks...)
		t2[0] = int32(i + 1) // a new chain every iteration
		if err := s.Put(m, t2, src, Span{0, 2560}, KindPrefix, PutOpts{Written: 2600, Sync: true}); err != nil {
			b.Fatal(err)
		}
	}
	b.SetBytes(int64(s.Stats().PutBytes) / int64(b.N))
}
