package chunkstore

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// linStore stores a prefix of n tokens over a linear-only geometry and returns
// the store, the model, the tokens and the source region.
func linStore(t *testing.T, quant string, layers, n int) (*Store, ModelID, []int32, *RegionBuffer) {
	t.Helper()
	g := testGeom(quant, 0, layers, 2, 64, 4096, 0, 0)
	m := testModel(g, "load")
	s := openTest(t, t.TempDir(), nil)
	t.Cleanup(func() { s.Close() })
	toks := randTokens(21, n+10)
	src := NewRegionBuffer(g)
	fillRegion(src, toks, n+10)
	require.NoError(t, s.Put(m, toks, src, Span{0, n}, KindPrefix, PutOpts{Written: n + 10, Sync: true}))
	return s, m, toks, src
}

func TestStore_Load(t *testing.T) {
	t.Run("installs every position of every layer", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 4, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		r := loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, src, dst, 0, 768, func(int) (int, int) { return 0, 768 })
		assert.Equal(t, 3, r.Chunks)
		assert.Equal(t, 768, r.Tokens)
		assert.Positive(t, r.BytesRead)
		assert.Positive(t, r.BytesWritten)
	})

	t.Run("refuses a geometry it cannot use", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		bad := m
		bad.Geom = &Geometry{}
		_, err := s.Load(context.Background(), bad, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		assert.Error(t, err)
	})

	t.Run("refuses a chunk that is gone", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		for _, h := range pm.Hits {
			s.evict(s.ix.get(h.Key))
		}
		_, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		assert.ErrorContains(t, err, "is gone")
	})

	t.Run("a nil context is the background one", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(nil, m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{}) //nolint:staticcheck // SA1012: the nil context is the case
		require.NoError(t, err)
		assert.NoError(t, h.Wait())
	})

	t.Run("the load counts as a hit on its chunks", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		before := s.ix.get(pm.Hits[0].Key).Hits
		loadAll(t, s, m, pm.Hits, NewRegionBuffer(m.Geom), LoadOpts{})
		assert.Greater(t, s.ix.get(pm.Hits[0].Key).Hits, before)
	})

	t.Run("a damaged block is reported, not installed", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 3, 2, 64, 4096, 0, 0)
		m := testModel(g, "corrupt")
		toks := randTokens(5, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		require.NoError(t, s.Close())

		p := filepath.Join(dir, segName0())
		data, err := os.ReadFile(p)
		require.NoError(t, err)
		data[8192+100] ^= 0xff
		require.NoError(t, os.WriteFile(p, data, 0o644))

		again := openTest(t, dir, nil)
		defer again.Close()
		pm := again.LookupPrefix(m, toks, 599)
		h, err := again.Load(context.Background(), m, pm.Hits, NewRegionBuffer(g), 0, LoadOpts{})
		require.NoError(t, err)
		assert.ErrorIs(t, h.Wait(), ErrCorrupt)
		assert.Positive(t, again.Stats().Corrupt)
	})

	t.Run("loading nothing is a handle that finishes at once", func(t *testing.T) {
		s, m, _, _ := linStore(t, QuantFP32, 2, 512)
		h, err := s.Load(context.Background(), m, nil, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		assert.Zero(t, h.Result().Chunks)
	})
}

func TestLoadHandle_layerRange(t *testing.T) {
	t.Run("a linear layer installs the whole chunk", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, src, dst, 0, 512, func(int) (int, int) { return 0, 512 })
	})

	t.Run("FromPos skips the positions the destination already holds", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{FromPos: 256})
		equalPositions(t, src, dst, 256, 512, func(int) (int, int) { return 256, 512 })
		// the skipped half was never written
		vb := m.Geom.VecBytes(0)
		got := make([]byte, vb)
		require.NoError(t, dst.ReadKV(0, PlaneK, 0, 0, 1, got))
		assert.Equal(t, make([]byte, vb), got)
	})

	t.Run("a ring layer installs only the resume window", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 2, 2, 2, 64, 4096, 1536, 512)
		m := testModel(g, "ring")
		toks := randTokens(3, 1300)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1300)
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, 1280}, KindPrefix, PutOpts{Sync: true}))
		pm := s.LookupPrefix(m, toks, 1299)
		dst := NewRegionBuffer(g)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, src, dst, 0, 1280, func(l int) (int, int) {
			if g.Layers[l].Ring {
				return 1280 - 512, 1280
			}
			return 0, 1280
		})
	})

	t.Run("ResumeAt moves the window the ring layers install", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 1, 1, 2, 64, 4096, 1536, 256)
		m := testModel(g, "resumeat")
		toks := randTokens(4, 1300)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1300)
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, 1280}, KindPrefix, PutOpts{Sync: true}))
		pm := s.LookupPrefix(m, toks, 1299)
		dst := NewRegionBuffer(g)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{ResumeAt: 1280})
		equalPositions(t, src, dst, 1280-256, 1280, func(l int) (int, int) {
			if g.Layers[l].Ring {
				return 1280 - 256, 1280
			}
			return 0, 1280
		})
	})
}

func TestLoadHandle_fetchAll(t *testing.T) {
	t.Run("a narrow read-ahead window still installs everything", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 6, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{Window: 1})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		equalPositions(t, src, dst, 0, 768, func(int) (int, int) { return 0, 768 })
	})

	t.Run("a cancelled context stops the reads", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantQ8_0, 6, 1024)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		ctx, cancel := context.WithCancel(context.Background())
		h, err := s.Load(ctx, m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{Window: 1})
		require.NoError(t, err)
		cancel()
		h.Cancel()
		assert.Zero(t, s.loadsActive.Load())
	})
}

func TestLoadHandle_fetchLayer(t *testing.T) {
	t.Run("every layer arrives with its own data", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 4, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{Window: 2})
		require.NoError(t, err)
		for l := range m.Geom.Layers {
			require.NoErrorf(t, h.WaitLayer(l), "layer %d", l)
			equalPositions(t, src, dst, 0, 512, func(x int) (int, int) {
				if x > l {
					return 0, 0 // not installed yet
				}
				return 0, 512
			})
		}
	})
}

func TestBlockIndex(t *testing.T) {
	g := testGeom(QuantFP32, 0, 3, 2, 32, 4096, 0, 0)
	blocks, _ := Layout(g, 0, 100, 0, 0)

	t.Run("finds the block of a layer", func(t *testing.T) {
		for i, b := range blocks {
			require.Equalf(t, i, blockIndex(blocks, b.Layer), "layer %d", b.Layer)
		}
	})

	t.Run("is -1 for a layer without a block", func(t *testing.T) {
		assert.Equal(t, -1, blockIndex(blocks, 99))
		assert.Equal(t, -1, blockIndex(nil, 0))
	})
}

func TestLoadHandle_checkBlock(t *testing.T) {
	t.Run("a block that matches its checksum is accepted", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantQ8_0, 3, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		require.NoError(t, err)
		assert.NoError(t, h.Wait())
	})

	t.Run("a block whose shape disagrees with the geometry is corruption", func(t *testing.T) {
		// The header records the heads and the head dim of every block; a model
		// whose geometry says otherwise must not read the bytes as its own.
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "shape")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(31, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))

		wide := testGeom(QuantFP32, 0, 2, 4, 32, 4096, 0, 0)
		wm := m
		wm.Geom = wide
		pm := s.LookupPrefix(m, toks, 599)
		h, err := s.Load(context.Background(), wm, pm.Hits, NewRegionBuffer(wide), 0, LoadOpts{})
		require.NoError(t, err)
		assert.ErrorIs(t, h.Wait(), ErrCorrupt)
	})

	t.Run("a header that cannot be read is reported", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "hdr")
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		toks := randTokens(32, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		require.NoError(t, s.Close())

		p := filepath.Join(dir, segName0())
		data, err := os.ReadFile(p)
		require.NoError(t, err)
		for i := 20 + fixedHeader - 8; i < 20+fixedHeader+32; i++ { // the block table
			data[i] ^= 0xff
		}
		require.NoError(t, os.WriteFile(p, data, 0o644))

		again := openTest(t, dir, nil)
		defer again.Close()
		pm := again.LookupPrefix(m, toks, 599)
		if len(pm.Hits) == 0 {
			return // the damage already stopped the lookup, which is also correct
		}
		h, err := again.Load(context.Background(), m, pm.Hits, NewRegionBuffer(g), 0, LoadOpts{})
		require.NoError(t, err)
		assert.Error(t, h.Wait())
	})
}

func BenchmarkStore_Load(b *testing.B) {
	s, m, toks, _ := benchStore(b, 5400)
	defer s.Close()
	dst := NewRegionBuffer(m.Geom)
	pm := s.LookupPrefix(m, toks, len(toks)-1)
	if pm.Tokens != 5376 {
		b.Fatalf("matched %d", pm.Tokens)
	}
	b.ReportAllocs()
	b.ResetTimer()
	var bytes int64
	for i := 0; i < b.N; i++ {
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{})
		if err != nil {
			b.Fatal(err)
		}
		if err := h.Wait(); err != nil {
			b.Fatal(err)
		}
		bytes = h.Result().BytesWritten
	}
	b.SetBytes(bytes)

	// The same load with unbuffered reads, so the numbers are the device and
	// not the OS page cache.
	b.Run("direct", func(b *testing.B) {
		for _, workers := range []int{4, 8, 16, 32} {
			b.Run(fmt.Sprintf("workers=%d", workers), func(b *testing.B) { benchLoadDirect(b, workers) })
		}
	})
}

func benchLoadDirect(b *testing.B, workers int) {
	g := gemmaGeom()
	m := testModel(g, "benchdirect")
	toks := randTokens(1, 5401)
	src := NewRegionBuffer(g)
	fillRegion(src, toks, 5400)
	s := openTest(b, b.TempDir(), func(c *Config) { c.Direct = true; c.Workers = workers })
	defer s.Close()
	if err := s.Put(m, toks, src, Span{0, 5376}, KindPrefix, PutOpts{Written: 5400, Sync: true}); err != nil {
		b.Fatal(err)
	}
	dst := NewRegionBuffer(g)
	pm := s.LookupPrefix(m, toks, len(toks)-1)
	b.ReportAllocs()
	b.ResetTimer()
	var bytes int64
	for i := 0; i < b.N; i++ {
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{})
		if err != nil {
			b.Fatal(err)
		}
		if err := h.Wait(); err != nil {
			b.Fatal(err)
		}
		bytes = h.Result().BytesRead
	}
	b.SetBytes(bytes)
}
