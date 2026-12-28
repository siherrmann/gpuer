package chunkstore

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStore_writeJob(t *testing.T) {
	g := testGeom(QuantFP32, 0, 3, 2, 32, 4096, 0, 0)
	m := testModel(g, "write")

	t.Run("appends the record, indexes it and counts the bytes", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		st := s.Stats()
		assert.Equal(t, 2, st.Chunks)
		assert.Equal(t, int64(2), st.Puts)
		assert.Positive(t, st.PutBytes)
		assert.Positive(t, st.DiskBytes)
	})

	t.Run("the stored chunk reads back byte for byte", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(2, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		dst := NewRegionBuffer(g)
		loadAll(t, s, m, s.LookupPrefix(m, toks, 599).Hits, dst, LoadOpts{})
		equalPositions(t, src, dst, 0, 512, func(int) (int, int) { return 0, 512 })
	})

	t.Run("loads and puts run together without corrupting anything", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 2, 2, 2, 64, 4096, 1536, 512)
		m := testModel(g, "conc")
		s := openTest(t, t.TempDir(), func(c *Config) { c.SegmentBytes = 512 << 10 })
		defer s.Close()
		base := putSeq(t, s, m, 1, 1024)

		var wg sync.WaitGroup
		errc := make(chan error, 8)
		for w := 0; w < 4; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := 0; i < 20; i++ {
					pm := s.LookupPrefix(m, base, 1023)
					h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(g), 0, LoadOpts{})
					if err != nil {
						errc <- err
						return
					}
					if err := h.Wait(); err != nil {
						errc <- err
						return
					}
				}
			}()
		}
		src := NewRegionBuffer(g)
		for i := 0; i < 6; i++ {
			toks := randTokens(int64(50+i), 700)
			fillRegion(src, toks, 700)
			require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{}))
		}
		wg.Wait()
		close(errc)
		require.NoError(t, <-errc)
		waitFlush(t, s)
		assert.Zero(t, s.Stats().LoadErrors)
	})

	t.Run("the index entry records the chain and the prefill cost", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(3, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		keys := PrefixKeys(m.FP, toks[:512])
		first, second := s.ix.get(keys[0]), s.ix.get(keys[1])
		require.NotNil(t, first)
		require.NotNil(t, second)
		assert.True(t, first.Parent.IsZero(), "the first chunk of a sequence has no parent")
		assert.Equal(t, keys[0], second.Parent)
		assert.Positive(t, second.Flops)
		assert.Greater(t, second.Flops, first.Flops, "a later chunk saves more attention work")
	})
}

func TestStore_appendState(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)

	t.Run("the checkpoint belongs to the last chunk of the span", func(t *testing.T) {
		m := testModel(g, "state")
		m.Hybrid = true
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		state := []byte("recurrent state")
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: state}))
		keys := PrefixKeys(m.FP, toks[:512])
		assert.Zero(t, s.ix.get(keys[0]).Flags&flagState, "the first chunk carries none")
		assert.NotZero(t, s.ix.get(keys[1]).Flags&flagState)
		got, err := s.LoadState(ChunkHit{Key: keys[1]})
		require.NoError(t, err)
		assert.Equal(t, state, got)
	})

	t.Run("survives a compaction with its chunk", func(t *testing.T) {
		m := testModel(g, "statecompact")
		m.Hybrid = true
		s := openTest(t, t.TempDir(), func(c *Config) { c.SegmentBytes = 200 << 10 })
		defer s.Close()
		state := make([]byte, 50000)
		for i := range state {
			state[i] = byte(i*13 + 1)
		}
		toks := randTokens(31, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: state}))

		// churn: throwaway chunks in the same segments, then evict them
		var junk [][]int32
		for i := 0; i < 10; i++ {
			j := randTokens(int64(100+i), 520)
			fillRegion(src, j, 520)
			require.NoError(t, s.Put(m, j, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
			junk = append(junk, j)
		}
		for _, j := range junk {
			for _, k := range PrefixKeys(m.FP, j[:512]) {
				if e := s.ix.get(k); e != nil {
					s.evict(e)
				}
			}
		}
		_, err := s.Compact(0.9)
		require.NoError(t, err)

		pm := s.LookupPrefix(m, toks, 599)
		require.Equal(t, 512, pm.Tokens)
		got, err := s.LoadState(pm.Hits[len(pm.Hits)-1])
		require.NoError(t, err)
		assert.Equal(t, state, got)
	})

	t.Run("a rescan of the log re-attaches it", func(t *testing.T) {
		m := testModel(g, "staterecover")
		m.Hybrid = true
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		toks := randTokens(41, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		state := []byte("recurrent state checkpoint bytes")
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: state}))
		require.NoError(t, s.Close())
		require.NoError(t, os.Remove(filepath.Join(dir, snapName)))
		require.NoError(t, os.Remove(filepath.Join(dir, walName)))

		again := openTest(t, dir, nil)
		defer again.Close()
		pm := again.LookupPrefix(m, toks, 599)
		require.Equal(t, 512, pm.Tokens)
		got, err := again.LoadState(pm.Hits[len(pm.Hits)-1])
		require.NoError(t, err)
		assert.Equal(t, state, got)
	})
}

func TestStore_verify(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
	m := testModel(g, "verify")

	t.Run("a clean write passes", func(t *testing.T) {
		s := openTest(t, t.TempDir(), func(c *Config) { c.Verify = true })
		defer s.Close()
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		assert.Equal(t, 2, s.Stats().Chunks)
		assert.Zero(t, s.Stats().Corrupt)
	})

	t.Run("verification is off by default", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		assert.False(t, s.cfg.Verify)
	})
}
