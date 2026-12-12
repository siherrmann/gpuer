package chunkstore

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpen(t *testing.T) {
	t.Run("an empty directory becomes an empty store", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		st := s.Stats()
		assert.Zero(t, st.Chunks)
		assert.Zero(t, st.Puts)
	})

	t.Run("needs a directory", func(t *testing.T) {
		_, err := Open(Config{})
		assert.ErrorContains(t, err, "no directory")
	})

	t.Run("fills in the defaults", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		assert.Equal(t, 8, s.cfg.Workers)
		assert.Equal(t, 24*time.Hour, s.cfg.EvictHalfLife)
		assert.Equal(t, 16, s.cfg.QueueDepth)
	})

	t.Run("the configured performance numbers seed the admission rule", func(t *testing.T) {
		s := openTest(t, t.TempDir(), func(c *Config) { c.GPUFlops = 1e12; c.DiskBps = 2e9; c.HostBps = 3e9 })
		defer s.Close()
		st := s.Stats()
		assert.Equal(t, 1e12, st.GPUFlops)
		assert.Equal(t, 2e9, st.DiskBps)
		assert.Equal(t, 3e9, st.HostBps)
	})

	t.Run("reports a directory it cannot use", func(t *testing.T) {
		f := filepath.Join(t.TempDir(), "file")
		require.NoError(t, os.WriteFile(f, nil, 0o644))
		_, err := Open(Config{Dir: filepath.Join(f, "store")})
		assert.Error(t, err)
	})
}

func TestStore_recover(t *testing.T) {
	g := testGeom(QuantQ8_0, 2, 2, 2, 64, 4096, 1536, 512)
	m := testModel(g, "persist")
	toks := randTokens(3, 1300)

	// check reopens the store in dir and loads the whole prefix back.
	check := func(t *testing.T, dir string, src *RegionBuffer, label string) {
		t.Helper()
		s := openTest(t, dir, nil)
		defer s.Close()
		pm := s.LookupPrefix(m, toks, 1299)
		require.Equalf(t, 1280, pm.Tokens, "%s", label)
		dst := NewRegionBuffer(g)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, src, dst, 0, 1280, func(l int) (int, int) {
			if g.Layers[l].Ring {
				return 1280 - 512, 1280
			}
			return 0, 1280
		})
	}

	t.Run("a clean reopen finds every chunk", func(t *testing.T) {
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1300)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 1280}, KindPrefix, PutOpts{Sync: true}))
		require.NoError(t, s.Close())
		check(t, dir, src, "clean reopen")
	})

	t.Run("a lost index is rebuilt from the log", func(t *testing.T) {
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1300)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 1280}, KindPrefix, PutOpts{Sync: true}))
		require.NoError(t, s.Close())
		require.NoError(t, os.Remove(filepath.Join(dir, snapName)))
		require.NoError(t, os.Remove(filepath.Join(dir, walName)))
		check(t, dir, src, "scan rebuild")
	})

	t.Run("a crash leaves the records the index never saw findable", func(t *testing.T) {
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 1300)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 1280}, KindPrefix, PutOpts{Sync: true}))
		require.NoError(t, s.Close())

		s = openTest(t, dir, nil)
		toks2 := randTokens(4, 600)
		src2 := NewRegionBuffer(g)
		fillRegion(src2, toks2, 600)
		require.NoError(t, s.Put(m, toks2, src2, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		// drop the process without Close: the index WAL is unflushed
		s.log.Close()
		s.rd.Close()
		s.ix.wal.Close()
		require.NoError(t, os.Remove(filepath.Join(dir, snapName)))

		again := openTest(t, dir, nil)
		defer again.Close()
		assert.Equal(t, 512, again.LookupPrefix(m, toks2, 599).Tokens)
		assert.Equal(t, 1280, again.LookupPrefix(m, toks, 1299).Tokens, "the older data is still there")
	})

	t.Run("an entry whose segment is gone is dropped", func(t *testing.T) {
		lin := testGeom(QuantQ8_0, 0, 2, 2, 64, 4096, 0, 0)
		lm := testModel(lin, "dropseg")
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		ltoks := randTokens(11, 600)
		lsrc := NewRegionBuffer(lin)
		fillRegion(lsrc, ltoks, 600)
		require.NoError(t, s.Put(lm, ltoks, lsrc, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		require.NoError(t, s.Close())
		require.NoError(t, os.Remove(filepath.Join(dir, segName0())))

		again := openTest(t, dir, nil)
		defer again.Close()
		assert.Zero(t, again.LookupPrefix(lm, ltoks, 599).Tokens)
		assert.Zero(t, again.Stats().Chunks)
	})
}

func TestStore_rescan(t *testing.T) {
	t.Run("indexes the records the index does not point at", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "rescan")
		toks := randTokens(12, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		require.NoError(t, s.Close())
		require.NoError(t, os.Remove(filepath.Join(dir, snapName)))
		require.NoError(t, os.Remove(filepath.Join(dir, walName)))

		again := openTest(t, dir, nil)
		defer again.Close()
		assert.Equal(t, 2, again.Stats().Chunks)
		assert.Equal(t, int64(2), again.Stats().Recovered)
	})

	t.Run("a state record is attached to its chunk", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "rescanstate")
		m.Hybrid = true
		toks := randTokens(13, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		state := []byte("recurrent state")
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true, State: state}))
		require.NoError(t, s.Close())
		require.NoError(t, os.Remove(filepath.Join(dir, snapName)))
		require.NoError(t, os.Remove(filepath.Join(dir, walName)))

		again := openTest(t, dir, nil)
		defer again.Close()
		pm := again.LookupPrefix(m, toks, 599)
		require.Equal(t, 512, pm.Tokens, "a hybrid prefix resumes only at a checkpoint")
		got, err := again.LoadState(pm.Hits[len(pm.Hits)-1])
		require.NoError(t, err)
		assert.Equal(t, state, got)
	})

	t.Run("a record that is not a chunk is skipped", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 1, 1, 32, 4096, 0, 0)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		_, err := s.log.Append(KindPrefix, []byte("not a record"))
		require.NoError(t, err)
		require.NoError(t, s.Close())
		require.NoError(t, os.Remove(filepath.Join(dir, snapName)))
		require.NoError(t, os.Remove(filepath.Join(dir, walName)))
		again := openTest(t, dir, nil)
		defer again.Close()
		assert.Zero(t, again.Stats().Chunks)
		_ = g
	})
}

func TestStore_rebuildLive(t *testing.T) {
	t.Run("the live bytes are what the index points at", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "live")
		toks := randTokens(14, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		want := s.Stats().LiveBytes
		require.Positive(t, want)
		require.NoError(t, s.Close())

		again := openTest(t, dir, nil)
		defer again.Close()
		assert.Equal(t, want, again.Stats().LiveBytes)
	})
}

func TestStore_Flush(t *testing.T) {
	t.Run("waits for the write-behind queue", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "flush")
		toks := randTokens(15, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{}))
		require.NoError(t, s.Flush())
		assert.Zero(t, s.Stats().PendingWrites)
		assert.Equal(t, 512, s.LookupPrefix(m, toks, 599).Tokens)
	})

	t.Run("an empty store flushes", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		assert.NoError(t, s.Flush())
	})
}

func TestStore_Close(t *testing.T) {
	t.Run("drains the queue and checkpoints the index", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "close")
		toks := randTokens(16, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		dir := t.TempDir()
		s := openTest(t, dir, nil)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{}))
		require.NoError(t, s.Close())
		assert.FileExists(t, filepath.Join(dir, snapName))

		again := openTest(t, dir, nil)
		defer again.Close()
		assert.Equal(t, 512, again.LookupPrefix(m, toks, 599).Tokens)
	})

	t.Run("closing twice is harmless", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		require.NoError(t, s.Close())
		assert.NoError(t, s.Close())
	})

	t.Run("a nil store is nothing to close", func(t *testing.T) {
		var s *Store
		assert.NoError(t, s.Close())
	})
}

func TestStore_ObservePrefill(t *testing.T) {
	t.Run("calibrates the GPU throughput of the admission rule", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "obs")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		assert.Zero(t, s.Stats().GPUFlops)
		s.ObservePrefill(m, 0, 512, time.Millisecond)
		assert.Positive(t, s.Stats().GPUFlops)
	})

	t.Run("a measurement without time is no measurement", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "obs")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		s.ObservePrefill(m, 0, 512, 0)
		assert.Zero(t, s.Stats().GPUFlops)
	})
}

func TestStore_Pin(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
	m := testModel(g, "pin")

	// pinned puts one chunk and returns the store and its key.
	pinned := func(t *testing.T) (*Store, ChunkKey) {
		t.Helper()
		toks := randTokens(17, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		s := openTest(t, t.TempDir(), func(c *Config) { c.HostBudgetBytes = 1 << 20 })
		t.Cleanup(func() { s.Close() })
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		return s, PrefixKey(m.FP, ChunkKey{}, toks[:ChunkTokens])
	}

	t.Run("a pinned chunk is exempt from eviction", func(t *testing.T) {
		s, k := pinned(t)
		require.NoError(t, s.Pin(k, TierDisk))
		assert.NotZero(t, s.ix.get(k).Flags&flagPinned)
	})

	t.Run("pinning at the host tier keeps its blocks in RAM", func(t *testing.T) {
		s, k := pinned(t)
		require.NoError(t, s.Pin(k, TierHost))
		s.host.mu.Lock()
		_, ok := s.host.pinKey[k]
		s.host.mu.Unlock()
		assert.True(t, ok)
	})

	t.Run("TierNone unpins", func(t *testing.T) {
		s, k := pinned(t)
		require.NoError(t, s.Pin(k, TierHost))
		require.NoError(t, s.Pin(k, TierNone))
		assert.Zero(t, s.ix.get(k).Flags&flagPinned)
		s.host.mu.Lock()
		_, ok := s.host.pinKey[k]
		s.host.mu.Unlock()
		assert.False(t, ok)
	})

	t.Run("reports a chunk the store does not hold", func(t *testing.T) {
		s, _ := pinned(t)
		assert.ErrorContains(t, s.Pin(keyN(99), TierDisk), "no chunk")
	})
}

func TestStore_Stats(t *testing.T) {
	t.Run("a fresh store counts nothing", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		st := s.Stats()
		assert.Zero(t, st.Chunks)
		assert.Zero(t, st.Lookups)
		assert.Zero(t, st.Loads)
		assert.Zero(t, st.PutBytes)
	})

	t.Run("counts the puts, the lookups and the loads", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "stats")
		toks := randTokens(18, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		pm := s.LookupPrefix(m, toks, 599)
		loadAll(t, s, m, pm.Hits, NewRegionBuffer(g), LoadOpts{})

		st := s.Stats()
		assert.Equal(t, 2, st.Chunks)
		assert.Positive(t, st.Puts)
		assert.Positive(t, st.PutBytes)
		assert.Positive(t, st.Lookups)
		assert.Positive(t, st.LookupTokens)
		assert.Positive(t, st.Loads)
		assert.Positive(t, st.BytesRead)
		assert.Positive(t, st.BytesInstalled)
		assert.Positive(t, st.DiskBytes)
		assert.Zero(t, st.LoadErrors)
	})
}

func TestStore_NoteGPUHit(t *testing.T) {
	t.Run("adds to the device-tier share", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		s.NoteGPUHit(100)
		s.NoteGPUHit(23)
		assert.Equal(t, int64(123), s.Stats().HitTokensGPU)
	})
}
