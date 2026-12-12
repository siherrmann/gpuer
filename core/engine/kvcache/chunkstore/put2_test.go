package chunkstore

import (
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// failReader is a KVReader that refuses one layer.
type failReader struct {
	*RegionBuffer
	failLayer int
}

func (r failReader) ReadKV(layer int, pl Plane, head, pos0, pos1 int, dst []byte) error {
	if layer == r.failLayer {
		return fmt.Errorf("device read failed")
	}
	return r.RegionBuffer.ReadKV(layer, pl, head, pos0, pos1, dst)
}

// prefetchReader counts the layer prefetches it was asked for.
type prefetchReader struct {
	*RegionBuffer
	layers []int
}

func (r *prefetchReader) PrefetchLayer(layer, pos0, pos1 int) error {
	r.layers = append(r.layers, layer)
	return nil
}

func TestStore_stageKV(t *testing.T) {
	g := testGeom(QuantFP32, 0, 3, 2, 32, 4096, 0, 0)
	m := testModel(g, "stage")

	t.Run("reads every layer of the span", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		dst := NewRegionBuffer(g)
		pm := s.LookupPrefix(m, toks, 599)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, src, dst, 0, 512, func(int) (int, int) { return 0, 512 })
	})

	t.Run("reports a device read that failed, before anything is queued", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(2, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		err := s.Put(m, toks, failReader{src, 1}, Span{0, 512}, KindPrefix, PutOpts{Sync: true})
		assert.ErrorContains(t, err, "read KV layer 1")
		assert.Zero(t, s.Stats().Chunks)
	})

	t.Run("asks a reader that can prefetch for every layer once", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(3, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		pr := &prefetchReader{RegionBuffer: src}
		require.NoError(t, s.Put(m, toks, pr, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		assert.Equal(t, []int{0, 1, 2}, pr.layers)
	})

	t.Run("a ring layer that holds nothing of the span is not read", func(t *testing.T) {
		rg := testGeom(QuantFP32, 1, 1, 2, 32, 4096, 256, 128)
		rm := testModel(rg, "ringstage")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(4, 1100)
		src := NewRegionBuffer(rg)
		fillRegion(src, toks, 1100)
		pr := &prefetchReader{RegionBuffer: src}
		require.NoError(t, s.Put(rm, toks, pr, Span{0, 512}, KindPrefix, PutOpts{Written: 1100, Sync: true}))
		for _, l := range pr.layers {
			require.Falsef(t, rg.Layers[l].Ring, "the ring layer %d was read although it holds nothing of [0,512)", l)
		}
	})
}

func TestStore_enqueue(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
	m := testModel(g, "queue")

	t.Run("a queued job is written and counted", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{}))
		waitFlush(t, s)
		assert.Equal(t, 2, s.Stats().Chunks)
		assert.Zero(t, s.Stats().PendingWrites)
	})

	t.Run("a full queue drops the oldest job rather than stall the caller", func(t *testing.T) {
		// A slow writer and a queue of one: the jobs pile up at once.
		s := openTest(t, t.TempDir(), func(c *Config) { c.QueueDepth = 1; c.WriteBytesPerSec = 1 << 20 })
		defer s.Close()
		src := NewRegionBuffer(g)
		for i := 0; i < 8; i++ {
			toks := randTokens(int64(100+i), 600)
			fillRegion(src, toks, 600)
			require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{}))
		}
		assert.Positive(t, s.Stats().PutDropped, "the queue had to drop jobs")
	})
}

func TestStore_writer(t *testing.T) {
	g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
	m := testModel(g, "writer")

	t.Run("writes the jobs in order and answers the synchronous ones", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		src := NewRegionBuffer(g)
		for i := 0; i < 3; i++ {
			toks := randTokens(int64(i+1), 600)
			fillRegion(src, toks, 600)
			require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{Sync: true}))
		}
		assert.Equal(t, 6, s.Stats().Chunks)
	})

	t.Run("it stops with the store", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		toks := randTokens(1, 600)
		src := NewRegionBuffer(g)
		fillRegion(src, toks, 600)
		require.NoError(t, s.Put(m, toks, src, Span{0, 512}, KindPrefix, PutOpts{}))
		require.NoError(t, s.Close(), "Close drains the queue first")
		assert.Zero(t, s.pending.Load())
	})
}

func TestStore_yield(t *testing.T) {
	t.Run("returns at once while no load is running", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		t0 := time.Now()
		s.yield()
		assert.Less(t, time.Since(t0), 100*time.Millisecond)
	})

	t.Run("waits while a foreground load is in flight, but not forever", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		s.loadsActive.Add(1)
		defer s.loadsActive.Add(-1)
		t0 := time.Now()
		s.yield()
		d := time.Since(t0)
		assert.Greater(t, d, time.Millisecond)
		assert.Less(t, d, 5*time.Second, "the wait is bounded")
	})
}

func TestStore_throttle(t *testing.T) {
	t.Run("without a rate limit it does not wait", func(t *testing.T) {
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		t0 := time.Now()
		s.throttle(1<<30, time.Now())
		assert.Less(t, time.Since(t0), 100*time.Millisecond)
	})

	t.Run("a rate limit stretches a write to its budget", func(t *testing.T) {
		s := openTest(t, t.TempDir(), func(c *Config) { c.WriteBytesPerSec = 1 << 20 })
		defer s.Close()
		t0 := time.Now()
		s.throttle(1<<18, t0) // a quarter of a megabyte at a megabyte a second
		assert.Greater(t, time.Since(t0), 100*time.Millisecond)
	})

	t.Run("a write that already took longer is not slowed further", func(t *testing.T) {
		s := openTest(t, t.TempDir(), func(c *Config) { c.WriteBytesPerSec = 1 << 30 })
		defer s.Close()
		started := time.Now().Add(-time.Second)
		t0 := time.Now()
		s.throttle(1<<10, started)
		assert.Less(t, time.Since(t0), 100*time.Millisecond)
	})
}
