package chunkstore

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/quant"
)

// flushWriter counts the per-layer flushes a device writer would do.
type flushWriter struct {
	*RegionBuffer
	flushes int
}

func (w *flushWriter) FlushKV() error { w.flushes++; return nil }

// pieceWriter records that the pieces path was taken.
type pieceWriter struct {
	*RegionBuffer
	calls int
}

func (w *pieceWriter) WriteKVPieces(layer int, pl Plane, head, pos0, pos1 int, pieces [][]byte) error {
	w.calls++
	return w.RegionBuffer.WriteKVPieces(layer, pl, head, pos0, pos1, pieces)
}

func TestLoadHandle_WaitLayer(t *testing.T) {
	t.Run("a layer is installed when its wait returns", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 4, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{Window: 2})
		require.NoError(t, err)
		for l := range m.Geom.Layers {
			require.NoErrorf(t, h.WaitLayer(l), "layer %d", l)
		}
		equalPositions(t, src, dst, 0, 768, func(int) (int, int) { return 0, 768 })
	})

	t.Run("waiting twice on a layer installs it once", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.WaitLayer(0))
		first := h.Result().InstallTime
		require.NoError(t, h.WaitLayer(0))
		assert.Equal(t, first, h.Result().InstallTime, "nothing was installed again")
		equalPositions(t, src, dst, 0, 512, func(l int) (int, int) {
			if l == 0 {
				return 0, 512
			}
			return 0, 0
		})
	})

	t.Run("a layer without KV is nothing to wait for", func(t *testing.T) {
		g := &Geometry{Slots: 4096, Layers: []LayerGeom{
			{Has: true, Heads: 2, HeadDim: 32, Stride: 4096},
			{},
		}}
		g.Layers[0].VOff = uint64(2 * 32 * 4096)
		g.RegionBytes = int64(2*2*32*4096) * 4
		m := testModel(g, "nokv")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(g), 0, LoadOpts{})
		require.NoError(t, err)
		assert.NoError(t, h.WaitLayer(1))
	})

	t.Run("a writer that batches is flushed once per layer", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 3, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		fw := &flushWriter{RegionBuffer: NewRegionBuffer(m.Geom)}
		h, err := s.Load(context.Background(), m, pm.Hits, fw, 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		assert.Equal(t, 3, fw.flushes)
	})

	t.Run("a writer that takes pieces is used", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		pw := &pieceWriter{RegionBuffer: NewRegionBuffer(m.Geom)}
		h, err := s.Load(context.Background(), m, pm.Hits, pw, 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		assert.Positive(t, pw.calls)
		equalPositions(t, src, pw.RegionBuffer, 0, 512, func(int) (int, int) { return 0, 512 })
	})
}

func TestLoadHandle_Wait(t *testing.T) {
	t.Run("installs every remaining layer", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 4, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.WaitLayer(0))
		require.NoError(t, h.Wait())
		equalPositions(t, src, dst, 0, 512, func(int) (int, int) { return 0, 512 })
	})

	t.Run("the load is no longer counted as in flight", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		assert.Zero(t, s.loadsActive.Load())
	})
}

func TestLoadHandle_Cancel(t *testing.T) {
	t.Run("releases the foreground accounting", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantQ8_0, 6, 1024)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{Window: 1})
		require.NoError(t, err)
		h.Cancel()
		assert.Zero(t, s.loadsActive.Load())
	})

	t.Run("cancelling twice is harmless", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		require.NoError(t, err)
		h.Cancel()
		assert.NotPanics(t, h.Cancel)
		assert.Zero(t, s.loadsActive.Load())
	})

	t.Run("cancelling a finished load changes nothing", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		r := h.Result()
		h.Cancel()
		assert.Equal(t, r.Tokens, h.Result().Tokens)
	})
}

func TestLoadHandle_installLayer(t *testing.T) {
	t.Run("a layer is installed exactly once, however often it is waited for", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		fw := &flushWriter{RegionBuffer: NewRegionBuffer(m.Geom)}
		h, err := s.Load(context.Background(), m, pm.Hits, fw, 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.WaitLayer(0))
		require.NoError(t, h.WaitLayer(0))
		require.NoError(t, h.Wait())
		assert.Equal(t, 2, fw.flushes, "one flush per layer, not per wait")
		equalPositions(t, src, fw.RegionBuffer, 0, 512, func(int) (int, int) { return 0, 512 })
	})

	t.Run("a finished layer is installed although its load was cancelled", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantFP32, 1, 256)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		dst := NewRegionBuffer(m.Geom)
		h, err := s.Load(context.Background(), m, pm.Hits, dst, 0, LoadOpts{})
		require.NoError(t, err)
		lh, ok := h.(*loadHandle)
		require.True(t, ok)
		<-lh.slots[0].ready
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		lh.ctx = ctx
		for range 20 { // select takes either of two ready channels
			require.NoError(t, lh.installLayer(0))
		}
		require.NoError(t, h.Wait())
		equalPositions(t, src, dst, 0, 256, func(int) (int, int) { return 0, 256 })
	})
}

func TestLoadHandle_install(t *testing.T) {
	t.Run("the chunks of a layer are installed in position order", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 2, 1024)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		require.Len(t, pm.Hits, 4)
		dst := NewRegionBuffer(m.Geom)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		equalPositions(t, src, dst, 0, 1024, func(int) (int, int) { return 0, 1024 })
	})

	t.Run("a free chunk is rotated to the position it loads at", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "shift")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		doc := randTokens(1, 100)
		src := NewRegionBuffer(g)
		fillRegion(src, doc, 100)
		require.NoError(t, s.Put(m, doc, src, Span{0, 100}, KindFree, PutOpts{Sync: true}))

		hits := s.LookupFree(m, doc, [][2]int{{0, 100}})
		require.Len(t, hits, 1)
		dst := NewRegionBuffer(g)
		var shifts [][4]int
		dst.Shift = func(layer, p0, p1, delta int) error {
			shifts = append(shifts, [4]int{layer, p0, p1, delta})
			return nil
		}
		h, err := s.Load(context.Background(), m, hits, dst, 500, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		require.NotEmpty(t, shifts, "the K plane of a free chunk has to be rotated")
		for _, sh := range shifts {
			require.Equal(t, 500, sh[3], "the rotation is the destination offset")
		}
	})

	t.Run("the host rotation oracle agrees with complex multiplication", func(t *testing.T) {
		// Every free-chunk case below measures against this oracle, so the
		// oracle itself is measured against an independent reference: one
		// complex multiplication per dimension pair.
		r := rand.New(rand.NewSource(1))
		for _, style := range []RopeStyle{RopeNeoX, RopeInterleaved} {
			for _, rot := range []int{64, 128, 32} {
				rope := RopeParams{Theta: 10000, RotaryDim: rot, Style: style}
				v := randVec(r, 128)
				want := refRotate(v, 10000, rot, style == RopeInterleaved, 37)
				got := append([]float32(nil), v...)
				RotateVec(got, rope, 37)
				require.LessOrEqualf(t, maxDiff(got, want), 1e-5, "style %d rot %d", style, rot)

				// R(a) then R(b) is R(a+b), and R(-a) undoes R(a)
				x := append([]float32(nil), v...)
				RotateVec(x, rope, 100)
				RotateVec(x, rope, 40)
				y := append([]float32(nil), v...)
				RotateVec(y, rope, 140)
				require.LessOrEqualf(t, maxDiff(x, y), 1e-4, "style %d rot %d: composition", style, rot)
				RotateVec(x, rope, -140)
				require.LessOrEqualf(t, maxDiff(x, v), 1e-4, "style %d rot %d: inverse", style, rot)

				// Under NeoX pairing dimension i goes with i + 64, so the
				// dimensions between rot/2 and 64 are in no rotated pair.
				if style == RopeNeoX {
					z := append([]float32(nil), v...)
					RotateVec(z, rope, 11)
					for i := rot / 2; i < 64; i++ {
						require.Equalf(t, v[i], z[i], "rot %d dim %d", rot, i)
					}
				}
			}
		}
	})

	t.Run("a q8_0 rotation stays inside one quantization step", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 1, 1, 128, 1024, 0, 0)
		rope := RopeParams{Theta: 10000, RotaryDim: 128, Style: RopeNeoX}
		v := randVec(rand.New(rand.NewSource(2)), 128)
		blk := make([]byte, g.VecBytes(0))
		quant.EncodeQ8_0(blk, v)
		deq := make([]float32, 128)
		quant.DecodeQ8_0(deq, blk)
		want := append([]float32(nil), deq...)
		RotateVec(want, rope, 500)

		require.NoError(t, ShiftKBytes(g, 0, rope, blk, 500))
		got := make([]float32, 128)
		quant.DecodeQ8_0(got, blk)
		var amax float32
		for _, x := range want {
			amax = float32(math.Max(float64(amax), math.Abs(float64(x))))
		}
		assert.LessOrEqual(t, maxDiff(got, want), float64(amax)/127,
			"the error of a rotation in place must not exceed one quantization step")
	})

	t.Run("a free chunk loads at any offset with K rotated and V untouched", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 3, 2, 64, 4096, 0, 0)
		m := testModel(g, "freeshift")
		r := rand.New(rand.NewSource(3))
		const n = 300
		toks := randTokens(11, n)
		pre := map[[3]int][]float32{} // layer, head, position -> pre-RoPE K
		src := NewRegionBuffer(g)
		for l := range g.Layers {
			for h := 0; h < 2; h++ {
				for p := 0; p < n; p++ {
					k := randVec(r, 64)
					pre[[3]int{l, h, p}] = k
					kk := append([]float32(nil), k...)
					RotateVec(kk, m.RopeFor(l), p)
					buf := make([]byte, 256)
					for i, f := range kk {
						binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(f))
					}
					require.NoError(t, src.WriteKV(l, PlaneK, h, p, p+1, buf))
					vv := make([]byte, 256)
					vecFor(vv, l, PlaneV, h, p, 7)
					require.NoError(t, src.WriteKV(l, PlaneV, h, p, p+1, vv))
				}
			}
		}
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{0, n}, KindFree, PutOpts{Sync: true}))

		prompt := append(append(randTokens(12, 140), toks...), randTokens(13, 40)...)
		hits := s.LookupFree(m, prompt, [][2]int{{0, 140}, {140, 140 + n}, {140 + n, len(prompt)}})
		require.Len(t, hits, 1)
		require.Equal(t, 140, hits[0].Start)

		check := func(dst *RegionBuffer) {
			for l := range g.Layers {
				for h := 0; h < 2; h++ {
					for _, p := range []int{0, 1, 150, 299} {
						want := append([]float32(nil), pre[[3]int{l, h, p}]...)
						RotateVec(want, m.RopeFor(l), 140+p)
						buf := make([]byte, 256)
						require.NoError(t, dst.ReadKV(l, PlaneK, h, 140+p, 141+p, buf))
						got := make([]float32, 64)
						for i := range got {
							got[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*i:]))
						}
						require.LessOrEqualf(t, maxDiff(got, want), 1e-4, "layer %d head %d position %d: K", l, h, p)
						vv := make([]byte, 256)
						vecFor(vv, l, PlaneV, h, p, 7)
						require.NoError(t, dst.ReadKV(l, PlaneV, h, 140+p, 141+p, buf))
						require.Equalf(t, vv, buf, "layer %d head %d position %d: V was rotated too", l, h, p)
					}
				}
			}
		}

		host := NewRegionBuffer(g)
		host.Shift = oracleShift(host, m.RopeFor)
		loadAll(t, s, m, hits, host, LoadOpts{})
		check(host)

		spy := &shiftSpy{RegionBuffer: NewRegionBuffer(g), rope: m.RopeFor}
		h, err := s.Load(context.Background(), m, hits, spy, 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		check(spy.RegionBuffer)
		require.Len(t, spy.calls, 3, "one rotation per layer")
		assert.Equal(t, [4]int{0, 140, 140 + n, 140}, spy.calls[0])
	})

	t.Run("a free chunk computed behind a lead rotates by the difference", func(t *testing.T) {
		// A BOS token whose KV is not stored: the chunk sits at [lead, lead+n)
		// and loading it at dest rotates by dest - lead.
		g := testGeom(QuantFP32, 0, 2, 2, 64, 4096, 0, 0)
		m := testModel(g, "freelead")
		r := rand.New(rand.NewSource(5))
		const lead, n, dest = 3, 120, 500
		toks := randTokens(21, n)
		pre := map[[3]int][]float32{}
		src := NewRegionBuffer(g)
		for l := range g.Layers {
			for h := 0; h < 2; h++ {
				for i := 0; i < n; i++ {
					k := randVec(r, 64)
					pre[[3]int{l, h, i}] = k
					kk := append([]float32(nil), k...)
					RotateVec(kk, m.RopeFor(l), lead+i)
					buf := make([]byte, 256)
					for j, f := range kk {
						binary.LittleEndian.PutUint32(buf[4*j:], math.Float32bits(f))
					}
					require.NoError(t, src.WriteKV(l, PlaneK, h, lead+i, lead+i+1, buf))
				}
			}
		}
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		require.NoError(t, s.Put(m, toks, src, Span{lead, lead + n}, KindFree, PutOpts{Sync: true, Written: lead + n}))

		prompt := append(randTokens(22, dest), toks...)
		hits := s.LookupFree(m, prompt, [][2]int{{dest, dest + n}})
		require.Len(t, hits, 1)
		require.Equal(t, lead, hits[0].StoredStart)

		dst := NewRegionBuffer(g)
		dst.Shift = oracleShift(dst, m.RopeFor)
		loadAll(t, s, m, hits, dst, LoadOpts{})
		for l := range g.Layers {
			for _, i := range []int{0, 60, n - 1} {
				want := append([]float32(nil), pre[[3]int{l, 1, i}]...)
				RotateVec(want, m.RopeFor(l), dest+i)
				buf := make([]byte, 256)
				require.NoError(t, dst.ReadKV(l, PlaneK, 1, dest+i, dest+i+1, buf))
				got := make([]float32, 64)
				for j := range got {
					got[j] = math.Float32frombits(binary.LittleEndian.Uint32(buf[4*j:]))
				}
				require.LessOrEqualf(t, maxDiff(got, want), 1e-4, "layer %d token %d: K", l, i)
			}
		}
	})

	t.Run("a region without a rotation refuses a free chunk", func(t *testing.T) {
		g := testGeom(QuantFP32, 0, 2, 2, 32, 4096, 0, 0)
		m := testModel(g, "noshift")
		s := openTest(t, t.TempDir(), nil)
		defer s.Close()
		doc := randTokens(2, 100)
		src := NewRegionBuffer(g)
		fillRegion(src, doc, 100)
		require.NoError(t, s.Put(m, doc, src, Span{0, 100}, KindFree, PutOpts{Sync: true}))
		hits := s.LookupFree(m, doc, [][2]int{{0, 100}})
		h, err := s.Load(context.Background(), m, hits, NewRegionBuffer(g), 500, LoadOpts{})
		require.NoError(t, err)
		assert.ErrorContains(t, h.Wait(), "RoPE shift")
	})
}

func TestFlushDst(t *testing.T) {
	t.Run("a writer that cannot batch needs no flush", func(t *testing.T) {
		assert.NoError(t, flushDst(NewRegionBuffer(testGeom(QuantFP32, 0, 1, 1, 32, 64, 0, 0))))
	})

	t.Run("a writer that can is flushed", func(t *testing.T) {
		fw := &flushWriter{RegionBuffer: NewRegionBuffer(testGeom(QuantFP32, 0, 1, 1, 32, 64, 0, 0))}
		require.NoError(t, flushDst(fw))
		assert.Equal(t, 1, fw.flushes)
	})
}

func TestLoadHandle_gather(t *testing.T) {
	t.Run("a run spanning two chunks is installed whole", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 2, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		require.Len(t, pm.Hits, 3)
		dst := NewRegionBuffer(m.Geom)
		loadAll(t, s, m, pm.Hits, dst, LoadOpts{})
		// the boundary between chunk 0 and chunk 1 is position 256
		equalPositions(t, src, dst, 250, 262, func(int) (int, int) { return 0, 768 })
	})
}

func TestLoadHandle_finish(t *testing.T) {
	t.Run("the result stops changing once the load is done", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		first := h.Result()
		assert.Equal(t, first, h.Result())
	})

	t.Run("the store's load time is credited once", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantFP32, 2, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		secs := s.Stats().LoadSeconds
		h.Cancel()
		assert.Equal(t, secs, s.Stats().LoadSeconds)
	})
}

func TestLoadHandle_Result(t *testing.T) {
	t.Run("reports the chunks, the tokens and the bytes", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantQ8_0, 3, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		r := loadAll(t, s, m, pm.Hits, NewRegionBuffer(m.Geom), LoadOpts{})
		assert.Equal(t, 3, r.Chunks)
		assert.Equal(t, 768, r.Tokens)
		assert.Positive(t, r.BytesRead)
		assert.Positive(t, r.BytesWritten)
		assert.Zero(t, r.BytesHost, "nothing was in the host tier yet")
	})

	t.Run("a second load is served from the host tier", func(t *testing.T) {
		g := testGeom(QuantQ8_0, 0, 3, 2, 64, 4096, 0, 0)
		m := testModel(g, "hosttier")
		s := openTest(t, t.TempDir(), func(c *Config) { c.HostBudgetBytes = 64 << 20 })
		defer s.Close()
		toks := putSeq(t, s, m, 1, 512)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		loadAll(t, s, m, pm.Hits, NewRegionBuffer(g), LoadOpts{})
		second := loadAll(t, s, m, s.LookupPrefix(m, toks, len(toks)-1).Hits, NewRegionBuffer(g), LoadOpts{})
		assert.Zero(t, second.BytesRead)
		assert.Positive(t, second.BytesHost)
	})
}

func TestLoadHandle_RepairSet(t *testing.T) {
	t.Run("an exact load repairs nothing", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantQ8_0, 4, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{Window: 2})
		require.NoError(t, err)
		for l := range m.Geom.Layers {
			require.NoErrorf(t, h.WaitLayer(l), "layer %d", l)
			require.Emptyf(t, h.RepairSet(l), "layer %d", l)
		}
	})

	t.Run("the selection applies from the layer after the observation", func(t *testing.T) {
		s, m, toks, _ := linStore(t, QuantQ8_0, 4, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{Window: 2})
		require.NoError(t, err)
		r, ok := h.(Repairer)
		require.True(t, ok, "a load handle repairs seams")
		dev := make([]float32, 100)
		dev[40] = 9
		sel := r.ObserveDeviation(1, dev, 0.05, nil)
		assert.Len(t, sel, 5)
		assert.Nil(t, h.RepairSet(1), "the layer it was measured at is already done")
		assert.Len(t, h.RepairSet(2), 5)
		require.NoError(t, h.Wait())
	})
}

func TestLoadHandle_writePieces(t *testing.T) {
	t.Run("the pieces of a run reach the writer in order", func(t *testing.T) {
		s, m, toks, src := linStore(t, QuantQ8_0, 2, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		pw := &pieceWriter{RegionBuffer: NewRegionBuffer(m.Geom)}
		h, err := s.Load(context.Background(), m, pm.Hits, pw, 0, LoadOpts{})
		require.NoError(t, err)
		require.NoError(t, h.Wait())
		assert.Positive(t, pw.calls)
		equalPositions(t, src, pw.RegionBuffer, 0, 768, func(int) (int, int) { return 0, 768 })
	})
}
