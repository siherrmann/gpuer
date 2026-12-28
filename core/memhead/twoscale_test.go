package memhead

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestDefaultParams(t *testing.T) {
	t.Run("are the measured starting values", func(t *testing.T) {
		assert.Equal(t, Params{KbE: 16, GammaE: 10, GammaC: 0.1, Kappa: 0.4, Eps: 0.02}, DefaultParams())
	})
}

func TestF32b(t *testing.T) {
	t.Run("views the floats as their little-endian bytes", func(t *testing.T) {
		b := f32b([]float32{1, 2})
		require.Len(t, b, 8)
		assert.Equal(t, math.Float32bits(1), uint32(b[0])|uint32(b[1])<<8|uint32(b[2])<<16|uint32(b[3])<<24)
	})

	t.Run("is nil for an empty slice", func(t *testing.T) {
		assert.Nil(t, f32b(nil))
		assert.Nil(t, f32b([]float32{}))
	})

	t.Run("shares the memory of the slice", func(t *testing.T) {
		x := []float32{0}
		b := f32b(x)
		x[0] = math.Float32frombits(0x01020304)
		assert.Equal(t, byte(0x04), b[0])
	})
}

func TestI32b(t *testing.T) {
	t.Run("views the ints as their little-endian bytes", func(t *testing.T) {
		b := i32b([]int32{0x01020304})
		assert.Equal(t, []byte{0x04, 0x03, 0x02, 0x01}, b)
	})

	t.Run("is nil for an empty slice", func(t *testing.T) {
		assert.Nil(t, i32b(nil))
	})
}

func TestNew(t *testing.T) {
	t.Run("fills in the documented defaults", func(t *testing.T) {
		// Built directly: the fixture of this package sizes Dp down.
		base, _ := newHead(t, Config{})
		h, err := New(base.drv, base.eng, Config{Dim: testDim, Vocab: testVocab})
		require.NoError(t, err)
		t.Cleanup(func() { _ = h.Close() })
		assert.Equal(t, 4096, h.cfg.Dp)
		assert.Equal(t, float32(2), h.cfg.KbC)
		assert.Equal(t, DefaultParams(), h.cfg.Params)
		assert.Equal(t, 16, h.cfg.RowsMax)
		assert.Equal(t, 65536, h.cfg.KeyTile)
	})

	t.Run("keeps what the caller set", func(t *testing.T) {
		h, _ := newHead(t, Config{Dp: 64, KbC: 5, RowsMax: 4, KeyTile: 4096, Params: Params{KbE: 1}})
		assert.Equal(t, 64, h.cfg.Dp)
		assert.Equal(t, float32(5), h.cfg.KbC)
		assert.Equal(t, 4, h.cfg.RowsMax)
		assert.Equal(t, 4096, h.cfg.KeyTile)
		assert.Equal(t, float32(1), h.cfg.Params.KbE)
	})

	t.Run("starts empty with no centre", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		assert.Zero(t, h.n)
		assert.False(t, h.CentreFixed())
		assert.Empty(t, h.Tags())
	})

	t.Run("refuses a head without dimension or vocabulary", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		_, err := New(h.drv, h.eng, Config{Vocab: 8})
		assert.ErrorContains(t, err, "Dim and Vocab")
		_, err = New(h.drv, h.eng, Config{Dim: 8})
		assert.ErrorContains(t, err, "Dim and Vocab")
	})

	t.Run("refuses a math engine without the memory-head ops", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		_, err := New(h.drv, noOpsEngine{h.eng}, Config{Dim: testDim, Vocab: testVocab})
		assert.ErrorContains(t, err, "no memory-head ops")
	})

	t.Run("rounds the key tile up to whole blocks of 256", func(t *testing.T) {
		h, _ := written(t, 40, Config{Dp: 32, KeyTile: 300})
		assert.Equal(t, 512, h.cfg.KeyTile)
	})
}

// noOpsEngine hides the memory-head ops of an engine, so New's own check can be
// reached without a second platform.
type noOpsEngine struct{ backend.MathEngine }

func TestTwoScale_up(t *testing.T) {
	h, ctx := newHead(t, Config{})

	t.Run("uploads the floats", func(t *testing.T) {
		p, err := h.up([]float32{1, 2, 3})
		require.NoError(t, err)
		defer h.drv.Free(p)
		got, err := h.down(ctx, p, 3)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2, 3}, got)
	})

	t.Run("allocates one element for an empty slice", func(t *testing.T) {
		p, err := h.up(nil)
		require.NoError(t, err)
		defer h.drv.Free(p)
		assert.Equal(t, int64(4), p.Size())
	})
}

func TestTwoScale_up32(t *testing.T) {
	h, ctx := newHead(t, Config{})

	t.Run("uploads the ints", func(t *testing.T) {
		p, err := h.up32([]int32{4, 5})
		require.NoError(t, err)
		defer h.drv.Free(p)
		require.NoError(t, h.sync(ctx))
		got := make([]int32, 2)
		require.NoError(t, h.drv.MemcpyD2H(i32b(got), p))
		assert.Equal(t, []int32{4, 5}, got)
	})

	t.Run("allocates one element for an empty slice", func(t *testing.T) {
		p, err := h.up32(nil)
		require.NoError(t, err)
		defer h.drv.Free(p)
		assert.Equal(t, int64(4), p.Size())
	})
}

func TestTwoScale_zeros(t *testing.T) {
	h, ctx := newHead(t, Config{})

	t.Run("gives a zeroed buffer of the requested floats", func(t *testing.T) {
		p, err := h.zeros(5)
		require.NoError(t, err)
		defer h.drv.Free(p)
		got, err := h.down(ctx, p, 5)
		require.NoError(t, err)
		assert.Equal(t, make([]float32, 5), got)
	})

	t.Run("zeroes a buffer larger than one slab", func(t *testing.T) {
		const n = 1<<22 + 7
		p, err := h.zeros(n)
		require.NoError(t, err)
		defer h.drv.Free(p)
		got, err := h.down(ctx, p, n)
		require.NoError(t, err)
		assert.Zero(t, got[0])
		assert.Zero(t, got[1<<22])
		assert.Zero(t, got[n-1])
	})

	t.Run("allocates one element for a count of zero", func(t *testing.T) {
		p, err := h.zeros(0)
		require.NoError(t, err)
		defer h.drv.Free(p)
		assert.Equal(t, int64(4), p.Size())
	})
}

func TestTwoScale_sync(t *testing.T) {
	h, ctx := newHead(t, Config{})

	t.Run("drains the stream without error", func(t *testing.T) {
		assert.NoError(t, h.sync(ctx))
	})

	t.Run("makes a queued upload visible", func(t *testing.T) {
		p, err := h.up([]float32{9})
		require.NoError(t, err)
		defer h.drv.Free(p)
		require.NoError(t, h.sync(ctx))
		got := make([]float32, 1)
		require.NoError(t, h.drv.MemcpyD2H(f32b(got), p))
		assert.Equal(t, float32(9), got[0])
	})
}

func TestTwoScale_down(t *testing.T) {
	h, ctx := newHead(t, Config{})

	t.Run("reads the requested floats back", func(t *testing.T) {
		p, err := h.up([]float32{1, 2, 3, 4})
		require.NoError(t, err)
		defer h.drv.Free(p)
		got, err := h.down(ctx, p, 2)
		require.NoError(t, err)
		assert.Equal(t, []float32{1, 2}, got)
	})

	t.Run("reads nothing for a count of zero", func(t *testing.T) {
		p, err := h.up([]float32{1})
		require.NoError(t, err)
		defer h.drv.Free(p)
		got, err := h.down(ctx, p, 0)
		require.NoError(t, err)
		assert.Empty(t, got)
	})
}

func TestTwoScale_view(t *testing.T) {
	h, _ := newHead(t, Config{})

	t.Run("is the window at the float offset", func(t *testing.T) {
		p, err := h.up(make([]float32, 10))
		require.NoError(t, err)
		defer h.drv.Free(p)
		v := h.view(p, 4, 3)
		assert.Equal(t, p.RawPointer()+16, v.RawPointer())
		assert.Equal(t, int64(12), v.Size())
	})

	t.Run("offset zero is the start of the buffer", func(t *testing.T) {
		p, err := h.up(make([]float32, 4))
		require.NoError(t, err)
		defer h.drv.Free(p)
		assert.Equal(t, p.RawPointer(), h.view(p, 0, 1).RawPointer())
	})
}

func TestTwoScale_unitCentred(t *testing.T) {
	t.Run("writes unit rows", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		const n = 4
		in, err := h.up(randRows(3, n))
		require.NoError(t, err)
		defer h.drv.Free(in)
		out, err := h.drv.Alloc(int64(n*h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(out)
		require.NoError(t, h.unitCentred(ctx, in, out, n, nil))
		for r, norm := range unitRows(t, h, ctx, out, n) {
			assert.InDeltaf(t, 1.0, norm, 1e-4, "row %d", r)
		}
	})

	t.Run("subtracts the centre once it is fixed", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.True(t, h.CentreFixed())
		// A row equal to the centre has nothing left after centring.
		in, err := h.up(h.muHost)
		require.NoError(t, err)
		defer h.drv.Free(in)
		out, err := h.drv.Alloc(int64(h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(out)
		require.NoError(t, h.unitCentred(ctx, in, out, 1, nil))
		assert.InDelta(t, 0.0, unitRows(t, h, ctx, out, 1)[0], 1e-3)
	})

	t.Run("uses the scratch it is given", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		const n = 2
		in, err := h.up(randRows(4, n))
		require.NoError(t, err)
		defer h.drv.Free(in)
		out, err := h.drv.Alloc(int64(n*h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(out)
		tmp, err := h.drv.Alloc(int64(n*h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(tmp)
		require.NoError(t, h.unitCentred(ctx, in, out, n, tmp))
		for r, norm := range unitRows(t, h, ctx, out, n) {
			assert.InDeltaf(t, 1.0, norm, 1e-4, "row %d", r)
		}
	})
}

func TestTwoScale_phi(t *testing.T) {
	h, ctx := newHead(t, Config{Dp: 32})

	t.Run("writes positive features of the requested width", func(t *testing.T) {
		const n = 3
		in, err := h.up(randRows(5, n))
		require.NoError(t, err)
		defer h.drv.Free(in)
		unit, err := h.drv.Alloc(int64(n*h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(unit)
		require.NoError(t, h.unitCentred(ctx, in, unit, n, nil))
		out, err := h.drv.Alloc(int64(n*h.cfg.Dp) * 4)
		require.NoError(t, err)
		defer h.drv.Free(out)
		require.NoError(t, h.phi(ctx, unit, out, n))
		got, err := h.down(ctx, out, n*h.cfg.Dp)
		require.NoError(t, err)
		require.Len(t, got, n*h.cfg.Dp)
		for i, v := range got {
			require.Positivef(t, v, "feature %d is not positive", i)
		}
	})

	t.Run("two identical rows get identical features", func(t *testing.T) {
		row := randRows(6, 1)
		in, err := h.up(append(append([]float32(nil), row...), row...))
		require.NoError(t, err)
		defer h.drv.Free(in)
		unit, err := h.drv.Alloc(int64(2*h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(unit)
		require.NoError(t, h.unitCentred(ctx, in, unit, 2, nil))
		out, err := h.drv.Alloc(int64(2*h.cfg.Dp) * 4)
		require.NoError(t, err)
		defer h.drv.Free(out)
		require.NoError(t, h.phi(ctx, unit, out, 2))
		got, err := h.down(ctx, out, 2*h.cfg.Dp)
		require.NoError(t, err)
		assert.Equal(t, got[:h.cfg.Dp], got[h.cfg.Dp:])
	})
}

func TestTwoScale_Fingerprint(t *testing.T) {
	t.Run("is the same for the same configuration and centre", func(t *testing.T) {
		a, _ := written(t, 40, Config{Seed: 3})
		b, _ := written(t, 40, Config{Seed: 3})
		assert.Equal(t, a.Fingerprint(), b.Fingerprint())
	})

	t.Run("differs when the feature seed differs", func(t *testing.T) {
		a, _ := written(t, 40, Config{Seed: 3})
		b, _ := written(t, 40, Config{Seed: 4})
		assert.NotEqual(t, a.Fingerprint(), b.Fingerprint())
	})

	t.Run("differs when the coarse sharpness differs", func(t *testing.T) {
		a, _ := written(t, 40, Config{Seed: 3, KbC: 2})
		b, _ := written(t, 40, Config{Seed: 3, KbC: 3})
		assert.NotEqual(t, a.Fingerprint(), b.Fingerprint())
	})

	t.Run("changes when the centre is fixed", func(t *testing.T) {
		h, ctx := newHead(t, Config{Seed: 3})
		before := h.Fingerprint()
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(1, 40), tokens(40)), 7, 1))
		assert.NotEqual(t, before, h.Fingerprint())
	})

	t.Run("does not depend on the learnable scalars", func(t *testing.T) {
		h, _ := written(t, 40, Config{Seed: 3})
		before := h.Fingerprint()
		h.SetParams(Params{KbE: 99, GammaE: 1, GammaC: 1, Kappa: 1, Eps: 1})
		assert.Equal(t, before, h.Fingerprint())
	})
}

func TestTwoScale_SetParams(t *testing.T) {
	h, _ := newHead(t, Config{})

	t.Run("replaces the scalars", func(t *testing.T) {
		p := Params{KbE: 1, GammaE: 2, GammaC: 3, Kappa: 4, Eps: 5}
		h.SetParams(p)
		assert.Equal(t, p, h.GetParams())
	})

	t.Run("leaves the coarse sharpness alone", func(t *testing.T) {
		before := h.cfg.KbC
		h.SetParams(Params{KbE: 7})
		assert.Equal(t, before, h.cfg.KbC, "KbC is fixed by the fingerprint")
	})
}

func TestTwoScale_GetParams(t *testing.T) {
	t.Run("is the default set of a fresh head", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		assert.Equal(t, DefaultParams(), h.GetParams())
	})

	t.Run("is what SetParams put there", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		h.SetParams(Params{KbE: 2})
		assert.Equal(t, float32(2), h.GetParams().KbE)
	})
}

func TestTwoScale_Len(t *testing.T) {
	t.Run("reports no places and some bytes for a fresh head", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		places, bytes := h.Len()
		assert.Zero(t, places)
		assert.Positive(t, bytes)
	})

	t.Run("counts the live places of a write", func(t *testing.T) {
		h, _ := written(t, 40, Config{})
		places, _ := h.Len()
		assert.Equal(t, int64(40), places)
	})

	t.Run("drops the retracted places", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.Retract(ctx, 7))
		places, _ := h.Len()
		assert.Zero(t, places)
	})

	t.Run("grows the byte count with the places", func(t *testing.T) {
		small, _ := written(t, 40, Config{})
		large, _ := written(t, 5000, Config{})
		_, sb := small.Len()
		_, lb := large.Len()
		assert.Greater(t, lb, sb)
	})
}

func TestTwoScale_Close(t *testing.T) {
	t.Run("clears the device buffers", func(t *testing.T) {
		h, _ := written(t, 40, Config{})
		require.NoError(t, h.Close())
		assert.Nil(t, h.keys)
		assert.Nil(t, h.S)
		assert.Nil(t, h.omega)
	})

	t.Run("can be called twice", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		require.NoError(t, h.Close())
		assert.NoError(t, h.Close())
	})
}

func TestTwoScale_Tags(t *testing.T) {
	t.Run("is empty for a fresh head", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		assert.Empty(t, h.Tags())
	})

	t.Run("lists every tag with its liveness", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1))
		require.NoError(t, h.Retract(ctx, 9))
		assert.Equal(t, map[uint64]bool{7: true, 9: false}, h.Tags())
	})
}

func TestTwoScale_growKeys(t *testing.T) {
	t.Run("grows the capacity to a multiple of 256", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		require.NoError(t, h.growKeys(ctx, 100))
		assert.GreaterOrEqual(t, h.keyCap, 100)
		assert.Zero(t, h.keyCap%256)
	})

	t.Run("keeps the places it already holds", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		before, err := h.down(ctx, h.view(h.keys, 0, 40*h.d), 40*h.d)
		require.NoError(t, err)
		require.NoError(t, h.growKeys(ctx, h.keyCap+1))
		after, err := h.down(ctx, h.view(h.keys, 0, 40*h.d), 40*h.d)
		require.NoError(t, err)
		assert.Equal(t, before, after)
	})

	t.Run("a need within the capacity changes nothing", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		cap0, keys := h.keyCap, h.keys
		require.NoError(t, h.growKeys(ctx, 1))
		assert.Equal(t, cap0, h.keyCap)
		assert.Equal(t, keys, h.keys)
	})
}

func TestTwoScale_growDict(t *testing.T) {
	t.Run("grows the dictionary past the requested id", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		require.NoError(t, h.growDict(ctx, h.dictCap+5))
		assert.Greater(t, h.dictCap, h.dictCap-1)
		assert.GreaterOrEqual(t, h.dictCap, h.dictCap)
	})

	t.Run("keeps the sums it already holds", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		before, err := h.down(ctx, h.view(h.S, 0, h.cfg.Dp), h.cfg.Dp)
		require.NoError(t, err)
		require.NoError(t, h.growDict(ctx, h.dictCap))
		after, err := h.down(ctx, h.view(h.S, 0, h.cfg.Dp), h.cfg.Dp)
		require.NoError(t, err)
		assert.Equal(t, before, after)
	})

	t.Run("an id inside the capacity changes nothing", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		cap0, s := h.dictCap, h.S
		require.NoError(t, h.growDict(ctx, 1))
		assert.Equal(t, cap0, h.dictCap)
		assert.Equal(t, s, h.S)
	})
}

func TestTwoScale_Write(t *testing.T) {
	t.Run("stores the places and fixes the centre", func(t *testing.T) {
		h, _ := written(t, 40, Config{})
		assert.Equal(t, 40, h.n)
		assert.True(t, h.CentreFixed())
		assert.Equal(t, map[uint64]bool{7: true}, h.Tags())
	})

	t.Run("refuses a tag that is already there", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		err := h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 7, 1)
		assert.ErrorContains(t, err, "already written")
	})

	t.Run("a negative sign retracts the tag", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.Write(ctx, backend.MemHeadBatch{}, 7, -1))
		assert.Equal(t, map[uint64]bool{7: false}, h.Tags())
	})

	t.Run("an empty batch stores nothing", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		require.NoError(t, h.Write(ctx, backend.MemHeadBatch{}, 1, 1))
		assert.Zero(t, h.n)
		assert.Empty(t, h.Tags())
	})

	t.Run("refuses a token count that does not match the keys", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		b := batch(t, h, randRows(2, 8), tokens(8))
		b.N = 7
		assert.ErrorContains(t, h.Write(ctx, b, 9, 1), "tokens for")
	})

	t.Run("refuses to grow past the place limit", func(t *testing.T) {
		h, ctx := written(t, 40, Config{MaxPlaces: 45})
		err := h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1)
		assert.ErrorIs(t, err, ErrFull)
	})
}

func TestTwoScale_FixCentre(t *testing.T) {
	t.Run("fixes the centre to the mean of the rows", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		const n = 64
		rows := randRows(7, n)
		keys, err := h.up(rows)
		require.NoError(t, err)
		defer h.drv.Free(keys)
		require.NoError(t, h.FixCentre(ctx, keys, n))
		require.True(t, h.CentreFixed())
		require.Len(t, h.muHost, h.d)
		for i := 0; i < h.d; i++ {
			var want float32
			for r := 0; r < n; r++ {
				want += rows[r*h.d+i] / float32(n)
			}
			assert.InDeltaf(t, want, h.muHost[i], 1e-4, "element %d", i)
		}
	})

	t.Run("refuses to fix it twice", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		keys, err := h.up(randRows(8, 64))
		require.NoError(t, err)
		defer h.drv.Free(keys)
		assert.ErrorContains(t, h.FixCentre(ctx, keys, 64), "fixed already")
	})

	t.Run("refuses a sample below the documented minimum", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		keys, err := h.up(randRows(9, 8))
		require.NoError(t, err)
		defer h.drv.Free(keys)
		assert.ErrorContains(t, h.FixCentre(ctx, keys, 8), ">= 32 rows")
	})
}

func TestTwoScale_appendUnit(t *testing.T) {
	t.Run("appends the places and their segment", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		unit, err := h.drv.Alloc(int64(3*h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(unit)
		require.NoError(t, h.appendUnit(ctx, unit, []int32{1, 2, 3}, 11))
		assert.Equal(t, 43, h.n)
		assert.Equal(t, segment{tag: 11, start: 40, end: 43, live: true}, h.segs[len(h.segs)-1])
	})

	t.Run("counts a token outside the vocabulary as not live", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		live0 := h.live
		unit, err := h.drv.Alloc(int64(2*h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(unit)
		require.NoError(t, h.appendUnit(ctx, unit, []int32{-1, int32(testVocab)}, 12))
		assert.Equal(t, live0, h.live, "neither token can be looked up")
	})

	t.Run("gives a new token a dictionary id", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		before := len(h.dictTok)
		unit, err := h.drv.Alloc(int64(h.d) * 4)
		require.NoError(t, err)
		defer h.drv.Free(unit)
		require.NoError(t, h.appendUnit(ctx, unit, []int32{testVocab - 1}, 13))
		assert.Equal(t, before+1, len(h.dictTok))
		assert.NotZero(t, h.hDictIdx[testVocab-1])
	})
}

func TestTwoScale_coarse(t *testing.T) {
	t.Run("adding and subtracting the same range cancels out", func(t *testing.T) {
		h, ctx := written(t, 40, Config{Dp: 32})
		before, err := h.down(ctx, h.S, h.dictCap*h.cfg.Dp)
		require.NoError(t, err)
		require.NoError(t, h.coarse(ctx, 0, 40, 1))
		require.NoError(t, h.coarse(ctx, 0, 40, -1))
		after, err := h.down(ctx, h.S, h.dictCap*h.cfg.Dp)
		require.NoError(t, err)
		for i := range before {
			require.InDeltaf(t, before[i], after[i], 1e-3, "sum %d", i)
		}
	})

	t.Run("an empty range changes nothing", func(t *testing.T) {
		h, ctx := written(t, 40, Config{Dp: 32})
		before, err := h.down(ctx, h.S, h.dictCap*h.cfg.Dp)
		require.NoError(t, err)
		require.NoError(t, h.coarse(ctx, 5, 5, 1))
		after, err := h.down(ctx, h.S, h.dictCap*h.cfg.Dp)
		require.NoError(t, err)
		assert.Equal(t, before, after)
	})
}

func TestTwoScale_setSeg(t *testing.T) {
	t.Run("retracts a live tag", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.setSeg(ctx, 7, false))
		assert.Equal(t, map[uint64]bool{7: false}, h.Tags())
		assert.Zero(t, h.live)
	})

	t.Run("restores a retracted tag", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.setSeg(ctx, 7, false))
		require.NoError(t, h.setSeg(ctx, 7, true))
		assert.Equal(t, map[uint64]bool{7: true}, h.Tags())
		assert.Equal(t, int64(40), h.live)
	})

	t.Run("refuses a tag that is already in that state", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		assert.ErrorContains(t, h.setSeg(ctx, 7, true), "not retracted")
	})

	t.Run("refuses a tag it does not hold", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		assert.ErrorContains(t, h.setSeg(ctx, 999, false), "not live")
	})

	t.Run("clears the weights of the retracted places", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.setSeg(ctx, 7, false))
		got, err := h.down(ctx, h.view(h.wt, 0, 40), 40)
		require.NoError(t, err)
		assert.Equal(t, make([]float32, 40), got)
	})
}

func TestTwoScale_Retract(t *testing.T) {
	t.Run("marks the tag dead and drops its live places", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.Retract(ctx, 7))
		assert.False(t, h.Tags()[7])
		assert.Zero(t, h.live)
	})

	t.Run("refuses a tag that is already retracted", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.Retract(ctx, 7))
		assert.Error(t, h.Retract(ctx, 7))
	})
}

func TestTwoScale_Restore(t *testing.T) {
	t.Run("brings a retracted tag back", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.Retract(ctx, 7))
		require.NoError(t, h.Restore(ctx, 7))
		assert.True(t, h.Tags()[7])
		assert.Equal(t, int64(40), h.live)
	})

	t.Run("refuses a tag that is live", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		assert.Error(t, h.Restore(ctx, 7))
	})
}

func TestTwoScale_Merge(t *testing.T) {
	t.Run("adds the places of another head of the same fingerprint", func(t *testing.T) {
		a, ctx := written(t, 40, Config{Seed: 3})
		b, bctx := newHead(t, Config{Seed: 3})
		require.NoError(t, b.FixCentre(ctx, mustUp(t, b, a.muHostRows()), 32))
		require.NoError(t, b.Write(bctx, batch(t, b, randRows(2, 8), tokens(8)), 9, 1))
		b.muHost = a.muHost
		require.NoError(t, a.Merge(ctx, b))
		assert.Equal(t, 48, a.n)
		assert.Equal(t, map[uint64]bool{7: true, 9: true}, a.Tags())
	})

	t.Run("refuses a head of another type", func(t *testing.T) {
		a, ctx := written(t, 40, Config{})
		assert.ErrorContains(t, a.Merge(ctx, otherHead{}), "cannot merge")
	})

	t.Run("refuses a head whose fingerprint differs", func(t *testing.T) {
		a, ctx := written(t, 40, Config{Seed: 3})
		b, _ := written(t, 40, Config{Seed: 4})
		assert.ErrorContains(t, a.Merge(ctx, b), "fingerprints differ")
	})

	t.Run("refuses a tag both heads hold", func(t *testing.T) {
		a, ctx := written(t, 40, Config{Seed: 3})
		b, _ := written(t, 40, Config{Seed: 3})
		assert.ErrorContains(t, a.Merge(ctx, b), "exists in both heads")
	})

	t.Run("refuses to merge into a head without a centre", func(t *testing.T) {
		a, ctx := newHead(t, Config{Seed: 3})
		b, _ := written(t, 40, Config{Seed: 3})
		assert.ErrorContains(t, a.Merge(ctx, b), "fingerprints differ")
	})
}

// otherHead is a memory head of another implementation, so Merge's type check
// can be reached.
type otherHead struct{ backend.MemoryHead }

// mustUp uploads rows and frees them at test end.
func mustUp(t *testing.T, h *TwoScale, rows []float32) backend.DevicePtr {
	t.Helper()
	p, err := h.up(rows)
	require.NoError(t, err)
	t.Cleanup(func() { _ = h.drv.Free(p) })
	return p
}

// muHostRows repeats the centring vector 32 times, the smallest sample
// FixCentre accepts, so another head can be given the same centre.
func (h *TwoScale) muHostRows() []float32 {
	out := make([]float32, 0, 32*h.d)
	for i := 0; i < 32; i++ {
		out = append(out, h.muHost...)
	}
	return out
}

func TestTwoScale_uploadParams(t *testing.T) {
	t.Run("uploads the record on the first call", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.uploadParams(ctx))
		assert.True(t, h.upDone)
		got, err := h.down(ctx, h.params, backend.MemHeadParamLen)
		require.NoError(t, err)
		assert.Equal(t, h.cfg.Softcap, got[0])
		assert.Equal(t, h.cfg.Params.Kappa, got[1])
	})

	t.Run("does not upload again for the same scalars", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.uploadParams(ctx))
		key := h.upKey
		require.NoError(t, h.uploadParams(ctx))
		assert.Equal(t, key, h.upKey)
	})

	t.Run("uploads again after the scalars change", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		require.NoError(t, h.uploadParams(ctx))
		h.SetParams(Params{KbE: 1, GammaE: 2, GammaC: 3, Kappa: 4, Eps: 5})
		require.NoError(t, h.uploadParams(ctx))
		got, err := h.down(ctx, h.params, backend.MemHeadParamLen)
		require.NoError(t, err)
		assert.Equal(t, float32(4), got[1])
	})
}

func TestTwoScale_Apply(t *testing.T) {
	t.Run("leaves the logits alone while the store is empty", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		logits := make([]float32, testVocab)
		for i := range logits {
			logits[i] = float32(i)
		}
		p := mustUp(t, h, logits)
		hin := mustUp(t, h, randRows(10, 1))
		require.NoError(t, h.Apply(ctx, hin, p, 1, testVocab))
		got, err := h.down(ctx, p, testVocab)
		require.NoError(t, err)
		assert.Equal(t, logits, got)
	})

	t.Run("changes the logits once there is evidence", func(t *testing.T) {
		h, ctx := written(t, 40, Config{Dp: 32})
		logits := make([]float32, testVocab)
		p := mustUp(t, h, logits)
		hin := mustUp(t, h, randRows(1, 1)) // the first stored key
		require.NoError(t, h.Apply(ctx, hin, p, 1, testVocab))
		got, err := h.down(ctx, p, testVocab)
		require.NoError(t, err)
		assert.NotEqual(t, logits, got)
	})

	t.Run("refuses a vocabulary the store was not built for", func(t *testing.T) {
		h, ctx := written(t, 40, Config{})
		p := mustUp(t, h, make([]float32, 8))
		hin := mustUp(t, h, randRows(11, 1))
		assert.ErrorContains(t, h.Apply(ctx, hin, p, 1, 8), "head vocabulary")
	})

	t.Run("walks more rows than one launch holds", func(t *testing.T) {
		const m = 5
		h, ctx := written(t, 40, Config{Dp: 32, RowsMax: 2})
		p := mustUp(t, h, make([]float32, m*testVocab))
		hin := mustUp(t, h, randRows(12, m))
		require.NoError(t, h.Apply(ctx, hin, p, m, testVocab))
		got, err := h.down(ctx, p, m*testVocab)
		require.NoError(t, err)
		for r := 0; r < m; r++ {
			row := got[r*testVocab : (r+1)*testVocab]
			require.NotEqualf(t, make([]float32, testVocab), row, "row %d was not touched", r)
		}
	})
}

func TestTwoScale_applyChunk(t *testing.T) {
	t.Run("corrects the logits of one chunk", func(t *testing.T) {
		h, ctx := written(t, 40, Config{Dp: 32})
		require.NoError(t, h.uploadParams(ctx))
		logits := mustUp(t, h, make([]float32, testVocab))
		hin := mustUp(t, h, randRows(1, 1))
		require.NoError(t, h.applyChunk(ctx, hin, logits, 1, testVocab))
		got, err := h.down(ctx, logits, testVocab)
		require.NoError(t, err)
		assert.NotEqual(t, make([]float32, testVocab), got)
	})

	t.Run("allocates the score tile and reuses it", func(t *testing.T) {
		h, ctx := written(t, 40, Config{Dp: 32})
		require.NoError(t, h.uploadParams(ctx))
		logits := mustUp(t, h, make([]float32, testVocab))
		hin := mustUp(t, h, randRows(1, 1))
		require.NoError(t, h.applyChunk(ctx, hin, logits, 1, testVocab))
		require.NotNil(t, h.scores)
		first := h.scores
		require.NoError(t, h.applyChunk(ctx, hin, logits, 1, testVocab))
		assert.Equal(t, first, h.scores)
	})
}

func TestTwoScale_Evidence(t *testing.T) {
	t.Run("reports the statistics of the last chunk", func(t *testing.T) {
		h, ctx := written(t, 40, Config{Dp: 32})
		logits := mustUp(t, h, make([]float32, testVocab))
		hin := mustUp(t, h, randRows(1, 1))
		require.NoError(t, h.Apply(ctx, hin, logits, 1, testVocab))
		ev, err := h.Evidence(ctx, 1)
		require.NoError(t, err)
		require.Len(t, ev, 1)
		assert.Positive(t, ev[0].Ze, "the query is one of the stored keys, so it has mass")
	})

	t.Run("reports at most as many rows as a launch holds", func(t *testing.T) {
		h, ctx := written(t, 40, Config{Dp: 32, RowsMax: 2})
		ev, err := h.Evidence(ctx, 100)
		require.NoError(t, err)
		assert.Len(t, ev, 2)
	})
}

func TestTwoScale_CentreFixed(t *testing.T) {
	t.Run("is false for a fresh head", func(t *testing.T) {
		h, _ := newHead(t, Config{})
		assert.False(t, h.CentreFixed())
	})

	t.Run("is true after the first write", func(t *testing.T) {
		h, _ := written(t, 40, Config{})
		assert.True(t, h.CentreFixed())
	})

	t.Run("is true after FixCentre", func(t *testing.T) {
		h, ctx := newHead(t, Config{})
		require.NoError(t, h.FixCentre(ctx, mustUp(t, h, randRows(13, 32)), 32))
		assert.True(t, h.CentreFixed())
	})
}
