package memhead

import (
	"bytes"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// roundTrip writes h and loads it into a fresh head of the same configuration.
func roundTrip(t *testing.T, h *TwoScale, cfg Config, live bool) (*TwoScale, backend.DriverContext) {
	t.Helper()
	var buf bytes.Buffer
	if live {
		require.NoError(t, h.MarshalLive(&buf))
	} else {
		require.NoError(t, h.Marshal(&buf))
	}
	loaded, ctx := newHead(t, cfg)
	require.NoError(t, loaded.Unmarshal(ctx, &buf))
	return loaded, ctx
}

func TestTwoScale_Marshal(t *testing.T) {
	cfg := Config{Seed: 3, Dp: 32}

	t.Run("writes a file Unmarshal reads back", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		loaded, _ := roundTrip(t, h, cfg, false)
		assert.Equal(t, h.n, loaded.n)
		assert.Equal(t, h.live, loaded.live)
		assert.Equal(t, h.Tags(), loaded.Tags())
		assert.Equal(t, h.Fingerprint(), loaded.Fingerprint())
	})

	t.Run("keeps the retracted tags, so Restore still works", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1))
		require.NoError(t, h.Retract(ctx, 9))
		loaded, lctx := roundTrip(t, h, cfg, false)
		assert.Equal(t, map[uint64]bool{7: true, 9: false}, loaded.Tags())
		assert.NoError(t, loaded.Restore(lctx, 9))
	})

	t.Run("carries the scalars and the centring vector", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		h.SetParams(Params{KbE: 3, GammaE: 4, GammaC: 5, Kappa: 6, Eps: 7})
		loaded, _ := roundTrip(t, h, cfg, false)
		assert.Equal(t, h.GetParams(), loaded.GetParams())
		assert.Equal(t, h.muHost, loaded.muHost)
	})

	t.Run("writes the same bytes twice", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		var a, b bytes.Buffer
		require.NoError(t, h.Marshal(&a))
		require.NoError(t, h.Marshal(&b))
		assert.Equal(t, a.Bytes(), b.Bytes())
	})

	t.Run("writes an empty head", func(t *testing.T) {
		h, _ := newHead(t, cfg)
		var buf bytes.Buffer
		require.NoError(t, h.Marshal(&buf))
		assert.NotEmpty(t, buf.Bytes())
	})
}

func TestTwoScale_MarshalLive(t *testing.T) {
	cfg := Config{Seed: 3, Dp: 32}

	t.Run("drops the retracted places from the file", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1))
		require.NoError(t, h.Retract(ctx, 9))
		loaded, _ := roundTrip(t, h, cfg, true)
		assert.Equal(t, map[uint64]bool{7: true}, loaded.Tags())
		assert.Equal(t, 40, loaded.n, "the keys of the dropped tag are gone")
	})

	t.Run("a dropped tag cannot be restored", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1))
		require.NoError(t, h.Retract(ctx, 9))
		loaded, lctx := roundTrip(t, h, cfg, true)
		assert.Error(t, loaded.Restore(lctx, 9))
	})

	t.Run("is the same file as Marshal when nothing is retracted", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		var all, live bytes.Buffer
		require.NoError(t, h.Marshal(&all))
		require.NoError(t, h.MarshalLive(&live))
		assert.Equal(t, all.Bytes(), live.Bytes())
	})

	t.Run("writes a smaller file once something is retracted", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1))
		require.NoError(t, h.Retract(ctx, 9))
		var all, live bytes.Buffer
		require.NoError(t, h.Marshal(&all))
		require.NoError(t, h.MarshalLive(&live))
		assert.Less(t, live.Len(), all.Len())
	})
}

func TestTwoScale_Dead(t *testing.T) {
	cfg := Config{Seed: 3, Dp: 32}

	t.Run("is nothing while every tag is live", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		places, tags := h.Dead()
		assert.Zero(t, places)
		assert.Zero(t, tags)
	})

	t.Run("counts the places and tags MarshalLive would drop", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1))
		require.NoError(t, h.Retract(ctx, 9))
		places, tags := h.Dead()
		assert.Equal(t, 8, places)
		assert.Equal(t, 1, tags)
	})

	t.Run("counts a restored tag as live again", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		require.NoError(t, h.Retract(ctx, 7))
		require.NoError(t, h.Restore(ctx, 7))
		places, tags := h.Dead()
		assert.Zero(t, places)
		assert.Zero(t, tags)
	})
}

func TestTwoScale_marshal(t *testing.T) {
	cfg := Config{Seed: 3, Dp: 32}

	t.Run("starts with the magic of the format", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		var buf bytes.Buffer
		require.NoError(t, h.marshal(&buf, false))
		assert.Equal(t, magic, string(buf.Bytes()[:len(magic)]))
	})

	t.Run("renumbers the segments of a live-only file", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		require.NoError(t, h.Retract(ctx, 7))
		require.NoError(t, h.Write(ctx, batch(t, h, randRows(2, 8), tokens(8)), 9, 1))
		loaded, _ := roundTrip(t, h, cfg, true)
		require.Len(t, loaded.segs, 1)
		assert.Equal(t, segment{tag: 9, start: 0, end: 8, live: true}, loaded.segs[0],
			"the surviving tag starts at zero in the new file")
	})

	t.Run("writes every place of a store larger than one chunk", func(t *testing.T) {
		h, _ := written(t, 5000, cfg)
		loaded, _ := roundTrip(t, h, cfg, false)
		assert.Equal(t, 5000, loaded.n)
		assert.Equal(t, h.live, loaded.live)
	})
}

func TestTwoScale_Unmarshal(t *testing.T) {
	cfg := Config{Seed: 3, Dp: 32}

	t.Run("rebuilds the coarse sums, so Apply gives the same logits", func(t *testing.T) {
		h, ctx := written(t, 40, cfg)
		logits := make([]float32, testVocab)
		want := mustUp(t, h, logits)
		hin := mustUp(t, h, randRows(1, 1))
		require.NoError(t, h.Apply(ctx, hin, want, 1, testVocab))
		wantGot, err := h.down(ctx, want, testVocab)
		require.NoError(t, err)

		loaded, lctx := roundTrip(t, h, cfg, false)
		got := mustUp(t, loaded, logits)
		lhin := mustUp(t, loaded, randRows(1, 1))
		require.NoError(t, loaded.Apply(lctx, lhin, got, 1, testVocab))
		gotGot, err := loaded.down(lctx, got, testVocab)
		require.NoError(t, err)
		for i := range wantGot {
			require.InDeltaf(t, wantGot[i], gotGot[i], 1e-3, "logit %d", i)
		}
	})

	t.Run("refuses a head that is not empty", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		var buf bytes.Buffer
		require.NoError(t, h.Marshal(&buf))
		target, ctx := written(t, 40, cfg)
		assert.ErrorContains(t, target.Unmarshal(ctx, &buf), "needs an empty head")
	})

	t.Run("refuses a file that is not a memory head", func(t *testing.T) {
		h, ctx := newHead(t, cfg)
		assert.ErrorContains(t, h.Unmarshal(ctx, bytes.NewReader([]byte("not a head at all"))), "not a memory-head file")
	})

	t.Run("refuses a truncated file", func(t *testing.T) {
		src, _ := written(t, 40, cfg)
		var buf bytes.Buffer
		require.NoError(t, src.Marshal(&buf))
		h, ctx := newHead(t, cfg)
		assert.Error(t, h.Unmarshal(ctx, bytes.NewReader(buf.Bytes()[:len(magic)+8])))
	})

	t.Run("refuses a file whose feature seed differs", func(t *testing.T) {
		src, _ := written(t, 40, Config{Seed: 3, Dp: 32})
		var buf bytes.Buffer
		require.NoError(t, src.Marshal(&buf))
		h, ctx := newHead(t, Config{Seed: 4, Dp: 32})
		assert.ErrorContains(t, h.Unmarshal(ctx, &buf), "fingerprint mismatch")
	})

	t.Run("refuses a file whose dimension differs", func(t *testing.T) {
		src, _ := written(t, 40, Config{Seed: 3, Dp: 32})
		var buf bytes.Buffer
		require.NoError(t, src.Marshal(&buf))
		h, ctx := newHead(t, Config{Seed: 3, Dp: 32, Dim: testDim * 2})
		assert.ErrorContains(t, h.Unmarshal(ctx, &buf), "fingerprint mismatch")
	})

	t.Run("fixes the centre of the loaded head", func(t *testing.T) {
		h, _ := written(t, 40, cfg)
		loaded, _ := roundTrip(t, h, cfg, false)
		assert.True(t, loaded.CentreFixed())
	})

	t.Run("loads an empty head", func(t *testing.T) {
		src, _ := newHead(t, cfg)
		loaded, _ := roundTrip(t, src, cfg, false)
		assert.Zero(t, loaded.n)
		assert.Empty(t, loaded.Tags())
	})
}
