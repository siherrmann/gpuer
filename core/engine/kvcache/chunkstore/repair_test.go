package chunkstore

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestClampRepairRatio(t *testing.T) {
	t.Run("a ratio of zero or less is the default", func(t *testing.T) {
		assert.Equal(t, RepairRatioDefault, ClampRepairRatio(0))
		assert.Equal(t, RepairRatioDefault, ClampRepairRatio(-1))
	})

	t.Run("a ratio inside the bounds is kept", func(t *testing.T) {
		assert.Equal(t, 0.2, ClampRepairRatio(0.2))
	})

	t.Run("a ratio outside them is clamped", func(t *testing.T) {
		assert.Equal(t, RepairRatioMin, ClampRepairRatio(0.001))
		assert.Equal(t, RepairRatioMax, ClampRepairRatio(0.9))
	})
}

func TestSelectRepairTokens(t *testing.T) {
	// dev has a sawtooth of small deviations plus two clear outliers.
	dev := make([]float32, 100)
	for i := range dev {
		dev[i] = float32(i % 10)
	}
	dev[37], dev[88] = 50, 60

	t.Run("picks the default share of the tokens", func(t *testing.T) {
		assert.Len(t, SelectRepairTokens(dev, 0, nil), 15)
	})

	t.Run("picks the highest deviations", func(t *testing.T) {
		sel := SelectRepairTokens(dev, 0, nil)
		assert.Contains(t, sel, 37)
		assert.Contains(t, sel, 88)
	})

	t.Run("the result is ascending", func(t *testing.T) {
		sel := SelectRepairTokens(dev, 0, nil)
		for i := 1; i < len(sel); i++ {
			require.Greaterf(t, sel[i], sel[i-1], "position %d", i)
		}
	})

	t.Run("the ratio is clamped", func(t *testing.T) {
		assert.Len(t, SelectRepairTokens(dev, 0.9, nil), 30)
		assert.Len(t, SelectRepairTokens(dev, 0.001, nil), 5)
	})

	t.Run("the tokens the caller must include are included", func(t *testing.T) {
		sel := SelectRepairTokens(dev, 0.05, []int{0, 99})
		require.NotEmpty(t, sel)
		assert.Equal(t, 0, sel[0])
		assert.Equal(t, 99, sel[len(sel)-1])
	})

	t.Run("a token outside the range is ignored", func(t *testing.T) {
		sel := SelectRepairTokens(dev, 0.05, []int{-1, 1000})
		for _, i := range sel {
			require.GreaterOrEqual(t, i, 0)
			require.Less(t, i, len(dev))
		}
	})

	t.Run("the selection is deterministic", func(t *testing.T) {
		assert.Equal(t, SelectRepairTokens(dev, 0.15, nil), SelectRepairTokens(dev, 0.15, nil))
	})

	t.Run("equal deviations break toward the earlier token", func(t *testing.T) {
		flat := make([]float32, 10)
		assert.Equal(t, []int{0}, SelectRepairTokens(flat, 0.05, nil))
	})

	t.Run("no deviation at all selects nothing", func(t *testing.T) {
		assert.Empty(t, SelectRepairTokens(nil, 0.15, nil))
	})
}

func TestLoadHandle_ObserveDeviation(t *testing.T) {
	// handle is a load in flight, which is what reports a repair set.
	handle := func(t *testing.T) LoadHandle {
		t.Helper()
		s, m, toks, _ := linStore(t, QuantQ8_0, 4, 768)
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		h, err := s.Load(context.Background(), m, pm.Hits, NewRegionBuffer(m.Geom), 0, LoadOpts{Window: 2})
		require.NoError(t, err)
		t.Cleanup(h.Cancel)
		return h
	}

	t.Run("returns the selected tokens", func(t *testing.T) {
		h := handle(t)
		r, ok := h.(Repairer)
		require.True(t, ok, "a load handle repairs seams")
		dev := make([]float32, 100)
		dev[40] = 9
		sel := r.ObserveDeviation(1, dev, 0.05, nil)
		require.Len(t, sel, 5)
		assert.Contains(t, sel, 40)
	})

	t.Run("the selection applies from the layer after the observation", func(t *testing.T) {
		h := handle(t)
		r := h.(Repairer)
		dev := make([]float32, 100)
		dev[40] = 9
		r.ObserveDeviation(1, dev, 0.05, nil)
		assert.Nil(t, h.RepairSet(1), "the layer it was measured at is already done")
		assert.Len(t, h.RepairSet(2), 5)
		assert.Len(t, h.RepairSet(3), 5)
	})

	t.Run("a second observation replaces the first", func(t *testing.T) {
		h := handle(t)
		r := h.(Repairer)
		dev := make([]float32, 100)
		dev[40] = 9
		r.ObserveDeviation(1, dev, 0.05, nil)
		r.ObserveDeviation(2, dev, 0.3, nil)
		assert.Nil(t, h.RepairSet(2))
		assert.Len(t, h.RepairSet(3), 30)
	})
}
