package kvcache

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestResidencePlan_Streaming(t *testing.T) {
	tests := []struct {
		name        string
		numResident int
		total       int
		want        bool
	}{
		{"all layers resident does not stream", 4, 4, false},
		{"a cold suffix streams", 3, 4, true},
		{"nothing resident streams", 0, 4, true},
		{"more resident than layers does not stream", 5, 4, false},
		{"empty model does not stream", 0, 0, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, ResidencePlan{NumResident: tc.numResident}.Streaming(tc.total))
		})
	}
}

func TestPlanResidence(t *testing.T) {
	t.Run("no limit keeps every layer resident", func(t *testing.T) {
		per := []int64{mb(60), mb(60), mb(70), mb(70)}
		p, err := PlanResidence(per, mb(500), 0, 0)
		require.NoError(t, err)
		assert.False(t, p.Streaming(len(per)), "no limit must not stream, got NumResident=%d", p.NumResident)
		assert.Equal(t, len(per), p.NumResident)
		assert.Equal(t, mb(260), p.ResidentBytes)
		assert.Equal(t, mb(500), p.FixedBytes)
		assert.Zero(t, p.LimitBytes)
		assert.Zero(t, p.SlotBytes)
		assert.Zero(t, p.PinnedBytes)
	})

	t.Run("a negative limit behaves like no limit", func(t *testing.T) {
		per := []int64{mb(10), mb(10)}
		p, err := PlanResidence(per, 0, -1, 0)
		require.NoError(t, err)
		assert.Equal(t, 2, p.NumResident)
		assert.Equal(t, mb(20), p.ResidentBytes)
	})

	t.Run("an empty model yields an empty plan", func(t *testing.T) {
		p, err := PlanResidence(nil, mb(10), mb(100), 0.5)
		require.NoError(t, err)
		assert.Zero(t, p.NumResident)
		assert.Zero(t, p.ResidentBytes)
		assert.False(t, p.Streaming(0))
	})

	t.Run("fits under the limit without streaming", func(t *testing.T) {
		per := []int64{mb(60), mb(60), mb(70), mb(70)}
		p, err := PlanResidence(per, mb(100), mb(400), 0)
		require.NoError(t, err)
		assert.False(t, p.Streaming(len(per)), "260+100 <= 400 must not stream")
		assert.Equal(t, mb(260), p.ResidentBytes)
		assert.Equal(t, mb(400), p.LimitBytes)
	})

	t.Run("exactly at the limit still fits", func(t *testing.T) {
		per := []int64{mb(100), mb(100)}
		p, err := PlanResidence(per, mb(100), mb(300), 0)
		require.NoError(t, err)
		assert.False(t, p.Streaming(len(per)))
	})

	t.Run("streams a cold suffix", func(t *testing.T) {
		per := []int64{mb(50), mb(50), mb(50), mb(50), mb(50), mb(50)}
		p, err := PlanResidence(per, mb(20), mb(300), 0)
		require.NoError(t, err)
		assert.True(t, p.Streaming(len(per)))
		assert.Equal(t, 3, p.NumResident)
		assert.Equal(t, mb(150), p.ResidentBytes)
		assert.Equal(t, mb(50), p.SlotBytes)
		assert.Zero(t, p.PinnedBytes)
	})

	t.Run("slot size follows the largest layer", func(t *testing.T) {
		per := []int64{mb(40), mb(40), mb(40), mb(80), mb(40), mb(40), mb(40), mb(40), mb(40), mb(40), mb(40)}
		p, err := PlanResidence(per, mb(20), mb(440), 0)
		require.NoError(t, err)
		require.True(t, p.Streaming(len(per)))
		assert.Equal(t, mb(80), p.SlotBytes)
		assert.LessOrEqual(t, p.FixedBytes+p.ResidentBytes+2*p.SlotBytes, p.LimitBytes)
	})

	t.Run("the first layer is always resident", func(t *testing.T) {
		per := []int64{mb(50), mb(50), mb(50), mb(50), mb(50), mb(50)}
		p, err := PlanResidence(per, mb(20), mb(300), 0)
		require.NoError(t, err)
		assert.GreaterOrEqual(t, p.NumResident, 1)
	})

	t.Run("a limit that cannot hold three layers plus two slots errors", func(t *testing.T) {
		per := []int64{mb(70), mb(70), mb(70), mb(70)}
		_, err := PlanResidence(per, mb(10), mb(200), 0)
		assert.ErrorContains(t, err, "too small")
	})

	t.Run("a fixed cost above the limit errors", func(t *testing.T) {
		per := []int64{mb(10), mb(10), mb(10), mb(10)}
		_, err := PlanResidence(per, mb(500), mb(100), 0)
		assert.Error(t, err)
	})

	t.Run("the pinned ratio reserves a pool and shrinks the resident set", func(t *testing.T) {
		per := make([]int64, 8)
		for i := range per {
			per[i] = mb(50)
		}
		p, err := PlanResidence(per, mb(20), mb(360), 0.5)
		require.NoError(t, err)
		assert.True(t, p.Streaming(len(per)))
		assert.Equal(t, float32(0.5), p.PinnedRatio)
		assert.LessOrEqual(t, p.ResidentBytes+p.PinnedBytes+2*p.SlotBytes+p.FixedBytes, p.LimitBytes, "budget invariant")
		assert.Positive(t, p.PinnedBytes, "expected a non-zero pinned-row pool with pinnedRatio 0.5")

		p0, err := PlanResidence(per, mb(20), mb(360), 0)
		require.NoError(t, err)
		assert.Less(t, p.NumResident, p0.NumResident, "pinned-row pool should reduce resident layers")
	})

	t.Run("the pinned ratio is clamped into [0, 0.95]", func(t *testing.T) {
		per := make([]int64, 8)
		for i := range per {
			per[i] = mb(50)
		}
		neg, err := PlanResidence(per, mb(20), mb(360), -0.5)
		require.NoError(t, err)
		assert.Zero(t, neg.PinnedRatio)
		assert.Zero(t, neg.PinnedBytes)

		high, err := PlanResidence(per, mb(20), mb(360), 7)
		require.NoError(t, err)
		assert.Equal(t, float32(0.95), high.PinnedRatio)
		assert.LessOrEqual(t, high.ResidentBytes+high.PinnedBytes+2*high.SlotBytes+high.FixedBytes, high.LimitBytes)
	})

	t.Run("the budget invariant holds across many shapes", func(t *testing.T) {
		for _, layers := range []int{4, 8, 24, 42} {
			for _, ratio := range []float32{0, 0.1, 0.5, 0.9} {
				per := make([]int64, layers)
				for i := range per {
					per[i] = mb(int64(40 + i%3*10))
				}
				limit := mb(int64(layers) * 25)
				p, err := PlanResidence(per, mb(30), limit, ratio)
				if err != nil {
					continue
				}
				assert.LessOrEqual(t, p.FixedBytes+p.ResidentBytes+p.PinnedBytes+2*p.SlotBytes, limit,
					"layers=%d ratio=%v", layers, ratio)
				assert.GreaterOrEqual(t, p.PinnedBytes, int64(0))
				assert.GreaterOrEqual(t, p.NumResident, 1)
				assert.LessOrEqual(t, p.NumResident, layers)
			}
		}
	})
}
