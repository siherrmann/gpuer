package draftindex

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newAdaptive is a budget policy started at max.
func newAdaptive(max int) *adaptive {
	var a adaptive
	a.init(max)
	return &a
}

func TestAdaptive_init(t *testing.T) {
	t.Run("starts at the full budget", func(t *testing.T) {
		a := newAdaptive(64)
		assert.Equal(t, 64, a.max)
		assert.Equal(t, 64, a.budget)
		assert.Equal(t, 0.5, a.ema)
		assert.Equal(t, probeBase, a.backf)
	})

	t.Run("re-initialising forgets the history", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(10, 0)
		a.feedback(10, 0)
		require.Zero(t, a.budget)
		a.init(64)
		assert.Equal(t, 64, a.budget)
		assert.Zero(t, a.zeroRun)
	})
}

func TestAdaptive_effective(t *testing.T) {
	t.Run("is the smaller of the request and the budget", func(t *testing.T) {
		a := newAdaptive(64)
		assert.Equal(t, 16, a.effective(16))
		assert.Equal(t, 64, a.effective(1000))
	})

	t.Run("a zero budget does not look up while it cools down", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(10, 0)
		a.feedback(10, 0)
		require.Zero(t, a.budget)
		assert.Zero(t, a.effective(64))
	})

	t.Run("after the cool-down it probes with a small budget", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(10, 0)
		a.feedback(10, 0)
		probes := 0
		for i := 0; i < probeBase; i++ {
			if a.effective(64) > 0 {
				probes++
			}
		}
		assert.Equal(t, 1, probes, "one probe at the end of the cool-down")
		assert.True(t, a.probing)
		assert.Equal(t, minBudget*2, a.effective(64), "a probe drafts a few tokens, not the full budget")
	})
}

func TestAdaptive_feedback(t *testing.T) {
	t.Run("a round without a draft is no evidence", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(0, 0)
		assert.Equal(t, 64, a.budget)
		assert.Zero(t, a.rounds)
	})

	t.Run("a well accepted draft grows the budget", func(t *testing.T) {
		a := newAdaptive(64)
		a.budget = 8
		a.feedback(10, 8)
		assert.Equal(t, 16, a.budget)
	})

	t.Run("the budget never passes the maximum", func(t *testing.T) {
		a := newAdaptive(64)
		for i := 0; i < 10; i++ {
			a.feedback(10, 10)
		}
		assert.Equal(t, 64, a.budget)
	})

	t.Run("a mostly rejected draft halves it", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(10, 1)
		assert.Equal(t, 32, a.budget)
	})

	t.Run("it never halves below the floor", func(t *testing.T) {
		a := newAdaptive(64)
		for i := 0; i < 20; i++ {
			a.feedback(10, 1)
			if a.budget == 0 {
				break
			}
		}
		assert.LessOrEqual(t, a.budget, minBudget)
	})

	t.Run("two total misses stop the lookups", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(5, 0)
		require.Equal(t, 1, a.zeroRun)
		a.feedback(5, 0)
		assert.Zero(t, a.budget)
		assert.Equal(t, probeBase, a.cool)
	})

	t.Run("a long run of near misses stops them too", func(t *testing.T) {
		a := newAdaptive(64)
		for i := 0; i < 6; i++ {
			a.feedback(100, 1) // never a total miss, but a hopeless rate
		}
		assert.Zero(t, a.budget)
	})

	t.Run("an accepted probe puts the budget back", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(5, 0)
		a.feedback(5, 0)
		for a.effective(64) == 0 {
		}
		a.feedback(4, 4)
		assert.Equal(t, 32, a.budget, "half the maximum")
		assert.Equal(t, probeBase, a.backf, "the back-off is reset")
	})

	t.Run("a rejected probe backs the cool-down off exponentially", func(t *testing.T) {
		a := newAdaptive(64)
		a.feedback(5, 0)
		a.feedback(5, 0)
		last := 0
		for i := 0; i < 4; i++ {
			for a.effective(64) == 0 {
			}
			a.feedback(4, 0)
			require.Greaterf(t, a.cool, last, "probe %d", i)
			last = a.cool
		}
		assert.LessOrEqual(t, a.cool, probeLimit)
	})
}

func TestAdaptive_window(t *testing.T) {
	t.Run("starts a little above the typical accepted run", func(t *testing.T) {
		assert.Equal(t, 5, newAdaptive(64).window(64), "the initial estimate is 2 accepted tokens")
	})

	t.Run("grows with the accepted runs", func(t *testing.T) {
		a := newAdaptive(64)
		before := a.window(64)
		for i := 0; i < 20; i++ {
			a.feedback(10, 10)
		}
		assert.Greater(t, a.window(64), before)
	})

	t.Run("shrinks when the drafts stop being accepted", func(t *testing.T) {
		a := newAdaptive(64)
		for i := 0; i < 20; i++ {
			a.feedback(10, 10)
		}
		before := a.window(64)
		for i := 0; i < 40; i++ {
			a.feedback(10, 0)
			a.budget = 64 // keep it out of the cool-down for this test
			a.zeroRun = 0
		}
		assert.Less(t, a.window(64), before)
	})

	t.Run("stays within one and the limit", func(t *testing.T) {
		a := newAdaptive(64)
		for i := 0; i < 50; i++ {
			a.feedback(64, 64)
		}
		assert.Equal(t, 3, a.window(3))
		assert.Equal(t, 1, a.window(1))
		assert.Equal(t, 1, a.window(0))
	})
}
