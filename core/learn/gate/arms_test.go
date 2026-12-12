package gate

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
)

// The outcomes here are fabricated: the properties of a paired test need a
// distribution the test knows.

func TestCompare(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	a, b := pair(r, 90, 0.12, 0.02)

	t.Run("passes a real gain over the control arm", func(t *testing.T) {
		c := Compare(Arm{Name: "learn", Out: a}, Arm{Name: "history", Out: b}, 5, 0.05)
		assert.True(t, c.Pass, c.String())
		assert.GreaterOrEqual(t, c.Gain, 5)
		assert.Less(t, c.P, 0.05)
		assert.Equal(t, 90, c.N)
	})

	t.Run("does not pass a gain below the required minimum", func(t *testing.T) {
		c := Compare(Arm{Name: "learn", Out: a}, Arm{Name: "history", Out: b}, 5, 0.05)
		assert.False(t, Compare(Arm{Name: "learn", Out: a}, Arm{Name: "history", Out: b}, c.Gain+1, 0.05).Pass)
	})

	t.Run("never passes an arm against itself", func(t *testing.T) {
		c := Compare(Arm{Name: "x", Out: a}, Arm{Name: "x", Out: a}, 0, 0.05)
		assert.False(t, c.Pass)
		assert.Zero(t, c.Gain)
	})

	t.Run("uses only as many items as the shorter arm has", func(t *testing.T) {
		assert.Equal(t, 10, Compare(Arm{Out: a}, Arm{Out: b[:10]}, 0, 0.05).N)
	})

	t.Run("no items never passes", func(t *testing.T) {
		c := Compare(Arm{Name: "a"}, Arm{Name: "b"}, 0, 0.05)
		assert.Zero(t, c.N)
		assert.False(t, c.Pass)
	})

	t.Run("a level of zero or less takes the default", func(t *testing.T) {
		assert.Equal(t, 0.05, Compare(Arm{Out: a}, Arm{Out: b}, 0, 0).Alpha)
		assert.Equal(t, 0.05, Compare(Arm{Out: a}, Arm{Out: b}, 0, -1).Alpha)
	})

	t.Run("the interval contains the rate difference", func(t *testing.T) {
		c := Compare(Arm{Out: a}, Arm{Out: b}, 0, 0.05)
		assert.LessOrEqual(t, c.Lo, c.GainPoints/100)
		assert.GreaterOrEqual(t, c.Hi, c.GainPoints/100)
	})
}

func TestContrast_String(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	a, b := pair(r, 90, 0.12, 0.02)

	t.Run("names both arms and says it is a gain", func(t *testing.T) {
		s := Compare(Arm{Name: "learn", Out: a}, Arm{Name: "history", Out: b}, 5, 0.05).String()
		assert.Contains(t, s, "learn vs history")
		assert.Contains(t, s, "GAIN")
	})

	t.Run("says so when there is no gain beyond the control", func(t *testing.T) {
		s := Compare(Arm{Name: "x", Out: a}, Arm{Name: "x", Out: a}, 0, 0.05).String()
		assert.Contains(t, s, "no gain beyond the control")
	})
}

func TestSeedNoise(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	a, b := pair(r, 90, 0.12, 0.02)

	t.Run("counts the items exactly one seed solved", func(t *testing.T) {
		c := Compare(Arm{Out: a}, Arm{Out: b}, 0, 0.05)
		n := SeedNoise(a, b)
		assert.Equal(t, 90, n.N)
		assert.Equal(t, c.OnlyTest+c.OnlyControl, n.Flips)
		assert.Equal(t, c.OnlyTest-c.OnlyControl, n.Net)
	})

	t.Run("the interval contains the flip rate", func(t *testing.T) {
		n := SeedNoise(a, b)
		assert.LessOrEqual(t, n.Lo, n.FlipRate)
		assert.GreaterOrEqual(t, n.Hi, n.FlipRate)
	})

	t.Run("two identical seeds flip nothing", func(t *testing.T) {
		n := SeedNoise(a, a)
		assert.Zero(t, n.Flips)
		assert.Zero(t, n.FlipRate)
		assert.Zero(t, n.Net)
	})

	t.Run("no items leaves the rate at zero", func(t *testing.T) {
		n := SeedNoise(nil, nil)
		assert.Zero(t, n.N)
		assert.Zero(t, n.FlipRate)
	})
}
