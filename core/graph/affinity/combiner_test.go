package affinity

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWeights_Score(t *testing.T) {
	t.Run("is the weighted sum of the channels", func(t *testing.T) {
		assert.InDelta(t, 1*1+0.6*2+0.5*3+0*4, handWeights().Score([]float32{1, 2, 3, 4}), 1e-6)
	})

	t.Run("a channel of weight zero does not score", func(t *testing.T) {
		assert.Zero(t, handWeights().Score([]float32{0, 0, 0, 100}))
	})

	t.Run("is zero for all-zero channels", func(t *testing.T) {
		assert.Zero(t, handWeights().Score([]float32{0, 0, 0, 0}))
	})

	t.Run("panics on a channel count mismatch", func(t *testing.T) {
		assert.PanicsWithValue(t, "affinity: channel count mismatch", func() {
			handWeights().Score([]float32{1, 2})
		})
	})
}

func TestNewCombiner(t *testing.T) {
	t.Run("starts at the prior", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 1e-3)
		require.NotNil(t, c)
		assert.Equal(t, handW, c.W)
		assert.Equal(t, handW, c.Prior)
		assert.Equal(t, 1e-3, c.L2)
		assert.Zero(t, c.B)
		assert.Zero(t, c.Version)
	})

	t.Run("copies the names and the prior", func(t *testing.T) {
		prior := append([]float64(nil), handW...)
		c := NewCombiner(chNames, prior, 0)
		prior[0] = 99
		assert.Equal(t, handW[0], c.Prior[0])
	})

	t.Run("clamps a negative prior to zero", func(t *testing.T) {
		c := NewCombiner([]string{"a", "b"}, []float64{-1, 2}, 0)
		assert.Equal(t, []float64{0, 2}, c.W)
		assert.Equal(t, []float64{0, 2}, c.Prior)
	})

	t.Run("panics when the names and the prior disagree", func(t *testing.T) {
		assert.PanicsWithValue(t, "affinity: names/prior length mismatch", func() {
			NewCombiner(chNames, []float64{1}, 0)
		})
	})
}

func TestCombiner_Weights(t *testing.T) {
	t.Run("carries the version and the current weights", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		fitStream(c, 6, []float64{1, 1, 1, 1}, 0, 5, 32, 0.1)
		w := c.Weights()
		assert.Equal(t, c.Version, w.Version)
		assert.Equal(t, c.W, w.W)
	})

	t.Run("is a snapshot that later fits do not change", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		w := c.Weights()
		fitStream(c, 6, []float64{1, 1, 1, 1}, 0, 10, 32, 0.1)
		assert.Equal(t, handW[0], w.W[0])
		assert.Zero(t, w.Version)
	})
}

func TestCombiner_Score(t *testing.T) {
	t.Run("is the score of the current weights", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		x := []float32{1, 2, 3, 4}
		assert.Equal(t, c.Weights().Score(x), c.Score(x))
	})

	t.Run("never goes negative, because the weights cannot", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		fitStream(c, 4, []float64{2, -2, 1, 0}, 0, 500, 64, 0.1)
		assert.GreaterOrEqual(t, c.Score([]float32{1, 1, 1, 1}), float32(0))
	})
}

func TestCombiner_Predict(t *testing.T) {
	t.Run("is a half at the bias alone", func(t *testing.T) {
		c := NewCombiner(chNames, []float64{0, 0, 0, 0}, 0)
		assert.InDelta(t, 0.5, c.Predict([]float32{0, 0, 0, 0}), 1e-12)
	})

	t.Run("rises with a positively weighted channel", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		assert.Greater(t, c.Predict([]float32{1, 0, 0, 0}), c.Predict([]float32{0, 0, 0, 0}))
	})

	t.Run("stays a probability", func(t *testing.T) {
		c := NewCombiner(chNames, []float64{100, 0, 0, 0}, 0)
		// A score of 100 saturates float64 at exactly 1; what matters is that
		// it never leaves [0, 1] and never becomes a NaN.
		for _, x := range [][]float32{{1, 0, 0, 0}, {0, 0, 0, 0}, {1e6, 0, 0, 0}} {
			p := c.Predict(x)
			require.Falsef(t, math.IsNaN(p), "%v gave a NaN", x)
			require.GreaterOrEqualf(t, p, 0.0, "%v", x)
			require.LessOrEqualf(t, p, 1.0, "%v", x)
		}
	})

	t.Run("panics on a channel count mismatch", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		assert.Panics(t, func() { c.Predict([]float32{1, 2, 3, 4, 5}) })
	})
}

func TestSigmoid(t *testing.T) {
	t.Run("is a half at zero", func(t *testing.T) {
		assert.Equal(t, 0.5, sigmoid(0))
	})

	t.Run("is symmetric about a half", func(t *testing.T) {
		for _, z := range []float64{0.5, 2, 10} {
			assert.InDeltaf(t, 1.0, sigmoid(z)+sigmoid(-z), 1e-12, "z=%v", z)
		}
	})

	t.Run("saturates without overflowing", func(t *testing.T) {
		assert.InDelta(t, 1.0, sigmoid(800), 1e-12)
		assert.InDelta(t, 0.0, sigmoid(-800), 1e-12)
		assert.False(t, math.IsNaN(sigmoid(-800)))
	})

	t.Run("rises", func(t *testing.T) {
		assert.Less(t, sigmoid(-1), sigmoid(0))
		assert.Less(t, sigmoid(0), sigmoid(1))
	})
}

func TestCombiner_Fit(t *testing.T) {
	t.Run("reaches the generating mixture from the hand weighting", func(t *testing.T) {
		trueW := []float64{0.3, 1.8, 0.9, 1.4}
		c := NewCombiner(chNames, handW, 1e-4)
		fitStream(c, 1, trueW, -1.5, 4000, 64, 0.1)
		for k := range trueW {
			assert.InDeltaf(t, trueW[k], c.W[k], 0.12, "channel %d", k)
		}
		assert.Equal(t, uint64(4000), c.Version)
	})

	t.Run("the regularisation holds the weights at the prior", func(t *testing.T) {
		trueW := []float64{3, 0, 0, 0}
		strong := NewCombiner(chNames, handW, 50)
		fitStream(strong, 2, trueW, -1, 20, 32, 0.1)
		weak := NewCombiner(chNames, handW, 0)
		fitStream(weak, 2, trueW, -1, 20, 32, 0.1)
		dS := math.Abs(strong.W[0] - handW[0])
		dW := math.Abs(weak.W[0] - handW[0])
		assert.Less(t, dS, dW/2)
	})

	t.Run("without a signal the weights do not drift", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0.3)
		fitStream(c, 3, []float64{0, 0, 0, 0}, 0, 3000, 64, 0.05)
		for k := range handW {
			assert.InDeltaf(t, handW[k], c.W[k], 0.2, "channel %d", k)
		}
	})

	t.Run("clamps an anti-correlated channel at zero", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		fitStream(c, 4, []float64{2, -2, 1, 0}, 0, 1500, 64, 0.1)
		for k, w := range c.W {
			require.GreaterOrEqualf(t, w, 0.0, "channel %d went negative", k)
		}
		assert.LessOrEqual(t, c.W[chSim], 0.05)
	})

	t.Run("is deterministic", func(t *testing.T) {
		run := func() Weights {
			c := NewCombiner(chNames, handW, 1e-3)
			fitStream(c, 5, []float64{0.5, 1, 1, 1}, -1, 200, 32, 0.05)
			return c.Weights()
		}
		a, b := run(), run()
		assert.Equal(t, a, b)
		assert.Equal(t, uint64(200), a.Version)
	})

	t.Run("an empty batch changes nothing and keeps the version", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		assert.Zero(t, c.Fit(nil, 0.1))
		assert.Zero(t, c.Version)
		assert.Equal(t, handW, c.W)
	})

	t.Run("returns the mean log loss before the step", func(t *testing.T) {
		c := NewCombiner(chNames, []float64{0, 0, 0, 0}, 0)
		// Every prediction is a half, so the loss is ln 2.
		loss := c.Fit([]Sample{{X: []float32{0, 0, 0, 0}, Y: 1}}, 0.1)
		assert.InDelta(t, math.Ln2, loss, 1e-9)
	})

	t.Run("panics on a sample of the wrong width", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		assert.PanicsWithValue(t, "affinity: channel count mismatch", func() {
			c.Fit([]Sample{{X: []float32{1}, Y: 1}}, 0.1)
		})
	})

	t.Run("accepts a fractional label", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 0)
		loss := c.Fit([]Sample{{X: []float32{1, 0, 0, 0}, Y: 0.5}}, 0.1)
		assert.Positive(t, loss)
		assert.Equal(t, uint64(1), c.Version)
	})
}

func TestCombiner_Marshal(t *testing.T) {
	t.Run("a restored combiner continues identically", func(t *testing.T) {
		a := NewCombiner(chNames, handW, 1e-3)
		fitStream(a, 11, []float64{1, 0.5, 2, 1}, -1, 50, 32, 0.1)
		b, err := UnmarshalCombiner(a.Marshal())
		require.NoError(t, err)
		fitStream(a, 12, []float64{1, 0.5, 2, 1}, -1, 50, 32, 0.1)
		fitStream(b, 12, []float64{1, 0.5, 2, 1}, -1, 50, 32, 0.1)
		assert.Equal(t, a, b)
	})

	t.Run("carries the learning state, not only the weights", func(t *testing.T) {
		a := NewCombiner(chNames, handW, 1e-3)
		fitStream(a, 13, []float64{1, 1, 1, 1}, 0, 10, 32, 0.1)
		b, err := UnmarshalCombiner(a.Marshal())
		require.NoError(t, err)
		assert.Equal(t, a.g2, b.g2)
		assert.Equal(t, a.gb2, b.gb2)
		assert.Equal(t, a.Prior, b.Prior)
		assert.Equal(t, a.L2, b.L2)
		assert.Equal(t, a.B, b.B)
	})

	t.Run("is deterministic", func(t *testing.T) {
		c := NewCombiner(chNames, handW, 1e-3)
		fitStream(c, 14, []float64{1, 1, 1, 1}, 0, 5, 32, 0.1)
		assert.Equal(t, c.Marshal(), c.Marshal())
	})
}

func TestUnmarshalCombiner(t *testing.T) {
	c := NewCombiner(chNames, handW, 1e-3)
	fitStream(c, 15, []float64{1, 1, 1, 1}, 0, 5, 32, 0.1)
	full := c.Marshal()

	t.Run("parses what Marshal wrote", func(t *testing.T) {
		back, err := UnmarshalCombiner(full)
		require.NoError(t, err)
		assert.Equal(t, full, back.Marshal())
	})

	t.Run("refuses every truncation", func(t *testing.T) {
		for i := 0; i < len(full); i++ {
			_, err := UnmarshalCombiner(full[:i])
			require.Errorf(t, err, "%d bytes accepted", i)
		}
	})

	t.Run("refuses trailing bytes", func(t *testing.T) {
		_, err := UnmarshalCombiner(append(append([]byte(nil), full...), 0))
		assert.Error(t, err)
	})
}
