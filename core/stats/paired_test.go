package stats

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// logFactorials is the table pairedUpperTail takes its multinomial
// coefficients from.
func logFactorials(n int) []float64 {
	lf := make([]float64, n+1)
	for i := 1; i <= n; i++ {
		lf[i] = lf[i-1] + math.Log(float64(i))
	}
	return lf
}

func TestBinomUpper(t *testing.T) {
	t.Run("matches the exact upper tail", func(t *testing.T) {
		assert.InDelta(t, 0.5, BinomUpper(3, 5, 0.5), 1e-12)
		assert.InDelta(t, 1.0/32, BinomUpper(5, 5, 0.5), 1e-12)
	})

	t.Run("is one for a count of zero or less", func(t *testing.T) {
		assert.Equal(t, 1.0, BinomUpper(0, 7, 0.3))
		assert.Equal(t, 1.0, BinomUpper(-1, 7, 0.3))
	})

	t.Run("is zero past the number of trials", func(t *testing.T) {
		assert.Zero(t, BinomUpper(8, 7, 0.3))
	})

	t.Run("a probability at the ends is certain", func(t *testing.T) {
		assert.Zero(t, BinomUpper(1, 5, 0))
		assert.Equal(t, 1.0, BinomUpper(1, 5, 1))
	})

	t.Run("rises with the probability and falls with the count", func(t *testing.T) {
		assert.Less(t, BinomUpper(3, 10, 0.2), BinomUpper(3, 10, 0.5))
		assert.Greater(t, BinomUpper(3, 10, 0.5), BinomUpper(4, 10, 0.5))
	})

	t.Run("never exceeds one", func(t *testing.T) {
		for k := 0; k <= 12; k++ {
			require.LessOrEqualf(t, BinomUpper(k, 12, 0.7), 1.0, "k=%d", k)
		}
	})
}

func TestSignTestUpper(t *testing.T) {
	t.Run("matches the exact one-sided sign test", func(t *testing.T) {
		assert.InDelta(t, 11.0/1024, SignTestUpper(9, 1), 1e-12)
	})

	t.Run("is one without a discordant pair", func(t *testing.T) {
		assert.Equal(t, 1.0, SignTestUpper(0, 0))
	})

	t.Run("falls as the first arm wins more of them", func(t *testing.T) {
		prev := 2.0
		for a := 0; a <= 10; a++ {
			p := SignTestUpper(a, 10-a)
			require.LessOrEqualf(t, p, prev+1e-12, "a=%d", a)
			prev = p
		}
	})

	t.Run("is a half when the arms split the discordant pairs evenly", func(t *testing.T) {
		assert.Greater(t, SignTestUpper(5, 5), 0.5, "the upper tail includes the observed split")
		assert.Less(t, SignTestUpper(5, 5), 0.8)
	})
}

func TestDiscordantBound(t *testing.T) {
	t.Run("the upper bound rises with the discordant pairs", func(t *testing.T) {
		assert.Less(t, discordantBound(2, 100, true, BoundaryGamma), discordantBound(20, 100, true, BoundaryGamma))
	})

	t.Run("the lower bound is zero without a discordant pair", func(t *testing.T) {
		assert.Zero(t, discordantBound(0, 100, false, BoundaryGamma))
	})

	t.Run("the upper bound is one when every pair is discordant", func(t *testing.T) {
		assert.Equal(t, 1.0, discordantBound(100, 100, true, BoundaryGamma))
	})

	t.Run("brackets the observed rate", func(t *testing.T) {
		const d, n = 20, 100
		lo := discordantBound(d, n, false, BoundaryGamma)
		hi := discordantBound(d, n, true, BoundaryGamma)
		assert.Less(t, lo, float64(d)/float64(n))
		assert.Greater(t, hi, float64(d)/float64(n))
	})

	t.Run("a larger gamma gives a tighter bracket", func(t *testing.T) {
		assert.Less(t, discordantBound(20, 100, true, 0.1), discordantBound(20, 100, true, 0.001))
	})
}

func TestPairedUpperTail(t *testing.T) {
	const n = 20
	lf := logFactorials(n)

	t.Run("is a probability", func(t *testing.T) {
		for _, tt := range []int{-5, 0, 3, 10} {
			v := pairedUpperTail(n, 0.1, 0.4, tt, lf)
			require.GreaterOrEqualf(t, v, 0.0, "t=%d", tt)
			require.LessOrEqualf(t, v, 1.0+1e-9, "t=%d", tt)
		}
	})

	t.Run("falls as the threshold rises", func(t *testing.T) {
		prev := 2.0
		for tt := -n; tt <= n; tt++ {
			v := pairedUpperTail(n, 0.1, 0.4, tt, lf)
			require.LessOrEqualf(t, v, prev+1e-12, "t=%d", tt)
			prev = v
		}
	})

	t.Run("is one for a threshold no outcome can miss", func(t *testing.T) {
		assert.InDelta(t, 1.0, pairedUpperTail(n, 0.1, 0.4, -n, lf), 1e-9)
	})

	t.Run("a positive shift makes a positive difference likelier", func(t *testing.T) {
		assert.Greater(t, pairedUpperTail(n, 0.3, 0.5, 3, lf), pairedUpperTail(n, 0.0, 0.5, 3, lf))
	})

	t.Run("without discordant pairs only a threshold of zero is reached", func(t *testing.T) {
		assert.InDelta(t, 1.0, pairedUpperTail(n, 0, 0, 0, lf), 1e-9)
		assert.Zero(t, pairedUpperTail(n, 0, 0, 1, lf))
	})
}

func TestLg(t *testing.T) {
	t.Run("is the natural logarithm", func(t *testing.T) {
		assert.InDelta(t, math.Log(0.25), lg(0.25), 1e-12)
	})

	t.Run("is minus infinity at zero and below", func(t *testing.T) {
		assert.True(t, math.IsInf(lg(0), -1))
		assert.True(t, math.IsInf(lg(-1), -1))
	})
}

func TestPairedExactUpper(t *testing.T) {
	t.Run("is the conditional sign test at a margin of zero", func(t *testing.T) {
		for _, c := range [][2]int{{0, 0}, {3, 1}, {9, 1}, {5, 5}} {
			assert.InDeltaf(t, SignTestUpper(c[0], c[1]), PairedExactUpper(c[0], c[1], 100, 0), 1e-12, "%v", c)
		}
	})

	t.Run("keeps its level for every agreement of the arms", func(t *testing.T) {
		r := rand.New(rand.NewSource(11))
		const reps = 1200
		for _, c := range []struct {
			n     int
			delta float64
			q     float64 // P(discordant) of the simulated truth, on the null boundary
		}{{40, 0, 0.1}, {40, 0, 0.5}, {60, -0.1, 0.2}, {60, -0.1, 0.6}, {100, -0.05, 0.1}, {100, 0.05, 0.3}} {
			p1, p2 := (c.q+c.delta)/2, (c.q-c.delta)/2
			if p1 < 0 || p2 < 0 {
				continue
			}
			rej := 0
			for i := 0; i < reps; i++ {
				a, b := 0, 0
				for j := 0; j < c.n; j++ {
					u := r.Float64()
					switch {
					case u < p1:
						a++
					case u < p1+p2:
						b++
					}
				}
				if PairedExactUpper(a, b, c.n, c.delta) <= 0.05 {
					rej++
				}
			}
			rate := float64(rej) / reps
			require.LessOrEqualf(t, rate, 0.05+3*math.Sqrt(0.05*0.95/reps),
				"n=%d delta=%v q=%v: type I error %.4f", c.n, c.delta, c.q, rate)
		}
	})

	t.Run("never grows with the wins of the first arm", func(t *testing.T) {
		prev := 2.0
		for a := 0; a <= 20; a++ {
			p := PairedExactUpper(a, 5, 50, 0)
			require.LessOrEqualf(t, p, prev+1e-12, "n01=%d", a)
			prev = p
		}
	})

	t.Run("never shrinks with the wins of the second arm", func(t *testing.T) {
		prev := -1.0
		for b := 0; b <= 20; b++ {
			p := PairedExactUpper(8, b, 50, 0)
			require.GreaterOrEqualf(t, p, prev-1e-12, "n10=%d", b)
			prev = p
		}
	})

	t.Run("a larger margin is harder to beat", func(t *testing.T) {
		assert.GreaterOrEqual(t, PairedExactUpper(15, 3, 50, 0.05), PairedExactUpper(15, 3, 50, 0))
	})

	t.Run("a smaller tolerated loss is harder to certify", func(t *testing.T) {
		assert.GreaterOrEqual(t, PairedExactUpper(2, 2, 50, -0.02), PairedExactUpper(2, 2, 50, -0.1))
	})

	t.Run("rejects clearly for a clear win", func(t *testing.T) {
		assert.Less(t, PairedExactUpper(20, 2, 100, 0), 0.01)
	})

	t.Run("shows nothing for identical arms on a tiny sample", func(t *testing.T) {
		assert.Greater(t, PairedExactUpper(0, 0, 10, 0), 0.5)
	})

	t.Run("refuses data that is not a paired table", func(t *testing.T) {
		assert.Equal(t, 1.0, PairedExactUpper(0, 0, 0, 0))
		assert.Equal(t, 1.0, PairedExactUpper(-1, 0, 10, 0))
		assert.Equal(t, 1.0, PairedExactUpper(6, 6, 10, 0))
	})

	t.Run("a margin at or past the ends is decided without the data", func(t *testing.T) {
		assert.Zero(t, PairedExactUpper(0, 10, 10, -1))
		assert.Equal(t, 1.0, PairedExactUpper(10, 0, 10, 1))
	})
}

func TestPairedNeededN(t *testing.T) {
	t.Run("is the smallest sample that certifies the margin", func(t *testing.T) {
		n := PairedNeededN(0.1, 0.05, 400)
		require.Greater(t, n, 1)
		assert.Greater(t, PairedExactUpper(0, 0, n-1, -0.1), 0.05, "one item fewer must not be enough")
		assert.LessOrEqual(t, PairedExactUpper(0, 0, n, -0.1), 0.05)
	})

	t.Run("a tighter margin needs more items", func(t *testing.T) {
		assert.Greater(t, PairedNeededN(0.05, 0.05, 2000), PairedNeededN(0.1, 0.05, 2000))
	})

	t.Run("is zero when the budget is not enough", func(t *testing.T) {
		assert.Zero(t, PairedNeededN(0.01, 0.05, 50))
	})

	t.Run("is zero for a margin of zero or less", func(t *testing.T) {
		assert.Zero(t, PairedNeededN(0, 0.05, 400))
		assert.Zero(t, PairedNeededN(-0.1, 0.05, 400))
	})
}
