package stats

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The numbers here are fabricated: a statistics test needs a distribution it
// knows, not real measurements.

func TestPairedDiff(t *testing.T) {
	t.Run("summarises the differences", func(t *testing.T) {
		p := PairedDiff([]float64{2, 4, 6}, []float64{1, 1, 1}, 0.95)
		assert.Equal(t, 3, p.N)
		assert.InDelta(t, 3.0, p.Mean, 1e-12)
		assert.InDelta(t, 3.0, p.AbsMean, 1e-12)
		assert.Equal(t, 3, p.Positive)
		assert.Zero(t, p.Negative)
		assert.InDelta(t, 2.0, p.SD, 1e-12)
		assert.InDelta(t, 2/math.Sqrt(3), p.SE, 1e-12)
	})

	t.Run("counts the sign of every difference", func(t *testing.T) {
		p := PairedDiff([]float64{1, 0, 1}, []float64{0, 1, 1}, 0.95)
		assert.Equal(t, 1, p.Positive)
		assert.Equal(t, 1, p.Negative)
	})

	t.Run("the interval covers the true shift about as often as its level says", func(t *testing.T) {
		r := rand.New(rand.NewSource(1))
		const trials, n, shift = 400, 40, 0.3
		cover := 0
		for k := 0; k < trials; k++ {
			a, b := make([]float64, n), make([]float64, n)
			for i := range a {
				base := r.NormFloat64()
				b[i] = base
				a[i] = base + shift + 0.5*r.NormFloat64()
			}
			p := PairedDiff(a, b, 0.95)
			if p.Lo <= shift && shift <= p.Hi {
				cover++
			}
		}
		assert.InDelta(t, 0.95, float64(cover)/trials, 0.03)
	})

	t.Run("one pair gives an infinite interval", func(t *testing.T) {
		p := PairedDiff([]float64{1}, []float64{0}, 0.95)
		assert.True(t, math.IsInf(p.Lo, -1))
		assert.True(t, math.IsInf(p.Hi, 1))
		assert.InDelta(t, 1.0, p.Mean, 1e-12)
	})

	t.Run("no pairs gives an infinite interval and no mean", func(t *testing.T) {
		p := PairedDiff(nil, nil, 0.95)
		assert.Zero(t, p.N)
		assert.Zero(t, p.Mean)
		assert.True(t, math.IsInf(p.Hi, 1))
	})

	t.Run("uses only as many pairs as the shorter sample has", func(t *testing.T) {
		assert.Equal(t, 2, PairedDiff([]float64{1, 2, 3}, []float64{0, 0}, 0.95).N)
	})
}

func TestTCrit(t *testing.T) {
	t.Run("matches the table", func(t *testing.T) {
		for _, c := range []struct {
			df   int
			conf float64
			want float64
		}{
			{29, 0.95, 2.045}, {30, 0.95, 2.042}, {60, 0.95, 2.000}, {120, 0.95, 1.980},
			{29, 0.99, 2.756}, {20, 0.90, 1.725}, {5, 0.95, 2.571},
		} {
			assert.InDeltaf(t, c.want, TCrit(c.df, c.conf), 0.01, "df=%d conf=%.2f", c.df, c.conf)
		}
	})

	t.Run("falls towards the normal quantile as the degrees of freedom grow", func(t *testing.T) {
		assert.Greater(t, TCrit(5, 0.95), TCrit(50, 0.95))
		assert.InDelta(t, NormQuantile(0.975), TCrit(100000, 0.95), 1e-3)
	})

	t.Run("a higher confidence needs a larger value", func(t *testing.T) {
		assert.Less(t, TCrit(30, 0.90), TCrit(30, 0.95))
		assert.Less(t, TCrit(30, 0.95), TCrit(30, 0.99))
	})

	t.Run("is infinite without a degree of freedom", func(t *testing.T) {
		assert.True(t, math.IsInf(TCrit(0, 0.95), 1))
	})
}

func TestNormQuantile(t *testing.T) {
	t.Run("matches the known quantiles", func(t *testing.T) {
		assert.InDelta(t, 1.959964, NormQuantile(0.975), 1e-4)
		assert.InDelta(t, 1.644854, NormQuantile(0.95), 1e-4)
		assert.InDelta(t, 0.0, NormQuantile(0.5), 1e-9)
	})

	t.Run("is antisymmetric about the median", func(t *testing.T) {
		for _, p := range []float64{0.01, 0.2, 0.4, 0.49} {
			assert.InDeltaf(t, -NormQuantile(p), NormQuantile(1-p), 1e-6, "p=%v", p)
		}
	})

	t.Run("is accurate in both tails", func(t *testing.T) {
		// Below and above the switch of the approximation (0.02425).
		assert.InDelta(t, -2.326348, NormQuantile(0.01), 1e-5)
		assert.InDelta(t, 2.326348, NormQuantile(0.99), 1e-5)
	})

	t.Run("is infinite outside the open interval", func(t *testing.T) {
		assert.True(t, math.IsInf(NormQuantile(0), -1))
		assert.True(t, math.IsInf(NormQuantile(1), 1))
		assert.True(t, math.IsInf(NormQuantile(-0.5), -1))
	})
}

func TestWilson(t *testing.T) {
	t.Run("matches the known interval", func(t *testing.T) {
		lo, hi := Wilson(8, 10, 0.95)
		assert.InDelta(t, 0.490, lo, 0.01)
		assert.InDelta(t, 0.943, hi, 0.01)
	})

	t.Run("stays inside zero and one", func(t *testing.T) {
		for _, k := range []int{0, 1, 9, 10} {
			lo, hi := Wilson(k, 10, 0.99)
			assert.GreaterOrEqualf(t, lo, 0.0, "k=%d", k)
			assert.LessOrEqualf(t, hi, 1.0, "k=%d", k)
			assert.Lessf(t, lo, hi, "k=%d", k)
		}
	})

	t.Run("narrows as the sample grows", func(t *testing.T) {
		lo1, hi1 := Wilson(8, 10, 0.95)
		lo2, hi2 := Wilson(800, 1000, 0.95)
		assert.Less(t, hi2-lo2, hi1-lo1)
	})

	t.Run("is the whole range without observations", func(t *testing.T) {
		lo, hi := Wilson(0, 0, 0.95)
		assert.Zero(t, lo)
		assert.Equal(t, 1.0, hi)
	})
}

func TestSignTestP(t *testing.T) {
	t.Run("matches the exact binomial", func(t *testing.T) {
		assert.InDelta(t, 0.0215, SignTestP(9, 10), 0.001)
		assert.InDelta(t, 0.0020, SignTestP(10, 10), 0.001)
	})

	t.Run("is one for an even split", func(t *testing.T) {
		assert.Equal(t, 1.0, SignTestP(5, 10))
	})

	t.Run("is symmetric in the count", func(t *testing.T) {
		for k := 0; k <= 10; k++ {
			assert.InDeltaf(t, SignTestP(k, 10), SignTestP(10-k, 10), 1e-12, "k=%d", k)
		}
	})

	t.Run("is one without trials", func(t *testing.T) {
		assert.Equal(t, 1.0, SignTestP(0, 0))
	})

	t.Run("never exceeds one", func(t *testing.T) {
		for n := 0; n <= 20; n++ {
			for k := 0; k <= n; k++ {
				require.LessOrEqualf(t, SignTestP(k, n), 1.0, "k=%d n=%d", k, n)
			}
		}
	})
}

func TestLogChoose(t *testing.T) {
	t.Run("matches the small binomial coefficients", func(t *testing.T) {
		for _, c := range []struct{ n, k, want int }{{5, 0, 1}, {5, 1, 5}, {5, 2, 10}, {5, 5, 1}, {10, 5, 252}} {
			assert.InDeltaf(t, float64(c.want), math.Exp(logChoose(c.n, c.k)), 1e-6, "C(%d,%d)", c.n, c.k)
		}
	})

	t.Run("is symmetric in k", func(t *testing.T) {
		for k := 0; k <= 12; k++ {
			assert.InDeltaf(t, logChoose(12, k), logChoose(12, 12-k), 1e-9, "k=%d", k)
		}
	})

	t.Run("the whole row sums to two to the n", func(t *testing.T) {
		var s float64
		for k := 0; k <= 20; k++ {
			s += math.Exp(logChoose(20, k))
		}
		assert.InDelta(t, math.Pow(2, 20), s, 1e-3)
	})
}

func TestPairedProportion(t *testing.T) {
	a := []bool{true, true, true, true, true, true, true, true, false, false}
	b := []bool{false, false, false, true, true, true, true, true, false, false}

	t.Run("counts the cells of the paired table", func(t *testing.T) {
		r := PairedProportion(a, b, 0.95)
		assert.Equal(t, 10, r.N)
		assert.Equal(t, 8, r.A)
		assert.Equal(t, 5, r.B)
		assert.Equal(t, 3, r.OnlyA)
		assert.Zero(t, r.OnlyB)
		assert.Equal(t, 3, r.Discordant)
		assert.InDelta(t, 0.3, r.Diff, 1e-9)
		assert.InDelta(t, 0.25, r.P, 1e-9)
	})

	t.Run("the interval of the difference stays inside minus one and one", func(t *testing.T) {
		r := PairedProportion(a, b, 0.99)
		assert.GreaterOrEqual(t, r.Lo, -1.0)
		assert.LessOrEqual(t, r.Hi, 1.0)
		assert.Less(t, r.Lo, r.Hi)
	})

	t.Run("two arms that always agree still get a finite interval", func(t *testing.T) {
		same := []bool{true, false, true, false}
		r := PairedProportion(same, same, 0.95)
		assert.Zero(t, r.Discordant)
		assert.Zero(t, r.Diff)
		assert.Less(t, r.Lo, 0.0, "the rule of three widens it, so it is not a point")
		assert.Greater(t, r.Hi, 0.0)
	})

	t.Run("reports the Wilson interval of the first arm", func(t *testing.T) {
		r := PairedProportion(a, b, 0.95)
		lo, hi := Wilson(8, 10, 0.95)
		assert.InDelta(t, lo, r.LoA, 1e-12)
		assert.InDelta(t, hi, r.HiA, 1e-12)
	})

	t.Run("no items leaves everything undecided", func(t *testing.T) {
		r := PairedProportion(nil, nil, 0.95)
		assert.Zero(t, r.N)
		assert.Equal(t, -1.0, r.Lo)
		assert.Equal(t, 1.0, r.Hi)
		assert.Equal(t, 1.0, r.P)
	})

	t.Run("uses only as many items as the shorter arm has", func(t *testing.T) {
		assert.Equal(t, 2, PairedProportion([]bool{true, true, true}, []bool{true, false}, 0.95).N)
	})
}

func TestMean(t *testing.T) {
	t.Run("is the arithmetic mean", func(t *testing.T) {
		assert.InDelta(t, 2.0, Mean([]float64{1, 2, 3}), 1e-12)
	})

	t.Run("is zero for an empty sample", func(t *testing.T) {
		assert.Zero(t, Mean(nil))
	})

	t.Run("is the value itself for one observation", func(t *testing.T) {
		assert.Equal(t, 7.0, Mean([]float64{7}))
	})
}
