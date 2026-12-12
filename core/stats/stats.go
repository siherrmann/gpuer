// Package stats holds the model-free statistics used by the quality gates: paired comparisons with confidence intervals, Wilson
// intervals, the exact sign test, the paired proportion comparison and small descriptive helpers. Pure standard library, scalars only.
package stats

import (
	"math"
)

// Paired is the summary of paired differences d_i = a_i - b_i.
type Paired struct {
	N        int     `json:"n"`
	Mean     float64 `json:"mean"`
	SD       float64 `json:"sd"`
	SE       float64 `json:"se"`
	Lo       float64 `json:"lo"` // two-sided confidence interval of the mean difference
	Hi       float64 `json:"hi"`
	Conf     float64 `json:"conf"`
	AbsMean  float64 `json:"absMean"` // mean |d| (drift)
	Positive int     `json:"positive"`
	Negative int     `json:"negative"`
}

// PairedDiff summarises a[i] - b[i] with a t-based confidence interval at level conf (e.g. 0.95). a and b must have equal length;
// with fewer than 2 pairs the interval is infinite.
func PairedDiff(a, b []float64, conf float64) Paired {
	n := min(len(a), len(b))
	p := Paired{N: n, Conf: conf}
	if n == 0 {
		p.Lo, p.Hi = math.Inf(-1), math.Inf(1)
		return p
	}
	d := make([]float64, n)
	var sum, abs float64
	for i := 0; i < n; i++ {
		d[i] = a[i] - b[i]
		sum += d[i]
		abs += math.Abs(d[i])
		switch {
		case d[i] > 0:
			p.Positive++
		case d[i] < 0:
			p.Negative++
		}
	}
	p.Mean, p.AbsMean = sum/float64(n), abs/float64(n)
	if n < 2 {
		p.Lo, p.Hi = math.Inf(-1), math.Inf(1)
		return p
	}
	var ss float64
	for _, x := range d {
		ss += (x - p.Mean) * (x - p.Mean)
	}
	p.SD = math.Sqrt(ss / float64(n-1))
	p.SE = p.SD / math.Sqrt(float64(n))
	t := TCrit(n-1, conf)
	p.Lo, p.Hi = p.Mean-t*p.SE, p.Mean+t*p.SE
	return p
}

// TCrit is the two-sided critical value of Student's t distribution with df degrees of freedom at confidence level conf. It uses the
// Cornish-Fisher expansion of the normal quantile (error < 1e-3 for df >= 4; small df use a table).
func TCrit(df int, conf float64) float64 {
	if df < 1 {
		return math.Inf(1)
	}
	small := map[int][3]float64{ // 0.90, 0.95, 0.99
		1: {6.314, 12.706, 63.657}, 2: {2.920, 4.303, 9.925}, 3: {2.353, 3.182, 5.841}, 4: {2.132, 2.776, 4.604},
		5: {2.015, 2.571, 4.032}, 6: {1.943, 2.447, 3.707}, 7: {1.895, 2.365, 3.499}, 8: {1.860, 2.306, 3.355}, 9: {1.833, 2.262, 3.250},
		10: {1.812, 2.228, 3.169},
	}
	if row, ok := small[df]; ok {
		switch {
		case conf <= 0.90:
			return row[0]
		case conf <= 0.95:
			return row[1]
		default:
			return row[2]
		}
	}
	z := NormQuantile(1 - (1-conf)/2)
	d := float64(df)
	g1 := (z*z*z + z) / 4
	g2 := (5*math.Pow(z, 5) + 16*z*z*z + 3*z) / 96
	g3 := (3*math.Pow(z, 7) + 19*math.Pow(z, 5) + 17*z*z*z - 15*z) / 384
	return z + g1/d + g2/(d*d) + g3/(d*d*d)
}

// NormQuantile is the inverse of the standard normal CDF (Acklam's approximation, relative error < 1.2e-9).
func NormQuantile(p float64) float64 {
	if p <= 0 {
		return math.Inf(-1)
	}
	if p >= 1 {
		return math.Inf(1)
	}
	a := [...]float64{-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00}
	b := [...]float64{-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01}
	c := [...]float64{-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00}
	d := [...]float64{7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00}
	const plow = 0.02425
	switch {
	case p < plow:
		q := math.Sqrt(-2 * math.Log(p))
		return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q + c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q + 1)
	case p > 1-plow:
		q := math.Sqrt(-2 * math.Log(1-p))
		return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q + c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q + 1)
	}
	q := p - 0.5
	r := q * q
	return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r + a[5]) * q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r + 1)
}

// Wilson is the Wilson score interval of a proportion k/n at level conf.
func Wilson(k, n int, conf float64) (lo, hi float64) {
	if n <= 0 {
		return 0, 1
	}
	z := NormQuantile(1 - (1-conf)/2)
	p := float64(k) / float64(n)
	nn := float64(n)
	den := 1 + z*z/nn
	centre := (p + z*z/(2*nn)) / den
	half := z * math.Sqrt(p*(1-p)/nn+z*z/(4*nn*nn)) / den
	return math.Max(0, centre-half), math.Min(1, centre+half)
}

// SignTestP is the two-sided exact binomial (sign test) p-value for k successes of n trials at p = 0.5.
func SignTestP(k, n int) float64 {
	if n == 0 {
		return 1
	}
	if k > n-k {
		k = n - k
	}
	var tail float64
	for i := 0; i <= k; i++ {
		tail += math.Exp(logChoose(n, i) - float64(n)*math.Ln2)
	}
	return math.Min(1, 2*tail)
}

func logChoose(n, k int) float64 {
	a, _ := math.Lgamma(float64(n + 1))
	b, _ := math.Lgamma(float64(k + 1))
	c, _ := math.Lgamma(float64(n - k + 1))
	return a - b - c
}

// PairedBool summarises paired binary outcomes (e.g. agreement of two stacks with the accepted answer of the same question).
type PairedBool struct {
	N          int     `json:"n"`
	A          int     `json:"a"` // successes of a
	B          int     `json:"b"` // successes of b
	OnlyA      int     `json:"onlyA"`
	OnlyB      int     `json:"onlyB"`
	RateA      float64 `json:"rateA"`
	RateB      float64 `json:"rateB"`
	Diff       float64 `json:"diff"` // RateA - RateB
	Lo         float64 `json:"lo"`
	Hi         float64 `json:"hi"`
	P          float64 `json:"p"` // exact sign test on the discordant pairs
	LoA        float64 `json:"loA"`
	HiA        float64 `json:"hiA"`
	Conf       float64 `json:"conf"`
	Discordant int     `json:"discordant"`
}

// PairedProportion compares a and b outcome by outcome. The interval of the difference is the paired normal approximation with the
// continuity-free Newcombe-style variance of the discordant cells; for tiny n it is wide, as it should be.
func PairedProportion(a, b []bool, conf float64) PairedBool {
	n := min(len(a), len(b))
	r := PairedBool{N: n, Conf: conf}
	for i := 0; i < n; i++ {
		if a[i] {
			r.A++
		}
		if b[i] {
			r.B++
		}
		switch {
		case a[i] && !b[i]:
			r.OnlyA++
		case !a[i] && b[i]:
			r.OnlyB++
		}
	}
	r.Discordant = r.OnlyA + r.OnlyB
	if n == 0 {
		r.Lo, r.Hi, r.P = -1, 1, 1
		return r
	}
	nn := float64(n)
	r.RateA, r.RateB = float64(r.A)/nn, float64(r.B)/nn
	r.Diff = r.RateA - r.RateB
	z := NormQuantile(1 - (1-conf)/2)
	v := (float64(r.OnlyA) + float64(r.OnlyB) - nn*r.Diff*r.Diff) / (nn * nn)
	if v < 0 {
		v = 0
	}
	// with no discordant pair the variance is 0 but the evidence is only as good as n: widen with the rule of three
	if r.Discordant == 0 {
		v = 1 / (nn * nn) * 3
	}
	se := math.Sqrt(v)
	r.Lo, r.Hi = math.Max(-1, r.Diff-z*se), math.Min(1, r.Diff+z*se)
	r.P = SignTestP(r.OnlyA, r.Discordant)
	r.LoA, r.HiA = Wilson(r.A, n, conf)
	return r
}

// Mean and quantiles of a sample (reports).
func Mean(x []float64) float64 {
	if len(x) == 0 {
		return 0
	}
	var s float64
	for _, v := range x {
		s += v
	}
	return s / float64(len(x))
}
