package stats

import "math"

// Exact tests on paired binary outcomes. The data of a paired comparison of two arms a and b on the same n items is the trinomial
// (n01, n10, n-n01-n10): n01 = items only a solved, n10 = items only b solved. The difference of the success rates is d = (n01-n10)/n.

// BinomUpper returns P(X >= k) for X ~ Binomial(n, p) (exact, log space).
func BinomUpper(k, n int, p float64) float64 {
	if k <= 0 {
		return 1
	}
	if k > n {
		return 0
	}
	if p <= 0 {
		return 0
	}
	if p >= 1 {
		return 1
	}
	lp, lq := math.Log(p), math.Log1p(-p)
	var s float64
	for i := k; i <= n; i++ {
		s += math.Exp(logChoose(n, i) + float64(i)*lp + float64(n-i)*lq)
	}
	return math.Min(1, s)
}

// SignTestUpper is the ONE-sided exact sign test (exact McNemar): the probability of at least onlyA "only a" pairs among onlyA+onlyB discordant
// pairs when both arms are equally likely to win a discordant pair (p = 1/2). Small = a is better than b.
func SignTestUpper(onlyA, onlyB int) float64 { return BinomUpper(onlyA, onlyA+onlyB, 0.5) }

// BoundaryGamma is the confidence level spent on the nuisance parameter in PairedExactUpper (Berger-Boos): the p-value is raised by it.
const BoundaryGamma = 0.001

// discordantBound returns the one-sided Clopper-Pearson bound of q = P(discordant) from d discordant pairs among n: the largest q still
// compatible with "at most d" (upper = true) or the smallest q compatible with "at least d" (upper = false), at level gamma.
func discordantBound(d, n int, upper bool, gamma float64) float64 {
	if !upper && d == 0 {
		return 0
	}
	if upper && d == n {
		return 1
	}
	lo, hi := 0.0, 1.0
	for i := 0; i < 50; i++ {
		mid := (lo + hi) / 2
		if upper {
			if 1-BinomUpper(d+1, n, mid) > gamma { // P(X <= d | q) falls with q
				lo = mid
			} else {
				hi = mid
			}
		} else {
			if BinomUpper(d, n, mid) < gamma { // P(X >= d | q) rises with q
				lo = mid
			} else {
				hi = mid
			}
		}
	}
	if upper {
		return hi
	}
	return lo
}

// pairedUpperTail returns P(n01' - n10' >= t) for n items with P(only a) = (q+delta)/2, P(only b) = (q-delta)/2 (q >= |delta|).
func pairedUpperTail(n int, delta, q float64, t int, lf []float64) float64 {
	p1, p2 := (q+delta)/2, (q-delta)/2
	p0 := 1 - q
	if p1 < 0 {
		p1 = 0
	}
	if p2 < 0 {
		p2 = 0
	}
	l1, l2, l0 := lg(p1), lg(p2), lg(p0)
	var s float64
	for c := 0; c <= n; c++ {
		if c > 0 && p2 == 0 {
			break
		}
		lo := c + t // the smallest a with a-c >= t
		if lo < 0 {
			lo = 0
		}
		for a := lo; a+c <= n; a++ {
			if a > 0 && p1 == 0 {
				break
			}
			r := n - a - c
			if r > 0 && p0 == 0 {
				continue
			}
			v := lf[n] - lf[a] - lf[c] - lf[r]
			if a > 0 {
				v += float64(a) * l1
			}
			if c > 0 {
				v += float64(c) * l2
			}
			if r > 0 {
				v += float64(r) * l0
			}
			s += math.Exp(v)
		}
	}
	return s
}

func lg(p float64) float64 {
	if p <= 0 {
		return math.Inf(-1)
	}
	return math.Log(p)
}

// PairedExactUpper is the exact one-sided p-value of H0: d <= delta against H1: d > delta for n paired binary items (n01 items only the first arm
// solved, n10 only the second arm; d = rateA - rateB, delta in (-1, 1)). On the null boundary d = delta the distribution of n01-n10 depends on the
// nuisance q = P(an item is discordant); the Berger-Boos construction removes it: the worst case over the q compatible with the observed number
// of discordant pairs (a one-sided 1-BoundaryGamma bound each side) is taken and BoundaryGamma is added, so the test never exceeds its level
// for any agreement of the arms. If no q of the null is compatible with the data the result is BoundaryGamma. For delta = 0 the result is
// exactly the conditional sign test.
func PairedExactUpper(n01, n10, n int, delta float64) float64 {
	if n <= 0 || n01 < 0 || n10 < 0 || n01+n10 > n {
		return 1
	}
	if delta <= -1 {
		return 0
	}
	if delta >= 1 {
		return 1
	}
	if delta == 0 {
		return SignTestUpper(n01, n10)
	}
	d, t := n01+n10, n01-n10
	qlo := math.Max(math.Abs(delta), discordantBound(d, n, false, BoundaryGamma))
	qhi := math.Min(1, discordantBound(d, n, true, BoundaryGamma))
	if qlo > qhi {
		return BoundaryGamma
	}
	lf := make([]float64, n+1)
	for i := 1; i <= n; i++ {
		lf[i] = lf[i-1] + math.Log(float64(i))
	}
	const grid = 48
	var sup float64
	for j := 0; j <= grid; j++ {
		x := float64(j) / grid
		q := qlo + (qhi-qlo)*x
		if v := pairedUpperTail(n, delta, q, t, lf); v > sup {
			sup = v
		}
	}
	return math.Min(1, sup+BoundaryGamma)
}

// PairedNeededN returns the smallest n for which a non-inferiority margin (H0: d <= -margin) can be certified at level alpha when the two arms
// agree on every item (the best case, n01 = n10 = 0); 0 when that needs more than maxN items.
func PairedNeededN(margin, alpha float64, maxN int) int {
	if margin <= 0 {
		return 0
	}
	// (1-margin)^n is a lower bound of the null probability of "no only-b pair" at q = margin, so no smaller n can reach alpha
	start := max(1, int(math.Ceil(math.Log(alpha)/math.Log1p(-margin))))
	for n := start; n <= maxN; n++ {
		if PairedExactUpper(0, 0, n, -margin) <= alpha {
			return n
		}
	}
	return 0
}
