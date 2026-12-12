package draftindex

// adaptive is the per-request budget policy driven by Feedback. A request starts
// at the default budget, doubles it while drafts are accepted, halves it when
// they mostly are not and drops it to zero after repeated total misses; a
// zero-budget request probes again after a cool-down that backs off
// exponentially, so text the index cannot predict costs (almost) nothing and a
// request that turns repetitive later is picked up again.
type adaptive struct {
	max, budget int
	ema         float64 // moving acceptance ratio
	zeroRun     int
	cool, backf int
	probing     bool
	rounds      int
	accEMA      float64 // moving mean accepted tokens per round that had a draft
}

const (
	minBudget  = 4
	probeBase  = 8
	probeLimit = 256
)

func (a *adaptive) init(max int) {
	*a = adaptive{max: max, budget: max, ema: 0.5, backf: probeBase, accEMA: 2}
}

// effective returns the budget to use for this step (0: do not look up).
func (a *adaptive) effective(req int) int {
	if a.budget == 0 {
		a.cool--
		if a.cool > 0 {
			return 0
		}
		a.probing = true
		return min(req, minBudget*2)
	}
	return min(req, a.budget)
}

func (a *adaptive) feedback(proposed, accepted int) {
	if proposed <= 0 {
		return
	}
	a.rounds++
	rate := float64(accepted) / float64(proposed)
	a.accEMA = 0.8*a.accEMA + 0.2*float64(accepted)
	if a.probing {
		a.probing = false
		if accepted > 0 {
			a.budget, a.ema, a.zeroRun, a.backf = max(a.max/2, minBudget), 0.5, 0, probeBase
		} else {
			a.backf = min(a.backf*2, probeLimit)
			a.cool = a.backf
		}
		return
	}
	a.ema = 0.7*a.ema + 0.3*rate
	if accepted == 0 {
		a.zeroRun++
	} else {
		a.zeroRun = 0
	}
	switch {
	case a.zeroRun >= 2 || (a.rounds >= 6 && a.ema < 0.12):
		a.budget, a.cool, a.zeroRun = 0, a.backf, 0
	case rate >= 0.6:
		a.budget = min(a.max, max(a.budget*2, minBudget*2))
	case rate < 0.3:
		a.budget = max(a.budget/2, minBudget)
	}
}

// window is the draft length a chain verifier should aim for: a little more than
// the typical accepted run, within [1, limit].
func (a *adaptive) window(limit int) int {
	w := int(a.accEMA*1.6) + 2
	return max(1, min(w, limit))
}
