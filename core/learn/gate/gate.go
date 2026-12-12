// Package gate is the model-free promotion gate of an adapter (or any candidate version): paired per-item results of the candidate, the
// previous version, the anchor and the base are turned into checks with confidence intervals and minimum sample sizes, and into a verdict
// ("promote" | "reject" | "keep"). Insufficient data is a first-class outcome: the gate keeps the current version. Pure bookkeeping over
// scalars on top of gpuer/core/stats; the model computations producing the per-item results live elsewhere.
//
// Two layers: Decide (gate.go) judges the continuous monitors (cloze loss, groundedness, golden replay) of a candidate against the previous version, the
// anchor and the base; terms.go adds the PAIRED binary terms of the task monitors -- non-inferiority guards and superiority task terms with exact one-sided
// tests and a minimum n (too few items is "inconclusive", never "passed") -- and DecideTerms/Combine turn both into one promote / reject / keep verdict;
// arms.go compares control arms (full vs learning off vs adapter off) and measures the flips between two seeds.
package gate

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/core/stats"
)

// The promotion gate of a principal adapter, built from the real-data monitors only. A candidate version is compared with the
// PREVIOUS version and with the ANCHOR (the first approved version; for the first version the anchor is the base model without a
// principal adapter). Every check has a confidence interval from paired per-item results and a minimum sample size; too few items is
// "insufficient", and insufficient data on the mandatory cloze monitor means KEEP the current version -- the gate never promotes blindly.

// Status of one check.
type Status string

const (
	StatusPass         Status = "pass"
	StatusFail         Status = "fail"
	StatusInsufficient Status = "insufficient"
	StatusInconclusive Status = "inconclusive" // enough data, but the interval is too wide to certify the tolerance (the point estimate is within it)
	StatusSkipped      Status = "skipped"      // not applicable (no previous version, monitor off)
)

// Check is the outcome of one comparison.
type Check struct {
	Name   string  `json:"name"`
	Status Status  `json:"status"`
	N      int     `json:"n"`
	Value  float64 `json:"value"` // the compared statistic (mean difference, rate ...)
	Lo     float64 `json:"lo"`
	Hi     float64 `json:"hi"`
	Limit  float64 `json:"limit"`
	Detail string  `json:"detail"`
}

// GateConfig holds the thresholds. Zero fields take the defaults of DefaultGate.
type GateConfig struct {
	Conf float64 // confidence level of the intervals (0.95)
	// Cloze (mean nats per target token; lower is better).
	MinCloze     int     // minimum items (30)
	ClozeTolPrev float64 // candidate may be worse than the previous version by at most this much (upper CI bound) (0.02)
	ClozeTolAnch float64 // ... than the anchor (0.05)
	DriftBudget  float64 // cumulative drift: mean per-item worsening (positive part of loss_cand - loss_anchor) vs the anchor must stay below this (0.30)
	MinGain      float64 // first version only: required improvement over the base (upper CI bound of cand - base <= -MinGain); 0 = off
	// Groundedness (rate of supported claims per question).
	MinGround int     // minimum questions with at least one claim (15)
	GroundTol float64 // the rate may drop by at most this much vs the previous version (lower CI bound of cand - prev) (0.05)
	// Golden replay (agreement with the accepted answer).
	MinReplay    int     // minimum accepted exchanges (10)
	ReplayFloor  float64 // absolute floor of the agreement rate (upper Wilson bound must reach it) (0.5)
	ReplayTol    float64 // candidate may agree less often than the previous version by at most this much (0.10)
	RequireExtra bool    // groundedness / replay must be sufficient too (default: enforced only when sufficient)
}

// DefaultGate returns the default thresholds.
func DefaultGate() GateConfig {
	return GateConfig{Conf: 0.95, MinCloze: 30, ClozeTolPrev: 0.02, ClozeTolAnch: 0.05, DriftBudget: 0.30, MinGround: 15, GroundTol: 0.05,
		MinReplay: 10, ReplayFloor: 0.5, ReplayTol: 0.10}
}

func (c *GateConfig) fill() {
	d := DefaultGate()
	if c.Conf == 0 {
		c.Conf = d.Conf
	}
	if c.MinCloze == 0 {
		c.MinCloze = d.MinCloze
	}
	if c.ClozeTolPrev == 0 {
		c.ClozeTolPrev = d.ClozeTolPrev
	}
	if c.ClozeTolAnch == 0 {
		c.ClozeTolAnch = d.ClozeTolAnch
	}
	if c.DriftBudget == 0 {
		c.DriftBudget = d.DriftBudget
	}
	if c.MinGround == 0 {
		c.MinGround = d.MinGround
	}
	if c.GroundTol == 0 {
		c.GroundTol = d.GroundTol
	}
	if c.MinReplay == 0 {
		c.MinReplay = d.MinReplay
	}
	if c.ReplayFloor == 0 {
		c.ReplayFloor = d.ReplayFloor
	}
	if c.ReplayTol == 0 {
		c.ReplayTol = d.ReplayTol
	}
}

// Stack is what was measured for one adapter stack. Nil / empty parts mean "not measured".
type Stack struct {
	Name   string
	Cloze  ClozeScores // per frozen item
	Ground []Ground    // per golden question
	Agree  []bool      // per golden question: agrees with the accepted answer
}

// GateInput are the measured stacks. Anchor may be nil (then Base is the anchor); Prev may be nil (first version).
type GateInput struct {
	Cand, Prev, Anchor, Base *Stack
}

// Decision is the verdict of the gate.
type Decision struct {
	Verdict string   `json:"verdict"` // "promote" | "reject" | "keep" (insufficient data: the current version stays)
	Reasons []string `json:"reasons"`
	Checks  []Check  `json:"checks"`
}

// Promote reports the promote verdict.
func (d Decision) Promote() bool { return d.Verdict == "promote" }

// Decide applies the gate.
func Decide(cfg GateConfig, in GateInput) Decision {
	cfg.fill()
	var d Decision
	add := func(c Check) { d.Checks = append(d.Checks, c) }
	if in.Cand == nil {
		return Decision{Verdict: "keep", Reasons: []string{"no candidate measured"}}
	}
	anchor := in.Anchor
	anchorName := "anchor"
	if anchor == nil {
		anchor, anchorName = in.Base, "base"
	}
	// ---- cloze (mandatory) ----
	cmp := func(name string, ref *Stack, tol float64) {
		if ref == nil || len(ref.Cloze.Loss) == 0 {
			add(Check{Name: name, Status: StatusSkipped, Detail: "no reference"})
			return
		}
		n := min(len(in.Cand.Cloze.Loss), len(ref.Cloze.Loss))
		p := stats.PairedDiff(in.Cand.Cloze.Loss[:n], ref.Cloze.Loss[:n], cfg.Conf)
		c := Check{Name: name, N: n, Value: p.Mean, Lo: p.Lo, Hi: p.Hi, Limit: tol}
		switch {
		case n < cfg.MinCloze:
			c.Status, c.Detail = StatusInsufficient, fmt.Sprintf("%d items < minimum %d", n, cfg.MinCloze)
		case p.Mean > tol:
			c.Status, c.Detail = StatusFail, fmt.Sprintf("cloze loss is worse by %.4f nats/token (CI [%.4f, %.4f]) > tolerance %.4f", p.Mean, p.Lo, p.Hi, tol)
		case p.Hi > tol:
			c.Status, c.Detail = StatusInconclusive, fmt.Sprintf("cannot certify the tolerance: upper bound %.4f (%.0f%% CI) > %.4f", p.Hi, 100*cfg.Conf, tol)
		default:
			c.Status, c.Detail = StatusPass, fmt.Sprintf("mean difference %+.4f nats/token, CI [%.4f, %.4f]", p.Mean, p.Lo, p.Hi)
		}
		add(c)
	}
	cmp("cloze vs previous", in.Prev, cfg.ClozeTolPrev)
	cmp("cloze vs "+anchorName, anchor, cfg.ClozeTolAnch)
	// first version: required gain over the base
	if in.Prev == nil && in.Anchor == nil && in.Base != nil && cfg.MinGain > 0 {
		n := min(len(in.Cand.Cloze.Loss), len(in.Base.Cloze.Loss))
		p := stats.PairedDiff(in.Cand.Cloze.Loss[:n], in.Base.Cloze.Loss[:n], cfg.Conf)
		c := Check{Name: "cloze gain vs base", N: n, Value: p.Mean, Lo: p.Lo, Hi: p.Hi, Limit: -cfg.MinGain}
		switch {
		case n < cfg.MinCloze:
			c.Status = StatusInsufficient
		case p.Hi > -cfg.MinGain:
			c.Status, c.Detail = StatusFail, fmt.Sprintf("no significant gain: upper bound %+.4f > %+.4f", p.Hi, -cfg.MinGain)
		default:
			c.Status = StatusPass
		}
		add(c)
	}
	// cumulative drift against the ANCHOR (the first approved version; the base model is not an anchor): the mean per-item worsening
	// (positive part of cand - anchor) must stay within the budget. Gradual degradation that every single step's tolerance lets through
	// accumulates here; an improvement is not drift.
	if in.Anchor != nil && len(in.Anchor.Cloze.Loss) > 0 {
		n := min(len(in.Cand.Cloze.Loss), len(in.Anchor.Cloze.Loss))
		var worse float64
		for i := 0; i < n; i++ {
			if d := in.Cand.Cloze.Loss[i] - in.Anchor.Cloze.Loss[i]; d > 0 {
				worse += d
			}
		}
		if n > 0 {
			worse /= float64(n)
		}
		c := Check{Name: "drift vs anchor", N: n, Value: worse, Limit: cfg.DriftBudget}
		switch {
		case n < cfg.MinCloze:
			c.Status, c.Detail = StatusInsufficient, fmt.Sprintf("%d items < minimum %d", n, cfg.MinCloze)
		case worse > cfg.DriftBudget:
			c.Status, c.Detail = StatusFail, fmt.Sprintf("mean per-item worsening %.4f nats/token vs the anchor exceeds the drift budget %.4f", worse, cfg.DriftBudget)
		default:
			c.Status, c.Detail = StatusPass, fmt.Sprintf("mean per-item worsening %.4f within budget %.4f", worse, cfg.DriftBudget)
		}
		add(c)
	}
	// ---- groundedness ----
	ref := in.Prev
	if ref == nil {
		ref = in.Base
	}
	switch {
	case len(in.Cand.Ground) == 0 || ref == nil || len(ref.Ground) == 0:
		add(Check{Name: "groundedness", Status: StatusSkipped, Detail: "not measured"})
	default:
		var a, b []float64
		for i := 0; i < min(len(in.Cand.Ground), len(ref.Ground)); i++ {
			if in.Cand.Ground[i].N == 0 && ref.Ground[i].N == 0 {
				continue
			}
			a = append(a, in.Cand.Ground[i].Rate())
			b = append(b, ref.Ground[i].Rate())
		}
		p := stats.PairedDiff(a, b, cfg.Conf)
		c := Check{Name: "groundedness", N: len(a), Value: p.Mean, Lo: p.Lo, Hi: p.Hi, Limit: -cfg.GroundTol}
		switch {
		case len(a) < cfg.MinGround:
			c.Status, c.Detail = StatusInsufficient, fmt.Sprintf("%d questions with claims < minimum %d", len(a), cfg.MinGround)
		case p.Mean < -cfg.GroundTol:
			c.Status, c.Detail = StatusFail, fmt.Sprintf("groundedness dropped by %.3f (CI [%.3f, %.3f]) > tolerance %.3f", -p.Mean, p.Lo, p.Hi, cfg.GroundTol)
		case p.Lo < -cfg.GroundTol:
			c.Status, c.Detail = StatusInconclusive, fmt.Sprintf("cannot certify the tolerance: the drop may be %.3f (lower bound) > %.3f; difference %+.3f", -p.Lo, cfg.GroundTol, p.Mean)
		default:
			c.Status, c.Detail = StatusPass, fmt.Sprintf("difference %+.3f, CI [%.3f, %.3f]", p.Mean, p.Lo, p.Hi)
		}
		add(c)
	}
	// ---- golden replay ----
	if len(in.Cand.Agree) == 0 {
		add(Check{Name: "golden replay", Status: StatusSkipped, Detail: "no accepted exchanges replayed"})
	} else {
		k := 0
		for _, ok := range in.Cand.Agree {
			if ok {
				k++
			}
		}
		n := len(in.Cand.Agree)
		lo, hi := stats.Wilson(k, n, cfg.Conf)
		c := Check{Name: "golden replay", N: n, Value: float64(k) / float64(n), Lo: lo, Hi: hi, Limit: cfg.ReplayFloor}
		prevOK := in.Prev != nil && len(in.Prev.Agree) == n
		switch {
		case n < cfg.MinReplay:
			c.Status, c.Detail = StatusInsufficient, fmt.Sprintf("%d accepted exchanges < minimum %d", n, cfg.MinReplay)
		case hi < cfg.ReplayFloor:
			c.Status, c.Detail = StatusFail, fmt.Sprintf("agreement %d/%d (upper bound %.2f) is below the floor %.2f", k, n, hi, cfg.ReplayFloor)
		case float64(k)/float64(n) < cfg.ReplayFloor:
			c.Status, c.Detail = StatusInconclusive, fmt.Sprintf("agreement %d/%d is below the floor %.2f but its upper bound %.2f reaches it", k, n, cfg.ReplayFloor, hi)
		case prevOK:
			pp := stats.PairedProportion(in.Cand.Agree, in.Prev.Agree, cfg.Conf)
			c.Value, c.Lo, c.Hi = pp.Diff, pp.Lo, pp.Hi
			if pp.Hi < -cfg.ReplayTol { // significantly worse than the previous version by more than the tolerance
				c.Status, c.Detail = StatusFail, fmt.Sprintf("agreement fell by %.2f vs the previous version (upper bound %.2f)", -pp.Diff, pp.Hi)
			} else if pp.Diff < -cfg.ReplayTol && pp.OnlyB >= 3 && pp.P < 0.05 {
				c.Status, c.Detail = StatusFail, fmt.Sprintf("agreement fell by %.2f vs the previous version (sign test p=%.3f)", -pp.Diff, pp.P)
			} else {
				c.Status, c.Detail = StatusPass, fmt.Sprintf("agreement %d/%d, difference to previous %+.2f", k, n, pp.Diff)
			}
		default:
			c.Status, c.Detail = StatusPass, fmt.Sprintf("agreement %d/%d (%.2f)", k, n, float64(k)/float64(n))
		}
		add(c)
	}
	for i := range d.Checks { // JSON cannot carry infinities (an interval from too few pairs is unbounded)
		d.Checks[i].Lo, d.Checks[i].Hi = fin(d.Checks[i].Lo), fin(d.Checks[i].Hi)
	}
	// ---- verdict ----
	var fails, insuff []string
	clozeInsufficient := false
	for _, c := range d.Checks {
		switch c.Status {
		case StatusFail:
			fails = append(fails, c.Name+": "+c.Detail)
		case StatusInsufficient, StatusInconclusive:
			insuff = append(insuff, c.Name+" ("+string(c.Status)+"): "+c.Detail)
			if len(c.Name) >= 5 && (c.Name[:5] == "cloze" || c.Name[:5] == "drift") {
				clozeInsufficient = true
			}
		}
	}
	mandatoryMissing := true // at least one cloze comparison must have been decided
	for _, c := range d.Checks {
		if (len(c.Name) >= 5 && c.Name[:5] == "cloze") && (c.Status == StatusPass || c.Status == StatusFail) {
			mandatoryMissing = false
		}
	}
	switch {
	case len(fails) > 0:
		d.Verdict, d.Reasons = "reject", fails
	case clozeInsufficient || mandatoryMissing || (cfg.RequireExtra && len(insuff) > 0):
		d.Verdict = "keep"
		d.Reasons = append([]string{"insufficient or inconclusive evidence: the current version stays"}, insuff...)
		if mandatoryMissing && len(insuff) == 0 {
			d.Reasons = append(d.Reasons, "no cloze comparison could be made")
		}
	default:
		d.Verdict, d.Reasons = "promote", []string{"all enforced checks passed"}
		for _, s := range insuff {
			d.Reasons = append(d.Reasons, "not enforced: "+s)
		}
	}
	return d
}

func fin(x float64) float64 {
	switch {
	case math.IsInf(x, 1) || x > 1e18:
		return 1e18
	case math.IsInf(x, -1) || x < -1e18:
		return -1e18
	case math.IsNaN(x):
		return 0
	}
	return x
}
