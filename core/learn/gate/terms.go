package gate

import (
	"fmt"
	"strings"

	"github.com/siherrmann/gpuer/core/stats"
)

// Task terms (P5b, R3/R5): the promotion of a candidate version needs more than "not worse" on the cloze monitor. It needs
//
//   - NON-INFERIORITY on every guard term (groundedness, tool-schema validity, ...): the candidate is not worse than the reference by more than a
//     stated margin, shown at level alpha on PAIRED per-item outcomes, and
//   - SUPERIORITY on at least one task term: the candidate solves significantly more of the same items than the reference.
//
// Both are one-sided exact tests on the discordant items (stats.PairedExactUpper; at margin 0 the exact sign test / McNemar). A term with fewer than
// MinN items is INCONCLUSIVE whatever the numbers say, and an inconclusive term never lets a version through: the verdict then is "keep". The package knows
// nothing about models; the per-item outcomes come from the monitors.

// TermKind is the kind of a task term.
type TermKind string

const (
	NonInferior TermKind = "non-inferior" // guard: cand may not be worse than ref by more than Margin
	Superior    TermKind = "superior"     // task: cand must be better than ref by more than Margin (0 = any significant gain)
)

// TermStatus is the outcome of one term.
type TermStatus string

const (
	TermPass         TermStatus = "pass"         // the claim (non-inferior / superior) is shown at level alpha
	TermFail         TermStatus = "fail"         // the opposite is shown: cand is significantly worse than the claim allows
	TermInconclusive TermStatus = "inconclusive" // too few items or not enough evidence either way (never a pass)
)

// Term is a paired comparison of the candidate and the reference on the same items; Cand[i] and Ref[i] are the outcomes (true = solved) of item i.
type Term struct {
	Name   string
	Kind   TermKind
	Cand   []bool
	Ref    []bool
	Margin float64 // NonInferior: tolerated loss of the success rate (absolute, 0.05 = 5 points); Superior: required gain (0 = any)
	Alpha  float64 // one-sided level (default 0.05)
	MinN   int     // fewer items than this is inconclusive (default 30)
}

// TermResult is the evaluated Term.
type TermResult struct {
	Name     string     `json:"name"`
	Kind     TermKind   `json:"kind"`
	Status   TermStatus `json:"status"`
	N        int        `json:"n"`
	RateCand float64    `json:"rateCand"`
	RateRef  float64    `json:"rateRef"`
	Diff     float64    `json:"diff"` // RateCand - RateRef
	CandLo   float64    `json:"candLo"`
	CandHi   float64    `json:"candHi"` // Wilson interval of the candidate's rate at level 1-2*alpha
	OnlyCand int        `json:"onlyCand"`
	OnlyRef  int        `json:"onlyRef"`
	P        float64    `json:"p"`        // one-sided p-value of the claim
	PAgainst float64    `json:"pAgainst"` // one-sided p-value of the opposite (candidate worse than the claim allows)
	Margin   float64    `json:"margin"`
	NeededN  int        `json:"neededN,omitempty"` // NonInferior: the least n at which this margin is certifiable even with identical outcomes
	Detail   string     `json:"detail"`
}

func (t Term) fill() Term {
	if t.Alpha <= 0 {
		t.Alpha = 0.05
	}
	if t.MinN <= 0 {
		t.MinN = 30
	}
	if t.Margin < 0 {
		t.Margin = 0
	}
	return t
}

// Evaluate runs the test of the term.
func (t Term) Evaluate() TermResult {
	t = t.fill()
	n := min(len(t.Cand), len(t.Ref))
	r := TermResult{Name: t.Name, Kind: t.Kind, N: n, Margin: t.Margin, P: 1, PAgainst: 1}
	a, b := 0, 0
	for i := 0; i < n; i++ {
		switch {
		case t.Cand[i] && !t.Ref[i]:
			r.OnlyCand++
		case !t.Cand[i] && t.Ref[i]:
			r.OnlyRef++
		}
		if t.Cand[i] {
			a++
		}
		if t.Ref[i] {
			b++
		}
	}
	if n > 0 {
		r.RateCand, r.RateRef = float64(a)/float64(n), float64(b)/float64(n)
		r.Diff = r.RateCand - r.RateRef
	}
	r.CandLo, r.CandHi = stats.Wilson(a, n, 1-2*t.Alpha)
	switch t.Kind {
	case NonInferior:
		// H0: d <= -margin (claim: d > -margin); against: d >= -margin, i.e. (ref - cand) <= margin is the null of the mirrored test
		r.P = stats.PairedExactUpper(r.OnlyCand, r.OnlyRef, n, -t.Margin)
		r.PAgainst = stats.PairedExactUpper(r.OnlyRef, r.OnlyCand, n, t.Margin)
	case Superior:
		// H0: d <= margin (claim: d > margin); against: cand is worse than ref
		r.P = stats.PairedExactUpper(r.OnlyCand, r.OnlyRef, n, t.Margin)
		r.PAgainst = stats.PairedExactUpper(r.OnlyRef, r.OnlyCand, n, 0)
	default:
		r.Status, r.Detail = TermInconclusive, "unknown term kind"
		return r
	}
	switch {
	case n < t.MinN:
		r.Status, r.Detail = TermInconclusive, fmt.Sprintf("%d items < minimum %d", n, t.MinN)
	case r.P <= t.Alpha:
		r.Status = TermPass
		if t.Kind == NonInferior {
			r.Detail = fmt.Sprintf("not worse by more than %.1f points (p %.4f): %d vs %d of %d, %d only cand / %d only ref", 100*t.Margin, r.P, a, b, n, r.OnlyCand, r.OnlyRef)
		} else {
			r.Detail = fmt.Sprintf("better by %+.1f points (p %.4f): %d vs %d of %d, %d only cand / %d only ref", 100*r.Diff, r.P, a, b, n, r.OnlyCand, r.OnlyRef)
		}
	case r.PAgainst <= t.Alpha:
		r.Status = TermFail
		if t.Kind == NonInferior {
			r.Detail = fmt.Sprintf("worse than the %.1f point margin allows (p %.4f): %d vs %d of %d, %d only cand / %d only ref", 100*t.Margin, r.PAgainst, a, b, n, r.OnlyCand, r.OnlyRef)
		} else {
			r.Detail = fmt.Sprintf("significantly worse than the reference (p %.4f): %d vs %d of %d", r.PAgainst, a, b, n)
		}
	default:
		r.Status = TermInconclusive
		if t.Kind == NonInferior {
			r.NeededN = stats.PairedNeededN(t.Margin, t.Alpha, 600)
		}
		if t.Kind == NonInferior && r.NeededN > 0 && n < r.NeededN {
			r.Detail = fmt.Sprintf("margin %.1f points cannot be certified with %d items (needs at least %d even with identical outcomes)", 100*t.Margin, n, r.NeededN)
		} else {
			r.Detail = fmt.Sprintf("not shown either way (p %.3f for the claim, %.3f against): %d vs %d of %d, %d only cand / %d only ref", r.P, r.PAgainst, a, b, n, r.OnlyCand, r.OnlyRef)
		}
	}
	return r
}

// Promotion is the verdict over guard and task terms (and, optionally, the continuous checks of Decide).
type Promotion struct {
	Verdict string       `json:"verdict"` // "promote" | "reject" | "keep" (inconclusive: the current version stays)
	Reasons []string     `json:"reasons"`
	Terms   []TermResult `json:"terms"`
	Checks  []Check      `json:"checks,omitempty"`
}

// Promote reports the promote verdict.
func (p Promotion) Promote() bool { return p.Verdict == "promote" }

// DecideTerms combines the terms: any failing guard rejects; any guard that is not shown keeps the current version; when all guards hold, at least ONE
// task term must pass (a failing task term is a regression and rejects). With no task term, or none passing, the verdict is "keep". Nothing is ever
// promoted on insufficient data.
func DecideTerms(guards, tasks []Term) Promotion {
	var p Promotion
	var keep []string
	for _, t := range guards {
		t.Kind = NonInferior
		r := t.Evaluate()
		p.Terms = append(p.Terms, r)
		switch r.Status {
		case TermFail:
			p.Reasons = append(p.Reasons, fmt.Sprintf("guard %s: %s", r.Name, r.Detail))
		case TermInconclusive:
			keep = append(keep, fmt.Sprintf("guard %s unproven: %s", r.Name, r.Detail))
		}
	}
	anyTask := false
	for _, t := range tasks {
		t.Kind = Superior
		r := t.Evaluate()
		p.Terms = append(p.Terms, r)
		switch r.Status {
		case TermPass:
			anyTask = true
		case TermFail:
			p.Reasons = append(p.Reasons, fmt.Sprintf("task %s: %s", r.Name, r.Detail))
		}
	}
	switch {
	case len(p.Reasons) > 0:
		p.Verdict = "reject"
	case len(keep) > 0:
		p.Verdict, p.Reasons = "keep", keep
	case !anyTask:
		p.Verdict = "keep"
		if len(tasks) == 0 {
			p.Reasons = []string{"no task term was evaluated"}
		} else {
			p.Reasons = []string{"no task term is significantly better than the reference"}
		}
	default:
		p.Verdict = "promote"
		var ok []string
		for _, r := range p.Terms {
			if r.Status == TermPass && r.Kind == Superior {
				ok = append(ok, r.Name)
			}
		}
		p.Reasons = []string{"all guards hold and a task term is significantly better: " + strings.Join(ok, ", ")}
	}
	return p
}

// Combine merges the continuous checks of Decide (cloze drift, groundedness, golden replay) with the task terms: a reject of either rejects, a keep of
// either keeps, and only two promotes promote.
func Combine(d Decision, p Promotion) Promotion {
	out := Promotion{Terms: p.Terms, Checks: d.Checks}
	switch {
	case d.Verdict == "reject" || p.Verdict == "reject":
		out.Verdict = "reject"
		if d.Verdict == "reject" {
			out.Reasons = append(out.Reasons, d.Reasons...)
		}
		if p.Verdict == "reject" {
			out.Reasons = append(out.Reasons, p.Reasons...)
		}
	case d.Verdict != "promote" || p.Verdict != "promote":
		out.Verdict = "keep"
		if d.Verdict != "promote" {
			out.Reasons = append(out.Reasons, d.Reasons...)
		}
		if p.Verdict != "promote" {
			out.Reasons = append(out.Reasons, p.Reasons...)
		}
	default:
		out.Verdict = "promote"
		out.Reasons = append(append([]string(nil), d.Reasons...), p.Reasons...)
	}
	return out
}
