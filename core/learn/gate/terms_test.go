package gate

import (
	"math/rand"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The outcomes here are fabricated: the properties of a statistical test need
// a distribution the test knows.

// pair draws n paired outcomes: P(only cand) = p1, P(only ref) = p2, the rest
// agree (half solved, half not).
func pair(r *rand.Rand, n int, p1, p2 float64) (cand, ref []bool) {
	for i := 0; i < n; i++ {
		u := r.Float64()
		switch {
		case u < p1:
			cand, ref = append(cand, true), append(ref, false)
		case u < p1+p2:
			cand, ref = append(cand, false), append(ref, true)
		default:
			v := r.Intn(2) == 0
			cand, ref = append(cand, v), append(ref, v)
		}
	}
	return cand, ref
}

func TestTerm_fill(t *testing.T) {
	t.Run("takes the defaults for the unset fields", func(t *testing.T) {
		got := Term{}.fill()
		assert.Equal(t, 0.05, got.Alpha)
		assert.Equal(t, 30, got.MinN)
		assert.Zero(t, got.Margin)
	})

	t.Run("keeps what the caller set", func(t *testing.T) {
		got := Term{Alpha: 0.01, MinN: 100, Margin: 0.1}.fill()
		assert.Equal(t, 0.01, got.Alpha)
		assert.Equal(t, 100, got.MinN)
		assert.Equal(t, 0.1, got.Margin)
	})

	t.Run("clamps a negative margin to zero", func(t *testing.T) {
		assert.Zero(t, Term{Margin: -0.5}.fill().Margin)
	})
}

func TestTerm_Evaluate(t *testing.T) {
	t.Run("is inconclusive below the minimum item count, whatever the numbers say", func(t *testing.T) {
		c, ref := make([]bool, 10), make([]bool, 10)
		for i := range c {
			c[i] = true // the candidate wins every item
		}
		r := Term{Name: "task", Kind: Superior, Cand: c, Ref: ref}.Evaluate()
		assert.Equal(t, TermInconclusive, r.Status)
		assert.Contains(t, r.Detail, "minimum")
	})

	t.Run("passes a superiority term with a real gain", func(t *testing.T) {
		rng := rand.New(rand.NewSource(5))
		c, ref := pair(rng, 200, 0.18, 0.02)
		r := Term{Name: "task", Kind: Superior, Cand: c, Ref: ref}.Evaluate()
		assert.Equal(t, TermPass, r.Status, r.Detail)
		assert.Positive(t, r.Diff)
		assert.Less(t, r.P, 0.05)
	})

	t.Run("fails a superiority term the candidate loses", func(t *testing.T) {
		rng := rand.New(rand.NewSource(6))
		c, ref := pair(rng, 200, 0.02, 0.18)
		r := Term{Name: "task", Kind: Superior, Cand: c, Ref: ref}.Evaluate()
		assert.Equal(t, TermFail, r.Status, r.Detail)
	})

	t.Run("keeps its level on the null boundary of a superiority term", func(t *testing.T) {
		rng := rand.New(rand.NewSource(7))
		const reps = 400
		rej := 0
		for i := 0; i < reps; i++ {
			c, ref := pair(rng, 60, 0.1, 0.1)
			if (Term{Kind: Superior, Cand: c, Ref: ref}).Evaluate().Status == TermPass {
				rej++
			}
		}
		assert.LessOrEqual(t, float64(rej)/reps, 0.08, "a one-sided 5% test must not reject much more often")
	})

	t.Run("passes a non-inferiority guard the candidate holds", func(t *testing.T) {
		rng := rand.New(rand.NewSource(8))
		c, ref := pair(rng, 400, 0.05, 0.05)
		r := Term{Name: "guard", Kind: NonInferior, Cand: c, Ref: ref, Margin: 0.1}.Evaluate()
		assert.Equal(t, TermPass, r.Status, r.Detail)
	})

	t.Run("fails a non-inferiority guard the candidate breaks", func(t *testing.T) {
		rng := rand.New(rand.NewSource(9))
		c, ref := pair(rng, 300, 0.02, 0.30)
		r := Term{Name: "guard", Kind: NonInferior, Cand: c, Ref: ref, Margin: 0.05}.Evaluate()
		assert.Equal(t, TermFail, r.Status, r.Detail)
	})

	t.Run("keeps its level on the null boundary of a non-inferiority guard", func(t *testing.T) {
		rng := rand.New(rand.NewSource(10))
		const reps, margin = 300, 0.1
		rej := 0
		for i := 0; i < reps; i++ {
			// The truth sits exactly on the boundary: the candidate is worse by the margin.
			c, ref := pair(rng, 120, 0.05, 0.05+margin)
			if (Term{Kind: NonInferior, Cand: c, Ref: ref, Margin: margin}).Evaluate().Status == TermPass {
				rej++
			}
		}
		assert.LessOrEqual(t, float64(rej)/reps, 0.08)
	})

	t.Run("names the sample a margin needs when it cannot be certified", func(t *testing.T) {
		c, ref := make([]bool, 40), make([]bool, 40)
		r := Term{Name: "guard", Kind: NonInferior, Cand: c, Ref: ref, Margin: 0.01}.Evaluate()
		assert.Equal(t, TermInconclusive, r.Status)
		assert.Positive(t, r.NeededN)
		assert.Contains(t, r.Detail, "cannot be certified")
	})

	t.Run("reports the rates, the discordant cells and the candidate interval", func(t *testing.T) {
		rng := rand.New(rand.NewSource(11))
		c, ref := pair(rng, 100, 0.2, 0.1)
		r := Term{Kind: Superior, Cand: c, Ref: ref}.Evaluate()
		assert.Equal(t, 100, r.N)
		assert.InDelta(t, r.RateCand-r.RateRef, r.Diff, 1e-12)
		assert.LessOrEqual(t, r.CandLo, r.RateCand)
		assert.GreaterOrEqual(t, r.CandHi, r.RateCand)
		assert.Positive(t, r.OnlyCand)
		assert.Positive(t, r.OnlyRef)
	})

	t.Run("an unknown kind is inconclusive", func(t *testing.T) {
		r := Term{Name: "x", Kind: TermKind("nonsense"), Cand: []bool{true}, Ref: []bool{false}}.Evaluate()
		assert.Equal(t, TermInconclusive, r.Status)
		assert.Contains(t, r.Detail, "unknown term kind")
	})

	t.Run("is monotone in the wins of each side", func(t *testing.T) {
		const n = 120
		prev := 2.0
		for wins := 0; wins <= 30; wins++ {
			c, ref := make([]bool, n), make([]bool, n)
			for i := 0; i < wins; i++ {
				c[i] = true
			}
			p := Term{Kind: Superior, Cand: c, Ref: ref}.Evaluate().P
			require.LessOrEqualf(t, p, prev+1e-12, "%d wins", wins)
			prev = p
		}
	})
}

func TestPromotion_Promote(t *testing.T) {
	t.Run("is true only for the promote verdict", func(t *testing.T) {
		assert.True(t, Promotion{Verdict: "promote"}.Promote())
		assert.False(t, Promotion{Verdict: "keep"}.Promote())
		assert.False(t, Promotion{Verdict: "reject"}.Promote())
	})
}

func TestDecideTerms(t *testing.T) {
	rng := rand.New(rand.NewSource(21))
	heldGuard := func() Term {
		c, ref := pair(rng, 400, 0.05, 0.05)
		return Term{Name: "ground", Cand: c, Ref: ref, Margin: 0.1}
	}
	wonTask := func() Term {
		c, ref := pair(rng, 200, 0.18, 0.02)
		return Term{Name: "qa", Cand: c, Ref: ref}
	}

	t.Run("promotes when every guard holds and a task is better", func(t *testing.T) {
		p := DecideTerms([]Term{heldGuard()}, []Term{wonTask()})
		assert.Equal(t, "promote", p.Verdict, p.Reasons)
		assert.Contains(t, strings.Join(p.Reasons, ";"), "qa")
	})

	t.Run("rejects a broken guard", func(t *testing.T) {
		c, ref := pair(rng, 300, 0.02, 0.30)
		p := DecideTerms([]Term{{Name: "ground", Cand: c, Ref: ref, Margin: 0.05}}, []Term{wonTask()})
		assert.Equal(t, "reject", p.Verdict)
		assert.Contains(t, strings.Join(p.Reasons, ";"), "guard ground")
	})

	t.Run("rejects a task term that is a regression", func(t *testing.T) {
		c, ref := pair(rng, 200, 0.02, 0.18)
		p := DecideTerms([]Term{heldGuard()}, []Term{{Name: "qa", Cand: c, Ref: ref}})
		assert.Equal(t, "reject", p.Verdict)
		assert.Contains(t, strings.Join(p.Reasons, ";"), "task qa")
	})

	t.Run("keeps the version while a guard is unproven", func(t *testing.T) {
		c, ref := make([]bool, 10), make([]bool, 10)
		p := DecideTerms([]Term{{Name: "ground", Cand: c, Ref: ref, Margin: 0.1}}, []Term{wonTask()})
		assert.Equal(t, "keep", p.Verdict)
		assert.Contains(t, strings.Join(p.Reasons, ";"), "unproven")
	})

	t.Run("keeps the version without a task term", func(t *testing.T) {
		p := DecideTerms([]Term{heldGuard()}, nil)
		assert.Equal(t, "keep", p.Verdict)
		assert.Equal(t, []string{"no task term was evaluated"}, p.Reasons)
	})

	t.Run("keeps the version when no task term is better", func(t *testing.T) {
		c, ref := pair(rng, 200, 0.05, 0.05)
		p := DecideTerms([]Term{heldGuard()}, []Term{{Name: "qa", Cand: c, Ref: ref}})
		assert.Equal(t, "keep", p.Verdict)
		assert.Contains(t, strings.Join(p.Reasons, ";"), "no task term")
	})

	t.Run("evaluates the guards as non-inferiority and the tasks as superiority", func(t *testing.T) {
		p := DecideTerms([]Term{heldGuard()}, []Term{wonTask()})
		require.Len(t, p.Terms, 2)
		assert.Equal(t, NonInferior, p.Terms[0].Kind)
		assert.Equal(t, Superior, p.Terms[1].Kind)
	})
}

func TestCombine(t *testing.T) {
	promoted := Promotion{Verdict: "promote", Reasons: []string{"terms"}}

	t.Run("a reject of either side rejects", func(t *testing.T) {
		assert.Equal(t, "reject", Combine(Decision{Verdict: "reject", Reasons: []string{"cloze"}}, promoted).Verdict)
		assert.Equal(t, "reject", Combine(Decision{Verdict: "promote"}, Promotion{Verdict: "reject"}).Verdict)
	})

	t.Run("a keep of either side keeps", func(t *testing.T) {
		assert.Equal(t, "keep", Combine(Decision{Verdict: "keep", Reasons: []string{"few items"}}, promoted).Verdict)
		assert.Equal(t, "keep", Combine(Decision{Verdict: "promote"}, Promotion{Verdict: "keep", Reasons: []string{"unproven"}}).Verdict)
	})

	t.Run("only two promotes promote", func(t *testing.T) {
		assert.True(t, Combine(Decision{Verdict: "promote", Reasons: []string{"checks"}}, promoted).Promote())
	})

	t.Run("carries the reasons of the side that decided it", func(t *testing.T) {
		got := Combine(Decision{Verdict: "reject", Reasons: []string{"cloze"}}, promoted)
		assert.Equal(t, []string{"cloze"}, got.Reasons, "a promoted side adds no reason to a reject")
	})

	t.Run("carries the terms and the checks through", func(t *testing.T) {
		d := Decision{Verdict: "promote", Checks: []Check{{Name: "cloze vs previous"}}}
		p := Promotion{Verdict: "promote", Terms: []TermResult{{Name: "qa"}}}
		got := Combine(d, p)
		assert.Equal(t, d.Checks, got.Checks)
		assert.Equal(t, p.Terms, got.Terms)
	})
}
