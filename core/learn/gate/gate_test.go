package gate

import (
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The losses here are fabricated: a statistical gate needs a distribution the
// test knows.

// stackWith is a stack of n cloze losses around mean.
func stackWith(r *rand.Rand, n int, mean, spread float64) *Stack {
	s := &Stack{}
	for i := 0; i < n; i++ {
		s.Cloze.Loss = append(s.Cloze.Loss, mean+spread*r.NormFloat64())
	}
	return s
}

// shifted is s with every loss moved by `by` plus noise: a version that got
// better (negative by) or worse (positive by).
func shifted(s *Stack, by, noise float64, r *rand.Rand) *Stack {
	c := &Stack{}
	for _, l := range s.Cloze.Loss {
		c.Cloze.Loss = append(c.Cloze.Loss, l+by+noise*r.NormFloat64())
	}
	return c
}

// gateFixture is a base, the previous version that improved on it, and the
// anchor (the previous version).
func gateFixture(seed int64) (base, prev *Stack, r *rand.Rand) {
	r = rand.New(rand.NewSource(seed))
	base = stackWith(r, 60, 3.0, 0.8)
	prev = shifted(base, -0.10, 0.03, r)
	return base, prev, r
}

// checkNamed is the check of that name, or the zero check.
func checkNamed(d Decision, name string) Check {
	for _, c := range d.Checks {
		if c.Name == name {
			return c
		}
	}
	return Check{}
}

func TestDefaultGate(t *testing.T) {
	t.Run("is the documented set of thresholds", func(t *testing.T) {
		g := DefaultGate()
		assert.Equal(t, 0.95, g.Conf)
		assert.Equal(t, 30, g.MinCloze)
		assert.Equal(t, 0.02, g.ClozeTolPrev)
		assert.Equal(t, 0.05, g.ClozeTolAnch)
		assert.Equal(t, 0.30, g.DriftBudget)
		assert.Equal(t, 15, g.MinGround)
		assert.Equal(t, 0.05, g.GroundTol)
		assert.Equal(t, 10, g.MinReplay)
		assert.Equal(t, 0.5, g.ReplayFloor)
		assert.Equal(t, 0.10, g.ReplayTol)
	})

	t.Run("requires no gain over the base and does not enforce the extras", func(t *testing.T) {
		g := DefaultGate()
		assert.Zero(t, g.MinGain)
		assert.False(t, g.RequireExtra)
	})
}

func TestGateConfig_fill(t *testing.T) {
	t.Run("fills every zero field with the default", func(t *testing.T) {
		var c GateConfig
		c.fill()
		assert.Equal(t, DefaultGate(), c)
	})

	t.Run("keeps what the caller set", func(t *testing.T) {
		c := GateConfig{Conf: 0.99, MinCloze: 5, ClozeTolPrev: 0.5}
		c.fill()
		assert.Equal(t, 0.99, c.Conf)
		assert.Equal(t, 5, c.MinCloze)
		assert.Equal(t, 0.5, c.ClozeTolPrev)
		assert.Equal(t, DefaultGate().MinGround, c.MinGround)
	})

	t.Run("does not touch the two flags", func(t *testing.T) {
		c := GateConfig{MinGain: 0.2, RequireExtra: true}
		c.fill()
		assert.Equal(t, 0.2, c.MinGain)
		assert.True(t, c.RequireExtra)
	})
}

func TestDecision_Promote(t *testing.T) {
	t.Run("is true only for the promote verdict", func(t *testing.T) {
		assert.True(t, Decision{Verdict: "promote"}.Promote())
		assert.False(t, Decision{Verdict: "keep"}.Promote())
		assert.False(t, Decision{Verdict: "reject"}.Promote())
		assert.False(t, Decision{}.Promote())
	})
}

func TestDecide(t *testing.T) {
	t.Run("promotes a candidate that improves further", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		good := shifted(prev, -0.05, 0.03, r)
		d := Decide(GateConfig{}, GateInput{Cand: good, Prev: prev, Anchor: prev, Base: base})
		assert.Equal(t, "promote", d.Verdict, d.Reasons)
	})

	t.Run("rejects a candidate that is worse than the previous version", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		bad := shifted(prev, +0.15, 0.03, r)
		d := Decide(GateConfig{}, GateInput{Cand: bad, Prev: prev, Anchor: prev, Base: base})
		assert.Equal(t, "reject", d.Verdict)
		assert.Contains(t, strings.Join(d.Reasons, ";"), "cloze vs previous")
	})

	t.Run("rejects slow creep the per-step tolerance would let through", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		creep := shifted(prev, 0.012, 0.9, r) // a tiny mean shift with a lot of per-item churn
		d := Decide(GateConfig{DriftBudget: 0.3}, GateInput{Cand: creep, Prev: prev, Anchor: prev, Base: base})
		assert.Equal(t, "reject", d.Verdict)
		assert.Contains(t, strings.Join(d.Reasons, ";"), "drift")
	})

	t.Run("keeps the current version on too few items", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		good := shifted(prev, -0.05, 0.03, r)
		few := &Stack{Cloze: ClozeScores{Loss: good.Cloze.Loss[:10]}}
		prevFew := &Stack{Cloze: ClozeScores{Loss: prev.Cloze.Loss[:10]}}
		d := Decide(GateConfig{}, GateInput{Cand: few, Prev: prevFew, Anchor: prevFew, Base: base})
		assert.Equal(t, "keep", d.Verdict, "the gate never promotes blindly")
	})

	t.Run("keeps the current version without a candidate", func(t *testing.T) {
		d := Decide(GateConfig{}, GateInput{})
		assert.Equal(t, "keep", d.Verdict)
		assert.Equal(t, []string{"no candidate measured"}, d.Reasons)
	})

	t.Run("the first version only has to be no worse than the base", func(t *testing.T) {
		base, _, r := gateFixture(2)
		first := shifted(base, -0.01, 0.03, r)
		assert.Equal(t, "promote", Decide(GateConfig{}, GateInput{Cand: first, Base: base}).Verdict)
	})

	t.Run("a required gain the first version does not have rejects it", func(t *testing.T) {
		base, _, r := gateFixture(2)
		first := shifted(base, -0.01, 0.03, r)
		d := Decide(GateConfig{MinGain: 0.2}, GateInput{Cand: first, Base: base})
		assert.Equal(t, "reject", d.Verdict)
		assert.Contains(t, strings.Join(d.Reasons, ";"), "gain")
	})

	t.Run("rejects a candidate that invents claims even when its loss is fine", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		good := shifted(prev, -0.05, 0.03, r)
		cand := &Stack{Cloze: good.Cloze}
		ref := &Stack{Cloze: prev.Cloze}
		for i := 0; i < 20; i++ {
			cand.Ground = append(cand.Ground, Ground{N: 4, Supported: 1})
			ref.Ground = append(ref.Ground, Ground{N: 4, Supported: 4})
		}
		d := Decide(GateConfig{}, GateInput{Cand: cand, Prev: ref, Anchor: prev, Base: base})
		assert.Equal(t, "reject", d.Verdict)
		assert.Contains(t, strings.Join(d.Reasons, ";"), "groundedness")
	})

	t.Run("rejects agreement below the replay floor", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		good := shifted(prev, -0.05, 0.03, r)
		cand := &Stack{Cloze: good.Cloze}
		for i := 0; i < 12; i++ {
			cand.Agree = append(cand.Agree, i < 2)
		}
		assert.Equal(t, "reject", Decide(GateConfig{}, GateInput{Cand: cand, Prev: prev, Anchor: prev, Base: base}).Verdict)
	})

	t.Run("too few replay entries are not enforced by default", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		good := shifted(prev, -0.05, 0.03, r)
		cand := &Stack{Cloze: good.Cloze, Agree: []bool{false, false, true, true}}
		d := Decide(GateConfig{}, GateInput{Cand: cand, Prev: prev, Anchor: prev, Base: base})
		assert.Equal(t, "promote", d.Verdict)
		assert.Equal(t, StatusInsufficient, checkNamed(d, "golden replay").Status)
	})

	t.Run("RequireExtra makes an insufficient extra keep the version", func(t *testing.T) {
		base, prev, r := gateFixture(2)
		good := shifted(prev, -0.05, 0.03, r)
		cand := &Stack{Cloze: good.Cloze, Agree: []bool{false, false, true, true}}
		d := Decide(GateConfig{RequireExtra: true}, GateInput{Cand: cand, Prev: prev, Anchor: prev, Base: base})
		assert.Equal(t, "keep", d.Verdict)
	})

	t.Run("an extra that cannot be certified does not block the promotion", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		base := stackWith(r, 60, 3.0, 0.8)
		cand := shifted(base, -0.3, 0.03, r)
		cand.Ground = make([]Ground, 19)
		base.Ground = make([]Ground, 19)
		for i := range cand.Ground {
			base.Ground[i] = Ground{N: 4, Supported: 2 + i%3}
			cand.Ground[i] = Ground{N: 4, Supported: 2 + (i+1)%3}
		}
		d := Decide(GateConfig{}, GateInput{Cand: cand, Base: base})
		assert.Contains(t, []Status{StatusInconclusive, StatusPass}, checkNamed(d, "groundedness").Status)
		assert.Equal(t, "promote", d.Verdict)
	})

	t.Run("a cloze interval too wide to certify keeps the version", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		base := stackWith(r, 60, 3.0, 0.8)
		noisy := &Stack{}
		for i, l := range base.Cloze.Loss { // mean difference zero, large per-item churn
			noisy.Cloze.Loss = append(noisy.Cloze.Loss, l+[]float64{-1, 1}[i%2])
		}
		d := Decide(GateConfig{MinCloze: 30}, GateInput{Cand: noisy, Base: &Stack{Cloze: base.Cloze}})
		assert.Equal(t, "keep", d.Verdict)
	})

	t.Run("skips a comparison it has no reference for", func(t *testing.T) {
		base, _, r := gateFixture(2)
		cand := shifted(base, -0.1, 0.03, r)
		d := Decide(GateConfig{}, GateInput{Cand: cand, Base: base})
		assert.Equal(t, StatusSkipped, checkNamed(d, "cloze vs previous").Status)
	})

	t.Run("reports no interval bound as an infinity", func(t *testing.T) {
		base, _, r := gateFixture(2)
		one := &Stack{Cloze: ClozeScores{Loss: shifted(base, -0.1, 0, r).Cloze.Loss[:1]}}
		d := Decide(GateConfig{}, GateInput{Cand: one, Base: &Stack{Cloze: ClozeScores{Loss: base.Cloze.Loss[:1]}}})
		for _, c := range d.Checks {
			require.Falsef(t, math.IsInf(c.Lo, 0) || math.IsInf(c.Hi, 0), "check %q carries an infinity", c.Name)
		}
	})
}

func TestFin(t *testing.T) {
	t.Run("keeps a finite value", func(t *testing.T) {
		assert.Equal(t, 1.5, fin(1.5))
		assert.Equal(t, -1.5, fin(-1.5))
	})

	t.Run("clamps both infinities", func(t *testing.T) {
		assert.Equal(t, 1e18, fin(math.Inf(1)))
		assert.Equal(t, -1e18, fin(math.Inf(-1)))
	})

	t.Run("clamps a value past the bound", func(t *testing.T) {
		assert.Equal(t, 1e18, fin(1e19))
		assert.Equal(t, -1e18, fin(-1e19))
	})

	t.Run("turns NaN into zero, so the report stays valid JSON", func(t *testing.T) {
		assert.Zero(t, fin(math.NaN()))
	})
}
