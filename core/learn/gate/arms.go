package gate

import (
	"fmt"

	"github.com/siherrmann/gpuer/core/stats"
)

// Control arms (11.5): a gain only counts against the matching control arm on the SAME items. An Arm is the per-item outcome list of one
// configuration (full system, learning off with the same history in the context, adapter off, ...); Compare turns two arms into a paired
// contrast and SeedNoise measures how many outcomes flip between two seeds of the same configuration (the floor below which a difference is noise).

// Arm is one configuration's outcomes; item i is the same item in every arm of a comparison.
type Arm struct {
	Name string
	Out  []bool
}

// Contrast is the paired comparison of a test arm with a control arm.
type Contrast struct {
	Test, Control string
	N             int
	TestRate      float64
	ControlRate   float64
	OnlyTest      int
	OnlyControl   int
	Gain          int     // items the test arm solves more (OnlyTest - OnlyControl)
	GainPoints    float64 // in rate points (percent)
	P             float64 // one-sided exact sign test: the test arm is better
	Lo, Hi        float64 // paired interval of the rate difference
	MinGain       int
	Pass          bool // Gain >= MinGain and P < Alpha
	Alpha         float64
}

// Compare contrasts test with control (paired by index). The contrast passes when the test arm solves at least minGain more items AND the exact one-sided
// sign test is below alpha (default 0.05).
func Compare(test, control Arm, minGain int, alpha float64) Contrast {
	if alpha <= 0 {
		alpha = 0.05
	}
	n := min(len(test.Out), len(control.Out))
	c := Contrast{Test: test.Name, Control: control.Name, N: n, MinGain: minGain, Alpha: alpha}
	pp := stats.PairedProportion(test.Out[:n], control.Out[:n], 1-2*alpha)
	c.OnlyTest, c.OnlyControl = pp.OnlyA, pp.OnlyB
	c.TestRate, c.ControlRate = pp.RateA, pp.RateB
	c.Gain = pp.OnlyA - pp.OnlyB
	c.GainPoints = 100 * pp.Diff
	c.Lo, c.Hi = pp.Lo, pp.Hi
	c.P = stats.SignTestUpper(pp.OnlyA, pp.OnlyB)
	c.Pass = n > 0 && c.Gain >= minGain && c.P < alpha
	return c
}

// String renders the contrast on one line.
func (c Contrast) String() string {
	v := "no gain beyond the control"
	if c.Pass {
		v = "GAIN"
	}
	return fmt.Sprintf("%s vs %s: %d vs %d of %d (%+d items, %+.1f points, p %.4f, needs >= %+d): %s", c.Test, c.Control,
		int(c.TestRate*float64(c.N)+0.5), int(c.ControlRate*float64(c.N)+0.5), c.N, c.Gain, c.GainPoints, c.P, c.MinGain, v)
}

// Noise is the disagreement of two seeds of the same configuration.
type Noise struct {
	N        int
	Flips    int     // items solved by exactly one of the two seeds
	FlipRate float64 // Flips / N
	Lo, Hi   float64 // Wilson interval of the flip rate (95%)
	Net      int     // seed A solved Net more items than seed B (a systematic offset between seeds, not noise)
}

// SeedNoise compares the outcomes of two seeds of one configuration. Differences between arms smaller than the flip count are not interpretable.
func SeedNoise(a, b []bool) Noise {
	n := min(len(a), len(b))
	pp := stats.PairedProportion(a[:n], b[:n], 0.95)
	z := Noise{N: n, Flips: pp.Discordant, Net: pp.OnlyA - pp.OnlyB}
	if n > 0 {
		z.FlipRate = float64(z.Flips) / float64(n)
	}
	z.Lo, z.Hi = stats.Wilson(z.Flips, n, 0.95)
	return z
}
