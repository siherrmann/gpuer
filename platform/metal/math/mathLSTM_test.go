//go:build metal || darwin

package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func lstmStepOracle(gx, hhT, h, c []float32, hidden int) (hOut, cOut []float32) {
	sigmoid := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	hOut, cOut = make([]float32, hidden), make([]float32, hidden)
	pre := func(r int) float64 {
		acc := float64(gx[r])
		for k := 0; k < hidden; k++ {
			acc += float64(hhT[k*4*hidden+r]) * float64(h[k])
		}
		return acc
	}
	for u := 0; u < hidden; u++ {
		i, f := sigmoid(pre(u)), sigmoid(pre(hidden+u))
		g, o := math.Tanh(pre(2*hidden+u)), sigmoid(pre(3*hidden+u))
		cn := f*float64(c[u]) + i*g
		cOut[u] = float32(cn)
		hOut[u] = float32(o * math.Tanh(cn))
	}
	return hOut, cOut
}

func TestMathEngine_LSTMStep(t *testing.T) {
	t.Run("rejects hidden dims that are not a positive multiple of four", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 64)
		for _, hidden := range []int{0, -4, 6} {
			assert.ErrorContains(t, eng.LSTMStep(ctx, p, p, p, p, p, p, hidden), "multiple of 4", "hidden=%d", hidden)
		}
	})

	t.Run("matches the float64 reference", func(t *testing.T) {
		for _, hidden := range []int{4, 36, 64} {
			d, eng, ctx := newTestEngine(t)
			gx := ramp(4*hidden, 0.1)
			hhT := ramp(hidden*4*hidden, 0.02)
			h := ramp(hidden, 0.15)
			c := ramp(hidden, 0.2)
			dH, dC := devZeros(t, d, hidden), devZeros(t, d, hidden)
			require.NoError(t, eng.LSTMStep(ctx, devF32(t, d, gx), devF32(t, d, hhT), devF32(t, d, h), devF32(t, d, c), dH, dC, hidden))
			wantH, wantC := lstmStepOracle(gx, hhT, h, c, hidden)
			assertClose(t, wantH, readF32(t, d, dH, hidden), 1e-4)
			assertClose(t, wantC, readF32(t, d, dC, hidden), 1e-4)
		}
	})
}
