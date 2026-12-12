package math

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_LSTMStep(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	const H = 4
	r := rand.New(rand.NewSource(5))
	gx, whh := egRand(r, 4*H, 1), egRand(r, H*4*H, 0.5)
	t.Run("matches the float64 cell", func(t *testing.T) {
		hIn, cIn := egRand(r, H, 1), egRand(r, H, 1)
		hOut, cOut := make([]float32, H), make([]float32, H)
		require.NoError(t, e.LSTMStep(ctx, devF(gx), devF(whh), devF(hIn), devF(cIn), devF(hOut), devF(cOut), H))
		wantH, wantC := lstmCellRef(gx, whh, f64s32(hIn), f64s32(cIn), H)
		egNear(t, wantH, hOut, 1e-5, "h")
		egNear(t, wantC, cOut, 1e-5, "c")
	})
	t.Run("zero state uses only the input gates", func(t *testing.T) {
		hOut, cOut := make([]float32, H), make([]float32, H)
		require.NoError(t, e.LSTMStep(ctx, devF(gx), devF(whh), devF(make([]float32, H)), devF(make([]float32, H)), devF(hOut), devF(cOut), H))
		wantH, wantC := lstmCellRef(gx, whh, make([]float64, H), make([]float64, H), H)
		egNear(t, wantH, hOut, 1e-5, "h")
		egNear(t, wantC, cOut, 1e-5, "c")
	})
	t.Run("hidden size must be a positive multiple of 4", func(t *testing.T) {
		for _, h := range []int{0, -4, 3, 6} {
			assert.Error(t, e.LSTMStep(ctx, nil, nil, nil, nil, nil, nil, h), "H=%d", h)
		}
	})
}
