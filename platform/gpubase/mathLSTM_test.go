package gpubase

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngineBase_LSTMStep(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "lstm_step_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.LSTMStep(ctx, p[0], p[1], p[2], p[3], p[4], p[5], 64)
		},
		grid: [3]int{2, 1, 1}, block: [3]int{128, 1, 1}, shared: 768, nargs: 7,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(64), l.args[6]) })
		},
	})

	t.Run("hidden dim must be a positive multiple of 4", func(t *testing.T) {
		for _, h := range []int{0, -4, 6} {
			d := newRecDriver(t)
			e := engineWith(t, d, "lstm_step_kernel")
			p := allocBufs(t, d, 6)
			err := e.LSTMStep(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], p[5], h)
			assert.ErrorContains(t, err, "multiple of 4")
			assert.Empty(t, d.recorded())
		}
	})
}
