package gpubase

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngineBase_MemHeadScatter(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "memhead_scatter_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.MemHeadScatter(ctx, p[0], p[1], p[2], p[3], p[4], 3, 1000, 50, 4)
			},
			grid: [3]int{4, 3, 1}, block: [3]int{256, 1, 1}, nargs: 9,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(3), l.args[5])
					assert.Equal(t, int32(1000), l.args[6])
					assert.Equal(t, int32(50), l.args[7])
					assert.Equal(t, float32(4), l.args[8])
				})
			},
		})
	})
}

func TestMathEngineBase_MemHeadDictAdd(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "memhead_dict_add_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.MemHeadDictAdd(ctx, p[0], p[1], p[2], -1, 5, 600)
			},
			grid: [3]int{3, 5, 1}, block: [3]int{256, 1, 1}, nargs: 6,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, float32(-1), l.args[3])
					assert.Equal(t, int32(5), l.args[4])
					assert.Equal(t, int32(600), l.args[5])
				})
			},
		})
	})
}

func TestMathEngineBase_MemHeadMix(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "memhead_mix_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.MemHeadMix(ctx, p[0], p[1], p[2], p[3], p[4], p[5], p[6], 3, 50, 16)
			},
			grid: [3]int{3, 1, 1}, block: [3]int{512, 1, 1}, nargs: 10,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(3), l.args[7])
					assert.Equal(t, int32(50), l.args[8])
					assert.Equal(t, int32(16), l.args[9])
				})
			},
		})
	})
}
