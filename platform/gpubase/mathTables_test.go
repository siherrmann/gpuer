package gpubase

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngineBase_tableKernel(t *testing.T) {
	t.Run("returns the loaded kernel", func(t *testing.T) {
		e := engineWith(t, newRecDriver(t), "k")
		fn, err := e.tableKernel("k")
		require.NoError(t, err)
		assert.Equal(t, "k", fn.(*fakeFn).name)
	})

	t.Run("missing kernel names itself", func(t *testing.T) {
		e := engineWith(t, newRecDriver(t))
		fn, err := e.tableKernel("k")
		assert.Nil(t, fn)
		assert.ErrorContains(t, err, "k not loaded")
	})
}

func TestMathEngineBase_FirstInSet(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "first_in_set_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.FirstInSet(ctx, p[0], p[1], p[2], 1000, 8, 4)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(8), l.args[3])
				assert.Equal(t, int32(4), l.args[4])
				assert.Equal(t, int32(1000), l.args[5])
			})
		},
	})

	t.Run("non-positive rows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.FirstInSet(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 8, 4))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_SinCosTable(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "sincos_table_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.SinCosTable(ctx, p[0], p[1], p[2], 10, 100, backend.SINCOS_SIN_COS, 10000, 64)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 8,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(10), l.args[3])
				assert.Equal(t, int32(100), l.args[4])
				assert.Equal(t, int32(backend.SINCOS_SIN_COS), l.args[5])
				assert.Equal(t, float32(10000), l.args[6])
				assert.Equal(t, float32(64), l.args[7])
			})
		},
	})

	t.Run("empty table is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.SinCosTable(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 100, backend.SINCOS_COS_SIN, 1, 1))
		assert.NoError(t, e.SinCosTable(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 10, 0, backend.SINCOS_COS_SIN, 1, 1))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_HannWindow(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "hann_window_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.HannWindow(ctx, p[0], 1000, 999)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 3,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(1000), l.args[1])
				assert.Equal(t, float32(999), l.args[2])
			})
		},
	})

	t.Run("non-positive n is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 1)
		assert.NoError(t, e.HannWindow(backend.DriverContext{Driver: d}, p[0], 0, 1))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_DftBasis(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "dft_basis_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.DftBasis(ctx, p[0], p[1], p[2], 10, 100, 256)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(10), l.args[3])
				assert.Equal(t, int32(100), l.args[4])
				assert.Equal(t, int32(256), l.args[5])
			})
		},
	})

	t.Run("empty basis is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.DftBasis(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 100, 256))
		assert.NoError(t, e.DftBasis(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 10, 0, 256))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_MelFilterBank(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "mel_filter_bank_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.MelFilterBank(ctx, p[0], 10, 100, 0, 8000, 16000)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(10), l.args[1])
				assert.Equal(t, int32(100), l.args[2])
				assert.Equal(t, float32(8000), l.args[4])
				assert.Equal(t, int32(16000), l.args[5])
			})
		},
	})

	t.Run("degenerate sizes are a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 1)
		assert.NoError(t, e.MelFilterBank(backend.DriverContext{Driver: d}, p[0], 1, 10, 0, 1, 1))
		assert.NoError(t, e.MelFilterBank(backend.DriverContext{Driver: d}, p[0], 10, 0, 0, 1, 1))
		assert.Empty(t, d.recorded())
	})
}
