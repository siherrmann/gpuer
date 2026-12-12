package gpubase

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngineBase_stateLaunch(t *testing.T) {
	t.Run("launches the named kernel with shared memory", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "k")
		st := &fakeStream{h: 2}
		require.NoError(t, e.stateLaunch(backend.DriverContext{Driver: d, Stream: st}, "k", [3]int{1, 2, 3}, [3]int{4, 5, 6}, 77, "x"))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, [3]int{1, 2, 3}, ls[0].grid)
		assert.Equal(t, [3]int{4, 5, 6}, ls[0].block)
		assert.Equal(t, 77, ls[0].shared)
		assert.Equal(t, []any{"x"}, ls[0].args)
		assert.Same(t, st, ls[0].stream)
	})

	t.Run("missing kernel names itself", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		assert.ErrorContains(t, e.stateLaunch(backend.DriverContext{Driver: d}, "k", [3]int{1, 1, 1}, [3]int{1, 1, 1}, 0), "k not loaded")
	})
}

func TestMathEngineBase_CachedSelfAttentionDev(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "cached_self_attention_dev_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.CachedSelfAttentionDev(ctx, p[0], p[1], p[2], p[3], p[4], 4, 64, 128, 0, 0.125)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{32, 1, 1}, shared: 8576, nargs: 10,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(64), l.args[6])
					assert.Equal(t, float32(0.125), l.args[9])
				})
			},
		})
	})
}

func TestMathEngineBase_CachedSelfAttentionBatchedDev(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "cached_self_attention_batched_dev_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.CachedSelfAttentionBatchedDev(ctx, p[0], p[1], p[2], p[3], p[4], 4, 64, 128, 3, 10, 0.125)
		},
		grid: [3]int{4, 3, 1}, block: [3]int{32, 1, 1}, shared: 8576, nargs: 11,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(3), l.args[8])
				assert.Equal(t, int32(10), l.args[9])
			})
		},
	})

	t.Run("non-positive numQueries is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 5)
		assert.NoError(t, e.CachedSelfAttentionBatchedDev(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], p[4], 4, 64, 128, 0, 10, 1))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_RoPEInterleavedDev(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "rope_interleaved_dev_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.RoPEInterleavedDev(ctx, p[0], p[1], p[2], 8, 2, 64, 10000)
			},
			grid: [3]int{1, 1, 1}, block: [3]int{256, 1, 1}, nargs: 7,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, uint32(8), l.args[3])
					assert.Equal(t, uint32(2), l.args[4])
					assert.Equal(t, uint32(64), l.args[5])
					assert.Equal(t, float32(10000), l.args[6])
				})
			},
		})
	})
}

func TestMathEngineBase_RoPEInterleavedBatchedDev(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "rope_interleaved_batched_dev_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RoPEInterleavedBatchedDev(ctx, p[0], p[1], p[2], 3, 8, 2, 64, 10000)
		},
		grid: [3]int{4, 3, 1}, block: [3]int{64, 1, 1}, nargs: 8,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, uint32(3), l.args[3])
				assert.Equal(t, uint32(64), l.args[6])
			})
		},
	})

	t.Run("non-positive numRows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.RoPEInterleavedBatchedDev(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 8, 2, 64, 1))
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_WriteRowsDev(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "write_rows_dev_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.WriteRowsDev(ctx, p[0], p[1], p[2], 3, 100)
		},
		grid: [3]int{2, 1, 1}, block: [3]int{256, 1, 1}, nargs: 5,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(300), l.args[3])
				assert.Equal(t, int32(100), l.args[4])
			})
		},
	})

	t.Run("empty write is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.WriteRowsDev(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 100))
		assert.NoError(t, e.WriteRowsDev(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 3, 0))
		assert.Empty(t, d.recorded())
	})
}
