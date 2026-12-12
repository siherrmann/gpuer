package field

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestField_Render(t *testing.T) {
	t.Run("renders in chunks of the batch size at the step midpoints", func(t *testing.T) {
		f, dev, disp := newTestField(t)
		dev.setFloats(f.acc, []float32{0.5, 0.25, 0.125})
		rayO, rayD := make([]float32, 7*3), make([]float32, 7*3)
		rgb, opacity, err := f.Render(context.Background(), rayO, rayD, [3]float32{1, 0, 0.5})
		require.NoError(t, err)
		assert.Len(t, rgb, 21)
		assert.Equal(t, []float32{0.5, 0.25, 0.125, 0.5, 0.25, 0.125, 0.5}, opacity)
		var rays, seeds []any
		for _, c := range disp.calls {
			if c.kernel == backend.KERNEL_RAY_MARCH {
				rays, seeds = append(rays, c.args[0]), append(seeds, c.args[len(c.args)-1])
			}
		}
		assert.Equal(t, []any{int32(3), int32(3), int32(1)}, rays)
		assert.Equal(t, []any{uint32(0), uint32(0), uint32(0)}, seeds)
		assert.Equal(t, []float32{1, 0, 0.5, 1, 0, 0.5, 1, 0, 0.5}, dev.floats(f.bg, 9))
		assert.Empty(t, only(disp.kernels(), backend.KERNEL_VOLUME_LOSS, backend.KERNEL_ADAMW_STEP), "rendering does not train")
	})
	t.Run("no rays render nothing", func(t *testing.T) {
		f, _, disp := newTestField(t)
		rgb, opacity, err := f.Render(context.Background(), nil, nil, [3]float32{})
		require.NoError(t, err)
		assert.Empty(t, rgb)
		assert.Empty(t, opacity)
		assert.Empty(t, disp.calls)
	})
	t.Run("rejects mismatched rays", func(t *testing.T) {
		f, _, _ := newTestField(t)
		_, _, err := f.Render(context.Background(), make([]float32, 6), make([]float32, 3), [3]float32{})
		assert.ErrorIs(t, err, ErrBatch)
	})
	t.Run("stops on a cancelled context", func(t *testing.T) {
		f, _, disp := newTestField(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err := f.Render(ctx, make([]float32, 3), make([]float32, 3), [3]float32{})
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, disp.calls)
	})
	t.Run("passes on a failed forward", func(t *testing.T) {
		f, _, disp := newTestField(t)
		disp.failOn = backend.KERNEL_VOLUME_RENDER_FWD
		_, _, err := f.Render(context.Background(), make([]float32, 3), make([]float32, 3), [3]float32{})
		assert.ErrorIs(t, err, errBoom)
	})
}
