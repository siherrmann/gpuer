package field

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// fieldKernels are the kernels of a step that are not part of a layer.
var fieldKernels = []string{
	backend.KERNEL_RAY_MARCH, backend.KERNEL_HASHGRID_FWD, backend.KERNEL_SH_ENCODE, backend.KERNEL_COPY_COLS,
	backend.KERNEL_VOLUME_RENDER_FWD, backend.KERNEL_VOLUME_LOSS, backend.KERNEL_VOLUME_RENDER_BWD, backend.KERNEL_HASHGRID_BWD,
}

func TestField_Step(t *testing.T) {
	t.Run("forward, loss, backward and one Adam step per parameter, returning the summed loss", func(t *testing.T) {
		f, dev, disp := newTestField(t)
		dev.setFloats(f.loss, []float32{0.25, 0.5, 1})
		loss, err := f.Step(context.Background(), testBatch(3))
		require.NoError(t, err)
		assert.InDelta(t, 1.75, loss, 1e-9)
		assert.Equal(t, 1, f.step)
		assert.Equal(t, []string{backend.KERNEL_RAY_MARCH, backend.KERNEL_HASHGRID_FWD, backend.KERNEL_SH_ENCODE, backend.KERNEL_COPY_COLS, backend.KERNEL_COPY_COLS,
			backend.KERNEL_VOLUME_RENDER_FWD, backend.KERNEL_VOLUME_LOSS, backend.KERNEL_VOLUME_RENDER_BWD, backend.KERNEL_HASHGRID_BWD},
			only(disp.kernels(), fieldKernels...))
		assert.Len(t, only(disp.kernels(), backend.KERNEL_ADAMW_STEP), 2*layerCount+1)
	})
	t.Run("uploads the batch", func(t *testing.T) {
		f, dev, _ := newTestField(t)
		b := testBatch(3)
		b.Target[11] = 0.5
		b.RayD[0] = 1
		_, err := f.Step(context.Background(), b)
		require.NoError(t, err)
		assert.Equal(t, b.Target, dev.floats(f.target, 12))
		assert.Equal(t, b.RayD, dev.floats(f.rayD, 9))
	})
	t.Run("seeds the march with the step number", func(t *testing.T) {
		f, _, disp := newTestField(t)
		for range 2 {
			_, err := f.Step(context.Background(), testBatch(3))
			require.NoError(t, err)
		}
		var seeds []any
		for _, c := range disp.calls {
			if c.kernel == backend.KERNEL_RAY_MARCH {
				seeds = append(seeds, c.args[len(c.args)-1])
			}
		}
		assert.Equal(t, []any{uint32(1), uint32(2)}, seeds)
	})
	t.Run("rejects a batch of the wrong size", func(t *testing.T) {
		f, _, disp := newTestField(t)
		_, err := f.Step(context.Background(), testBatch(2))
		assert.ErrorIs(t, err, ErrBatch)
		assert.Empty(t, disp.calls)
	})
	t.Run("stops on a cancelled context before dispatching", func(t *testing.T) {
		f, _, disp := newTestField(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := f.Step(ctx, testBatch(3))
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, disp.calls)
	})
	for _, k := range []string{backend.KERNEL_RAY_MARCH, backend.KERNEL_VOLUME_LOSS, backend.KERNEL_ADAMW_STEP} {
		t.Run("passes on a failed "+k, func(t *testing.T) {
			f, _, disp := newTestField(t)
			disp.failOn = k
			_, err := f.Step(context.Background(), testBatch(3))
			assert.ErrorIs(t, err, errBoom)
		})
	}
	t.Run("passes on a failed loss download", func(t *testing.T) {
		f, dev, _ := newTestField(t)
		delete(dev.mem, f.loss.Uintptr())
		_, err := f.Step(context.Background(), testBatch(3))
		assert.ErrorIs(t, err, errBoom)
	})
}

func TestField_forward(t *testing.T) {
	t.Run("marches, encodes, runs both networks and composites", func(t *testing.T) {
		f, _, disp := newTestField(t)
		require.NoError(t, f.forward(2, 5))
		calls := disp.calls
		march := calls[0]
		assert.Equal(t, backend.KERNEL_RAY_MARCH, march.kernel)
		assert.Equal(t, []backend.DevicePtr{f.rayO, f.rayD, f.occ, f.pos, f.dir, f.delta}, march.bufs)
		assert.Equal(t, []any{int32(2), int32(2), int32(8), int32(2), float32(-1), float32(-1), float32(-1), float32(2), uint32(5)}, march.args)
		assert.Equal(t, []any{int32(4), int32(2), int32(4), int32(4)}, calls[1].args)
		gemms := 0
		for _, c := range calls {
			if c.kernel == backend.KERNEL_GEMM_BF16_NT {
				assert.Equal(t, int32(4), c.args[0], "every layer sees rays*samples rows")
				gemms++
			}
		}
		assert.Equal(t, layerCount, gemms)
		var copies []fakeCall
		for _, c := range calls {
			if c.kernel == backend.KERNEL_COPY_COLS {
				copies = append(copies, c)
			}
		}
		require.Len(t, copies, 2)
		assert.Equal(t, []backend.DevicePtr{f.layers[layerDensityOut].output(), f.colIn}, copies[0].bufs)
		assert.Equal(t, []any{int32(4), int32(GeoFeatures), int32(ColorIn), int32(0)}, copies[0].args)
		assert.Equal(t, []backend.DevicePtr{f.sh, f.colIn}, copies[1].bufs)
		assert.Equal(t, []any{int32(4), int32(SHCoeffs), int32(ColorIn), int32(GeoFeatures)}, copies[1].args)
		render := calls[len(calls)-1]
		assert.Equal(t, backend.KERNEL_VOLUME_RENDER_FWD, render.kernel)
		assert.Equal(t, []backend.DevicePtr{f.layers[layerDensityOut].pre, f.layers[layerColorOut].pre, f.delta, f.bg, f.color, f.acc}, render.bufs)
		assert.Equal(t, []any{int32(2), int32(2), int32(GeoFeatures), int32(ColorOut)}, render.args)
	})
	for _, k := range []string{backend.KERNEL_RAY_MARCH, backend.KERNEL_HASHGRID_FWD, backend.KERNEL_GEMM_BF16_NT, backend.KERNEL_SH_ENCODE,
		backend.KERNEL_COPY_COLS, backend.KERNEL_VOLUME_RENDER_FWD} {
		t.Run("passes on a failed "+k, func(t *testing.T) {
			f, _, disp := newTestField(t)
			disp.failOn = k
			assert.ErrorIs(t, f.forward(3, 1), errBoom)
		})
	}
}

func TestField_backward(t *testing.T) {
	t.Run("renderer gradient into column 0, color input gradient added on top, table gradient last", func(t *testing.T) {
		f, _, disp := newTestField(t)
		require.NoError(t, f.backward())
		calls := disp.calls
		assert.Equal(t, backend.KERNEL_VOLUME_LOSS, calls[0].kernel)
		assert.Equal(t, []any{int32(3), float32(0.1)}, calls[0].args)
		assert.Equal(t, []backend.DevicePtr{f.dGeo}, calls[1].bufs)
		bwd := calls[2]
		assert.Equal(t, backend.KERNEL_VOLUME_RENDER_BWD, bwd.kernel)
		assert.Equal(t, []backend.DevicePtr{f.layers[layerDensityOut].pre, f.layers[layerColorOut].pre, f.delta, f.bg, f.dColor, f.dAcc, f.dGeo, f.dRgb}, bwd.bufs)

		var nn []fakeCall
		for _, c := range calls {
			if c.kernel == backend.KERNEL_GEMM_BF16_NN {
				nn = append(nn, c)
			}
		}
		require.Len(t, nn, layerCount)
		wantDx := []backend.DevicePtr{f.dH3, f.dH2, f.dGeo, f.dH0, f.dFeat}
		for i, c := range nn {
			assert.Equal(t, wantDx[i], c.bufs[2])
		}
		h := int32(testConfig().Hidden)
		assert.Equal(t, []any{int32(6), int32(GeoFeatures), h, h, int32(ColorIn), int32(GeoFeatures), int32(1)}, nn[2].args[:7], "only the geometry columns, accumulated")
		assert.Equal(t, int32(0), nn[0].args[6])

		last := calls[len(calls)-1]
		assert.Equal(t, backend.KERNEL_HASHGRID_BWD, last.kernel)
		assert.Equal(t, []backend.DevicePtr{f.pos, f.dFeat, f.levelRes, f.dTable}, last.bufs)
		assert.Equal(t, []backend.DevicePtr{f.dTable}, calls[len(calls)-2].bufs)
	})
	for _, k := range []string{backend.KERNEL_VOLUME_LOSS, backend.KERNEL_FILL, backend.KERNEL_VOLUME_RENDER_BWD, backend.KERNEL_GEMM_BF16_TN, backend.KERNEL_HASHGRID_BWD} {
		t.Run("passes on a failed "+k, func(t *testing.T) {
			f, _, disp := newTestField(t)
			disp.failOn = k
			assert.ErrorIs(t, f.backward(), errBoom)
		})
	}
}

func TestField_optimize(t *testing.T) {
	t.Run("bias corrections of the step, grid learning rate for the table", func(t *testing.T) {
		f, _, disp := newTestField(t)
		f.step = 2
		require.NoError(t, f.optimize())
		require.Len(t, disp.calls, 2*layerCount+1)
		first := disp.calls[0].args
		assert.Equal(t, float32(0.01), first[1])
		assert.InDelta(t, 1-0.9*0.9, first[6], 1e-7)
		assert.InDelta(t, 1-0.99*0.99, first[7], 1e-7)
		table := disp.calls[len(disp.calls)-1]
		assert.Equal(t, []backend.DevicePtr{f.table, f.dTable, f.mTable, f.vTable}, table.bufs)
		assert.Equal(t, int32(2*16*4), table.args[0])
	})
	t.Run("passes on a failed step", func(t *testing.T) {
		f, _, disp := newTestField(t)
		f.step = 1
		disp.failOn = backend.KERNEL_ADAMW_STEP
		assert.ErrorIs(t, f.optimize(), errBoom)
	})
}
