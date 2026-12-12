package field

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestNew(t *testing.T) {
	t.Run("uploads level resolutions, occupancy and the seeded weights", func(t *testing.T) {
		f, dev, _ := newTestField(t)
		assert.Equal(t, []float32{2, 4}, dev.floats(f.levelRes, 2))
		assert.Equal(t, testConfig().Occupancy, dev.floats(f.occ, 8))
		want := f.initialWeights()
		assert.Equal(t, want.Table, dev.floats(f.table, len(want.Table)))
		assert.Equal(t, want.W[layerColorOut], dev.floats(f.layers[layerColorOut].w, len(want.W[layerColorOut])))
	})
	t.Run("builds the five layers with the fixed widths", func(t *testing.T) {
		f, _, _ := newTestField(t)
		got := [][2]int{}
		for _, l := range f.layers {
			got = append(got, [2]int{l.in, l.out})
		}
		assert.Equal(t, [][2]int{{8, 8}, {8, GeoFeatures}, {ColorIn, 8}, {8, 8}, {8, ColorOut}}, got)
	})
	t.Run("rejects an invalid config before allocating", func(t *testing.T) {
		dev := newFakeDevice()
		c := testConfig()
		c.Hidden = 3
		_, err := New(context.Background(), dev, &fakeDispatcher{}, c)
		assert.ErrorIs(t, err, ErrConfig)
		assert.Zero(t, dev.allocs)
	})
	t.Run("frees what it allocated when an allocation fails", func(t *testing.T) {
		dev := newFakeDevice()
		dev.failAlloc = 10
		_, err := New(context.Background(), dev, &fakeDispatcher{}, testConfig())
		assert.ErrorIs(t, err, errBoom)
		assert.Empty(t, dev.mem)
	})
	t.Run("frees everything when the initial weights fail to set", func(t *testing.T) {
		dev := newFakeDevice()
		_, err := New(context.Background(), dev, &fakeDispatcher{failOn: backend.KERNEL_FILL}, testConfig())
		assert.ErrorIs(t, err, errBoom)
		assert.Empty(t, dev.mem)
	})
	t.Run("stops on a cancelled context", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		dev := newFakeDevice()
		_, err := New(ctx, dev, &fakeDispatcher{}, testConfig())
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, dev.mem)
	})
}

func TestField_Close(t *testing.T) {
	t.Run("frees every buffer", func(t *testing.T) {
		f, dev, _ := newTestField(t)
		require.NotEmpty(t, dev.mem)
		assert.NoError(t, f.Close())
		assert.Empty(t, dev.mem)
	})
	t.Run("a second close frees nothing", func(t *testing.T) {
		f, _, _ := newTestField(t)
		require.NoError(t, f.Close())
		assert.NoError(t, f.Close())
	})
}

func TestField_initialWeights(t *testing.T) {
	t.Run("reproducible from the seed", func(t *testing.T) {
		f, _, _ := newTestField(t)
		assert.Equal(t, f.initialWeights(), f.initialWeights())
	})
	t.Run("small table, zero biases, weights scaled to the fan in", func(t *testing.T) {
		f, _, _ := newTestField(t)
		w := f.initialWeights()
		for _, v := range w.Table {
			assert.LessOrEqual(t, v, float32(1e-4))
			assert.GreaterOrEqual(t, v, float32(-1e-4))
		}
		for i := range w.B {
			assert.Equal(t, make([]float32, f.layers[i].out), w.B[i])
			assert.Len(t, w.W[i], f.layers[i].in*f.layers[i].out)
		}
	})
	t.Run("another seed gives other weights", func(t *testing.T) {
		f, _, _ := newTestField(t)
		a := f.initialWeights()
		f.cfg.Seed++
		assert.NotEqual(t, a.W[0], f.initialWeights().W[0])
	})
}

func TestField_Weights(t *testing.T) {
	t.Run("downloads what was set", func(t *testing.T) {
		f, _, _ := newTestField(t)
		w := f.initialWeights()
		w.B[layerColorOut][2] = 5
		require.NoError(t, f.SetWeights(context.Background(), w))
		got, err := f.Weights(context.Background())
		require.NoError(t, err)
		assert.Equal(t, w, got)
	})
	t.Run("stops on a cancelled context", func(t *testing.T) {
		f, _, _ := newTestField(t)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := f.Weights(ctx)
		assert.ErrorIs(t, err, context.Canceled)
	})
	t.Run("reports a failed download", func(t *testing.T) {
		f, dev, _ := newTestField(t)
		delete(dev.mem, f.table.Uintptr())
		_, err := f.Weights(context.Background())
		assert.ErrorIs(t, err, errBoom)
	})
}

func TestField_SetWeights(t *testing.T) {
	t.Run("uploads the weights and zeroes every Adam moment", func(t *testing.T) {
		f, dev, disp := newTestField(t)
		f.step = 9
		dev.setFloats(f.mTable, []float32{3})
		require.NoError(t, f.SetWeights(context.Background(), f.initialWeights()))
		assert.Zero(t, f.step)
		fills := map[uintptr]bool{}
		for _, c := range disp.calls {
			require.Equal(t, backend.KERNEL_FILL, c.kernel)
			assert.Equal(t, float32(0), c.args[1])
			fills[c.bufs[0].Uintptr()] = true
		}
		assert.Len(t, fills, 2+4*layerCount)
		assert.True(t, fills[f.mTable.Uintptr()])
		assert.True(t, fills[f.layers[layerColorIn].vb.Uintptr()])
	})
	t.Run("rejects a table of the wrong size", func(t *testing.T) {
		f, _, _ := newTestField(t)
		w := f.initialWeights()
		w.Table = w.Table[1:]
		assert.ErrorIs(t, f.SetWeights(context.Background(), w), ErrWeights)
	})
	t.Run("rejects a layer of the wrong size", func(t *testing.T) {
		f, _, _ := newTestField(t)
		w := f.initialWeights()
		w.B[layerDensityOut] = nil
		assert.ErrorIs(t, f.SetWeights(context.Background(), w), ErrWeights)
	})
	t.Run("reports a failed fill", func(t *testing.T) {
		f, _, disp := newTestField(t)
		disp.failOn = backend.KERNEL_FILL
		assert.ErrorIs(t, f.SetWeights(context.Background(), f.initialWeights()), errBoom)
	})
}

func TestField_upload(t *testing.T) {
	t.Run("waits for the device, then copies", func(t *testing.T) {
		f, dev, _ := newTestField(t)
		syncs := dev.syncs
		require.NoError(t, f.upload(f.acc, []float32{1, 2}))
		assert.Equal(t, []float32{1, 2}, dev.floats(f.acc, 2))
		assert.Equal(t, syncs+1, dev.syncs)
	})
	t.Run("nothing to copy", func(t *testing.T) {
		f, _, _ := newTestField(t)
		assert.NoError(t, f.upload(f.acc, nil))
	})
	t.Run("wraps a failed copy", func(t *testing.T) {
		f, _, _ := newTestField(t)
		assert.ErrorIs(t, f.upload(f.acc, make([]float32, 100)), errBoom)
	})
}

func TestField_download(t *testing.T) {
	t.Run("copies from the start of the buffer", func(t *testing.T) {
		f, dev, _ := newTestField(t)
		dev.setFloats(f.acc, []float32{4, 5, 6})
		got := make([]float32, 2)
		require.NoError(t, f.download(got, f.acc))
		assert.Equal(t, []float32{4, 5}, got)
	})
	t.Run("wraps a failed copy", func(t *testing.T) {
		f, _, _ := newTestField(t)
		assert.ErrorIs(t, f.download(make([]float32, 100), f.acc), errBoom)
	})
}

func TestRunner_run(t *testing.T) {
	t.Run("passes buffers, scalars and the block width", func(t *testing.T) {
		disp := &fakeDispatcher{}
		p := fakePtr{1, 4}
		require.NoError(t, runner{disp: disp}.run("k_kernel", [3]uint32{2, 3, 1}, 64, []backend.DevicePtr{p}, int32(5)))
		assert.Equal(t, []fakeCall{{"k_kernel", [3]uint32{2, 3, 1}, [3]uint32{64, 1, 1}, []backend.DevicePtr{p}, []any{int32(5)}}}, disp.calls)
	})
	t.Run("names the kernel in the error", func(t *testing.T) {
		err := runner{disp: &fakeDispatcher{failOn: "k_kernel"}}.run("k_kernel", [3]uint32{1, 1, 1}, 1, nil)
		assert.ErrorIs(t, err, errBoom)
		assert.Contains(t, err.Error(), "k_kernel")
	})
}

func TestRunner_run1(t *testing.T) {
	for _, tc := range []struct {
		name   string
		n      int
		blocks uint32
	}{{"one block for nothing", 0, 1}, {"rounds up", 257, 2}, {"capped for grid-stride loops", 1 << 30, 65535}} {
		t.Run(tc.name, func(t *testing.T) {
			disp := &fakeDispatcher{}
			require.NoError(t, runner{disp: disp}.run1("k_kernel", tc.n, nil))
			assert.Equal(t, [3]uint32{tc.blocks, 1, 1}, disp.calls[0].grid)
			assert.Equal(t, [3]uint32{256, 1, 1}, disp.calls[0].block)
		})
	}
}

func TestRunner_fill(t *testing.T) {
	t.Run("fills n floats with the value", func(t *testing.T) {
		disp := &fakeDispatcher{}
		p := fakePtr{1, 40}
		require.NoError(t, runner{disp: disp}.fill(p, 10, 2.5))
		assert.Equal(t, backend.KERNEL_FILL, disp.calls[0].kernel)
		assert.Equal(t, []any{int32(10), float32(2.5)}, disp.calls[0].args)
	})
}

func TestRunner_gemm(t *testing.T) {
	t.Run("one tile per output block and one grid row per split", func(t *testing.T) {
		disp := &fakeDispatcher{}
		r := runner{disp: disp, tile: 128, threads: 256}
		a, b, c := fakePtr{1, 1}, fakePtr{2, 1}, fakePtr{3, 1}
		require.NoError(t, r.gemm(backend.KERNEL_GEMM_BF16_TN, a, b, c, 200, 130, 9000, 16, 32, 130, true, 3, 4096))
		call := disp.calls[0]
		assert.Equal(t, [3]uint32{4, 3, 1}, call.grid)
		assert.Equal(t, [3]uint32{256, 1, 1}, call.block)
		assert.Equal(t, []backend.DevicePtr{a, b, c}, call.bufs)
		assert.Equal(t, []any{int32(200), int32(130), int32(9000), int32(16), int32(32), int32(130), int32(1),
			uint64(0), uint64(0), uint64(0), int32(1), int32(3), int32(4096), uint64(200 * 130)}, call.args)
	})
	t.Run("reports a failed launch", func(t *testing.T) {
		r := runner{disp: &fakeDispatcher{failOn: backend.KERNEL_GEMM_BF16_NT}, tile: 64, threads: 128}
		err := r.gemm(backend.KERNEL_GEMM_BF16_NT, nil, nil, nil, 1, 1, 1, 8, 8, 1, false, 1, 1)
		assert.True(t, errors.Is(err, errBoom))
	})
}
