//go:build metal || darwin

package metal

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestCurrentICBSink(t *testing.T) {
	t.Run("nil outside a capture", func(t *testing.T) {
		assert.Nil(t, currentICBSink())
	})

	t.Run("returns the sink of the running capture", func(t *testing.T) {
		d := NewDriver()
		var inside *icbSink
		_, err := d.CaptureICB(nil, nil, func() error {
			inside = currentICBSink()
			return assert.AnError
		})
		require.ErrorIs(t, err, assert.AnError)
		assert.NotNil(t, inside)
		assert.Nil(t, currentICBSink())
	})
}

func TestIcbSink_record(t *testing.T) {
	t.Run("stores a private copy of the dispatch", func(t *testing.T) {
		s := &icbSink{}
		buffers := []backend.DevicePtr{fakeDevicePtr{addr: 1}}
		args := []any{int32(5)}
		s.record(9, [3]uint32{2, 1, 1}, [3]uint32{64, 1, 1}, buffers, args, 0)
		buffers[0], args[0] = nil, int32(0)
		require.Len(t, s.cmds, 1)
		assert.Equal(t, uintptr(9), s.cmds[0].pipeline)
		assert.Equal(t, [3]uint32{2, 1, 1}, s.cmds[0].grid)
		assert.Equal(t, [3]uint32{64, 1, 1}, s.cmds[0].tg)
		assert.Equal(t, fakeDevicePtr{addr: 1}, s.cmds[0].buffers[0])
		assert.Equal(t, int32(5), s.cmds[0].args[0])
	})

	t.Run("keeps the threadgroup memory the dispatch asks for", func(t *testing.T) {
		s := &icbSink{}
		s.record(9, [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, nil, nil, 2048)
		require.Len(t, s.cmds, 1)
		assert.Equal(t, 2048, s.cmds[0].tgMem)
	})
}

func TestIcbSink_count(t *testing.T) {
	t.Run("counts the recorded dispatches", func(t *testing.T) {
		s := &icbSink{}
		assert.Equal(t, 0, s.count())
		s.record(1, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil, 0)
		s.record(2, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil, 0)
		assert.Equal(t, 2, s.count())
	})
}

func TestDriver_CapturedDispatches(t *testing.T) {
	t.Run("zero outside a capture", func(t *testing.T) {
		assert.Equal(t, 0, NewDriver().CapturedDispatches())
	})

	t.Run("counts what the running capture has recorded", func(t *testing.T) {
		d := NewDriver()
		var during []int
		_, err := d.CaptureICB(nil, nil, func() error {
			during = append(during, d.CapturedDispatches())
			currentICBSink().record(1, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil, 0)
			during = append(during, d.CapturedDispatches())
			return assert.AnError
		})
		require.ErrorIs(t, err, assert.AnError)
		assert.Equal(t, []int{0, 1}, during)
		assert.Equal(t, 0, d.CapturedDispatches())
	})
}

func TestIcbFn_Handle(t *testing.T) {
	t.Run("returns the pipeline handle", func(t *testing.T) {
		assert.Equal(t, uintptr(42), icbFn{h: 42}.Handle())
	})
}

func TestDriver_CaptureICB(t *testing.T) {
	t.Run("record error is returned and the sink is cleared", func(t *testing.T) {
		g, err := NewDriver().CaptureICB(nil, nil, func() error { return assert.AnError })
		assert.Nil(t, g)
		assert.ErrorIs(t, err, assert.AnError)
		assert.Nil(t, currentICBSink())
	})

	t.Run("a program without dispatches is rejected", func(t *testing.T) {
		g, err := NewDriver().CaptureICB(nil, nil, func() error { return nil })
		assert.Nil(t, g)
		assert.ErrorContains(t, err, "recorded no dispatch")
	})

	t.Run("unsupported scalar type is rejected", func(t *testing.T) {
		g, err := NewDriver().CaptureICB(nil, nil, func() error {
			currentICBSink().record(1, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, []any{"text"}, 0)
			return nil
		})
		assert.Nil(t, g)
		assert.ErrorContains(t, err, "unsupported scalar argument")
	})

	t.Run("captured dispatch replays through Launch", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		g, err := d.CaptureICB(s, []backend.DevicePtr{f.Out}, func() error {
			currentICBSink().record(f.PSO, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{f.Out}, nil, 0)
			return nil
		})
		require.NoError(t, err)
		t.Cleanup(g.Release)
		require.NoError(t, g.Launch(s))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})

	t.Run("a buffer only a recorded command binds is made resident once by the replay", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		g, err := d.CaptureICB(s, nil, func() error {
			for range 2 {
				currentICBSink().record(f.PSO, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{f.Out}, nil, 0)
			}
			return nil
		})
		require.NoError(t, err)
		t.Cleanup(g.Release)
		bound := 0
		for _, r := range g.(*icbGraph).resources {
			if r.(MetalDevicePtr).buffer == f.Out.(MetalDevicePtr).buffer {
				bound++
			}
		}
		assert.Equal(t, 1, bound)
		require.NoError(t, g.Launch(s))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})

	t.Run("every scalar type an eager dispatch takes is captured", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		args := []any{int32(1), uint32(2), float32(3), uint64(4), int64(5), 6, [4]int32{1, 2, 3, 4}, [4]float32{1, 2, 3, 4}}
		g, err := d.CaptureICB(s, []backend.DevicePtr{f.Out}, func() error {
			currentICBSink().record(f.PSO, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{f.Out}, args, 0)
			return nil
		})
		require.NoError(t, err)
		t.Cleanup(g.Release)
		require.NoError(t, g.Launch(s))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})

	t.Run("a dispatch with per-launch threadgroup memory replays with it", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, icbDynamicScratchMSL, "icb_dynamic_scratch")
		out, err := d.Alloc(16)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(out) })
		const lanes = 256
		g, err := d.CaptureICB(s, []backend.DevicePtr{out}, func() error {
			return ml.DispatchCompute(pso, [3]uint32{1, 1, 1}, [3]uint32{lanes, 1, 1}, []backend.DevicePtr{out}, nil, s, lanes*4)
		})
		require.NoError(t, err)
		t.Cleanup(g.Release)
		require.NoError(t, g.Launch(s))
		require.NoError(t, d.CommitDeferred(s))
		require.NoError(t, d.SynchronizeDevice())
		assert.Equal(t, int32(lanes*(lanes-1)/2), readInt32(t, d, out))
	})
}

func TestIcbGraph_Launch(t *testing.T) {
	t.Run("unknown stream errors", func(t *testing.T) {
		isolateStreams(t)
		g := &icbGraph{d: NewDriver(), icb: MetalIndirectCommandBuffer{}, n: 1}
		assert.ErrorContains(t, g.Launch(fakeStream{handle: 0xdead0009}), "invalid stream type")
	})
}

func TestIcbGraph_Release(t *testing.T) {
	t.Run("without resources is a no-op", func(t *testing.T) {
		g := &icbGraph{d: NewDriver()}
		assert.NotPanics(t, g.Release)
	})

	t.Run("frees the constants buffer once", func(t *testing.T) {
		d := newTestDriver(t)
		consts, err := d.Alloc(256)
		require.NoError(t, err)
		g := &icbGraph{d: d, consts: consts}
		g.Release()
		assert.Nil(t, g.consts)
		assert.NotPanics(t, g.Release)
	})
}
