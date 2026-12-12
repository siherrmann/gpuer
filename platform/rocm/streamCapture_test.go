package rocm

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDriver_CaptureStream(t *testing.T) {
	d := NewDriver()
	s := RocmStream{handle: 7}
	t.Run("record runs inside the capture window, the graph replays and releases", func(t *testing.T) {
		var calls []string
		fakeGraphAPI(t, &calls)
		g, err := d.CaptureStream(s, func() error { calls = append(calls, "record"); return nil })
		require.NoError(t, err)
		require.NoError(t, g.Launch(s))
		g.Release()
		g.Release() // idempotent
		assert.Equal(t, []string{"begin", "record", "end", "instantiate", "destroy", "launch", "execdestroy"}, calls)
	})
	t.Run("a failing record ends the capture and instantiates nothing", func(t *testing.T) {
		var calls []string
		fakeGraphAPI(t, &calls)
		_, err := d.CaptureStream(s, func() error { return errors.New("boom") })
		assert.ErrorContains(t, err, "boom")
		assert.Equal(t, []string{"begin", "end", "destroy"}, calls)
	})
	t.Run("the null stream cannot be captured", func(t *testing.T) {
		var calls []string
		fakeGraphAPI(t, &calls)
		_, err := d.CaptureStream(RocmStream{}, func() error { return nil })
		assert.Error(t, err)
		assert.Empty(t, calls)
	})
	t.Run("missing graph symbols are ErrBatchUnsupported", func(t *testing.T) {
		var calls []string
		fakeGraphAPI(t, &calls)
		HipGraphLaunch = nil
		_, err := d.CaptureStream(s, func() error { return nil })
		assert.ErrorContains(t, err, "unavailable")
	})
}

func TestCapturedGraph_Launch(t *testing.T) {
	t.Run("launches the instantiated exec on the stream", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		g := &capturedGraph{d: NewDriver(), exec: 0xB0}
		require.NoError(t, g.Launch(RocmStream{handle: 3}))
		assert.Equal(t, []uintptr{0xB0}, f.launched)
	})
	t.Run("nil stream launches on the default stream", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		g := &capturedGraph{d: NewDriver(), exec: 0xB0}
		assert.NoError(t, g.Launch(nil))
		assert.Equal(t, 1, f.count("HipGraphLaunch"))
	})
	t.Run("failure", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipGraphLaunch"] = 4
		g := &capturedGraph{d: NewDriver(), exec: 0xB0}
		assert.ErrorContains(t, g.Launch(nil), "hipGraphLaunch failed: code 4")
	})
}

func TestCapturedGraph_Release(t *testing.T) {
	t.Run("destroys the exec once", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		g := &capturedGraph{d: NewDriver(), exec: 0xB0}
		g.Release()
		g.Release()
		assert.Equal(t, []uintptr{0xB0}, f.execs)
		assert.Equal(t, uintptr(0), g.exec)
	})
	t.Run("missing HipGraphExecDestroy only clears the handle", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		HipGraphExecDestroy = nil
		g := &capturedGraph{d: NewDriver(), exec: 0xB0}
		assert.NotPanics(t, g.Release)
		assert.Equal(t, uintptr(0), g.exec)
	})
}
