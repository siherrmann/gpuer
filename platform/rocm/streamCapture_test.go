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

func TestDriver_CapturedDispatches(t *testing.T) {
	s := RocmStream{handle: 7}
	t.Run("outside a capture it is 0", func(t *testing.T) {
		var calls []string
		fakeGraphAPI(t, &calls)
		assert.Equal(t, 0, NewDriver().CapturedDispatches())
	})
	t.Run("during a capture it is the node count of the graph the stream records into", func(t *testing.T) {
		var calls []string
		fakeGraphAPI(t, &calls)
		nodes := uintptr(0)
		var asked []uintptr
		HipStreamGetCaptureInfo = func(st uintptr, status *int32, id *uint64, g *uintptr, deps *uintptr, n *uintptr) int {
			asked = append(asked, st)
			*g = 0x11
			return 0
		}
		HipGraphGetNodes = func(g uintptr, ns *uintptr, n *uintptr) int { *n = nodes; return 0 }
		d := NewDriver()
		var during []int
		_, err := d.CaptureStream(s, func() error {
			during = append(during, d.CapturedDispatches())
			nodes = 3
			during = append(during, d.CapturedDispatches())
			return nil
		})
		require.NoError(t, err)
		assert.Equal(t, []int{0, 3}, during)
		assert.Equal(t, []uintptr{7, 7}, asked)
		assert.Equal(t, 0, d.CapturedDispatches(), "the capture has ended")
	})
	t.Run("a failing query counts nothing", func(t *testing.T) {
		var calls []string
		fakeGraphAPI(t, &calls)
		HipGraphGetNodes = func(g uintptr, ns *uintptr, n *uintptr) int { *n = 5; return 1 }
		d := NewDriver()
		var got int
		_, err := d.CaptureStream(s, func() error { got = d.CapturedDispatches(); return nil })
		require.NoError(t, err)
		assert.Equal(t, 0, got)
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
