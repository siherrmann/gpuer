package cuda

import (
	"errors"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadCaptureSymbols(t *testing.T) {
	t.Run("without the CUDA library the graph symbols stay unbound", func(t *testing.T) {
		oErr, oCL := capErr, CudaLoaded
		capOnce, capErr = sync.Once{}, nil
		CudaLoaded = false
		t.Cleanup(func() { capOnce, capErr, CudaLoaded = sync.Once{}, oErr, oCL })
		assert.ErrorContains(t, loadCaptureSymbols(), "not loaded")
	})
	t.Run("an earlier failure is remembered", func(t *testing.T) {
		installFakeGraph(t)
		capErr = errors.New("graph API missing")
		assert.ErrorContains(t, loadCaptureSymbols(), "graph API missing")
	})
}

func TestDriver_CaptureStream(t *testing.T) {
	s := CudaStream{handle: 0x3100}
	t.Run("record runs inside the capture window and the graph is instantiated", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		recorded := 0
		cg, err := NewDriver().CaptureStream(s, func() error {
			assert.Equal(t, 1, g.begins)
			assert.Equal(t, 0, g.ends)
			recorded++
			return nil
		})
		require.NoError(t, err)
		require.NotNil(t, cg)
		assert.Equal(t, 1, recorded)
		assert.Equal(t, 1, g.ends)
		assert.Equal(t, 1, g.inst)
		assert.Equal(t, 1, g.graphDestroys)
	})
	t.Run("a failing record ends the capture and instantiates nothing", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		_, err := NewDriver().CaptureStream(s, func() error { return errors.New("boom") })
		assert.ErrorContains(t, err, "boom")
		assert.Equal(t, 1, g.ends)
		assert.Equal(t, 0, g.inst)
		assert.Equal(t, 1, g.graphDestroys)
	})
	t.Run("begin capture failure", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.beginRes = 3
		_, err := NewDriver().CaptureStream(s, func() error { return nil })
		assert.ErrorContains(t, err, "cuStreamBeginCapture failed: code 3")
	})
	t.Run("end capture failure", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.endRes = 4
		_, err := NewDriver().CaptureStream(s, func() error { return nil })
		assert.ErrorContains(t, err, "cuStreamEndCapture failed: code 4")
	})
	t.Run("instantiate failure", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.instRes = 5
		_, err := NewDriver().CaptureStream(s, func() error { return nil })
		assert.ErrorContains(t, err, "cuGraphInstantiateWithFlags failed: code 5")
	})
	t.Run("the null stream cannot be captured", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		_, err := NewDriver().CaptureStream(nil, func() error { return nil })
		assert.Error(t, err)
		_, err = NewDriver().CaptureStream(CudaStream{}, func() error { return nil })
		assert.Error(t, err)
		assert.Equal(t, 0, g.begins)
	})
	t.Run("without a CUDA driver library the capture API reports it", func(t *testing.T) {
		installFakeGraph(t)
		oCL := CudaLoaded
		capOnce, capErr = sync.Once{}, nil
		CudaLoaded = false
		t.Cleanup(func() { CudaLoaded = oCL })
		_, err := NewDriver().CaptureStream(nil, func() error { return nil })
		assert.Error(t, err)
	})
}

func TestDriver_CapturedDispatches(t *testing.T) {
	s := CudaStream{handle: 0x3100}
	t.Run("outside a capture it is 0", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.nodes = 4
		assert.Equal(t, 0, NewDriver().CapturedDispatches())
		assert.Empty(t, g.infoStreams)
	})
	t.Run("during a capture it is the node count of the graph the stream records into", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		d := NewDriver()
		var during []int
		_, err := d.CaptureStream(s, func() error {
			during = append(during, d.CapturedDispatches())
			g.nodes = 3
			during = append(during, d.CapturedDispatches())
			return nil
		})
		require.NoError(t, err)
		assert.Equal(t, []int{0, 3}, during)
		assert.Equal(t, []uintptr{0x3100, 0x3100}, g.infoStreams)
		assert.Equal(t, 0, d.CapturedDispatches(), "the capture has ended")
	})
	t.Run("a failing query counts nothing", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.nodes = 5
		cuGraphGetNodes = func(graph uintptr, nodes *uintptr, n *uintptr) int32 { *n = 5; return 1 }
		d := NewDriver()
		var got int
		_, err := d.CaptureStream(s, func() error { got = d.CapturedDispatches(); return nil })
		require.NoError(t, err)
		assert.Equal(t, 0, got)
	})
}

func TestCapturedGraph_Launch(t *testing.T) {
	t.Run("launches the exec on the stream", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		cg := &capturedGraph{d: NewDriver(), exec: 0x7100}
		require.NoError(t, cg.Launch(CudaStream{handle: 0x3100}))
		assert.Equal(t, 1, g.launches)
		assert.Equal(t, uintptr(0x3100), g.lastLaunchStream)
	})
	t.Run("nil stream launches on the default stream", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		cg := &capturedGraph{d: NewDriver(), exec: 0x7100}
		assert.NoError(t, cg.Launch(nil))
		assert.Equal(t, uintptr(0), g.lastLaunchStream)
	})
	t.Run("failure", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.launchRes = 4
		cg := &capturedGraph{d: NewDriver(), exec: 0x7100}
		assert.ErrorContains(t, cg.Launch(nil), "cuGraphLaunch failed: code 4")
	})
}

func TestCapturedGraph_Release(t *testing.T) {
	t.Run("destroys the exec once", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		cg := &capturedGraph{d: NewDriver(), exec: 0x7100}
		cg.Release()
		cg.Release()
		assert.Equal(t, 1, g.execDestroys)
		assert.Equal(t, uintptr(0), cg.exec)
	})
	t.Run("missing cuGraphExecDestroy only clears the handle", func(t *testing.T) {
		installFakeCuda(t)
		installFakeGraph(t)
		cuGraphExecDestroy = nil
		cg := &capturedGraph{d: NewDriver(), exec: 0x7100}
		assert.NotPanics(t, cg.Release)
		assert.Equal(t, uintptr(0), cg.exec)
	})
}
