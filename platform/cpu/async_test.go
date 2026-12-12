package cpu

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestDriver_PinHost(t *testing.T) {
	var ac backend.AsyncCopier = NewDriver()
	t.Run("is a no-op", func(t *testing.T) {
		assert.NoError(t, ac.PinHost(make([]byte, 16)))
	})
	t.Run("nil slice", func(t *testing.T) {
		assert.NoError(t, ac.PinHost(nil))
	})
}

func TestDriver_NewEvent(t *testing.T) {
	d := NewDriver()
	t.Run("returns distinct handles", func(t *testing.T) {
		a, err := d.NewEvent()
		require.NoError(t, err)
		b, err := d.NewEvent()
		require.NoError(t, err)
		assert.NotEqual(t, a, b)
		defer d.DestroyEvent(a)
		defer d.DestroyEvent(b)
	})
	t.Run("new event is not yet recorded", func(t *testing.T) {
		a, _ := d.NewEvent()
		b, _ := d.NewEvent()
		defer d.DestroyEvent(a)
		defer d.DestroyEvent(b)
		_, err := d.EventElapsedMs(a, b)
		assert.Error(t, err, "events not recorded yet")
	})
}

func TestDriver_DestroyEvent(t *testing.T) {
	d := NewDriver()
	t.Run("destroyed event is unknown", func(t *testing.T) {
		a, _ := d.NewEvent()
		d.DestroyEvent(a)
		assert.Error(t, d.EventSynchronize(a), "destroyed event")
	})
	t.Run("unknown event is ignored", func(t *testing.T) {
		assert.NotPanics(t, func() { d.DestroyEvent(^uintptr(0)) })
	})
}

func TestDriver_RecordEvent(t *testing.T) {
	d := NewDriver()
	s, _ := d.CreateStream()
	t.Run("known event", func(t *testing.T) {
		a, _ := d.NewEvent()
		defer d.DestroyEvent(a)
		assert.NoError(t, d.RecordEvent(a, s))
	})
	t.Run("unknown event", func(t *testing.T) {
		assert.Error(t, d.RecordEvent(^uintptr(0), s))
	})
}

func TestDriver_StreamWaitEvent(t *testing.T) {
	d := NewDriver()
	s, _ := d.CreateStream()
	t.Run("known event returns at once", func(t *testing.T) {
		a, _ := d.NewEvent()
		defer d.DestroyEvent(a)
		require.NoError(t, d.RecordEvent(a, s))
		assert.NoError(t, d.StreamWaitEvent(s, a))
	})
	t.Run("unknown event", func(t *testing.T) {
		assert.Error(t, d.StreamWaitEvent(s, ^uintptr(0)))
	})
}

func TestDriver_EventSynchronize(t *testing.T) {
	d := NewDriver()
	s, _ := d.CreateStream()
	t.Run("recorded event", func(t *testing.T) {
		a, _ := d.NewEvent()
		defer d.DestroyEvent(a)
		require.NoError(t, d.RecordEvent(a, s))
		assert.NoError(t, d.EventSynchronize(a))
	})
	t.Run("unknown event", func(t *testing.T) {
		assert.Error(t, d.EventSynchronize(^uintptr(0)))
	})
}

func TestDriver_SynchronizeStream(t *testing.T) {
	t.Run("created stream synchronizes", func(t *testing.T) {
		d := NewDriver()
		s, _ := d.CreateStream()
		assert.NoError(t, d.SynchronizeStream(s))
	})
}

func TestDriver_checkEvent(t *testing.T) {
	d := NewDriver()
	t.Run("known event", func(t *testing.T) {
		a, _ := d.NewEvent()
		defer d.DestroyEvent(a)
		assert.NoError(t, d.checkEvent(a))
	})
	t.Run("unknown event", func(t *testing.T) {
		assert.Error(t, d.checkEvent(^uintptr(0)))
	})
}

func TestDriver_EventElapsedMs(t *testing.T) {
	d := NewDriver()
	s, _ := d.CreateStream()
	t.Run("two recorded events", func(t *testing.T) {
		a, _ := d.NewEvent()
		b, _ := d.NewEvent()
		defer d.DestroyEvent(a)
		defer d.DestroyEvent(b)
		require.NoError(t, d.RecordEvent(a, s))
		require.NoError(t, d.RecordEvent(b, s))
		ms, err := d.EventElapsedMs(a, b)
		require.NoError(t, err)
		assert.GreaterOrEqual(t, ms, float32(0))
	})
	t.Run("unrecorded events", func(t *testing.T) {
		a, _ := d.NewEvent()
		b, _ := d.NewEvent()
		defer d.DestroyEvent(a)
		defer d.DestroyEvent(b)
		_, err := d.EventElapsedMs(a, b)
		assert.Error(t, err)
	})
	t.Run("unknown events", func(t *testing.T) {
		_, err := d.EventElapsedMs(^uintptr(0), ^uintptr(0)-1)
		assert.Error(t, err)
	})
}

func TestDriver_CaptureStream(t *testing.T) {
	d := NewDriver()
	s, _ := d.CreateStream()
	t.Run("nothing runs while capturing", func(t *testing.T) {
		n := 0
		g, err := d.CaptureStream(s, func() error { n++; return nil })
		require.NoError(t, err)
		require.NotNil(t, g)
		assert.Equal(t, 0, n)
	})
	t.Run("nil record function", func(t *testing.T) {
		g, err := d.CaptureStream(s, nil)
		assert.Error(t, err)
		assert.Nil(t, g)
	})
}

func TestCapturedGraph_Launch(t *testing.T) {
	d := NewDriver()
	s, _ := d.CreateStream()
	t.Run("replays the recording each launch", func(t *testing.T) {
		n := 0
		g, err := d.CaptureStream(s, func() error { n++; return nil })
		require.NoError(t, err)
		require.NoError(t, g.Launch(s))
		require.NoError(t, g.Launch(s))
		assert.Equal(t, 2, n)
	})
	t.Run("propagates the record error", func(t *testing.T) {
		g, err := d.CaptureStream(s, func() error { return assert.AnError })
		require.NoError(t, err)
		assert.ErrorIs(t, g.Launch(s), assert.AnError)
	})
	t.Run("released graph", func(t *testing.T) {
		g, _ := d.CaptureStream(s, func() error { return nil })
		g.Release()
		assert.Error(t, g.Launch(s))
	})
}

func TestCapturedGraph_Release(t *testing.T) {
	d := NewDriver()
	s, _ := d.CreateStream()
	t.Run("clears the recording", func(t *testing.T) {
		g, _ := d.CaptureStream(s, func() error { return nil })
		g.Release()
		assert.Nil(t, g.(*capturedGraph).record)
	})
	t.Run("double release", func(t *testing.T) {
		g, _ := d.CaptureStream(s, func() error { return nil })
		g.Release()
		assert.NotPanics(t, g.Release)
	})
}

func TestDriver_MapHost(t *testing.T) {
	t.Run("writes through the pointer land in the host range", func(t *testing.T) {
		host := make([]byte, 64)
		ptr, err := NewDriver().MapHost(host)
		require.NoError(t, err)
		assert.Equal(t, int64(64), ptr.Size())
		ptr.(*DevicePtr).Bytes()[5] = 0x7F
		assert.Equal(t, byte(0x7F), host[5])
	})
	t.Run("an empty range is an error", func(t *testing.T) {
		_, err := NewDriver().MapHost(nil)
		assert.ErrorContains(t, err, "empty host range")
	})
}

func TestDriver_UnmapHost(t *testing.T) {
	t.Run("leaves the host range intact", func(t *testing.T) {
		d := NewDriver()
		host := []byte{1, 2, 3}
		ptr, err := d.MapHost(host)
		require.NoError(t, err)
		assert.NoError(t, d.UnmapHost(ptr))
		assert.Equal(t, []byte{1, 2, 3}, host)
	})
}
