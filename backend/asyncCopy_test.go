package backend_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// pinningDriver is a driver that registers host memory for DMA but allocates none
// itself: the AsyncCopier path of AllocHostBuffer.
type pinningDriver struct {
	backend.GPUDriver
	pinned [][]byte
	pinErr error
}

func (d *pinningDriver) PinHost(b []byte) error {
	if d.pinErr != nil {
		return d.pinErr
	}
	d.pinned = append(d.pinned, b)
	return nil
}
func (d *pinningDriver) NewEvent() (uintptr, error)                       { return 1, nil }
func (d *pinningDriver) DestroyEvent(uintptr)                             {}
func (d *pinningDriver) RecordEvent(uintptr, backend.Stream) error        { return nil }
func (d *pinningDriver) StreamWaitEvent(backend.Stream, uintptr) error    { return nil }
func (d *pinningDriver) EventSynchronize(uintptr) error                   { return nil }
func (d *pinningDriver) SynchronizeStream(backend.Stream) error           { return nil }
func (d *pinningDriver) EventElapsedMs(uintptr, uintptr) (float32, error) { return 0, nil }

// allocatingDriver owns its pinned memory, as a HIP driver does.
type allocatingDriver struct {
	backend.GPUDriver
	freed   int
	allocEr error
}

func (d *allocatingDriver) AllocPinned(size int64) ([]byte, backend.DevicePtr, error) {
	if d.allocEr != nil {
		return nil, nil, d.allocEr
	}
	return make([]byte, size), nil, nil
}
func (d *allocatingDriver) FreePinned([]byte) error { d.freed++; return nil }
func (d *allocatingDriver) PinnedBytes() int64      { return 0 }

func TestAllocHostBuffer(t *testing.T) {
	plain := cpu.NewDriver()
	require.NoError(t, plain.Init())
	t.Cleanup(func() { _ = plain.Close() })

	t.Run("a driver that allocates pinned memory hands out its own", func(t *testing.T) {
		d := &allocatingDriver{GPUDriver: plain}
		buf, free, pinned := backend.AllocHostBuffer(d, 1024)
		require.Len(t, buf, 1024)
		assert.True(t, pinned)
		free()
		assert.Equal(t, 1, d.freed, "free returns the range to the runtime")
	})

	t.Run("a refused pinned allocation falls back to a Go slice", func(t *testing.T) {
		d := &allocatingDriver{GPUDriver: plain, allocEr: assert.AnError}
		buf, free, pinned := backend.AllocHostBuffer(d, 512)
		require.Len(t, buf, 512)
		assert.False(t, pinned, "this driver is not an AsyncCopier either")
		free()
		assert.Zero(t, d.freed)
	})

	t.Run("a copier registers the Go slice it was given", func(t *testing.T) {
		d := &pinningDriver{GPUDriver: plain}
		buf, free, pinned := backend.AllocHostBuffer(d, 256)
		require.Len(t, buf, 256)
		assert.True(t, pinned)
		require.Len(t, d.pinned, 1)
		assert.Equal(t, 256, len(d.pinned[0]))
		assert.NotPanics(t, free, "the registration lasts until the driver closes")
	})

	t.Run("a registration the driver refuses leaves the buffer pageable", func(t *testing.T) {
		d := &pinningDriver{GPUDriver: plain, pinErr: assert.AnError}
		buf, _, pinned := backend.AllocHostBuffer(d, 128)
		require.Len(t, buf, 128)
		assert.False(t, pinned)
	})

	t.Run("a driver with neither capability gets plain memory", func(t *testing.T) {
		// The CPU driver is an AsyncCopier (its PinHost is a no-op), so a
		// driver without either capability has to be stood in for.
		buf, free, pinned := backend.AllocHostBuffer(mocks.NewMockGPUDriver(t), 64)
		require.Len(t, buf, 64)
		assert.False(t, pinned)
		assert.NotPanics(t, free)
	})

	t.Run("a buffer of nothing is nothing", func(t *testing.T) {
		buf, free, _ := backend.AllocHostBuffer(mocks.NewMockGPUDriver(t), 0)
		assert.Empty(t, buf)
		assert.NotPanics(t, free)
	})

	t.Run("the unified-memory driver pins without allocating", func(t *testing.T) {
		buf, _, pinned := backend.AllocHostBuffer(plain, 64)
		require.Len(t, buf, 64)
		assert.True(t, pinned, "a no-op PinHost still reports the buffer as usable for DMA")
	})
}
