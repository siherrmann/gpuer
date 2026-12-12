package engine

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
)

// asyncDriver adds the optional AsyncCopier capability to a mock GPUDriver.
type asyncDriver struct {
	*mocks.MockGPUDriver
	pinErr error
	pins   int
}

func (d *asyncDriver) PinHost(buf []byte) error {
	d.pins++
	return d.pinErr
}

func (d *asyncDriver) MemcpyH2DAsync(dst backend.DevicePtr, src []byte, stream backend.Stream) error {
	return d.MockGPUDriver.MemcpyH2DAsync(dst, src, stream)
}

func (d *asyncDriver) NewEvent() (uintptr, error)                          { return 0, nil }
func (d *asyncDriver) DestroyEvent(uintptr)                                {}
func (d *asyncDriver) RecordEvent(uintptr, backend.Stream) error           { return nil }
func (d *asyncDriver) StreamWaitEvent(backend.Stream, uintptr) error       { return nil }
func (d *asyncDriver) EventSynchronize(uintptr) error                      { return nil }
func (d *asyncDriver) SynchronizeStream(backend.Stream) error              { return nil }
func (d *asyncDriver) EventElapsedMs(start, stop uintptr) (float32, error) { return 0, nil }

func TestVMRunner_uploadState(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	buf := alloc()
	state := []byte{1, 2, 3, 4}

	t.Run("uploads the first time and elides an identical repeat", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyH2D(isPtr(buf), state).Return(nil).Once()
		r := &VMRunner{driver: drv}
		require.NoError(t, r.uploadState(ctx, buf, state))
		require.NoError(t, r.uploadState(ctx, buf, state))
		assert.Equal(t, state, r.lastState)
	})
	t.Run("uploads again when the state changes", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(nil).Twice()
		r := &VMRunner{driver: drv}
		require.NoError(t, r.uploadState(ctx, buf, state))
		require.NoError(t, r.uploadState(ctx, buf, []byte{9, 9, 9, 9}))
		assert.Equal(t, []byte{9, 9, 9, 9}, r.lastState)
	})
	t.Run("a failed upload is not remembered, so it is retried", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(assert.AnError).Once()
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(nil).Once()
		r := &VMRunner{driver: drv}
		assert.ErrorIs(t, r.uploadState(ctx, buf, state), assert.AnError)
		assert.Empty(t, r.lastState)
		assert.NoError(t, r.uploadState(ctx, buf, state))
		assert.Equal(t, state, r.lastState)
	})
}

func TestVMRunner_uploadStateBytes(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	buf := alloc()
	state := []byte{1, 2, 3, 4, 5, 6, 7, 8}

	t.Run("driver without AsyncCopier uses a synchronous copy", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().MemcpyH2D(isPtr(buf), state).Return(nil).Once()
		r := &VMRunner{driver: drv}
		assert.NoError(t, r.uploadStateBytes(ctx, buf, state))
		assert.Nil(t, r.stateRing)
	})
	t.Run("no stream uses a synchronous copy", func(t *testing.T) {
		drv := &asyncDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(nil).Once()
		r := &VMRunner{driver: drv}
		assert.NoError(t, r.uploadStateBytes(backend.DriverContext{Driver: ctx.Driver}, buf, state))
		assert.Nil(t, r.stateRing)
	})
	t.Run("a stream goes through the pinned ring and an async copy", func(t *testing.T) {
		drv := &asyncDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
		drv.EXPECT().MemcpyH2DAsync(mock.Anything, mock.Anything, mock.Anything).Return(nil).Twice()
		r := &VMRunner{driver: drv}
		sctx := backend.DriverContext{Driver: ctx.Driver, Stream: mocks.NewMockStream(t)}
		require.NoError(t, r.uploadStateBytes(sctx, buf, state))
		require.NotNil(t, r.stateRing)
		assert.Equal(t, 64, r.stateRing.slotSize)
		assert.Equal(t, 1, r.stateRing.next)
		require.NoError(t, r.uploadStateBytes(sctx, buf, state))
		assert.Equal(t, 2, r.stateRing.next)
		assert.Equal(t, 1, drv.pins)
	})
	t.Run("pin failure falls back to a synchronous copy", func(t *testing.T) {
		drv := &asyncDriver{MockGPUDriver: mocks.NewMockGPUDriver(t), pinErr: assert.AnError}
		drv.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(nil).Once()
		r := &VMRunner{driver: drv}
		sctx := backend.DriverContext{Driver: ctx.Driver, Stream: mocks.NewMockStream(t)}
		assert.NoError(t, r.uploadStateBytes(sctx, buf, state))
		assert.Nil(t, r.stateRing)
	})
	t.Run("async copy error is returned", func(t *testing.T) {
		drv := &asyncDriver{MockGPUDriver: mocks.NewMockGPUDriver(t)}
		drv.EXPECT().MemcpyH2DAsync(mock.Anything, mock.Anything, mock.Anything).Return(assert.AnError).Once()
		r := &VMRunner{driver: drv}
		sctx := backend.DriverContext{Driver: ctx.Driver, Stream: mocks.NewMockStream(t)}
		assert.ErrorIs(t, r.uploadStateBytes(sctx, buf, state), assert.AnError)
	})
}
