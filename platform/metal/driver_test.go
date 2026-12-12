//go:build metal || darwin

package metal

import (
	"bytes"
	"runtime"
	"syscall"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// execAndRead commits the stream, waits for the GPU and reads the first int32 of the fixture output.
func execAndRead(t *testing.T, d *Driver, s backend.Stream, f icbFixture) int32 {
	t.Helper()
	require.NoError(t, d.CommitDeferred(s))
	require.NoError(t, d.SynchronizeDevice())
	return readInt32(t, d, f.Out)
}

// queueCopy records an asynchronous 16-byte device copy on the stream and returns the destination buffer.
func queueCopy(t *testing.T, d *Driver, s backend.Stream) backend.DevicePtr {
	t.Helper()
	src, err := d.Alloc(16)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(src) })
	dst, err := d.Alloc(16)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(dst) })
	require.NoError(t, d.MemcpyD2DAsync(dst, 0, src, 0, 16, s))
	return dst
}

func TestMetalDevicePtr_Uintptr(t *testing.T) {
	t.Run("returns the buffer handle", func(t *testing.T) {
		assert.Equal(t, uintptr(7), MetalDevicePtr{buffer: 7}.Uintptr())
		assert.Zero(t, MetalDevicePtr{}.Uintptr())
	})

	t.Run("real allocation has a handle", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(1024)
		require.NoError(t, err)
		defer d.Free(ptr)
		assert.NotZero(t, ptr.Uintptr())
	})
}

func TestMetalDevicePtr_Size(t *testing.T) {
	t.Run("returns the stored size", func(t *testing.T) {
		assert.Equal(t, int64(99), MetalDevicePtr{size: 99}.Size())
	})

	t.Run("real allocation reports the requested size", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(1024)
		require.NoError(t, err)
		defer d.Free(ptr)
		assert.Equal(t, int64(1024), ptr.Size())
	})
}

func TestMetalDevicePtr_Offset(t *testing.T) {
	t.Run("offsets accumulate and keep the buffer", func(t *testing.T) {
		b := make([]byte, 8)
		base := MetalDevicePtr{buffer: 9, offset: 10, size: 100, cpuAddr: unsafe.Pointer(&b[0])}
		sub, ok := base.Offset(5, 20).(MetalDevicePtr)
		require.True(t, ok)
		assert.Equal(t, uintptr(9), sub.buffer)
		assert.Equal(t, int64(15), sub.offset)
		assert.Equal(t, int64(20), sub.size)
		assert.Equal(t, base.cpuAddr, sub.cpuAddr)
	})

	t.Run("sub pointer of a real allocation", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(1024)
		require.NoError(t, err)
		defer d.Free(ptr)

		subPtr := ptr.Offset(64, 256)
		require.NotNil(t, subPtr)
		assert.Equal(t, int64(256), subPtr.Size())
		assert.Equal(t, ptr.Uintptr(), subPtr.Uintptr())
		assert.Equal(t, ptr.RawPointer()+64, subPtr.RawPointer())
	})
}

func TestMetalDevicePtr_OffsetBytes(t *testing.T) {
	t.Run("reports the byte offset", func(t *testing.T) {
		assert.Equal(t, int64(0), MetalDevicePtr{}.OffsetBytes())
		assert.Equal(t, int64(12), MetalDevicePtr{offset: 12}.OffsetBytes())
	})

	t.Run("offset of a derived pointer", func(t *testing.T) {
		p := MetalDevicePtr{buffer: 1, size: 128}
		sub, ok := p.Offset(32, 64).(MetalDevicePtr)
		require.True(t, ok)
		assert.Equal(t, int64(32), sub.OffsetBytes())
		sub2, ok := sub.Offset(8, 16).(MetalDevicePtr)
		require.True(t, ok)
		assert.Equal(t, int64(40), sub2.OffsetBytes())
	})
}

func TestMetalDevicePtr_RawPointer(t *testing.T) {
	t.Run("zero buffer has no raw pointer", func(t *testing.T) {
		assert.Zero(t, MetalDevicePtr{}.RawPointer())
		assert.Zero(t, MetalDevicePtr{offset: 8}.RawPointer())
	})

	t.Run("real allocation exposes its contents address", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(ptr)

		mp, ok := ptr.(MetalDevicePtr)
		require.True(t, ok)
		assert.NotZero(t, mp.RawPointer())
		assert.NotZero(t, ptr.RawPointer())
		assert.Equal(t, mp.RawPointer()+32, ptr.Offset(32, 32).RawPointer())
	})
}

func TestMetalDevicePtr_GPUAddress(t *testing.T) {
	t.Run("zero buffer has no GPU address", func(t *testing.T) {
		assert.Zero(t, MetalDevicePtr{}.GPUAddress())
	})

	t.Run("real allocation has an address that follows the offset", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(ptr)

		mp, ok := ptr.(MetalDevicePtr)
		require.True(t, ok)
		base := mp.GPUAddress()
		assert.NotZero(t, base)
		sub, ok := ptr.Offset(32, 32).(MetalDevicePtr)
		require.True(t, ok)
		assert.Equal(t, base+32, sub.GPUAddress())
	})
}

func TestMetalStream_Handle(t *testing.T) {
	t.Run("returns the command queue", func(t *testing.T) {
		assert.Equal(t, uintptr(5), (&MetalStream{queue: 5}).Handle())
	})
}

func TestMetalStream_MarkDefault(t *testing.T) {
	t.Run("sets the default flag", func(t *testing.T) {
		s := &MetalStream{}
		assert.False(t, s.isDefault)
		s.MarkDefault()
		assert.True(t, s.isDefault)
	})
}

func TestMetalStream_AcquireMPSCommandBuffer(t *testing.T) {
	t.Run("creates one command buffer and reuses it", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)

		buf, err := ms.AcquireMPSCommandBuffer()
		require.NoError(t, err)
		require.NotZero(t, buf)
		again, err := ms.AcquireMPSCommandBuffer()
		require.NoError(t, err)
		assert.Equal(t, buf, again)

		ms.ReleaseMPSCommandBuffer(buf)
		send0(buf, selCommit)
		require.NoError(t, d.SynchronizeDevice())
	})

	t.Run("ends an open encoder first", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)
		ms.mu.Lock()
		ms.activeCmdBuf = newRetainedCommandBuffer(ms.queue)
		ms.activeEncoder = newICBEncoder(ms.activeCmdBuf)
		require.NotZero(t, ms.activeEncoder)
		ms.mu.Unlock()

		buf, err := ms.AcquireMPSCommandBuffer()
		require.NoError(t, err)
		assert.NotZero(t, buf)
		ms.mu.Lock()
		assert.Zero(t, ms.activeEncoder)
		ms.mu.Unlock()
		require.NoError(t, d.CommitDeferred(s))
		require.NoError(t, d.SynchronizeDevice())
	})
}

func TestMetalStream_ReleaseMPSCommandBuffer(t *testing.T) {
	t.Run("foreign buffer only resets the active state", func(t *testing.T) {
		ms := &MetalStream{activeCmdBuf: 5, activeEncoder: 6}
		ms.ReleaseMPSCommandBuffer(9)
		assert.Zero(t, ms.activeCmdBuf)
		assert.Zero(t, ms.activeEncoder)
		assert.Empty(t, ms.pending)
	})

	t.Run("active buffer is tracked as committed", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)

		buf, err := ms.AcquireMPSCommandBuffer()
		require.NoError(t, err)
		send0(buf, selCommit)
		ms.ReleaseMPSCommandBuffer(buf)

		ms.mu.Lock()
		assert.Equal(t, []pendingCmdBuf{{buf: buf}}, ms.pending)
		assert.Equal(t, uint64(1), ms.submitted)
		assert.Zero(t, ms.activeCmdBuf)
		ms.mu.Unlock()
		assert.NoError(t, ms.waitPending())
	})
}

func TestMetalStream_SetManagedDispatch(t *testing.T) {
	t.Run("nil receiver is safe", func(t *testing.T) {
		var s *MetalStream
		assert.NotPanics(t, func() { s.SetManagedDispatch(true) })
	})

	t.Run("toggles concurrent encoding and managed barriers together", func(t *testing.T) {
		s := &MetalStream{}
		s.SetManagedDispatch(true)
		assert.True(t, s.encoderConcurrent)
		assert.True(t, s.managedBarriers)
		s.SetManagedDispatch(true)
		assert.True(t, s.encoderConcurrent)
		s.SetManagedDispatch(false)
		assert.False(t, s.encoderConcurrent)
		assert.False(t, s.managedBarriers)
	})

	t.Run("ends the open encoder when the mode changes", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)
		ms.mu.Lock()
		ms.activeCmdBuf = newRetainedCommandBuffer(ms.queue)
		ms.activeEncoder = newICBEncoder(ms.activeCmdBuf)
		ms.mu.Unlock()

		ms.SetManagedDispatch(true)
		ms.mu.Lock()
		assert.Zero(t, ms.activeEncoder)
		ms.mu.Unlock()
		ms.SetManagedDispatch(false)
		require.NoError(t, d.CommitDeferred(s))
		require.NoError(t, d.SynchronizeDevice())
	})
}

func TestMetalModule_Handle(t *testing.T) {
	t.Run("returns the module handle", func(t *testing.T) {
		assert.Equal(t, uintptr(0x9000), MetalModule{handle: 0x9000}.Handle())
		assert.Zero(t, MetalModule{}.Handle())
	})
}

func TestNewMetalModule(t *testing.T) {
	t.Run("keeps handle and engine", func(t *testing.T) {
		eng := fakeKernels{handle: 3}
		m := NewMetalModule(0x42, eng)
		assert.Equal(t, uintptr(0x42), m.Handle())
		assert.Equal(t, eng, m.engine)
	})

	t.Run("nil engine is allowed", func(t *testing.T) {
		m := NewMetalModule(1, nil)
		assert.Nil(t, m.engine)
	})
}

func TestMetalFunction_Handle(t *testing.T) {
	t.Run("returns the function handle", func(t *testing.T) {
		assert.Equal(t, uintptr(0x9500), MetalFunction{handle: 0x9500}.Handle())
	})
}

func TestMetalFunction_MaxThreads(t *testing.T) {
	t.Run("returns the stored limit", func(t *testing.T) {
		assert.Equal(t, 64, MetalFunction{maxThreads: 64}.MaxThreads())
	})

	t.Run("stub module reports its limit", func(t *testing.T) {
		d := NewDriver()
		mod, err := d.LoadModule([]byte("dummy"))
		require.NoError(t, err)
		fnAny, err := d.GetFunction(mod, "dummyKernel")
		require.NoError(t, err)
		fn, ok := fnAny.(MetalFunction)
		require.True(t, ok)
		assert.GreaterOrEqual(t, fn.MaxThreads(), 0)
	})

	t.Run("reflects the compiled pipeline real limit", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		fnAny, err := d.GetFunction(NewMetalModule(1, fakeKernels{handle: f.PSO}), "icb_write_seven")
		require.NoError(t, err)
		fn, ok := fnAny.(MetalFunction)
		require.True(t, ok)
		assert.Greater(t, fn.MaxThreads(), 0)
		assert.LessOrEqual(t, fn.MaxThreads(), 1024)
	})
}

func TestNewDriver(t *testing.T) {
	t.Run("starts uninitialised in background QoS", func(t *testing.T) {
		d := NewDriver()
		require.NotNil(t, d)
		assert.Equal(t, backend.QO_S_BACKGROUND, d.qos)
		assert.Zero(t, d.device)
		assert.Zero(t, d.defaultQueue)
		assert.Nil(t, d.engine)
	})
}

func TestDriver_Name(t *testing.T) {
	t.Run("is metal", func(t *testing.T) {
		assert.Equal(t, "metal", NewDriver().Name())
	})
}

func TestDriver_DeviceHandle(t *testing.T) {
	t.Run("zero before Init", func(t *testing.T) {
		assert.Zero(t, NewDriver().DeviceHandle())
	})

	t.Run("non-zero after Init", func(t *testing.T) {
		d := newTestDriver(t)
		assert.NotZero(t, d.DeviceHandle())
	})
}

func TestDriver_SetEngine(t *testing.T) {
	t.Run("engine is stored and can be cleared", func(t *testing.T) {
		d := NewDriver()
		eng := fakeKernels{handle: 1}
		d.SetEngine(eng)
		assert.Equal(t, eng, d.engine)
		d.SetEngine(nil)
		assert.Nil(t, d.engine)
	})
}

func TestDriver_SetQoS(t *testing.T) {
	t.Run("stores the tier and remembers it globally", func(t *testing.T) {
		prev := backend.GPUQoS(configuredQoS.Load())
		t.Cleanup(func() { applyQoS(prev) })
		d := NewDriver()
		d.SetQoS(backend.QO_S_HIGH)
		assert.Equal(t, backend.QO_S_HIGH, d.qos)
		assert.Equal(t, int32(backend.QO_S_HIGH), configuredQoS.Load())
	})

	t.Run("set QoS and create streams", func(t *testing.T) {
		d := newTestDriver(t)
		prev := backend.GPUQoS(configuredQoS.Load())
		t.Cleanup(func() { applyQoS(prev) })

		d.SetQoS(backend.QO_S_BACKGROUND)
		sBg, err := d.CreateStream()
		require.NoError(t, err)
		require.NotNil(t, sBg)
		defer d.DestroyStream(sBg)

		d.SetQoS(backend.QO_S_HIGH)
		sHigh, err := d.CreateStream()
		require.NoError(t, err)
		require.NotNil(t, sHigh)
		defer d.DestroyStream(sHigh)
	})
}

func TestApplyQoS(t *testing.T) {
	t.Run("records the configured tier", func(t *testing.T) {
		prev := backend.GPUQoS(configuredQoS.Load())
		t.Cleanup(func() { applyQoS(prev) })
		for _, q := range []backend.GPUQoS{backend.QO_S_DEFAULT, backend.QO_S_HIGH, backend.QO_S_BACKGROUND} {
			applyQoS(q)
			assert.Equal(t, int32(q), configuredQoS.Load())
		}
	})
}

func TestApplyQoSClass(t *testing.T) {
	t.Run("never panics for any tier", func(t *testing.T) {
		for _, q := range []backend.GPUQoS{backend.QO_S_BACKGROUND, backend.QO_S_DEFAULT, backend.QO_S_HIGH, backend.GPUQoS(99)} {
			assert.NotPanics(t, func() { applyQoSClass(q) })
		}
	})

	t.Run("applies each class once libSystem is loaded", func(t *testing.T) {
		requireSymbols(t)
		prev := backend.GPUQoS(configuredQoS.Load())
		t.Cleanup(func() { applyQoSClass(prev) })
		require.NotNil(t, pthread_set_qos_class_self_np)
		for _, q := range []backend.GPUQoS{backend.QO_S_HIGH, backend.QO_S_DEFAULT, backend.QO_S_BACKGROUND} {
			assert.NotPanics(t, func() { applyQoSClass(q) })
		}
	})
}

func TestReassertConfiguredQoS(t *testing.T) {
	t.Run("reapplies the configured tier without changing it", func(t *testing.T) {
		prev := backend.GPUQoS(configuredQoS.Load())
		t.Cleanup(func() { applyQoS(prev) })
		applyQoS(backend.QO_S_DEFAULT)
		assert.NotPanics(t, reassertConfiguredQoS)
		assert.Equal(t, int32(backend.QO_S_DEFAULT), configuredQoS.Load())
	})
}

func TestDriver_Init(t *testing.T) {
	t.Run("non-darwin hosts report an error", func(t *testing.T) {
		requireNonDarwin(t)
		assert.Error(t, NewDriver().Init())
	})

	t.Run("init is idempotent and creates a device and queue", func(t *testing.T) {
		requireDarwin(t)
		d := NewDriver()
		require.NoError(t, d.Init())
		defer d.Close()
		require.NoError(t, d.Init())
		assert.NotZero(t, d.device)
		assert.NotZero(t, d.defaultQueue)
		assert.NotNil(t, LookupMetalStream(nil), "a default stream is registered")
	})

	t.Run("the default stream belongs to this driver", func(t *testing.T) {
		d := newTestDriver(t)
		ms := LookupMetalStream(nil)
		require.NotNil(t, ms)
		assert.Equal(t, d.defaultQueue, ms.queue)
	})
}

func TestDriver_Close(t *testing.T) {
	t.Run("closing an uninitialised driver is fine", func(t *testing.T) {
		assert.NoError(t, NewDriver().Close())
	})

	t.Run("releases the queue and device and is idempotent", func(t *testing.T) {
		requireDarwin(t)
		d := NewDriver()
		require.NoError(t, d.Init())
		assert.NoError(t, d.Close())
		assert.Zero(t, d.defaultQueue)
		assert.Zero(t, d.device)
		assert.NoError(t, d.Close())
	})
}

func TestDriver_Alloc(t *testing.T) {
	t.Run("alloc zero bytes fails", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(0)
		assert.Error(t, err)
		assert.Nil(t, ptr)
	})

	t.Run("alloc negative size", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(-100)
		assert.Error(t, err)
		assert.Nil(t, ptr)
	})

	t.Run("alloc positive size and prewarm", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(2 * 1024 * 1024)
		require.NoError(t, err)
		require.NotNil(t, ptr)
		d.PrewarmMemory(ptr)
		assert.NoError(t, d.Free(ptr))
	})

	t.Run("fresh memory is zeroed", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(256)
		require.NoError(t, err)
		defer d.Free(ptr)
		got := bytes.Repeat([]byte{0xAA}, 256)
		require.NoError(t, d.MemcpyD2H(got, ptr))
		assert.Equal(t, make([]byte, 256), got)
	})
}

func TestDriver_AllocNoCopy(t *testing.T) {
	t.Run("rejects nil host and non-positive size", func(t *testing.T) {
		d := newTestDriver(t)
		_, err := d.AllocNoCopy(nil, 4096)
		assert.Error(t, err)
		_, err = d.AllocNoCopy(unsafe.Pointer(&struct{}{}), 0)
		assert.Error(t, err)
	})

	t.Run("page aligned host memory is wrapped without copying", func(t *testing.T) {
		d := newTestDriver(t)
		size := 4 * syscall.Getpagesize()
		if size < 65536 {
			size = 65536
		}
		mem, err := syscall.Mmap(-1, 0, size, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		require.NoError(t, err)
		defer syscall.Munmap(mem)
		mem[0] = 0x5A

		ptr, err := d.AllocNoCopy(unsafe.Pointer(&mem[0]), int64(size))
		require.NoError(t, err)
		defer d.Free(ptr)
		assert.Equal(t, int64(size), ptr.Size())
		assert.Equal(t, unsafe.Pointer(&mem[0]), d.RawCPUPointer(ptr))
		got := make([]byte, 1)
		require.NoError(t, d.MemcpyD2H(got, ptr))
		assert.Equal(t, byte(0x5A), got[0])
	})
}

func TestDriver_MapHost(t *testing.T) {
	t.Run("an empty range is an error", func(t *testing.T) {
		_, err := newTestDriver(t).MapHost(nil)
		assert.ErrorContains(t, err, "empty host range")
	})

	t.Run("a page aligned range is read through the device pointer", func(t *testing.T) {
		d := newTestDriver(t)
		mem, err := syscall.Mmap(-1, 0, 65536, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_SHARED)
		require.NoError(t, err)
		defer syscall.Munmap(mem)
		mem[0] = 0x5A
		ptr, err := d.MapHost(mem)
		require.NoError(t, err)
		defer d.UnmapHost(ptr)
		assert.Equal(t, int64(len(mem)), ptr.Size())
		got := make([]byte, 1)
		require.NoError(t, d.MemcpyD2H(got, ptr))
		assert.Equal(t, byte(0x5A), got[0])
	})
}

func TestDriver_UnmapHost(t *testing.T) {
	t.Run("releases a mapped range and ignores nil", func(t *testing.T) {
		d := newTestDriver(t)
		mem, err := syscall.Mmap(-1, 0, 65536, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_SHARED)
		require.NoError(t, err)
		defer syscall.Munmap(mem)
		ptr, err := d.MapHost(mem)
		require.NoError(t, err)
		assert.NoError(t, d.UnmapHost(ptr))
		assert.NoError(t, d.UnmapHost(nil))
	})
}

func TestDriver_Free(t *testing.T) {
	t.Run("nil and zero pointers are ignored", func(t *testing.T) {
		d := NewDriver()
		assert.NoError(t, d.Free(nil))
		assert.NoError(t, d.Free(MetalDevicePtr{}))
	})

	t.Run("real allocation is released", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(128)
		require.NoError(t, err)
		assert.NoError(t, d.Free(ptr))
	})
}

func TestDriver_PrewarmMemory(t *testing.T) {
	t.Run("nil, zero, small and foreign pointers are ignored", func(t *testing.T) {
		d := NewDriver()
		assert.NotPanics(t, func() { d.PrewarmMemory(nil) })
		assert.NotPanics(t, func() { d.PrewarmMemory(MetalDevicePtr{}) })
		assert.NotPanics(t, func() { d.PrewarmMemory(MetalDevicePtr{buffer: 1, size: 1024}) })
		assert.NotPanics(t, func() { d.PrewarmMemory(fakeDevicePtr{addr: 1}) })
	})

	t.Run("large real allocation is touched without changing it", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(2 * 1024 * 1024)
		require.NoError(t, err)
		defer d.Free(ptr)
		assert.NotPanics(t, func() { d.PrewarmMemory(ptr) })
		got := make([]byte, 8)
		require.NoError(t, d.MemcpyD2HDirect(got, ptr))
		assert.Equal(t, make([]byte, 8), got)
	})
}

func TestDriver_MemcpyH2D(t *testing.T) {
	t.Run("empty source is a no-op", func(t *testing.T) {
		assert.NoError(t, NewDriver().MemcpyH2D(nil, nil))
	})

	t.Run("invalid destinations error", func(t *testing.T) {
		d := NewDriver()
		src := []byte{1, 2, 3}
		assert.Error(t, d.MemcpyH2D(nil, src))
		assert.Error(t, d.MemcpyH2D(fakeDevicePtr{addr: 1}, src))
	})

	t.Run("writes honour the pointer offset", func(t *testing.T) {
		d := NewDriver()
		dst := make([]byte, 8)
		p := hostPtr(dst)
		require.NoError(t, d.MemcpyH2D(p.Offset(2, 3), []byte{1, 2, 3}))
		assert.Equal(t, []byte{0, 0, 1, 2, 3, 0, 0, 0}, dst)
	})

	t.Run("sync H2D and D2H on a real buffer", func(t *testing.T) {
		d := newTestDriver(t)
		src := make([]byte, 256)
		for i := range src {
			src[i] = byte(i * 3)
		}
		ptr, err := d.Alloc(256)
		require.NoError(t, err)
		defer d.Free(ptr)
		require.NoError(t, d.MemcpyH2D(ptr, src))
		dst := make([]byte, 256)
		require.NoError(t, d.MemcpyD2H(dst, ptr))
		assert.True(t, bytes.Equal(src, dst))
	})
}

func TestDriver_MemcpyH2DAsync(t *testing.T) {
	t.Run("async H2D and D2H", func(t *testing.T) {
		d := newTestDriver(t)
		stream := newTestStream(t, d)
		src := make([]byte, 256)
		for i := range src {
			src[i] = byte(i * 3)
		}
		ptr, err := d.Alloc(256)
		require.NoError(t, err)
		defer d.Free(ptr)

		require.NoError(t, d.MemcpyH2DAsync(ptr, src, stream))
		require.NoError(t, d.SynchronizeDevice())
		dst := make([]byte, 256)
		require.NoError(t, d.MemcpyD2HAsync(dst, ptr, stream))
		require.NoError(t, d.SynchronizeDevice())
		assert.True(t, bytes.Equal(src, dst))
	})

	t.Run("host memory destination", func(t *testing.T) {
		d := NewDriver()
		dst := make([]byte, 4)
		require.NoError(t, d.MemcpyH2DAsync(hostPtr(dst), []byte{9, 8, 7, 6}, nil))
		assert.Equal(t, []byte{9, 8, 7, 6}, dst)
	})
}

func TestDriver_MemcpyD2H(t *testing.T) {
	t.Run("empty destination is a no-op", func(t *testing.T) {
		assert.NoError(t, NewDriver().MemcpyD2H(nil, nil))
	})

	t.Run("invalid source errors", func(t *testing.T) {
		d := NewDriver()
		assert.Error(t, d.MemcpyD2H(make([]byte, 10), nil))
		assert.Error(t, d.MemcpyD2H(make([]byte, 10), fakeDevicePtr{addr: 1}))
	})

	t.Run("reads host memory through a known CPU address", func(t *testing.T) {
		d := NewDriver()
		src := []byte{1, 2, 3, 4}
		got := make([]byte, 4)
		require.NoError(t, d.MemcpyD2H(got, hostPtr(src)))
		assert.Equal(t, src, got)
	})
}

func TestDriver_MemcpyD2HAsync(t *testing.T) {
	t.Run("behaves like the synchronous copy", func(t *testing.T) {
		d := NewDriver()
		src := []byte{4, 3, 2, 1}
		got := make([]byte, 4)
		require.NoError(t, d.MemcpyD2HAsync(got, hostPtr(src), nil))
		assert.Equal(t, src, got)
	})

	t.Run("invalid source errors", func(t *testing.T) {
		assert.Error(t, NewDriver().MemcpyD2HAsync(make([]byte, 2), nil, nil))
	})
}

func TestDriver_MemcpyD2HDirect(t *testing.T) {
	t.Run("empty destination is a no-op", func(t *testing.T) {
		assert.NoError(t, NewDriver().MemcpyD2HDirect(nil, nil))
	})

	t.Run("invalid source errors", func(t *testing.T) {
		d := NewDriver()
		assert.Error(t, d.MemcpyD2HDirect(make([]byte, 4), nil))
		assert.Error(t, d.MemcpyD2HDirect(make([]byte, 4), fakeDevicePtr{addr: 1}))
	})

	t.Run("reads honour the pointer offset", func(t *testing.T) {
		d := NewDriver()
		src := []byte{0, 1, 2, 3, 4, 5, 6, 7}
		got := make([]byte, 3)
		require.NoError(t, d.MemcpyD2HDirect(got, hostPtr(src).Offset(4, 3)))
		assert.Equal(t, []byte{4, 5, 6}, got)
	})
}

func TestDriver_RawCPUPointer(t *testing.T) {
	t.Run("nil pointer yields nil", func(t *testing.T) {
		assert.Nil(t, NewDriver().RawCPUPointer(nil))
	})

	t.Run("foreign and unmapped pointers yield nil", func(t *testing.T) {
		d := NewDriver()
		assert.Nil(t, d.RawCPUPointer(fakeDevicePtr{addr: 1}))
		assert.Nil(t, d.RawCPUPointer(MetalDevicePtr{buffer: 1}))
	})

	t.Run("known CPU address includes the offset", func(t *testing.T) {
		d := NewDriver()
		b := make([]byte, 8)
		p := hostPtr(b)
		assert.Equal(t, unsafe.Pointer(&b[0]), d.RawCPUPointer(p))
		assert.Equal(t, unsafe.Pointer(&b[5]), d.RawCPUPointer(p.Offset(5, 3)))
	})

	t.Run("real allocation has a CPU pointer", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(ptr)
		assert.NotNil(t, d.RawCPUPointer(ptr))
	})
}

func TestDriver_MemcpyD2D(t *testing.T) {
	t.Run("zero size is a no-op", func(t *testing.T) {
		assert.NoError(t, NewDriver().MemcpyD2D(nil, 0, nil, 0, 0))
	})

	t.Run("uninitialised driver has no queue", func(t *testing.T) {
		assert.Error(t, NewDriver().MemcpyD2D(nil, 0, nil, 0, 4))
	})

	t.Run("sync D2D", func(t *testing.T) {
		d := newTestDriver(t)
		size := int64(256)
		ptrA, err := d.Alloc(size)
		require.NoError(t, err)
		defer d.Free(ptrA)
		ptrB, err := d.Alloc(size)
		require.NoError(t, err)
		defer d.Free(ptrB)
		src := make([]byte, size)
		for i := range src {
			src[i] = byte(i * 3)
		}
		require.NoError(t, d.MemcpyH2D(ptrA, src))
		require.NoError(t, d.MemcpyD2D(ptrB, 0, ptrA, 0, size))
		dst := make([]byte, size)
		require.NoError(t, d.MemcpyD2H(dst, ptrB))
		assert.True(t, bytes.Equal(src, dst))
	})

	t.Run("invalid memcpy edge cases", func(t *testing.T) {
		d := newTestDriver(t)
		ptrA, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(ptrA)
		ptrB, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(ptrB)
		assert.Error(t, d.MemcpyD2D(nil, 0, ptrA, 0, 10))
		assert.Error(t, d.MemcpyD2D(ptrB, 0, nil, 0, 10))
		assert.Error(t, d.MemcpyD2D(fakeDevicePtr{addr: 1}, 0, ptrA, 0, 10))
	})
}

func TestDriver_MemcpyD2DAsync(t *testing.T) {
	t.Run("zero size is a no-op even without a stream", func(t *testing.T) {
		assert.NoError(t, NewDriver().MemcpyD2DAsync(nil, 0, nil, 0, 0, nil))
	})

	t.Run("nil stream and zero queue handle error", func(t *testing.T) {
		d := NewDriver()
		assert.ErrorContains(t, d.MemcpyD2DAsync(nil, 0, nil, 0, 4, nil), "nil stream")
		assert.ErrorContains(t, d.MemcpyD2DAsync(nil, 0, nil, 0, 4, fakeStream{handle: 0}), "queue handle")
	})

	t.Run("invalid pointers error before touching Metal", func(t *testing.T) {
		d := NewDriver()
		st := fakeStream{handle: 0xdead0003}
		assert.Error(t, d.MemcpyD2DAsync(nil, 0, hostPtr([]byte{1}), 0, 1, st))
		assert.Error(t, d.MemcpyD2DAsync(hostPtr([]byte{1}), 0, nil, 0, 1, st))
	})

	t.Run("async D2D on a registered stream", func(t *testing.T) {
		d := newTestDriver(t)
		stream := newTestStream(t, d)
		size := int64(256)
		ptrA, err := d.Alloc(size)
		require.NoError(t, err)
		defer d.Free(ptrA)
		ptrB, err := d.Alloc(size)
		require.NoError(t, err)
		defer d.Free(ptrB)
		src := make([]byte, size)
		for i := range src {
			src[i] = byte(i * 3)
		}
		require.NoError(t, d.MemcpyH2D(ptrA, src))
		require.NoError(t, d.MemcpyD2DAsync(ptrB, 0, ptrA, 0, size, stream))
		require.NoError(t, d.SynchronizeDevice())
		dst := make([]byte, size)
		require.NoError(t, d.MemcpyD2H(dst, ptrB))
		assert.True(t, bytes.Equal(src, dst))
	})

	t.Run("unregistered queue commits immediately", func(t *testing.T) {
		d := newTestDriver(t)
		q := msgSendNewCommandQueue(d.device, selNewCommandQueue)
		require.NotZero(t, q)
		defer func() {
			msgSendRelease(q, SelRelease)
		}()
		src, err := d.Alloc(16)
		require.NoError(t, err)
		defer d.Free(src)
		dst, err := d.Alloc(16)
		require.NoError(t, err)
		defer d.Free(dst)
		pattern := bytes.Repeat([]byte{0x3C}, 16)
		require.NoError(t, d.MemcpyH2D(src, pattern))

		require.NoError(t, d.MemcpyD2DAsync(dst, 0, src, 0, 16, fakeStream{handle: q}))
		// Queues run their command buffers in order: an empty one that completed
		// means the copy before it completed too.
		cb := MsgSendNoArgs(q, GetSel("commandBuffer"))
		MsgSendNoArgs(cb, GetSel("commit"))
		MsgSendNoArgs(cb, GetSel("waitUntilCompleted"))
		got := make([]byte, 16)
		require.NoError(t, d.MemcpyD2HDirect(got, dst))
		assert.Equal(t, pattern, got)
	})
}

func TestRegisterStream(t *testing.T) {
	t.Run("stream is appended to the registry", func(t *testing.T) {
		isolateStreams(t)
		s := &MetalStream{queue: 1}
		registerStream(s)
		activeStreamsMu.Lock()
		defer activeStreamsMu.Unlock()
		assert.Equal(t, []*MetalStream{s}, activeStreams)
	})
}

func TestUnregisterStream(t *testing.T) {
	t.Run("registered stream is removed", func(t *testing.T) {
		isolateStreams(t)
		a, b := &MetalStream{queue: 1}, &MetalStream{queue: 2}
		registerStream(a)
		registerStream(b)
		unregisterStream(a)
		activeStreamsMu.Lock()
		defer activeStreamsMu.Unlock()
		assert.Equal(t, []*MetalStream{b}, activeStreams)
	})

	t.Run("unknown stream leaves the registry untouched", func(t *testing.T) {
		isolateStreams(t)
		a := &MetalStream{queue: 1}
		registerStream(a)
		unregisterStream(&MetalStream{queue: 9})
		activeStreamsMu.Lock()
		defer activeStreamsMu.Unlock()
		assert.Equal(t, []*MetalStream{a}, activeStreams)
	})
}

func TestLookupMetalStream(t *testing.T) {
	t.Run("nil stream without a default yields nil", func(t *testing.T) {
		isolateStreams(t)
		registerStream(&MetalStream{queue: 1})
		assert.Nil(t, LookupMetalStream(nil))
	})

	t.Run("nil stream resolves to the default stream", func(t *testing.T) {
		isolateStreams(t)
		def := &MetalStream{queue: 2, isDefault: true}
		registerStream(&MetalStream{queue: 1})
		registerStream(nil)
		registerStream(def)
		assert.Same(t, def, LookupMetalStream(nil))
	})

	t.Run("a MetalStream resolves to itself even when unregistered", func(t *testing.T) {
		isolateStreams(t)
		s := &MetalStream{queue: 3}
		assert.Same(t, s, LookupMetalStream(s))
	})

	t.Run("foreign streams resolve by queue handle", func(t *testing.T) {
		isolateStreams(t)
		s := &MetalStream{queue: 0x77}
		registerStream(s)
		assert.Same(t, s, LookupMetalStream(fakeStream{handle: 0x77}))
		assert.Nil(t, LookupMetalStream(fakeStream{handle: 0x78}))
		assert.Nil(t, LookupMetalStream(fakeStream{handle: 0}))
	})

	t.Run("typed nil MetalStream is treated as no stream", func(t *testing.T) {
		isolateStreams(t)
		var s *MetalStream
		assert.NotPanics(t, func() { _ = LookupMetalStream(s) })
	})
}

func TestDriver_CommitAllStreams(t *testing.T) {
	t.Run("idle and nil streams are tolerated", func(t *testing.T) {
		isolateStreams(t)
		registerStream(nil)
		registerStream(&MetalStream{queue: 1})
		assert.NotPanics(t, func() { NewDriver().CommitAllStreams() })
	})

	t.Run("commit all streams on real streams", func(t *testing.T) {
		d := newTestDriver(t)
		s1 := newTestStream(t, d)
		s2 := newTestStream(t, d)
		_ = queueCopy(t, d, s1)
		d.CommitAllStreams()
		ms1, ms2 := LookupMetalStream(s1), LookupMetalStream(s2)
		require.NotNil(t, ms1)
		require.NotNil(t, ms2)
		ms1.mu.Lock()
		assert.Zero(t, ms1.activeCmdBuf)
		assert.Len(t, ms1.pending, 1)
		ms1.mu.Unlock()
		require.NoError(t, d.SynchronizeDevice())
	})
}

func TestCommitAllActiveStreams(t *testing.T) {
	t.Run("empty registry is a no-op", func(t *testing.T) {
		isolateStreams(t)
		assert.NotPanics(t, CommitAllActiveStreams)
	})

	t.Run("open command buffers are committed and tracked", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		_ = queueCopy(t, d, s)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)
		CommitAllActiveStreams()
		ms.mu.Lock()
		assert.Zero(t, ms.activeCmdBuf)
		assert.Zero(t, ms.activeEncoder)
		assert.Equal(t, uint64(1), ms.submitted)
		ms.mu.Unlock()
		require.NoError(t, d.SynchronizeDevice())
	})
}

func TestDriver_CreateStream(t *testing.T) {
	t.Run("create returns a registered stream with a queue", func(t *testing.T) {
		d := newTestDriver(t)
		s, err := d.CreateStream()
		require.NoError(t, err)
		require.NotNil(t, s)
		defer d.DestroyStream(s)
		assert.NotZero(t, s.Handle())
		assert.NotNil(t, LookupMetalStream(s))
	})
}

func TestDriver_CreateStreamWithQoS(t *testing.T) {
	t.Run("stream is created for every tier", func(t *testing.T) {
		d := newTestDriver(t)
		prev := backend.GPUQoS(configuredQoS.Load())
		t.Cleanup(func() { applyQoS(prev) })
		for _, q := range []backend.GPUQoS{backend.QO_S_BACKGROUND, backend.QO_S_DEFAULT, backend.QO_S_HIGH} {
			s, err := d.CreateStreamWithQoS(q)
			require.NoError(t, err)
			require.NotNil(t, s)
			assert.Equal(t, int32(q), configuredQoS.Load())
			require.NoError(t, d.DestroyStream(s))
		}
	})
}

func TestDriver_DestroyStream(t *testing.T) {
	t.Run("commits, waits and unregisters the stream", func(t *testing.T) {
		d := newTestDriver(t)
		s, err := d.CreateStream()
		require.NoError(t, err)
		_ = queueCopy(t, d, s)

		require.NoError(t, d.CommitDeferred(s))
		require.NoError(t, d.SynchronizeDevice())
		require.NoError(t, d.DestroyStream(s))

		activeStreamsMu.Lock()
		defer activeStreamsMu.Unlock()
		assert.NotContains(t, activeStreams, s)
	})

	t.Run("a stream with open work is flushed on destroy", func(t *testing.T) {
		d := newTestDriver(t)
		s, err := d.CreateStream()
		require.NoError(t, err)
		_ = queueCopy(t, d, s)
		assert.NoError(t, d.DestroyStream(s))
	})
}

func TestMetalStream_trackCommitted(t *testing.T) {
	t.Run("zero buffer is ignored", func(t *testing.T) {
		ms := &MetalStream{}
		ms.trackCommitted(0)
		assert.Empty(t, ms.pending)
		assert.Zero(t, ms.submitted)
	})

	t.Run("buffers are queued in submission order", func(t *testing.T) {
		ms := &MetalStream{}
		ms.trackCommitted(11)
		ms.trackCommitted(22)
		assert.Equal(t, []pendingCmdBuf{{buf: 11}, {buf: 22}}, ms.pending)
		assert.Equal(t, uint64(2), ms.submitted)
		assert.Equal(t, uintptr(22), ms.lastCmdBuf)
	})

	t.Run("a buffer carrying ICB commands is queued with the bound that sized it", func(t *testing.T) {
		// Set by executeICBRanges on the buffer it leaves open, so whichever
		// commit path submits it attributes the GPU window to the right program
		// (icbSubmitBound.go).
		b := &submitBound{}
		ms := &MetalStream{activeBound: b, activeBoundBuf: 11, activeICBCmds: 7}
		ms.trackCommitted(11)
		assert.Equal(t, []pendingCmdBuf{{buf: 11, bound: b, cmds: 7}}, ms.pending)
		assert.Nil(t, ms.activeBound, "the attribution is consumed, not left for the next buffer")
		assert.Zero(t, ms.activeICBCmds)
	})

	t.Run("an attribution for another buffer is not applied", func(t *testing.T) {
		b := &submitBound{}
		ms := &MetalStream{activeBound: b, activeBoundBuf: 99, activeICBCmds: 7}
		ms.trackCommitted(11)
		assert.Equal(t, []pendingCmdBuf{{buf: 11}}, ms.pending)
		assert.Same(t, b, ms.activeBound, "buffer 99 keeps its own attribution")
	})
}

func TestMetalStream_waitPending(t *testing.T) {
	t.Run("nothing pending is fine and clears the last buffer", func(t *testing.T) {
		ms := &MetalStream{lastCmdBuf: 5}
		assert.NoError(t, ms.waitPending())
		assert.Zero(t, ms.lastCmdBuf)
	})

	t.Run("committed buffers are awaited and released", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		_ = queueCopy(t, d, s)
		require.NoError(t, d.CommitDeferred(s))
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)

		assert.NoError(t, ms.waitPending())
		ms.mu.Lock()
		assert.Empty(t, ms.pending)
		ms.mu.Unlock()
	})
}

func TestDriver_OptimizePlannedCommandBuffer(t *testing.T) {
	t.Run("degenerate arguments are accepted as no-ops", func(t *testing.T) {
		icb := MetalIndirectCommandBuffer{handle: 1}
		assert.NoError(t, NewDriver().OptimizePlannedCommandBuffer(nil, 1))
		assert.NoError(t, NewDriver().OptimizePlannedCommandBuffer(icb, 0))
		assert.NoError(t, NewDriver().OptimizePlannedCommandBuffer(icb, 1), "no default queue")
		var nilDriver *Driver
		assert.NoError(t, nilDriver.OptimizePlannedCommandBuffer(icb, 1))
	})

	t.Run("optimized buffer still executes correctly", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		require.NoError(t, d.OptimizePlannedCommandBuffer(f.ICB, 1))
		require.NoError(t, d.ExecutePlannedBulk(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

func TestSetEncoderLabel(t *testing.T) {
	t.Run("zero encoder is ignored", func(t *testing.T) {
		assert.NotPanics(t, func() { setEncoderLabel(0, "x") })
	})

	t.Run("real encoder accepts a label", func(t *testing.T) {
		d := newTestDriver(t)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		enc := newICBEncoder(buf)
		require.NotZero(t, enc)
		assert.NotPanics(t, func() { setEncoderLabel(enc, "gpuer-test") })
		send0(enc, selEndEncoding)
		commitAndWait(buf)
	})
}

func TestEncoderFaultReport(t *testing.T) {
	t.Run("zero error object gives an empty report", func(t *testing.T) {
		assert.Equal(t, "", encoderFaultReport(0))
	})

	t.Run("error without encoder info gives an empty report", func(t *testing.T) {
		requireSymbols(t)
		_ = newTestDriver(t)
		pool := AutoreleasePoolPush()
		defer AutoreleasePoolPop(pool)
		b, p := cstr("gpuer.test")
		domain := send1(GetClass("NSString"), GetSel("stringWithUTF8String:"), p)
		errObj := send3(GetClass("NSError"), GetSel("errorWithDomain:code:userInfo:"), domain, 1, 0)
		require.NotZero(t, errObj)
		assert.Equal(t, "", encoderFaultReport(errObj))
		_ = b[0]
	})
}

func TestCmdBufError(t *testing.T) {
	t.Run("a completed command buffer has no error", func(t *testing.T) {
		d := newTestDriver(t)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		send0(buf, selCommit)
		send0(buf, selWaitUntilCompleted)
		assert.NoError(t, cmdBufError(buf, 0))
		send0(buf, SelRelease)
	})
}

func TestWaitCommandBuffer(t *testing.T) {
	t.Run("returns once the buffer completed without error", func(t *testing.T) {
		d := newTestDriver(t)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		send0(buf, selCommit)
		assert.NoError(t, waitCommandBuffer(buf, 3))
		send0(buf, SelRelease)
	})
}

func TestNewRetainedCommandBuffer(t *testing.T) {
	t.Run("creates a command buffer on the queue", func(t *testing.T) {
		d := newTestDriver(t)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		assert.NotZero(t, buf)
		commitAndWait(buf)
	})
}

func TestNewICBEncoder(t *testing.T) {
	t.Run("creates a compute encoder on the command buffer", func(t *testing.T) {
		d := newTestDriver(t)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		enc := newICBEncoder(buf)
		assert.NotZero(t, enc)
		send0(enc, selEndEncoding)
		commitAndWait(buf)
	})
}

func TestUseResources(t *testing.T) {
	t.Run("mixed resource lists are accepted", func(t *testing.T) {
		d := newTestDriver(t)
		buf16, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(buf16)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		enc := newICBEncoder(buf)
		require.NotZero(t, enc)

		assert.NotPanics(t, func() {
			useResources(enc, nil, mtlUsageRead)
			useResources(enc, []backend.DevicePtr{nil, fakeDevicePtr{addr: 1}, MetalDevicePtr{}}, mtlUsageRead)
			useResources(enc, []backend.DevicePtr{buf16}, mtlUsageReadWrite)
		})
		send0(enc, selEndEncoding)
		commitAndWait(buf)
	})
}

func TestMetalStream_executeICBRanges(t *testing.T) {
	t.Run("records and ends an ICB execution", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)
		require.Equal(t, int32(0), readInt32(t, d, f.Out))

		ms.mu.Lock()
		err := ms.executeICBRanges(f.ICB, 1, []backend.DevicePtr{f.Out}, nil)
		assert.Zero(t, ms.activeEncoder, "the encoder is ended after every execution")
		assert.NotZero(t, ms.activeCmdBuf)
		ms.mu.Unlock()
		require.NoError(t, err)
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

func TestDriver_LoadModule(t *testing.T) {
	t.Run("returns the stub module", func(t *testing.T) {
		mod, err := NewDriver().LoadModule(nil)
		require.NoError(t, err)
		require.NotNil(t, mod)
		assert.Equal(t, uintptr(0x9000), mod.Handle())
	})
}

func TestDriver_GetFunction(t *testing.T) {
	t.Run("stub module returns the stub function", func(t *testing.T) {
		d := NewDriver()
		mod, err := d.LoadModule(nil)
		require.NoError(t, err)
		fn, err := d.GetFunction(mod, "test_func")
		require.NoError(t, err)
		require.NotNil(t, fn)
		assert.Equal(t, uintptr(0x9500), fn.Handle())
	})

	t.Run("unknown module handle errors", func(t *testing.T) {
		fn, err := NewDriver().GetFunction(MetalModule{handle: 1}, "k")
		assert.ErrorContains(t, err, "not found")
		assert.Zero(t, fn.Handle())
	})

	t.Run("foreign module type errors", func(t *testing.T) {
		_, err := NewDriver().GetFunction(fakeModule{}, "k")
		assert.Error(t, err)
		_, err = NewDriver().GetFunction(nil, "k")
		assert.Error(t, err)
	})

	t.Run("engine without the kernel errors", func(t *testing.T) {
		_, err := NewDriver().GetFunction(NewMetalModule(1, fakeKernels{handle: 0}), "missing")
		assert.ErrorContains(t, err, "missing")
	})

	t.Run("engine kernel resolves to a function with a thread limit", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		fn, err := d.GetFunction(NewMetalModule(1, fakeKernels{handle: f.PSO}), "icb_write_seven")
		require.NoError(t, err)
		assert.Equal(t, f.PSO, fn.Handle())
	})
}

func TestDriver_LaunchKernel(t *testing.T) {
	t.Run("stub launch succeeds", func(t *testing.T) {
		d := NewDriver()
		mod, err := d.LoadModule(nil)
		require.NoError(t, err)
		fn, err := d.GetFunction(mod, "test_func")
		require.NoError(t, err)
		assert.NoError(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil))
	})
	t.Run("missing function is an error", func(t *testing.T) {
		assert.Error(t, NewDriver().LaunchKernel(MetalFunction{}, 1, 1, 1, 1, 1, 1, 0, nil))
	})
	t.Run("buffer after a scalar is an error", func(t *testing.T) {
		d := NewDriver()
		mod, err := d.LoadModule(nil)
		require.NoError(t, err)
		fn, err := d.GetFunction(mod, "test_func")
		require.NoError(t, err)
		var p backend.DevicePtr = MetalDevicePtr{}
		assert.ErrorContains(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil, int32(1), p), "binds buffers first")
	})
}

func TestDriver_CommitDeferred(t *testing.T) {
	t.Run("unknown stream is ignored", func(t *testing.T) {
		isolateStreams(t)
		assert.NoError(t, NewDriver().CommitDeferred(fakeStream{handle: 0xdead0004}))
		assert.NoError(t, NewDriver().CommitDeferred(nil))
	})

	t.Run("idle stream stays idle", func(t *testing.T) {
		ms := &MetalStream{queue: 0xdead0005}
		assert.NoError(t, NewDriver().CommitDeferred(ms))
		assert.Empty(t, ms.pending)
	})

	t.Run("open command buffer is committed and tracked", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		_ = queueCopy(t, d, s)
		require.NoError(t, d.CommitDeferred(s))
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)
		ms.mu.Lock()
		assert.Zero(t, ms.activeCmdBuf)
		assert.Len(t, ms.pending, 1)
		ms.mu.Unlock()
		require.NoError(t, d.SynchronizeDevice())
	})
}

func TestDriver_SynchronizeDevice(t *testing.T) {
	t.Run("idle and nil streams are tolerated", func(t *testing.T) {
		isolateStreams(t)
		registerStream(nil)
		registerStream(&MetalStream{queue: 1})
		assert.NoError(t, NewDriver().SynchronizeDevice())
	})

	t.Run("pending work on every stream is drained", func(t *testing.T) {
		d := newTestDriver(t)
		s1 := newTestStream(t, d)
		s2 := newTestStream(t, d)
		_ = queueCopy(t, d, s1)
		_ = queueCopy(t, d, s2)
		require.NoError(t, d.SynchronizeDevice())
		for _, s := range []backend.Stream{s1, s2} {
			ms := LookupMetalStream(s)
			require.NotNil(t, ms)
			ms.mu.Lock()
			assert.Empty(t, ms.pending)
			assert.Zero(t, ms.activeCmdBuf)
			ms.mu.Unlock()
		}
	})
}

func TestDriver_CoreCount(t *testing.T) {
	t.Run("cached value is returned unchanged", func(t *testing.T) {
		assert.Equal(t, 12, (&Driver{coreCount: 12}).CoreCount())
	})

	t.Run("detected value is positive and stable", func(t *testing.T) {
		d := NewDriver()
		n := d.CoreCount()
		assert.Greater(t, n, 0)
		assert.Equal(t, n, d.CoreCount())
		assert.Equal(t, n, d.coreCount)
	})

	t.Run("initialised driver reports at least one core", func(t *testing.T) {
		d := newTestDriver(t)
		assert.GreaterOrEqual(t, d.CoreCount(), 1)
	})
}

func TestDetectAppleGPUCores(t *testing.T) {
	t.Run("maps the CPU core count to a GPU core estimate", func(t *testing.T) {
		want := 10
		switch n := runtime.NumCPU(); {
		case n >= 16:
			want = 40
		case n >= 12:
			want = 30
		case n >= 10:
			want = 18
		}
		assert.Equal(t, want, detectAppleGPUCores())
	})

	t.Run("estimate is plausible and stable", func(t *testing.T) {
		n := detectAppleGPUCores()
		assert.GreaterOrEqual(t, n, 7, "no shipping Apple GPU has fewer than 7 cores")
		assert.LessOrEqual(t, n, 128, "a count this high means the probe misparsed")
		assert.Equal(t, n, detectAppleGPUCores(), "the probe must be stable across calls")
	})
}

func TestMetalIndirectCommandBuffer_Handle(t *testing.T) {
	t.Run("returns the ICB handle", func(t *testing.T) {
		assert.Equal(t, uintptr(8), MetalIndirectCommandBuffer{handle: 8}.Handle())
	})
}

func TestMetalIndirectCommandBuffer_Release(t *testing.T) {
	t.Run("zero handle is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { MetalIndirectCommandBuffer{}.Release() })
	})

	t.Run("real ICB is released", func(t *testing.T) {
		d := newTestDriver(t)
		icb, err := d.NewPlannedCommandBuffer(2)
		if err != nil {
			t.Skipf("indirect command buffers unsupported: %v", err)
		}
		m, ok := icb.(MetalIndirectCommandBuffer)
		require.True(t, ok)
		assert.NotPanics(t, m.Release)
	})
}

func TestMetalIndirectCommandBuffer_CommandAtIndex(t *testing.T) {
	t.Run("returns a command for each valid index", func(t *testing.T) {
		d := newTestDriver(t)
		icb, err := d.NewPlannedCommandBuffer(4)
		if err != nil {
			t.Skipf("indirect command buffers unsupported: %v", err)
		}
		defer icb.(MetalIndirectCommandBuffer).Release()
		for i := 0; i < 4; i++ {
			cmd := icb.CommandAtIndex(i)
			require.NotNil(t, cmd)
			c, ok := cmd.(MetalIndirectComputeCommand)
			require.True(t, ok)
			assert.NotZero(t, c.handle)
		}
	})
}

func TestMetalIndirectComputeCommand_SetComputePipelineState(t *testing.T) {
	t.Run("recorded pipeline is used by the dispatch", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		f.Cmd.SetComputePipelineState(MetalFunction{handle: f.PSO, maxThreads: 1})
		s := newTestStream(t, d)
		require.NoError(t, d.ExecutePlanned(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

func TestMetalIndirectComputeCommand_SetKernelBuffer(t *testing.T) {
	t.Run("buffer offset redirects the kernel output", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		f.Cmd.SetKernelBuffer(f.Out, 4, 0)
		s := newTestStream(t, d)
		require.NoError(t, d.ExecutePlanned(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		assert.Equal(t, int32(0), execAndRead(t, d, s, f), "offset 0 is untouched")
		assert.Equal(t, int32(7), readInt32(t, d, f.Out.Offset(4, 4)))
	})

	t.Run("pointer offset and argument offset add up", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		f.Cmd.SetKernelBuffer(f.Out.Offset(4, 12), 4, 0)
		s := newTestStream(t, d)
		require.NoError(t, d.ExecutePlanned(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		require.NoError(t, d.CommitDeferred(s))
		require.NoError(t, d.SynchronizeDevice())
		assert.Equal(t, int32(7), readInt32(t, d, f.Out.Offset(8, 4)))
	})
}

func TestMetalIndirectComputeCommand_ConcurrentDispatchThreadgroups(t *testing.T) {
	t.Run("a recorded dispatch executes the kernel", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		f.Cmd.ConcurrentDispatchThreadgroups([3]uint32{2, 1, 1}, [3]uint32{1, 1, 1})
		s := newTestStream(t, d)
		require.NoError(t, d.ExecutePlanned(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

func TestMetalIndirectComputeCommand_SetThreadgroupMemoryLength(t *testing.T) {
	t.Run("the command runs with the threadgroup memory it was given", func(t *testing.T) {
		d := newTestDriver(t)
		ml := NewMSLKernelLoader()
		require.NoError(t, ml.Init())
		pso := klPipeline(t, d, ml, icbDynamicScratchMSL, "icb_dynamic_scratch")
		f := newICBFixture(t, d)
		const lanes = 128
		f.Cmd.SetComputePipelineState(MetalFunction{handle: pso, maxThreads: lanes})
		f.Cmd.(MetalIndirectComputeCommand).SetThreadgroupMemoryLength(lanes*4-6, 0) // rounded up to the 16-byte granularity
		f.Cmd.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{lanes, 1, 1})
		s := newTestStream(t, d)
		require.NoError(t, d.ExecutePlanned(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		assert.Equal(t, int32(lanes*(lanes-1)/2), execAndRead(t, d, s, f))
	})
}

func TestMetalIndirectComputeCommand_SetBarrier(t *testing.T) {
	t.Run("barrier flag does not disturb execution", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		assert.NotPanics(t, f.Cmd.SetBarrier)
		s := newTestStream(t, d)
		require.NoError(t, d.ExecutePlanned(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

func TestDriver_NewPlannedCommandBuffer(t *testing.T) {
	t.Run("creates an indirect command buffer", func(t *testing.T) {
		d := newTestDriver(t)
		icb, err := d.NewPlannedCommandBuffer(4)
		if err != nil {
			t.Skipf("indirect command buffers unsupported: %v", err)
		}
		require.NotNil(t, icb)
		assert.NotZero(t, icb.Handle())
		icb.(MetalIndirectCommandBuffer).Release()
	})
}

func TestDriver_ExecutePlanned(t *testing.T) {
	t.Run("unknown stream errors", func(t *testing.T) {
		isolateStreams(t)
		err := NewDriver().ExecutePlanned(MetalIndirectCommandBuffer{}, 1, fakeStream{handle: 0xdead0006}, nil)
		assert.ErrorContains(t, err, "invalid stream type")
	})

	t.Run("create and execute indirect command buffer", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		require.Equal(t, int32(0), readInt32(t, d, f.Out))
		require.NoError(t, d.ExecutePlanned(f.ICB, 1, s, []backend.DevicePtr{nil, fakeDevicePtr{addr: 1}, f.Out}))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

// icbScaleChainMSL is the two-command dependency of the barrier-placement tests: out[i] = in[i] * f.
const icbScaleChainMSL = `
#include <metal_stdlib>
using namespace metal;
kernel void icb_scale(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                      device const uint* n [[buffer(2)]], device const float* f [[buffer(3)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < *n) out[id] = in[id] * *f;
}
`

// runScaleChain records A*3 -> B, then B*5 -> C as two ICB commands, with SetBarrier on the producer (the first
// command) or on the consumer (the second), runs them with ExecutePlannedBulk and returns C. A holds 2 and B starts
// at 999, so an ordered chain gives 30 and a consumer that reads B before the producer wrote it gives 4995.
func runScaleChain(t *testing.T, barrierOnConsumer bool) []float32 {
	t.Helper()
	d := newTestDriver(t)
	s := newTestStream(t, d)
	ml := NewMSLKernelLoader()
	require.NoError(t, ml.Init())
	lib, err := ml.CompileLibrary(d.device, icbScaleChainMSL)
	require.NoError(t, err)
	pso, err := ml.CreatePipelineState(d.device, lib, "icb_scale")
	require.NoError(t, err)

	const dim = 32
	upload := func(vals ...float32) backend.DevicePtr {
		p, err := d.Alloc(int64(len(vals)) * 4)
		require.NoError(t, err)
		t.Cleanup(func() { _ = d.Free(p) })
		require.NoError(t, d.MemcpyH2D(p, unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), len(vals)*4)))
		return p
	}
	fill := func(v float32) backend.DevicePtr {
		vals := make([]float32, dim)
		for i := range vals {
			vals[i] = v
		}
		return upload(vals...)
	}
	bufA, bufB, bufC := fill(2), fill(999), fill(0)
	n := uint32(dim)
	cDim := upload(*(*float32)(unsafe.Pointer(&n)))
	cFactor1, cFactor2 := upload(3), upload(5)

	icb, err := d.NewPlannedCommandBuffer(2)
	require.NoError(t, err)
	t.Cleanup(func() { icb.(MetalIndirectCommandBuffer).Release() })
	fn := MetalFunction{handle: pso, maxThreads: dim}
	for i, bufs := range [][4]backend.DevicePtr{{bufA, bufB, cDim, cFactor1}, {bufB, bufC, cDim, cFactor2}} {
		cmd := icb.CommandAtIndex(i)
		cmd.SetComputePipelineState(fn)
		for slot, b := range bufs {
			cmd.SetKernelBuffer(b, 0, slot)
		}
		cmd.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{dim, 1, 1})
		if (i == 1) == barrierOnConsumer {
			cmd.SetBarrier()
		}
	}
	require.NoError(t, d.ExecutePlannedBulk(icb, 2, s, []backend.DevicePtr{bufA, bufB, bufC, cDim, cFactor1, cFactor2}))
	require.NoError(t, d.CommitDeferred(s))
	require.NoError(t, d.SynchronizeDevice())
	out := make([]float32, dim)
	require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), dim*4), bufC))
	return out
}

func TestDriver_ExecutePlannedBulk(t *testing.T) {
	t.Run("unknown stream errors", func(t *testing.T) {
		isolateStreams(t)
		err := NewDriver().ExecutePlannedBulk(MetalIndirectCommandBuffer{}, 1, fakeStream{handle: 0xdead0007}, nil)
		assert.ErrorContains(t, err, "invalid stream type")
	})

	t.Run("one bulk call executes the whole range", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		require.NoError(t, d.ExecutePlannedBulk(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})

	t.Run("a barrier on the consumer orders a dependent command after its producer", func(t *testing.T) {
		for i, v := range runScaleChain(t, true) {
			assert.InDelta(t, 30.0, v, 1e-3, "C[%d]", i)
		}
	})

	// SetBarrier means "the commands before this one complete first", so on the producer it orders nothing the
	// consumer depends on: the consumer reads B's old contents. CompileProgram places barriers on the consumer
	// because of this; if this case ever sees 30, Metal changed the semantics and that placement deserves a new look.
	t.Run("a barrier on the producer leaves its consumer reading stale data", func(t *testing.T) {
		for i, v := range runScaleChain(t, false) {
			assert.InDelta(t, 4995.0, v, 1e-3, "C[%d]", i)
		}
	})
}

func TestDriver_ExecutePlannedBulkUsage(t *testing.T) {
	t.Run("unknown stream errors", func(t *testing.T) {
		isolateStreams(t)
		err := NewDriver().ExecutePlannedBulkUsage(MetalIndirectCommandBuffer{}, 1, fakeStream{handle: 0xdead0008}, nil, nil)
		assert.ErrorContains(t, err, "invalid stream type")
	})

	t.Run("read-write and read-only resources are declared separately", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		readOnly, err := d.Alloc(16)
		require.NoError(t, err)
		defer d.Free(readOnly)
		require.NoError(t, d.ExecutePlannedBulkUsage(f.ICB, 1, s, []backend.DevicePtr{f.Out}, []backend.DevicePtr{readOnly}))
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

func TestDriver_MaxBufferBytes(t *testing.T) {
	t.Run("nil and uninitialised drivers report zero", func(t *testing.T) {
		var nilDriver *Driver
		assert.Zero(t, nilDriver.MaxBufferBytes())
		assert.Zero(t, NewDriver().MaxBufferBytes())
	})

	t.Run("real device reports a positive limit", func(t *testing.T) {
		d := newTestDriver(t)
		assert.Greater(t, d.MaxBufferBytes(), int64(0))
	})
}

func TestDriver_RecommendedMaxWorkingSetBytes(t *testing.T) {
	t.Run("nil and uninitialised drivers report zero", func(t *testing.T) {
		var nilDriver *Driver
		assert.Zero(t, nilDriver.RecommendedMaxWorkingSetBytes())
		assert.Zero(t, NewDriver().RecommendedMaxWorkingSetBytes())
	})

	t.Run("real device reports a positive working set", func(t *testing.T) {
		d := newTestDriver(t)
		assert.Greater(t, d.RecommendedMaxWorkingSetBytes(), int64(0))
	})
}

func TestDriver_AllocatedMemory(t *testing.T) {
	t.Run("nil and uninitialised drivers report zero", func(t *testing.T) {
		var nilDriver *Driver
		assert.Zero(t, nilDriver.AllocatedMemory())
		assert.Zero(t, NewDriver().AllocatedMemory())
	})

	t.Run("a buffer shows until it is freed", func(t *testing.T) {
		d := newTestDriver(t)
		before := d.AllocatedMemory()
		p, err := d.Alloc(1 << 20)
		require.NoError(t, err)
		assert.GreaterOrEqual(t, d.AllocatedMemory()-before, int64(1<<20))
		require.NoError(t, d.Free(p))
		assert.Equal(t, before, d.AllocatedMemory())
	})
}

func TestDriver_ZeroBuffer(t *testing.T) {
	t.Run("foreign pointer type errors", func(t *testing.T) {
		assert.Error(t, NewDriver().ZeroBuffer(fakeDevicePtr{addr: 1}, 4))
		assert.Error(t, NewDriver().ZeroBuffer(nil, 4))
	})

	t.Run("non-positive length is a no-op", func(t *testing.T) {
		b := bytes.Repeat([]byte{0xFF}, 8)
		require.NoError(t, NewDriver().ZeroBuffer(hostPtr(b), 0))
		require.NoError(t, NewDriver().ZeroBuffer(hostPtr(b), -3))
		assert.Equal(t, bytes.Repeat([]byte{0xFF}, 8), b)
	})

	t.Run("zeroes the requested prefix only", func(t *testing.T) {
		b := bytes.Repeat([]byte{0xFF}, 16)
		require.NoError(t, NewDriver().ZeroBuffer(hostPtr(b), 8))
		assert.Equal(t, make([]byte, 8), b[:8])
		assert.Equal(t, bytes.Repeat([]byte{0xFF}, 8), b[8:])
	})

	t.Run("length is clamped to the pointer size", func(t *testing.T) {
		b := bytes.Repeat([]byte{0xFF}, 16)
		p := hostPtr(b).Offset(4, 4)
		require.NoError(t, NewDriver().ZeroBuffer(p, 100))
		assert.Equal(t, bytes.Repeat([]byte{0xFF}, 4), b[:4])
		assert.Equal(t, make([]byte, 4), b[4:8])
		assert.Equal(t, bytes.Repeat([]byte{0xFF}, 8), b[8:])
	})

	t.Run("real buffer is zeroed", func(t *testing.T) {
		d := newTestDriver(t)
		ptr, err := d.Alloc(32)
		require.NoError(t, err)
		defer d.Free(ptr)
		require.NoError(t, d.MemcpyH2D(ptr, bytes.Repeat([]byte{0x11}, 32)))
		require.NoError(t, d.ZeroBuffer(ptr, 32))
		got := make([]byte, 32)
		require.NoError(t, d.MemcpyD2H(got, ptr))
		assert.Equal(t, make([]byte, 32), got)
	})
}

func TestUnregisterDefaultStream(t *testing.T) {
	t.Run("removes only the default stream of the given queue", func(t *testing.T) {
		isolateStreams(t)
		def := &MetalStream{queue: 5, isDefault: true}
		other := &MetalStream{queue: 6}
		registerStream(def)
		registerStream(other)
		unregisterDefaultStream(6)
		assert.Same(t, def, LookupMetalStream(nil))
		unregisterDefaultStream(5)
		assert.Nil(t, LookupMetalStream(nil))
		assert.Same(t, other, LookupMetalStream(fakeStream{handle: 6}))
	})
}

// icbBumpMSL increments out[0] without atomics, so the only way the final value
// can be the command count is that every command ran exactly once AND saw its
// predecessor's write -- which is what has to keep holding when the replay is
// cut across several command buffers.
const icbBumpMSL = `
#include <metal_stdlib>
using namespace metal;
kernel void icb_bump(device int* out [[buffer(0)]]) { out[0] = out[0] + 1; }
`

// newBumpChainICB records n dispatches of icb_bump into one ICB, each with the
// barrier on itself (the consumer), which is the placement CompileProgram uses.
func newBumpChainICB(t *testing.T, d *Driver, n int) icbFixture {
	t.Helper()
	ml := NewMSLKernelLoader()
	require.NoError(t, ml.Init())
	lib, err := ml.CompileLibrary(d.device, icbBumpMSL)
	require.NoError(t, err)
	pso, err := ml.CreatePipelineState(d.device, lib, "icb_bump")
	require.NoError(t, err)
	icb, err := d.NewPlannedCommandBuffer(n)
	if err != nil {
		t.Skipf("indirect command buffers unsupported: %v", err)
	}
	t.Cleanup(func() {
		if m, ok := icb.(MetalIndirectCommandBuffer); ok {
			m.Release()
		}
	})
	out, err := d.Alloc(16)
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(out) })
	// A fresh allocation reads as zero (newICBFixture's callers rely on the same
	// thing), so the chain counts up from 0 without needing a memset.
	require.Zero(t, readInt32(t, d, out))

	for i := 0; i < n; i++ {
		cmd := icb.CommandAtIndex(i)
		cmd.SetComputePipelineState(MetalFunction{handle: pso, maxThreads: 1})
		cmd.SetKernelBuffer(out, 0, 0)
		cmd.ConcurrentDispatchThreadgroups([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1})
		cmd.SetBarrier()
	}
	return icbFixture{ICB: icb, Out: out, PSO: pso}
}

// replayChain replays a bump chain of `commands` commands on a fresh driver and
// returns the counter it computed and how many command buffers it took. A
// positive perSubmit sizes the program's submission bound before the replay; 0
// leaves the bound to start where a program's first replay does.
func replayChain(t *testing.T, commands, perSubmit int) (int32, uint64) {
	t.Helper()
	d := newTestDriver(t)
	f := newBumpChainICB(t, d, commands)
	t.Cleanup(func() { forgetBound(f.ICB.Handle()) })
	if perSubmit > 0 {
		boundFor(f.ICB.Handle()).max = perSubmit
	}
	s := newTestStream(t, d)
	ms := LookupMetalStream(s)
	require.NotNil(t, ms)
	before := ms.submitted

	require.NoError(t, d.ExecutePlannedBulk(f.ICB, commands, s, []backend.DevicePtr{f.Out}))
	require.NoError(t, d.CommitDeferred(s))
	require.NoError(t, d.SynchronizeDevice())
	return readInt32(t, d, f.Out), ms.submitted - before
}

// TestMetalStream_encodeICBRange is the regression test for the GPU hang
// icbSubmitBound.go describes: a replay longer than the submission bound has to
// be cut into several command buffers, and cutting it must not change what it
// computes.
func TestMetalStream_encodeICBRange(t *testing.T) {
	const commands = 200

	t.Run("a long replay spans several command buffers and still counts every command", func(t *testing.T) {
		got, buffers := replayChain(t, commands, 0)
		assert.Equal(t, int32(commands), got)
		assert.Greater(t, buffers, uint64(1),
			"%d commands at a bound of %d have to span more than one command buffer -- one buffer holding the whole program is the hang this guards",
			commands, ICB_SUBMIT_INITIAL_COMMANDS)
	})

	t.Run("one command per buffer computes the same answer", func(t *testing.T) {
		got, buffers := replayChain(t, commands, 1)
		assert.Equal(t, int32(commands), got)
		assert.Equal(t, uint64(commands), buffers)
	})

	t.Run("the whole range in one buffer computes the same answer", func(t *testing.T) {
		got, buffers := replayChain(t, commands, commands)
		assert.Equal(t, int32(commands), got)
		assert.Equal(t, uint64(1), buffers)
	})

	t.Run("the encoder is labelled with the range it replays", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)

		ms.mu.Lock()
		err := ms.encodeICBRange(f.ICB, 0, 1, []backend.DevicePtr{f.Out}, nil)
		assert.Zero(t, ms.activeEncoder, "the encoder is ended after the range")
		assert.NotZero(t, ms.activeCmdBuf)
		ms.mu.Unlock()
		require.NoError(t, err)
		assert.Equal(t, int32(7), execAndRead(t, d, s, f))
	})
}

func TestMetalStream_commitActiveLocked(t *testing.T) {
	t.Run("nothing open is nothing to commit", func(t *testing.T) {
		ms := &MetalStream{}
		ms.commitActiveLocked()
		assert.Empty(t, ms.pending)
		assert.Zero(t, ms.submitted)
	})

	t.Run("ends the encoder, commits the buffer and tracks it", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)

		ms.mu.Lock()
		require.NoError(t, ms.encodeICBRange(f.ICB, 0, 1, []backend.DevicePtr{f.Out}, nil))
		buf := ms.activeCmdBuf
		ms.commitActiveLocked()
		ms.mu.Unlock()

		assert.Zero(t, ms.activeEncoder)
		assert.Zero(t, ms.activeCmdBuf)
		assert.Equal(t, uintptr(buf), ms.lastCmdBuf)
		assert.Equal(t, uint64(1), ms.submitted)
		require.NoError(t, d.SynchronizeDevice())
		assert.Equal(t, int32(7), readInt32(t, d, f.Out))
	})
}

func TestMetalStream_trackCommittedFor(t *testing.T) {
	t.Run("zero buffer is ignored", func(t *testing.T) {
		ms := &MetalStream{}
		ms.trackCommittedFor(0, &submitBound{}, 7)
		assert.Empty(t, ms.pending)
		assert.Zero(t, ms.submitted)
	})

	t.Run("queues the buffer with the bound that sized it", func(t *testing.T) {
		b := &submitBound{}
		ms := &MetalStream{}
		ms.trackCommittedFor(11, b, 7)
		assert.Equal(t, []pendingCmdBuf{{buf: 11, bound: b, cmds: 7}}, ms.pending)
		assert.Equal(t, uint64(1), ms.submitted)
		assert.Equal(t, uintptr(11), ms.lastCmdBuf)
	})

	t.Run("a buffer from no ICB replay is queued without a bound", func(t *testing.T) {
		ms := &MetalStream{}
		ms.trackCommittedFor(11, nil, 0)
		assert.Equal(t, []pendingCmdBuf{{buf: 11}}, ms.pending)
	})
}

func TestMetalDevicePtr_Bytes(t *testing.T) {
	t.Run("is nil without a buffer", func(t *testing.T) {
		assert.Nil(t, MetalDevicePtr{size: 16}.Bytes())
		assert.Nil(t, MetalDevicePtr{buffer: 1}.Bytes(), "a zero-sized range has no bytes")
	})

	t.Run("is the host-visible slice of the allocation", func(t *testing.T) {
		d := newTestDriver(t)
		p, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(p)
		b := p.(MetalDevicePtr).Bytes()
		require.Len(t, b, 64)

		// Written on the host, read back through the driver: the same unified
		// memory, which is what lets the expert store fill in place.
		for i := range b {
			b[i] = byte(i)
		}
		host := make([]byte, 64)
		require.NoError(t, d.MemcpyD2H(host, p))
		assert.Equal(t, b, host)
	})

	t.Run("is the sub-range of an offset pointer", func(t *testing.T) {
		d := newTestDriver(t)
		p, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(p)
		whole := p.(MetalDevicePtr).Bytes()
		for i := range whole {
			whole[i] = byte(i)
		}
		part := p.Offset(16, 8).(MetalDevicePtr).Bytes()
		assert.Equal(t, []byte{16, 17, 18, 19, 20, 21, 22, 23}, part)
	})
}

func TestAddResidentBuffers(t *testing.T) {
	t.Run("registers the Metal buffers of the pointers", func(t *testing.T) {
		isolateResident(t)
		AddResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11}, MetalDevicePtr{buffer: 22}})
		assert.Len(t, residentSet, 2)
	})

	t.Run("ignores what has no buffer to make resident", func(t *testing.T) {
		isolateResident(t)
		AddResidentBuffers(nil)
		AddResidentBuffers([]backend.DevicePtr{MetalDevicePtr{}, fakeDevicePtr{addr: 1}})
		assert.Empty(t, residentSet)
	})

	t.Run("registering a buffer twice registers it once", func(t *testing.T) {
		isolateResident(t)
		AddResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11}})
		AddResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11, offset: 64}})
		assert.Len(t, residentSet, 1)
	})
}

func TestRemoveResidentBuffers(t *testing.T) {
	t.Run("drops a registered buffer", func(t *testing.T) {
		isolateResident(t)
		p := MetalDevicePtr{buffer: 11}
		AddResidentBuffers([]backend.DevicePtr{p})
		RemoveResidentBuffers([]backend.DevicePtr{p})
		assert.Empty(t, residentSet)
	})

	t.Run("a buffer that was never registered is no error", func(t *testing.T) {
		isolateResident(t)
		assert.NotPanics(t, func() {
			RemoveResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11}, fakeDevicePtr{addr: 1}, nil})
		})
	})
}

func TestUseResidentBuffers(t *testing.T) {
	t.Run("a zero encoder is ignored", func(t *testing.T) {
		isolateResident(t)
		AddResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11}})
		assert.NotPanics(t, func() { UseResidentBuffers(0) })
	})

	t.Run("marks every registered buffer used on the encoder", func(t *testing.T) {
		d := newTestDriver(t)
		isolateResident(t)
		p, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(p)
		AddResidentBuffers([]backend.DevicePtr{p})

		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		enc := newICBEncoder(buf)
		require.NotZero(t, enc)
		assert.NotPanics(t, func() { UseResidentBuffers(enc) })
		send0(enc, selEndEncoding)
		commitAndWait(buf)
	})

	t.Run("nothing registered is nothing to mark", func(t *testing.T) {
		isolateResident(t)
		assert.NotPanics(t, func() { UseResidentBuffers(1) }, "no buffer means the encoder is never messaged")
	})
}

func TestDriver_AddResidentBuffers(t *testing.T) {
	t.Run("registers through the driver", func(t *testing.T) {
		isolateResident(t)
		NewDriver().AddResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11}})
		assert.Len(t, residentSet, 1)
	})
}

func TestDriver_RemoveResidentBuffers(t *testing.T) {
	t.Run("drops through the driver", func(t *testing.T) {
		isolateResident(t)
		d := NewDriver()
		d.AddResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11}})
		d.RemoveResidentBuffers([]backend.DevicePtr{MetalDevicePtr{buffer: 11}})
		assert.Empty(t, residentSet)
	})
}
