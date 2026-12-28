package rocm

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDriver_PinHost(t *testing.T) {
	t.Run("registers a host range once and remembers its device address", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.hostVA = 0x5000
		buf := make([]byte, 64)
		require.NoError(t, d.PinHost(buf))
		require.NoError(t, d.PinHost(buf))
		assert.Equal(t, 1, f.count("HipHostRegister"), "a pinned range is registered only once")
		assert.Equal(t, []uint32{1}, f.flags)
		assert.Equal(t, uintptr(0x5000), d.pinned[unsafe.Pointer(&buf[0])])
	})
	t.Run("empty buffer is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.PinHost(nil))
		assert.NoError(t, d.PinHost([]byte{}))
		assert.Equal(t, 0, f.count("HipHostRegister"))
		assert.Empty(t, d.pinned)
	})
	t.Run("missing HipHostRegister", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipHostRegister = nil
		assert.ErrorContains(t, d.PinHost(make([]byte, 8)), "hipHostRegister unavailable")
	})
	t.Run("retries read-only when the portable registration fails", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.failOnce["HipHostRegister"] = 1
		require.NoError(t, d.PinHost(make([]byte, 8)))
		assert.Equal(t, []uint32{1, 9}, f.flags)
		assert.Len(t, d.pinned, 1)
	})
	t.Run("both attempts failing is an error and nothing is recorded", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipHostRegister"] = 7
		err := d.PinHost(make([]byte, 3<<20))
		assert.ErrorContains(t, err, "hipHostRegister(3 MB) failed: code 7")
		assert.Empty(t, d.pinned)
	})
	t.Run("works without HipHostGetDevicePointer", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipHostGetDevicePointer = nil
		buf := make([]byte, 8)
		require.NoError(t, d.PinHost(buf))
		assert.Equal(t, uintptr(0), d.pinned[unsafe.Pointer(&buf[0])])
	})
}

func TestDriver_unpinAll(t *testing.T) {
	t.Run("unregisters low ranges and leaks ranges at or above 4 GiB", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		low, high := make([]byte, 8), make([]byte, 8)
		f.hostVA = 0x1000
		require.NoError(t, d.PinHost(low))
		f.hostVA = uintptr(1) << 32
		require.NoError(t, d.PinHost(high))
		leakedPins = nil

		d.unpinAll()
		assert.Equal(t, 1, f.count("HipHostUnregister"))
		require.Len(t, leakedPins, 1)
		assert.Equal(t, unsafe.Pointer(&high[0]), leakedPins[0])
		assert.Nil(t, d.pinned)
	})
	t.Run("a second call has nothing left to do", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		require.NoError(t, d.PinHost(make([]byte, 8)))
		d.unpinAll()
		d.unpinAll()
		assert.Equal(t, 1, f.count("HipHostUnregister"))
	})
	t.Run("missing HipHostUnregister still clears the pin table", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		require.NoError(t, d.PinHost(make([]byte, 8)))
		HipHostUnregister = nil
		assert.NotPanics(t, d.unpinAll)
		assert.Nil(t, d.pinned)
	})
	t.Run("no pins is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		d.unpinAll()
		assert.Equal(t, 0, f.count("HipHostUnregister"))
	})
}

func TestDriver_NewEvent(t *testing.T) {
	t.Run("creates distinct events", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		a, err := d.NewEvent()
		require.NoError(t, err)
		b, err := d.NewEvent()
		require.NoError(t, err)
		assert.NotZero(t, a)
		assert.NotEqual(t, a, b)
	})
	t.Run("failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipEventCreate"] = 2
		ev, err := d.NewEvent()
		assert.ErrorContains(t, err, "hipEventCreate failed: code 2")
		assert.Equal(t, uintptr(0), ev)
	})
}

func TestDriver_DestroyEvent(t *testing.T) {
	t.Run("destroys a real event", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		d.DestroyEvent(0x42)
		assert.Equal(t, 1, f.count("HipEventDestroy"))
	})
	t.Run("zero event is ignored", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		d.DestroyEvent(0)
		assert.Equal(t, 0, f.count("HipEventDestroy"))
	})
}

func TestStreamHandle(t *testing.T) {
	t.Run("is the raw handle of the stream, zero for none", func(t *testing.T) {
		assert.Equal(t, uintptr(0), streamHandle(nil))
		assert.Equal(t, uintptr(0), streamHandle(RocmStream{}))
		assert.Equal(t, uintptr(0x33), streamHandle(RocmStream{handle: 0x33}))
	})
}

func TestDriver_RecordEvent(t *testing.T) {
	t.Run("records on a stream and on the default stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.RecordEvent(1, RocmStream{handle: 2}))
		assert.NoError(t, d.RecordEvent(1, nil))
		assert.Equal(t, 2, f.count("HipEventRecord"))
	})
	t.Run("failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipEventRecord"] = 3
		assert.ErrorContains(t, d.RecordEvent(1, nil), "hipEventRecord failed: code 3")
	})
}

func TestDriver_StreamWaitEvent(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.StreamWaitEvent(RocmStream{handle: 2}, 1))
		assert.NoError(t, d.StreamWaitEvent(nil, 1))
		assert.Equal(t, 2, f.count("HipStreamWaitEvent"))
	})
	t.Run("failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipStreamWaitEvent"] = 4
		assert.ErrorContains(t, d.StreamWaitEvent(nil, 1), "hipStreamWaitEvent failed: code 4")
	})
}

func TestDriver_EventSynchronize(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.EventSynchronize(1))
		assert.Equal(t, 1, f.count("HipEventSynchronize"))
	})
	t.Run("failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipEventSynchronize"] = 5
		assert.ErrorContains(t, d.EventSynchronize(1), "hipEventSynchronize failed: code 5")
	})
}

func TestDriver_SynchronizeStream(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.SynchronizeStream(RocmStream{handle: 3}))
		assert.NoError(t, d.SynchronizeStream(nil))
		assert.Equal(t, 2, f.count("HipStreamSynchronize"))
	})
	t.Run("failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipStreamSynchronize"] = 6
		assert.ErrorContains(t, d.SynchronizeStream(nil), "hipStreamSynchronize failed: code 6")
	})
}

func TestDriver_FreeMemory(t *testing.T) {
	t.Run("reports free and total bytes", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		free, total := d.FreeMemory()
		assert.Equal(t, int64(1000), free)
		assert.Equal(t, int64(4000), total)
	})
	t.Run("zero without the symbol", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipMemGetInfo = nil
		free, total := d.FreeMemory()
		assert.Equal(t, int64(0), free)
		assert.Equal(t, int64(0), total)
	})
	t.Run("zero on error", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipMemGetInfo"] = 1
		free, total := d.FreeMemory()
		assert.Equal(t, int64(0), free)
		assert.Equal(t, int64(0), total)
	})
}

func TestDriver_AllocatedMemory(t *testing.T) {
	t.Run("reports total minus free", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		assert.Equal(t, int64(3000), d.AllocatedMemory())
	})
	t.Run("zero without the symbol", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipMemGetInfo = nil
		assert.Equal(t, int64(0), d.AllocatedMemory())
	})
}

func TestDriver_EventElapsedMs(t *testing.T) {
	t.Run("returns the elapsed time", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.eventMs = 3.25
		ms, err := d.EventElapsedMs(1, 2)
		require.NoError(t, err)
		assert.Equal(t, float32(3.25), ms)
	})
	t.Run("failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipEventElapsedTime"] = 8
		ms, err := d.EventElapsedMs(1, 2)
		assert.ErrorContains(t, err, "hipEventElapsedTime failed: code 8")
		assert.Equal(t, float32(0), ms)
	})
}

func TestDriver_HostDevicePtr(t *testing.T) {
	t.Run("returns the device address of a pinned range", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.hostVA = 0x7000
		buf := make([]byte, 32)
		require.NoError(t, d.PinHost(buf))
		ptr, ok := d.HostDevicePtr(buf)
		require.True(t, ok)
		assert.Equal(t, uintptr(0x7000), ptr.Uintptr())
		assert.Equal(t, int64(32), ptr.Size())
	})
	t.Run("never pinned", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		ptr, ok := d.HostDevicePtr(make([]byte, 8))
		assert.False(t, ok)
		assert.Nil(t, ptr)
	})
	t.Run("pinned without a device address", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		buf := make([]byte, 8)
		require.NoError(t, d.PinHost(buf))
		_, ok := d.HostDevicePtr(buf)
		assert.False(t, ok)
	})
	t.Run("empty buffer", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		ptr, ok := d.HostDevicePtr(nil)
		assert.False(t, ok)
		assert.Nil(t, ptr)
	})
}

func TestDriver_AllocPinned(t *testing.T) {
	t.Run("returns a writable slice with the mapped device address", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.hostVA = 0x9000
		b, ptr, err := d.AllocPinned(64)
		require.NoError(t, err)
		require.Len(t, b, 64)
		assert.Equal(t, uintptr(0x9000), ptr.Uintptr())
		assert.Equal(t, int64(64), ptr.Size())
		assert.Len(t, d.hostAllocs, 1)
	})
	t.Run("falls back to the host address without a device pointer", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		b, ptr, err := d.AllocPinned(16)
		require.NoError(t, err)
		assert.Equal(t, uintptr(unsafe.Pointer(&b[0])), ptr.Uintptr())
	})
	t.Run("non-positive size", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		for _, n := range []int64{0, -4} {
			_, _, err := d.AllocPinned(n)
			assert.ErrorContains(t, err, "AllocPinned: size")
		}
		assert.Equal(t, 0, f.count("HipHostMalloc"))
	})
	t.Run("missing symbols", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipHostMalloc = nil
		_, _, err := d.AllocPinned(8)
		assert.ErrorContains(t, err, "hipHostMalloc unavailable")
	})
	t.Run("allocation failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipHostMalloc"] = 9
		_, _, err := d.AllocPinned(2 << 20)
		assert.ErrorContains(t, err, "hipHostMalloc(2 MB) failed: code 9")
		assert.Empty(t, d.hostAllocs)
	})
}

func TestDriver_PinnedBytes(t *testing.T) {
	t.Run("counts what is allocated until it is freed", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		before := d.PinnedBytes()
		b, _, err := d.AllocPinned(4096)
		require.NoError(t, err)
		assert.Equal(t, before+4096, d.PinnedBytes())
		require.NoError(t, d.FreePinned(b))
		assert.Equal(t, before, d.PinnedBytes())
	})
	t.Run("a refused allocation counts nothing", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		before := d.PinnedBytes()
		_, _, err := d.AllocPinned(0)
		require.Error(t, err)
		assert.Equal(t, before, d.PinnedBytes())
	})
}

func TestDriver_FreePinned(t *testing.T) {
	t.Run("releases an allocated range once", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		b, _, err := d.AllocPinned(16)
		require.NoError(t, err)
		require.NoError(t, d.FreePinned(b))
		require.NoError(t, d.FreePinned(b))
		assert.Equal(t, 1, f.count("HipHostFree"))
		assert.Empty(t, d.hostAllocs)
	})
	t.Run("unknown range is ignored", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.FreePinned(make([]byte, 8)))
		assert.Equal(t, 0, f.count("HipHostFree"))
	})
	t.Run("empty buffer", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.FreePinned(nil))
		assert.Equal(t, 0, f.count("HipHostFree"))
	})
	t.Run("driver failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		b, _, err := d.AllocPinned(16)
		require.NoError(t, err)
		f.fail["HipHostFree"] = 5
		assert.ErrorContains(t, d.FreePinned(b), "hipHostFree failed: code 5")
	})
}

func TestDriver_freeAllPinnedAllocs(t *testing.T) {
	t.Run("frees every outstanding allocation and clears the table", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		for i := 0; i < 3; i++ {
			_, _, err := d.AllocPinned(8)
			require.NoError(t, err)
		}
		d.freeAllPinnedAllocs()
		assert.Equal(t, 3, f.count("HipHostFree"))
		assert.Nil(t, d.hostAllocs)
	})
	t.Run("nothing allocated", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		d.freeAllPinnedAllocs()
		assert.Equal(t, 0, f.count("HipHostFree"))
	})
}

func TestDriver_streamMade(t *testing.T) {
	t.Run("keeps every stream it made", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		d.streamMade(0x11)
		d.streamMade(0x12)
		assert.Contains(t, d.streams, uintptr(0x11))
		assert.Contains(t, d.streams, uintptr(0x12))
	})
}

func TestDriver_streamKilled(t *testing.T) {
	t.Run("forgets a live stream", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		d.streamMade(0x11)
		assert.True(t, d.streamKilled(0x11))
		assert.NotContains(t, d.streams, uintptr(0x11))
	})
	t.Run("unknown stream", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		assert.False(t, d.streamKilled(0x99))
	})
}

func TestDriver_destroyLiveStreams(t *testing.T) {
	t.Run("destroys every tracked stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		d.streamMade(0x11)
		d.streamMade(0x12)
		d.destroyLiveStreams()
		assert.Equal(t, 2, f.count("HipStreamDestroy"))
		assert.Nil(t, d.streams)
	})
	t.Run("missing HipStreamDestroy still clears the table", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		d.streamMade(0x11)
		HipStreamDestroy = nil
		assert.NotPanics(t, d.destroyLiveStreams)
		assert.Nil(t, d.streams)
	})
}

func TestDriver_MapHost(t *testing.T) {
	t.Run("registers the range mapped and returns its device address", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.hostVA = 0x7000
		host := make([]byte, 4096)
		ptr, err := d.MapHost(host)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x7000), ptr.Uintptr())
		assert.Equal(t, int64(4096), ptr.Size())
		assert.Equal(t, []uint32{3}, f.flags, "portable|mapped")
		assert.Equal(t, unsafe.Pointer(&host[0]), d.mappedHost[0x7000])
	})
	t.Run("an empty range is an error", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		_, err := d.MapHost(nil)
		assert.ErrorContains(t, err, "empty host range")
		assert.Equal(t, 0, f.count("HipHostRegister"))
	})
	t.Run("missing bindings are an error", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipHostGetDevicePointer = nil
		_, err := d.MapHost(make([]byte, 8))
		assert.ErrorContains(t, err, "hipHostRegister unavailable")
	})
	t.Run("a failed registration is an error and nothing is recorded", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipHostRegister"] = 7
		_, err := d.MapHost(make([]byte, 8))
		assert.ErrorContains(t, err, "code 7")
		assert.Empty(t, d.mappedHost)
	})
	t.Run("no device address unregisters the range again", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.hostVA = 0
		_, err := d.MapHost(make([]byte, 8))
		assert.ErrorContains(t, err, "hipHostGetDevicePointer")
		assert.Equal(t, 1, f.count("HipHostUnregister"))
		assert.Empty(t, d.mappedHost)
	})
}

func TestDriver_UnmapHost(t *testing.T) {
	t.Run("unregisters a mapped range once", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.hostVA = 0x7000
		ptr, err := d.MapHost(make([]byte, 64))
		require.NoError(t, err)
		require.NoError(t, d.UnmapHost(ptr))
		assert.Equal(t, 1, f.count("HipHostUnregister"))
		assert.Empty(t, d.mappedHost)
		assert.ErrorContains(t, d.UnmapHost(ptr), "was not mapped")
	})
	t.Run("nil is a no-op", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		assert.NoError(t, d.UnmapHost(nil))
	})
	t.Run("a device allocation is not unregistered", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.ErrorContains(t, d.UnmapHost(RocmDevicePtr{addr: 0x9000, size: 8}), "was not mapped")
		assert.Equal(t, 0, f.count("HipHostUnregister"))
	})
	t.Run("a failed unregistration is an error", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.hostVA = 0x7000
		ptr, err := d.MapHost(make([]byte, 64))
		require.NoError(t, err)
		f.fail["HipHostUnregister"] = 5
		assert.ErrorContains(t, d.UnmapHost(ptr), "code 5")
	})
}
