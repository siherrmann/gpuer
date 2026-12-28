package cuda

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStreamHandle(t *testing.T) {
	t.Run("is the raw handle of the stream, zero for none", func(t *testing.T) {
		assert.Equal(t, uintptr(0), streamHandle(nil))
		assert.Equal(t, uintptr(0), streamHandle(CudaStream{}))
		assert.Equal(t, uintptr(0x33), streamHandle(CudaStream{handle: 0x33}))
	})
}

func TestDriver_PinHost(t *testing.T) {
	t.Run("registers a range once and remembers its device address", func(t *testing.T) {
		installFakeCuda(t)
		regs, _ := installFakeExtras(t)
		d := NewDriver()
		buf := make([]byte, 4096)
		require.NoError(t, d.PinHost(buf))
		require.NoError(t, d.PinHost(buf), "idempotent")
		assert.Len(t, *regs, 1)
		assert.Equal(t, uintptr(unsafe.Pointer(&buf[0]))+0x100, d.pinned[unsafe.Pointer(&buf[0])])
	})
	t.Run("empty buffer is a no-op", func(t *testing.T) {
		installFakeCuda(t)
		regs, _ := installFakeExtras(t)
		d := NewDriver()
		assert.NoError(t, d.PinHost(nil))
		assert.Empty(t, *regs)
	})
	t.Run("retries read-only when the first registration fails", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		var flags []uint32
		CuMemHostRegister = func(p unsafe.Pointer, n uintptr, fl uint32) int {
			flags = append(flags, fl)
			if len(flags) == 1 {
				return 1
			}
			return 0
		}
		require.NoError(t, NewDriver().PinHost(make([]byte, 8)))
		assert.Equal(t, []uint32{3, 11}, flags)
	})
	t.Run("both attempts failing is an error", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemHostRegister = func(p unsafe.Pointer, n uintptr, fl uint32) int { return 7 }
		d := NewDriver()
		err := d.PinHost(make([]byte, 3<<20))
		assert.ErrorContains(t, err, "cuMemHostRegister(3 MB) failed: code 7")
		assert.Empty(t, d.pinned)
	})
	t.Run("missing entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemHostRegister = nil
		assert.ErrorIs(t, NewDriver().PinHost(make([]byte, 8)), errNoExtra)
	})
	t.Run("works without cuMemHostGetDevicePointer", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemHostGetDevicePointer = nil
		d := NewDriver()
		buf := make([]byte, 8)
		require.NoError(t, d.PinHost(buf))
		assert.Equal(t, uintptr(0), d.pinned[unsafe.Pointer(&buf[0])])
	})
}

func TestDriver_unpinAll(t *testing.T) {
	t.Run("unregisters every pinned range", func(t *testing.T) {
		installFakeCuda(t)
		regs, _ := installFakeExtras(t)
		d := NewDriver()
		require.NoError(t, d.PinHost(make([]byte, 8)))
		require.NoError(t, d.PinHost(make([]byte, 8)))
		d.unpinAll()
		assert.Empty(t, *regs)
		assert.Nil(t, d.pinned)
	})
	t.Run("missing cuMemHostUnregister still clears the table", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		d := NewDriver()
		require.NoError(t, d.PinHost(make([]byte, 8)))
		CuMemHostUnregister = nil
		assert.NotPanics(t, d.unpinAll)
		assert.Nil(t, d.pinned)
	})
}

func TestDriver_HostDevicePtr(t *testing.T) {
	t.Run("returns the device address of a pinned range", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		d := NewDriver()
		buf := make([]byte, 4096)
		require.NoError(t, d.PinHost(buf))
		dp, ok := d.HostDevicePtr(buf)
		require.True(t, ok)
		assert.Equal(t, uintptr(unsafe.Pointer(&buf[0]))+0x100, dp.Uintptr())
		assert.Equal(t, int64(4096), dp.Size())
	})
	t.Run("never pinned", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		_, ok := NewDriver().HostDevicePtr(make([]byte, 8))
		assert.False(t, ok)
	})
	t.Run("empty buffer", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		_, ok := NewDriver().HostDevicePtr(nil)
		assert.False(t, ok)
	})
}

func TestDriver_NewEvent(t *testing.T) {
	t.Run("creates an event", func(t *testing.T) {
		installFakeCuda(t)
		_, evs := installFakeExtras(t)
		ev, err := NewDriver().NewEvent()
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x8000), ev)
		assert.Equal(t, []string{"create"}, *evs)
	})
	t.Run("failure", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventCreate = func(ev *uintptr, flags uint32) int { return 2 }
		ev, err := NewDriver().NewEvent()
		assert.ErrorContains(t, err, "cuEventCreate failed: code 2")
		assert.Equal(t, uintptr(0), ev)
	})
	t.Run("missing entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventCreate = nil
		_, err := NewDriver().NewEvent()
		assert.ErrorIs(t, err, errNoExtra)
	})
}

func TestDriver_DestroyEvent(t *testing.T) {
	t.Run("destroys a real event", func(t *testing.T) {
		installFakeCuda(t)
		_, evs := installFakeExtras(t)
		NewDriver().DestroyEvent(0x8000)
		assert.Equal(t, []string{"destroy"}, *evs)
	})
	t.Run("zero event is ignored", func(t *testing.T) {
		installFakeCuda(t)
		_, evs := installFakeExtras(t)
		NewDriver().DestroyEvent(0)
		assert.Empty(t, *evs)
	})
	t.Run("missing entry point is ignored", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventDestroy = nil
		assert.NotPanics(t, func() { NewDriver().DestroyEvent(1) })
	})
}

func TestDriver_RecordEvent(t *testing.T) {
	t.Run("records on a stream and on the default stream", func(t *testing.T) {
		installFakeCuda(t)
		_, evs := installFakeExtras(t)
		d := NewDriver()
		assert.NoError(t, d.RecordEvent(1, CudaStream{handle: 2}))
		assert.NoError(t, d.RecordEvent(1, nil))
		assert.Equal(t, []string{"record", "record"}, *evs)
	})
	t.Run("failure", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventRecord = func(ev, s uintptr) int { return 3 }
		assert.ErrorContains(t, NewDriver().RecordEvent(1, nil), "cuEventRecord failed: code 3")
	})
	t.Run("missing entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventRecord = nil
		assert.ErrorIs(t, NewDriver().RecordEvent(1, nil), errNoExtra)
	})
}

func TestDriver_StreamWaitEvent(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		installFakeCuda(t)
		_, evs := installFakeExtras(t)
		assert.NoError(t, NewDriver().StreamWaitEvent(CudaStream{handle: 2}, 1))
		assert.Equal(t, []string{"wait"}, *evs)
	})
	t.Run("failure", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuStreamWaitEvent = func(s, ev uintptr, fl uint32) int { return 4 }
		assert.ErrorContains(t, NewDriver().StreamWaitEvent(nil, 1), "cuStreamWaitEvent failed: code 4")
	})
	t.Run("missing entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuStreamWaitEvent = nil
		assert.ErrorIs(t, NewDriver().StreamWaitEvent(nil, 1), errNoExtra)
	})
}

func TestDriver_EventSynchronize(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		installFakeCuda(t)
		_, evs := installFakeExtras(t)
		assert.NoError(t, NewDriver().EventSynchronize(1))
		assert.Equal(t, []string{"sync"}, *evs)
	})
	t.Run("failure", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventSynchronize = func(ev uintptr) int { return 5 }
		assert.ErrorContains(t, NewDriver().EventSynchronize(1), "cuEventSynchronize failed: code 5")
	})
	t.Run("missing entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventSynchronize = nil
		assert.ErrorIs(t, NewDriver().EventSynchronize(1), errNoExtra)
	})
}

func TestDriver_SynchronizeStream(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		installFakeCuda(t)
		assert.NoError(t, NewDriver().SynchronizeStream(CudaStream{handle: 3}))
		assert.NoError(t, NewDriver().SynchronizeStream(nil))
	})
	t.Run("failure", func(t *testing.T) {
		installFakeCuda(t)
		CuStreamSynchronize = func(s uintptr) int { return 6 }
		assert.ErrorContains(t, NewDriver().SynchronizeStream(nil), "cuStreamSynchronize failed: code 6")
	})
	t.Run("missing entry point", func(t *testing.T) {
		installFakeCuda(t)
		CuStreamSynchronize = nil
		assert.ErrorIs(t, NewDriver().SynchronizeStream(nil), errNoExtra)
	})
}

func TestDriver_EventElapsedMs(t *testing.T) {
	t.Run("returns the elapsed time", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		ms, err := NewDriver().EventElapsedMs(1, 2)
		require.NoError(t, err)
		assert.Equal(t, float32(1.5), ms)
	})
	t.Run("failure", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventElapsedTime = func(ms *float32, a, b uintptr) int { return 8 }
		ms, err := NewDriver().EventElapsedMs(1, 2)
		assert.ErrorContains(t, err, "cuEventElapsedTime failed: code 8")
		assert.Equal(t, float32(0), ms)
	})
	t.Run("missing entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuEventElapsedTime = nil
		_, err := NewDriver().EventElapsedMs(1, 2)
		assert.ErrorIs(t, err, errNoExtra)
	})
}

func TestDriver_FreeMemory(t *testing.T) {
	t.Run("reports free and total bytes", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		free, total := NewDriver().FreeMemory()
		assert.Equal(t, int64(3<<30), free)
		assert.Equal(t, int64(8<<30), total)
	})
	t.Run("zero on error", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemGetInfo = func(free, total *uintptr) int { return 1 }
		free, total := NewDriver().FreeMemory()
		assert.Zero(t, free+total)
	})
	t.Run("zero without the entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemGetInfo = nil
		free, total := NewDriver().FreeMemory()
		assert.Zero(t, free+total)
	})
}

func TestDriver_AllocatedMemory(t *testing.T) {
	t.Run("reports total minus free", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		assert.Equal(t, int64(5<<30), NewDriver().AllocatedMemory())
	})
	t.Run("zero without the entry point", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemGetInfo = nil
		assert.Zero(t, NewDriver().AllocatedMemory())
	})
}

func TestDriver_AllocPinned(t *testing.T) {
	t.Run("returns a slice with the mapped device address", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		d := NewDriver()
		host, dev, err := d.AllocPinned(1 << 12)
		require.NoError(t, err)
		assert.Len(t, host, 1<<12)
		assert.Equal(t, uintptr(unsafe.Pointer(&host[0]))+0x100, dev.Uintptr())
		assert.Equal(t, int64(1<<12), dev.Size())
		assert.Len(t, d.hostAllocs, 1)
	})
	t.Run("falls back to the host address without a device pointer", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemHostGetDevicePointer = nil
		host, dev, err := NewDriver().AllocPinned(16)
		require.NoError(t, err)
		assert.Equal(t, uintptr(unsafe.Pointer(&host[0])), dev.Uintptr())
	})
	t.Run("non-positive size", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		for _, n := range []int64{0, -4} {
			_, _, err := NewDriver().AllocPinned(n)
			assert.ErrorContains(t, err, "AllocPinned: size")
		}
	})
	t.Run("allocation failure", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemHostAlloc = func(pp *unsafe.Pointer, n uintptr, fl uint32) int { return 9 }
		_, _, err := NewDriver().AllocPinned(2 << 20)
		assert.ErrorContains(t, err, "cuMemHostAlloc(2 MB) failed: code 9")
	})
	t.Run("missing entry points", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		CuMemHostAlloc = nil
		_, _, err := NewDriver().AllocPinned(8)
		assert.ErrorIs(t, err, errNoExtra)
	})
}

func TestDriver_PinnedBytes(t *testing.T) {
	t.Run("counts what is allocated until it is freed", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		d := NewDriver()
		before := d.PinnedBytes()
		b, _, err := d.AllocPinned(4096)
		require.NoError(t, err)
		assert.Equal(t, before+4096, d.PinnedBytes())
		require.NoError(t, d.FreePinned(b))
		assert.Equal(t, before, d.PinnedBytes())
	})
	t.Run("a refused allocation counts nothing", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		d := NewDriver()
		before := d.PinnedBytes()
		_, _, err := d.AllocPinned(0)
		require.Error(t, err)
		assert.Equal(t, before, d.PinnedBytes())
	})
}

func TestDriver_FreePinned(t *testing.T) {
	t.Run("releases once and is idempotent", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		freed := 0
		CuMemFreeHost = func(p unsafe.Pointer) int { freed++; return 0 }
		d := NewDriver()
		host, _, err := d.AllocPinned(1 << 12)
		require.NoError(t, err)
		require.NoError(t, d.FreePinned(host))
		assert.NoError(t, d.FreePinned(host))
		assert.Equal(t, 1, freed)
	})
	t.Run("empty buffer", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		assert.NoError(t, NewDriver().FreePinned(nil))
	})
	t.Run("driver failure", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		d := NewDriver()
		host, _, err := d.AllocPinned(16)
		require.NoError(t, err)
		CuMemFreeHost = func(p unsafe.Pointer) int { return 5 }
		assert.ErrorContains(t, d.FreePinned(host), "cuMemFreeHost failed: code 5")
	})
}

func TestDriver_freeAllPinnedAllocs(t *testing.T) {
	t.Run("frees outstanding allocations so a later FreePinned is a no-op", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		freed := 0
		CuMemFreeHost = func(p unsafe.Pointer) int { freed++; return 0 }
		d := NewDriver()
		host, _, err := d.AllocPinned(64)
		require.NoError(t, err)
		_, _, err = d.AllocPinned(64)
		require.NoError(t, err)
		d.freeAllPinnedAllocs()
		assert.Equal(t, 2, freed)
		assert.Nil(t, d.hostAllocs)
		assert.NoError(t, d.FreePinned(host))
		assert.Equal(t, 2, freed)
	})
	t.Run("missing cuMemFreeHost still clears the table", func(t *testing.T) {
		installFakeCuda(t)
		installFakeExtras(t)
		d := NewDriver()
		_, _, err := d.AllocPinned(8)
		require.NoError(t, err)
		CuMemFreeHost = nil
		assert.NotPanics(t, d.freeAllPinnedAllocs)
		assert.Nil(t, d.hostAllocs)
	})
}
