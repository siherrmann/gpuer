package rocm

import (
	"errors"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestRocmDevicePtr_Uintptr(t *testing.T) {
	t.Run("returns the address", func(t *testing.T) {
		assert.Equal(t, uintptr(0x1000), RocmDevicePtr{addr: 0x1000, size: 64}.Uintptr())
	})
	t.Run("zero value is zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), RocmDevicePtr{}.Uintptr())
	})
}

func TestRocmDevicePtr_Size(t *testing.T) {
	t.Run("returns the size", func(t *testing.T) {
		assert.Equal(t, int64(64), RocmDevicePtr{addr: 0x1000, size: 64}.Size())
	})
	t.Run("zero value is zero", func(t *testing.T) {
		assert.Equal(t, int64(0), RocmDevicePtr{}.Size())
	})
}

func TestRocmDevicePtr_Offset(t *testing.T) {
	ptr := RocmDevicePtr{addr: 0x1000, size: 64}

	t.Run("offset and size are applied", func(t *testing.T) {
		sub := ptr.Offset(16, 32)
		require.NotNil(t, sub)
		assert.Equal(t, int64(32), sub.Size())
		assert.Equal(t, uintptr(0x1010), sub.Uintptr())
	})
	t.Run("zero offset keeps the address", func(t *testing.T) {
		assert.Equal(t, uintptr(0x1000), ptr.Offset(0, 8).Uintptr())
	})
	t.Run("offsets compose", func(t *testing.T) {
		sub := ptr.Offset(8, 32).Offset(8, 16)
		assert.Equal(t, uintptr(0x1010), sub.Uintptr())
		assert.Equal(t, int64(16), sub.Size())
	})
	t.Run("original is unchanged", func(t *testing.T) {
		_ = ptr.Offset(16, 32)
		assert.Equal(t, uintptr(0x1000), ptr.Uintptr())
		assert.Equal(t, int64(64), ptr.Size())
	})
}

func TestRocmDevicePtr_RawPointer(t *testing.T) {
	t.Run("returns the address", func(t *testing.T) {
		assert.Equal(t, uintptr(0x1000), RocmDevicePtr{addr: 0x1000, size: 64}.RawPointer())
	})
	t.Run("zero offset view keeps the address", func(t *testing.T) {
		assert.Equal(t, uintptr(0x2000), RocmDevicePtr{addr: 0x2000}.Offset(0, 1).RawPointer())
	})
}

func TestNewRocmDevicePtr(t *testing.T) {
	t.Run("stores address and size", func(t *testing.T) {
		p := NewRocmDevicePtr(0x1234, 99)
		assert.Equal(t, uintptr(0x1234), p.Uintptr())
		assert.Equal(t, int64(99), p.Size())
		assert.Equal(t, RocmDevicePtr{addr: 0x1234, size: 99}, p)
	})
}

func TestRocmStream_Handle(t *testing.T) {
	t.Run("returns the handle", func(t *testing.T) {
		assert.Equal(t, uintptr(10), RocmStream{handle: 10}.Handle())
	})
	t.Run("zero value is zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), RocmStream{}.Handle())
	})
}

func TestRocmModule_Handle(t *testing.T) {
	t.Run("returns the handle", func(t *testing.T) {
		assert.Equal(t, uintptr(20), RocmModule{handle: 20}.Handle())
	})
	t.Run("zero value is zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), RocmModule{}.Handle())
	})
}

func TestNewRocmModule(t *testing.T) {
	t.Run("stores the handle", func(t *testing.T) {
		m := NewRocmModule(0x77)
		assert.Equal(t, uintptr(0x77), m.Handle())
	})
}

func TestRocmFunction_Handle(t *testing.T) {
	t.Run("returns the handle", func(t *testing.T) {
		assert.Equal(t, uintptr(30), RocmFunction{name: "func", handle: 30}.Handle())
	})
	t.Run("zero value is zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), RocmFunction{}.Handle())
	})
}

func TestNewRocmFunction(t *testing.T) {
	t.Run("stores name and handle", func(t *testing.T) {
		f := NewRocmFunction("kern", 0x55)
		assert.Equal(t, uintptr(0x55), f.Handle())
		assert.Equal(t, "kern", f.name)
	})
}

func TestNewDriver(t *testing.T) {
	t.Run("fresh driver has background QoS and no context", func(t *testing.T) {
		d := NewDriver()
		require.NotNil(t, d)
		assert.Equal(t, backend.QO_S_BACKGROUND, d.qos)
		assert.Equal(t, uintptr(0), d.ctx)
		assert.Nil(t, d.execStream)
		assert.NotSame(t, NewDriver(), d)
	})
}

func TestDriver_Name(t *testing.T) {
	t.Run("is rocm", func(t *testing.T) {
		assert.Equal(t, "rocm", NewDriver().Name())
	})
}

func TestDriver_SetQoS(t *testing.T) {
	t.Run("stores every QoS level", func(t *testing.T) {
		d := NewDriver()
		for _, q := range []backend.GPUQoS{backend.QO_S_HIGH, backend.QO_S_DEFAULT, backend.QO_S_BACKGROUND} {
			d.SetQoS(q)
			assert.Equal(t, q, d.qos)
		}
	})
}

func TestDriver_Init(t *testing.T) {
	t.Run("success selects the device with most CUs and creates a context", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{8, 60, 32}
		f.install(t)
		d := NewDriver()
		require.NoError(t, d.Init())
		assert.Equal(t, int32(1), d.device)
		assert.NotZero(t, d.ctx)
		assert.Equal(t, int32(1), f.devices[0])
	})
	t.Run("symbol loading failure is returned", func(t *testing.T) {
		newFakeHip().install(t)
		LoadErr = errors.New("no hip")
		assert.ErrorContains(t, NewDriver().Init(), "no hip")
	})
	t.Run("HipInit failure", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipInit"] = 1
		assert.ErrorContains(t, NewDriver().Init(), "HipInit failed")
	})
	t.Run("device selection failure", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipDeviceGet"] = 1
		assert.ErrorContains(t, NewDriver().Init(), "HipDeviceGet failed")
	})
	t.Run("HipSetDevice failure", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipSetDevice"] = 1
		assert.ErrorContains(t, NewDriver().Init(), "HipSetDevice failed")
	})
	t.Run("HipSetDevice unavailable is tolerated", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		HipSetDevice = nil
		assert.NoError(t, NewDriver().Init())
	})
	t.Run("HipCtxCreate failure", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipCtxCreate"] = 1
		d := NewDriver()
		assert.ErrorContains(t, d.Init(), "HipCtxCreate failed")
	})
}

func TestDriver_EnsureCurrent(t *testing.T) {
	t.Run("binds the driver device and returns an unlock func", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		d.device = 3
		f.devices = nil
		unlock := d.EnsureCurrent()
		require.NotNil(t, unlock)
		unlock()
		assert.Equal(t, []int32{3}, f.devices)
	})
	t.Run("works without HipSetDevice", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipSetDevice = nil
		unlock := d.ensureCurrent()
		require.NotNil(t, unlock)
		unlock()
	})
}

func TestDriver_Alloc(t *testing.T) {
	t.Run("returns a pointer of the requested size", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, err := d.Alloc(64)
		require.NoError(t, err)
		assert.NotZero(t, p.Uintptr())
		assert.Equal(t, int64(64), p.Size())
		assert.Equal(t, 1, f.count("HipMalloc"))
	})
	t.Run("distinct allocations get distinct addresses", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		a, err := d.Alloc(16)
		require.NoError(t, err)
		b, err := d.Alloc(16)
		require.NoError(t, err)
		assert.NotEqual(t, a.Uintptr(), b.Uintptr())
	})
	t.Run("failure returns a nil pointer and an error", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipMalloc"] = 2
		p, err := d.Alloc(16)
		assert.ErrorContains(t, err, "HipMalloc failed: code 2")
		assert.Nil(t, p)
	})
}

func TestDriver_Free(t *testing.T) {
	t.Run("frees a live pointer", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, err := d.Alloc(8)
		require.NoError(t, err)
		assert.NoError(t, d.Free(p))
		assert.Equal(t, 1, f.count("HipFree"))
	})
	t.Run("nil and zero pointers are no-ops", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.Free(nil))
		assert.NoError(t, d.Free(RocmDevicePtr{}))
		assert.Equal(t, 0, f.count("HipFree"))
	})
	t.Run("failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipFree"] = 5
		assert.ErrorContains(t, d.Free(RocmDevicePtr{addr: 0x10, size: 1}), "HipFree failed: code 5")
	})
}

func TestDriver_PrewarmMemory(t *testing.T) {
	t.Run("never touches the device", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		n := len(f.calls)
		assert.NotPanics(t, func() { d.PrewarmMemory(RocmDevicePtr{addr: 1, size: 1}) })
		assert.NotPanics(t, func() { d.PrewarmMemory(nil) })
		assert.Len(t, f.calls, n, "prewarm must not touch the device")
	})
}

func TestDriver_MemcpyH2D(t *testing.T) {
	t.Run("bytes land in device memory", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		require.NoError(t, d.MemcpyH2D(p, []byte{1, 2, 3, 4}))
		assert.Equal(t, []byte{1, 2, 3, 4}, f.region(p.Uintptr(), 4))
	})
	t.Run("empty source is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.MemcpyH2D(RocmDevicePtr{}, nil))
		assert.Equal(t, 0, f.count("HipMemcpyH2D"))
	})
	t.Run("failure is reported and the capture lock is released", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		f.fail["HipMemcpyH2D"] = 3
		assert.ErrorContains(t, d.MemcpyH2D(p, []byte{1}), "HipMemcpyH2D failed: code 3")
		require.True(t, captureMu.TryLock())
		captureMu.Unlock()
	})
}

func TestDriver_MemcpyH2DAsync(t *testing.T) {
	t.Run("copies with a stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		require.NoError(t, d.MemcpyH2DAsync(p, []byte{9, 8}, RocmStream{handle: 7}))
		assert.Equal(t, []byte{9, 8}, f.region(p.Uintptr(), 2))
	})
	t.Run("nil stream uses the default stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		assert.NoError(t, d.MemcpyH2DAsync(p, []byte{5}, nil))
		assert.Equal(t, 1, f.count("HipMemcpyH2DAsync"))
	})
	t.Run("empty source is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.MemcpyH2DAsync(RocmDevicePtr{}, nil, nil))
		assert.Equal(t, 0, f.count("HipMemcpyH2DAsync"))
	})
	t.Run("failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		f.fail["HipMemcpyH2DAsync"] = 4
		assert.ErrorContains(t, d.MemcpyH2DAsync(p, []byte{1}, nil), "code 4")
	})
}

func TestDriver_MemcpyD2H(t *testing.T) {
	t.Run("round trip through device memory", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		require.NoError(t, d.MemcpyH2D(p, []byte{1, 2, 3, 4, 5, 6, 7, 8}))
		out := make([]byte, 8)
		require.NoError(t, d.MemcpyD2H(out, p))
		assert.Equal(t, []byte{1, 2, 3, 4, 5, 6, 7, 8}, out)
	})
	t.Run("empty destination is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.MemcpyD2H(nil, RocmDevicePtr{}))
		assert.Equal(t, 0, f.count("HipMemcpyD2H"))
	})
	t.Run("failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		f.fail["HipMemcpyD2H"] = 6
		assert.ErrorContains(t, d.MemcpyD2H(make([]byte, 2), p), "code 6")
	})
}

func TestDriver_MemcpyD2HDirect(t *testing.T) {
	t.Run("reads a sub range", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		require.NoError(t, d.MemcpyH2D(p, []byte{1, 2, 3, 4, 5, 6, 7, 8}))
		out := make([]byte, 3)
		require.NoError(t, d.MemcpyD2HDirect(out, p.Offset(2, 3)))
		assert.Equal(t, []byte{3, 4, 5}, out)
	})
	t.Run("empty destination is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.MemcpyD2HDirect([]byte{}, RocmDevicePtr{}))
		assert.Equal(t, 0, f.count("HipMemcpyD2H"))
	})
	t.Run("failure is reported and the capture lock is released", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(8)
		f.fail["HipMemcpyD2H"] = 1
		assert.ErrorContains(t, d.MemcpyD2HDirect(make([]byte, 1), p), "HipMemcpyD2H failed")
		require.True(t, captureMu.TryLock())
		captureMu.Unlock()
	})
}

func TestDriver_MemcpyD2HAsync(t *testing.T) {
	t.Run("copies with and without a stream", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		p, _ := d.Alloc(4)
		require.NoError(t, d.MemcpyH2D(p, []byte{4, 3, 2, 1}))
		out := make([]byte, 4)
		require.NoError(t, d.MemcpyD2HAsync(out, p, RocmStream{handle: 5}))
		assert.Equal(t, []byte{4, 3, 2, 1}, out)
		out2 := make([]byte, 4)
		require.NoError(t, d.MemcpyD2HAsync(out2, p, nil))
		assert.Equal(t, out, out2)
	})
	t.Run("empty destination is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.MemcpyD2HAsync(nil, RocmDevicePtr{}, nil))
		assert.Equal(t, 0, f.count("HipMemcpyD2HAsync"))
	})
	t.Run("failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		p, _ := d.Alloc(4)
		f.fail["HipMemcpyD2HAsync"] = 8
		assert.ErrorContains(t, d.MemcpyD2HAsync(make([]byte, 1), p, nil), "code 8")
	})
}

func TestDriver_MemcpyD2D(t *testing.T) {
	t.Run("copies between offsets", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		a, _ := d.Alloc(8)
		b, _ := d.Alloc(8)
		require.NoError(t, d.MemcpyH2D(a, []byte{1, 2, 3, 4, 5, 6, 7, 8}))
		require.NoError(t, d.MemcpyD2D(b, 4, a, 2, 3))
		out := make([]byte, 8)
		require.NoError(t, d.MemcpyD2H(out, b))
		assert.Equal(t, []byte{0, 0, 0, 0, 3, 4, 5, 0}, out)
	})
	t.Run("zero size is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.MemcpyD2D(RocmDevicePtr{}, 0, RocmDevicePtr{}, 0, 0))
		assert.Equal(t, 0, f.count("HipMemcpyDtoD"))
	})
	t.Run("failure is reported and the capture lock is released", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		a, _ := d.Alloc(8)
		f.fail["HipMemcpyDtoD"] = 9
		assert.ErrorContains(t, d.MemcpyD2D(a, 0, a, 0, 4), "HipMemcpyDtoD failed: code 9")
		require.True(t, captureMu.TryLock())
		captureMu.Unlock()
	})
}

func TestDriver_MemcpyD2DAsync(t *testing.T) {
	t.Run("copies between offsets", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		a, _ := d.Alloc(8)
		b, _ := d.Alloc(8)
		require.NoError(t, d.MemcpyH2D(a, []byte{1, 2, 3, 4, 5, 6, 7, 8}))
		require.NoError(t, d.MemcpyD2DAsync(b, 1, a, 5, 3, RocmStream{handle: 2}))
		out := make([]byte, 8)
		require.NoError(t, d.MemcpyD2H(out, b))
		assert.Equal(t, []byte{0, 6, 7, 8, 0, 0, 0, 0}, out)
	})
	t.Run("nil stream is accepted", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		a, _ := d.Alloc(8)
		assert.NoError(t, d.MemcpyD2DAsync(a, 0, a, 4, 4, nil))
		assert.Equal(t, 1, f.count("HipMemcpyDtoDAsync"))
	})
	t.Run("zero size is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.MemcpyD2DAsync(RocmDevicePtr{}, 0, RocmDevicePtr{}, 0, 0, nil))
		assert.Equal(t, 0, f.count("HipMemcpyDtoDAsync"))
	})
	t.Run("failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		a, _ := d.Alloc(8)
		f.fail["HipMemcpyDtoDAsync"] = 7
		assert.ErrorContains(t, d.MemcpyD2DAsync(a, 0, a, 0, 4, nil), "code 7")
	})
}

func TestDriver_CreateStream(t *testing.T) {
	t.Run("uses the driver QoS", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		var got int32 = 99
		HipDeviceGetStreamPriorityRange = func(l, g *int32) int { *l, *g = 0, -2; return 0 }
		HipStreamCreateWithPriority = func(s *uintptr, fl uint32, p int32) int { got = p; *s = f.handle(); return 0 }
		d.SetQoS(backend.QO_S_HIGH)
		s, err := d.CreateStream()
		require.NoError(t, err)
		assert.NotZero(t, s.Handle())
		assert.Equal(t, int32(-2), got)
	})
	t.Run("plain stream when priorities are unavailable", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		s, err := d.CreateStream()
		require.NoError(t, err)
		assert.NotZero(t, s.Handle())
		assert.Equal(t, 1, f.count("HipStreamCreate"))
	})
	t.Run("failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipStreamCreate"] = 1
		s, err := d.CreateStream()
		assert.Error(t, err)
		assert.Nil(t, s)
	})
}

func TestDriver_CreateStreamWithQoS(t *testing.T) {
	const least, greatest = int32(0), int32(-2)
	setup := func(t *testing.T) (*Driver, *fakeHip, *int32) {
		d, f := newInstalledDriver(t)
		got := new(int32)
		HipDeviceGetStreamPriorityRange = func(l, g *int32) int { *l, *g = least, greatest; return 0 }
		HipStreamCreateWithPriority = func(s *uintptr, fl uint32, p int32) int { *got = p; *s = 0x3000; return 0 }
		return d, f, got
	}

	t.Run("maps every QoS level to a hip stream priority", func(t *testing.T) {
		d, _, got := setup(t)
		cases := []struct {
			qos  backend.GPUQoS
			want int32
		}{
			{backend.QO_S_BACKGROUND, least},
			{backend.QO_S_DEFAULT, 0},
			{backend.QO_S_HIGH, greatest},
			{backend.GPUQoS(99), least},
		}
		for _, c := range cases {
			s, err := d.CreateStreamWithQoS(c.qos)
			require.NoError(t, err)
			assert.Equal(t, uintptr(0x3000), s.Handle())
			assert.Equal(t, c.want, *got, "QoS %v", c.qos)
		}
	})
	t.Run("falls back to plain HipStreamCreate when HipStreamCreateWithPriority fails", func(t *testing.T) {
		d, _, _ := setup(t)
		HipStreamCreateWithPriority = func(s *uintptr, fl uint32, p int32) int { return 1 }
		HipStreamCreate = func(s *uintptr) int { *s = 0x4000; return 0 }
		s, err := d.CreateStreamWithQoS(backend.QO_S_HIGH)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x4000), s.Handle())
	})
	t.Run("falls back when HipDeviceGetStreamPriorityRange fails", func(t *testing.T) {
		d, _, _ := setup(t)
		HipDeviceGetStreamPriorityRange = func(l, g *int32) int { return 1 }
		HipStreamCreate = func(s *uintptr) int { *s = 0x5000; return 0 }
		s, err := d.CreateStreamWithQoS(backend.QO_S_HIGH)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x5000), s.Handle())
	})
	t.Run("error when every creation path fails", func(t *testing.T) {
		d, f, _ := setup(t)
		HipStreamCreateWithPriority = func(s *uintptr, fl uint32, p int32) int { return 1 }
		f.fail["HipStreamCreate"] = 4
		_, err := d.CreateStreamWithQoS(backend.QO_S_DEFAULT)
		assert.ErrorContains(t, err, "HipStreamCreate failed: code 4")
	})
}

func TestDriver_DestroyStream(t *testing.T) {
	t.Run("destroys the stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		s, err := d.CreateStream()
		require.NoError(t, err)
		assert.NoError(t, d.DestroyStream(s))
		assert.Equal(t, 1, f.count("HipStreamDestroy"))
	})
	t.Run("failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		// DestroyStream only destroys streams the driver tracks, so the failing stream must come from CreateStream.
		s, err := d.CreateStream()
		require.NoError(t, err)
		f.fail["HipStreamDestroy"] = 2
		assert.ErrorContains(t, d.DestroyStream(s), "HipStreamDestroy failed: code 2")
	})
	t.Run("untracked or already destroyed streams are a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.DestroyStream(RocmStream{handle: 1}))
		s, err := d.CreateStream()
		require.NoError(t, err)
		require.NoError(t, d.DestroyStream(s))
		assert.NoError(t, d.DestroyStream(s))
		assert.Equal(t, 1, f.count("HipStreamDestroy"))
	})
}

func TestDriver_SynchronizeDevice(t *testing.T) {
	t.Run("synchronises", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.NoError(t, d.SynchronizeDevice())
		assert.Equal(t, 1, f.count("HipDeviceSynchronize"))
	})
	t.Run("failure is reported and the capture lock is released", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipDeviceSynchronize"] = 3
		assert.ErrorContains(t, d.SynchronizeDevice(), "HipDeviceSynchronize failed: code 3")
		require.True(t, captureMu.TryLock())
		captureMu.Unlock()
	})
}

func TestDriver_LoadModule(t *testing.T) {
	t.Run("loads a plain object and tracks it for Close", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		m, err := d.LoadModule([]byte("hsaco"))
		require.NoError(t, err)
		assert.NotZero(t, m.Handle())
		assert.Equal(t, []uintptr{m.Handle()}, d.modules)
	})
	t.Run("empty data is rejected", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		_, err := d.LoadModule(nil)
		assert.ErrorContains(t, err, "empty module data")
		assert.Equal(t, 0, f.count("HipModuleLoadData"))
	})
	t.Run("load failure is reported and nothing is tracked", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipModuleLoadData"] = 209
		_, err := d.LoadModule([]byte("x"))
		assert.ErrorContains(t, err, "code 209")
		assert.Empty(t, d.modules)
	})
	t.Run("offload bundle with no loadable entry fails", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipModuleLoadData"] = 209
		bundle := buildTestBundle(t, struct {
			id      string
			payload []byte
		}{id: "hipv4-amdgcn-amd-amdhsa--gfx1201", payload: []byte("obj")})
		_, err := d.LoadModule(bundle)
		assert.ErrorContains(t, err, "no entry loaded")
	})
}

func TestDriver_GetFunction(t *testing.T) {
	t.Run("resolves a function", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		m, _ := d.LoadModule([]byte("x"))
		fn, err := d.GetFunction(m, "kernel")
		require.NoError(t, err)
		assert.NotZero(t, fn.Handle())
		assert.Equal(t, "kernel", fn.(RocmFunction).name)
		assert.Equal(t, 1, f.count("HipGetLastError"), "sticky error must be cleared")
	})
	t.Run("nil module", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		_, err := d.GetFunction(nil, "kernel")
		assert.ErrorContains(t, err, "nil module")
	})
	t.Run("lookup failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipModuleGetFunction"] = 500
		_, err := d.GetFunction(RocmModule{handle: 1}, "missing")
		assert.ErrorContains(t, err, "code 500")
	})
	t.Run("works without HipGetLastError", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipGetLastError = nil
		_, err := d.GetFunction(RocmModule{handle: 1}, "k")
		assert.NoError(t, err)
	})
}

func TestDriver_LaunchKernel(t *testing.T) {
	fn := RocmFunction{name: "k", handle: 0x42}

	t.Run("marshals every supported argument type", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		ptr := RocmDevicePtr{addr: 0xABC0, size: 4}
		f.argCount = 11
		err := d.LaunchKernel(fn, 4, 3, 2, 32, 2, 1, 128, RocmStream{handle: 9},
			ptr, float32(1.5), int32(-2), uint32(7), int(11), uint64(1<<40), true, "s", []int32{1}, []backend.DevicePtr{ptr}, nil)
		require.NoError(t, err)
		require.Len(t, f.launches, 1)
		l := f.launches[0]
		assert.Equal(t, uintptr(0x42), l.fn)
		assert.Equal(t, [3]int{4, 3, 2}, l.grid)
		assert.Equal(t, [3]int{32, 2, 1}, l.block)
		assert.Equal(t, 128, l.shared)
		assert.Equal(t, uintptr(9), l.stream)
		require.Len(t, l.args, 11)
		assert.Equal(t, uintptr(0xABC0), *(*uintptr)(l.args[0]))
		assert.Equal(t, float32(1.5), *(*float32)(l.args[1]))
		assert.Equal(t, int32(-2), *(*int32)(l.args[2]))
		assert.Equal(t, uint32(7), *(*uint32)(l.args[3]))
		assert.Equal(t, int32(11), *(*int32)(l.args[4]), "int is narrowed to int32")
		assert.Equal(t, uint64(1<<40), *(*uint64)(l.args[5]))
		assert.True(t, *(*bool)(l.args[6]))
		assert.Equal(t, "s", *(*string)(l.args[7]))
		assert.Equal(t, []int32{1}, *(*[]int32)(l.args[8]))
		assert.Equal(t, uintptr(0), *(*uintptr)(l.args[10]), "nil argument is a null pointer")
	})
	t.Run("no arguments passes a null argument array and nil stream is default", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		require.NoError(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil))
		require.Len(t, f.launches, 1)
		assert.True(t, f.launches[0].argsIsNull)
		assert.Equal(t, uintptr(0), f.launches[0].stream)
	})
	t.Run("nil function", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		assert.ErrorContains(t, d.LaunchKernel(nil, 1, 1, 1, 1, 1, 1, 0, nil), "nil function")
		assert.Empty(t, f.launches)
	})
	t.Run("foreign function type", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		assert.ErrorContains(t, d.LaunchKernel(otherFunction{}, 1, 1, 1, 1, 1, 1, 0, nil), "invalid function type")
	})
	t.Run("unsupported argument type", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		err := d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil, struct{}{})
		assert.ErrorContains(t, err, "unsupported kernel argument type")
		assert.Empty(t, f.launches)
	})
	t.Run("launch failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipModuleLaunchKernel"] = 701
		assert.ErrorContains(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil), "code 701")
	})
}

func TestDriver_CommitDeferred(t *testing.T) {
	t.Run("nil stream", func(t *testing.T) {
		assert.NoError(t, NewDriver().CommitDeferred(nil))
	})
	t.Run("real stream", func(t *testing.T) {
		assert.NoError(t, NewDriver().CommitDeferred(RocmStream{handle: 1}))
	})
}

func TestDriver_CoreCount(t *testing.T) {
	t.Run("reports the multiprocessor count", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{48}
		f.install(t)
		assert.Equal(t, 48, NewDriver().CoreCount())
	})
	t.Run("falls back to 96 without the symbol", func(t *testing.T) {
		newFakeHip().install(t)
		HipDeviceGetAttribute = nil
		assert.Equal(t, 96, NewDriver().CoreCount())
	})
	t.Run("falls back to 96 on error", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipDeviceGetAttribute"] = 1
		assert.Equal(t, 96, NewDriver().CoreCount())
	})
	t.Run("falls back to 96 on a non-positive count", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{0}
		f.install(t)
		assert.Equal(t, 96, NewDriver().CoreCount())
	})
}

func TestSelectBestDevice(t *testing.T) {
	t.Run("picks the device with the most CUs", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{16, 96, 64}
		f.install(t)
		dev, err := selectBestDevice()
		require.NoError(t, err)
		assert.Equal(t, int32(1), dev)
	})
	t.Run("first device wins a tie", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{32, 32}
		f.install(t)
		dev, err := selectBestDevice()
		require.NoError(t, err)
		assert.Equal(t, int32(0), dev)
	})
	t.Run("assumes one device without HipGetDeviceCount", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{8, 99}
		f.install(t)
		HipGetDeviceCount = nil
		dev, err := selectBestDevice()
		require.NoError(t, err)
		assert.Equal(t, int32(0), dev)
	})
	t.Run("assumes one device when the count is zero", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		HipGetDeviceCount = func(n *int32) int { *n = 0; return 0 }
		dev, err := selectBestDevice()
		require.NoError(t, err)
		assert.Equal(t, int32(0), dev)
	})
	t.Run("devices that fail HipDeviceGet are skipped", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{8, 99}
		f.install(t)
		HipDeviceGet = func(dev *int32, ord int32) int {
			if ord == 1 {
				return 1
			}
			*dev = ord
			return 0
		}
		dev, err := selectBestDevice()
		require.NoError(t, err)
		assert.Equal(t, int32(0), dev)
	})
	t.Run("without attribute support the first device is used", func(t *testing.T) {
		f := newFakeHip()
		f.cus = []int32{8, 99}
		f.install(t)
		HipDeviceGetAttribute = nil
		dev, err := selectBestDevice()
		require.NoError(t, err)
		assert.Equal(t, int32(0), dev)
	})
	t.Run("error when every device fails", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipDeviceGet"] = 1
		_, err := selectBestDevice()
		assert.ErrorContains(t, err, "HipDeviceGet failed for every device")
	})
}

func TestDriver_Close(t *testing.T) {
	t.Run("uninitialised driver is a no-op", func(t *testing.T) {
		_, f := newInstalledDriver(t)
		d := NewDriver()
		n := len(f.calls)
		assert.NoError(t, d.Close())
		assert.Len(t, f.calls, n)
	})
	t.Run("releases modules, exec stream and context", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		_, err := d.LoadModule([]byte("a"))
		require.NoError(t, err)
		_, err = d.LoadModule([]byte("b"))
		require.NoError(t, err)
		d.planStream(nil)
		require.NotNil(t, d.execStream)
		require.NoError(t, d.Close())
		assert.Equal(t, 2, f.count("HipModuleUnload"))
		assert.Equal(t, 1, f.count("HipStreamDestroy"))
		assert.Equal(t, 1, f.count("HipCtxDestroy"))
		assert.Equal(t, 1, f.count("HipDeviceSynchronize"))
		assert.Nil(t, d.execStream)
		assert.Empty(t, d.modules)
		assert.Equal(t, uintptr(0), d.ctx)
	})
	t.Run("second Close is a no-op", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		require.NoError(t, d.Close())
		require.NoError(t, d.Close())
		assert.Equal(t, 1, f.count("HipCtxDestroy"))
	})
	t.Run("context destroy failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipCtxDestroy"] = 1
		assert.ErrorContains(t, d.Close(), "HipCtxDestroy failed")
	})
	t.Run("unpins registered host memory", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		require.NoError(t, d.PinHost(make([]byte, 16)))
		require.NoError(t, d.Close())
		assert.Equal(t, 1, f.count("HipHostUnregister"))
	})
	t.Run("missing optional symbols are tolerated", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		_, err := d.LoadModule([]byte("a"))
		require.NoError(t, err)
		HipDeviceSynchronize, HipModuleUnload, HipCtxDestroy, HipStreamDestroy = nil, nil, nil, nil
		assert.NoError(t, d.Close())
		assert.Equal(t, uintptr(0), d.ctx)
	})
}

func TestDriver_ExecutePlanned(t *testing.T) {
	t.Run("nil command buffer is unsupported", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		assert.ErrorIs(t, d.ExecutePlanned(nil, 0, nil, nil), backend.ErrBatchUnsupported)
	})
	t.Run("replays on the given stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		icb, err := d.NewPlannedCommandBuffer(1)
		require.NoError(t, err)
		recordSimpleCommand(t, icb.(*RocmPlannedCommandBuffer), 0, 0x11, []uintptr{0x100})
		require.NoError(t, d.ExecutePlanned(icb, 1, RocmStream{handle: 0x77}, nil))
		assert.Equal(t, []uintptr{0xB0}, f.launched)
		assert.Nil(t, d.execStream, "an explicit stream must not create the exec stream")
	})
	t.Run("without a stream the lazily created exec stream is used", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		icb, _ := d.NewPlannedCommandBuffer(1)
		recordSimpleCommand(t, icb.(*RocmPlannedCommandBuffer), 0, 0x11, nil)
		require.NoError(t, d.ExecutePlanned(icb, 1, nil, nil))
		require.NotNil(t, d.execStream)
		assert.Equal(t, 1, f.count("HipStreamCreate"))
		require.NoError(t, d.ExecutePlanned(icb, 1, nil, nil))
		assert.Equal(t, 1, f.count("HipStreamCreate"), "exec stream is reused")
	})
	t.Run("graph launch failure is reported", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		icb, _ := d.NewPlannedCommandBuffer(1)
		recordSimpleCommand(t, icb.(*RocmPlannedCommandBuffer), 0, 0x11, nil)
		f.fail["HipGraphLaunch"] = 1
		assert.ErrorContains(t, d.ExecutePlanned(icb, 1, RocmStream{handle: 5}, nil), "hipGraphLaunch failed")
	})
}

func TestDriver_ExecutePlannedBulk(t *testing.T) {
	t.Run("nil command buffer is unsupported", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		assert.ErrorIs(t, d.ExecutePlannedBulk(nil, 0, nil, nil), backend.ErrBatchUnsupported)
	})
	t.Run("replays and caches the graph", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		icb, _ := d.NewPlannedCommandBuffer(2)
		pcb := icb.(*RocmPlannedCommandBuffer)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		recordSimpleCommand(t, pcb, 1, 0x12, nil)
		s := RocmStream{handle: 5}
		require.NoError(t, d.ExecutePlannedBulk(icb, 2, s, nil))
		require.NoError(t, d.ExecutePlannedBulk(icb, 2, s, nil))
		assert.Equal(t, 1, f.count("HipStreamBeginCapture"))
		assert.Len(t, f.launched, 2)
	})
	t.Run("out of range command count fails", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		icb, _ := d.NewPlannedCommandBuffer(1)
		assert.Error(t, d.ExecutePlannedBulk(icb, 5, RocmStream{handle: 5}, nil))
	})
}

func TestDriver_planStream(t *testing.T) {
	t.Run("a stream with a handle is returned as is", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		s := RocmStream{handle: 3}
		assert.Equal(t, backend.Stream(s), d.planStream(s))
		assert.Equal(t, 0, f.count("HipStreamCreate"))
	})
	t.Run("nil and zero-handle streams get the lazily created exec stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		a := d.planStream(nil)
		require.NotNil(t, a)
		assert.NotZero(t, a.Handle())
		b := d.planStream(RocmStream{})
		assert.Equal(t, a, b)
		assert.Equal(t, 1, f.count("HipStreamCreate"))
	})
	t.Run("returns the input when streams cannot be created", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipStreamCreate = nil
		assert.Nil(t, d.planStream(nil))
		zero := RocmStream{}
		assert.Equal(t, backend.Stream(zero), d.planStream(zero))
	})
	t.Run("returns the input when stream creation fails", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		f.fail["HipStreamCreate"] = 1
		assert.Nil(t, d.planStream(nil))
		assert.Nil(t, d.execStream)
	})
}

func TestDriver_RawCPUPointer(t *testing.T) {
	t.Run("device pointer has no CPU view", func(t *testing.T) {
		assert.Equal(t, unsafe.Pointer(nil), NewDriver().RawCPUPointer(RocmDevicePtr{addr: 0x1000, size: 64}))
	})
	t.Run("nil pointer", func(t *testing.T) {
		assert.Equal(t, unsafe.Pointer(nil), NewDriver().RawCPUPointer(nil))
	})
}

func TestDriver_NeedsPointerArgICBKernels(t *testing.T) {
	t.Run("is enabled", func(t *testing.T) {
		assert.True(t, NewDriver().NeedsPointerArgICBKernels())
	})
}

func TestDriver_WideBatchGrid(t *testing.T) {
	t.Run("is 64", func(t *testing.T) {
		assert.Equal(t, 64, NewDriver().WideBatchGrid())
	})
}

func TestDriver_GEMMRowsPerBlock(t *testing.T) {
	t.Run("RDNA4 (major 12) gets 256", func(t *testing.T) {
		f := newFakeHip()
		f.major = 12
		f.install(t)
		assert.Equal(t, 256, NewDriver().GEMMRowsPerBlock())
	})
	t.Run("other architectures get 64", func(t *testing.T) {
		for _, major := range []int32{9, 10, 11, 13} {
			f := newFakeHip()
			f.major = major
			f.install(t)
			assert.Equal(t, 64, NewDriver().GEMMRowsPerBlock(), "major %d", major)
		}
	})
	t.Run("attribute error gives 64", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		f.fail["HipDeviceGetAttribute"] = 1
		assert.Equal(t, 64, NewDriver().GEMMRowsPerBlock())
	})
	t.Run("missing symbol gives 64", func(t *testing.T) {
		newFakeHip().install(t)
		HipDeviceGetAttribute = nil
		assert.Equal(t, 64, NewDriver().GEMMRowsPerBlock())
	})
}

func TestDriver_DenseAttentionWMMA(t *testing.T) {
	wmmaCases(t, func(d *Driver) bool { return d.DenseAttentionWMMA() })
}

func TestDriver_PLEProjWMMA(t *testing.T) {
	wmmaCases(t, func(d *Driver) bool { return d.PLEProjWMMA() })
}

func TestDriver_FlashPrefillWMMA(t *testing.T) {
	wmmaCases(t, func(d *Driver) bool { return d.FlashPrefillWMMA() })
}

func TestDriver_Conv2DWMMA(t *testing.T) {
	wmmaCases(t, func(d *Driver) bool { return d.Conv2DWMMA() })
}

func TestDriver_PadRowSkip(t *testing.T) {
	t.Run("is enabled", func(t *testing.T) {
		assert.True(t, NewDriver().PadRowSkip())
	})
}

func TestDriver_MoEWMMA(t *testing.T) {
	wmmaCases(t, func(d *Driver) bool { return d.MoEWMMA() })
}

func TestDriver_StreamKernels(t *testing.T) {
	t.Run("every module carries them", func(t *testing.T) {
		assert.True(t, NewDriver().StreamKernels())
	})
}

func TestDriver_MoECaps(t *testing.T) {
	t.Run("has every expert kernel", func(t *testing.T) {
		assert.Equal(t, backend.MoEAllCaps(), backend.MoECapsOf(NewDriver()))
	})
}

func TestDriver_TreeAttention(t *testing.T) {
	t.Run("is enabled", func(t *testing.T) {
		assert.True(t, NewDriver().TreeAttention())
	})
}

func TestDriver_PLEProjGEMV(t *testing.T) {
	t.Run("is enabled", func(t *testing.T) {
		assert.True(t, NewDriver().PLEProjGEMV())
	})
}

func TestDriver_DenseGEMVRowBlocks(t *testing.T) {
	t.Run("is enabled", func(t *testing.T) {
		assert.True(t, NewDriver().DenseGEMVRowBlocks())
	})
}

func TestDriver_ensureCurrent(t *testing.T) {
	t.Run("selects the device of the driver and hands back the unlock", func(t *testing.T) {
		f := newFakeHip()
		f.install(t)
		d := NewDriver()
		require.NoError(t, d.Init())
		before := f.count("HipSetDevice")
		unlock := d.ensureCurrent()
		require.NotNil(t, unlock)
		unlock()
		assert.Equal(t, before+1, f.count("HipSetDevice"))
	})

	t.Run("still pins the thread without the runtime symbol", func(t *testing.T) {
		keep := HipSetDevice
		t.Cleanup(func() { HipSetDevice = keep })
		HipSetDevice = nil
		unlock := NewDriver().ensureCurrent()
		require.NotNil(t, unlock)
		unlock()
	})
}
