package cuda

import (
	"math"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestCudaDevicePtr_Uintptr(t *testing.T) {
	t.Run("returns address", func(t *testing.T) {
		assert.Equal(t, uintptr(0x1000), CudaDevicePtr{addr: 0x1000, size: 64}.Uintptr())
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, uintptr(0), CudaDevicePtr{}.Uintptr())
	})
}

func TestCudaDevicePtr_Size(t *testing.T) {
	t.Run("returns size", func(t *testing.T) {
		assert.Equal(t, int64(64), CudaDevicePtr{addr: 0x1000, size: 64}.Size())
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, int64(0), CudaDevicePtr{}.Size())
	})
}

func TestCudaDevicePtr_Offset(t *testing.T) {
	ptr := CudaDevicePtr{addr: 0x1000, size: 64}

	t.Run("sub pointer shifts address and takes new size", func(t *testing.T) {
		sub := ptr.Offset(16, 32)
		require.NotNil(t, sub)
		assert.Equal(t, int64(32), sub.Size())
		assert.Equal(t, uintptr(0x1010), sub.Uintptr())
	})
	t.Run("zero offset keeps address", func(t *testing.T) {
		sub := ptr.Offset(0, 8)
		assert.Equal(t, uintptr(0x1000), sub.Uintptr())
		assert.Equal(t, int64(8), sub.Size())
	})
	t.Run("original is not modified", func(t *testing.T) {
		_ = ptr.Offset(8, 8)
		assert.Equal(t, uintptr(0x1000), ptr.Uintptr())
		assert.Equal(t, int64(64), ptr.Size())
	})
	t.Run("nested offsets accumulate", func(t *testing.T) {
		sub := ptr.Offset(16, 32).Offset(4, 8)
		assert.Equal(t, uintptr(0x1014), sub.Uintptr())
	})
}

func TestCudaDevicePtr_RawPointer(t *testing.T) {
	t.Run("equals address", func(t *testing.T) {
		p := CudaDevicePtr{addr: 0xABC0, size: 1}
		assert.Equal(t, p.Uintptr(), p.RawPointer())
		assert.Equal(t, uintptr(0xABC0), p.RawPointer())
	})
}

func TestCudaStream_Handle(t *testing.T) {
	t.Run("returns handle", func(t *testing.T) {
		assert.Equal(t, uintptr(10), CudaStream{handle: 10}.Handle())
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, uintptr(0), CudaStream{}.Handle())
	})
}

func TestCudaModule_Handle(t *testing.T) {
	t.Run("returns handle", func(t *testing.T) {
		assert.Equal(t, uintptr(20), CudaModule{handle: 20}.Handle())
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, uintptr(0), CudaModule{}.Handle())
	})
}

func TestCudaFunction_Handle(t *testing.T) {
	t.Run("returns handle", func(t *testing.T) {
		assert.Equal(t, uintptr(30), CudaFunction{handle: 30}.Handle())
	})
	t.Run("zero value", func(t *testing.T) {
		assert.Equal(t, uintptr(0), CudaFunction{}.Handle())
	})
}

func TestNewCudaModule(t *testing.T) {
	t.Run("wraps handle", func(t *testing.T) {
		m := NewCudaModule(0x77)
		assert.Equal(t, uintptr(0x77), m.Handle())
	})
	t.Run("satisfies backend.Module", func(t *testing.T) {
		var m backend.Module = NewCudaModule(1)
		assert.Equal(t, uintptr(1), m.Handle())
	})
}

func TestNewCudaFunction(t *testing.T) {
	t.Run("wraps handle", func(t *testing.T) {
		f := NewCudaFunction(0x88)
		assert.Equal(t, uintptr(0x88), f.Handle())
	})
	t.Run("satisfies backend.Function", func(t *testing.T) {
		var f backend.Function = NewCudaFunction(2)
		assert.Equal(t, uintptr(2), f.Handle())
	})
}

func TestNewDriver(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		d := NewDriver()
		require.NotNil(t, d)
		assert.Equal(t, backend.QO_S_BACKGROUND, d.qos)
		assert.Equal(t, uintptr(0), d.ctx)
		assert.Empty(t, d.modules)
	})
	t.Run("satisfies backend.GPUDriver", func(t *testing.T) {
		var _ backend.GPUDriver = NewDriver()
	})
}

func TestDriver_Name(t *testing.T) {
	t.Run("names the backend", func(t *testing.T) {
		assert.Equal(t, "cuda", NewDriver().Name())
	})
}

func TestDriver_SetQoS(t *testing.T) {
	for _, q := range []backend.GPUQoS{backend.QO_S_BACKGROUND, backend.QO_S_DEFAULT, backend.QO_S_HIGH} {
		t.Run(q.String(), func(t *testing.T) {
			d := NewDriver()
			d.SetQoS(q)
			assert.Equal(t, q, d.qos)
		})
	}
}

func TestDriver_Init(t *testing.T) {
	t.Run("success creates context", func(t *testing.T) {
		installFakeCuda(t)
		d := NewDriver()
		require.NoError(t, d.Init())
		assert.Equal(t, uintptr(0x1000), d.ctx)
	})
	t.Run("load error is returned", func(t *testing.T) {
		installFakeCuda(t)
		LoadOnce = sync.Once{}
		LoadOnce.Do(func() {})
		LoadErr = assert.AnError
		err := NewDriver().Init()
		assert.ErrorIs(t, err, assert.AnError)
	})
	cases := []struct {
		name string
		set  func(f *fakeCuda)
		msg  string
	}{
		{"CuInit fails", func(f *fakeCuda) { f.initRes = 100 }, "CuInit failed: code 100"},
		{"CuDeviceGet fails", func(f *fakeCuda) { f.deviceGetRes = 101 }, "CuDeviceGet failed: code 101"},
		{"CuCtxCreate fails", func(f *fakeCuda) { f.ctxCreateRes = 102 }, "CuCtxCreate failed: code 102"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := installFakeCuda(t)
			tc.set(f)
			d := NewDriver()
			assert.EqualError(t, d.Init(), tc.msg)
			assert.Equal(t, uintptr(0), d.ctx)
		})
	}
}

func TestDriver_ensureCurrent(t *testing.T) {
	// Covers both the exported EnsureCurrent wrapper and ensureCurrent.
	t.Run("sets the context and returns an unlock func", func(t *testing.T) {
		d, f := readyDriver(t)
		before := f.setCurrent
		release := d.EnsureCurrent()
		require.NotNil(t, release)
		release()
		assert.Equal(t, before+1, f.setCurrent)
	})
	t.Run("no context means no set-current call", func(t *testing.T) {
		f := installFakeCuda(t)
		d := NewDriver()
		d.EnsureCurrent()()
		assert.Equal(t, 0, f.setCurrent)
	})
	t.Run("binds context when present", func(t *testing.T) {
		d, f := readyDriver(t)
		before := f.setCurrent
		d.ensureCurrent()()
		assert.Equal(t, before+1, f.setCurrent)
	})
	t.Run("skips binding when symbol is nil", func(t *testing.T) {
		d, f := readyDriver(t)
		CuCtxSetCurrent = nil
		before := f.setCurrent
		d.ensureCurrent()()
		assert.Equal(t, before, f.setCurrent)
	})
}

func TestDriver_Alloc(t *testing.T) {
	t.Run("returns pointer with size", func(t *testing.T) {
		d, _ := readyDriver(t)
		p, err := d.Alloc(64)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x2000), p.Uintptr())
		assert.Equal(t, int64(64), p.Size())
	})
	t.Run("consecutive allocations are distinct", func(t *testing.T) {
		d, _ := readyDriver(t)
		a, err := d.Alloc(8)
		require.NoError(t, err)
		b, err := d.Alloc(8)
		require.NoError(t, err)
		assert.NotEqual(t, a.Uintptr(), b.Uintptr())
	})
	t.Run("driver error is wrapped", func(t *testing.T) {
		d, f := readyDriver(t)
		f.allocRes = 2
		p, err := d.Alloc(64)
		assert.Nil(t, p)
		assert.EqualError(t, err, "CuMemAlloc failed: code 2")
	})
}

func TestDriver_Free(t *testing.T) {
	t.Run("frees the address", func(t *testing.T) {
		d, f := readyDriver(t)
		p, err := d.Alloc(16)
		require.NoError(t, err)
		require.NoError(t, d.Free(p))
		assert.Equal(t, []uintptr{p.Uintptr()}, f.frees)
	})
	t.Run("nil and zero pointers are no-ops", func(t *testing.T) {
		d, f := readyDriver(t)
		assert.NoError(t, d.Free(nil))
		assert.NoError(t, d.Free(CudaDevicePtr{}))
		assert.Empty(t, f.frees)
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.freeRes = 3
		assert.EqualError(t, d.Free(CudaDevicePtr{addr: 0x10, size: 1}), "CuMemFree failed: code 3")
	})
}

func TestDriver_PrewarmMemory(t *testing.T) {
	t.Run("is a no-op and does not panic", func(t *testing.T) {
		d, f := readyDriver(t)
		assert.NotPanics(t, func() { d.PrewarmMemory(CudaDevicePtr{addr: 1, size: 1}) })
		assert.NotPanics(t, func() { d.PrewarmMemory(nil) })
		assert.Empty(t, f.allocs)
	})
}

func TestDriver_MemcpyH2D(t *testing.T) {
	ptr := CudaDevicePtr{addr: 0x2000, size: 8}
	t.Run("copies bytes", func(t *testing.T) {
		d, f := readyDriver(t)
		require.NoError(t, d.MemcpyH2D(ptr, []byte{1, 2, 3, 4}))
		assert.Equal(t, uintptr(0x2000), f.lastH2D[0])
		assert.Equal(t, uintptr(4), f.lastH2D[2])
	})
	t.Run("empty source skips the driver", func(t *testing.T) {
		d, f := readyDriver(t)
		f.h2dRes = 9
		assert.NoError(t, d.MemcpyH2D(ptr, nil))
		assert.NoError(t, d.MemcpyH2D(ptr, []byte{}))
		assert.Equal(t, [3]uintptr{}, f.lastH2D)
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.h2dRes = 9
		assert.EqualError(t, d.MemcpyH2D(ptr, []byte{1}), "CuMemcpyH2D failed: code 9")
	})
}

func TestDriver_MemcpyH2DAsync(t *testing.T) {
	ptr := CudaDevicePtr{addr: 0x2000, size: 8}
	t.Run("forwards stream handle", func(t *testing.T) {
		d, f := readyDriver(t)
		require.NoError(t, d.MemcpyH2DAsync(ptr, []byte{1, 2}, CudaStream{handle: 0x55}))
		assert.Equal(t, uintptr(0x55), f.lastAsyncStream)
	})
	t.Run("nil stream uses default stream 0", func(t *testing.T) {
		d, f := readyDriver(t)
		f.lastAsyncStream = 99
		require.NoError(t, d.MemcpyH2DAsync(ptr, []byte{1, 2}, nil))
		assert.Equal(t, uintptr(0), f.lastAsyncStream)
	})
	t.Run("empty source is a no-op", func(t *testing.T) {
		d, f := readyDriver(t)
		f.h2dAsyncRes = 4
		assert.NoError(t, d.MemcpyH2DAsync(ptr, nil, nil))
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.h2dAsyncRes = 4
		assert.EqualError(t, d.MemcpyH2DAsync(ptr, []byte{1}, nil), "CuMemcpyH2DAsync failed: code 4")
	})
}

func TestDriver_MemcpyD2H(t *testing.T) {
	ptr := CudaDevicePtr{addr: 0x2000, size: 8}
	t.Run("fills destination", func(t *testing.T) {
		d, _ := readyDriver(t)
		out := make([]byte, 4)
		require.NoError(t, d.MemcpyD2H(out, ptr))
		assert.Equal(t, []byte{1, 2, 3, 4}, out)
	})
	t.Run("empty destination is a no-op", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2hRes = 5
		assert.NoError(t, d.MemcpyD2H(nil, ptr))
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2hRes = 5
		assert.EqualError(t, d.MemcpyD2H(make([]byte, 1), ptr), "CuMemcpyD2H failed: code 5")
	})
}

func TestDriver_MemcpyD2HDirect(t *testing.T) {
	ptr := CudaDevicePtr{addr: 0x2000, size: 8}
	t.Run("fills destination", func(t *testing.T) {
		d, _ := readyDriver(t)
		out := make([]byte, 3)
		require.NoError(t, d.MemcpyD2HDirect(out, ptr))
		assert.Equal(t, []byte{1, 2, 3}, out)
	})
	t.Run("empty destination is a no-op", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2hRes = 5
		assert.NoError(t, d.MemcpyD2HDirect([]byte{}, ptr))
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2hRes = 6
		assert.EqualError(t, d.MemcpyD2HDirect(make([]byte, 1), ptr), "CuMemcpyD2H failed: code 6")
	})
}

func TestDriver_MemcpyD2HAsync(t *testing.T) {
	ptr := CudaDevicePtr{addr: 0x2000, size: 8}
	t.Run("forwards stream handle", func(t *testing.T) {
		d, f := readyDriver(t)
		require.NoError(t, d.MemcpyD2HAsync(make([]byte, 2), ptr, CudaStream{handle: 0x66}))
		assert.Equal(t, uintptr(0x66), f.lastAsyncStream)
	})
	t.Run("nil stream uses default stream 0", func(t *testing.T) {
		d, f := readyDriver(t)
		f.lastAsyncStream = 99
		require.NoError(t, d.MemcpyD2HAsync(make([]byte, 2), ptr, nil))
		assert.Equal(t, uintptr(0), f.lastAsyncStream)
	})
	t.Run("empty destination is a no-op", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2hAsyncRes = 7
		assert.NoError(t, d.MemcpyD2HAsync(nil, ptr, nil))
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2hAsyncRes = 7
		assert.EqualError(t, d.MemcpyD2HAsync(make([]byte, 1), ptr, nil), "CuMemcpyD2HAsync failed: code 7")
	})
}

func TestDriver_MemcpyD2D(t *testing.T) {
	dst := CudaDevicePtr{addr: 0x1000, size: 64}
	src := CudaDevicePtr{addr: 0x2000, size: 64}
	t.Run("applies offsets", func(t *testing.T) {
		d, f := readyDriver(t)
		require.NoError(t, d.MemcpyD2D(dst, 8, src, 16, 4))
		assert.Equal(t, [3]uintptr{0x1008, 0x2010, 4}, f.lastD2D)
	})
	t.Run("zero size is a no-op", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2dRes = 8
		assert.NoError(t, d.MemcpyD2D(dst, 0, src, 0, 0))
		assert.Equal(t, [3]uintptr{}, f.lastD2D)
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2dRes = 8
		assert.EqualError(t, d.MemcpyD2D(dst, 0, src, 0, 4), "CuMemcpyDtoD failed: code 8")
	})
}

func TestDriver_MemcpyD2DAsync(t *testing.T) {
	dst := CudaDevicePtr{addr: 0x1000, size: 64}
	src := CudaDevicePtr{addr: 0x2000, size: 64}
	t.Run("applies offsets and stream", func(t *testing.T) {
		d, f := readyDriver(t)
		require.NoError(t, d.MemcpyD2DAsync(dst, 8, src, 16, 4, CudaStream{handle: 0x77}))
		assert.Equal(t, [3]uintptr{0x1008, 0x2010, 4}, f.lastD2D)
		assert.Equal(t, uintptr(0x77), f.lastAsyncStream)
	})
	t.Run("nil stream uses 0", func(t *testing.T) {
		d, f := readyDriver(t)
		f.lastAsyncStream = 5
		require.NoError(t, d.MemcpyD2DAsync(dst, 0, src, 0, 4, nil))
		assert.Equal(t, uintptr(0), f.lastAsyncStream)
	})
	t.Run("zero size is a no-op", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2dAsyncRes = 1
		assert.NoError(t, d.MemcpyD2DAsync(dst, 0, src, 0, 0, nil))
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.d2dAsyncRes = 1
		assert.EqualError(t, d.MemcpyD2DAsync(dst, 0, src, 0, 4, nil), "CuMemcpyDtoDAsync failed: code 1")
	})
}

func TestDriver_CreateStream(t *testing.T) {
	t.Run("uses the configured QoS", func(t *testing.T) {
		d, f := readyDriver(t)
		d.SetQoS(backend.QO_S_HIGH)
		s, err := d.CreateStream()
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x3100), s.Handle())
		assert.Equal(t, int32(-5), f.lastPriority)
	})
	t.Run("default QoS is background (least priority)", func(t *testing.T) {
		d, f := readyDriver(t)
		_, err := d.CreateStream()
		require.NoError(t, err)
		assert.Equal(t, int32(2), f.lastPriority)
	})
}

func TestDriver_CreateStreamWithQoS(t *testing.T) {
	prio := []struct {
		name string
		qos  backend.GPUQoS
		want int32
	}{
		{"background is least", backend.QO_S_BACKGROUND, 2},
		{"default is zero", backend.QO_S_DEFAULT, 0},
		{"high is greatest", backend.QO_S_HIGH, -5},
		{"unknown falls back to least", backend.GPUQoS(99), 2},
	}
	for _, tc := range prio {
		t.Run(tc.name, func(t *testing.T) {
			d, f := readyDriver(t)
			s, err := d.CreateStreamWithQoS(tc.qos)
			require.NoError(t, err)
			assert.Equal(t, uintptr(0x3100), s.Handle())
			assert.Equal(t, tc.want, f.lastPriority)
			assert.Equal(t, 0, f.plainCreateCalls)
		})
	}
	t.Run("priority range failure falls back to plain stream", func(t *testing.T) {
		d, f := readyDriver(t)
		f.prioRangeRes = 1
		s, err := d.CreateStreamWithQoS(backend.QO_S_HIGH)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x3000), s.Handle())
		assert.Equal(t, 0, f.prioCreateCalls)
	})
	t.Run("priority create failure falls back to plain stream", func(t *testing.T) {
		d, f := readyDriver(t)
		f.prioCreateRes = 1
		s, err := d.CreateStreamWithQoS(backend.QO_S_HIGH)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x3000), s.Handle())
		assert.Equal(t, 1, f.plainCreateCalls)
	})
	t.Run("missing priority symbols fall back to plain stream", func(t *testing.T) {
		d, f := readyDriver(t)
		CuStreamCreateWithPriority = nil
		s, err := d.CreateStreamWithQoS(backend.QO_S_HIGH)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x3000), s.Handle())
		assert.Equal(t, 1, f.plainCreateCalls)
	})
	t.Run("plain stream failure is an error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.prioRangeRes = 1
		f.streamCreateRes = 12
		s, err := d.CreateStreamWithQoS(backend.QO_S_DEFAULT)
		assert.Nil(t, s)
		assert.EqualError(t, err, "CuStreamCreate failed: code 12")
	})
}

func TestDriver_DestroyStream(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		d, _ := readyDriver(t)
		assert.NoError(t, d.DestroyStream(CudaStream{handle: 1}))
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.streamDestroyRes = 13
		assert.EqualError(t, d.DestroyStream(CudaStream{handle: 1}), "CuStreamDestroy failed: code 13")
	})
}

func TestDriver_SynchronizeDevice(t *testing.T) {
	t.Run("success", func(t *testing.T) {
		d, _ := readyDriver(t)
		assert.NoError(t, d.SynchronizeDevice())
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.syncRes = 14
		assert.EqualError(t, d.SynchronizeDevice(), "CuCtxSynchronize failed: code 14")
	})
}

func TestDriver_LoadModule(t *testing.T) {
	t.Run("returns module and tracks it", func(t *testing.T) {
		d, _ := readyDriver(t)
		m, err := d.LoadModule([]byte("ptx"))
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x4000), m.Handle())
		assert.Equal(t, []uintptr{0x4000}, d.modules)
	})
	t.Run("empty data is rejected", func(t *testing.T) {
		d, _ := readyDriver(t)
		m, err := d.LoadModule(nil)
		assert.Nil(t, m)
		assert.EqualError(t, err, "empty module data")
		_, err = d.LoadModule([]byte{})
		assert.Error(t, err)
	})
	t.Run("driver error does not track module", func(t *testing.T) {
		d, f := readyDriver(t)
		f.moduleLoadRes = 15
		m, err := d.LoadModule([]byte("ptx"))
		assert.Nil(t, m)
		assert.EqualError(t, err, "CuModuleLoadData failed: code 15")
		assert.Empty(t, d.modules)
	})

}

func TestDriver_GetFunction(t *testing.T) {
	t.Run("passes NUL terminated name", func(t *testing.T) {
		d, f := readyDriver(t)
		fn, err := d.GetFunction(CudaModule{handle: 1}, "my_kernel")
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x5000), fn.Handle())
		assert.Equal(t, "my_kernel", f.lastFnName)
	})
	t.Run("empty name is still terminated", func(t *testing.T) {
		d, f := readyDriver(t)
		_, err := d.GetFunction(CudaModule{handle: 1}, "")
		require.NoError(t, err)
		assert.Equal(t, "", f.lastFnName)
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.moduleGetFnRes = 16
		fn, err := d.GetFunction(CudaModule{handle: 1}, "k")
		assert.Nil(t, fn)
		assert.EqualError(t, err, "CuModuleGetFunction failed: code 16")
	})
}

func TestDriver_LaunchKernel(t *testing.T) {
	fn := CudaFunction{handle: 0x5000}
	t.Run("marshals every supported argument type", func(t *testing.T) {
		d, f := readyDriver(t)
		f.lastLaunchNArgs = 6
		ptr := CudaDevicePtr{addr: 0xDEAD0, size: 4}
		err := d.LaunchKernel(fn, 2, 3, 4, 5, 6, 7, 128, CudaStream{handle: 0x9}, ptr, float32(1.5), int32(-1), uint32(3), int(4), int(-2))
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x5000), f.lastLaunchFn)
		assert.Equal(t, [3]uint32{2, 3, 4}, f.lastLaunchGrid)
		assert.Equal(t, [3]uint32{5, 6, 7}, f.lastLaunchBlock)
		assert.Equal(t, uint32(128), f.lastLaunchSmem)
		assert.Equal(t, uintptr(0x9), f.lastLaunchStream)
		require.Len(t, f.lastLaunchArgs, 6)
		assert.Equal(t, uint64(0xDEAD0), f.lastLaunchArgs[0])
		assert.Equal(t, uint64(math.Float32bits(1.5)), f.lastLaunchArgs[1])
		assert.Equal(t, uint64(0xFFFFFFFF), f.lastLaunchArgs[2])
		assert.Equal(t, uint64(3), f.lastLaunchArgs[3])
		assert.Equal(t, uint64(4), f.lastLaunchArgs[4])
		assert.Equal(t, uint64(0xFFFFFFFE), f.lastLaunchArgs[5])
	})
	t.Run("no arguments and nil stream", func(t *testing.T) {
		d, f := readyDriver(t)
		f.lastLaunchStream = 7
		require.NoError(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil))
		assert.Equal(t, uintptr(0), f.lastLaunchStream)
		assert.Empty(t, f.lastLaunchArgs)
	})
	t.Run("exactly 32 arguments are accepted", func(t *testing.T) {
		d, f := readyDriver(t)
		args := make([]any, 32)
		for i := range args {
			args[i] = int32(i)
		}
		f.lastLaunchNArgs = 32
		require.NoError(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil, args...))
		require.Len(t, f.lastLaunchArgs, 32)
		assert.Equal(t, uint64(31), f.lastLaunchArgs[31])
	})
	t.Run("more than 32 arguments are rejected", func(t *testing.T) {
		d, _ := readyDriver(t)
		args := make([]any, 33)
		for i := range args {
			args[i] = int32(i)
		}
		err := d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil, args...)
		assert.ErrorContains(t, err, "exceeded maximum supported kernel arguments (32): got 33")
	})
	t.Run("unsupported argument types", func(t *testing.T) {
		d, _ := readyDriver(t)
		for _, bad := range []any{"str", float64(1), int8(1), nil} {
			err := d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil, bad)
			assert.ErrorContains(t, err, "unsupported kernel argument type")
		}
	})
	t.Run("driver error", func(t *testing.T) {
		d, f := readyDriver(t)
		f.launchRes = 17
		err := d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil)
		assert.EqualError(t, err, "CuLaunchKernel failed: code 17")
	})
}

func TestDriver_CommitDeferred(t *testing.T) {
	t.Run("always nil", func(t *testing.T) {
		d := NewDriver()
		assert.NoError(t, d.CommitDeferred(nil))
		assert.NoError(t, d.CommitDeferred(CudaStream{handle: 1}))
	})
}

func TestDriver_CoreCount(t *testing.T) {
	t.Run("reports the cores of the device", func(t *testing.T) {
		assert.Equal(t, 128, NewDriver().CoreCount())
	})
}

func TestDriver_Close(t *testing.T) {
	t.Run("without context is a no-op", func(t *testing.T) {
		f := installFakeCuda(t)
		assert.NoError(t, NewDriver().Close())
		assert.Equal(t, uintptr(0), f.destroyedCtx)
	})
	t.Run("unloads modules and destroys the context", func(t *testing.T) {
		d, f := readyDriver(t)
		_, err := d.LoadModule([]byte("a"))
		require.NoError(t, err)
		_, err = d.LoadModule([]byte("b"))
		require.NoError(t, err)
		require.NoError(t, d.Close())
		assert.Len(t, f.unloaded, 2)
		assert.Equal(t, uintptr(0x1000), f.destroyedCtx)
		assert.Equal(t, uintptr(0), d.ctx)
		assert.Empty(t, d.modules)
	})
	t.Run("second close is a no-op", func(t *testing.T) {
		d, f := readyDriver(t)
		require.NoError(t, d.Close())
		f.destroyedCtx = 0
		assert.NoError(t, d.Close())
		assert.Equal(t, uintptr(0), f.destroyedCtx)
	})
	t.Run("destroy error is reported but context is cleared", func(t *testing.T) {
		d, f := readyDriver(t)
		f.ctxDestroyRes = 18
		assert.EqualError(t, d.Close(), "CuCtxDestroy failed: code 18")
		assert.Equal(t, uintptr(0), d.ctx)
	})
	t.Run("missing unload and destroy symbols are tolerated", func(t *testing.T) {
		d, _ := readyDriver(t)
		_, err := d.LoadModule([]byte("a"))
		require.NoError(t, err)
		CuModuleUnload = nil
		CuCtxDestroy = nil
		assert.NoError(t, d.Close())
	})
}

func TestDriver_RawCPUPointer(t *testing.T) {
	t.Run("device memory has no CPU pointer", func(t *testing.T) {
		assert.Nil(t, NewDriver().RawCPUPointer(CudaDevicePtr{addr: 0x1000, size: 64}))
		assert.Nil(t, NewDriver().RawCPUPointer(nil))
	})
}

func TestDriver_NeedsPointerArgICBKernels(t *testing.T) {
	t.Run("ICB kernels of this backend take pointer arguments", func(t *testing.T) {
		assert.True(t, NewDriver().NeedsPointerArgICBKernels())
	})
}

func TestDriver_EnsureCurrent(t *testing.T) {
	t.Run("hands back the unlock of the thread it pinned", func(t *testing.T) {
		unlock := NewDriver().EnsureCurrent()
		require.NotNil(t, unlock)
		unlock()
	})

	t.Run("sets the context of the driver when there is one", func(t *testing.T) {
		keep := CuCtxSetCurrent
		t.Cleanup(func() { CuCtxSetCurrent = keep })
		var got uintptr
		CuCtxSetCurrent = func(ctx uintptr) int { got = ctx; return 0 }
		d := NewDriver()
		d.ctx = 0x4242
		d.EnsureCurrent()()
		assert.Equal(t, uintptr(0x4242), got)
	})
}
