package gpubase

import (
	"errors"
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/siherrmann/gpuer/platform/gpubase/mocks"
)

func TestNewMathEngineBase(t *testing.T) {
	t.Run("create failure is not fatal, leaves BlasHandle unset", func(t *testing.T) {
		d := cpu.NewDriver()
		require.NoError(t, d.Init())
		vendor := mocks.NewMockBLASVendor(t)
		vendor.EXPECT().Create(mock.Anything).Return(1).Once()
		vendor.EXPECT().Label().Return("Fake").Once()
		e, err := NewMathEngineBase(d, vendor, nil)
		require.NoError(t, err)
		assert.Zero(t, e.BlasHandle)
	})

	t.Run("empty kernel blob is not an error, just no custom kernels", func(t *testing.T) {
		d := cpu.NewDriver()
		require.NoError(t, d.Init())
		vendor := mocks.NewMockBLASVendor(t)
		vendor.EXPECT().Create(mock.Anything).RunAndReturn(func(handle *uintptr) int {
			*handle = 0xB1A5
			return 0
		}).Once()
		e, err := NewMathEngineBase(d, vendor, nil)
		require.NoError(t, err)
		assert.Nil(t, e.CustomMod)
		assert.Empty(t, e.Kernels)
	})

	t.Run("non-empty blob loads and resolves every custom kernel name", func(t *testing.T) {
		_, e, _ := newTestEngine(t)
		assert.NotNil(t, e.CustomMod)
		assert.NotEmpty(t, e.Kernels)
		assert.Len(t, e.Kernels, 2*len(backend.KernelNames()))
	})

	t.Run("fields are wired and BLAS handle stored", func(t *testing.T) {
		d, e, _ := newTestEngine(t)
		assert.Same(t, d, e.Driver)
		assert.Equal(t, uintptr(0xB1A5), e.BlasHandle)
		assert.NotNil(t, e.Vendor)
		assert.NotNil(t, e.ZeroBiasCache)
	})

	t.Run("module load failure is not fatal and leaves no kernels", func(t *testing.T) {
		d := newRecDriver(t)
		d.loadErr = errors.New("bad blob")
		v := mocks.NewMockBLASVendor(t)
		v.EXPECT().Create(mock.Anything).Return(0).Once()
		v.EXPECT().Label().Return("Fake").Once()
		e, err := NewMathEngineBase(d, v, []byte{1})
		require.NoError(t, err)
		assert.Nil(t, e.CustomMod)
		assert.Empty(t, e.Kernels)
	})
}

func TestMathEngineBase_GetZeroBias(t *testing.T) {
	t.Run("allocates zeroed buffer and caches per channel count", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		zb1 := e.GetZeroBias(16)
		require.NotNil(t, zb1)
		assert.Equal(t, int64(64), zb1.Size())
		assert.Equal(t, make([]float32, 16), getF32(t, d, zb1, 16))
		assert.Same(t, zb1, e.GetZeroBias(16))
		other := e.GetZeroBias(8)
		assert.NotSame(t, zb1, other)
		assert.Equal(t, 2, d.allocs)
	})

	t.Run("nil cache map is recreated", func(t *testing.T) {
		d := newRecDriver(t)
		e := &MathEngineBase{Driver: d}
		assert.NotNil(t, e.GetZeroBias(4))
		assert.NotNil(t, e.ZeroBiasCache)
	})

	t.Run("allocation failure returns nil and caches nothing", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		d.failAllocsAfter(0)
		assert.Nil(t, e.GetZeroBias(4))
		assert.Empty(t, e.ZeroBiasCache)
	})

	t.Run("zero channels does not panic", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		assert.NotPanics(t, func() { e.GetZeroBias(0) })
	})
}

func TestMathEngineBase_GetBlockTableBuf(t *testing.T) {
	t.Run("small requests allocate the 4096 byte minimum", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		b, err := e.GetBlockTableBuf(100)
		require.NoError(t, err)
		assert.Equal(t, int64(4096), b.Size())
		assert.Equal(t, int64(4096), e.BlockTableCap)
	})

	t.Run("buffer is reused while capacity suffices", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		b1, err := e.GetBlockTableBuf(2048)
		require.NoError(t, err)
		b2, err := e.GetBlockTableBuf(1024)
		require.NoError(t, err)
		assert.Same(t, b1, b2)
		assert.Equal(t, 1, d.allocs)
		assert.Empty(t, d.freed)
	})

	t.Run("growing frees the old buffer and allocates exact size", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		b1, err := e.GetBlockTableBuf(2048)
		require.NoError(t, err)
		b3, err := e.GetBlockTableBuf(8192)
		require.NoError(t, err)
		assert.NotSame(t, b1, b3)
		assert.Equal(t, int64(8192), e.BlockTableCap)
		require.Len(t, d.freed, 1)
		assert.Same(t, b1, d.freed[0])
	})

	t.Run("allocation failure is reported", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		d.failAllocsAfter(0)
		b, err := e.GetBlockTableBuf(100)
		assert.Error(t, err)
		assert.Nil(t, b)
	})

	t.Run("failed growth keeps the old buffer valid and cached", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		old, err := e.GetBlockTableBuf(4096)
		require.NoError(t, err)
		d.failAllocsAfter(0)
		_, err = e.GetBlockTableBuf(8192)
		require.Error(t, err)
		d.allocErr = nil
		got, err := e.GetBlockTableBuf(100)
		require.NoError(t, err)
		assert.Same(t, old, got)
		assert.NotContains(t, d.freed, old)
	})
}

func TestMathEngineBase_Close(t *testing.T) {
	t.Run("destroys BLAS handle and frees owned buffers", func(t *testing.T) {
		d := newRecDriver(t)
		v := mocks.NewMockBLASVendor(t)
		v.EXPECT().Destroy(uintptr(0xB1A5)).Return().Once()
		e := engineWith(t, d)
		e.Vendor = v
		e.BlasHandle = 0xB1A5
		bt, err := e.GetBlockTableBuf(100)
		require.NoError(t, err)
		zb := e.GetZeroBias(4)
		require.NotNil(t, zb)

		require.NoError(t, e.Close())
		assert.Zero(t, e.BlasHandle)
		assert.Nil(t, e.BlockTableBuf)
		assert.Zero(t, e.BlockTableCap)
		assert.Nil(t, e.ZeroBiasCache)
		assert.Contains(t, d.freed, bt)
		assert.Contains(t, d.freed, zb)
	})

	t.Run("without BLAS handle the vendor is never touched and Close is idempotent", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		e.Vendor = mocks.NewMockBLASVendor(t) // no expectations: any call fails the test
		require.NoError(t, e.Close())
		require.NoError(t, e.Close())
		assert.Empty(t, d.freed)
	})

	t.Run("zero bias can be requested again after Close", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		first := e.GetZeroBias(4)
		require.NoError(t, e.Close())
		again := e.GetZeroBias(4)
		require.NotNil(t, again)
		assert.NotSame(t, first, again)
	})

	t.Run("real engine on mocked vendor closes cleanly", func(t *testing.T) {
		_, e, _ := newTestEngine(t)
		e.GetZeroBias(16)
		_, err := e.GetBlockTableBuf(2048)
		require.NoError(t, err)
		require.NoError(t, e.Close())
	})
}

func TestMathEngineBase_LoadKernels(t *testing.T) {
	t.Run("loads module and resolves every custom kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		require.NoError(t, e.LoadKernels([]byte{1}))
		assert.NotNil(t, e.CustomMod)
		assert.Len(t, e.Kernels, 2*len(backend.KernelNames()))
		assert.Equal(t, 1, d.loadCalls)
	})

	t.Run("empty blob without module loads nothing", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		require.NoError(t, e.LoadKernels(nil))
		assert.Nil(t, e.CustomMod)
		assert.Empty(t, e.Kernels)
		assert.Zero(t, d.loadCalls)
	})

	t.Run("load error is returned and module stays unset", func(t *testing.T) {
		d := newRecDriver(t)
		d.loadErr = errors.New("corrupt")
		e := engineWith(t, d)
		assert.ErrorIs(t, e.LoadKernels([]byte{1}), d.loadErr)
		assert.Nil(t, e.CustomMod)
	})

	t.Run("existing module is not reloaded but kernels are re-resolved", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		mod, err := d.Driver.LoadModule([]byte{1})
		require.NoError(t, err)
		e.CustomMod = mod
		require.NoError(t, e.LoadKernels([]byte{1, 2}))
		assert.Zero(t, d.loadCalls)
		assert.Equal(t, mod, e.CustomMod)
		assert.Len(t, e.Kernels, 2*len(backend.KernelNames()))
	})

	t.Run("functions the driver cannot resolve are skipped", func(t *testing.T) {
		d := newRecDriver(t)
		d.missingFuncs = map[string]bool{"softmax_kernel": true, "rmsnorm_kernel": true}
		e := engineWith(t, d)
		require.NoError(t, e.LoadKernels([]byte{1}))
		assert.Len(t, e.Kernels, 2*len(backend.KernelNames())-2)
		assert.False(t, e.HasKernel("softmax_kernel"))
		assert.True(t, e.HasKernel("swiglu_kernel"))
	})
}

func TestMathEngineBase_GetKernel(t *testing.T) {
	t.Run("GetKernel is a stub returning zero handle", func(t *testing.T) {
		e := engineWith(t, newRecDriver(t), "softmax_kernel")
		assert.Equal(t, uintptr(0), e.GetKernel("softmax_kernel"))
		assert.Equal(t, uintptr(0), e.GetKernel("anything"))
	})

}

func TestMathEngineBase_dispatch1D(t *testing.T) {
	cases := []struct {
		name      string
		total     int
		wantGridX int
	}{
		{"zero threads still launches one block", 0, 1},
		{"negative threads clamp to one block", -5, 1},
		{"one thread", 1, 1},
		{"exactly one block", 256, 1},
		{"one over a block", 257, 2},
		{"many blocks", 1000, 4},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d)
			st := &fakeStream{h: 3}
			err := e.dispatch1D(backend.DriverContext{Driver: d, Stream: st}, &fakeFn{"k"}, c.total, int32(5), "x")
			require.NoError(t, err)
			ls := d.recorded()
			require.Len(t, ls, 1)
			assert.Equal(t, [3]int{c.wantGridX, 1, 1}, ls[0].grid)
			assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
			assert.Equal(t, []any{int32(5), "x"}, ls[0].args)
			assert.Same(t, st, ls[0].stream)
		})
	}

	t.Run("nil function is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		assert.ErrorContains(t, e.dispatch1D(backend.DriverContext{Driver: d}, nil, 10), "kernel function not found")
		assert.Empty(t, d.recorded())
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = errors.New("boom")
		e := engineWith(t, d)
		assert.ErrorIs(t, e.dispatch1D(backend.DriverContext{Driver: d}, &fakeFn{"k"}, 10), d.launchErr)
	})
}

func TestMathEngineBase_dispatch2D(t *testing.T) {
	cases := []struct {
		name         string
		x, y         int
		wantX, wantY int
	}{
		{"zero extents launch one block", 0, 0, 1, 1},
		{"exact tile", 16, 16, 1, 1},
		{"x spills into second tile", 17, 16, 2, 1},
		{"y spills into second tile", 16, 33, 1, 3},
		{"large", 100, 40, 7, 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d)
			require.NoError(t, e.dispatch2D(backend.DriverContext{Driver: d}, &fakeFn{"k"}, c.x, c.y, int32(1)))
			ls := d.recorded()
			require.Len(t, ls, 1)
			assert.Equal(t, [3]int{c.wantX, c.wantY, 1}, ls[0].grid)
			assert.Equal(t, [3]int{16, 16, 1}, ls[0].block)
			assert.Equal(t, []any{int32(1)}, ls[0].args)
		})
	}

	t.Run("nil function is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		assert.ErrorContains(t, e.dispatch2D(backend.DriverContext{Driver: d}, nil, 4, 4), "kernel function not found")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = errors.New("boom")
		e := engineWith(t, d)
		assert.ErrorIs(t, e.dispatch2D(backend.DriverContext{Driver: d}, &fakeFn{"k"}, 4, 4), d.launchErr)
	})
}

func TestMathEngineBase_Gemm(t *testing.T) {
	blasEngine := func(t *testing.T, d backend.GPUDriver) (*MathEngineBase, *mocks.MockBLASVendor) {
		t.Helper()
		v := newVendor(t)
		e := engineWith(t, d)
		e.Vendor = v
		e.BlasHandle = 0xB1A5
		return e, v
	}

	t.Run("row-major operands are swapped for column-major BLAS", func(t *testing.T) {
		d := newRecDriver(t)
		e, v := blasEngine(t, d)
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(uintptr(0xB1A5), uintptr(0)).Return(0).Once()
		calls := captureSgemm(v, 0)
		require.NoError(t, e.Gemm(false, false, 2, 3, 4, 2.0, p[0], 4, p[1], 3, 0.5, p[2], 3, nil))
		require.Len(t, *calls, 1)
		c := (*calls)[0]
		assert.Equal(t, uintptr(0xB1A5), c.handle)
		assert.Equal(t, 0, c.transa)
		assert.Equal(t, 0, c.transb)
		assert.Equal(t, 3, c.m)
		assert.Equal(t, 2, c.n)
		assert.Equal(t, 4, c.k)
		assert.Equal(t, float32(2.0), c.alpha)
		assert.Equal(t, float32(0.5), c.beta)
		assert.Equal(t, p[1].Uintptr(), c.a)
		assert.Equal(t, 3, c.lda)
		assert.Equal(t, p[0].Uintptr(), c.b)
		assert.Equal(t, 4, c.ldb)
		assert.Equal(t, p[2].Uintptr(), c.c)
		assert.Equal(t, 3, c.ldc)
	})

	t.Run("transpose flags are exchanged along with the operands", func(t *testing.T) {
		d := newRecDriver(t)
		e, v := blasEngine(t, d)
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(0).Maybe()
		calls := captureSgemm(v, 0)
		require.NoError(t, e.Gemm(true, false, 2, 3, 4, 1, p[0], 2, p[1], 3, 0, p[2], 3, nil))
		require.NoError(t, e.Gemm(false, true, 2, 3, 4, 1, p[0], 4, p[1], 4, 0, p[2], 3, nil))
		require.Len(t, *calls, 2)
		assert.Equal(t, 0, (*calls)[0].transa)
		assert.Equal(t, 1, (*calls)[0].transb)
		assert.Equal(t, 1, (*calls)[1].transa)
		assert.Equal(t, 0, (*calls)[1].transb)
	})

	t.Run("stream handle is bound to the BLAS handle", func(t *testing.T) {
		d := newRecDriver(t)
		e, v := blasEngine(t, d)
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(uintptr(0xB1A5), uintptr(42)).Return(0).Once()
		captureSgemm(v, 0)
		require.NoError(t, e.Gemm(false, false, 2, 2, 2, 1, p[0], 2, p[1], 2, 0, p[2], 2, &fakeStream{h: 42}))
	})

	t.Run("driver EnsureCurrent is entered and released", func(t *testing.T) {
		fd := &featureDriver{recDriver: newRecDriver(t)}
		e, v := blasEngine(t, fd)
		p := allocBufs(t, fd, 3)
		v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(0).Once()
		captureSgemm(v, 0)
		require.NoError(t, e.Gemm(false, false, 2, 2, 2, 1, p[0], 2, p[1], 2, 0, p[2], 2, nil))
		assert.Equal(t, 1, fd.current)
		assert.Equal(t, 1, fd.released)
	})

	t.Run("set stream failure is reported with vendor label and code", func(t *testing.T) {
		d := newRecDriver(t)
		e, v := blasEngine(t, d)
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(3).Once()
		err := e.Gemm(false, false, 2, 2, 2, 1, p[0], 2, p[1], 2, 0, p[2], 2, nil)
		assert.ErrorContains(t, err, "Fake set stream failed: code 3")
	})

	t.Run("sgemm failure is reported with vendor label and code", func(t *testing.T) {
		d := newRecDriver(t)
		e, v := blasEngine(t, d)
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(0).Once()
		captureSgemm(v, 5)
		err := e.Gemm(false, false, 2, 2, 2, 1, p[0], 2, p[1], 2, 0, p[2], 2, nil)
		assert.ErrorContains(t, err, "Fake sgemm failed: code 5")
	})

	t.Run("no BLAS handle delegates to the custom matmul kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_f32_kernel") // vendor mock has no SetStream/Sgemm expectations
		p := allocBufs(t, d, 3)
		require.NoError(t, e.Gemm(false, false, 2, 2, 2, 1, p[0], 2, p[1], 2, 0, p[2], 2, nil))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemm_f32_kernel", ls[0].name)
	})

	t.Run("mocked vendor lifecycle on a full engine", func(t *testing.T) {
		cd, e, st := newTestEngine(t)
		dA, _ := cd.Alloc(64)
		dB, _ := cd.Alloc(64)
		dC, _ := cd.Alloc(64)
		stream, err := cd.CreateStream()
		require.NoError(t, err)
		assert.NoError(t, e.Gemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, stream))
		assert.Equal(t, stream.Handle(), st.setStreamArg)

		st.failSetStream = true
		assert.Error(t, e.Gemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, nil))
		st.failSetStream = false

		st.failSgemm = true
		assert.Error(t, e.Gemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, nil))
	})
}

func TestMathEngineBase_gemmCustomFallback(t *testing.T) {
	t.Run("mma kernel is chosen for large transB fp32-compatible GEMM", func(t *testing.T) {
		fd := &featureDriver{recDriver: newRecDriver(t), rows: 256}
		e := engineWith(t, fd, "gemm_mma_kernel", "gemm_f32_kernel")
		p := allocBufs(t, fd, 3)
		require.NoError(t, e.gemmCustomFallback(false, true, 512, 256, 256, 1, p[0], 256, p[1], 256, 0, p[2], 256, nil))
		ls := fd.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemm_mma_kernel", ls[0].name)
		assert.Equal(t, [3]int{4, 2, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		require.Len(t, ls[0].args, 7)
		assert.Equal(t, uint32(512), ls[0].args[3])
		assert.Equal(t, uint32(256), ls[0].args[4])
		assert.Equal(t, uint32(256), ls[0].args[5])
		assert.Equal(t, uint32(0), ls[0].args[6])
	})

	mmaFallthrough := []struct {
		name  string
		rows  int
		m     int
		env   string
		kerns []string
	}{
		{"too few rows per block", 128, 256, "", []string{"gemm_mma_kernel", "gemm_f32_kernel"}},
		{"m below 32", 256, 16, "", []string{"gemm_mma_kernel", "gemm_f32_kernel"}},
		{"mma kernel not loaded", 256, 256, "", []string{"gemm_f32_kernel"}},
	}
	for _, c := range mmaFallthrough {
		t.Run(c.name, func(t *testing.T) {
			fd := &featureDriver{recDriver: newRecDriver(t), rows: c.rows}
			e := engineWith(t, fd, c.kerns...)
			p := allocBufs(t, fd, 3)
			k := 256
			if c.m == 16 {
				k = 256
			}
			require.NoError(t, e.gemmCustomFallback(false, true, c.m, 256, k, 1, p[0], k, p[1], k, 0, p[2], 256, nil))
			ls := fd.recorded()
			require.Len(t, ls, 1)
			assert.Equal(t, "gemm_f32_kernel", ls[0].name)
		})
	}

	t.Run("driver without GEMMRowsPerBlock skips mma", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_mma_kernel", "gemm_f32_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.gemmCustomFallback(false, true, 256, 256, 256, 1, p[0], 256, p[1], 256, 0, p[2], 256, nil))
		assert.Equal(t, "gemm_f32_kernel", d.recorded()[0].name)
	})

	t.Run("tiled kernel handles plain GEMM with explicit strides", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_f32_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.gemmCustomFallback(true, true, 40, 20, 8, 1, p[0], 40, p[1], 8, 0, p[2], 20, nil))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemm_f32_kernel", ls[0].name)
		assert.Equal(t, [3]int{3, 2, 1}, ls[0].grid)
		require.Len(t, ls[0].args, 11)
		assert.Equal(t, int32(1), ls[0].args[6])
		assert.Equal(t, int32(1), ls[0].args[7])
		assert.Equal(t, int32(40), ls[0].args[8])
		assert.Equal(t, int32(8), ls[0].args[9])
		assert.Equal(t, int32(20), ls[0].args[10])
	})

	t.Run("tiled plus axpby handles general alpha and beta", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_f32_kernel", "gemm_axpby_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.gemmCustomFallback(false, false, 40, 20, 8, 2, p[0], 8, p[1], 20, 0.5, p[2], 20, nil))
		ls := d.recorded()
		require.Len(t, ls, 2)
		assert.Equal(t, "gemm_f32_kernel", ls[0].name)
		assert.Equal(t, "gemm_axpby_kernel", ls[1].name)
		assert.Equal(t, float32(2), ls[1].args[5])
		assert.Equal(t, float32(0.5), ls[1].args[6])
	})

	t.Run("general alpha without the axpby kernel is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_f32_kernel")
		p := allocBufs(t, d, 3)
		err := e.gemmCustomFallback(false, false, 4, 4, 4, 2, p[0], 4, p[1], 4, 0, p[2], 4, nil)
		assert.ErrorContains(t, err, "gemm_axpby_kernel")
		assert.Empty(t, d.recorded())
	})

	t.Run("no kernels at all is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.ErrorContains(t, e.gemmCustomFallback(false, false, 2, 2, 2, 1, p[0], 2, p[1], 2, 0, p[2], 2, nil), "gemm_f32_kernel not loaded")
	})

	t.Run("full CPU-module engine handles alpha, beta and stride variants", func(t *testing.T) {
		cd, e, _ := newTestEngine(t)
		e.BlasHandle = 0
		dA, _ := cd.Alloc(64)
		dB, _ := cd.Alloc(64)
		dC, _ := cd.Alloc(64)
		assert.NoError(t, e.Gemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, nil))
		assert.NoError(t, e.Gemm(false, false, 2, 2, 2, 2.0, dA, 2, dB, 2, 0.0, dC, 2, nil))
		assert.NoError(t, e.Gemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 1.0, dC, 2, nil))
		assert.NoError(t, e.Gemm(false, false, 2, 2, 2, 1.0, dA, 4, dB, 2, 0.0, dC, 2, nil))
	})
}

func TestMathEngineBase_gemmTiledFallback(t *testing.T) {
	tiled, axpby := &fakeFn{"tiled"}, &fakeFn{"axpby"}

	t.Run("alpha one beta zero is a single tiled launch with caller strides", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		require.NoError(t, e.gemmTiledFallback(tiled, nil, false, false, 4, 5, 6, 1, p[0], 6, p[1], 5, 0, p[2], 9, nil))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "tiled", ls[0].name)
		assert.Equal(t, int32(9), ls[0].args[10])
		assert.Zero(t, d.syncCalls)
	})

	t.Run("general alpha beta runs tiled into scratch then axpby then syncs and frees", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		require.NoError(t, e.gemmTiledFallback(tiled, axpby, false, false, 4, 5, 6, 2, p[0], 6, p[1], 5, 1, p[2], 9, nil))
		ls := d.recorded()
		require.Len(t, ls, 2)
		assert.Equal(t, int32(5), ls[0].args[10], "scratch uses a dense ldc of n")
		tmp := ls[0].args[2]
		assert.Equal(t, tmp, ls[1].args[0])
		assert.Equal(t, p[2], ls[1].args[1])
		assert.Equal(t, int32(9), ls[1].args[4])
		assert.Equal(t, 1, d.syncCalls)
		require.Len(t, d.freed, 1)
		assert.Equal(t, tmp, d.freed[0])
	})

	t.Run("scratch allocation failure", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		d.failAllocsAfter(0)
		assert.Error(t, e.gemmTiledFallback(tiled, axpby, false, false, 4, 5, 6, 2, p[0], 6, p[1], 5, 0, p[2], 5, nil))
		assert.Empty(t, d.recorded())
	})

	t.Run("tiled launch failure stops before axpby", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErrFor = map[string]error{"tiled": errors.New("tiled boom")}
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		err := e.gemmTiledFallback(tiled, axpby, false, false, 4, 5, 6, 2, p[0], 6, p[1], 5, 0, p[2], 5, nil)
		assert.ErrorContains(t, err, "tiled boom")
		assert.Len(t, d.recorded(), 1)
		assert.Len(t, d.freed, 1)
	})

	t.Run("axpby launch failure", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErrFor = map[string]error{"axpby": errors.New("axpby boom")}
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		err := e.gemmTiledFallback(tiled, axpby, false, false, 4, 5, 6, 2, p[0], 6, p[1], 5, 0, p[2], 5, nil)
		assert.ErrorContains(t, err, "axpby boom")
	})

	t.Run("synchronize failure is returned", func(t *testing.T) {
		d := newRecDriver(t)
		d.syncErr = errors.New("sync boom")
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		err := e.gemmTiledFallback(tiled, axpby, false, false, 4, 5, 6, 2, p[0], 6, p[1], 5, 0, p[2], 5, nil)
		assert.ErrorIs(t, err, d.syncErr)
	})
}

func TestMathEngineBase_MatMul(t *testing.T) {
	setup := func(t *testing.T) (*MathEngineBase, *mocks.MockBLASVendor, *[]sgemmCall, []backend.DevicePtr, *recDriver) {
		t.Helper()
		d := newRecDriver(t)
		v := newVendor(t)
		e := engineWith(t, d)
		e.Vendor = v
		e.BlasHandle = 0xB1A5
		v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(0).Maybe()
		calls := captureSgemm(v, 0)
		return e, v, calls, allocBufs(t, d, 3), d
	}

	t.Run("natural strides", func(t *testing.T) {
		e, _, calls, p, d := setup(t)
		require.NoError(t, e.MatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 3, 4, false, false))
		require.Len(t, *calls, 1)
		c := (*calls)[0]
		assert.Equal(t, []int{3, 2, 4}, []int{c.m, c.n, c.k})
		assert.Equal(t, 3, c.lda)
		assert.Equal(t, 4, c.ldb)
		assert.Equal(t, 3, c.ldc)
		assert.Equal(t, float32(1), c.alpha)
		assert.Equal(t, float32(0), c.beta)
	})

	t.Run("transposed A uses lda of M", func(t *testing.T) {
		e, _, calls, p, d := setup(t)
		require.NoError(t, e.MatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 3, 4, true, false))
		c := (*calls)[0]
		assert.Equal(t, 2, c.ldb)
		assert.Equal(t, 1, c.transb)
	})

	t.Run("transposed B uses ldb of K", func(t *testing.T) {
		e, _, calls, p, d := setup(t)
		require.NoError(t, e.MatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 3, 4, false, true))
		c := (*calls)[0]
		assert.Equal(t, 4, c.lda)
		assert.Equal(t, 1, c.transa)
	})

	t.Run("context stream reaches the BLAS handle", func(t *testing.T) {
		d := newRecDriver(t)
		v := newVendor(t)
		e := engineWith(t, d)
		e.Vendor, e.BlasHandle = v, 0xB1A5
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(uintptr(0xB1A5), uintptr(9)).Return(0).Once()
		captureSgemm(v, 0)
		require.NoError(t, e.MatMul(backend.DriverContext{Driver: d, Stream: &fakeStream{h: 9}}, p[0], p[1], p[2], 2, 2, 2, false, false))
	})

	t.Run("BLAS failure propagates", func(t *testing.T) {
		d := newRecDriver(t)
		v := newVendor(t)
		e := engineWith(t, d)
		e.Vendor, e.BlasHandle = v, 0xB1A5
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(0).Maybe()
		captureSgemm(v, 4)
		assert.ErrorContains(t, e.MatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 2, 2, false, false), "code 4")
	})

	t.Run("full engine on mocked vendor, with and without BLAS", func(t *testing.T) {
		cd, e, _ := newTestEngine(t)
		dA, _ := cd.Alloc(64)
		dB, _ := cd.Alloc(64)
		dC, _ := cd.Alloc(64)
		ctx := backend.DriverContext{Driver: cd}
		assert.NoError(t, e.MatMul(ctx, dA, dB, dC, 2, 2, 2, false, false))
		e.BlasHandle = 0
		assert.NoError(t, e.MatMul(ctx, dA, dB, dC, 2, 2, 2, false, false))
	})
}

func TestMathEngineBase_MatMulCustom(t *testing.T) {
	t.Run("behaves exactly like MatMul", func(t *testing.T) {
		d := newRecDriver(t)
		v := newVendor(t)
		e := engineWith(t, d)
		e.Vendor, e.BlasHandle = v, 0xB1A5
		p := allocBufs(t, d, 3)
		v.EXPECT().SetStream(mock.Anything, mock.Anything).Return(0).Maybe()
		calls := captureSgemm(v, 0)
		ctx := backend.DriverContext{Driver: d}
		require.NoError(t, e.MatMul(ctx, p[0], p[1], p[2], 2, 3, 4, true, true))
		require.NoError(t, e.MatMulCustom(ctx, p[0], p[1], p[2], 2, 3, 4, true, true))
		require.Len(t, *calls, 2)
		a, b := (*calls)[0], (*calls)[1]
		a.callsTotal, b.callsTotal = 0, 0
		assert.Equal(t, a, b)
	})

	t.Run("errors propagate", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.Error(t, e.MatMulCustom(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 2, 2, false, false))
	})

	t.Run("full engine on mocked vendor", func(t *testing.T) {
		cd, e, _ := newTestEngine(t)
		dA, _ := cd.Alloc(64)
		dB, _ := cd.Alloc(64)
		dC, _ := cd.Alloc(64)
		assert.NoError(t, e.MatMulCustom(backend.DriverContext{Driver: cd}, dA, dB, dC, 2, 2, 2, true, true))
	})
}

func TestMathEngineBase_quantizedGEMV(t *testing.T) {
	quants := []struct {
		name          string
		q             backend.QuantType
		single, batch string
		sRows, bRows  int
		k             int
	}{
		{"Q4_K", backend.QUANT_Q_4_K, "gemv_q4_K_kernel", "gemv_batched_q4_K_kernel", 4, 4, 256},
		{"Q5_K", backend.QUANT_Q_5_K, "gemv_q5_K_kernel", "gemv_batched_q5_K_kernel", 4, 4, 256},
		{"Q6_K", backend.QUANT_Q_6_K, "gemv_q6_K_kernel", "gemv_batched_q6_K_kernel", 4, 2, 256},
		{"Q8_0", backend.QUANT_Q_8_0, "gemv_q8_0_kernel", "gemv_batched_q8_0_kernel", 8, 4, 64},
		{"Q4_0", backend.QUANT_Q_4_0, "gemv_q4_0_kernel", "gemv_batched_q4_0_kernel", 8, 4, 64},
		{"PQ2_0", backend.QUANT_PQ_2_0, "gemv_pq2_0_kernel", "gemv_batched_pq2_0_kernel", 8, 4, 128},
	}
	const n = 100
	for _, c := range quants {
		t.Run(c.name+" single row uses the GEMV kernel", func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, c.single, c.batch)
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, n, c.k, c.q)
			require.NoError(t, err)
			assert.True(t, done)
			ls := d.recorded()
			require.Len(t, ls, 1)
			assert.Equal(t, c.single, ls[0].name)
			assert.Equal(t, [3]int{(n + c.sRows - 1) / c.sRows, 1, 1}, ls[0].grid)
			assert.Equal(t, [3]int{64, 1, 1}, ls[0].block)
			assert.Equal(t, []any{p[0], p[1], p[2], uint32(c.k), uint32(n)}, ls[0].args)
		})

		t.Run(c.name+" small batch uses the batched kernel", func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, c.single, c.batch)
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 4, n, c.k, c.q)
			require.NoError(t, err)
			assert.True(t, done)
			ls := d.recorded()
			require.Len(t, ls, 1)
			assert.Equal(t, c.batch, ls[0].name)
			assert.Equal(t, [3]int{(n + c.bRows - 1) / c.bRows, 1, 1}, ls[0].grid)
			assert.Equal(t, []any{p[0], p[1], p[2], uint32(4), uint32(c.k), uint32(n)}, ls[0].args)
		})

		t.Run(c.name+" without batched kernel loops single-row launches over offset rows", func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, c.single)
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 3, n, c.k, c.q)
			require.NoError(t, err)
			assert.True(t, done)
			ls := d.recorded()
			require.Len(t, ls, 3)
			for _, l := range ls {
				assert.Equal(t, c.single, l.name)
				in := l.args[0].(backend.DevicePtr)
				out := l.args[2].(backend.DevicePtr)
				assert.Equal(t, int64(c.k*4), in.Size())
				assert.Equal(t, int64(n*4), out.Size())
			}
			assert.Equal(t, p[0].Uintptr()+uintptr(2*c.k*4), ls[2].args[0].(backend.DevicePtr).Uintptr())
			assert.Equal(t, p[2].Uintptr()+uintptr(2*n*4), ls[2].args[2].(backend.DevicePtr).Uintptr())
		})

		t.Run(c.name+" large batch loops even when batched kernel is loaded", func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, c.single, c.batch)
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 20, n, c.k, c.q)
			require.NoError(t, err)
			assert.True(t, done)
			assert.Len(t, d.recorded(), 20)
		})

		t.Run(c.name+" misaligned K is not handled", func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, c.single, c.batch)
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, n, c.k+1, c.q)
			require.NoError(t, err)
			assert.False(t, done)
			assert.Empty(t, d.recorded())
		})

		t.Run(c.name+" missing single kernel is not handled", func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, c.batch)
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, n, c.k, c.q)
			require.NoError(t, err)
			assert.False(t, done)
		})

		t.Run(c.name+" launch error is reported as handled", func(t *testing.T) {
			d := newRecDriver(t)
			d.launchErr = errors.New("boom")
			e := engineWith(t, d, c.single, c.batch)
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 20, n, c.k, c.q)
			assert.ErrorIs(t, err, d.launchErr)
			assert.True(t, done)
			assert.Len(t, d.recorded(), 1, "loop stops at the first failure")
		})
	}

	t.Run("fp16 single row launches one 1024-thread block per output row", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemv_f16_kernel", "gemv_batched_f16_kernel")
		p := allocBufs(t, d, 3)
		done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, n, 37, backend.QUANT_FP_16)
		require.NoError(t, err)
		assert.True(t, done, "no K alignment requirement")
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemv_f16_kernel", ls[0].name)
		assert.Equal(t, [3]int{n, 1, 1}, ls[0].grid)
		assert.Equal(t, [3]int{1024, 1, 1}, ls[0].block)
		assert.Equal(t, []any{p[0], p[1], p[2], uint32(37), uint32(n)}, ls[0].args)
	})

	t.Run("bf16 uses the bf16 kernels with the fp16 launch shapes and never falls back to dequantisation", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemv_bf16_kernel", "gemv_batched_bf16_kernel")
		p := allocBufs(t, d, 3)
		done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, n, 37, backend.QUANT_BF_16)
		require.NoError(t, err)
		assert.True(t, done)
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemv_bf16_kernel", ls[0].name)
		assert.Equal(t, [3]int{1024, 1, 1}, ls[0].block)
		d2 := newRecDriver(t)
		e2 := engineWith(t, d2, "gemv_bf16_kernel", "gemv_batched_bf16_kernel")
		p2 := allocBufs(t, d2, 3)
		done, err = e2.quantizedGEMV(backend.DriverContext{Driver: d2}, p2[0], p2[1], p2[2], 4, n, 64, backend.QUANT_BF_16)
		require.NoError(t, err)
		assert.True(t, done)
		assert.Equal(t, "gemv_batched_bf16_kernel", d2.recorded()[0].name)
	})

	t.Run("fp32 takes the dense path too, so that a program recorded with it allocates nothing", func(t *testing.T) {
		for m, want := range map[int][]string{1: {"gemv_f32_kernel"}, 4: {"gemv_batched_f32_kernel"}, 18: slices.Repeat([]string{"gemv_f32_kernel"}, 18)} {
			d := newRecDriver(t)
			e := engineWith(t, d, "gemv_f32_kernel", "gemv_batched_f32_kernel")
			p := allocBufs(t, d, 3)
			before := d.allocs
			require.NoError(t, e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], m, n, 37, false, false, backend.QUANT_FP_32))
			var got []string
			for _, l := range d.recorded() {
				got = append(got, l.name)
			}
			assert.Equal(t, want, got)
			assert.Equal(t, before, d.allocs)
		}
	})

	t.Run("fp16 small batch uses the batched kernel with one warp per row and the batch in the arguments", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemv_f16_kernel", "gemv_batched_f16_kernel")
		p := allocBufs(t, d, 3)
		done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 4, n, 64, backend.QUANT_FP_16)
		require.NoError(t, err)
		assert.True(t, done)
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemv_batched_f16_kernel", ls[0].name)
		assert.Equal(t, [3]int{(n + 7) / 8, 1, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		assert.Equal(t, []any{p[0], p[1], p[2], uint32(4), uint32(64), uint32(n)}, ls[0].args)
	})

	t.Run("fp16 without the batched kernel or with a large batch loops single-row launches", func(t *testing.T) {
		for _, m := range []int{3, 20} {
			d := newRecDriver(t)
			e := engineWith(t, d, "gemv_f16_kernel")
			p := allocBufs(t, d, 3)
			done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], m, n, 64, backend.QUANT_FP_16)
			require.NoError(t, err)
			assert.True(t, done)
			ls := d.recorded()
			require.Len(t, ls, m)
			assert.Equal(t, p[0].Uintptr()+uintptr((m-1)*64*4), ls[m-1].args[0].(backend.DevicePtr).Uintptr())
			assert.Equal(t, p[2].Uintptr()+uintptr((m-1)*n*4), ls[m-1].args[2].(backend.DevicePtr).Uintptr())
		}
	})

	t.Run("fp16 missing kernel is not handled and launch errors are reported", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, n, 64, backend.QUANT_FP_16)
		require.NoError(t, err)
		assert.False(t, done)

		d2 := newRecDriver(t)
		d2.launchErr = errors.New("boom")
		e2 := engineWith(t, d2, "gemv_f16_kernel")
		p2 := allocBufs(t, d2, 3)
		done, err = e2.quantizedGEMV(backend.DriverContext{Driver: d2}, p2[0], p2[1], p2[2], 20, n, 64, backend.QUANT_FP_16)
		assert.ErrorIs(t, err, d2.launchErr)
		assert.True(t, done)
		assert.Len(t, d2.recorded(), 1, "loop stops at the first failure")
	})

	t.Run("degenerate dimensions are not handled", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemv_q4_K_kernel")
		p := allocBufs(t, d, 3)
		ctx := backend.DriverContext{Driver: d}
		for _, dims := range [][3]int{{0, 8, 256}, {1, 0, 256}, {1, 8, 0}, {-1, 8, 256}} {
			done, err := e.quantizedGEMV(ctx, p[0], p[1], p[2], dims[0], dims[1], dims[2], backend.QUANT_Q_4_K)
			assert.NoError(t, err)
			assert.False(t, done, "dims %v", dims)
		}
		assert.Empty(t, d.recorded())
	})

	t.Run("quant types without a GEMV kernel are not handled", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemv_q4_K_kernel")
		p := allocBufs(t, d, 3)
		done, err := e.quantizedGEMV(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, 8, 256, backend.QUANT_FP_8)
		assert.NoError(t, err)
		assert.False(t, done)
	})
}

func TestMathEngineBase_QuantizedMatMulHalf(t *testing.T) {
	t.Run("launches gemm_mma over 64x64 tiles with the format's code", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_mma_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.QuantizedMatMulHalf(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 70, 130, 256, backend.QUANT_Q_4_K))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemm_mma_kernel", ls[0].name)
		assert.Equal(t, [3]int{3, 2, 1}, ls[0].grid)
		assert.Equal(t, []any{uint32(70), uint32(256), uint32(130), uint32(2)}, ls[0].args[3:])
	})
	t.Run("a format the kernel does not read is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemm_mma_kernel")
		p := allocBufs(t, d, 3)
		assert.Error(t, e.QuantizedMatMulHalf(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, 1, 1, backend.QUANT_FP_8))
	})
	t.Run("a missing kernel is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		assert.Error(t, e.QuantizedMatMulHalf(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, 1, 256, backend.QUANT_Q_4_K))
	})
}

func TestMathEngineBase_QuantizedMatMul(t *testing.T) {
	t.Run("GEMV fast path skips dequantization", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemv_q4_K_kernel")
		p := allocBufs(t, d, 3)
		before := d.allocs
		require.NoError(t, e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, 64, 256, false, false, backend.QUANT_Q_4_K))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "gemv_q4_K_kernel", ls[0].name)
		assert.Equal(t, before, d.allocs)
	})

	t.Run("GEMV launch error is returned", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = errors.New("boom")
		e := engineWith(t, d, "gemv_q4_K_kernel")
		p := allocBufs(t, d, 3)
		err := e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, 64, 256, false, false, backend.QUANT_Q_4_K)
		assert.ErrorIs(t, err, d.launchErr)
	})

	cases := []struct {
		name     string
		q        backend.QuantType
		kernel   string
		wantType int32
	}{
		{"Q4_K uses the one dequantizer with its quant type", backend.QUANT_Q_4_K, "dequantize_kernel", 12},
		{"Q6_K uses the one dequantizer with its quant type", backend.QUANT_Q_6_K, "dequantize_kernel", 14},
		{"other types use the generic dequantizer", backend.QUANT_FP_8, "dequantize_kernel", int32(backend.QUANT_FP_8)},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, c.kernel, "gemm_f32_kernel")
			p := allocBufs(t, d, 3)
			require.NoError(t, e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 4, 8, false, false, c.q))
			ls := d.recorded()
			require.Len(t, ls, 2)
			assert.Equal(t, c.kernel, ls[0].name)
			assert.Equal(t, int32(32), ls[0].args[2])
			assert.Equal(t, c.wantType, ls[0].args[3])
			assert.Equal(t, "gemm_f32_kernel", ls[1].name)
			assert.Equal(t, int32(0), ls[1].args[6], "A is not transposed")
			assert.Equal(t, int32(1), ls[1].args[7], "dequantized B is always consumed transposed")
			assert.Equal(t, ls[0].args[1], ls[1].args[1], "matmul reads the dequantized scratch")
			assert.Len(t, d.freed, 1, "scratch buffer is released")
		})
	}

	t.Run("transposed A bypasses the GEMV path", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "gemv_q4_K_kernel", "dequantize_kernel", "gemm_f32_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1, 4, 256, true, false, backend.QUANT_Q_4_K))
		ls := d.recorded()
		require.Len(t, ls, 2)
		assert.Equal(t, "dequantize_kernel", ls[0].name)
	})

	t.Run("scratch allocation failure", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "dequantize_kernel", "gemm_f32_kernel")
		p := allocBufs(t, d, 3)
		d.failAllocsAfter(0)
		assert.Error(t, e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 4, 8, false, false, backend.QUANT_FP_8))
		assert.Empty(t, d.recorded())
	})

	t.Run("missing dequantize kernel is an error and scratch is freed", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		err := e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 2, 2, false, false, backend.QUANT_FP_8)
		assert.ErrorContains(t, err, "dequantize kernel not loaded")
		assert.Len(t, d.freed, 1)
	})

	t.Run("missing k-quant dequantize kernels", func(t *testing.T) {
		for _, q := range []backend.QuantType{backend.QUANT_Q_4_K, backend.QUANT_Q_6_K} {
			d := newRecDriver(t)
			e := engineWith(t, d)
			p := allocBufs(t, d, 3)
			assert.Error(t, e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 2, 2, false, false, q))
		}
	})

	t.Run("matmul failure after dequantization is returned", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "dequantize_kernel")
		p := allocBufs(t, d, 3)
		err := e.QuantizedMatMul(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 2, 4, 8, false, false, backend.QUANT_FP_8)
		assert.ErrorContains(t, err, "gemm_f32_kernel not loaded")
	})
}

func TestMathEngineBase_Dequantize(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "dequantize_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.Dequantize(ctx, p[0], p[1], 1000, backend.QUANT_Q_8_0)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(1000), l.args[2])
					assert.Equal(t, int32(backend.QUANT_Q_8_0), l.args[3])
				})
			},
		})
	})
}

func TestReductionThreadsPerBlock(t *testing.T) {
	cases := []struct {
		n    int
		want int
	}{
		{n: 1, want: 64},
		{n: 32, want: 64},
		{n: 63, want: 64},
		{n: 64, want: 64},
		{n: 65, want: 128},
		{n: 127, want: 128},
		{n: 128, want: 128},
		{n: 200, want: 256},
		{n: 255, want: 256},
		{n: 256, want: 256},
		{n: 1024, want: 256},
		{n: 0, want: 64},
		{n: -1, want: 64},
	}
	for _, c := range cases {
		t.Run("n="+itoa(c.n), func(t *testing.T) {
			got := reductionThreadsPerBlock(c.n)
			assert.Equal(t, c.want, got)
			assert.Zero(t, got%WAVEFRONT_SIZE, "result must be a multiple of the wavefront size")
		})
	}
}

func TestTopKGroups(t *testing.T) {
	cases := []struct{ cores, want int }{
		{-1, 16}, {0, 16}, {1, 16}, {16, 16}, {17, 32}, {32, 32}, {33, 64}, {64, 64}, {1000, 64},
	}
	for _, c := range cases {
		t.Run("cores="+itoa(c.cores), func(t *testing.T) {
			assert.Equal(t, c.want, topKGroups(c.cores))
		})
	}
}

func TestMathEngineBase_RMSNorm(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "rmsnorm_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RMSNorm(ctx, p[0], p[1], p[2], 5, 64, 1e-5)
		},
		grid: [3]int{5, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, uint32(64), l.args[3])
				assert.Equal(t, uint32(backend.NORM_TYPE_STANDARD), l.args[4])
				assert.Equal(t, float32(1e-5), l.args[5])
			})
		},
	})

	t.Run("explicit norm type is forwarded", func(t *testing.T) {
		l := launchOnce(t, []string{"rmsnorm_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RMSNorm(ctx, p[0], p[1], p[2], 1, 4, 1e-5, backend.NORM_TYPE_GEMMA)
		})
		assert.Equal(t, uint32(backend.NORM_TYPE_GEMMA), l.args[4])
	})
}

func TestMathEngineBase_SoftCap(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "softcap_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.SoftCap(ctx, p[0], p[1], 30.0, 1000)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, float32(30), l.args[2])
					assert.Equal(t, int32(1000), l.args[3])
				})
			},
		})
	})
}

func TestMathEngineBase_Softmax(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "softmax_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Softmax(ctx, p[0], p[1], 3, 100, 1.0)
		},
		grid: [3]int{3, 1, 1}, block: [3]int{128, 1, 1}, nargs: 5,
	})

	t.Run("wide rows cap the block at 256 threads", func(t *testing.T) {
		l := launchOnce(t, []string{"softmax_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Softmax(ctx, p[0], p[1], 2, 5000, 0.5)
		})
		assert.Equal(t, [3]int{256, 1, 1}, l.block)
		assert.Equal(t, float32(0.5), l.args[4])
	})
}

func TestMathEngineBase_SwiGLU(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "swiglu_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.SwiGLU(ctx, p[0], p[1], p[2], 4000)
			},
			grid: [3]int{16, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(4000), l.args[3]) })
			},
		})
	})
}

func TestMathEngineBase_GeGLU(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "geglu_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.GeGLU(ctx, p[0], p[1], p[2], 4000)
			},
			grid: [3]int{16, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(4000), l.args[3]) })
			},
		})
	})
}

func TestMathEngineBase_ResidualAdd(t *testing.T) {
	runOpTests(t, vec1Spec("add_scaled_kernel", 5,
		func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.ResidualAdd(ctx, p[0], p[1], 1000)
		}))
}

func TestMathEngineBase_GELU(t *testing.T) {
	runOpTests(t, scalarSpec("gelu_kernel", func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
		return e.GELU(ctx, in, out, n)
	}))
}

func TestMathEngineBase_GELUTanh(t *testing.T) {
	runOpTests(t, scalarSpec("gelu_tanh_kernel", func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
		return e.GELUTanh(ctx, in, out, n)
	}))
}

func TestMathEngineBase_QuickGELU(t *testing.T) {
	runOpTests(t, vec4Spec("quick_gelu_kernel", func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
		return e.QuickGELU(ctx, in, out, n)
	}))
}

func TestMathEngineBase_ReLU(t *testing.T) {
	runOpTests(t, vec4Spec("relu_kernel", func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
		return e.ReLU(ctx, in, out, n)
	}))
}

func TestMathEngineBase_SiLU(t *testing.T) {
	runOpTests(t, vec4Spec("silu_kernel", func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
		return e.SiLU(ctx, in, out, n)
	}))
}

func TestMathEngineBase_Sigmoid(t *testing.T) {
	runOpTests(t, vec4Spec("sigmoid_kernel", func(e *MathEngineBase, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
		return e.Sigmoid(ctx, in, out, n)
	}))
}

func TestMathEngineBase_LayerNorm(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "layernorm_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.LayerNorm(ctx, p[0], p[1], p[2], p[3], 2, 100, 1e-5)
			},
			grid: [3]int{2, 1, 1}, block: [3]int{128, 1, 1}, nargs: 6,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(100), l.args[4])
					assert.Equal(t, float32(1e-5), l.args[5])
				})
			},
		})
	})
}

func TestMathEngineBase_RoPE2D3D(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "rope2d3d_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.RoPE2D3D(ctx, p[0], p[1], 2, 10, 100, 64, 32, 10000.0)
			},
			grid: [3]int{8, 1, 1}, block: [3]int{256, 1, 1}, nargs: 8,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, float32(10000), l.args[7]) })
			},
		})
	})
}

func TestMathEngineBase_VisionRoPE2D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "vision_rope2d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.VisionRoPE2D(ctx, p[0], p[1], p[2], p[3], 100, 8, 64, 10000.0)
		},
		grid: [3]int{100, 1, 1}, block: [3]int{256, 1, 1}, nargs: 8,
	})
}

func TestMathEngineBase_Gemma4VisionRoPE(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "gemma4_vision_rope_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Gemma4VisionRoPE(ctx, p[0], p[1], p[2], p[3], 100, 8, 64, 10000.0)
		},
		grid: [3]int{50, 1, 1}, block: [3]int{256, 1, 1}, nargs: 8,
	})
}

func TestMathEngineBase_Conv2D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "conv2d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Conv2D(ctx, p[0], p[1], p[2], p[3], 2, 3, 4, 32, 32, 3, 3, 1, 1, 1, 1)
		},
		// 32x32 outputs -> 4x4 tiles of 8; 2 batch items x 1 tile of 8 channels -> 1 block of 4
		grid: [3]int{4, 4, 1}, block: [3]int{8, 8, 4}, nargs: 15,
	})

	t.Run("output extent follows stride and padding", func(t *testing.T) {
		l := launchOnce(t, []string{"conv2d_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Conv2D(ctx, p[0], p[1], p[2], p[3], 1, 1, 3, 64, 64, 3, 3, 2, 2, 0, 0)
		})
		// outW = outH = (64-3)/2+1 = 31 -> 4 tiles of 8
		assert.Equal(t, [3]int{4, 4, 1}, l.grid)
	})
	t.Run("output channels are tiled by 8 and the tiles grouped by 4 per block", func(t *testing.T) {
		l := launchOnce(t, []string{"conv2d_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Conv2D(ctx, p[0], p[1], p[2], p[3], 3, 4, 33, 8, 8, 3, 3, 1, 1, 1, 1)
		})
		// 33 channels -> 5 tiles; 3 batch items -> 15 tiles -> 4 blocks of 4
		assert.Equal(t, [3]int{1, 1, 4}, l.grid)
		assert.Equal(t, [3]int{8, 8, 4}, l.block)
	})
}

func TestMathEngineBase_DepthwiseConv2D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "depthwise_conv2d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.DepthwiseConv2D(ctx, p[0], p[1], p[2], p[3], 6, 8, 8, 3, 3, 1, 1, 1, 1, 8, 20)
		},
		grid: [3]int{2, 1, 6}, block: [3]int{16, 16, 1}, nargs: 15,
	})
}

func TestMathEngineBase_STFT(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "stft_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.STFT(ctx, p[0], p[1], 2, 1024, 512, 256, 512)
		},
		grid: [3]int{17, 3, 2}, block: [3]int{16, 1, 1}, nargs: 7,
	})
}

func TestMathEngineBase_STFTWithWindow(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "stft_custom_window_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.STFTWithWindow(ctx, p[0], p[1], p[2], 2, 1024, 512, 256, 512)
			},
			grid: [3]int{17, 3, 2}, block: [3]int{16, 1, 1}, nargs: 8,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(512), l.args[7]) })
			},
		})
	})
}

func TestMathEngineBase_ElementwiseMul(t *testing.T) {
	runOpTests(t, vec1Spec("mul_kernel", 4,
		func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.ElementwiseMul(ctx, p[0], p[1], p[2], 1000)
		}))
}

func TestMathEngineBase_ElementwiseAdd(t *testing.T) {
	runOpTests(t, vec1Spec("add_kernel", 4,
		func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.ElementwiseAdd(ctx, p[0], p[1], p[2], 1000)
		}))
}

func TestMathEngineBase_Scale(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "scale_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.Scale(ctx, p[0], p[1], 1000, 2.5)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(1000), l.args[2])
					assert.Equal(t, float32(2.5), l.args[3])
				})
			},
		})
	})
}

func TestMathEngineBase_BiasAdd(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "bias_add_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.BiasAdd(ctx, p[0], p[1], p[2], 40, 20)
		},
		grid: [3]int{3, 2, 1}, block: [3]int{16, 16, 1}, nargs: 5,
	})
}

func TestMathEngineBase_BiasAddNCHW(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "bias_add_nchw_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.BiasAddNCHW(ctx, p[0], p[1], p[2], 2, 8, 100)
		},
		grid: [3]int{7, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
	})
}

func TestMathEngineBase_GatherLogits(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "gather_logits_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.GatherLogits(ctx, p[0], p[1], p[2], 10, 1000, 30)
		},
		grid: [3]int{2, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(30), l.args[5]) })
		},
	})

	t.Run("batch below one is treated as one", func(t *testing.T) {
		l := launchOnce(t, []string{"gather_logits_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.GatherLogits(ctx, p[0], p[1], p[2], 10, 1000, 0)
		})
		assert.Equal(t, int32(1), l.args[5])
		assert.Equal(t, [3]int{1, 1, 1}, l.grid)
	})
}

func TestMathEngineBase_EmbeddingLookup(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "embedding_lookup_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.EmbeddingLookup(ctx, p[0], p[1], 5, 1000, backend.QUANT_FP_32, 2.0)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(5), l.args[2])
				assert.Equal(t, int32(1000), l.args[3])
				assert.Equal(t, float32(2), l.args[5])
			})
		},
	})

	t.Run("zero scale defaults to one", func(t *testing.T) {
		l := launchOnce(t, []string{"embedding_lookup_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.EmbeddingLookup(ctx, p[0], p[1], 5, 64, backend.QUANT_FP_32, 0)
		})
		assert.Equal(t, float32(1), l.args[5])
	})
}

func TestMathEngineBase_BatchEmbeddingLookup(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "embedding_lookup_batched_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.BatchEmbeddingLookup(ctx, p[0], p[1], p[2], 7, 64, backend.QUANT_FP_32, 3.0)
		},
		grid: [3]int{7, 1, 1}, block: [3]int{256, 1, 1}, nargs: 7,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, float32(3), l.args[6]) })
		},
	})

	t.Run("zero scale defaults to one", func(t *testing.T) {
		l := launchOnce(t, []string{"embedding_lookup_batched_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.BatchEmbeddingLookup(ctx, p[0], p[1], p[2], 7, 64, backend.QUANT_FP_32, 0)
		})
		assert.Equal(t, float32(1), l.args[6])
	})
}

func TestMathEngineBase_GroupNorm(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "groupnorm_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.GroupNorm(ctx, p[0], p[1], p[2], p[3], 2, 8, 4, 4, 4, 1e-5)
		},
		grid: [3]int{4, 2, 1}, block: [3]int{backend.GroupNormThreads, 1, 1}, nargs: 12,
		extra: func(t *testing.T, l launch) {
			t.Run("the scalar arguments", func(t *testing.T) {
				assert.Equal(t, int32(1), l.args[10])
				assert.Equal(t, int32(1), l.args[11])
			})
		},
	})

	t.Run("nil gamma and beta are replaced by the input with flags cleared", func(t *testing.T) {
		var in backend.DevicePtr
		l := launchOnce(t, []string{"groupnorm_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			in = p[0]
			return e.GroupNorm(ctx, p[0], nil, nil, p[3], 1, 4, 2, 2, 2, 1e-5)
		})
		assert.Equal(t, in, l.args[1])
		assert.Equal(t, in, l.args[2])
		assert.Equal(t, int32(0), l.args[10])
		assert.Equal(t, int32(0), l.args[11])
	})
}

func TestMathEngineBase_BatchNorm1D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "batchnorm1d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.BatchNorm1D(ctx, p[0], p[1], p[2], p[3], p[4], p[5], 10, 100, 1e-5)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 9,
	})
}

func TestMathEngineBase_ConvTranspose2D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "conv_transpose2d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.ConvTranspose2D(ctx, p[0], p[1], p[2], p[3], 2, 3, 4, 8, 8, 2, 2, 2, 2, 0, 0)
		},
		grid: [3]int{16, 16, 8}, block: [3]int{1, 1, 1}, nargs: 15,
	})
}

func TestMathEngineBase_Concat(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "concat_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Concat(ctx, p[0], p[1], p[2], 10, 100, 60)
		},
		grid: [3]int{7, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
	})
}

func TestMathEngineBase_Slice(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "slice_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.Slice(ctx, p[0], p[1], 100, 50, 5, 20)
			},
			grid: [3]int{8, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(5), l.args[4])
					assert.Equal(t, int32(20), l.args[5])
				})
			},
		})
	})
}

func TestMathEngineBase_CrossAttention(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "cross_attention_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.CrossAttention(ctx, p[0], p[1], p[2], p[3], 2, 64, 64, 8, 64, 0.125)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 11,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, float32(0.125), l.args[9])
					assert.Equal(t, int32(0), l.args[10], "non-causal")
				})
			},
		})
	})
}

func TestMathEngineBase_CrossAttentionCausal(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "cross_attention_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.CrossAttentionCausal(ctx, p[0], p[1], p[2], p[3], 2, 64, 64, 8, 64, 0.125, true)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 11,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, int32(1), l.args[10], "causal flag") })
			},
		})
	})
}

func TestMathEngineBase_WindowedAttention(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "windowed_attention_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.WindowedAttention(ctx, p[0], p[1], p[2], p[3], p[4], 2, 100, 8, 64, 0.125, 0, 100)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 12,
	})

	wmmaName, rpw := backend.WindowedAttentionWMMAKernel(64)
	run := func(t *testing.T, wmma bool, headDim int, kernels ...string) launch {
		t.Helper()
		fd := &featureDriver{recDriver: newRecDriver(t), wmma: wmma}
		e := engineWith(t, fd, kernels...)
		p := allocBufs(t, fd, 5)
		require.NoError(t, e.WindowedAttention(backend.DriverContext{Driver: fd}, p[0], p[1], p[2], p[3], p[4], 2, 100, 8, headDim, 0.125, 0, 100))
		ls := fd.recorded()
		require.Len(t, ls, 1)
		return ls[0]
	}

	t.Run("WMMA kernel is used when the driver supports it", func(t *testing.T) {
		l := run(t, true, 64, "windowed_attention_kernel", string(wmmaName))
		assert.Equal(t, string(wmmaName), l.name)
		assert.Equal(t, [3]int{(100 + rpw - 1) / rpw, 8, 1}, l.grid)
		assert.Equal(t, [3]int{32, 1, 1}, l.block)
		assert.Len(t, l.args, 12)
	})

	fallbacks := []struct {
		name    string
		wmma    bool
		headDim int
		kerns   []string
	}{
		{"driver without WMMA support", false, 64, []string{"windowed_attention_kernel", string(wmmaName)}},
		{"WMMA kernel not loaded", true, 64, []string{"windowed_attention_kernel"}},
		{"head dim not a multiple of eight", true, 60, []string{"windowed_attention_kernel", string(wmmaName)}},
		{"head dim above 512", true, 520, []string{"windowed_attention_kernel", string(wmmaName)}},
	}
	for _, c := range fallbacks {
		t.Run("generic kernel for "+c.name, func(t *testing.T) {
			l := run(t, c.wmma, c.headDim, c.kerns...)
			assert.Equal(t, "windowed_attention_kernel", l.name)
			assert.Equal(t, [3]int{256, 1, 1}, l.block)
		})
	}
}

func TestMathEngineBase_Sqrt(t *testing.T) {
	runOpTests(t, vec1Spec("sqrt_kernel", 3, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
		return e.Sqrt(ctx, p[0], p[1], 1000)
	}))
}

func TestMathEngineBase_Exp(t *testing.T) {
	runOpTests(t, vec1Spec("exp_kernel", 3, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
		return e.Exp(ctx, p[0], p[1], 1000)
	}))
}

func TestMathEngineBase_LogEpsilon(t *testing.T) {
	runOpTests(t, vec1Spec("log_epsilon_kernel", 4, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
		return e.LogEpsilon(ctx, p[0], p[1], 1000, 1e-3)
	}))
}

func TestMathEngineBase_Clamp(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "clamp_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.Clamp(ctx, p[0], p[1], 1000, -1.5, 2.5)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 5,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, float32(-1.5), l.args[2])
					assert.Equal(t, float32(2.5), l.args[3])
					assert.Equal(t, int32(1000), l.args[4])
				})
			},
		})
	})
}

func TestMathEngineBase_NearestUpsample2D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "nearest_upsample2d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.NearestUpsample2D(ctx, p[0], p[1], 1, 3, 16, 16, 2)
		},
		grid: [3]int{12, 1, 1}, block: [3]int{256, 1, 1}, nargs: 7,
	})
}

func TestMathEngineBase_CFGGuidance(t *testing.T) {
	runOpTests(t, vec1Spec("cfg_guidance_kernel", 5, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
		return e.CFGGuidance(ctx, p[0], p[1], p[2], 1000, 7.5)
	}))
}

func TestMathEngineBase_EulerStep(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "euler_step_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.EulerStep(ctx, p[0], p[1], p[2], 1000, 0.1, 0.2, 0.3, 0.4)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 8,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, []any{float32(0.1), float32(0.2), float32(0.3), float32(0.4)}, l.args[4:])
				})
			},
		})
	})
}

func TestMathEngineBase_ComputeEulerSchedule(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "euler_schedule_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.ComputeEulerSchedule(ctx, p[0], p[1], p[2], p[3], p[4], 1000, 20, 0.0001, 0.02)
			},
			grid: [3]int{1, 1, 1}, block: [3]int{256, 1, 1}, nargs: 9,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(1000), l.args[5])
					assert.Equal(t, int32(20), l.args[6])
				})
			},
		})
	})
}

func TestMathEngineBase_ConcatDualEmb(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "concat_dual_emb_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.ConcatDualEmb(ctx, p[0], p[1], p[2], 40, 10, 10)
		},
		grid: [3]int{3, 2, 1}, block: [3]int{16, 16, 1}, nargs: 6,
	})
}

func TestMathEngineBase_Idefics3Merge(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "idefics3_merge_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Idefics3Merge(ctx, p[0], p[1], 16, 16, 2, 8)
		},
		grid: [3]int{8, 1, 1}, block: [3]int{256, 1, 1}, nargs: 6,
	})
}

func TestMathEngineBase_AddAndScale(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "add_and_scale_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.AddAndScale(ctx, p[0], p[1], p[2], 0.5, 1000)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 5,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, float32(0.5), l.args[3])
					assert.Equal(t, int32(1000), l.args[4])
				})
			},
		})
	})
}

func TestMathEngineBase_TransposePLE(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "transpose_ple_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.TransposePLE(ctx, p[0], p[1], 10, 5, 20)
		},
		grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 5,
	})
}

func TestMathEngineBase_Conv1D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "conv1d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.Conv1D(ctx, p[0], p[1], p[2], p[3], 4, 16, 100, 3, 1, 1, 1, 100)
		},
		grid: [3]int{4, 2, 1}, block: [3]int{32, 8, 1}, nargs: 12,
	})
}

func TestMathEngineBase_ConvTranspose1D(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "conv_transpose1d_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.ConvTranspose1D(ctx, p[0], p[1], p[2], p[3], 4, 16, 50, 4, 2, 1, 100)
		},
		grid: [3]int{4, 2, 1}, block: [3]int{32, 8, 1}, nargs: 11,
	})
}

func TestMathEngineBase_ELU(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "elu_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.ELU(ctx, p[0], p[1], 1000, 1.5)
			},
			grid: [3]int{4, 1, 1}, block: [3]int{256, 1, 1}, nargs: 4,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, float32(1.5), l.args[3]) })
			},
		})
	})
}

func TestMathEngineBase_VarianceNorm(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "variancenorm_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.VarianceNorm(ctx, p[0], p[1], p[2], 6, 64, 1e-6)
			},
			grid: [3]int{6, 1, 1}, block: [3]int{32, 1, 1}, nargs: 5,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, int32(64), l.args[3])
					assert.Equal(t, float32(1e-6), l.args[4])
				})
			},
		})
	})
}

func TestMathEngineBase_CachedSelfAttention(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "cached_self_attention_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.CachedSelfAttention(ctx, p[0], p[1], p[2], p[3], 8, 64, 128, 10, 0, 0.125)
			},
			grid: [3]int{8, 1, 1}, block: [3]int{32, 1, 1}, shared: 8576, nargs: 10,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) { assert.Equal(t, float32(0.125), l.args[9]) })
			},
		})
	})

	t.Run("a head whose scratch exceeds 32 KB of threadgroup memory is rejected", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 4)
		err := e.CachedSelfAttention(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], 8, backend.CachedSelfAttentionMaxHeadDim+1, 128, 10, 0, 1)
		assert.ErrorContains(t, err, "headDim=254 outside (0, 253]")
		assert.Empty(t, d.recorded())
	})

	t.Run("the widest head fills exactly 32 KB of threadgroup memory", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "cached_self_attention_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.CachedSelfAttention(ctx, p[0], p[1], p[2], p[3], 8, backend.CachedSelfAttentionMaxHeadDim, 128, 10, 0, 0.125)
			},
			grid: [3]int{8, 1, 1}, block: [3]int{32, 1, 1}, shared: 32 * 1024, nargs: 10,
		})
	})
}

func TestMathEngineBase_CachedSelfAttentionBatched(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "cached_self_attention_batched_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.CachedSelfAttentionBatched(ctx, p[0], p[1], p[2], p[3], 8, 64, 128, 0, 4, 10, 0.125)
		},
		grid: [3]int{8, 4, 1}, block: [3]int{32, 1, 1}, shared: 8576, nargs: 11,
	})

	t.Run("a head whose scratch exceeds 32 KB of threadgroup memory is rejected", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 4)
		err := e.CachedSelfAttentionBatched(backend.DriverContext{Driver: d}, p[0], p[1], p[2], p[3], 8, backend.CachedSelfAttentionMaxHeadDim+1, 128, 0, 4, 10, 1)
		assert.ErrorContains(t, err, "headDim=254 outside (0, 253]")
		assert.Empty(t, d.recorded())
	})
}

func TestMathEngineBase_RoPEInterleaved(t *testing.T) {
	t.Run("dispatches the kernel with its arguments", func(t *testing.T) {
		runOpTests(t, opSpec{
			kernel: "rope_interleaved_kernel",
			call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
				return e.RoPEInterleaved(ctx, p[0], p[1], 32, 8, 128, 5, 10000.0)
			},
			grid: [3]int{8, 1, 1}, block: [3]int{256, 1, 1}, nargs: 7,
			extra: func(t *testing.T, l launch) {
				t.Run("the scalar arguments", func(t *testing.T) {
					assert.Equal(t, uint32(32), l.args[2])
					assert.Equal(t, uint32(8), l.args[3])
					assert.Equal(t, int32(5), l.args[5])
				})
			},
		})
	})
}

func TestMathEngineBase_RoPEInterleavedBatched(t *testing.T) {
	runOpTests(t, opSpec{
		kernel: "rope_interleaved_batched_kernel",
		call: func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.RoPEInterleavedBatched(ctx, p[0], p[1], 4, 32, 8, 128, 0, 10000.0)
		},
		grid: [3]int{32, 4, 1}, block: [3]int{64, 1, 1}, nargs: 8,
	})
}

func TestMathEngineBase_RowScale(t *testing.T) {
	runOpTests(t, vec1Spec("row_scale_kernel", 5, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
		return e.RowScale(ctx, p[0], p[1], p[2], 10, 100)
	}))
}

func TestMathEngineBase_GPUTopKBatch(t *testing.T) {
	stage := []string{"topk_stage1_kernel", "topk_stage2_kernel"}

	t.Run("small vocab uses the single batch kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, append([]string{"topk_batch_kernel"}, stage...)...)
		p := allocBufs(t, d, 3)
		require.NoError(t, e.GPUTopKBatch(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 40, 4000, 3))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "topk_batch_kernel", ls[0].name)
		assert.Equal(t, [3]int{3, 1, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		assert.Equal(t, []any{p[0], p[1], p[2], int32(4000), int32(40)}, ls[0].args)
	})

	t.Run("batch below one is treated as one", func(t *testing.T) {
		l := launchOnce(t, []string{"topk_batch_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.GPUTopKBatch(ctx, p[0], p[1], p[2], 4, 100, 0)
		})
		assert.Equal(t, [3]int{1, 1, 1}, l.grid)
	})

	t.Run("large vocab runs the two-stage reduction", func(t *testing.T) {
		d := newRecDriver(t)
		d.cores = 8
		e := engineWith(t, d, append([]string{"topk_batch_kernel"}, stage...)...)
		p := allocBufs(t, d, 3)
		require.NoError(t, e.GPUTopKBatch(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 40, 10000, 2))
		ls := d.recorded()
		require.Len(t, ls, 2)
		assert.Equal(t, "topk_stage1_kernel", ls[0].name)
		assert.Equal(t, [3]int{16, 2, 1}, ls[0].grid)
		assert.Equal(t, []any{p[0], uint32(10000), uint32(40), uint32(16)}, []any{ls[0].args[0], ls[0].args[3], ls[0].args[4], ls[0].args[5]})
		assert.Equal(t, "topk_stage2_kernel", ls[1].name)
		assert.Equal(t, [3]int{2, 1, 1}, ls[1].grid)
		assert.Equal(t, uint32(16*40), ls[1].args[4])
		assert.Equal(t, uint32(40), ls[1].args[5])
	})

	t.Run("large vocab without stage kernels falls back to the batch kernel", func(t *testing.T) {
		l := launchOnce(t, []string{"topk_batch_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.GPUTopKBatch(ctx, p[0], p[1], p[2], 40, 10000, 2)
		})
		assert.Equal(t, "topk_batch_kernel", l.name)
	})

	t.Run("no kernels at all is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		err := e.GPUTopKBatch(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 4, 100, 1)
		assert.ErrorContains(t, err, "topk_batch kernel not loaded")
	})

	t.Run("stage failure is returned without trying the batch kernel", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErrFor = map[string]error{"topk_stage1_kernel": errors.New("stage1 boom")}
		e := engineWith(t, d, append([]string{"topk_batch_kernel"}, stage...)...)
		p := allocBufs(t, d, 3)
		err := e.GPUTopKBatch(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 40, 10000, 1)
		assert.ErrorContains(t, err, "stage1 boom")
		assert.Len(t, d.recorded(), 1)
	})

	t.Run("launch error of the batch kernel propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = errors.New("boom")
		e := engineWith(t, d, "topk_batch_kernel")
		p := allocBufs(t, d, 3)
		assert.ErrorIs(t, e.GPUTopKBatch(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 4, 100, 1), d.launchErr)
	})

	t.Run("full CPU-module engine accepts a top-k dispatch", func(t *testing.T) {
		cd, e, _ := newTestEngine(t)
		dA, _ := cd.Alloc(256)
		dB, _ := cd.Alloc(256)
		dC, _ := cd.Alloc(256)
		assert.NoError(t, e.GPUTopKBatch(backend.DriverContext{Driver: cd}, dA, dB, dC, 2, 16, 2))
	})
}

func TestMathEngineBase_topKTwoStage(t *testing.T) {
	stage := []string{"topk_stage1_kernel", "topk_stage2_kernel"}

	t.Run("missing stage kernels are not handled", func(t *testing.T) {
		for _, kerns := range [][]string{nil, {"topk_stage1_kernel"}, {"topk_stage2_kernel"}} {
			d := newRecDriver(t)
			e := engineWith(t, d, kerns...)
			p := allocBufs(t, d, 3)
			done, err := e.topKTwoStage(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 8, 9000, 1)
			assert.NoError(t, err)
			assert.False(t, done)
			assert.Empty(t, d.recorded())
		}
	})

	t.Run("group count shrinks until each group holds at least K candidates", func(t *testing.T) {
		d := newRecDriver(t)
		d.cores = 8
		e := engineWith(t, d, stage...)
		p := allocBufs(t, d, 3)
		done, err := e.topKTwoStage(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 1000, 8192, 1)
		require.NoError(t, err)
		assert.True(t, done)
		ls := d.recorded()
		require.Len(t, ls, 2)
		assert.Equal(t, 8, ls[0].grid[0])
		assert.Equal(t, uint32(8000), ls[1].args[4])
	})

	t.Run("group count bottoms out at one", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, stage...)
		p := allocBufs(t, d, 3)
		done, err := e.topKTwoStage(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 9000, 8192, 1)
		require.NoError(t, err)
		assert.True(t, done)
		assert.Equal(t, 1, d.recorded()[0].grid[0])
	})

	t.Run("scratch allocation failure is not handled", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, stage...)
		p := allocBufs(t, d, 3)
		d.failAllocsAfter(0)
		done, err := e.topKTwoStage(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 8, 9000, 1)
		assert.NoError(t, err)
		assert.False(t, done)
		assert.Empty(t, d.recorded())
	})

	t.Run("stage 2 failure is returned as handled", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErrFor = map[string]error{"topk_stage2_kernel": errors.New("stage2 boom")}
		e := engineWith(t, d, stage...)
		p := allocBufs(t, d, 3)
		done, err := e.topKTwoStage(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 8, 9000, 1)
		assert.ErrorContains(t, err, "stage2 boom")
		assert.True(t, done)
		assert.Len(t, d.recorded(), 2)
	})
}

func TestMathEngineBase_ensureTopKScratch(t *testing.T) {
	t.Run("first call allocates two buffers of n floats", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		v, i, err := e.ensureTopKScratch(100)
		require.NoError(t, err)
		assert.Equal(t, int64(400), v.Size())
		assert.Equal(t, int64(400), i.Size())
		assert.Equal(t, 100, e.topkScratchN)
	})

	t.Run("smaller request reuses the buffers", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		v1, i1, err := e.ensureTopKScratch(100)
		require.NoError(t, err)
		v2, i2, err := e.ensureTopKScratch(50)
		require.NoError(t, err)
		assert.Same(t, v1, v2)
		assert.Same(t, i1, i2)
		assert.Equal(t, 2, d.allocs)
	})

	t.Run("larger request retires and reallocates", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		v1, i1, err := e.ensureTopKScratch(100)
		require.NoError(t, err)
		v2, _, err := e.ensureTopKScratch(200)
		require.NoError(t, err)
		assert.NotSame(t, v1, v2)
		assert.Equal(t, 200, e.topkScratchN)
		assert.NotContains(t, d.freed, v1, "a replaced buffer is retired, not freed: compiled programs may still address it")
		assert.Contains(t, e.topkRetired, v1)
		assert.Contains(t, e.topkRetired, i1)
	})

	t.Run("first allocation failure", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		d.failAllocsAfter(0)
		v, i, err := e.ensureTopKScratch(10)
		assert.Error(t, err)
		assert.Nil(t, v)
		assert.Nil(t, i)
	})

	t.Run("second allocation failure releases the first buffer", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		d.failAllocsAfter(1)
		_, _, err := e.ensureTopKScratch(10)
		assert.Error(t, err)
		assert.Len(t, d.freed, 1)
		assert.Nil(t, e.topkPartV)
	})
}

func TestMathEngineBase_TransposePermute(t *testing.T) {
	t.Run("2D transpose launches with padded strides and permutation", func(t *testing.T) {
		l := launchOnce(t, []string{"transpose_permute_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.TransposePermute(ctx, p[0], p[1], []int{2, 3}, []int{1, 0})
		})
		assert.Equal(t, "transpose_permute_kernel", l.name)
		assert.Equal(t, [3]int{1, 1, 1}, l.grid)
		require.Len(t, l.args, 7)
		assert.Equal(t, int32(4), l.args[2])
		assert.Equal(t, int32(6), l.args[3])
		assert.Equal(t, [4]int32{6, 6, 3, 1}, l.args[4], "input strides")
		assert.Equal(t, [4]int32{6, 6, 2, 1}, l.args[5], "output strides")
		assert.Equal(t, [4]int32{0, 1, 3, 2}, l.args[6], "padded permutation")
	})

	t.Run("4D shape launches the kernel", func(t *testing.T) {
		l := launchOnce(t, []string{"transpose_permute_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.TransposePermute(ctx, p[0], p[1], []int{2, 3, 4, 5}, []int{0, 2, 1, 3})
		})
		assert.Equal(t, "transpose_permute_kernel", l.name)
		assert.Equal(t, [3]int{1, 1, 1}, l.grid)
		assert.Equal(t, int32(120), l.args[3])
		assert.Equal(t, [4]int32{0, 2, 1, 3}, l.args[6])
	})

	t.Run("identity permutation is a plain device copy", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 2)
		putF32(t, d, p[0], []float32{1, 2, 3, 4})
		require.NoError(t, e.TransposePermute(backend.DriverContext{Driver: d}, p[0], p[1], []int{2, 2}, []int{0, 1}))
		assert.Empty(t, d.recorded())
		assert.Equal(t, []float32{1, 2, 3, 4}, getF32(t, d, p[1], 4))
	})

	for _, c := range []struct {
		name  string
		shape []int
		perm  []int
	}{
		{"empty shape", nil, nil},
		{"more than four dimensions", []int{1, 1, 1, 1, 4}, []int{0, 1, 2, 3, 4}},
		{"permutation length mismatch", []int{2, 2}, []int{0}},
	} {
		t.Run("rejects "+c.name, func(t *testing.T) {
			d := newRecDriver(t)
			e := engineWith(t, d, "transpose_permute_kernel")
			p := allocBufs(t, d, 2)
			assert.ErrorContains(t, e.TransposePermute(backend.DriverContext{Driver: d}, p[0], p[1], c.shape, c.perm), "same length")
			assert.Empty(t, d.recorded())
		})
	}

	t.Run("missing kernel is an error for a real permutation", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 2)
		assert.ErrorContains(t, e.TransposePermute(backend.DriverContext{Driver: d}, p[0], p[1], []int{2, 3}, []int{1, 0}), "not loaded")
	})

	t.Run("copy failure propagates", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 2)
		err := e.TransposePermute(backend.DriverContext{Driver: d}, p[0], p[1], []int{100, 100}, []int{0, 1})
		assert.Error(t, err)
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = errors.New("boom")
		e := engineWith(t, d, "transpose_permute_kernel")
		p := allocBufs(t, d, 2)
		assert.ErrorIs(t, e.TransposePermute(backend.DriverContext{Driver: d}, p[0], p[1], []int{2, 2}, []int{1, 0}), d.launchErr)
	})

	t.Run("missing kernel with a real permutation must not silently copy", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 2)
		err := e.TransposePermute(backend.DriverContext{Driver: d}, p[0], p[1], []int{2, 3}, []int{1, 0})
		assert.Error(t, err)
	})
}

func TestMathEngineBase_TensorConcat(t *testing.T) {
	t.Run("no inputs is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 1)
		assert.NoError(t, e.TensorConcat(backend.DriverContext{Driver: d}, nil, p[0], 0, nil))
	})

	t.Run("single input is copied verbatim", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 2)
		putF32(t, d, p[0], []float32{7, 8, 9})
		require.NoError(t, e.TensorConcat(backend.DriverContext{Driver: d}, []backend.DevicePtr{p[0]}, p[1], 0, [][]int{{4}}))
		assert.Equal(t, []float32{7, 8, 9}, getF32(t, d, p[1], 3))
	})

	t.Run("single input copy failure propagates", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 1)
		small, err := d.Alloc(8)
		require.NoError(t, err)
		assert.Error(t, e.TensorConcat(backend.DriverContext{Driver: d}, []backend.DevicePtr{p[0]}, small, 0, nil))
	})

	t.Run("fewer shapes than inputs is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "concat_kernel")
		p := allocBufs(t, d, 3)
		err := e.TensorConcat(backend.DriverContext{Driver: d}, []backend.DevicePtr{p[0], p[1]}, p[2], 0, [][]int{{4}})
		assert.ErrorContains(t, err, "shapes length mismatch")
	})

	t.Run("two inputs along an inner dim use the concat kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "concat_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.TensorConcat(backend.DriverContext{Driver: d}, []backend.DevicePtr{p[0], p[1]}, p[2], 1, [][]int{{2, 3}, {2, 5}}))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "concat_kernel", ls[0].name)
		assert.Equal(t, []any{p[0], p[1], p[2], int32(2), int32(3), int32(5)}, ls[0].args)
	})

	t.Run("two inputs along the outer dim fold into one row", func(t *testing.T) {
		l := launchOnce(t, []string{"concat_kernel"}, func(e *MathEngineBase, ctx backend.DriverContext, p []backend.DevicePtr) error {
			return e.TensorConcat(ctx, []backend.DevicePtr{p[0], p[1]}, p[2], 0, [][]int{{2, 3}, {4, 3}})
		})
		assert.Equal(t, []any{int32(1), int32(6), int32(12)}, l.args[3:])
	})

	t.Run("two inputs without concat kernel is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		err := e.TensorConcat(backend.DriverContext{Driver: d}, []backend.DevicePtr{p[0], p[1]}, p[2], 0, [][]int{{4, 4}, {4, 4}})
		assert.ErrorContains(t, err, "concat kernel not loaded")
	})

	t.Run("three inputs along dim 1 interleave rows", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 4)
		putF32(t, d, p[0], []float32{1, 2})
		putF32(t, d, p[1], []float32{10, 11, 12, 13})
		putF32(t, d, p[2], []float32{100, 200})
		require.NoError(t, e.TensorConcat(backend.DriverContext{Driver: d}, p[:3], p[3], 1, [][]int{{2, 1}, {2, 2}, {2, 1}}))
		assert.Equal(t, []float32{1, 10, 11, 100, 2, 12, 13, 200}, getF32(t, d, p[3], 8))
	})

	t.Run("three inputs along dim 0 are appended", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 4)
		putF32(t, d, p[0], []float32{1, 2})
		putF32(t, d, p[1], []float32{3, 4})
		putF32(t, d, p[2], []float32{5, 6})
		require.NoError(t, e.TensorConcat(backend.DriverContext{Driver: d}, p[:3], p[3], 0, [][]int{{1, 2}, {1, 2}, {1, 2}}))
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6}, getF32(t, d, p[3], 6))
	})

	t.Run("three inputs copy failure propagates", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		p := allocBufs(t, d, 3)
		small, err := d.Alloc(4)
		require.NoError(t, err)
		err = e.TensorConcat(backend.DriverContext{Driver: d}, p, small, 0, [][]int{{1, 2}, {1, 2}, {1, 2}})
		assert.Error(t, err)
	})
}

func TestMathEngineBase_DispatchKernel(t *testing.T) {
	grid, tg := [3]uint32{4, 2, 1}, [3]uint32{32, 4, 1}

	t.Run("buffers precede scalar args and geometry is forwarded", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "rmsnorm_kernel")
		p := allocBufs(t, d, 2)
		st := &fakeStream{h: 5}
		require.NoError(t, e.DispatchKernel(backend.DriverContext{Driver: d, Stream: st}, "rmsnorm_kernel", grid, tg, p, []any{int32(4), float32(0.5)}))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, [3]int{4, 2, 1}, ls[0].grid)
		assert.Equal(t, [3]int{32, 4, 1}, ls[0].block)
		assert.Equal(t, []any{p[0], p[1], int32(4), float32(0.5)}, ls[0].args)
		assert.Same(t, st, ls[0].stream)
		assert.Zero(t, ls[0].shared)
	})

	t.Run("extra variadic ints are ignored", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "k")
		require.NoError(t, e.DispatchKernel(backend.DriverContext{Driver: d}, "k", grid, tg, nil, nil, 1, 2, 3))
		assert.Empty(t, d.recorded()[0].args)
	})

	t.Run("unknown kernel is an error", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		err := e.DispatchKernel(backend.DriverContext{Driver: d}, "not_a_real_kernel", grid, tg, nil, nil)
		assert.ErrorContains(t, err, "not_a_real_kernel")
		assert.ErrorContains(t, err, "not found")
		assert.Empty(t, d.recorded())
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = errors.New("boom")
		e := engineWith(t, d, "k")
		assert.ErrorIs(t, e.DispatchKernel(backend.DriverContext{Driver: d}, "k", grid, tg, nil, nil), d.launchErr)
	})

	t.Run("full CPU-module engine accepts a known kernel", func(t *testing.T) {
		cd, e, _ := newTestEngine(t)
		dA, _ := cd.Alloc(256)
		assert.NoError(t, e.DispatchKernel(backend.DriverContext{Driver: cd}, "rmsnorm_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{dA}, []any{int32(4)}))
	})
}

func TestMathEngineBase_HasKernel(t *testing.T) {
	e := engineWith(t, newRecDriver(t), "softmax_kernel")
	e.Kernels["nil_entry"] = nil

	t.Run("loaded kernel", func(t *testing.T) {
		assert.True(t, e.HasKernel("softmax_kernel"))
	})
	t.Run("unknown kernel", func(t *testing.T) {
		assert.False(t, e.HasKernel("nope"))
		assert.False(t, e.HasKernel(""))
	})
	t.Run("nil table entry counts as missing", func(t *testing.T) {
		assert.False(t, e.HasKernel("nil_entry"))
	})
	t.Run("engine loaded from the CPU module knows the custom kernels", func(t *testing.T) {
		_, full, _ := newTestEngine(t)
		assert.True(t, full.HasKernel("rmsnorm_kernel"))
	})
}

func TestMathEngineBase_Module(t *testing.T) {
	t.Run("nil before kernels are loaded", func(t *testing.T) {
		e := engineWith(t, newRecDriver(t))
		assert.Nil(t, e.Module())
	})
	t.Run("returns the loaded custom module", func(t *testing.T) {
		_, e, _ := newTestEngine(t)
		require.NotNil(t, e.Module())
		assert.Equal(t, e.CustomMod, e.Module())
	})
}

func TestMathEngineBase_SetKVCachePool(t *testing.T) {
	d := newRecDriver(t)
	e := engineWith(t, d)
	p := allocBufs(t, d, 2)

	t.Run("stores the pool", func(t *testing.T) {
		e.SetKVCachePool(p[0])
		assert.Same(t, p[0], e.KVCachePool)
	})
	t.Run("replaces a previous pool", func(t *testing.T) {
		e.SetKVCachePool(p[1])
		assert.Same(t, p[1], e.KVCachePool)
	})
	t.Run("nil clears the pool", func(t *testing.T) {
		e.SetKVCachePool(nil)
		assert.Nil(t, e.KVCachePool)
	})
}

func TestMathEngineBase_MaxThreadsPerThreadgroup(t *testing.T) {
	e := engineWith(t, newRecDriver(t), "softmax_kernel")
	t.Run("loaded kernel reports zero (not applicable on this backend)", func(t *testing.T) {
		assert.Equal(t, 0, e.MaxThreadsPerThreadgroup("softmax_kernel"))
	})
	t.Run("unknown kernel reports zero", func(t *testing.T) {
		assert.Equal(t, 0, e.MaxThreadsPerThreadgroup("anything"))
	})
}

func TestIsIdentityPerm(t *testing.T) {
	t.Run("identity and empty permutations", func(t *testing.T) {
		assert.True(t, isIdentityPerm(nil))
		assert.True(t, isIdentityPerm([]int{0, 1, 2}))
	})

	t.Run("swapped axes are not identity", func(t *testing.T) {
		assert.False(t, isIdentityPerm([]int{1, 0}))
	})
}

func TestMathEngineBase_KVTreeCompact(t *testing.T) {
	t.Run("fp32 pool", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "kv_tree_compact_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.KVTreeCompact(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 6, 2, 4, 1<<20, 0))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "kv_tree_compact_kernel", ls[0].name)
		assert.Equal(t, [3]int{6, 2, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		assert.Equal(t, []any{p[0], p[1], p[2], int32(4), uint64(1 << 20)}, ls[0].args)
	})

	t.Run("quantized pool passes the block size", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "kv_tree_compact_quant_kernel")
		p := allocBufs(t, d, 3)
		require.NoError(t, e.KVTreeCompact(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 6, 2, 4, 1<<20, 36))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, "kv_tree_compact_quant_kernel", ls[0].name)
		assert.Equal(t, []any{p[0], p[1], p[2], int32(4), uint64(1 << 20), int32(36)}, ls[0].args)
	})

	t.Run("nothing to move is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "kv_tree_compact_kernel")
		p := allocBufs(t, d, 3)
		assert.NoError(t, e.KVTreeCompact(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 0, 2, 4, 1, 0))
		assert.NoError(t, e.KVTreeCompact(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 6, 0, 4, 1, 0))
		assert.Empty(t, d.recorded())
	})

	t.Run("missing kernel names the variant", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "kv_tree_compact_kernel")
		p := allocBufs(t, d, 3)
		assert.ErrorContains(t, e.KVTreeCompact(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 6, 2, 4, 1, 36), "kv_tree_compact_quant_kernel not loaded")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = assert.AnError
		e := engineWith(t, d, "kv_tree_compact_kernel")
		p := allocBufs(t, d, 3)
		assert.ErrorIs(t, e.KVTreeCompact(backend.DriverContext{Driver: d}, p[0], p[1], p[2], 6, 2, 4, 1, 0), assert.AnError)
	})
}

func TestMathEngineBase_KShift(t *testing.T) {
	params := func(plane backend.DevicePtr) backend.KShiftParams {
		return backend.KShiftParams{Plane: plane, Slot0: 3, N: 5, Heads: 2, HeadStrideVecs: 64, HeadDim: 64, Theta: 10000, Delta: 7}
	}

	t.Run("fp32 interleaved launches one block per slot and head", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "kv_shift_k_kernel")
		plane := allocBufs(t, d, 1)[0]
		require.NoError(t, e.KShift(backend.DriverContext{Driver: d}, params(plane)))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, [3]int{5, 2, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		assert.Equal(t, []any{plane, int32(3), int32(5), int32(64), int32(64), int32(64), int32(0), float32(10000), int32(7), int32(0)}, ls[0].args)
	})

	t.Run("NeoX, partial rotary width and q8_0 are forwarded", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "kv_shift_k_kernel")
		plane := allocBufs(t, d, 1)[0]
		p := params(plane)
		p.NeoX, p.Rot, p.Quant = true, 32, backend.KV_QUANT_Q_8_0
		require.NoError(t, e.KShift(backend.DriverContext{Driver: d}, p))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, int32(32), ls[0].args[5])
		assert.Equal(t, int32(1), ls[0].args[6])
		assert.Equal(t, int32(1), ls[0].args[9])
	})

	t.Run("zero shift or empty range is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		plane := allocBufs(t, d, 1)[0]
		p := params(plane)
		p.Delta = 0
		assert.NoError(t, e.KShift(backend.DriverContext{Driver: d}, p))
		p = params(plane)
		p.N = 0
		assert.NoError(t, e.KShift(backend.DriverContext{Driver: d}, p))
		assert.Empty(t, d.recorded())
	})

	t.Run("invalid parameters are rejected before the kernel lookup", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		plane := allocBufs(t, d, 1)[0]
		cases := []struct {
			name string
			mut  func(p *backend.KShiftParams)
		}{
			{"unsupported quant", func(p *backend.KShiftParams) { p.Quant = "q4_0" }},
			{"head dim too large", func(p *backend.KShiftParams) { p.HeadDim = backend.KShiftMaxHeadDim + 1 }},
			{"nil plane", func(p *backend.KShiftParams) { p.Plane = nil }},
			{"no heads", func(p *backend.KShiftParams) { p.Heads = 0 }},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				p := params(plane)
				c.mut(&p)
				assert.ErrorContains(t, e.KShift(backend.DriverContext{Driver: d}, p), "kv_shift_k")
			})
		}
		assert.Empty(t, d.recorded())
	})

	t.Run("missing kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		plane := allocBufs(t, d, 1)[0]
		assert.ErrorContains(t, e.KShift(backend.DriverContext{Driver: d}, params(plane)), "kv_shift_k_kernel not loaded")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = assert.AnError
		e := engineWith(t, d, "kv_shift_k_kernel")
		plane := allocBufs(t, d, 1)[0]
		assert.ErrorIs(t, e.KShift(backend.DriverContext{Driver: d}, params(plane)), assert.AnError)
	})
}

func TestMathEngineBase_topKCandidates(t *testing.T) {
	cases := []struct {
		name         string
		cores, k, v  int
		wantG, wantN int
	}{
		{"few cores use the 16 group floor", 8, 8, 9000, 16, 128},
		{"many cores are capped at 64 groups", 1000, 8, 100000, 64, 512},
		{"group count shrinks until each group holds K", 8, 1000, 8192, 8, 8000},
		{"bottoms out at one group", 8, 100, 50, 1, 100},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			d := newRecDriver(t)
			d.cores = c.cores
			e := engineWith(t, d)
			g, n := e.topKCandidates(c.k, c.v)
			assert.Equal(t, c.wantG, g)
			assert.Equal(t, c.wantN, n)
		})
	}
}

func TestMathEngineBase_PrepareCall(t *testing.T) {
	topk := func(vocab, batch int) []any {
		return []any{nil, nil, nil, 8, vocab, batch}
	}
	stages := []string{"topk_stage1_kernel", "topk_stage2_kernel"}

	t.Run("two-stage top-K allocates its scratch up front", func(t *testing.T) {
		d := newRecDriver(t)
		d.cores = 8
		e := engineWith(t, d, stages...)
		require.NoError(t, e.PrepareCall("GPUTopKBatch", topk(9000, 2)))
		assert.Equal(t, 2*16*8, e.topkScratchN)
		assert.Equal(t, 2, d.allocs)
	})

	t.Run("batch below one is treated as one", func(t *testing.T) {
		d := newRecDriver(t)
		d.cores = 8
		e := engineWith(t, d, stages...)
		require.NoError(t, e.PrepareCall("GPUTopKBatch", topk(9000, 0)))
		assert.Equal(t, 16*8, e.topkScratchN)
	})

	t.Run("cases that need no scratch allocate nothing", func(t *testing.T) {
		cases := []struct {
			name    string
			method  string
			args    []any
			kernels []string
		}{
			{"other method", "Other", topk(9000, 2), stages},
			{"wrong argument count", "GPUTopKBatch", []any{1, 2}, stages},
			{"vocab below the two-stage threshold", "GPUTopKBatch", topk(8000, 2), stages},
			{"stage kernels missing", "GPUTopKBatch", topk(9000, 2), nil},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				d := newRecDriver(t)
				e := engineWith(t, d, c.kernels...)
				assert.NoError(t, e.PrepareCall(c.method, c.args))
				assert.Zero(t, d.allocs)
			})
		}
	})

	t.Run("allocation failure is returned", func(t *testing.T) {
		d := newRecDriver(t)
		d.failAllocsAfter(0)
		e := engineWith(t, d, stages...)
		assert.Error(t, e.PrepareCall("GPUTopKBatch", topk(9000, 2)))
	})
}

func TestMathEngineBase_getKernel(t *testing.T) {
	_, e, _ := newTestEngine(t)
	first := backend.KernelNames()[0]

	t.Run("returns the kernel the module carries under that name", func(t *testing.T) {
		assert.Same(t, e.Kernels[first], e.getKernel(first))
	})

	t.Run("returns nil for a name the module does not carry", func(t *testing.T) {
		assert.Nil(t, e.getKernel("missing_kernel"))
	})
}

func TestDenseGEMV(t *testing.T) {
	t.Run("every unquantised format has both kernels", func(t *testing.T) {
		for _, q := range []backend.QuantType{backend.QUANT_FP_32, backend.QUANT_FP_16, backend.QUANT_BF_16} {
			single, batched, ok := denseGEMV(q)
			assert.True(t, ok)
			assert.NotEmpty(t, single)
			assert.NotEmpty(t, batched)
		}
	})
	t.Run("a quantised one has none", func(t *testing.T) {
		_, _, ok := denseGEMV(backend.QUANT_Q_8_0)
		assert.False(t, ok)
	})
}
