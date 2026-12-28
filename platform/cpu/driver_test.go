package cpu

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
)

func TestWrapBytes(t *testing.T) {
	t.Run("wraps data and records its size", func(t *testing.T) {
		data := []byte{1, 2, 3, 4}
		p := WrapBytes(data)
		require.NotNil(t, p)
		assert.Equal(t, int64(4), p.Size())
		assert.Equal(t, data, p.Bytes())
	})

	t.Run("shares memory with the wrapped slice", func(t *testing.T) {
		data := []byte{1, 2, 3, 4}
		p := WrapBytes(data)
		p.Bytes()[0] = 9
		assert.Equal(t, byte(9), data[0])
	})

	t.Run("nil slice gives an empty pointer", func(t *testing.T) {
		p := WrapBytes(nil)
		require.NotNil(t, p)
		assert.Equal(t, int64(0), p.Size())
		assert.Equal(t, uintptr(0), p.Uintptr())
	})
}

func TestDevicePtr_Uintptr(t *testing.T) {
	t.Run("points at the first byte", func(t *testing.T) {
		data := make([]byte, 8)
		p := WrapBytes(data)
		assert.NotZero(t, p.Uintptr())
	})

	t.Run("offset is added to the base address", func(t *testing.T) {
		p := WrapBytes(make([]byte, 16))
		sub := p.Offset(5, 4)
		assert.Equal(t, p.Uintptr()+5, sub.Uintptr())
	})

	t.Run("empty buffer yields zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), WrapBytes(nil).Uintptr())
	})
}

func TestDevicePtr_Size(t *testing.T) {
	t.Run("full buffer", func(t *testing.T) {
		assert.Equal(t, int64(12), WrapBytes(make([]byte, 12)).Size())
	})

	t.Run("view reports its own size", func(t *testing.T) {
		sub := WrapBytes(make([]byte, 12)).Offset(4, 3)
		assert.Equal(t, int64(3), sub.Size())
	})
}

func TestDevicePtr_Offset(t *testing.T) {
	t.Run("returns a view sharing memory", func(t *testing.T) {
		data := []byte{0, 1, 2, 3, 4, 5}
		sub := WrapBytes(data).Offset(2, 3)
		require.NotNil(t, sub)
		assert.Equal(t, int64(3), sub.Size())
		cp, ok := sub.(*DevicePtr)
		require.True(t, ok)
		assert.Equal(t, byte(2), cp.Bytes()[0])
	})

	t.Run("offsets accumulate", func(t *testing.T) {
		data := []byte{0, 1, 2, 3, 4, 5}
		sub := WrapBytes(data).Offset(1, 5).Offset(2, 3)
		cp, ok := sub.(*DevicePtr)
		require.True(t, ok)
		assert.Equal(t, byte(3), cp.Bytes()[0])
	})

	t.Run("does not modify the receiver", func(t *testing.T) {
		p := WrapBytes(make([]byte, 8))
		_ = p.Offset(4, 2)
		assert.Equal(t, int64(8), p.Size())
		assert.Len(t, p.Bytes(), 8)
	})
}

func TestDevicePtr_RawPointer(t *testing.T) {
	t.Run("equals Uintptr", func(t *testing.T) {
		p := WrapBytes(make([]byte, 8)).Offset(3, 2)
		assert.Equal(t, p.Uintptr(), p.RawPointer())
	})

	t.Run("empty buffer is zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), WrapBytes(nil).RawPointer())
	})
}

func TestDevicePtr_Bytes(t *testing.T) {
	t.Run("whole buffer without offset", func(t *testing.T) {
		assert.Equal(t, []byte{1, 2, 3}, WrapBytes([]byte{1, 2, 3}).Bytes())
	})

	t.Run("starts at the offset", func(t *testing.T) {
		sub, ok := WrapBytes([]byte{1, 2, 3, 4}).Offset(2, 2).(*DevicePtr)
		require.True(t, ok)
		assert.Equal(t, []byte{3, 4}, sub.Bytes())
	})

	t.Run("offset at the end gives an empty slice", func(t *testing.T) {
		sub, ok := WrapBytes([]byte{1, 2}).Offset(2, 0).(*DevicePtr)
		require.True(t, ok)
		assert.Empty(t, sub.Bytes())
	})
}

func TestStream_Handle(t *testing.T) {
	t.Run("always zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), (&Stream{}).Handle())
	})
}

func TestNewDriver(t *testing.T) {
	t.Run("returns a usable driver", func(t *testing.T) {
		d := NewDriver()
		require.NotNil(t, d)
		assert.Equal(t, "cpu", d.Name())
	})

	t.Run("each call is independent", func(t *testing.T) {
		assert.NotSame(t, NewDriver(), NewDriver())
	})
}

func TestDriver_Init(t *testing.T) {
	t.Run("succeeds and is repeatable", func(t *testing.T) {
		d := NewDriver()
		assert.NoError(t, d.Init())
		assert.NoError(t, d.Init())
	})
}

func TestDriver_Name(t *testing.T) {
	t.Run("is cpu", func(t *testing.T) {
		assert.Equal(t, "cpu", NewDriver().Name())
	})
}

func TestDriver_Alloc(t *testing.T) {
	d := NewDriver()

	t.Run("allocates a zeroed buffer of the size", func(t *testing.T) {
		ptr, err := d.Alloc(64)
		require.NoError(t, err)
		require.NotNil(t, ptr)
		assert.Equal(t, int64(64), ptr.Size())
		assert.NotZero(t, ptr.Uintptr())
		cp, ok := ptr.(*DevicePtr)
		require.True(t, ok)
		assert.Equal(t, make([]byte, 64), cp.Bytes())
	})

	t.Run("zero size is allowed", func(t *testing.T) {
		ptr, err := d.Alloc(0)
		require.NoError(t, err)
		assert.Equal(t, int64(0), ptr.Size())
	})

	t.Run("negative size is rejected", func(t *testing.T) {
		ptr, err := d.Alloc(-1)
		assert.ErrorContains(t, err, "negative size")
		assert.Nil(t, ptr)
	})

	t.Run("allocations do not alias", func(t *testing.T) {
		a, err := d.Alloc(8)
		require.NoError(t, err)
		b, err := d.Alloc(8)
		require.NoError(t, err)
		assert.NotEqual(t, a.Uintptr(), b.Uintptr())
	})
}

func TestDriver_Free(t *testing.T) {
	d := NewDriver()

	t.Run("freeing an allocation succeeds", func(t *testing.T) {
		ptr, err := d.Alloc(16)
		require.NoError(t, err)
		assert.NoError(t, d.Free(ptr))
	})

	t.Run("nil is accepted", func(t *testing.T) {
		assert.NoError(t, d.Free(nil))
	})

	t.Run("double free is harmless", func(t *testing.T) {
		ptr, err := d.Alloc(16)
		require.NoError(t, err)
		assert.NoError(t, d.Free(ptr))
		assert.NoError(t, d.Free(ptr))
	})
}

func TestDriver_PrewarmMemory(t *testing.T) {
	d := NewDriver()

	t.Run("leaves the buffer untouched", func(t *testing.T) {
		ptr, err := d.Alloc(8)
		require.NoError(t, err)
		d.PrewarmMemory(ptr)
		assert.Equal(t, make([]byte, 8), ptr.(*DevicePtr).Bytes())
	})

	t.Run("nil does not panic", func(t *testing.T) {
		assert.NotPanics(t, func() { d.PrewarmMemory(nil) })
	})
}

func TestDriver_MemcpyH2D(t *testing.T) {
	d := NewDriver()

	t.Run("copies bytes into the buffer", func(t *testing.T) {
		ptr, err := d.Alloc(8)
		require.NoError(t, err)
		require.NoError(t, d.MemcpyH2D(ptr, []byte{1, 2, 3}))
		assert.Equal(t, []byte{1, 2, 3, 0, 0, 0, 0, 0}, ptr.(*DevicePtr).Bytes())
	})

	t.Run("honours the pointer offset", func(t *testing.T) {
		ptr, err := d.Alloc(8)
		require.NoError(t, err)
		require.NoError(t, d.MemcpyH2D(ptr.Offset(4, 4), []byte{7, 8}))
		assert.Equal(t, []byte{0, 0, 0, 0, 7, 8, 0, 0}, ptr.(*DevicePtr).Bytes())
	})

	t.Run("empty source is a no-op", func(t *testing.T) {
		ptr, err := d.Alloc(4)
		require.NoError(t, err)
		assert.NoError(t, d.MemcpyH2D(ptr, nil))
	})

	t.Run("nil destination is rejected", func(t *testing.T) {
		assert.ErrorContains(t, d.MemcpyH2D(nil, []byte{1}), "invalid device pointer type")
	})

	t.Run("foreign pointer type is rejected", func(t *testing.T) {
		foreign := mocks.NewMockDevicePtr(t)
		assert.ErrorContains(t, d.MemcpyH2D(foreign, []byte{1}), "invalid device pointer type")
	})

	t.Run("source larger than destination is rejected", func(t *testing.T) {
		ptr, err := d.Alloc(4)
		require.NoError(t, err)
		assert.ErrorContains(t, d.MemcpyH2D(ptr, make([]byte, 5)), "exceeds destination size")
	})
}

func TestDriver_MemcpyD2H(t *testing.T) {
	d := NewDriver()

	t.Run("reads bytes from the buffer", func(t *testing.T) {
		ptr := WrapBytes([]byte{1, 2, 3, 4})
		dst := make([]byte, 3)
		require.NoError(t, d.MemcpyD2H(dst, ptr))
		assert.Equal(t, []byte{1, 2, 3}, dst)
	})

	t.Run("round trip with H2D", func(t *testing.T) {
		ptr, err := d.Alloc(16)
		require.NoError(t, err)
		src := []byte("hello cpu driver")
		require.NoError(t, d.MemcpyH2D(ptr, src))
		dst := make([]byte, len(src))
		require.NoError(t, d.MemcpyD2H(dst, ptr))
		assert.Equal(t, src, dst)
	})

	t.Run("nil source is rejected", func(t *testing.T) {
		assert.Error(t, d.MemcpyD2H(make([]byte, 1), nil))
	})

	t.Run("destination larger than source is rejected", func(t *testing.T) {
		assert.Error(t, d.MemcpyD2H(make([]byte, 20), WrapBytes(make([]byte, 10))))
	})
}

func TestDriver_MemcpyD2HDirect(t *testing.T) {
	d := NewDriver()

	t.Run("reads from an offset view", func(t *testing.T) {
		view := WrapBytes([]byte{1, 2, 3, 4, 5}).Offset(2, 3)
		dst := make([]byte, 2)
		require.NoError(t, d.MemcpyD2HDirect(dst, view))
		assert.Equal(t, []byte{3, 4}, dst)
	})

	t.Run("empty destination is a no-op", func(t *testing.T) {
		assert.NoError(t, d.MemcpyD2HDirect(nil, WrapBytes([]byte{1})))
	})

	t.Run("nil source gives invalid pointer error", func(t *testing.T) {
		assert.ErrorContains(t, d.MemcpyD2HDirect(make([]byte, 1), nil), "invalid device pointer type")
	})

	t.Run("destination exceeding source size", func(t *testing.T) {
		err := d.MemcpyD2HDirect(make([]byte, 4), WrapBytes(make([]byte, 2)))
		assert.ErrorContains(t, err, "exceeds source size")
	})
}

func TestDriver_MemcpyD2D(t *testing.T) {
	d := NewDriver()

	t.Run("copies between buffers", func(t *testing.T) {
		src := WrapBytes([]byte{1, 2, 3, 4})
		dst := WrapBytes(make([]byte, 4))
		require.NoError(t, d.MemcpyD2D(dst, 0, src, 0, 4))
		assert.Equal(t, []byte{1, 2, 3, 4}, dst.Bytes())
	})

	t.Run("applies both offsets", func(t *testing.T) {
		src := WrapBytes([]byte{1, 2, 3, 4})
		dst := WrapBytes(make([]byte, 4))
		require.NoError(t, d.MemcpyD2D(dst, 2, src, 1, 2))
		assert.Equal(t, []byte{0, 0, 2, 3}, dst.Bytes())
	})

	t.Run("applies offsets of views", func(t *testing.T) {
		src := WrapBytes([]byte{1, 2, 3, 4}).Offset(2, 2)
		dstBase := WrapBytes(make([]byte, 4))
		require.NoError(t, d.MemcpyD2D(dstBase.Offset(1, 3), 1, src, 0, 2))
		assert.Equal(t, []byte{0, 0, 3, 4}, dstBase.Bytes())
	})

	t.Run("zero size is a no-op", func(t *testing.T) {
		assert.NoError(t, d.MemcpyD2D(WrapBytes(make([]byte, 1)), 0, WrapBytes(make([]byte, 1)), 0, 0))
	})

	t.Run("nil destination is rejected", func(t *testing.T) {
		err := d.MemcpyD2D(nil, 0, WrapBytes(make([]byte, 4)), 0, 2)
		assert.ErrorContains(t, err, "invalid destination")
	})

	t.Run("nil source is rejected", func(t *testing.T) {
		err := d.MemcpyD2D(WrapBytes(make([]byte, 4)), 0, nil, 0, 2)
		assert.ErrorContains(t, err, "invalid source")
	})

	t.Run("out of bounds on the destination", func(t *testing.T) {
		err := d.MemcpyD2D(WrapBytes(make([]byte, 4)), 3, WrapBytes(make([]byte, 8)), 0, 2)
		assert.ErrorContains(t, err, "out of bounds")
	})

	t.Run("out of bounds on the source", func(t *testing.T) {
		err := d.MemcpyD2D(WrapBytes(make([]byte, 8)), 0, WrapBytes(make([]byte, 4)), 3, 2)
		assert.ErrorContains(t, err, "out of bounds")
	})
}

func TestDriver_MemcpyH2DAsync(t *testing.T) {
	d := NewDriver()

	t.Run("behaves like the synchronous copy", func(t *testing.T) {
		ptr, err := d.Alloc(4)
		require.NoError(t, err)
		s, err := d.CreateStream()
		require.NoError(t, err)
		require.NoError(t, d.MemcpyH2DAsync(ptr, []byte{5, 6}, s))
		assert.Equal(t, []byte{5, 6, 0, 0}, ptr.(*DevicePtr).Bytes())
	})

	t.Run("propagates errors", func(t *testing.T) {
		assert.Error(t, d.MemcpyH2DAsync(nil, []byte{1}, &Stream{}))
	})
}

func TestDriver_MemcpyD2HAsync(t *testing.T) {
	d := NewDriver()

	t.Run("behaves like the synchronous copy", func(t *testing.T) {
		dst := make([]byte, 2)
		require.NoError(t, d.MemcpyD2HAsync(dst, WrapBytes([]byte{8, 9, 10}), &Stream{}))
		assert.Equal(t, []byte{8, 9}, dst)
	})

	t.Run("propagates errors", func(t *testing.T) {
		assert.Error(t, d.MemcpyD2HAsync(make([]byte, 1), nil, &Stream{}))
	})
}

func TestDriver_MemcpyD2DAsync(t *testing.T) {
	d := NewDriver()

	t.Run("behaves like the synchronous copy", func(t *testing.T) {
		src := WrapBytes([]byte{1, 2, 3})
		dst := WrapBytes(make([]byte, 3))
		require.NoError(t, d.MemcpyD2DAsync(dst, 0, src, 0, 3, &Stream{}))
		assert.Equal(t, []byte{1, 2, 3}, dst.Bytes())
	})

	t.Run("propagates bounds errors", func(t *testing.T) {
		err := d.MemcpyD2DAsync(WrapBytes(make([]byte, 1)), 0, WrapBytes(make([]byte, 1)), 0, 5, &Stream{})
		assert.Error(t, err)
	})
}

func TestDriver_SetQoS(t *testing.T) {
	t.Run("accepts every class without effect", func(t *testing.T) {
		d := NewDriver()
		for _, q := range []backend.GPUQoS{backend.QO_S_BACKGROUND, backend.QO_S_DEFAULT, backend.QO_S_HIGH} {
			assert.NotPanics(t, func() { d.SetQoS(q) })
		}
	})
}

func TestDriver_CreateStream(t *testing.T) {
	t.Run("returns a cpu stream", func(t *testing.T) {
		s, err := NewDriver().CreateStream()
		require.NoError(t, err)
		require.NotNil(t, s)
		assert.IsType(t, &Stream{}, s)
		assert.Equal(t, uintptr(0), s.Handle())
	})
}

func TestDriver_CreateStreamWithQoS(t *testing.T) {
	t.Run("returns a cpu stream for each class", func(t *testing.T) {
		d := NewDriver()
		for _, q := range []backend.GPUQoS{backend.QO_S_BACKGROUND, backend.QO_S_DEFAULT, backend.QO_S_HIGH} {
			s, err := d.CreateStreamWithQoS(q)
			require.NoError(t, err)
			assert.IsType(t, &Stream{}, s)
		}
	})
}

func TestDriver_DestroyStream(t *testing.T) {
	d := NewDriver()

	t.Run("destroys a created stream", func(t *testing.T) {
		s, err := d.CreateStream()
		require.NoError(t, err)
		assert.NoError(t, d.DestroyStream(s))
	})

	t.Run("nil stream is accepted", func(t *testing.T) {
		assert.NoError(t, d.DestroyStream(nil))
	})
}

func TestDriver_SynchronizeDevice(t *testing.T) {
	t.Run("returns immediately without error", func(t *testing.T) {
		assert.NoError(t, NewDriver().SynchronizeDevice())
	})
}

func TestDriver_LoadModule(t *testing.T) {
	d := NewDriver()

	t.Run("returns a lenient stub module", func(t *testing.T) {
		mod, err := d.LoadModule([]byte("ignored"))
		require.NoError(t, err)
		require.NotNil(t, mod)
		m, ok := mod.(*Module)
		require.True(t, ok)
		assert.False(t, m.strict)
		assert.Equal(t, uintptr(0), mod.Handle())
	})

	t.Run("nil data is accepted", func(t *testing.T) {
		mod, err := d.LoadModule(nil)
		require.NoError(t, err)
		assert.NotNil(t, mod)
	})
}

func TestDriver_CommitDeferred(t *testing.T) {
	d := NewDriver()

	t.Run("no-op for a stream", func(t *testing.T) {
		assert.NoError(t, d.CommitDeferred(&Stream{}))
	})

	t.Run("no-op for nil", func(t *testing.T) {
		assert.NoError(t, d.CommitDeferred(nil))
	})
}

func TestDriver_CoreCount(t *testing.T) {
	t.Run("at least one core", func(t *testing.T) {
		assert.GreaterOrEqual(t, NewDriver().CoreCount(), 1)
	})
}

func TestDriver_StreamKernels(t *testing.T) {
	t.Run("the kernels are always there", func(t *testing.T) {
		assert.True(t, NewDriver().StreamKernels())
	})
}

func TestDriver_Close(t *testing.T) {
	t.Run("returns no error", func(t *testing.T) {
		assert.NoError(t, NewDriver().Close())
	})
}

func TestCPUIndirectComputeCommand_SetComputePipelineState(t *testing.T) {
	t.Run("stores the pipeline", func(t *testing.T) {
		c := newTestCommand()
		fn := &Function{name: "k"}
		c.SetComputePipelineState(fn)
		assert.Same(t, fn, c.pipeline)
	})

	t.Run("later call replaces the pipeline", func(t *testing.T) {
		c := newTestCommand()
		c.SetComputePipelineState(&Function{name: "a"})
		b := &Function{name: "b"}
		c.SetComputePipelineState(b)
		assert.Same(t, b, c.pipeline)
	})
}

func TestCPUIndirectComputeCommand_SetKernelBuffer(t *testing.T) {
	t.Run("records buffer and offset by index", func(t *testing.T) {
		c := newTestCommand()
		p := WrapBytes(make([]byte, 8))
		c.SetKernelBuffer(p, 4, 2)
		assert.Same(t, p, c.buffers[2])
		assert.Equal(t, int64(4), c.offsets[2])
	})

	t.Run("rebinding an index overwrites it", func(t *testing.T) {
		c := newTestCommand()
		a, b := WrapBytes(make([]byte, 4)), WrapBytes(make([]byte, 4))
		c.SetKernelBuffer(a, 1, 0)
		c.SetKernelBuffer(b, 2, 0)
		assert.Same(t, b, c.buffers[0])
		assert.Equal(t, int64(2), c.offsets[0])
		assert.Len(t, c.buffers, 1)
	})
}

func TestCPUIndirectComputeCommand_ConcurrentDispatchThreadgroups(t *testing.T) {
	t.Run("stores grid and block", func(t *testing.T) {
		c := newTestCommand()
		c.ConcurrentDispatchThreadgroups([3]uint32{4, 2, 1}, [3]uint32{32, 1, 1})
		assert.Equal(t, [3]uint32{4, 2, 1}, c.gridDim)
		assert.Equal(t, [3]uint32{32, 1, 1}, c.blockDim)
	})
}

func TestCPUIndirectComputeCommand_SetBarrier(t *testing.T) {
	t.Run("sets the barrier flag", func(t *testing.T) {
		c := newTestCommand()
		assert.False(t, c.barrier)
		c.SetBarrier()
		assert.True(t, c.barrier)
	})
}

func TestCPUIndirectCommandBuffer_Handle(t *testing.T) {
	t.Run("returns the stored handle", func(t *testing.T) {
		assert.Equal(t, uintptr(7), (&CPUIndirectCommandBuffer{handle: 7}).Handle())
	})
}

func TestCPUIndirectCommandBuffer_CommandAtIndex(t *testing.T) {
	icb, err := NewDriver().NewPlannedCommandBuffer(2)
	require.NoError(t, err)

	t.Run("in range returns the stored command", func(t *testing.T) {
		a := icb.CommandAtIndex(1)
		assert.Same(t, icb.(*CPUIndirectCommandBuffer).commands[1], a)
	})

	t.Run("repeat lookups return the same command", func(t *testing.T) {
		assert.Same(t, icb.CommandAtIndex(0), icb.CommandAtIndex(0))
	})

	t.Run("out of range returns a scratch command that is usable", func(t *testing.T) {
		for _, idx := range []int{-1, 2, 99} {
			cmd, ok := icb.CommandAtIndex(idx).(*CPUIndirectComputeCommand)
			require.True(t, ok)
			assert.NotPanics(t, func() { cmd.SetKernelBuffer(WrapBytes(nil), 0, 0) })
		}
	})
}

func TestDriver_ExecutePlanned(t *testing.T) {
	d := NewDriver()

	t.Run("runs the bound kernels in order", func(t *testing.T) {
		var order []int
		fn := &Function{name: "ep_order", fn: func(kc *KernelCall) error {
			order = append(order, len(order))
			return nil
		}}
		icb := newBoundICB(t, d, 3, fn)
		require.NoError(t, d.ExecutePlanned(icb, 3, &Stream{}, nil))
		assert.Equal(t, []int{0, 1, 2}, order)
	})

	t.Run("command without kernel is unsupported", func(t *testing.T) {
		icb, err := d.NewPlannedCommandBuffer(1)
		require.NoError(t, err)
		assert.ErrorIs(t, d.ExecutePlanned(icb, 1, &Stream{}, nil), backend.ErrBatchUnsupported)
	})

	t.Run("foreign command buffer is unsupported", func(t *testing.T) {
		foreign := mocks.NewMockPlannedCommandBuffer(t)
		assert.ErrorIs(t, d.ExecutePlanned(foreign, 1, &Stream{}, nil), backend.ErrBatchUnsupported)
	})

	t.Run("zero commands run nothing", func(t *testing.T) {
		icb, err := d.NewPlannedCommandBuffer(2)
		require.NoError(t, err)
		assert.NoError(t, d.ExecutePlanned(icb, 0, &Stream{}, nil))
	})
}

func TestDriver_ExecutePlannedBulk(t *testing.T) {
	d := NewDriver()

	t.Run("runs the bound kernels", func(t *testing.T) {
		calls := 0
		fn := &Function{name: "epb_run", fn: func(kc *KernelCall) error { calls++; return nil }}
		icb := newBoundICB(t, d, 2, fn)
		require.NoError(t, d.ExecutePlannedBulk(icb, 2, &Stream{}, nil))
		assert.Equal(t, 2, calls)
	})

	t.Run("command without kernel is unsupported", func(t *testing.T) {
		icb, err := d.NewPlannedCommandBuffer(1)
		require.NoError(t, err)
		assert.ErrorIs(t, d.ExecutePlannedBulk(icb, 1, &Stream{}, nil), backend.ErrBatchUnsupported)
	})

	t.Run("foreign command buffer is unsupported", func(t *testing.T) {
		foreign := mocks.NewMockPlannedCommandBuffer(t)
		assert.ErrorIs(t, d.ExecutePlannedBulk(foreign, 1, &Stream{}, nil), backend.ErrBatchUnsupported)
	})
}

func TestDriver_NewPlannedCommandBuffer(t *testing.T) {
	d := NewDriver()

	t.Run("creates the requested number of commands", func(t *testing.T) {
		icb, err := d.NewPlannedCommandBuffer(4)
		require.NoError(t, err)
		cb, ok := icb.(*CPUIndirectCommandBuffer)
		require.True(t, ok)
		assert.Len(t, cb.commands, 4)
		assert.NotZero(t, icb.Handle())
	})

	t.Run("every command is distinct and ready for binding", func(t *testing.T) {
		icb, err := d.NewPlannedCommandBuffer(2)
		require.NoError(t, err)
		a := icb.CommandAtIndex(0)
		b := icb.CommandAtIndex(1)
		assert.NotSame(t, a, b)
		assert.NotPanics(t, func() { a.SetKernelBuffer(WrapBytes(nil), 0, 3) })
	})

	t.Run("zero commands", func(t *testing.T) {
		icb, err := d.NewPlannedCommandBuffer(0)
		require.NoError(t, err)
		assert.Empty(t, icb.(*CPUIndirectCommandBuffer).commands)
	})

	t.Run("negative count reports an error", func(t *testing.T) {
		_, err := d.NewPlannedCommandBuffer(-1)
		assert.Error(t, err)
	})
}

func TestDriver_RawCPUPointer(t *testing.T) {
	d := NewDriver()

	t.Run("points at the first byte of the buffer", func(t *testing.T) {
		p := WrapBytes([]byte{1, 2, 3})
		raw := d.RawCPUPointer(p)
		require.NotNil(t, raw)
		assert.Equal(t, uintptr(raw), p.Uintptr())
		assert.Equal(t, byte(1), *(*byte)(raw))
	})

	t.Run("applies the view offset", func(t *testing.T) {
		p := WrapBytes([]byte{1, 2, 3})
		raw := d.RawCPUPointer(p.Offset(2, 1))
		require.NotNil(t, raw)
		assert.Equal(t, byte(3), *(*byte)(raw))
	})

	t.Run("nil pointer gives nil", func(t *testing.T) {
		assert.Nil(t, d.RawCPUPointer(nil))
	})

	t.Run("empty buffer gives nil", func(t *testing.T) {
		assert.Nil(t, d.RawCPUPointer(WrapBytes(nil)))
	})

	t.Run("offset at or past the end gives nil", func(t *testing.T) {
		p := WrapBytes([]byte{1, 2})
		assert.Nil(t, d.RawCPUPointer(p.Offset(2, 0)))
		assert.Nil(t, d.RawCPUPointer(p.Offset(5, 0)))
	})

	t.Run("foreign pointer type gives nil", func(t *testing.T) {
		assert.Nil(t, d.RawCPUPointer(mocks.NewMockDevicePtr(t)))
	})
}
