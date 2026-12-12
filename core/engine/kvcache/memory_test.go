package kvcache

import (
	"errors"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/program"
)

func stateBytes() int64 { return int64(1024 * unsafe.Sizeof(program.VMRuntimeState{})) }

func TestNewMemoryManager(t *testing.T) {
	t.Run("holds the driver and nothing allocated", func(t *testing.T) {
		d := newCPUDriver(t)
		mgr := NewMemoryManager(d)
		require.NotNil(t, mgr)
		defer mgr.Close()
		assert.Same(t, d, mgr.driver)
		assert.Nil(t, mgr.dStateBuf)
		assert.Nil(t, mgr.dActPoolBuf)
	})
}

func TestMemoryManager_ActivationScratchpad(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var m *MemoryManager
		assert.Nil(t, m.ActivationScratchpad())
	})

	t.Run("returns the activation pool once ensured", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		defer mgr.Close()
		assert.Nil(t, mgr.ActivationScratchpad())
		require.NoError(t, mgr.EnsureBuffers(1000))
		require.NotNil(t, mgr.ActivationScratchpad())
		assert.Equal(t, int64(4000), mgr.ActivationScratchpad().Size())
	})
}

func TestMemoryManager_StateBuffer(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var m *MemoryManager
		assert.Nil(t, m.StateBuffer())
	})

	t.Run("returns the state block once ensured", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		defer mgr.Close()
		assert.Nil(t, mgr.StateBuffer())
		require.NoError(t, mgr.EnsureBuffers(8))
		require.NotNil(t, mgr.StateBuffer())
		assert.Equal(t, stateBytes(), mgr.StateBuffer().Size())
	})
}

func TestMemoryManager_SetPLEBuffers(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var m *MemoryManager
		assert.NotPanics(t, func() { m.SetPLEBuffers(nil, nil, nil) })
	})

	t.Run("stores the three buffers independently", func(t *testing.T) {
		d := newCPUDriver(t)
		a, err := d.Alloc(16)
		require.NoError(t, err)
		b, err := d.Alloc(32)
		require.NoError(t, err)
		c, err := d.Alloc(64)
		require.NoError(t, err)
		mgr := NewMemoryManager(d)
		mgr.SetPLEBuffers(a, b, c)
		assert.Equal(t, a, mgr.PLETokenEmbd())
		assert.Equal(t, b, mgr.PLEModelProj())
		assert.Equal(t, c, mgr.PLEProjNorm())
	})

	t.Run("a second call replaces the first", func(t *testing.T) {
		d := newCPUDriver(t)
		a, err := d.Alloc(16)
		require.NoError(t, err)
		mgr := NewMemoryManager(d)
		mgr.SetPLEBuffers(a, a, a)
		mgr.SetPLEBuffers(nil, nil, nil)
		assert.Nil(t, mgr.PLETokenEmbd())
		assert.Nil(t, mgr.PLEModelProj())
		assert.Nil(t, mgr.PLEProjNorm())
	})
}

func TestMemoryManager_PLETokenEmbd(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var m *MemoryManager
		assert.Nil(t, m.PLETokenEmbd())
	})

	t.Run("is unset until SetPLEBuffers", func(t *testing.T) {
		assert.Nil(t, NewMemoryManager(newCPUDriver(t)).PLETokenEmbd())
	})

	t.Run("returns the token-embedding slot, not the other two", func(t *testing.T) {
		d := newCPUDriver(t)
		a, _ := d.Alloc(16)
		b, _ := d.Alloc(32)
		mgr := NewMemoryManager(d)
		mgr.SetPLEBuffers(a, b, b)
		assert.Equal(t, int64(16), mgr.PLETokenEmbd().Size())
	})
}

func TestMemoryManager_PLEModelProj(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var m *MemoryManager
		assert.Nil(t, m.PLEModelProj())
	})

	t.Run("is unset until SetPLEBuffers", func(t *testing.T) {
		assert.Nil(t, NewMemoryManager(newCPUDriver(t)).PLEModelProj())
	})

	t.Run("returns the model-projection slot, not the other two", func(t *testing.T) {
		d := newCPUDriver(t)
		a, _ := d.Alloc(16)
		b, _ := d.Alloc(32)
		mgr := NewMemoryManager(d)
		mgr.SetPLEBuffers(a, b, a)
		assert.Equal(t, int64(32), mgr.PLEModelProj().Size())
	})
}

func TestMemoryManager_PLEProjNorm(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var m *MemoryManager
		assert.Nil(t, m.PLEProjNorm())
	})

	t.Run("is unset until SetPLEBuffers", func(t *testing.T) {
		assert.Nil(t, NewMemoryManager(newCPUDriver(t)).PLEProjNorm())
	})

	t.Run("returns the projection-norm slot, not the other two", func(t *testing.T) {
		d := newCPUDriver(t)
		a, _ := d.Alloc(16)
		b, _ := d.Alloc(32)
		mgr := NewMemoryManager(d)
		mgr.SetPLEBuffers(a, a, b)
		assert.Equal(t, int64(32), mgr.PLEProjNorm().Size())
	})
}

func TestMemoryManager_EnsureBuffers(t *testing.T) {
	t.Run("nil receiver or nil driver errors", func(t *testing.T) {
		var m *MemoryManager
		assert.Error(t, m.EnsureBuffers(1))
		assert.Error(t, (&MemoryManager{}).EnsureBuffers(1))
	})

	t.Run("allocates the state block and the activation pool", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		defer mgr.Close()
		require.NoError(t, mgr.EnsureBuffers(1000))
		require.NotNil(t, mgr.dStateBuf)
		require.NotNil(t, mgr.dActPoolBuf)
		assert.Equal(t, stateBytes(), mgr.dStateBuf.Size())
		assert.Equal(t, int64(4000), mgr.dActPoolBuf.Size())
	})

	t.Run("a repeated call with the same size keeps the buffers", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		defer mgr.Close()
		require.NoError(t, mgr.EnsureBuffers(1000))
		act, state := mgr.dActPoolBuf.Uintptr(), mgr.dStateBuf.Uintptr()
		require.NoError(t, mgr.EnsureBuffers(1000))
		assert.Equal(t, act, mgr.dActPoolBuf.Uintptr())
		assert.Equal(t, state, mgr.dStateBuf.Uintptr())
	})

	t.Run("a smaller request never shrinks the activation pool", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		defer mgr.Close()
		require.NoError(t, mgr.EnsureBuffers(1000))
		require.NoError(t, mgr.EnsureBuffers(10))
		assert.Equal(t, int64(4000), mgr.dActPoolBuf.Size())
	})

	t.Run("a larger request grows the activation pool and frees the old one", func(t *testing.T) {
		d := newCPUDriver(t)
		small, err := d.Alloc(8)
		require.NoError(t, err)
		state, err := d.Alloc(stateBytes())
		require.NoError(t, err)
		big, err := d.Alloc(400)
		require.NoError(t, err)

		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Free(small).Return(nil).Once()
		drv.EXPECT().Alloc(int64(400)).Return(big, nil).Once()

		mgr := &MemoryManager{driver: drv, dStateBuf: state, dActPoolBuf: small}
		require.NoError(t, mgr.EnsureBuffers(100))
		assert.Equal(t, big, mgr.dActPoolBuf)
	})

	t.Run("an allocation failure of either buffer is returned", func(t *testing.T) {
		boom := errors.New("out of memory")
		d := newCPUDriver(t)
		ptr, err := d.Alloc(8)
		require.NoError(t, err)

		sizes := []int64{stateBytes(), 400}
		for failAt := range sizes {
			drv := mocks.NewMockGPUDriver(t)
			for i := 0; i < failAt; i++ {
				drv.EXPECT().Alloc(sizes[i]).Return(ptr, nil).Once()
			}
			drv.EXPECT().Alloc(sizes[failAt]).Return(nil, boom).Once()

			mgr := &MemoryManager{driver: drv}
			assert.ErrorIs(t, mgr.EnsureBuffers(100), boom, "failure at allocation %d", failAt)
		}
	})

	t.Run("a failed growth does not leave a dangling freed buffer behind", func(t *testing.T) {
		d := newCPUDriver(t)
		small, err := d.Alloc(8)
		require.NoError(t, err)
		state, err := d.Alloc(stateBytes())
		require.NoError(t, err)

		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Free(small).Return(nil).Once()
		drv.EXPECT().Alloc(int64(400)).Return(nil, errors.New("out of memory")).Once()

		mgr := &MemoryManager{driver: drv, dStateBuf: state, dActPoolBuf: small}
		require.Error(t, mgr.EnsureBuffers(100))
		assert.Nil(t, mgr.dActPoolBuf)
	})
}

func TestMemoryManager_ensure(t *testing.T) {
	t.Run("allocates a missing buffer", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		var buf backend.DevicePtr
		require.NoError(t, mgr.ensure(&buf, 64))
		require.NotNil(t, buf)
		assert.Equal(t, int64(64), buf.Size())
		require.NoError(t, mgr.driver.Free(buf))
	})

	t.Run("keeps a buffer that is large enough", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		buf, err := mgr.driver.Alloc(64)
		require.NoError(t, err)
		before := buf.Uintptr()
		require.NoError(t, mgr.ensure(&buf, 32))
		assert.Equal(t, before, buf.Uintptr())
		require.NoError(t, mgr.driver.Free(buf))
	})
}

func TestMemoryManager_Close(t *testing.T) {
	t.Run("a nil receiver is a no-op", func(t *testing.T) {
		var mgr *MemoryManager
		assert.NoError(t, mgr.Close())
	})

	t.Run("a manager without buffers closes cleanly", func(t *testing.T) {
		assert.NoError(t, NewMemoryManager(newCPUDriver(t)).Close())
	})

	t.Run("releases the buffers it allocated", func(t *testing.T) {
		mgr := NewMemoryManager(newCPUDriver(t))
		require.NoError(t, mgr.EnsureBuffers(100))
		require.NoError(t, mgr.Close())
		assert.Nil(t, mgr.dStateBuf)
		assert.Nil(t, mgr.dActPoolBuf)
	})

	t.Run("frees every buffer exactly once, even when closed twice", func(t *testing.T) {
		d := newCPUDriver(t)
		bufs := make([]backend.DevicePtr, 2)
		for i := range bufs {
			p, err := d.Alloc(int64(8 * (i + 1)))
			require.NoError(t, err)
			bufs[i] = p
		}
		drv := mocks.NewMockGPUDriver(t)
		for _, b := range bufs {
			drv.EXPECT().Free(b).Return(nil).Once()
		}
		mgr := &MemoryManager{driver: drv, dStateBuf: bufs[0], dActPoolBuf: bufs[1]}
		require.NoError(t, mgr.Close())
		assert.NoError(t, mgr.Close())
	})

	t.Run("collects Free errors but still releases everything", func(t *testing.T) {
		d := newCPUDriver(t)
		bufs := make([]backend.DevicePtr, 2)
		for i := range bufs {
			p, err := d.Alloc(int64(8 * (i + 1)))
			require.NoError(t, err)
			bufs[i] = p
		}
		boom := errors.New("free failed")
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Free(mock.Anything).Return(boom).Times(2)
		mgr := &MemoryManager{driver: drv, dStateBuf: bufs[0], dActPoolBuf: bufs[1]}
		assert.ErrorIs(t, mgr.Close(), boom)
		assert.Nil(t, mgr.dStateBuf)
		assert.Nil(t, mgr.dActPoolBuf)
	})
}

func TestNewBufferPool(t *testing.T) {
	t.Run("starts with the driver and no free buffers", func(t *testing.T) {
		d := newCPUDriver(t)
		p := NewBufferPool(d)
		require.NotNil(t, p)
		assert.Same(t, d, p.driver)
		assert.NotNil(t, p.free)
		assert.Empty(t, p.free)
	})
}

func TestBufferPool_Get(t *testing.T) {
	t.Run("nil pool or nil driver errors", func(t *testing.T) {
		var p *BufferPool
		_, err := p.Get(100)
		assert.Error(t, err)
		_, err = (&BufferPool{}).Get(100)
		assert.Error(t, err)
	})

	t.Run("allocates fresh when the pool is empty", func(t *testing.T) {
		p := NewBufferPool(newCPUDriver(t))
		buf, err := p.Get(4096)
		require.NoError(t, err)
		require.NotNil(t, buf)
		assert.Equal(t, int64(4096), buf.Size())
	})

	t.Run("reuses a returned buffer of exactly the same size", func(t *testing.T) {
		p := NewBufferPool(newCPUDriver(t))
		buf, err := p.Get(8192)
		require.NoError(t, err)
		p.Put(buf)
		reused, err := p.Get(8192)
		require.NoError(t, err)
		assert.Equal(t, buf.Uintptr(), reused.Uintptr(), "must be the same buffer, not a new allocation")
		assert.Empty(t, p.free[8192])
	})

	t.Run("does not hand out a buffer of a different size", func(t *testing.T) {
		p := NewBufferPool(newCPUDriver(t))
		buf, err := p.Get(8192)
		require.NoError(t, err)
		p.Put(buf)
		other, err := p.Get(4096)
		require.NoError(t, err)
		assert.NotEqual(t, buf.Uintptr(), other.Uintptr())
		assert.Equal(t, int64(4096), other.Size())
		assert.Len(t, p.free[8192], 1)
	})

	t.Run("hands out cached buffers last-in first-out", func(t *testing.T) {
		p := NewBufferPool(newCPUDriver(t))
		a, _ := p.Get(64)
		b, _ := p.Get(64)
		p.Put(a)
		p.Put(b)
		first, _ := p.Get(64)
		second, _ := p.Get(64)
		assert.Equal(t, b.Uintptr(), first.Uintptr())
		assert.Equal(t, a.Uintptr(), second.Uintptr())
	})

	t.Run("an allocation failure is returned", func(t *testing.T) {
		boom := errors.New("out of memory")
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(int64(64)).Return(nil, boom)
		_, err := NewBufferPool(drv).Get(64)
		assert.ErrorIs(t, err, boom)
	})
}

func TestBufferPool_Put(t *testing.T) {
	t.Run("nil pool, nil driver and nil buffer are no-ops", func(t *testing.T) {
		var p *BufferPool
		assert.NotPanics(t, func() { p.Put(nil) })
		assert.NotPanics(t, func() { (&BufferPool{}).Put(nil) })

		d := newCPUDriver(t)
		buf, err := d.Alloc(16)
		require.NoError(t, err)
		assert.NotPanics(t, func() { (&BufferPool{}).Put(buf) })

		pool := NewBufferPool(d)
		pool.Put(nil)
		assert.Empty(t, pool.free)
	})

	t.Run("files a buffer under its own size", func(t *testing.T) {
		d := newCPUDriver(t)
		p := NewBufferPool(d)
		a, _ := d.Alloc(16)
		b, _ := d.Alloc(16)
		c, _ := d.Alloc(32)
		p.Put(a)
		p.Put(b)
		p.Put(c)
		assert.Len(t, p.free[16], 2)
		assert.Len(t, p.free[32], 1)
	})
}

func TestBufferPool_Clear(t *testing.T) {
	t.Run("nil pool and nil driver are no-ops", func(t *testing.T) {
		var p *BufferPool
		assert.NoError(t, p.Clear())
		assert.NoError(t, (&BufferPool{}).Clear())
	})

	t.Run("an empty pool clears without touching the driver", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t) // no calls expected
		assert.NoError(t, NewBufferPool(drv).Clear())
	})

	t.Run("frees every cached buffer and empties the pool", func(t *testing.T) {
		d := newCPUDriver(t)
		a, _ := d.Alloc(16)
		b, _ := d.Alloc(16)
		c, _ := d.Alloc(32)
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Free(a).Return(nil).Once()
		drv.EXPECT().Free(b).Return(nil).Once()
		drv.EXPECT().Free(c).Return(nil).Once()

		p := NewBufferPool(drv)
		p.Put(a)
		p.Put(b)
		p.Put(c)
		require.NoError(t, p.Clear())
		assert.Empty(t, p.free)
	})

	t.Run("buffers handed out before Clear are not freed", func(t *testing.T) {
		d := newCPUDriver(t)
		drv := mocks.NewMockGPUDriver(t)
		buf, _ := d.Alloc(16)
		drv.EXPECT().Alloc(int64(16)).Return(buf, nil).Once()
		p := NewBufferPool(drv)
		got, err := p.Get(16)
		require.NoError(t, err)
		require.NoError(t, p.Clear())
		assert.NotNil(t, got)
	})

	t.Run("the pool is usable again after Clear", func(t *testing.T) {
		p := NewBufferPool(newCPUDriver(t))
		buf, err := p.Get(128)
		require.NoError(t, err)
		p.Put(buf)
		require.NoError(t, p.Clear())
		p.Put(buf)
		assert.Len(t, p.free[128], 1)
	})
}

func TestNewTransformerWeightsLayout(t *testing.T) {
	layout := NewTransformerWeightsLayout(256, 512, 8, 4, 32)

	t.Run("records the dimensions", func(t *testing.T) {
		assert.Equal(t, 256, layout.HiddenDim)
		assert.Equal(t, 512, layout.IntermediateDim)
		assert.Equal(t, 8, layout.NumHeads)
		assert.Equal(t, 4, layout.NumKVHeads)
		assert.Equal(t, 32, layout.HeadDim)
	})

	t.Run("sizes the weights as hidden * intermediate float32s", func(t *testing.T) {
		assert.Equal(t, int64(256*512*4), layout.TotalBytes)
	})

	t.Run("uses the neutral defaults for every architecture-specific behaviour", func(t *testing.T) {
		assert.Equal(t, float32(1.0), layout.LayerOutputScale)
		assert.Equal(t, float32(1e-6), layout.RMSNormEPS)
		assert.Equal(t, float32(10000.0), layout.RoPETheta)
		assert.Equal(t, 32, layout.RotaryDim, "full rotary dimension by default")
		assert.Equal(t, -1, layout.RefKVLayer, "no KV sharing by default")
		assert.False(t, layout.IsSWA)
		assert.False(t, layout.RoPEHalfSplit, "interleaved RoPE is the default, NeoX must be opt-in")
		assert.False(t, layout.IsLinearAttn)
		assert.Zero(t, layout.AttnSoftcap)
		assert.Zero(t, layout.SlidingWindow)
	})
}

func TestNewTransformerWeightsLayoutQuantized(t *testing.T) {
	t.Run("records the dimensions and the same defaults as the plain layout", func(t *testing.T) {
		q := NewTransformerWeightsLayoutQuantized(256, 512, 8, 4, 32, "q4_k")
		assert.Equal(t, NewTransformerWeightsLayout(256, 512, 8, 4, 32), q)
	})

	t.Run("the quantization name does not change the plain layout", func(t *testing.T) {
		a := NewTransformerWeightsLayoutQuantized(256, 512, 8, 4, 32, "q4_k")
		b := NewTransformerWeightsLayoutQuantized(256, 512, 8, 4, 32, "q8_0")
		assert.Equal(t, a, b)
		assert.Positive(t, a.TotalBytes)
	})
}

func TestWeightChunks_Resolve(t *testing.T) {
	t.Run("empty chunks returns nil, 0", func(t *testing.T) {
		buf, off := WeightChunks{}.Resolve(1234)
		assert.Nil(t, buf)
		assert.Equal(t, uint64(0), off)
	})

	d := newCPUDriver(t)
	chunk0, err := d.Alloc(1000)
	require.NoError(t, err)
	chunk1, err := d.Alloc(1000)
	require.NoError(t, err)
	chunk2, err := d.Alloc(1000)
	require.NoError(t, err)

	wc := WeightChunks{
		Bases:   []uint64{0, 500, 1200},
		Buffers: []backend.DevicePtr{chunk0, chunk1, chunk2},
	}

	tests := []struct {
		name       string
		logical    uint64
		wantBuf    backend.DevicePtr
		wantOffset uint64
	}{
		{"start of chunk 0", 0, chunk0, 0},
		{"middle of chunk 0", 250, chunk0, 250},
		{"one byte before chunk 1's base", 499, chunk0, 499},
		{"exactly at chunk 1's base", 500, chunk1, 0},
		{"middle of chunk 1", 900, chunk1, 400},
		{"exactly at chunk 2's base", 1200, chunk2, 0},
		{"well into chunk 2", 5000, chunk2, 3800},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			buf, off := wc.Resolve(tc.logical)
			require.NotNil(t, buf)
			assert.Equal(t, tc.wantBuf.Uintptr(), buf.Uintptr())
			assert.Equal(t, tc.wantOffset, off)
		})
	}

	t.Run("a single chunk resolves everything into it", func(t *testing.T) {
		one := WeightChunks{Bases: []uint64{0}, Buffers: []backend.DevicePtr{chunk0}}
		buf, off := one.Resolve(777)
		assert.Equal(t, chunk0.Uintptr(), buf.Uintptr())
		assert.Equal(t, uint64(777), off)
	})
}

func TestWeightChunks_AppendChunk(t *testing.T) {
	d := newCPUDriver(t)
	a, _ := d.Alloc(100)
	b, _ := d.Alloc(100)

	t.Run("starts from the zero value", func(t *testing.T) {
		var w WeightChunks
		w.AppendChunk(0, a)
		assert.Equal(t, []uint64{0}, w.Bases)
		assert.Equal(t, []backend.DevicePtr{a}, w.Buffers)
	})

	t.Run("keeps bases and buffers in step and Resolve sees the new chunk", func(t *testing.T) {
		var w WeightChunks
		w.AppendChunk(0, a)
		w.AppendChunk(100, b)
		require.Len(t, w.Bases, 2)
		require.Len(t, w.Buffers, 2)
		buf, off := w.Resolve(150)
		assert.Equal(t, b.Uintptr(), buf.Uintptr())
		assert.Equal(t, uint64(50), off)
	})
}

func TestWeightChunks_RemoveLastChunk(t *testing.T) {
	d := newCPUDriver(t)
	a, _ := d.Alloc(100)
	b, _ := d.Alloc(100)

	t.Run("empty returns nil", func(t *testing.T) {
		var w WeightChunks
		assert.Nil(t, w.RemoveLastChunk())
		assert.Empty(t, w.Bases)
	})

	t.Run("returns the most recent buffer and shrinks both slices", func(t *testing.T) {
		w := WeightChunks{Bases: []uint64{0, 100}, Buffers: []backend.DevicePtr{a, b}}
		got := w.RemoveLastChunk()
		assert.Equal(t, b, got)
		assert.Equal(t, []uint64{0}, w.Bases)
		assert.Equal(t, []backend.DevicePtr{a}, w.Buffers)
	})

	t.Run("can drain every chunk and then reports nil", func(t *testing.T) {
		w := WeightChunks{Bases: []uint64{0, 100}, Buffers: []backend.DevicePtr{a, b}}
		assert.Equal(t, b, w.RemoveLastChunk())
		assert.Equal(t, a, w.RemoveLastChunk())
		assert.Nil(t, w.RemoveLastChunk())
		buf, off := w.Resolve(5)
		assert.Nil(t, buf)
		assert.Zero(t, off)
	})

	t.Run("append after remove reuses the freed slot", func(t *testing.T) {
		w := WeightChunks{Bases: []uint64{0, 100}, Buffers: []backend.DevicePtr{a, b}}
		w.RemoveLastChunk()
		w.AppendChunk(100, b)
		assert.Equal(t, []uint64{0, 100}, w.Bases)
		assert.Equal(t, []backend.DevicePtr{a, b}, w.Buffers)
	})
}

func TestPlanWeightChunks(t *testing.T) {
	t.Run("empty input", func(t *testing.T) {
		chunkOf, offInChunk, logical, sizes, bases := PlanWeightChunks(nil)
		assert.Empty(t, chunkOf)
		assert.Empty(t, offInChunk)
		assert.Empty(t, logical)
		assert.Equal(t, []int64{0}, sizes)
		assert.Equal(t, []uint64{0}, bases)
	})

	t.Run("layers well under the safety cap all land in one chunk", func(t *testing.T) {
		layers := []int64{1000, 2000, 3000}
		chunkOf, offInChunk, logical, sizes, bases := PlanWeightChunks(layers)
		assert.Equal(t, []int{0, 0, 0}, chunkOf)
		assert.Equal(t, []int64{0, 1000, 3000}, offInChunk)
		assert.Equal(t, []uint64{0, 1000, 3000}, logical)
		assert.Equal(t, []int64{6000}, sizes)
		assert.Equal(t, []uint64{0}, bases)
	})

	t.Run("a layer that would overflow the cap starts a new chunk", func(t *testing.T) {
		capBytes := WEIGHT_CHUNK_SAFETY_BYTES
		layers := []int64{capBytes - 100, 500}
		chunkOf, offInChunk, logical, sizes, bases := PlanWeightChunks(layers)
		assert.Equal(t, []int{0, 1}, chunkOf)
		assert.Equal(t, []int64{0, 0}, offInChunk, "layer 1 starts fresh at offset 0 in its own chunk")
		assert.Equal(t, []uint64{0, uint64(capBytes - 100)}, logical, "logical offset is still cumulative across chunks")
		assert.Equal(t, []int64{capBytes - 100, 500}, sizes)
		assert.Equal(t, []uint64{0, uint64(capBytes - 100)}, bases)
	})

	t.Run("no layer ever splits across two chunks even at exactly the cap", func(t *testing.T) {
		capBytes := WEIGHT_CHUNK_SAFETY_BYTES
		layers := []int64{capBytes, capBytes}
		chunkOf, _, _, sizes, _ := PlanWeightChunks(layers)
		assert.Equal(t, []int{0, 1}, chunkOf, "the second layer alone already equals the cap, so it must start a new chunk")
		assert.Equal(t, []int64{capBytes, capBytes}, sizes)
	})

	t.Run("uses the Metal safety cap as its limit", func(t *testing.T) {
		layers := []int64{WEIGHT_CHUNK_SAFETY_BYTES/2 + 1, WEIGHT_CHUNK_SAFETY_BYTES/2 + 1}
		chunkOf, _, _, _, _ := PlanWeightChunks(layers)
		assert.Equal(t, []int{0, 1}, chunkOf)
	})
}

func TestPlanWeightChunksWithLimit(t *testing.T) {
	t.Run("a larger limit keeps layers together that the default cap would split", func(t *testing.T) {
		layers := []int64{WEIGHT_CHUNK_SAFETY_BYTES, WEIGHT_CHUNK_SAFETY_BYTES}
		chunkOf, _, _, sizes, bases := PlanWeightChunksWithLimit(layers, 4*WEIGHT_CHUNK_SAFETY_BYTES)
		assert.Equal(t, []int{0, 0}, chunkOf)
		assert.Equal(t, []int64{2 * WEIGHT_CHUNK_SAFETY_BYTES}, sizes)
		assert.Equal(t, []uint64{0}, bases)
	})

	t.Run("a small limit splits at every layer boundary that does not fit", func(t *testing.T) {
		chunkOf, offInChunk, logical, sizes, bases := PlanWeightChunksWithLimit([]int64{10, 10, 10, 10, 10}, 25)
		assert.Equal(t, []int{0, 0, 1, 1, 2}, chunkOf)
		assert.Equal(t, []int64{0, 10, 0, 10, 0}, offInChunk)
		assert.Equal(t, []uint64{0, 10, 20, 30, 40}, logical)
		assert.Equal(t, []int64{20, 20, 10}, sizes)
		assert.Equal(t, []uint64{0, 20, 40}, bases)
	})

	t.Run("a layer larger than the limit gets a chunk of its own", func(t *testing.T) {
		chunkOf, _, _, sizes, bases := PlanWeightChunksWithLimit([]int64{5, 100, 5}, 20)
		assert.Equal(t, []int{0, 1, 2}, chunkOf)
		assert.Equal(t, []int64{5, 100, 5}, sizes)
		assert.Equal(t, []uint64{0, 5, 105}, bases)
	})

	t.Run("a first layer larger than the limit stays in chunk zero", func(t *testing.T) {
		chunkOf, _, _, sizes, _ := PlanWeightChunksWithLimit([]int64{100}, 20)
		assert.Equal(t, []int{0}, chunkOf)
		assert.Equal(t, []int64{100}, sizes)
	})

	t.Run("a layer exactly filling the limit still fits", func(t *testing.T) {
		chunkOf, _, _, sizes, _ := PlanWeightChunksWithLimit([]int64{10, 10}, 20)
		assert.Equal(t, []int{0, 0}, chunkOf)
		assert.Equal(t, []int64{20}, sizes)
	})

	t.Run("every chunk has a size and a base", func(t *testing.T) {
		for _, layers := range [][]int64{{10, 10, 10}, {100, 0, 5}, {1, 1, 1, 1, 1, 1, 1}} {
			chunkOf, _, _, sizes, bases := PlanWeightChunksWithLimit(layers, 15)
			assert.Equal(t, len(sizes), len(bases), "layers %v: one size per chunk base", layers)
			for l, c := range chunkOf {
				assert.Less(t, c, len(sizes), "layers %v: layer %d points at chunk %d which has no size", layers, l, c)
			}
		}
	})

	t.Run("a zero-sized layer after an oversized one must not open an empty chunk", func(t *testing.T) {
		chunkOf, _, _, sizes, bases := PlanWeightChunksWithLimit([]int64{10, 0}, 5)
		assert.Equal(t, len(bases), len(sizes))
		assert.Less(t, chunkOf[1], len(sizes))
	})
}

func TestPlanKVChunks(t *testing.T) {
	t.Run("matches the weight planner for the same regions", func(t *testing.T) {
		regions := []int64{1000, WEIGHT_CHUNK_SAFETY_BYTES - 500, 700, WEIGHT_CHUNK_SAFETY_BYTES}
		wantChunk, wantOff, wantLogical, wantSizes, wantBases := PlanWeightChunks(regions)
		chunk, off, logical, sizes, bases := PlanKVChunks(regions)
		assert.Equal(t, wantChunk, chunk)
		assert.Equal(t, wantOff, off)
		assert.Equal(t, wantLogical, logical)
		assert.Equal(t, wantSizes, sizes)
		assert.Equal(t, wantBases, bases)
	})

	t.Run("splits so that no chunk reaches the 4 GiB offset wrap", func(t *testing.T) {
		const gib = int64(1) << 30
		regions := []int64{gib, gib, gib, gib}
		_, _, _, sizes, _ := PlanKVChunks(regions)
		for i, s := range sizes {
			assert.LessOrEqual(t, s, KV_CHUNK_SAFETY_BYTES, "chunk %d", i)
			assert.Less(t, s, int64(1)<<32, "chunk %d must stay below 2^32", i)
		}
		assert.Greater(t, len(sizes), 1)
	})

	t.Run("empty input", func(t *testing.T) {
		chunk, _, _, sizes, bases := PlanKVChunks(nil)
		assert.Empty(t, chunk)
		assert.Equal(t, []int64{0}, sizes)
		assert.Equal(t, []uint64{0}, bases)
	})
}

func TestTransformerWeightsLayout_ExtraOffset(t *testing.T) {
	t.Run("is the offset of a role the layer has", func(t *testing.T) {
		l := &TransformerWeightsLayout{Extra: map[string]ExtraTensor{"per_dim_scale": {Offset: 4096}}}
		assert.Equal(t, int64(4096), l.ExtraOffset("per_dim_scale"))
	})

	t.Run("is minus one for a role the layer does not have", func(t *testing.T) {
		l := &TransformerWeightsLayout{Extra: map[string]ExtraTensor{"per_dim_scale": {Offset: 4096}}}
		assert.Equal(t, int64(-1), l.ExtraOffset("missing"))
	})

	t.Run("is minus one without an extra table at all", func(t *testing.T) {
		assert.Equal(t, int64(-1), (&TransformerWeightsLayout{}).ExtraOffset("per_dim_scale"))
	})

	t.Run("is minus one for a nil layout", func(t *testing.T) {
		var l *TransformerWeightsLayout
		assert.Equal(t, int64(-1), l.ExtraOffset("per_dim_scale"))
	})
}

func TestTransformerWeightsLayout_HasLoRA(t *testing.T) {
	withSlot := &TransformerWeightsLayout{LoRARank: 8, LoRA: map[string]LoRASlot{"attn_q": {}}}

	t.Run("is true for a role with a slot and a rank", func(t *testing.T) {
		assert.True(t, withSlot.HasLoRA("attn_q"))
	})

	t.Run("is false for a role without a slot", func(t *testing.T) {
		assert.False(t, withSlot.HasLoRA("attn_k"))
	})

	t.Run("is false while the rank is zero, slot or not", func(t *testing.T) {
		l := &TransformerWeightsLayout{LoRA: map[string]LoRASlot{"attn_q": {}}}
		assert.False(t, l.HasLoRA("attn_q"))
	})

	t.Run("is false for a nil layout", func(t *testing.T) {
		var l *TransformerWeightsLayout
		assert.False(t, l.HasLoRA("attn_q"))
	})
}
