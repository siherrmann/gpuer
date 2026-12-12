package rocm

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestNewMemoryManager(t *testing.T) {
	t.Run("reports the device capacity with nothing allocated", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		mgr := NewMemoryManager(d)
		require.NotNil(t, mgr)
		stats := mgr.Stats()
		assert.Equal(t, int64(64*1024*1024*1024), stats.VRAMCapacity)
		assert.Equal(t, int64(0), stats.VRAMAllocBytes)
		assert.Same(t, d, mgr.(*ROCmMemoryManager).driver)
		assert.NotSame(t, mgr, NewMemoryManager(d), "each call returns an independent manager")
	})
}

func TestROCmMemoryManager_MapFile(t *testing.T) {
	t.Run("reports that file mapping is not implemented here", func(t *testing.T) {
		m, _, _ := newMemManager(t)
		p, err := m.MapFile("dummy.gguf")
		assert.ErrorContains(t, err, "not implemented")
		assert.Nil(t, p)
	})
}

func TestROCmMemoryManager_Alloc(t *testing.T) {
	t.Run("tracks allocated bytes and tier", func(t *testing.T) {
		m, _, _ := newMemManager(t)
		a, err := m.Alloc(backend.TIER_VRAM, 4096)
		require.NoError(t, err)
		b, err := m.Alloc(backend.TIER_VRAM, 1024)
		require.NoError(t, err)
		assert.Equal(t, int64(5120), m.Stats().VRAMAllocBytes)
		assert.Equal(t, backend.TIER_VRAM, m.allocMap[a.Uintptr()])
		assert.NotEqual(t, a.Uintptr(), b.Uintptr())
	})
	t.Run("driver failure leaves the accounting untouched", func(t *testing.T) {
		m, _, f := newMemManager(t)
		f.fail["HipMalloc"] = 2
		p, err := m.Alloc(backend.TIER_VRAM, 64)
		assert.Error(t, err)
		assert.Nil(t, p)
		assert.Equal(t, int64(0), m.Stats().VRAMAllocBytes)
		assert.Empty(t, m.allocMap)
	})
	t.Run("a freed RAM-tier allocation leaves no VRAM accounting behind", func(t *testing.T) {
		m, _, _ := newMemManager(t)
		p, err := m.Alloc(backend.TIER_RAM, 100)
		require.NoError(t, err)
		require.NoError(t, m.Free(p))
		assert.Equal(t, int64(0), m.Stats().VRAMAllocBytes)
	})
}

func TestROCmMemoryManager_Free(t *testing.T) {
	t.Run("returns the bytes and forgets the allocation", func(t *testing.T) {
		m, _, f := newMemManager(t)
		p, err := m.Alloc(backend.TIER_VRAM, 4096)
		require.NoError(t, err)
		require.NoError(t, m.Free(p))
		assert.Equal(t, int64(0), m.Stats().VRAMAllocBytes)
		assert.Empty(t, m.allocMap)
		assert.Equal(t, 1, f.count("HipFree"))
	})
	t.Run("nil pointer is a no-op", func(t *testing.T) {
		m, _, f := newMemManager(t)
		assert.NoError(t, m.Free(nil))
		assert.Equal(t, 0, f.count("HipFree"))
	})
	t.Run("unknown pointer is forwarded to the driver without touching stats", func(t *testing.T) {
		m, _, f := newMemManager(t)
		_, err := m.Alloc(backend.TIER_VRAM, 10)
		require.NoError(t, err)
		require.NoError(t, m.Free(RocmDevicePtr{addr: 0xDEAD, size: 99}))
		assert.Equal(t, int64(10), m.Stats().VRAMAllocBytes)
		assert.Equal(t, 1, f.count("HipFree"))
	})
	t.Run("driver failure is reported", func(t *testing.T) {
		m, _, f := newMemManager(t)
		p, err := m.Alloc(backend.TIER_VRAM, 16)
		require.NoError(t, err)
		f.fail["HipFree"] = 1
		assert.Error(t, m.Free(p))
	})
}

func TestROCmMemoryManager_Prefetch(t *testing.T) {
	t.Run("is a no-op on this backend", func(t *testing.T) {
		m, _, f := newMemManager(t)
		n := len(f.calls)
		assert.NoError(t, m.Prefetch(nil, backend.TIER_VRAM, nil))
		assert.NoError(t, m.Prefetch(RocmDevicePtr{addr: 1, size: 1}, backend.TIER_RAM, RocmStream{handle: 1}))
		assert.Len(t, f.calls, n, "prefetch is a no-op on this backend")
	})
}

func TestROCmMemoryManager_Evict(t *testing.T) {
	t.Run("is a no-op on this backend", func(t *testing.T) {
		m, _, f := newMemManager(t)
		n := len(f.calls)
		assert.NoError(t, m.Evict(nil, backend.TIER_RAM))
		assert.NoError(t, m.Evict(RocmDevicePtr{addr: 1, size: 1}, backend.TIER_VRAM))
		assert.Len(t, f.calls, n, "evict is a no-op on this backend")
	})
}

func TestROCmMemoryManager_Stats(t *testing.T) {
	t.Run("is a snapshot of the allocated bytes", func(t *testing.T) {
		m, _, _ := newMemManager(t)
		s := m.Stats()
		assert.Equal(t, int64(64*1024*1024*1024), s.VRAMCapacity)
		_, err := m.Alloc(backend.TIER_VRAM, 8)
		require.NoError(t, err)
		assert.Equal(t, int64(8), m.Stats().VRAMAllocBytes)
		assert.Equal(t, int64(0), s.VRAMAllocBytes, "returned stats are a snapshot")
	})
}

func TestROCmMemoryManager_Close(t *testing.T) {
	t.Run("drops the allocation map and can be called twice", func(t *testing.T) {
		m, _, f := newMemManager(t)
		p, err := m.Alloc(backend.TIER_VRAM, 8)
		require.NoError(t, err)
		require.NoError(t, m.Close())
		assert.Empty(t, m.allocMap)
		assert.NoError(t, m.Close(), "closing twice is fine")
		assert.Equal(t, 0, f.count("HipFree"), "Close does not free device memory itself")
		assert.NoError(t, m.Free(p))
	})
}
