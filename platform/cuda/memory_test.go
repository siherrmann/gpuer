package cuda

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestNewMemoryManager(t *testing.T) {
	t.Run("initial stats", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		require.NotNil(t, mgr)
		stats := mgr.Stats()
		assert.Equal(t, int64(80*1024*1024*1024), stats.VRAMCapacity)
		assert.Equal(t, int64(0), stats.VRAMAllocBytes)
	})
	t.Run("returns a CUDAMemoryManager bound to the driver", func(t *testing.T) {
		mgr, d, _ := newTestManager(t)
		m, ok := mgr.(*CUDAMemoryManager)
		require.True(t, ok)
		assert.Same(t, d, m.driver)
		assert.NotNil(t, m.allocMap)
	})
}

func TestCUDAMemoryManager_MapFile(t *testing.T) {
	t.Run("not implemented", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		p, err := mgr.MapFile("dummy.gguf")
		assert.Nil(t, p)
		assert.ErrorContains(t, err, "not implemented")
	})
}

func TestCUDAMemoryManager_Alloc(t *testing.T) {
	t.Run("VRAM allocation updates stats", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		p, err := mgr.Alloc(backend.TIER_VRAM, 4096)
		require.NoError(t, err)
		require.NotNil(t, p)
		assert.Equal(t, int64(4096), p.Size())
		assert.Equal(t, int64(4096), mgr.Stats().VRAMAllocBytes)
	})
	t.Run("allocations accumulate", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		_, err := mgr.Alloc(backend.TIER_VRAM, 100)
		require.NoError(t, err)
		_, err = mgr.Alloc(backend.TIER_VRAM, 28)
		require.NoError(t, err)
		assert.Equal(t, int64(128), mgr.Stats().VRAMAllocBytes)
	})
	t.Run("driver failure leaves stats untouched", func(t *testing.T) {
		mgr, _, f := newTestManager(t)
		f.allocRes = 2
		p, err := mgr.Alloc(backend.TIER_VRAM, 4096)
		assert.Nil(t, p)
		assert.ErrorContains(t, err, "CuMemAlloc failed")
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
	})
	t.Run("non VRAM tier is not counted as VRAM", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		p, err := mgr.Alloc(backend.TIER_RAM, 4096)
		require.NoError(t, err)
		require.NoError(t, mgr.Free(p))
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
	})
}

func TestCUDAMemoryManager_Free(t *testing.T) {
	t.Run("restores stats and frees device memory", func(t *testing.T) {
		mgr, _, f := newTestManager(t)
		p, err := mgr.Alloc(backend.TIER_VRAM, 4096)
		require.NoError(t, err)
		require.NoError(t, mgr.Free(p))
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
		assert.Equal(t, []uintptr{p.Uintptr()}, f.frees)
	})
	t.Run("nil pointer is a no-op", func(t *testing.T) {
		mgr, _, f := newTestManager(t)
		assert.NoError(t, mgr.Free(nil))
		assert.Empty(t, f.frees)
	})
	t.Run("untracked pointer leaves stats and still frees", func(t *testing.T) {
		mgr, _, f := newTestManager(t)
		other := CudaDevicePtr{addr: 0x9000, size: 64}
		assert.NoError(t, mgr.Free(other))
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
		assert.Equal(t, []uintptr{0x9000}, f.frees)
	})
	t.Run("double free does not drive stats negative", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		p, err := mgr.Alloc(backend.TIER_VRAM, 64)
		require.NoError(t, err)
		require.NoError(t, mgr.Free(p))
		require.NoError(t, mgr.Free(p))
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
	})
	t.Run("driver error is returned", func(t *testing.T) {
		mgr, _, f := newTestManager(t)
		p, err := mgr.Alloc(backend.TIER_VRAM, 64)
		require.NoError(t, err)
		f.freeRes = 3
		assert.ErrorContains(t, mgr.Free(p), "CuMemFree failed")
	})
}

func TestCUDAMemoryManager_Prefetch(t *testing.T) {
	t.Run("is a no-op", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		assert.NoError(t, mgr.Prefetch(nil, backend.TIER_VRAM, nil))
		assert.NoError(t, mgr.Prefetch(CudaDevicePtr{addr: 1, size: 1}, backend.TIER_RAM, CudaStream{handle: 1}))
	})
}

func TestCUDAMemoryManager_Evict(t *testing.T) {
	t.Run("is a no-op", func(t *testing.T) {
		mgr, _, f := newTestManager(t)
		assert.NoError(t, mgr.Evict(nil, backend.TIER_RAM))
		assert.NoError(t, mgr.Evict(CudaDevicePtr{addr: 1, size: 1}, backend.TIER_DISK))
		assert.Empty(t, f.frees)
	})
}

func TestCUDAMemoryManager_Stats(t *testing.T) {
	t.Run("returns a snapshot copy", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		snap := mgr.Stats()
		_, err := mgr.Alloc(backend.TIER_VRAM, 10)
		require.NoError(t, err)
		assert.Equal(t, int64(0), snap.VRAMAllocBytes)
		assert.Equal(t, int64(10), mgr.Stats().VRAMAllocBytes)
	})
}

func TestCUDAMemoryManager_Close(t *testing.T) {
	t.Run("clears tracking and is idempotent", func(t *testing.T) {
		mgr, _, _ := newTestManager(t)
		_, err := mgr.Alloc(backend.TIER_VRAM, 10)
		require.NoError(t, err)
		require.NoError(t, mgr.Close())
		assert.NoError(t, mgr.Close())
		assert.Empty(t, mgr.(*CUDAMemoryManager).allocMap)
	})
}
