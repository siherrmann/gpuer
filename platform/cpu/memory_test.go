package cpu

import (
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestNewMemoryManager(t *testing.T) {
	t.Run("starts with empty stats and fixed VRAM capacity", func(t *testing.T) {
		mgr, _ := newMgr(t)
		st := mgr.Stats()
		assert.Equal(t, int64(64*1024*1024*1024), st.VRAMCapacity)
		assert.Equal(t, int64(0), st.VRAMAllocBytes)
		assert.Equal(t, int64(0), st.RAMAllocBytes)
		assert.Equal(t, int64(0), st.DiskMappedBytes)
	})

	t.Run("returns a CPUMemoryManager bound to the driver", func(t *testing.T) {
		mgr, drv := newMgr(t)
		cm, ok := mgr.(*CPUMemoryManager)
		require.True(t, ok)
		assert.Same(t, drv, cm.driver)
	})

	t.Run("managers do not share state", func(t *testing.T) {
		a, drv := newMgr(t)
		b := NewMemoryManager(drv)
		_, err := a.Alloc(backend.TIER_RAM, 10)
		require.NoError(t, err)
		assert.Equal(t, int64(0), b.Stats().RAMAllocBytes)
	})
}

func TestCPUMemoryManager_MapFile(t *testing.T) {
	t.Run("loads file contents into a buffer", func(t *testing.T) {
		mgr, drv := newMgr(t)
		path := filepath.Join(t.TempDir(), "weights.bin")
		data := []byte("CPU Host Memory Mapped Contents")
		require.NoError(t, os.WriteFile(path, data, 0o644))

		ptr, err := mgr.MapFile(path)
		require.NoError(t, err)
		require.NotNil(t, ptr)
		assert.Equal(t, int64(len(data)), ptr.Size())
		back := make([]byte, len(data))
		require.NoError(t, drv.MemcpyD2H(back, ptr))
		assert.Equal(t, data, back)
	})

	t.Run("accounts the mapped bytes", func(t *testing.T) {
		mgr, _ := newMgr(t)
		path := filepath.Join(t.TempDir(), "w.bin")
		require.NoError(t, os.WriteFile(path, make([]byte, 100), 0o644))
		_, err := mgr.MapFile(path)
		require.NoError(t, err)
		assert.Equal(t, int64(100), mgr.Stats().DiskMappedBytes)
		assert.Equal(t, int64(100), mgr.Stats().RAMAllocBytes)
	})

	t.Run("freeing a mapped file releases all accounting", func(t *testing.T) {
		mgr, _ := newMgr(t)
		path := filepath.Join(t.TempDir(), "w.bin")
		require.NoError(t, os.WriteFile(path, make([]byte, 100), 0o644))
		ptr, err := mgr.MapFile(path)
		require.NoError(t, err)
		require.NoError(t, mgr.Free(ptr))
		assert.Equal(t, int64(0), mgr.Stats().DiskMappedBytes)
		assert.Equal(t, int64(0), mgr.Stats().RAMAllocBytes)
	})

	t.Run("empty file gives an empty buffer", func(t *testing.T) {
		mgr, _ := newMgr(t)
		path := filepath.Join(t.TempDir(), "empty.bin")
		require.NoError(t, os.WriteFile(path, nil, 0o644))
		ptr, err := mgr.MapFile(path)
		require.NoError(t, err)
		assert.Equal(t, int64(0), ptr.Size())
	})

	t.Run("missing file reports the path", func(t *testing.T) {
		mgr, _ := newMgr(t)
		missing := filepath.Join(t.TempDir(), "missing.bin")
		ptr, err := mgr.MapFile(missing)
		assert.ErrorIs(t, err, os.ErrNotExist)
		assert.ErrorContains(t, err, "missing.bin")
		assert.Nil(t, ptr)
		assert.Equal(t, int64(0), mgr.Stats().DiskMappedBytes)
	})
}

func TestCPUMemoryManager_Alloc(t *testing.T) {
	t.Run("books bytes per tier", func(t *testing.T) {
		mgr, _ := newMgr(t)
		for tier, n := range map[backend.MemoryTier]int64{backend.TIER_DISK: 1024, backend.TIER_RAM: 2048, backend.TIER_VRAM: 4096} {
			p, err := mgr.Alloc(tier, n)
			require.NoError(t, err)
			assert.Equal(t, n, p.Size())
		}
		st := mgr.Stats()
		assert.Equal(t, int64(1024), st.DiskMappedBytes)
		assert.Equal(t, int64(2048), st.RAMAllocBytes)
		assert.Equal(t, int64(4096), st.VRAMAllocBytes)
	})

	t.Run("repeated allocations accumulate", func(t *testing.T) {
		mgr, _ := newMgr(t)
		for i := 0; i < 3; i++ {
			_, err := mgr.Alloc(backend.TIER_RAM, 10)
			require.NoError(t, err)
		}
		assert.Equal(t, int64(30), mgr.Stats().RAMAllocBytes)
	})

	t.Run("negative size fails and books nothing", func(t *testing.T) {
		mgr, _ := newMgr(t)
		p, err := mgr.Alloc(backend.TIER_VRAM, -1)
		assert.Error(t, err)
		assert.Nil(t, p)
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
	})

	t.Run("unknown tier allocates but books nothing", func(t *testing.T) {
		mgr, _ := newMgr(t)
		p, err := mgr.Alloc(backend.MemoryTier(99), 16)
		require.NoError(t, err)
		assert.NotNil(t, p)
		st := mgr.Stats()
		assert.Equal(t, int64(0), st.RAMAllocBytes+st.VRAMAllocBytes+st.DiskMappedBytes)
	})

	t.Run("concurrent allocations are safe", func(t *testing.T) {
		mgr, _ := newMgr(t)
		var wg sync.WaitGroup
		for i := 0; i < 16; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_, _ = mgr.Alloc(backend.TIER_RAM, 8)
			}()
		}
		wg.Wait()
		assert.Equal(t, int64(128), mgr.Stats().RAMAllocBytes)
	})
}

func TestCPUMemoryManager_Free(t *testing.T) {
	t.Run("releases the bytes of each tier", func(t *testing.T) {
		mgr, _ := newMgr(t)
		for _, tier := range []backend.MemoryTier{backend.TIER_DISK, backend.TIER_RAM, backend.TIER_VRAM} {
			p, err := mgr.Alloc(tier, 64)
			require.NoError(t, err)
			require.NoError(t, mgr.Free(p))
		}
		st := mgr.Stats()
		assert.Equal(t, int64(0), st.DiskMappedBytes)
		assert.Equal(t, int64(0), st.RAMAllocBytes)
		assert.Equal(t, int64(0), st.VRAMAllocBytes)
	})

	t.Run("nil pointer is accepted", func(t *testing.T) {
		mgr, _ := newMgr(t)
		assert.NoError(t, mgr.Free(nil))
	})

	t.Run("zero address pointer is accepted", func(t *testing.T) {
		mgr, _ := newMgr(t)
		assert.NoError(t, mgr.Free(WrapBytes(nil)))
	})

	t.Run("untracked pointer leaves stats unchanged", func(t *testing.T) {
		mgr, _ := newMgr(t)
		_, err := mgr.Alloc(backend.TIER_RAM, 10)
		require.NoError(t, err)
		require.NoError(t, mgr.Free(WrapBytes(make([]byte, 5))))
		assert.Equal(t, int64(10), mgr.Stats().RAMAllocBytes)
	})

	t.Run("double free does not under-count", func(t *testing.T) {
		mgr, _ := newMgr(t)
		p, err := mgr.Alloc(backend.TIER_RAM, 10)
		require.NoError(t, err)
		require.NoError(t, mgr.Free(p))
		require.NoError(t, mgr.Free(p))
		assert.Equal(t, int64(0), mgr.Stats().RAMAllocBytes)
	})
}

func TestCPUMemoryManager_Prefetch(t *testing.T) {
	t.Run("valid pointer succeeds for every tier", func(t *testing.T) {
		mgr, _ := newMgr(t)
		p, err := mgr.Alloc(backend.TIER_RAM, 16)
		require.NoError(t, err)
		for _, tier := range []backend.MemoryTier{backend.TIER_DISK, backend.TIER_RAM, backend.TIER_VRAM} {
			assert.NoError(t, mgr.Prefetch(p, tier, nil))
		}
	})

	t.Run("nil pointer is rejected", func(t *testing.T) {
		mgr, _ := newMgr(t)
		assert.ErrorContains(t, mgr.Prefetch(nil, backend.TIER_VRAM, nil), "nil pointer")
	})
}

func TestCPUMemoryManager_Evict(t *testing.T) {
	t.Run("valid pointer succeeds without moving data", func(t *testing.T) {
		mgr, drv := newMgr(t)
		p, err := mgr.Alloc(backend.TIER_VRAM, 4)
		require.NoError(t, err)
		require.NoError(t, drv.MemcpyH2D(p, []byte{1, 2, 3, 4}))
		assert.NoError(t, mgr.Evict(p, backend.TIER_RAM))
		back := make([]byte, 4)
		require.NoError(t, drv.MemcpyD2H(back, p))
		assert.Equal(t, []byte{1, 2, 3, 4}, back)
	})

	t.Run("nil pointer is rejected", func(t *testing.T) {
		mgr, _ := newMgr(t)
		assert.ErrorContains(t, mgr.Evict(nil, backend.TIER_RAM), "nil pointer")
	})
}

func TestCPUMemoryManager_Stats(t *testing.T) {
	t.Run("returns a snapshot, not a live view", func(t *testing.T) {
		mgr, _ := newMgr(t)
		before := mgr.Stats()
		_, err := mgr.Alloc(backend.TIER_RAM, 10)
		require.NoError(t, err)
		assert.Equal(t, int64(0), before.RAMAllocBytes)
		assert.Equal(t, int64(10), mgr.Stats().RAMAllocBytes)
	})
}

func TestCPUMemoryManager_Close(t *testing.T) {
	t.Run("succeeds and is repeatable", func(t *testing.T) {
		mgr, _ := newMgr(t)
		assert.NoError(t, mgr.Close())
		assert.NoError(t, mgr.Close())
	})

	t.Run("forgets tracked allocations", func(t *testing.T) {
		mgr, _ := newMgr(t)
		p, err := mgr.Alloc(backend.TIER_RAM, 10)
		require.NoError(t, err)
		require.NoError(t, mgr.Close())
		require.NoError(t, mgr.Free(p))
		assert.Equal(t, int64(10), mgr.Stats().RAMAllocBytes)
	})
}
