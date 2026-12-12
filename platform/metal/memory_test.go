//go:build metal || darwin

package metal

import (
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

// putInt32 writes v into the first four bytes of a device buffer.
func putInt32(t *testing.T, d *Driver, p backend.DevicePtr, v int32) {
	t.Helper()
	var b [4]byte
	*(*int32)(unsafe.Pointer(&b[0])) = v
	require.NoError(t, d.MemcpyH2D(p, b[:]))
}

func TestNewMemoryManager(t *testing.T) {
	t.Run("initialization and stats", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		require.NotNil(t, mgr)
		defer mgr.Close()

		stats := mgr.Stats()
		assert.Equal(t, int64(128*1024*1024*1024), stats.VRAMCapacity)
		assert.Equal(t, int64(0), stats.VRAMAllocBytes)
		assert.Equal(t, int64(0), stats.RAMAllocBytes)
		assert.Equal(t, int64(0), stats.DiskMappedBytes)
	})

	t.Run("manager is bound to the given driver", func(t *testing.T) {
		drv := NewDriver()
		mgr, ok := NewMemoryManager(drv).(*MetalMemoryManager)
		require.True(t, ok)
		assert.Same(t, drv, mgr.driver)
		assert.NotNil(t, mgr.allocMap)
	})
}

func TestMetalMemoryManager_MapFile(t *testing.T) {
	t.Run("missing file errors", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		defer mgr.Close()
		_, err := mgr.MapFile(filepath.Join(t.TempDir(), "non_existent.bin"))
		assert.ErrorContains(t, err, "failed to open file")
	})

	t.Run("real temporary file is mapped byte for byte", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()

		tmpFile := filepath.Join(t.TempDir(), "test_weights.bin")
		testData := []byte("Hello Metal Unified Memory Zero-Copy Mapping!")
		require.NoError(t, os.WriteFile(tmpFile, testData, 0644))

		ptr, err := mgr.MapFile(tmpFile)
		require.NoError(t, err)
		require.NotNil(t, ptr)
		defer mgr.Free(ptr)

		assert.Equal(t, int64(len(testData)), ptr.Size())
		readBack := make([]byte, len(testData))
		require.NoError(t, drv.MemcpyD2H(readBack, ptr))
		assert.Equal(t, testData, readBack)
		assert.Equal(t, int64(len(testData)), mgr.Stats().DiskMappedBytes)
	})

	t.Run("freeing a mapped file returns every accounted byte", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()

		tmpFile := filepath.Join(t.TempDir(), "w.bin")
		require.NoError(t, os.WriteFile(tmpFile, []byte("0123456789abcdef"), 0644))
		ptr, err := mgr.MapFile(tmpFile)
		require.NoError(t, err)
		require.NoError(t, mgr.Free(ptr))
		stats := mgr.Stats()
		assert.Equal(t, int64(0), stats.DiskMappedBytes)
		assert.Equal(t, int64(0), stats.VRAMAllocBytes)
	})
}

func TestMetalMemoryManager_Alloc(t *testing.T) {
	t.Run("allocations are accounted per tier", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()

		pDisk, err := mgr.Alloc(backend.TIER_DISK, 1024)
		require.NoError(t, err)
		require.NotNil(t, pDisk)
		pRAM, err := mgr.Alloc(backend.TIER_RAM, 2048)
		require.NoError(t, err)
		require.NotNil(t, pRAM)
		pVRAM, err := mgr.Alloc(backend.TIER_VRAM, 4096)
		require.NoError(t, err)
		require.NotNil(t, pVRAM)
		defer mgr.Free(pDisk)
		defer mgr.Free(pRAM)
		defer mgr.Free(pVRAM)

		stats := mgr.Stats()
		assert.Equal(t, int64(1024), stats.DiskMappedBytes)
		assert.Equal(t, int64(2048), stats.RAMAllocBytes)
		assert.Equal(t, int64(4096), stats.VRAMAllocBytes)
	})

	t.Run("failed allocation leaves the stats untouched", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()

		ptr, err := mgr.Alloc(backend.TIER_VRAM, 0)
		assert.Error(t, err)
		assert.Nil(t, ptr)
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
	})
}

func TestMetalMemoryManager_Free(t *testing.T) {
	t.Run("nil and zero pointers are ignored", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		defer mgr.Close()
		assert.NoError(t, mgr.Free(nil))
		assert.NoError(t, mgr.Free(MetalDevicePtr{}))
	})

	t.Run("free returns the accounted bytes of every tier", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()

		pDisk, err := mgr.Alloc(backend.TIER_DISK, 1024)
		require.NoError(t, err)
		pRAM, err := mgr.Alloc(backend.TIER_RAM, 2048)
		require.NoError(t, err)
		pVRAM, err := mgr.Alloc(backend.TIER_VRAM, 4096)
		require.NoError(t, err)

		require.NoError(t, mgr.Free(pDisk))
		require.NoError(t, mgr.Free(pRAM))
		require.NoError(t, mgr.Free(pVRAM))

		stats := mgr.Stats()
		assert.Equal(t, int64(0), stats.DiskMappedBytes)
		assert.Equal(t, int64(0), stats.RAMAllocBytes)
		assert.Equal(t, int64(0), stats.VRAMAllocBytes)
	})

	t.Run("pointer not allocated by the manager is still released", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()
		ptr, err := drv.Alloc(256)
		require.NoError(t, err)
		assert.NoError(t, mgr.Free(ptr))
		assert.Equal(t, int64(0), mgr.Stats().VRAMAllocBytes)
	})
}

func TestMetalMemoryManager_Evict(t *testing.T) {
	t.Run("nil pointer errors", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		defer mgr.Close()
		assert.Error(t, mgr.Evict(nil, backend.TIER_RAM))
	})

	t.Run("valid pointer is accepted as a no-op on unified memory", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		defer mgr.Close()
		assert.NoError(t, mgr.Evict(fakeDevicePtr{addr: 1}, backend.TIER_RAM))
	})

	t.Run("real allocation can be evicted", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()
		ptr, err := mgr.Alloc(backend.TIER_VRAM, 1024)
		require.NoError(t, err)
		defer mgr.Free(ptr)
		assert.NoError(t, mgr.Evict(ptr, backend.TIER_RAM))
	})
}

func TestMetalMemoryManager_Prefetch(t *testing.T) {
	t.Run("nil pointer errors", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		defer mgr.Close()
		assert.Error(t, mgr.Prefetch(nil, backend.TIER_VRAM, nil))
	})

	t.Run("small foreign pointer is accepted", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		defer mgr.Close()
		assert.NoError(t, mgr.Prefetch(fakeDevicePtr{addr: 1}, backend.TIER_VRAM, nil))
	})

	t.Run("real allocation is prewarmed", func(t *testing.T) {
		drv := newTestDriver(t)
		mgr := NewMemoryManager(drv)
		defer mgr.Close()
		ptr, err := mgr.Alloc(backend.TIER_VRAM, 2*1024*1024)
		require.NoError(t, err)
		defer mgr.Free(ptr)
		assert.NoError(t, mgr.Prefetch(ptr, backend.TIER_VRAM, nil))
	})
}

func TestMetalMemoryManager_Stats(t *testing.T) {
	t.Run("fresh manager reports capacity and no usage", func(t *testing.T) {
		mgr := NewMemoryManager(NewDriver())
		defer mgr.Close()
		stats := mgr.Stats()
		assert.Equal(t, int64(128*1024*1024*1024), stats.VRAMCapacity)
		assert.Zero(t, stats.RAMAllocBytes)
	})

	t.Run("stats are a snapshot copy", func(t *testing.T) {
		mgr, ok := NewMemoryManager(NewDriver()).(*MetalMemoryManager)
		require.True(t, ok)
		snap := mgr.Stats()
		mgr.mu.Lock()
		mgr.stats.RAMAllocBytes = 99
		mgr.mu.Unlock()
		assert.Zero(t, snap.RAMAllocBytes)
		assert.Equal(t, int64(99), mgr.Stats().RAMAllocBytes)
	})
}

func TestMetalMemoryManager_Close(t *testing.T) {
	t.Run("close forgets tracked allocations", func(t *testing.T) {
		mgr, ok := NewMemoryManager(NewDriver()).(*MetalMemoryManager)
		require.True(t, ok)
		mgr.allocMap[1] = backend.TIER_RAM
		assert.NoError(t, mgr.Close())
		assert.Empty(t, mgr.allocMap)
		assert.NoError(t, mgr.Close(), "close is idempotent")
	})
}
