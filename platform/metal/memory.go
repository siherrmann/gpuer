//go:build metal || darwin

package metal

import (
	"errors"
	"fmt"
	"io"
	"os"
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

// MetalMemoryManager implements backend.MemoryManager for Apple Silicon Unified Memory.
type MetalMemoryManager struct {
	driver   *Driver
	mu       sync.Mutex
	stats    backend.TierStats
	allocMap map[uintptr]backend.MemoryTier
}

var _ backend.MemoryManager = (*MetalMemoryManager)(nil)

// NewMemoryManager builds a MetalMemoryManager backed by driver, seeding stats with a 128GiB VRAM capacity.
func NewMemoryManager(driver *Driver) backend.MemoryManager {
	return &MetalMemoryManager{
		driver:   driver,
		allocMap: make(map[uintptr]backend.MemoryTier),
		stats: backend.TierStats{
			VRAMCapacity: 128 * 1024 * 1024 * 1024,
		},
	}
}

// MapFile reads filePath fully into a newly allocated unified-memory buffer and returns it, tracked as TIER_DISK.
func (m *MetalMemoryManager) MapFile(filePath string) (backend.DevicePtr, error) {
	file, err := os.Open(filePath)
	if err != nil {
		return nil, fmt.Errorf("failed to open file %s: %w", filePath, err)
	}
	defer file.Close()

	fi, err := file.Stat()
	if err != nil {
		return nil, fmt.Errorf("failed to stat file %s: %w", filePath, err)
	}
	size := fi.Size()

	ptr, err := m.driver.Alloc(size)
	if err != nil {
		return nil, fmt.Errorf("failed to allocate Metal buffer for mapped file: %w", err)
	}

	bufSlice := make([]byte, size)
	if _, err := io.ReadFull(file, bufSlice); err != nil {
		_ = m.driver.Free(ptr)
		return nil, fmt.Errorf("failed to read file contents into unified buffer: %w", err)
	}
	_ = m.driver.MemcpyH2D(ptr, bufSlice)

	m.mu.Lock()
	m.stats.DiskMappedBytes += size
	m.allocMap[ptr.Uintptr()] = backend.TIER_DISK
	m.mu.Unlock()

	return ptr, nil
}

// Alloc allocates size bytes via the driver and records the allocation under tier for stats/accounting.
func (m *MetalMemoryManager) Alloc(tier backend.MemoryTier, size int64) (backend.DevicePtr, error) {
	ptr, err := m.driver.Alloc(size)
	if err != nil {
		return nil, err
	}

	m.mu.Lock()
	switch tier {
	case backend.TIER_DISK:
		m.stats.DiskMappedBytes += size
	case backend.TIER_RAM:
		m.stats.RAMAllocBytes += size
	case backend.TIER_VRAM:
		m.stats.VRAMAllocBytes += size
	}
	m.allocMap[ptr.Uintptr()] = tier
	m.mu.Unlock()

	return ptr, nil
}

// Free removes ptr's tier bookkeeping (adjusting stats) and releases the underlying driver allocation.
func (m *MetalMemoryManager) Free(ptr backend.DevicePtr) error {
	if ptr == nil || ptr.Uintptr() == 0 {
		return nil
	}

	m.mu.Lock()
	tier, ok := m.allocMap[ptr.Uintptr()]
	if ok {
		size := ptr.Size()
		switch tier {
		case backend.TIER_DISK:
			m.stats.DiskMappedBytes -= size
		case backend.TIER_RAM:
			m.stats.RAMAllocBytes -= size
		case backend.TIER_VRAM:
			m.stats.VRAMAllocBytes -= size
		}
		delete(m.allocMap, ptr.Uintptr())
	}
	m.mu.Unlock()

	return m.driver.Free(ptr)
}

// Prefetch touches ptr's pages to warm them into memory; targetTier/stream are unused since Apple Silicon unified memory needs no explicit tier migration.
func (m *MetalMemoryManager) Prefetch(ptr backend.DevicePtr, targetTier backend.MemoryTier, stream backend.Stream) error {
	if ptr == nil {
		return errors.New("cannot prefetch nil pointer")
	}
	m.driver.PrewarmMemory(ptr)
	return nil
}

// Evict is a no-op: unified memory has no separate device tier to evict ptr from.
func (m *MetalMemoryManager) Evict(ptr backend.DevicePtr, targetTier backend.MemoryTier) error {
	if ptr == nil {
		return errors.New("cannot evict nil pointer")
	}
	return nil
}

// Stats returns a snapshot of the current per-tier allocation byte counts.
func (m *MetalMemoryManager) Stats() backend.TierStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats
}

// Close resets the allocation-tier map; it does not free outstanding buffers.
func (m *MetalMemoryManager) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.allocMap = make(map[uintptr]backend.MemoryTier)
	return nil
}
