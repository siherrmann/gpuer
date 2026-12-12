package rocm

import (
	"errors"
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

// ROCmMemoryManager implements backend.MemoryManager for AMD GPUs.
type ROCmMemoryManager struct {
	driver   *Driver
	mu       sync.Mutex
	stats    backend.TierStats
	allocMap map[uintptr]backend.MemoryTier
}

var _ backend.MemoryManager = (*ROCmMemoryManager)(nil)

func NewMemoryManager(driver *Driver) backend.MemoryManager {
	return &ROCmMemoryManager{
		driver:   driver,
		allocMap: make(map[uintptr]backend.MemoryTier),
		stats: backend.TierStats{
			VRAMCapacity: 64 * 1024 * 1024 * 1024,
		},
	}
}

func (m *ROCmMemoryManager) MapFile(filePath string) (backend.DevicePtr, error) {
	return nil, errors.New("rocm file mapping not implemented")
}

func (m *ROCmMemoryManager) Alloc(tier backend.MemoryTier, size int64) (backend.DevicePtr, error) {
	ptr, err := m.driver.Alloc(size)
	if err != nil {
		return nil, err
	}
	m.mu.Lock()
	m.stats.VRAMAllocBytes += size
	m.allocMap[ptr.Uintptr()] = tier
	m.mu.Unlock()
	return ptr, nil
}

func (m *ROCmMemoryManager) Free(ptr backend.DevicePtr) error {
	if ptr == nil {
		return nil
	}
	m.mu.Lock()
	_, ok := m.allocMap[ptr.Uintptr()]
	if ok {
		size := ptr.Size()
		// Alloc counts every tier (driver.Alloc is always a device allocation).
		m.stats.VRAMAllocBytes -= size
		delete(m.allocMap, ptr.Uintptr())
	}
	m.mu.Unlock()
	return m.driver.Free(ptr)
}

func (m *ROCmMemoryManager) Prefetch(ptr backend.DevicePtr, targetTier backend.MemoryTier, stream backend.Stream) error {
	return nil
}

func (m *ROCmMemoryManager) Evict(ptr backend.DevicePtr, targetTier backend.MemoryTier) error {
	return nil
}

func (m *ROCmMemoryManager) Stats() backend.TierStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats
}

func (m *ROCmMemoryManager) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.allocMap = make(map[uintptr]backend.MemoryTier)
	return nil
}
