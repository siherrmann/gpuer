package cuda

import (
	"errors"
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

// CUDAMemoryManager implements backend.MemoryManager for NVIDIA GPUs.
type CUDAMemoryManager struct {
	driver   *Driver
	mu       sync.Mutex
	stats    backend.TierStats
	allocMap map[uintptr]backend.MemoryTier
}

var _ backend.MemoryManager = (*CUDAMemoryManager)(nil)

func NewMemoryManager(driver *Driver) backend.MemoryManager {
	return &CUDAMemoryManager{
		driver:   driver,
		allocMap: make(map[uintptr]backend.MemoryTier),
		stats: backend.TierStats{
			VRAMCapacity: 80 * 1024 * 1024 * 1024,
		},
	}
}

func (m *CUDAMemoryManager) MapFile(filePath string) (backend.DevicePtr, error) {
	return nil, errors.New("cuda file mapping not implemented")
}

func (m *CUDAMemoryManager) Alloc(tier backend.MemoryTier, size int64) (backend.DevicePtr, error) {
	ptr, err := m.driver.Alloc(size)
	if err != nil {
		return nil, err
	}
	m.mu.Lock()
	if tier == backend.TIER_VRAM {
		m.stats.VRAMAllocBytes += size
	}
	m.allocMap[ptr.Uintptr()] = tier
	m.mu.Unlock()
	return ptr, nil
}

func (m *CUDAMemoryManager) Free(ptr backend.DevicePtr) error {
	if ptr == nil {
		return nil
	}
	m.mu.Lock()
	tier, ok := m.allocMap[ptr.Uintptr()]
	if ok {
		size := ptr.Size()
		if tier == backend.TIER_VRAM {
			m.stats.VRAMAllocBytes -= size
		}
		delete(m.allocMap, ptr.Uintptr())
	}
	m.mu.Unlock()
	return m.driver.Free(ptr)
}

func (m *CUDAMemoryManager) Prefetch(ptr backend.DevicePtr, targetTier backend.MemoryTier, stream backend.Stream) error {
	return nil
}

func (m *CUDAMemoryManager) Evict(ptr backend.DevicePtr, targetTier backend.MemoryTier) error {
	return nil
}

func (m *CUDAMemoryManager) Stats() backend.TierStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats
}

func (m *CUDAMemoryManager) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.allocMap = make(map[uintptr]backend.MemoryTier)
	return nil
}
