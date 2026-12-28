package cpu

import (
	"errors"
	"fmt"
	"io"
	"os"
	"sync"

	"github.com/siherrmann/gpuer/backend"
)

// CPUMemoryManager implements backend.MemoryManager for CPU host RAM.
type CPUMemoryManager struct {
	driver   *Driver
	mu       sync.Mutex
	stats    backend.TierStats
	allocMap map[uintptr]backend.MemoryTier
	// mappedFiles marks TIER_DISK entries created by MapFile, which are also booked under RAM.
	mappedFiles map[uintptr]bool
}

var _ backend.MemoryManager = (*CPUMemoryManager)(nil)

// NewMemoryManager creates a CPUMemoryManager backed by driver, tracking allocations per tier
// (RAM/VRAM/disk-mapped) for Stats.
func NewMemoryManager(driver *Driver) backend.MemoryManager {
	return &CPUMemoryManager{
		driver:      driver,
		allocMap:    make(map[uintptr]backend.MemoryTier),
		mappedFiles: make(map[uintptr]bool),
		stats: backend.TierStats{
			VRAMCapacity: 64 * 1024 * 1024 * 1024,
		},
	}
}

func (m *CPUMemoryManager) MapFile(filePath string) (backend.DevicePtr, error) {
	file, err := os.Open(filePath) // #nosec G304 -- the caller names the file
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
		return nil, fmt.Errorf("failed to allocate CPU buffer for mapped file: %w", err)
	}

	bufSlice := make([]byte, size)
	if _, err := io.ReadFull(file, bufSlice); err != nil {
		_ = m.driver.Free(ptr)
		return nil, fmt.Errorf("failed to read file contents: %w", err)
	}
	_ = m.driver.MemcpyH2D(ptr, bufSlice)

	m.mu.Lock()
	m.stats.DiskMappedBytes += size
	m.stats.RAMAllocBytes += size // the file contents are resident in host RAM
	m.mappedFiles[ptr.Uintptr()] = true
	m.allocMap[ptr.Uintptr()] = backend.TIER_DISK
	m.mu.Unlock()

	return ptr, nil
}

func (m *CPUMemoryManager) Alloc(tier backend.MemoryTier, size int64) (backend.DevicePtr, error) {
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

func (m *CPUMemoryManager) Free(ptr backend.DevicePtr) error {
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
			if m.mappedFiles[ptr.Uintptr()] {
				m.stats.RAMAllocBytes -= size
				delete(m.mappedFiles, ptr.Uintptr())
			}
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

func (m *CPUMemoryManager) Prefetch(ptr backend.DevicePtr, targetTier backend.MemoryTier, stream backend.Stream) error {
	if ptr == nil {
		return errors.New("cannot prefetch nil pointer")
	}
	return nil
}

func (m *CPUMemoryManager) Evict(ptr backend.DevicePtr, targetTier backend.MemoryTier) error {
	if ptr == nil {
		return errors.New("cannot evict nil pointer")
	}
	return nil
}

func (m *CPUMemoryManager) Stats() backend.TierStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats
}

func (m *CPUMemoryManager) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.allocMap = make(map[uintptr]backend.MemoryTier)
	m.mappedFiles = make(map[uintptr]bool)
	return nil
}
