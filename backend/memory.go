package backend

import (
	"fmt"
)

const (
	TIER_DISK MemoryTier = iota // memory mapped from a file
	TIER_RAM                    // host memory
	TIER_VRAM                   // device memory
)

// MemoryTier represents the physical storage tier in the hierarchy.
type MemoryTier int

func (t MemoryTier) String() string {
	switch t {
	case TIER_DISK:
		return "disk"
	case TIER_RAM:
		return "ram"
	case TIER_VRAM:
		return "vram"
	default:
		return fmt.Sprintf("tier(%d)", t)
	}
}

// TierStats provides real-time telemetry on memory footprint across all tiers.
type TierStats struct {
	DiskMappedBytes int64
	RAMAllocBytes   int64
	VRAMAllocBytes  int64
	VRAMCapacity    int64
}

// MemoryManager defines the universal interface for managing Disk -> RAM -> VRAM pipelines.
type MemoryManager interface {
	// MapFile maps a model file from Disk into memory.
	// On Metal: Zero-copy direct GPU buffer backed by file.
	// On CUDA: Pinned staging memory with async DMA ready.
	MapFile(filePath string) (DevicePtr, error)

	// Alloc allocates memory in a specific tier (Disk, RAM, or VRAM).
	Alloc(tier MemoryTier, size int64) (DevicePtr, error)

	// Free releases memory back to the specified tier.
	Free(ptr DevicePtr) error

	// Prefetch asynchronously migrates or warms memory from lower to higher tier (e.g. Disk/RAM -> VRAM).
	Prefetch(ptr DevicePtr, targetTier MemoryTier, stream Stream) error

	// Evict demotes cold memory from VRAM -> RAM -> Disk.
	Evict(ptr DevicePtr, targetTier MemoryTier) error

	// Stats returns current memory allocation across all 3 tiers.
	Stats() TierStats

	// Close releases all tier-allocated resources.
	Close() error
}

// AddressableResidency is implemented by drivers that must be told about buffers a shader reaches by dereferencing a
// device address instead of taking them as a kernel argument -- the mixture-of-experts unit slabs, whose addresses
// live in a table the router indexes.
//
// Binding a buffer is what normally makes it resident, so an address-only buffer is resident on no encoder unless it
// is declared here. Metal needs this (an undeclared read returns zeros rather than faulting, and only for
// allocations past one page, since smaller ones come out of ranges that are already resident -- a fault that hides
// itself in small shapes). Drivers whose device pointers are plain addresses in one space, such as CUDA and ROCm,
// need nothing and do not implement it.
type AddressableResidency interface {
	// AddResidentBuffers declares buffers the GPU reaches by address, until RemoveResidentBuffers.
	AddResidentBuffers(ptrs []DevicePtr)
	// RemoveResidentBuffers undeclares them; call it before freeing, so no encoder names a dead buffer.
	RemoveResidentBuffers(ptrs []DevicePtr)
}

// PtrOffsetBytes is how far into its underlying allocation a device pointer starts, or 0 when the backend's
// pointers carry no separate offset.
//
// It exists because DevicePtr.Uintptr() does not mean the same thing everywhere: the CPU driver returns the
// address of the pointer's own first byte (offset included), while Metal returns the MTLBuffer handle, which is
// identical for every view of one allocation. Anything that keys a cache on a pointer's identity -- a recorded
// program, a compiled head -- therefore has to key on the offset as well, or two different views of one pool
// collide on Metal and the first one's program is replayed for the second.
func PtrOffsetBytes(p DevicePtr) int64 {
	if p == nil {
		return 0
	}
	if o, ok := p.(interface{ OffsetBytes() int64 }); ok {
		return o.OffsetBytes()
	}
	return 0
}

// PtrKey is the identity of a device pointer view, comparable and usable as a map key: the allocation, where the view
// starts in it and how long it is. Two views of one allocation have different keys on every platform, which a key on
// Uintptr alone does not give on Metal (see PtrOffsetBytes).
type PtrKey struct {
	Alloc  uintptr
	Offset int64
	Size   int64
}

// KeyOf is the PtrKey of p; nil has the zero key.
func KeyOf(p DevicePtr) PtrKey {
	if p == nil {
		return PtrKey{}
	}
	return PtrKey{Alloc: p.Uintptr(), Offset: PtrOffsetBytes(p), Size: p.Size()}
}
