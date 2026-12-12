package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestMemoryTier_String(t *testing.T) {
	tests := []struct {
		tier MemoryTier
		want string
	}{
		{TIER_DISK, "disk"},
		{TIER_RAM, "ram"},
		{TIER_VRAM, "vram"},
		{MemoryTier(99), "tier(99)"},
	}

	for _, tt := range tests {
		t.Run(tt.want, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.tier.String())
		})
	}

	t.Run("TierStats fields", func(t *testing.T) {
		stats := TierStats{DiskMappedBytes: 1 << 20, RAMAllocBytes: 2 << 20, VRAMAllocBytes: 4 << 20, VRAMCapacity: 8 << 20}
		assert.Equal(t, int64(1<<20), stats.DiskMappedBytes)
		assert.Equal(t, int64(2<<20), stats.RAMAllocBytes)
		assert.Equal(t, int64(4<<20), stats.VRAMAllocBytes)
		assert.Equal(t, int64(8<<20), stats.VRAMCapacity)
	})
}

func TestPtrOffsetBytes(t *testing.T) {
	t.Run("is nothing for a nil pointer", func(t *testing.T) {
		assert.Zero(t, PtrOffsetBytes(nil))
	})

	t.Run("is nothing for a pointer that carries no offset", func(t *testing.T) {
		// The CPU driver's pointers address their own first byte, so there is no
		// separate offset to report.
		assert.Zero(t, PtrOffsetBytes(plainPtr{}))
	})

	t.Run("is what a pointer that carries one reports", func(t *testing.T) {
		// Metal's pointers do: Uintptr is the buffer handle, which every view of
		// one allocation shares, so a cache has to key on the offset as well.
		assert.Equal(t, int64(4096), PtrOffsetBytes(offsetPtr{off: 4096}))
	})
}

func TestKeyOf(t *testing.T) {
	t.Run("is the zero key for a nil pointer", func(t *testing.T) {
		assert.Equal(t, PtrKey{}, KeyOf(nil))
	})

	t.Run("tells apart two views of one allocation", func(t *testing.T) {
		base := offsetPtr{}
		assert.NotEqual(t, KeyOf(base.Offset(0, 64)), KeyOf(base.Offset(64, 64)))
	})

	t.Run("is equal for the same view", func(t *testing.T) {
		assert.Equal(t, KeyOf(offsetPtr{off: 64}), KeyOf(offsetPtr{}.Offset(64, 64)))
	})

	t.Run("holds allocation, offset and size", func(t *testing.T) {
		assert.Equal(t, PtrKey{Alloc: 1, Offset: 4096, Size: 64}, KeyOf(offsetPtr{off: 4096}))
	})
}

// plainPtr is a device pointer without an OffsetBytes method.
type plainPtr struct{}

func (plainPtr) Uintptr() uintptr                          { return 1 }
func (plainPtr) Size() int64                               { return 64 }
func (plainPtr) Offset(offset int64, size int64) DevicePtr { return plainPtr{} }
func (plainPtr) RawPointer() uintptr                       { return 1 }

// offsetPtr is a device pointer whose Uintptr is the allocation, as Metal's is.
type offsetPtr struct{ off int64 }

func (p offsetPtr) Uintptr() uintptr                          { return 1 }
func (p offsetPtr) Size() int64                               { return 64 }
func (p offsetPtr) Offset(offset int64, size int64) DevicePtr { return offsetPtr{off: p.off + offset} }
func (p offsetPtr) RawPointer() uintptr                       { return 1 }
func (p offsetPtr) OffsetBytes() int64                        { return p.off }
