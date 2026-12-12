package graph

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAlignUpBytes(t *testing.T) {
	tests := []struct {
		name     string
		in, want int64
	}{
		{"zero stays zero", 0, 0},
		{"one rounds up", 1, WEIGHT_ALIGN_BYTES},
		{"exact multiple unchanged", WEIGHT_ALIGN_BYTES, WEIGHT_ALIGN_BYTES},
		{"one past a multiple", WEIGHT_ALIGN_BYTES + 1, 2 * WEIGHT_ALIGN_BYTES},
		{"4096 is already aligned", 4096, 4096},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, alignUpBytes(tc.in))
		})
	}
}

func TestNewWeightPacker(t *testing.T) {
	t.Run("starts with the reserved prefix and no slots", func(t *testing.T) {
		p := NewWeightPacker()
		require.NotNil(t, p)
		assert.Empty(t, p.slots)
		assert.NotNil(t, p.byPtr)
		assert.Equal(t, -1, p.zeroSlot)
		assert.EqualValues(t, WEIGHT_ALIGN_BYTES, p.TotalBytes(), "offset 0 is reserved")
		assert.False(t, p.finalized)
	})
}

func TestWeightPacker_Add(t *testing.T) {
	t.Run("layout is aligned and ordered", func(t *testing.T) {
		p := NewWeightPacker()
		a, err := p.Add("convIn.w", &fakePtr{addr: 0x1000, size: 100})
		require.NoError(t, err)
		b, err := p.Add("convIn.b", &fakePtr{addr: 0x2000, size: 40})
		require.NoError(t, err)
		c, err := p.Add("res0.w", &fakePtr{addr: 0x3000, size: 4096})
		require.NoError(t, err)

		assert.EqualValues(t, WEIGHT_ALIGN_BYTES, a, "offset 0 must stay reserved")
		assert.EqualValues(t, 2*WEIGHT_ALIGN_BYTES, b, "every tensor is 256-byte aligned")
		assert.EqualValues(t, 3*WEIGHT_ALIGN_BYTES, c)
		assert.EqualValues(t, 3*WEIGHT_ALIGN_BYTES+alignUpBytes(4096), p.TotalBytes())
	})
	t.Run("identical pointers are packed once", func(t *testing.T) {
		p := NewWeightPacker()
		shared := &fakePtr{addr: 0xABC000, size: 256}
		first, err := p.Add("tied.a", shared)
		require.NoError(t, err)
		_, err = p.Add("filler", &fakePtr{addr: 0xDEF000, size: 64})
		require.NoError(t, err)
		again, err := p.Add("tied.b", shared)
		require.NoError(t, err)
		assert.Equal(t, first, again, "the same tensor must be packed once")
		assert.EqualValues(t, 2*WEIGHT_ALIGN_BYTES+alignUpBytes(64), p.TotalBytes())
		assert.Len(t, p.slots, 2)
	})
	t.Run("never hands out offset zero", func(t *testing.T) {
		p := NewWeightPacker()
		off, err := p.Add("first", &fakePtr{addr: 0x1234, size: 4})
		require.NoError(t, err)
		assert.NotZero(t, off)
	})
	t.Run("nil pointer is rejected", func(t *testing.T) {
		p := NewWeightPacker()
		_, err := p.Add("missing", nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "is nil")
		assert.Empty(t, p.slots)
	})
	t.Run("zero-sized weight still consumes no extra space", func(t *testing.T) {
		p := NewWeightPacker()
		off, err := p.Add("empty", &fakePtr{addr: 0x77, size: 0})
		require.NoError(t, err)
		assert.EqualValues(t, WEIGHT_ALIGN_BYTES, off)
		assert.EqualValues(t, WEIGHT_ALIGN_BYTES, p.TotalBytes())
	})
	t.Run("add after Materialize errors", func(t *testing.T) {
		d := newCPUDriver(t)
		w, err := d.Alloc(4)
		require.NoError(t, err)
		p := NewWeightPacker()
		_, err = p.Add("w", w)
		require.NoError(t, err)
		_, err = p.Materialize(d)
		require.NoError(t, err)

		_, err = p.Add("late", &fakePtr{addr: 0x2, size: 4})
		assert.ErrorContains(t, err, "after Materialize")
	})
}

func TestWeightPacker_Zeros(t *testing.T) {
	t.Run("shared block grows and smaller requests reuse it", func(t *testing.T) {
		p := NewWeightPacker()
		small, err := p.Zeros(16)
		require.NoError(t, err)
		_, err = p.Add("w", &fakePtr{addr: 0x9000, size: 128})
		require.NoError(t, err)
		big, err := p.Zeros(320)
		require.NoError(t, err)
		tiny, err := p.Zeros(4)
		require.NoError(t, err)

		assert.Equal(t, big, tiny, "later smaller requests reuse the grown block")
		assert.NotEqual(t, small, big, "a request past the first block size must get a big enough one")
		var zeroSlotBytes int64
		for _, s := range p.slots {
			if s.src == nil && s.offset == big {
				zeroSlotBytes = s.bytes
			}
		}
		assert.GreaterOrEqual(t, zeroSlotBytes, int64(320*4))
	})
	t.Run("never sits at offset zero", func(t *testing.T) {
		p := NewWeightPacker()
		z, err := p.Zeros(4)
		require.NoError(t, err)
		assert.NotZero(t, z)
	})
	t.Run("growing the last slot extends it in place", func(t *testing.T) {
		p := NewWeightPacker()
		first, err := p.Zeros(4)
		require.NoError(t, err)
		grown, err := p.Zeros(100)
		require.NoError(t, err)
		assert.Equal(t, first, grown)
		assert.Len(t, p.slots, 1)
		assert.EqualValues(t, first+alignUpBytes(400), p.TotalBytes())
	})
	t.Run("growth after a later tensor relocates instead of overwriting", func(t *testing.T) {
		p := NewWeightPacker()
		small, err := p.Zeros(4)
		require.NoError(t, err)
		after, err := p.Add("after", &fakePtr{addr: 0x5000, size: 64})
		require.NoError(t, err)
		grown, err := p.Zeros(320)
		require.NoError(t, err)
		assert.NotEqual(t, small, grown)
		assert.NotEqual(t, after, grown, "must not overlap the tensor added after the first block")
		assert.Greater(t, grown, after)
	})
	t.Run("zeros after Materialize errors", func(t *testing.T) {
		d := newCPUDriver(t)
		p := NewWeightPacker()
		_, err := p.Zeros(4)
		require.NoError(t, err)
		_, err = p.Materialize(d)
		require.NoError(t, err)

		_, err = p.Zeros(8)
		assert.ErrorContains(t, err, "after Materialize")
	})
}

func TestWeightPacker_TotalBytes(t *testing.T) {
	t.Run("grows by the aligned size of every weight", func(t *testing.T) {
		p := NewWeightPacker()
		assert.EqualValues(t, WEIGHT_ALIGN_BYTES, p.TotalBytes(), "starts with the reserved prefix")
		_, err := p.Add("a", &fakePtr{addr: 1, size: 300})
		require.NoError(t, err)
		assert.EqualValues(t, WEIGHT_ALIGN_BYTES+alignUpBytes(300), p.TotalBytes())
		_, err = p.Zeros(1)
		require.NoError(t, err)
		assert.EqualValues(t, 2*WEIGHT_ALIGN_BYTES+alignUpBytes(300), p.TotalBytes())
	})
}

func TestWeightPacker_Materialize(t *testing.T) {
	t.Run("zeroes the pool and copies tensors to their offsets", func(t *testing.T) {
		d := newCPUDriver(t)
		src, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(src)
		payload := make([]byte, 64)
		for i := range payload {
			payload[i] = byte(i + 1)
		}
		require.NoError(t, d.MemcpyH2D(src, payload))

		p := NewWeightPacker()
		off, err := p.Add("w", src)
		require.NoError(t, err)
		zoff, err := p.Zeros(8)
		require.NoError(t, err)

		pool, err := p.Materialize(d)
		require.NoError(t, err)
		require.NotNil(t, pool)
		defer d.Free(pool)

		got := make([]byte, p.TotalBytes())
		require.NoError(t, d.MemcpyD2H(got, pool))
		assert.Equal(t, payload, got[off:off+64], "tensor must land at its packed offset")
		for i := zoff; i < zoff+32; i++ {
			require.Zerof(t, got[i], "shared zero block byte %d is not zero", i)
		}
		for i := off + 64; i < off+WEIGHT_ALIGN_BYTES; i++ {
			require.Zerof(t, got[i], "alignment padding byte %d is not zero", i)
		}
		for i := int64(0); i < WEIGHT_ALIGN_BYTES; i++ {
			require.Zerof(t, got[i], "reserved prefix byte %d is not zero", i)
		}
	})
	t.Run("second call returns the same pool without repacking", func(t *testing.T) {
		d := newCPUDriver(t)
		w, err := d.Alloc(4)
		require.NoError(t, err)
		p := NewWeightPacker()
		_, err = p.Add("w", w)
		require.NoError(t, err)
		first, err := p.Materialize(d)
		require.NoError(t, err)
		second, err := p.Materialize(d)
		require.NoError(t, err)
		assert.Equal(t, first, second)
	})
	t.Run("nothing to pack errors", func(t *testing.T) {
		d := newCPUDriver(t)
		_, err := (&WeightPacker{}).Materialize(d)
		assert.ErrorContains(t, err, "nothing to pack")
	})
	t.Run("alloc failure errors", func(t *testing.T) {
		d := newCPUDriver(t)
		p := NewWeightPacker()
		_, err := p.Add("w", &fakePtr{addr: 0x1, size: 4})
		require.NoError(t, err)
		_, err = p.Materialize(allocFailDriver{d})
		assert.ErrorContains(t, err, "alloc")
		assert.False(t, p.finalized, "a failed Materialize must stay retryable")
	})
	t.Run("zeroing failure errors", func(t *testing.T) {
		d := newCPUDriver(t)
		p := NewWeightPacker()
		_, err := p.Add("w", &fakePtr{addr: 0x1, size: 4})
		require.NoError(t, err)
		_, err = p.Materialize(memcpyFailDriver{d})
		assert.ErrorContains(t, err, "zero pool")
		assert.False(t, p.finalized)
	})
	t.Run("copy failure errors", func(t *testing.T) {
		d := newCPUDriver(t)
		p := NewWeightPacker()
		_, err := p.Add("w", &fakePtr{addr: 0x999, size: 64})
		require.NoError(t, err)
		_, err = p.Materialize(d)
		assert.ErrorContains(t, err, "copy")
		assert.False(t, p.finalized)
	})
	t.Run("a lazy weight uploads straight into its slot", func(t *testing.T) {
		d := newCPUDriver(t)
		payload := []byte{9, 8, 7, 6, 5, 4, 3, 2}
		p := NewWeightPacker()
		off, err := p.Add("lazy", &lazyPtr{fakePtr: fakePtr{addr: 0x1000, size: 8}, payload: payload})
		require.NoError(t, err)
		pool, err := p.Materialize(d)
		require.NoError(t, err)
		defer d.Free(pool)
		got := make([]byte, p.TotalBytes())
		require.NoError(t, d.MemcpyD2H(got, pool))
		assert.Equal(t, payload, got[off:off+8])
	})
	t.Run("a failing lazy upload errors and stays retryable", func(t *testing.T) {
		d := newCPUDriver(t)
		p := NewWeightPacker()
		_, err := p.Add("lazy", &lazyPtr{fakePtr: fakePtr{addr: 0x1000, size: 8}, err: assert.AnError})
		require.NoError(t, err)
		_, err = p.Materialize(d)
		assert.ErrorIs(t, err, assert.AnError)
		assert.False(t, p.finalized)
	})
}
