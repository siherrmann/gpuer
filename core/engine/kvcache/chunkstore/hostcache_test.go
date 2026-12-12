package chunkstore

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// keyN is a distinct chunk key for a test.
func keyN(n byte) ChunkKey {
	var k ChunkKey
	k[0] = n
	return k
}

func TestNewBufPool(t *testing.T) {
	t.Run("starts empty and pins nothing", func(t *testing.T) {
		p := newBufPool(nil)
		assert.Empty(t, p.free)
		assert.Nil(t, p.pin)
	})
}

func TestSizeClass(t *testing.T) {
	t.Run("is at least 64 KiB", func(t *testing.T) {
		assert.Equal(t, 1<<16, sizeClass(1))
		assert.Equal(t, 1<<16, sizeClass(1<<16))
	})

	t.Run("doubles until it fits", func(t *testing.T) {
		assert.Equal(t, 1<<17, sizeClass(1<<16+1))
		assert.Equal(t, 1<<20, sizeClass(1<<20))
		assert.Equal(t, 1<<21, sizeClass(1<<20+1))
	})

	t.Run("never returns less than asked for", func(t *testing.T) {
		for n := 1; n < 1<<22; n *= 3 {
			require.GreaterOrEqualf(t, sizeClass(n), n, "n=%d", n)
		}
	})
}

func TestBufPool_get(t *testing.T) {
	t.Run("returns a buffer of the length asked for", func(t *testing.T) {
		b := newBufPool(nil).get(100)
		assert.Len(t, b, 100)
		assert.Equal(t, 1<<16, cap(b), "its capacity is the size class")
	})

	t.Run("registers a new buffer for DMA when it can", func(t *testing.T) {
		n := 0
		p := newBufPool(func([]byte) error { n++; return nil })
		p.get(100)
		p.get(1 << 20)
		assert.Equal(t, 2, n, "one registration per allocation")
	})

	t.Run("a registration that fails does not fail the allocation", func(t *testing.T) {
		p := newBufPool(func([]byte) error { return assert.AnError })
		assert.Len(t, p.get(100), 100)
	})
}

func TestNewHostCache(t *testing.T) {
	t.Run("starts empty", func(t *testing.T) {
		h := newHostCache(1 << 20)
		assert.Zero(t, h.bytes())
		assert.Zero(t, h.resident(keyN(1)))
	})
}

func TestHostCache_bytes(t *testing.T) {
	t.Run("is what the cached blocks take", func(t *testing.T) {
		h := newHostCache(1 << 20)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 100), p)
		assert.Equal(t, int64(100), h.bytes())
		h.put(keyN(1), 1, make([]byte, 50), p)
		assert.Equal(t, int64(150), h.bytes())
	})
}

func TestHostCache_setPinned(t *testing.T) {
	t.Run("a pinned chunk is not evicted", func(t *testing.T) {
		h := newHostCache(200)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 100), p)
		h.setPinned(keyN(1), true)
		h.put(keyN(2), 0, make([]byte, 100), p)
		h.put(keyN(3), 0, make([]byte, 100), p) // needs room: only key 2 may go
		assert.NotNil(t, h.get(keyN(1), 0))
	})

	t.Run("pinning applies to the blocks cached later too", func(t *testing.T) {
		h := newHostCache(1 << 20)
		p := newBufPool(nil)
		h.setPinned(keyN(1), true)
		h.put(keyN(1), 0, make([]byte, 100), p)
		h.mu.Lock()
		pinned := h.m[blockID{keyN(1), 0}].pinned
		h.mu.Unlock()
		assert.True(t, pinned)
	})

	t.Run("unpinning makes the blocks evictable again", func(t *testing.T) {
		h := newHostCache(100)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 100), p)
		h.setPinned(keyN(1), true)
		h.put(keyN(2), 0, make([]byte, 100), p)
		require.NotNil(t, h.get(keyN(1), 0))
		h.setPinned(keyN(1), false)
		h.put(keyN(2), 0, make([]byte, 100), p)
		assert.Nil(t, h.get(keyN(1), 0))
	})
}

func TestHostCache_get(t *testing.T) {
	t.Run("returns a cached block", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.put(keyN(1), 3, []byte("abc"), newBufPool(nil))
		assert.Equal(t, []byte("abc"), h.get(keyN(1), 3))
	})

	t.Run("is nil for a block the tier does not hold", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.put(keyN(1), 3, []byte("abc"), newBufPool(nil))
		assert.Nil(t, h.get(keyN(1), 4))
		assert.Nil(t, h.get(keyN(2), 3))
	})

	t.Run("a tier without a budget holds nothing", func(t *testing.T) {
		h := newHostCache(0)
		h.put(keyN(1), 0, []byte("abc"), newBufPool(nil))
		assert.Nil(t, h.get(keyN(1), 0))
	})

	t.Run("a hit makes the block warmer", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.put(keyN(1), 0, []byte("abc"), newBufPool(nil))
		h.get(keyN(1), 0)
		h.mu.Lock()
		hits := h.m[blockID{keyN(1), 0}].hits
		h.mu.Unlock()
		assert.Equal(t, uint32(1), hits)
	})
}

func TestHostCache_resident(t *testing.T) {
	t.Run("counts the blocks of one chunk", func(t *testing.T) {
		h := newHostCache(1 << 20)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 10), p)
		h.put(keyN(1), 1, make([]byte, 10), p)
		h.put(keyN(2), 0, make([]byte, 10), p)
		assert.Equal(t, 2, h.resident(keyN(1)))
		assert.Equal(t, 1, h.resident(keyN(2)))
	})

	t.Run("a chunk the tier does not hold has none", func(t *testing.T) {
		assert.Zero(t, newHostCache(1<<20).resident(keyN(9)))
	})
}

func TestHostCache_put(t *testing.T) {
	t.Run("caches a copy, so the caller may reuse its buffer", func(t *testing.T) {
		h := newHostCache(1 << 20)
		data := []byte("abc")
		h.put(keyN(1), 0, data, newBufPool(nil))
		copy(data, "xyz")
		assert.Equal(t, []byte("abc"), h.get(keyN(1), 0))
	})

	t.Run("a second put of the same block is ignored", func(t *testing.T) {
		h := newHostCache(1 << 20)
		p := newBufPool(nil)
		h.put(keyN(1), 0, []byte("abc"), p)
		h.put(keyN(1), 0, []byte("xyz"), p)
		assert.Equal(t, []byte("abc"), h.get(keyN(1), 0))
		assert.Equal(t, int64(3), h.bytes())
	})

	t.Run("a block larger than the budget is not cached", func(t *testing.T) {
		h := newHostCache(10)
		h.put(keyN(1), 0, make([]byte, 100), newBufPool(nil))
		assert.Zero(t, h.bytes())
	})

	t.Run("a tier without a budget caches nothing", func(t *testing.T) {
		h := newHostCache(0)
		h.put(keyN(1), 0, []byte("abc"), newBufPool(nil))
		assert.Zero(t, h.bytes())
	})

	t.Run("stays inside the budget", func(t *testing.T) {
		h := newHostCache(250)
		p := newBufPool(nil)
		for i := byte(0); i < 10; i++ {
			h.put(keyN(i), 0, make([]byte, 100), p)
			require.LessOrEqualf(t, h.bytes(), int64(250), "after key %d", i)
		}
	})

	t.Run("every block pinned leaves no room for a new one", func(t *testing.T) {
		h := newHostCache(100)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 100), p)
		h.setPinned(keyN(1), true)
		h.put(keyN(2), 0, make([]byte, 100), p)
		assert.Nil(t, h.get(keyN(2), 0))
		assert.NotNil(t, h.get(keyN(1), 0))
	})
}

func TestHostCache_evictOne(t *testing.T) {
	t.Run("drops the block with the fewest hits", func(t *testing.T) {
		h := newHostCache(1 << 20)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 10), p)
		h.put(keyN(2), 0, make([]byte, 10), p)
		for i := 0; i < 5; i++ {
			h.get(keyN(1), 0)
		}
		h.mu.Lock()
		ok := h.evictOne()
		h.mu.Unlock()
		require.True(t, ok)
		assert.NotNil(t, h.get(keyN(1), 0), "the warm block stayed")
		assert.Nil(t, h.get(keyN(2), 0))
	})

	t.Run("among equally cold blocks the oldest goes", func(t *testing.T) {
		h := newHostCache(1 << 20)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 10), p)
		h.put(keyN(2), 0, make([]byte, 10), p)
		h.mu.Lock()
		h.evictOne()
		h.mu.Unlock()
		assert.Nil(t, h.get(keyN(1), 0))
	})

	t.Run("nothing evictable is reported", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.mu.Lock()
		ok := h.evictOne()
		h.mu.Unlock()
		assert.False(t, ok)
	})

	t.Run("a pinned block is never the victim", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.put(keyN(1), 0, make([]byte, 10), newBufPool(nil))
		h.setPinned(keyN(1), true)
		h.mu.Lock()
		ok := h.evictOne()
		h.mu.Unlock()
		assert.False(t, ok)
	})
}

func TestHostCache_drop(t *testing.T) {
	t.Run("removes the block and its bytes", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.put(keyN(1), 0, make([]byte, 10), newBufPool(nil))
		h.mu.Lock()
		h.drop(blockID{keyN(1), 0})
		h.mu.Unlock()
		assert.Zero(t, h.bytes())
		assert.Zero(t, h.resident(keyN(1)))
	})

	t.Run("a block that is not there is no error", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.mu.Lock()
		assert.NotPanics(t, func() { h.drop(blockID{keyN(9), 0}) })
		h.mu.Unlock()
	})
}

func TestHostCache_forget(t *testing.T) {
	t.Run("drops every block of the chunk", func(t *testing.T) {
		h := newHostCache(1 << 20)
		p := newBufPool(nil)
		h.put(keyN(1), 0, make([]byte, 10), p)
		h.put(keyN(1), 1, make([]byte, 10), p)
		h.put(keyN(2), 0, make([]byte, 10), p)
		h.forget(keyN(1))
		assert.Zero(t, h.resident(keyN(1)))
		assert.Equal(t, 1, h.resident(keyN(2)))
		assert.Equal(t, int64(10), h.bytes())
	})

	t.Run("a pinned chunk is forgotten too", func(t *testing.T) {
		h := newHostCache(1 << 20)
		h.put(keyN(1), 0, make([]byte, 10), newBufPool(nil))
		h.setPinned(keyN(1), true)
		h.forget(keyN(1))
		assert.Zero(t, h.resident(keyN(1)))
		h.mu.Lock()
		_, stillPinned := h.pinKey[keyN(1)]
		h.mu.Unlock()
		assert.False(t, stillPinned)
	})

	t.Run("a chunk the tier does not hold is no error", func(t *testing.T) {
		h := newHostCache(1 << 20)
		assert.NotPanics(t, func() { h.forget(keyN(9)) })
	})
}
