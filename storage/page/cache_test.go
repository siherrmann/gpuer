package page

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// hotSetHits plays `rounds` rounds of a hot set of `hot` pages through c and
// returns the hits after the first fifth, which is the warm-up.
func hotSetHits(c Cache, hot, rounds int) int {
	n := 0
	for r := 0; r < rounds; r++ {
		for i := int32(0); i < int32(hot); i++ {
			if c.Access(i) && r >= rounds/5 {
				n++
			}
		}
	}
	return n
}

// scanWith plays the hot set interleaved with a one-off scan of fresh pages and
// returns the hits on the hot set after round 50.
func scanWith(c Cache, hot, rounds, scan int) int {
	n := 0
	for r := 0; r < rounds; r++ {
		for i := int32(0); i < int32(hot); i++ {
			if c.Access(i) && r > 50 {
				n++
			}
		}
		for j := 0; j < scan; j++ {
			c.Access(int32(1000 + r*scan + j))
		}
	}
	return n
}

func TestNewLRU(t *testing.T) {
	t.Run("holds the capacity it is given", func(t *testing.T) {
		assert.Equal(t, 4, NewLRU(4).(*lru).cap)
	})

	t.Run("a capacity below one page is one page", func(t *testing.T) {
		assert.Equal(t, 1, NewLRU(0).(*lru).cap)
		assert.Equal(t, 1, NewLRU(-5).(*lru).cap)
	})
}

func TestLru_Access(t *testing.T) {
	t.Run("the first access to a page is a miss", func(t *testing.T) {
		c := NewLRU(4)
		assert.False(t, c.Access(7))
	})

	t.Run("a page that is resident hits", func(t *testing.T) {
		c := NewLRU(4)
		c.Access(7)
		assert.True(t, c.Access(7))
	})

	t.Run("the least recently used page is evicted", func(t *testing.T) {
		c := NewLRU(2)
		c.Access(1)
		c.Access(2)
		c.Access(1) // 2 is now the oldest
		c.Access(3) // evicts 2
		assert.True(t, c.Access(1))
		assert.False(t, c.Access(2))
	})

	t.Run("a working set that fits keeps hitting", func(t *testing.T) {
		assert.Equal(t, 4*16, hotSetHits(NewLRU(4), 4, 20))
	})

	t.Run("a scan flushes the hot set", func(t *testing.T) {
		// The reason tinyLFU exists: LRU admits every scanned page, so once a
		// round's scan is longer than the free capacity nothing hot survives it.
		assert.Zero(t, scanWith(NewLRU(16), 8, 200, 10))
	})
}

func TestNewTinyLFU(t *testing.T) {
	t.Run("holds the capacity it is given", func(t *testing.T) {
		assert.Equal(t, 4, NewTinyLFU(4).(*tinyLFU).cap)
	})

	t.Run("a capacity below one page is one page", func(t *testing.T) {
		assert.Equal(t, 1, NewTinyLFU(0).(*tinyLFU).cap)
	})

	t.Run("the sketch is a power of two at least eight times the capacity", func(t *testing.T) {
		c := NewTinyLFU(10).(*tinyLFU)
		assert.Equal(t, uint32(127), c.mask, "128 counters for 10 pages")
		for i := range c.sk {
			assert.Lenf(t, c.sk[i], 128, "row %d", i)
		}
	})
}

func TestTinyLFU_h(t *testing.T) {
	c := NewTinyLFU(10).(*tinyLFU)

	t.Run("stays inside the sketch", func(t *testing.T) {
		for p := int32(0); p < 1000; p++ {
			for i := range c.sk {
				require.Less(t, c.h(p, i), uint32(len(c.sk[i])))
			}
		}
	})

	t.Run("the rows hash a page differently", func(t *testing.T) {
		assert.NotEqual(t, c.h(7, 0), c.h(7, 1))
	})

	t.Run("is the same for the same page", func(t *testing.T) {
		assert.Equal(t, c.h(7, 0), c.h(7, 0))
	})
}

func TestTinyLFU_touch(t *testing.T) {
	t.Run("raises the estimate of the page", func(t *testing.T) {
		c := NewTinyLFU(10).(*tinyLFU)
		assert.Zero(t, c.est(7))
		c.touch(7)
		assert.Equal(t, uint8(1), c.est(7))
	})

	t.Run("the counters saturate", func(t *testing.T) {
		c := NewTinyLFU(10).(*tinyLFU)
		c.reset = 1 << 30 // no halving in this test
		for i := 0; i < 100; i++ {
			c.touch(7)
		}
		assert.Equal(t, uint8(15), c.est(7))
	})

	t.Run("halves every counter once enough was counted", func(t *testing.T) {
		c := NewTinyLFU(10).(*tinyLFU)
		c.reset = 4
		for i := 0; i < 4; i++ {
			c.touch(7)
		}
		assert.Equal(t, uint8(2), c.est(7), "4 touches, halved once")
		assert.Zero(t, c.adds)
	})
}

func TestTinyLFU_est(t *testing.T) {
	t.Run("is nothing for a page nothing touched", func(t *testing.T) {
		assert.Zero(t, NewTinyLFU(10).(*tinyLFU).est(7))
	})

	t.Run("is the smallest of the rows, so a collision does not inflate it", func(t *testing.T) {
		c := NewTinyLFU(10).(*tinyLFU)
		c.reset = 1 << 30
		for i := 0; i < 5; i++ {
			c.touch(7)
		}
		c.sk[0][c.h(7, 0)] = 15 // as a collision on row 0 would leave it
		assert.Equal(t, uint8(5), c.est(7))
	})
}

func TestTinyLFU_Access(t *testing.T) {
	t.Run("the first access to a page is a miss", func(t *testing.T) {
		assert.False(t, NewTinyLFU(4).Access(7))
	})

	t.Run("fills the free capacity before evicting anything", func(t *testing.T) {
		c := NewTinyLFU(4).(*tinyLFU)
		for i := int32(0); i < 4; i++ {
			c.Access(i)
		}
		assert.Len(t, c.ring, 4)
		for i := int32(0); i < 4; i++ {
			assert.Truef(t, c.Access(i), "page %d", i)
		}
	})

	t.Run("a working set that fits keeps hitting", func(t *testing.T) {
		assert.Equal(t, 4*16, hotSetHits(NewTinyLFU(4), 4, 20))
	})

	t.Run("a candidate colder than the victim is not admitted", func(t *testing.T) {
		c := NewTinyLFU(1).(*tinyLFU)
		for i := 0; i < 10; i++ {
			c.Access(1)
		}
		assert.False(t, c.Access(2))
		assert.True(t, c.Access(1), "the hot page kept its place")
	})

	t.Run("a scan does not flush the hot set", func(t *testing.T) {
		assert.GreaterOrEqual(t, scanWith(NewTinyLFU(16), 8, 200, 10), 8*140,
			"a scan LRU cannot survive (TestLru_Access) leaves the hot set in place")
	})
}

func TestTinyLFU_admit(t *testing.T) {
	t.Run("takes a free slot of the main region", func(t *testing.T) {
		c := NewTinyLFU(2).(*tinyLFU)
		c.admit(7)
		assert.Equal(t, []int32{7}, c.ring)
		assert.Contains(t, c.idx, int32(7))
	})

	t.Run("replaces the victim only when it is hotter", func(t *testing.T) {
		c := NewTinyLFU(1).(*tinyLFU)
		c.admit(1)
		for i := 0; i < 5; i++ {
			c.touch(1)
		}
		c.admit(2)
		assert.Equal(t, []int32{1}, c.ring, "the colder candidate is dropped")
		c.touch(2)
		for i := 0; i < 10; i++ {
			c.touch(2)
		}
		c.admit(2)
		assert.Equal(t, []int32{2}, c.ring, "the hotter candidate takes the slot")
		assert.NotContains(t, c.idx, int32(1))
	})
}

func TestNewWTinyLFU(t *testing.T) {
	t.Run("the window is a fifth of the capacity", func(t *testing.T) {
		c := NewWTinyLFU(100).(*wtiny)
		assert.Equal(t, 20, c.wcap)
		assert.Equal(t, 80, c.main.cap)
	})

	t.Run("a tiny capacity still has a window and a main region", func(t *testing.T) {
		c := NewWTinyLFU(1).(*wtiny)
		assert.Equal(t, 1, c.wcap)
		assert.Equal(t, 1, c.main.cap)
	})
}

func TestWtiny_Access(t *testing.T) {
	t.Run("the first access to a page is a miss", func(t *testing.T) {
		assert.False(t, NewWTinyLFU(20).Access(7))
	})

	t.Run("a page in the window hits", func(t *testing.T) {
		c := NewWTinyLFU(20)
		c.Access(7)
		assert.True(t, c.Access(7))
	})

	t.Run("a page pushed out of the window is kept when it is hot", func(t *testing.T) {
		c := NewWTinyLFU(20).(*wtiny)
		for i := 0; i < 30; i++ {
			c.Access(1) // hot enough to beat anything the window flushes later
		}
		for i := int32(100); i < 100+int32(c.wcap)*3; i++ {
			c.Access(i)
		}
		assert.True(t, c.Access(1), "the hot page moved into the main region")
	})

	t.Run("a working set that fits keeps hitting", func(t *testing.T) {
		assert.Equal(t, 4*16, hotSetHits(NewWTinyLFU(20), 4, 20))
	})

	t.Run("a scan does not flush the hot set", func(t *testing.T) {
		assert.GreaterOrEqual(t, scanWith(NewWTinyLFU(16), 8, 200, 10), 8*140)
	})
}
