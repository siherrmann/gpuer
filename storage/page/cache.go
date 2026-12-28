package page

import (
	"container/list"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Cache is a page cache simulator: Access reports whether page p was resident (and admits it on a miss).
type Cache interface{ Access(p int32) bool }

type lru struct {
	cap int
	m   map[int32]*list.Element
	l   *list.List
}

// NewLRU returns an LRU cache of cap pages.
func NewLRU(cap int) Cache {
	return &lru{cap: max(cap, 1), m: map[int32]*list.Element{}, l: list.New()}
}

func (c *lru) Access(p int32) bool {
	if e, ok := c.m[p]; ok {
		c.l.MoveToFront(e)
		return true
	}
	c.m[p] = c.l.PushFront(p)
	if c.l.Len() > c.cap {
		b := c.l.Back()
		delete(c.m, b.Value.(int32))
		c.l.Remove(b)
	}
	return false
}

// tinyLFU is CLOCK eviction with a count-min frequency sketch admission filter (a candidate only replaces the
// CLOCK victim when its estimated frequency is higher): scans cannot flush the hot set.
type tinyLFU struct {
	cap   int
	ring  []int32
	ref   []bool
	idx   map[int32]int
	hand  int
	sk    [4][]uint8
	mask  uint32
	adds  int
	reset int
}

// NewTinyLFU returns a CLOCK cache with TinyLFU admission of cap pages.
func NewTinyLFU(cap int) Cache {
	cap = max(cap, 1)
	w := 1
	for w < cap*8 {
		w <<= 1
	}
	c := &tinyLFU{cap: cap, idx: map[int32]int{}, mask: intconv.To[uint32](w - 1), reset: cap * 10}
	for i := range c.sk {
		c.sk[i] = make([]uint8, w)
	}
	return c
}

func (c *tinyLFU) h(p int32, i int) uint32 {
	x := intconv.Wrap[uint32](p)*2654435761 + intconv.To[uint32](i)*0x9e3779b9
	x ^= x >> 15
	x *= 0x85ebca6b
	x ^= x >> 13
	return x & c.mask
}

func (c *tinyLFU) touch(p int32) {
	for i := range c.sk {
		j := c.h(p, i)
		if c.sk[i][j] < 15 {
			c.sk[i][j]++
		}
	}
	c.adds++
	if c.adds >= c.reset {
		c.adds = 0
		for i := range c.sk {
			for j := range c.sk[i] {
				c.sk[i][j] >>= 1
			}
		}
	}
}

func (c *tinyLFU) est(p int32) uint8 {
	m := uint8(255)
	for i := range c.sk {
		if v := c.sk[i][c.h(p, i)]; v < m {
			m = v
		}
	}
	return m
}

func (c *tinyLFU) Access(p int32) bool {
	c.touch(p)
	if i, ok := c.idx[p]; ok {
		c.ref[i] = true
		return true
	}
	if len(c.ring) < c.cap {
		c.idx[p] = len(c.ring)
		c.ring = append(c.ring, p)
		c.ref = append(c.ref, false)
		return false
	}
	for { // find the CLOCK victim
		if c.ref[c.hand] {
			c.ref[c.hand] = false
			c.hand = (c.hand + 1) % c.cap
			continue
		}
		break
	}
	v := c.ring[c.hand]
	if c.est(p) > c.est(v) {
		delete(c.idx, v)
		c.ring[c.hand] = p
		c.idx[p] = c.hand
		c.hand = (c.hand + 1) % c.cap
	}
	return false
}

// wtiny is W-TinyLFU: a small LRU window absorbs recency bursts (sessions), a CLOCK/TinyLFU main region keeps the
// frequent pages; a page leaving the window is admitted only when its frequency beats the main victim's.
type wtiny struct {
	win  *lru
	main *tinyLFU
	wcap int
}

// NewWTinyLFU returns W-TinyLFU with a window of 20% of the capacity.
func NewWTinyLFU(cap int) Cache {
	w := max(cap/5, 1)
	return &wtiny{win: &lru{cap: w, m: map[int32]*list.Element{}, l: list.New()}, main: NewTinyLFU(max(cap-w, 1)).(*tinyLFU), wcap: w}
}

func (c *wtiny) Access(p int32) bool {
	c.main.touch(p)
	if _, ok := c.win.m[p]; ok {
		c.win.Access(p)
		return true
	}
	if i, ok := c.main.idx[p]; ok {
		c.main.ref[i] = true
		return true
	}
	// miss: enters the window; the window's LRU victim contends for the main region
	c.win.m[p] = c.win.l.PushFront(p)
	if c.win.l.Len() > c.wcap {
		b := c.win.l.Back()
		v := b.Value.(int32)
		delete(c.win.m, v)
		c.win.l.Remove(b)
		c.main.admit(v)
	}
	return false
}

// admit inserts v into the main region if it has room or beats the CLOCK victim's frequency.
func (c *tinyLFU) admit(p int32) {
	if len(c.ring) < c.cap {
		c.idx[p] = len(c.ring)
		c.ring = append(c.ring, p)
		c.ref = append(c.ref, false)
		return
	}
	for c.ref[c.hand] {
		c.ref[c.hand] = false
		c.hand = (c.hand + 1) % c.cap
	}
	v := c.ring[c.hand]
	if c.est(p) > c.est(v) {
		delete(c.idx, v)
		c.ring[c.hand] = p
		c.idx[p] = c.hand
		c.hand = (c.hand + 1) % c.cap
	}
}
