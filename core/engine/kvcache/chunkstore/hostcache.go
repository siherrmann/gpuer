package chunkstore

import (
	"sync"
	"sync/atomic"
)

// bufPool recycles the large host buffers layer blocks are read into, so a
// steady stream of loads allocates (and, with PinHost, DMA-registers) each size
// class once instead of per request.
type bufPool struct {
	mu   sync.Mutex
	free map[int][][]byte
	pin  func([]byte) error
}

func newBufPool(pin func([]byte) error) *bufPool {
	return &bufPool{free: map[int][][]byte{}, pin: pin}
}

func sizeClass(n int) int {
	c := 1 << 16
	for c < n {
		c <<= 1
	}
	return c
}

// get returns a buffer of len n (capacity a size class).
func (p *bufPool) get(n int) []byte {
	c := sizeClass(n)
	p.mu.Lock()
	if l := p.free[c]; len(l) > 0 {
		b := l[len(l)-1]
		p.free[c] = l[:len(l)-1]
		p.mu.Unlock()
		return b[:n]
	}
	p.mu.Unlock()
	b := make([]byte, c)
	if p.pin != nil {
		_ = p.pin(b)
	}
	return b[:n]
}

type blockID struct {
	key   ChunkKey
	layer int
}

type hostBlock struct {
	data   []byte
	hits   uint32
	tick   uint64
	pinned bool
}

// hostCache is the host-RAM tier: layer blocks of chunks that were read from
// disk, kept so the next hit skips the NVMe. Eviction samples a few blocks and
// drops the one with the fewest hits (ties: the oldest).
type hostCache struct {
	mu     sync.Mutex
	budget int64
	used   int64
	m      map[blockID]*hostBlock
	perKey map[ChunkKey]int
	pinKey map[ChunkKey]bool
	tick   uint64
	n      atomic.Int64
}

func newHostCache(budget int64) *hostCache {
	return &hostCache{budget: budget, m: map[blockID]*hostBlock{}, perKey: map[ChunkKey]int{}, pinKey: map[ChunkKey]bool{}}
}

func (h *hostCache) bytes() int64 {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.used
}

func (h *hostCache) setPinned(k ChunkKey, on bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if on {
		h.pinKey[k] = true
	} else {
		delete(h.pinKey, k)
	}
	for id, b := range h.m {
		if id.key == k {
			b.pinned = on
		}
	}
}

// get returns the cached block (not a copy; blocks are immutable once cached).
func (h *hostCache) get(k ChunkKey, layer int) []byte {
	if h.budget <= 0 {
		return nil
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	b := h.m[blockID{k, layer}]
	if b == nil {
		return nil
	}
	h.tick++
	b.tick = h.tick
	b.hits++
	return b.data
}

// resident is how many layer blocks of k the tier holds.
func (h *hostCache) resident(k ChunkKey) int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.perKey[k]
}

// put caches a copy of data for (k, layer) if it fits the budget, evicting
// colder blocks to make room.
func (h *hostCache) put(k ChunkKey, layer int, data []byte, pool *bufPool) {
	n := int64(len(data))
	if h.budget <= 0 || n > h.budget {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	id := blockID{k, layer}
	if _, ok := h.m[id]; ok {
		return
	}
	for h.used+n > h.budget {
		if !h.evictOne() {
			return
		}
	}
	buf := pool.get(len(data))
	copy(buf, data)
	h.tick++
	h.m[id] = &hostBlock{data: buf, tick: h.tick, pinned: h.pinKey[k]}
	h.perKey[k]++
	h.used += n
}

// evictOne drops the coldest of a sample of blocks; false when nothing is evictable.
func (h *hostCache) evictOne() bool {
	var victim blockID
	var vb *hostBlock
	i := 0
	for id, b := range h.m {
		if b.pinned {
			continue
		}
		if vb == nil || b.hits < vb.hits || (b.hits == vb.hits && b.tick < vb.tick) {
			victim, vb = id, b
		}
		if i++; i >= 16 {
			break
		}
	}
	if vb == nil {
		return false
	}
	h.drop(victim)
	return true
}

func (h *hostCache) drop(id blockID) {
	b := h.m[id]
	if b == nil {
		return
	}
	delete(h.m, id)
	h.used -= int64(len(b.data))
	if h.perKey[id.key]--; h.perKey[id.key] <= 0 {
		delete(h.perKey, id.key)
	}
}

// forget drops every block of k (the chunk was evicted or relocated).
func (h *hostCache) forget(k ChunkKey) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for id := range h.m {
		if id.key == k {
			h.drop(id)
		}
	}
	delete(h.pinKey, k)
}
