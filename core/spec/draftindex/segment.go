package draftindex

import (
	"fmt"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/gpuer/storage/seglog"
)

const (
	sampleEvery = 256 // every 256th suffix keeps a RAM copy of its first tokens
	sampleKey   = 16  // tokens kept per sample (the longest context length tried)
	pageBytes   = 4096

	kindTok  uint8 = 1
	kindSA   uint8 = 2
	kindSamp uint8 = 3
)

// Segment is an immutable suffix array over a token stream. Small segments are
// RAM resident; large ones keep only the sampled suffixes in RAM and read the
// stream and the array through seglog (a lookup costs a handful of page reads).
type Segment struct {
	ID     uint64
	Tenant string
	Level  int
	N      int // tokens in the stream

	// RAM-resident form (nil for disk segments)
	tok []uint32
	sa  []uint32

	// sampled form (always present)
	samples []uint32 // nSamp * sampleKey
	samLen  []uint8  // valid tokens of each sample

	// disk form
	log *seglog.Log
	mu  sync.RWMutex // guards the locs (compaction moves them)
	loc segLocs
	pc  *pageCache

	reads   atomic.Int64
	readByt atomic.Int64
}

type segLocs struct{ Tok, SA, Samp seglog.Loc }

// BuildSegment builds an in-memory segment over stream (documents should each be
// terminated by Sep).
func BuildSegment(stream []uint32) *Segment {
	s := &Segment{N: len(stream), tok: stream, sa: BuildSuffixArray(stream)}
	s.buildSamples()
	return s
}

func (s *Segment) buildSamples() {
	ns := (s.N + sampleEvery - 1) / sampleEvery
	s.samples = make([]uint32, ns*sampleKey)
	s.samLen = make([]uint8, ns)
	for i := 0; i < ns; i++ {
		p := int(s.sa[i*sampleEvery])
		l := min(sampleKey, s.N-p)
		copy(s.samples[i*sampleKey:], s.tok[p:p+l])
		s.samLen[i] = intconv.Wrap[uint8](l)
	}
}

// cmpSample compares the first m tokens of pat with sample i: -1 sample < pat,
// 0 sample has pat as prefix, +1 sample > pat.
func (s *Segment) cmpSample(i int, pat []uint32) int {
	l := int(s.samLen[i])
	key := s.samples[i*sampleKey : i*sampleKey+l]
	for j, p := range pat {
		if j >= l {
			return -1
		}
		if key[j] != p {
			if key[j] < p {
				return -1
			}
			return 1
		}
	}
	return 0
}

func (s *Segment) tokRun(p, n int) ([]uint32, error) {
	if s.tok != nil {
		return s.tok[p : p+n], nil
	}
	b, err := s.readBytes(kindTok, p*4, n*4)
	if err != nil {
		return nil, err
	}
	return bytesU32(b), nil
}

func (s *Segment) saRun(a, n int) ([]uint32, error) {
	if s.sa != nil {
		return s.sa[a : a+n], nil
	}
	b, err := s.readBytes(kindSA, a*4, n*4)
	if err != nil {
		return nil, err
	}
	return bytesU32(b), nil
}

func bytesU32(b []byte) []uint32 {
	if len(b) == 0 {
		return nil
	}
	if uintptr(unsafe.Pointer(&b[0]))%4 == 0 { // #nosec G103 -- only the address is read, for the alignment or overlap check
		return membytes.As[uint32](b)
	}
	out := make([]uint32, len(b)/4)
	copy(membytes.Of(out)[:len(b)], b)
	return out
}

// u32Bytes views tokens as little-endian bytes (every supported target is LE).
func u32Bytes(s []uint32) []byte {
	if len(s) == 0 {
		return nil
	}
	return membytes.Of(s)
}

// readBytes reads [off, off+n) of the token or SA record through the page cache.
func (s *Segment) readBytes(kind uint8, off, n int) ([]byte, error) {
	s.mu.RLock()
	loc := s.loc.Tok
	if kind == kindSA {
		loc = s.loc.SA
	}
	s.mu.RUnlock()
	out := make([]byte, 0, n)
	for n > 0 {
		pg := off / pageBytes
		page, err := s.pc.get(s, kind, loc, pg)
		if err != nil {
			return nil, err
		}
		in := off - pg*pageBytes
		take := min(n, len(page)-in)
		if take <= 0 {
			return nil, fmt.Errorf("draftindex: short page read")
		}
		out = append(out, page[in:in+take]...)
		off += take
		n -= take
	}
	return out, nil
}

// cmpAt compares pat with the suffix starting at p.
func (s *Segment) cmpAt(p int, pat []uint32) (int, error) {
	m := len(pat)
	avail := min(m, s.N-p)
	var run []uint32
	var err error
	if avail > 0 {
		if run, err = s.tokRun(p, avail); err != nil {
			return 0, err
		}
	}
	for j := 0; j < m; j++ {
		if j >= avail {
			return -1, nil
		}
		if run[j] != pat[j] {
			if run[j] < pat[j] {
				return -1, nil
			}
			return 1, nil
		}
	}
	return 0, nil
}

// bound returns the first SA index whose suffix is >= pat (upper=false) or
// > pat in the prefix order (upper=true).
func (s *Segment) bound(pat []uint32, upper bool) (int, error) {
	ns := len(s.samLen)
	pred := func(c int) bool {
		if upper {
			return c > 0
		}
		return c >= 0
	}
	lo, hi := 0, ns
	for lo < hi {
		mid := (lo + hi) / 2
		c := s.cmpSample(mid, pat[:min(len(pat), sampleKey)])
		if c == 0 && len(pat) > sampleKey { // the sample is too short to tell
			at, err := s.saRun(mid*sampleEvery, 1)
			if err != nil {
				return 0, err
			}
			if c, err = s.cmpAt(int(at[0]), pat); err != nil {
				return 0, err
			}
		}
		if pred(c) {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	a := 0
	if lo > 0 {
		a = (lo-1)*sampleEvery + 1
	}
	b := s.N
	if lo < ns {
		b = lo * sampleEvery
	}
	if a >= b {
		return b, nil
	}
	run, err := s.saRun(a, b-a)
	if err != nil {
		return 0, err
	}
	l, h := 0, b-a
	for l < h {
		mid := (l + h) / 2
		c, err := s.cmpAt(int(run[mid]), pat)
		if err != nil {
			return 0, err
		}
		if pred(c) {
			h = mid
		} else {
			l = mid + 1
		}
	}
	return a + l, nil
}

// Range returns the SA interval [lo,hi) of suffixes starting with pat.
func (s *Segment) Range(pat []uint32) (lo, hi int, err error) {
	if s.N == 0 || len(pat) == 0 {
		return 0, 0, nil
	}
	if lo, err = s.bound(pat, false); err != nil {
		return
	}
	hi, err = s.bound(pat, true)
	return
}

// Count is the number of occurrences of pat in the stream.
func (s *Segment) Count(pat []uint32) (int, error) {
	lo, hi, err := s.Range(pat)
	return hi - lo, err
}

// Lookup finds the longest suffix of ctx (minLen..16 tokens) occurring in the
// stream and returns continuations of up to maxOcc of its occurrences.
func (s *Segment) Lookup(ctx []uint32, minLen, maxOcc, contLen int) (Result, error) {
	n := len(ctx)
	hiLen := min(n, sampleKey)
	if s.N == 0 || hiLen < minLen {
		return Result{}, nil
	}
	r0, b0 := s.reads.Load(), s.readByt.Load()
	// An occurrence of a longer suffix contains one of every shorter suffix, so
	// the longest matching length is found by binary search.
	lo, hi := minLen, hiLen
	best, bestLo, bestHi := 0, 0, 0
	for lo <= hi {
		m := (lo + hi) / 2
		a, b, err := s.Range(ctx[n-m:])
		if err != nil {
			return Result{}, err
		}
		if b > a {
			best, bestLo, bestHi = m, a, b
			lo = m + 1
		} else {
			hi = m - 1
		}
	}
	if best == 0 {
		return Result{Reads: int(s.reads.Load() - r0), Bytes: int(s.readByt.Load() - b0)}, nil
	}
	res := Result{MatchLen: best, Count: bestHi - bestLo}
	cnt := bestHi - bestLo
	take := min(cnt, maxOcc)
	var sas []uint32
	if cnt <= 512 || s.sa != nil {
		var err error
		if sas, err = s.saRun(bestLo, cnt); err != nil {
			return Result{}, err
		}
	}
	for i := 0; i < take; i++ {
		idx := i
		if take < cnt {
			idx = int(int64(i) * int64(cnt) / int64(take))
		}
		var p int
		if sas != nil {
			p = int(sas[idx])
		} else {
			run, err := s.saRun(bestLo+idx, 1)
			if err != nil {
				return Result{}, err
			}
			p = int(run[0])
		}
		st := p + best
		if st >= s.N {
			continue
		}
		run, err := s.tokRun(st, min(contLen, s.N-st))
		if err != nil {
			return Result{}, err
		}
		en := len(run)
		for j, t := range run {
			if t == Sep {
				en = j
				break
			}
		}
		if en > 0 {
			res.Conts = append(res.Conts, append([]uint32(nil), run[:en]...))
		}
	}
	if len(res.Conts) > 0 {
		res.Weight = float32(res.Count) / float32(len(res.Conts))
	}
	res.Reads, res.Bytes = int(s.reads.Load()-r0), int(s.readByt.Load()-b0)
	return res, nil
}

// pageCache is a small shared cache of 4 KiB pages of disk segments.
type pageCache struct {
	mu    sync.Mutex
	pages map[pcKey][]byte
	max   int
}

type pcKey struct {
	seg  *Segment
	kind uint8
	pg   int
}

func newPageCache(maxPages int) *pageCache {
	return &pageCache{pages: map[pcKey][]byte{}, max: maxPages}
}

func (c *pageCache) get(s *Segment, kind uint8, loc seglog.Loc, pg int) ([]byte, error) {
	k := pcKey{s, kind, pg}
	if c != nil {
		c.mu.Lock()
		if b, ok := c.pages[k]; ok {
			c.mu.Unlock()
			return b, nil
		}
		c.mu.Unlock()
	}
	off := pg * pageBytes
	n := min(pageBytes, int(loc.Len)-off)
	if n <= 0 {
		return nil, fmt.Errorf("draftindex: read past record end")
	}
	b, err := s.log.ReadRange(loc, off, n)
	if err != nil {
		return nil, err
	}
	s.reads.Add(1)
	s.readByt.Add(int64(n))
	if c != nil && c.max > 0 {
		c.mu.Lock()
		if len(c.pages) >= c.max {
			for kk := range c.pages { // random eviction
				delete(c.pages, kk)
				if len(c.pages) < c.max*3/4 {
					break
				}
			}
		}
		c.pages[k] = b
		c.mu.Unlock()
	}
	return b, nil
}

func (c *pageCache) dropSegment(s *Segment) {
	if c == nil {
		return
	}
	c.mu.Lock()
	for k := range c.pages {
		if k.seg == s {
			delete(c.pages, k)
		}
	}
	c.mu.Unlock()
}
