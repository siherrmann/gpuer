package draftindex

import "github.com/siherrmann/gpuer/core/intconv"

// Hot is the in-RAM tier: a suffix automaton over the most recent tokens (for the
// longest self-match in O(1)) plus a bigram position chain that enumerates the
// earlier occurrences of the current context. When it holds more than Cap tokens
// it rebuilds itself from the newest Cap/2 (amortised O(1) per token).
type Hot struct {
	cap  int
	text []uint32

	// suffix automaton
	slen  []int32
	link  []int32
	ehead []int32 // first edge of the state, -1 none
	etok  []uint32
	eto   []int32
	esib  []int32
	tbl   u64tbl // (state,token) -> edge index
	last  int32

	// bigram chain: head[(a,b)] = latest end position, prev[pos] = earlier one
	chain u64tbl
	prev  []int32

	rebuilds int
	onEvict  func(dropped []uint32) // receives the tokens an eviction drops (a copy)
}

// NewHot returns an empty hot tier holding at most cap tokens (<=0: 1<<20).
func NewHot(cap int) *Hot {
	if cap <= 0 {
		cap = 1 << 20
	}
	h := &Hot{cap: cap}
	h.reset()
	return h
}

func (h *Hot) reset() {
	h.text = h.text[:0]
	h.slen = append(h.slen[:0], 0)
	h.link = append(h.link[:0], -1)
	h.ehead = append(h.ehead[:0], -1)
	h.etok, h.eto, h.esib = h.etok[:0], h.eto[:0], h.esib[:0]
	h.tbl.reset()
	h.chain.reset()
	h.prev = h.prev[:0]
	h.last = 0
}

// Len is the number of tokens held.
func (h *Hot) Len() int { return len(h.text) }

// Rebuilds counts how often the tier evicted old tokens.
func (h *Hot) Rebuilds() int { return h.rebuilds }

// Text returns the held tokens (do not modify).
func (h *Hot) Text() []uint32 { return h.text }

// Append adds tokens (use Sep between documents).
func (h *Hot) Append(toks ...uint32) {
	for _, t := range toks {
		if len(h.text) >= h.cap {
			h.evict()
		}
		h.add(t)
	}
}

func (h *Hot) evict() {
	keep := h.cap / 2
	old := append([]uint32(nil), h.text[len(h.text)-keep:]...)
	if h.onEvict != nil {
		h.onEvict(append([]uint32(nil), h.text[:len(h.text)-keep]...))
	}
	h.reset()
	h.rebuilds++
	for _, t := range old {
		h.add(t)
	}
}

func skey(state int32, tok uint32) uint64 {
	return uint64(intconv.Wrap[uint32](state))<<32 | uint64(tok)
}

func (h *Hot) next(state int32, tok uint32) int32 {
	if e, ok := h.tbl.get(skey(state, tok)); ok {
		return h.eto[e]
	}
	return -1
}

func (h *Hot) setNext(state int32, tok uint32, to int32) {
	if e, ok := h.tbl.get(skey(state, tok)); ok {
		h.eto[e] = to
		return
	}
	e := intconv.To[int32](len(h.etok))
	h.etok = append(h.etok, tok)
	h.eto = append(h.eto, to)
	h.esib = append(h.esib, h.ehead[state])
	h.ehead[state] = e
	h.tbl.put(skey(state, tok), e)
}

func (h *Hot) add(c uint32) {
	pos := intconv.To[int32](len(h.text))
	h.text = append(h.text, c)
	h.prev = append(h.prev, -1)
	if pos >= 1 {
		key := uint64(h.text[pos-1])<<32 | uint64(c)
		if old, ok := h.chain.get(key); ok {
			h.prev[pos] = old
		}
		h.chain.put(key, pos)
	}
	// suffix automaton extend
	cur := intconv.To[int32](len(h.slen))
	h.slen = append(h.slen, h.slen[h.last]+1)
	h.link = append(h.link, 0)
	h.ehead = append(h.ehead, -1)
	p := h.last
	for p != -1 && h.next(p, c) == -1 {
		h.setNext(p, c, cur)
		p = h.link[p]
	}
	if p == -1 {
		h.link[cur] = 0
	} else {
		q := h.next(p, c)
		if h.slen[p]+1 == h.slen[q] {
			h.link[cur] = q
		} else {
			cl := intconv.To[int32](len(h.slen))
			h.slen = append(h.slen, h.slen[p]+1)
			h.link = append(h.link, h.link[q])
			h.ehead = append(h.ehead, -1)
			for e := h.ehead[q]; e != -1; e = h.esib[e] {
				h.setNext(cl, h.etok[e], h.eto[e])
			}
			for p != -1 && h.next(p, c) == q {
				h.setNext(p, c, cl)
				p = h.link[p]
			}
			h.link[q] = cl
			h.link[cur] = cl
		}
	}
	h.last = cur
}

// SelfMatch is the length of the longest suffix of the held text that also
// occurs earlier in it.
func (h *Hot) SelfMatch() int {
	if len(h.text) == 0 {
		return 0
	}
	return int(h.slen[h.link[h.last]])
}

const maxCompare = 32

// Result is what one tier knows about a context.
type Result struct {
	MatchLen int        // longest matching context suffix (capped at maxCompare)
	Count    int        // occurrences of that match (lower bound for the hot tier)
	Conts    [][]uint32 // continuations of up to maxOcc occurrences
	Weight   float32    // weight of each continuation (count / len(Conts))
	Reads    int        // disk reads
	Bytes    int
}

// Lookup finds earlier occurrences of the longest suffix (>= minLen) of ctx. The
// tail of the held text is not an occurrence of itself: a candidate needs at least
// one continuation token.
func (h *Hot) Lookup(ctx []uint32, minLen, maxOcc, contLen, scan int) Result {
	n := len(ctx)
	if n < 2 || len(h.text) < 3 || minLen < 2 {
		return Result{}
	}
	a, b := ctx[n-2], ctx[n-1]
	if a == Sep || b == Sep {
		return Result{}
	}
	e, ok := h.chain.get(uint64(a)<<32 | uint64(b))
	if !ok {
		return Result{}
	}
	type cand struct {
		end int32
		ml  int
	}
	var cs []cand
	best := 0
	for steps := 0; e >= 0 && steps < scan; steps, e = steps+1, h.prev[e] {
		if int(e)+1 >= len(h.text) {
			continue
		}
		ml := 2
		for ml < maxCompare && int(e)-ml >= 0 && n-1-ml >= 0 {
			x := h.text[int(e)-ml]
			if x != ctx[n-1-ml] || x == Sep {
				break
			}
			ml++
		}
		if ml < minLen {
			continue
		}
		cs = append(cs, cand{e, ml})
		if ml > best {
			best = ml
		}
	}
	if best < minLen {
		return Result{}
	}
	thr := min(best, 16)
	res := Result{MatchLen: best}
	for _, c := range cs { // newest first
		if c.ml < thr {
			continue
		}
		res.Count++
		if len(res.Conts) >= maxOcc {
			continue
		}
		st := int(c.end) + 1
		en := min(st+contLen, len(h.text))
		for i := st; i < en; i++ {
			if h.text[i] == Sep {
				en = i
				break
			}
		}
		if en > st {
			res.Conts = append(res.Conts, append([]uint32(nil), h.text[st:en]...)) // the text moves when the tier evicts
		}
	}
	if len(res.Conts) > 0 {
		res.Weight = float32(res.Count) / float32(len(res.Conts))
	}
	return res
}

// u64tbl is an open-addressing uint64 -> int32 hash table.
type u64tbl struct {
	keys []uint64
	vals []int32
	used []bool
	n    int
}

func (t *u64tbl) reset() {
	for i := range t.used {
		t.used[i] = false
	}
	t.n = 0
}

func hash64(k uint64) uint64 {
	k ^= k >> 33
	k *= 0xff51afd7ed558ccd
	k ^= k >> 33
	k *= 0xc4ceb9fe1a85ec53
	k ^= k >> 33
	return k
}

func (t *u64tbl) get(k uint64) (int32, bool) {
	if len(t.keys) == 0 {
		return 0, false
	}
	mask := intconv.To[uint64](len(t.keys) - 1)
	for i := hash64(k) & mask; ; i = (i + 1) & mask {
		if !t.used[i] {
			return 0, false
		}
		if t.keys[i] == k {
			return t.vals[i], true
		}
	}
}

func (t *u64tbl) put(k uint64, v int32) {
	if (t.n+1)*2 > len(t.keys) {
		t.grow()
	}
	mask := intconv.To[uint64](len(t.keys) - 1)
	for i := hash64(k) & mask; ; i = (i + 1) & mask {
		if !t.used[i] {
			t.used[i], t.keys[i], t.vals[i] = true, k, v
			t.n++
			return
		}
		if t.keys[i] == k {
			t.vals[i] = v
			return
		}
	}
}

func (t *u64tbl) grow() {
	nk := len(t.keys) * 2
	if nk == 0 {
		nk = 1024
	}
	ok, ov, ou := t.keys, t.vals, t.used
	t.keys, t.vals, t.used, t.n = make([]uint64, nk), make([]int32, nk), make([]bool, nk), 0
	for i, u := range ou {
		if u {
			t.put(ok[i], ov[i])
		}
	}
}
