package agg

import "sort"

// Entry is one counter of a TopK summary.
type Entry struct{ Key, Count uint64 }

// Heavy is the state of TopK: at most K counters in canonical order (Count
// descending, Key ascending, all counts > 0) plus D, the total decrement the
// summary has applied (the Misra-Gries error).
type Heavy struct {
	D uint64
	E []Entry
}

// TopK is a mergeable heavy-hitter summary with K counters (Misra-Gries /
// SpaceSaving family, Agarwal et al. "Mergeable summaries", 2012).
//
// Guarantee for every key with true total weight f over N total weight:
//
//	Lower(key) <= f <= Upper(key) = Lower(key) + D,   D <= N/(K+1)
//
// so every key with f > N/(K+1) is present. Merge sums counters, subtracts the
// (K+1)-th largest count from all, and keeps the K largest; ties are broken by
// key, so Merge is commutative. It is associative exactly as long as at most K
// distinct keys exist; beyond that different merge trees give different (but
// equally valid) summaries.
//
// KeyBytes (4 or 8, default 8) and CountBytes (1..8, default 4) are the codec
// widths; keys are masked to KeyBytes on Add, counts and D saturate in the
// codec only.
type TopK struct{ K, KeyBytes, CountBytes int }

func (t TopK) k() int {
	if t.K < 1 {
		return 1
	}
	return t.K
}
func (t TopK) kb() int {
	if t.KeyBytes == 4 {
		return 4
	}
	return 8
}
func (t TopK) cb() int { return normBytes(t.CountBytes, 4) }

func (t TopK) Identity() Heavy { return Heavy{E: make([]Entry, 0, t.k())} }
func (t TopK) Clone(s Heavy) Heavy {
	return Heavy{D: s.D, E: append(make([]Entry, 0, t.k()), s.E...)}
}

func (t TopK) Merge(dst *Heavy, src Heavy) {
	all := make([]Entry, 0, len(dst.E)+len(src.E))
	all = append(all, dst.E...)
	all = append(all, src.E...)
	sort.Slice(all, func(i, j int) bool { return all[i].Key < all[j].Key })
	w := 0
	for _, e := range all {
		if w > 0 && all[w-1].Key == e.Key {
			all[w-1].Count += e.Count
		} else {
			all[w] = e
			w++
		}
	}
	all = all[:w]
	sort.Slice(all, func(i, j int) bool {
		if all[i].Count != all[j].Count {
			return all[i].Count > all[j].Count
		}
		return all[i].Key < all[j].Key
	})
	d := dst.D + src.D
	if k := t.k(); len(all) > k {
		thr := all[k].Count
		d += thr
		all = all[:k]
		n := 0
		for _, e := range all {
			if e.Count > thr {
				e.Count -= thr
				all[n] = e
				n++
			}
		}
		all = all[:n]
	}
	dst.E = append(dst.E[:0], all...)
	dst.D = d
}

// Add counts n occurrences of key.
func (t TopK) Add(h *Heavy, key, n uint64) {
	if n == 0 {
		return
	}
	if t.kb() == 4 {
		key &= 0xffffffff
	}
	t.Merge(h, Heavy{E: []Entry{{key, n}}})
}

// Lower is the guaranteed minimum weight of key.
func (t TopK) Lower(h Heavy, key uint64) uint64 {
	for _, e := range h.E {
		if e.Key == key {
			return e.Count
		}
	}
	return 0
}

// Upper is the guaranteed maximum weight of key.
func (t TopK) Upper(h Heavy, key uint64) uint64 { return t.Lower(h, key) + h.D }

func (t TopK) Width() int     { return t.cb() + t.k()*(t.kb()+t.cb()) }
func (t TopK) Version() uint8 { return 1 }
func (t TopK) Spec() []byte   { return spec(idTopK, 1, t.k(), t.kb(), t.cb()) }

func (t TopK) Put(dst []byte, s Heavy) []byte {
	e := append([]Entry(nil), s.E...)
	sort.Slice(e, func(i, j int) bool {
		if e[i].Count != e[j].Count {
			return e[i].Count > e[j].Count
		}
		return e[i].Key < e[j].Key
	})
	if len(e) > t.k() {
		panic("agg: TopK has more than K entries")
	}
	dst = putU(dst, s.D, t.cb())
	for i := 0; i < t.k(); i++ {
		if i < len(e) {
			dst = putU(dst, e[i].Key, t.kb())
			dst = putU(dst, e[i].Count, t.cb())
		} else {
			dst = putU(dst, 0, t.kb()+t.cb())
		}
	}
	return dst
}

func (t TopK) Get(src []byte) (Heavy, int, error) {
	if len(src) < t.Width() {
		return Heavy{}, 0, ErrShort
	}
	h := t.Identity()
	h.D = getU(src, t.cb())
	p := t.cb()
	for i := 0; i < t.k(); i++ {
		key := getU(src[p:], t.kb())
		cnt := getU(src[p+t.kb():], t.cb())
		p += t.kb() + t.cb()
		if cnt == 0 {
			if key != 0 {
				return Heavy{}, 0, ErrCorrupt
			}
			continue
		}
		if len(h.E) < i { // a zero slot before a used slot
			return Heavy{}, 0, ErrCorrupt
		}
		if n := len(h.E); n > 0 {
			last := h.E[n-1]
			if cnt > last.Count || (cnt == last.Count && key <= last.Key) {
				return Heavy{}, 0, ErrCorrupt // not canonical or duplicate key adjacent
			}
		}
		h.E = append(h.E, Entry{key, cnt})
	}
	seen := make(map[uint64]struct{}, len(h.E))
	for _, e := range h.E {
		if _, dup := seen[e.Key]; dup {
			return Heavy{}, 0, ErrCorrupt
		}
		seen[e.Key] = struct{}{}
	}
	return h, t.Width(), nil
}
