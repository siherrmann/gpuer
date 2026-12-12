package agg

// Counts is the state of Histogram: one counter per fixed bucket.
type Counts []uint64

// Histogram has a fixed number of buckets; the caller maps values to bucket
// indices (see LinearBin). Bytes (1..8, default 4) is the encoded width per
// bucket (saturating); the in-memory counters wrap, so Sub is an exact group
// inverse.
type Histogram struct{ Buckets, Bytes int }

func (h Histogram) n() int           { return normBytes(h.Bytes, 4) }
func (h Histogram) Identity() Counts { return make(Counts, h.Buckets) }
func (h Histogram) Clone(s Counts) Counts {
	return append(make(Counts, 0, len(s)), s...)
}
func (h Histogram) check(s Counts) {
	if len(s) != h.Buckets {
		panic("agg: Histogram bucket mismatch")
	}
}
func (h Histogram) Merge(dst *Counts, src Counts) {
	h.check(*dst)
	h.check(src)
	for i, x := range src {
		(*dst)[i] += x
	}
}
func (h Histogram) Sub(dst *Counts, src Counts) {
	h.check(*dst)
	h.check(src)
	for i, x := range src {
		(*dst)[i] -= x
	}
}

// Add adds n to bucket i (out-of-range indices clamp to the edge buckets).
func (h Histogram) Add(s Counts, i int, n uint64) {
	h.check(s)
	if i < 0 {
		i = 0
	}
	if i >= h.Buckets {
		i = h.Buckets - 1
	}
	s[i] += n
}

func (h Histogram) Width() int     { return h.Buckets * h.n() }
func (h Histogram) Version() uint8 { return 1 }
func (h Histogram) Spec() []byte   { return spec(idHistogram, 1, h.Buckets, h.n()) }
func (h Histogram) Put(dst []byte, s Counts) []byte {
	h.check(s)
	for _, x := range s {
		dst = putU(dst, x, h.n())
	}
	return dst
}
func (h Histogram) Get(src []byte) (Counts, int, error) {
	if len(src) < h.Width() {
		return nil, 0, ErrShort
	}
	s := make(Counts, h.Buckets)
	for i := range s {
		s[i] = getU(src[i*h.n():], h.n())
	}
	return s, h.Width(), nil
}
