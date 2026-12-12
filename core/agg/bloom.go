package agg

import (
	"math"
	"math/bits"
)

// Bits is the state of Bloom: Words*64 filter bits.
type Bits []uint64

// Bloom is a classic Bloom filter over uint64 keys with double hashing
// over mix64. Merge is the bitwise OR (union of the key sets): an
// exact, idempotent, commutative monoid. Words*64 bits, K probes.
type Bloom struct{ Words, K int }

// NewBloom sizes a filter for n keys at false-positive rate p (classic -n ln p / ln2^2 formula).
func NewBloom(n int, p float64) Bloom {
	if n < 1 {
		n = 1
	}
	m := int(math.Ceil(-float64(n) * math.Log(p) / (math.Ln2 * math.Ln2)))
	m = (m + 63) / 64 * 64
	k := int(math.Round(float64(m) / float64(n) * math.Ln2))
	if k < 1 {
		k = 1
	}
	return Bloom{Words: m / 64, K: k}
}

func (b Bloom) words() int { return max(b.Words, 1) }
func (b Bloom) k() int     { return max(b.K, 1) }

func (b Bloom) Identity() Bits { return make(Bits, b.words()) }
func (b Bloom) Clone(s Bits) Bits {
	return append(make(Bits, 0, len(s)), s...)
}
func (b Bloom) Merge(dst *Bits, src Bits) {
	if len(*dst) != b.words() || len(src) != b.words() {
		panic("agg: Bloom size mismatch")
	}
	for i, x := range src {
		(*dst)[i] |= x
	}
}

// Add inserts key.
func (b Bloom) Add(s Bits, key uint64) {
	h1, h2 := hashes(key)
	m := uint64(len(s)) * 64
	for i := 0; i < b.k(); i++ {
		p := (h1 + uint64(i)*h2) % m
		s[p>>6] |= 1 << (p & 63)
	}
}

// Has reports whether key may be present (no false negatives).
func (b Bloom) Has(s Bits, key uint64) bool {
	h1, h2 := hashes(key)
	m := uint64(len(s)) * 64
	for i := 0; i < b.k(); i++ {
		p := (h1 + uint64(i)*h2) % m
		if s[p>>6]>>(p&63)&1 == 0 {
			return false
		}
	}
	return true
}

// Fill is the fraction of set bits.
func (b Bloom) Fill(s Bits) float64 {
	n := 0
	for _, w := range s {
		n += bits.OnesCount64(w)
	}
	return float64(n) / float64(len(s)*64)
}

// FalsePositiveRate estimates the current false-positive probability from the fill.
func (b Bloom) FalsePositiveRate(s Bits) float64 {
	return math.Pow(b.Fill(s), float64(b.k()))
}

// Cardinality estimates the number of distinct keys inserted (from the fill).
func (b Bloom) Cardinality(s Bits) float64 {
	m := float64(len(s) * 64)
	f := b.Fill(s)
	if f >= 1 {
		return math.Inf(1)
	}
	return -m / float64(b.k()) * math.Log(1-f)
}

func (b Bloom) Width() int     { return b.words() * 8 }
func (b Bloom) Version() uint8 { return 1 }
func (b Bloom) Spec() []byte   { return spec(idBloom, 1, b.words(), b.k()) }
func (b Bloom) Put(dst []byte, s Bits) []byte {
	if len(s) != b.words() {
		panic("agg: Bloom size mismatch")
	}
	for _, w := range s {
		dst = putU(dst, w, 8)
	}
	return dst
}
func (b Bloom) Get(src []byte) (Bits, int, error) {
	if len(src) < b.Width() {
		return nil, 0, ErrShort
	}
	s := make(Bits, b.words())
	for i := range s {
		s[i] = getU(src[i*8:], 8)
	}
	return s, b.Width(), nil
}

// hashes are the two independent hashes of key the double hashing of the
// filter derives its k probes from; the second is odd so it never repeats a
// probe early.
func hashes(key uint64) (uint64, uint64) {
	return mix64(key), mix64(key^0x9e3779b97f4a7c15) | 1
}
