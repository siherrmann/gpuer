// Package agg provides mergeable summaries ("aggregates") as commutative
// monoids with a fixed, deterministic byte codec, meant for page headers and
// run manifests. It knows nothing about units, tokens or models: states are
// plain values, descriptors carry the (fixed) parameters.
//
// A descriptor (Count, Sum, SumVec, ...) implements Agg[S] for its state type S:
//
//	Identity() S                 the neutral element (fresh, owns its memory)
//	Merge(dst *S, src S)         dst = dst (+) src, commutative and associative
//	Clone(S) S                   deep copy
//	Put/Get/Width                fixed-width payload codec (no length prefix)
//
// Merge never retains src. Descriptors with parameters (Dim, Buckets, K, ...)
// require both operands to come from the same descriptor; a mismatch is a
// programmer error and panics.
//
// Exactness: Count, Sum, MinMax, Histogram and Bloom merges are
// exact monoids (integer add / min-max / max / or; saturating add is
// associative too). SumVec adds fp32 and is associative only up to rounding.
// TopK is the Misra-Gries mergeable summary (equivalent to SpaceSaving, Agarwal
// et al. 2012): commutative always, associative exactly while at most K distinct
// keys are present, otherwise within the documented error bound.
//
// Group types (Count, Sum, SumVec, Histogram) additionally implement Sub, so a
// reverted contribution can be subtracted instead of re-aggregated.
//
// Versioning: every descriptor has a codec Version and a Spec (type id, version,
// parameters) that is stored once per file; per-page payloads carry no tag so
// that header budgets stay small.
package agg

import (
	"encoding/binary"
	"errors"
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Errors returned by the codecs.
var (
	ErrShort   = errors.New("agg: short buffer")
	ErrVersion = errors.New("agg: unknown codec version")
	ErrCorrupt = errors.New("agg: corrupt payload")
)

// Type ids used in Spec.
const (
	idCount byte = 1 + iota
	idSum
	idMinMax
	idSumVec
	idHistogram
	idTopK
	idBloom
)

// Monoid is a commutative monoid over S.
type Monoid[S any] interface {
	Identity() S
	Merge(dst *S, src S)
	Clone(s S) S
}

// Codec is a fixed-width byte codec for S.
type Codec[S any] interface {
	// Put appends exactly Width() bytes.
	Put(dst []byte, s S) []byte
	// Get decodes Width() bytes and returns the state and the bytes consumed.
	Get(src []byte) (S, int, error)
	Width() int
	Version() uint8
	// Spec identifies type, version and parameters (store once per file).
	Spec() []byte
}

// Agg is a monoid with codec.
type Agg[S any] interface {
	Monoid[S]
	Codec[S]
}

// Group is an Agg that also supports subtraction (abelian group).
type Group[S any] interface {
	Agg[S]
	Sub(dst *S, src S)
}

func maxU(n int) uint64 {
	if n >= 8 {
		return math.MaxUint64
	}
	return 1<<(8*uint(n)) - 1
}

// putU appends v as n little-endian bytes, saturating at the n-byte maximum.
func putU(dst []byte, v uint64, n int) []byte {
	if m := maxU(n); v > m {
		v = m
	}
	for i := 0; i < n; i++ {
		dst = append(dst, intconv.Wrap[byte](v>>(8*uint(i))))
	}
	return dst
}

func getU(src []byte, n int) uint64 {
	var v uint64
	for i := 0; i < n; i++ {
		v |= uint64(src[i]) << (8 * uint(i))
	}
	return v
}

func spec(id, ver byte, params ...int) []byte {
	b := []byte{id, ver}
	for _, p := range params {
		b = binary.AppendUvarint(b, intconv.To[uint64](p))
	}
	return b
}

func normBytes(n, def int) int {
	if n < 1 || n > 8 {
		return def
	}
	return n
}

// mix64 is the 64-bit finalizer (the Bloom filter of the removed index/ivf used the same one).
func mix64(x uint64) uint64 {
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return x
}
