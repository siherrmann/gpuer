package agg

import (
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Count is a counter. Bytes (1..8, default 8) is the encoded width; larger
// values saturate in the codec (the in-memory state is a wrapping uint64, so
// Sub is an exact group inverse). State type: uint64.
type Count struct{ Bytes int }

func (c Count) n() int                        { return normBytes(c.Bytes, 8) }
func (c Count) Identity() uint64              { return 0 }
func (c Count) Merge(dst *uint64, src uint64) { *dst += src }
func (c Count) Sub(dst *uint64, src uint64)   { *dst -= src }
func (c Count) Clone(s uint64) uint64         { return s }
func (c Count) Width() int                    { return c.n() }
func (c Count) Version() uint8                { return 1 }
func (c Count) Spec() []byte                  { return spec(idCount, 1, c.n()) }
func (c Count) Put(dst []byte, s uint64) []byte {
	return putU(dst, s, c.n())
}
func (c Count) Get(src []byte) (uint64, int, error) {
	if len(src) < c.n() {
		return 0, 0, ErrShort
	}
	return getU(src, c.n()), c.n(), nil
}

// Sum is an exact signed 64-bit sum (wrapping), 8 encoded bytes. State: int64.
type Sum struct{}

func (Sum) Identity() int64             { return 0 }
func (Sum) Merge(dst *int64, src int64) { *dst += src }
func (Sum) Sub(dst *int64, src int64)   { *dst -= src }
func (Sum) Clone(s int64) int64         { return s }
func (Sum) Width() int                  { return 8 }
func (Sum) Version() uint8              { return 1 }
func (Sum) Spec() []byte                { return spec(idSum, 1) }
func (Sum) Put(dst []byte, s int64) []byte {
	return putU(dst, intconv.Wrap[uint64](s), 8)
}
func (Sum) Get(src []byte) (int64, int, error) {
	if len(src) < 8 {
		return 0, 0, ErrShort
	}
	return intconv.Wrap[int64](getU(src, 8)), 8, nil
}

// Range is the state of MinMax. The identity has Min > Max (empty).
type Range struct{ Min, Max int64 }

// Empty reports whether nothing was observed.
func (r Range) Empty() bool { return r.Min > r.Max }

// MinMax tracks the minimum and maximum of int64 observations (16 bytes).
type MinMax struct{}

func (MinMax) Identity() Range     { return Range{Min: math.MaxInt64, Max: math.MinInt64} }
func (MinMax) Clone(s Range) Range { return s }
func (MinMax) Merge(dst *Range, src Range) {
	if src.Min < dst.Min {
		dst.Min = src.Min
	}
	if src.Max > dst.Max {
		dst.Max = src.Max
	}
}

// Observe folds one value into r.
func (MinMax) Observe(r *Range, x int64) { MinMax{}.Merge(r, Range{x, x}) }
func (MinMax) Width() int                { return 16 }
func (MinMax) Version() uint8            { return 1 }
func (MinMax) Spec() []byte              { return spec(idMinMax, 1) }
func (MinMax) Put(dst []byte, s Range) []byte {
	dst = putU(dst, intconv.Wrap[uint64](s.Min), 8)
	return putU(dst, intconv.Wrap[uint64](s.Max), 8)
}
func (MinMax) Get(src []byte) (Range, int, error) {
	if len(src) < 16 {
		return Range{}, 0, ErrShort
	}
	return Range{intconv.Wrap[int64](getU(src, 8)), intconv.Wrap[int64](getU(src[8:], 8))}, 16, nil
}
