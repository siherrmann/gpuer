// Package fp16 converts between float32 and IEEE 754 binary16 (half
// precision). It is the one host-side implementation shared by the memory store, the
// draft index and the tools; the device kernels
// have their own hardware conversions.
package fp16

import (
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// FromFloat32 converts to IEEE binary16 with round-to-nearest-even. Values
// beyond the half range saturate to infinity; NaN stays NaN.
func FromFloat32(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23) & 0xff
	mant := b & 0x7fffff
	if exp == 0xff { // inf / nan
		if mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	e := exp - 127 + 15
	if e >= 0x1f {
		return sign | 0x7c00
	}
	if e <= 0 {
		if e < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - e)
		half := uint32(1) << (shift - 1)
		m := mant >> shift
		rem := mant & ((1 << shift) - 1)
		if rem > half || (rem == half && m&1 == 1) {
			m++
		}
		return sign | intconv.Wrap[uint16](m)
	}
	m := mant >> 13
	rem := mant & 0x1fff
	h := uint32(e)<<10 | m
	if rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++ // may carry into the exponent, which is the correct rounding
	}
	return sign | intconv.Wrap[uint16](h)
}

// ToFloat32 converts from IEEE binary16.
func ToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// subnormal: normalise
		e := uint32(127 - 15 + 1)
		for mant&0x400 == 0 {
			mant <<= 1
			e--
		}
		mant &= 0x3ff
		return math.Float32frombits(sign | e<<23 | mant<<13)
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | mant<<13)
}

// Round returns f rounded to the nearest half-precision value (ties to even).
func Round(f float32) float32 { return ToFloat32(FromFloat32(f)) }

// FromFloat32s converts src into dst (len(dst) >= len(src)).
func FromFloat32s(dst []uint16, src []float32) {
	for i, v := range src {
		dst[i] = FromFloat32(v)
	}
}

// ToFloat32s converts src into dst (len(dst) >= len(src)).
func ToFloat32s(dst []float32, src []uint16) {
	for i, v := range src {
		dst[i] = ToFloat32(v)
	}
}
