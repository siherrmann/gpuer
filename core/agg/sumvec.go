package agg

import (
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// VecSum is the state of SumVec: how many vectors were added and their
// element-wise fp32 sum. The centre (mean) is Sum/N.
type VecSum struct {
	N   uint64
	Sum []float32
}

// SumVec aggregates vectors of dimension Dim. F16 stores the sum as IEEE half
// floats in the codec (2 bytes/element; lossy but idempotent: Put(Get(Put(s)))
// == Put(s)); otherwise fp32 (exact). CountBytes (1..8, default 4) is the
// encoded width of N (saturating). Merge adds in fp32, so associativity holds
// up to rounding.
type SumVec struct {
	Dim        int
	F16        bool
	CountBytes int
}

func (v SumVec) cb() int { return normBytes(v.CountBytes, 4) }
func (v SumVec) el() int {
	if v.F16 {
		return 2
	}
	return 4
}

func (v SumVec) Identity() VecSum { return VecSum{Sum: make([]float32, v.Dim)} }
func (v SumVec) Clone(s VecSum) VecSum {
	return VecSum{N: s.N, Sum: append(make([]float32, 0, len(s.Sum)), s.Sum...)}
}
func (v SumVec) check(s VecSum) {
	if len(s.Sum) != v.Dim {
		panic("agg: SumVec dimension mismatch")
	}
}

func (v SumVec) Merge(dst *VecSum, src VecSum) {
	v.check(*dst)
	v.check(src)
	dst.N += src.N
	for i, x := range src.Sum {
		dst.Sum[i] += x
	}
}

func (v SumVec) Sub(dst *VecSum, src VecSum) {
	v.check(*dst)
	v.check(src)
	dst.N -= src.N
	for i, x := range src.Sum {
		dst.Sum[i] -= x
	}
}

// Add folds one vector into s.
func (v SumVec) Add(s *VecSum, x []float32) {
	v.check(*s)
	if len(x) != v.Dim {
		panic("agg: SumVec dimension mismatch")
	}
	s.N++
	for i, e := range x {
		s.Sum[i] += e
	}
}

// Mean appends Sum/N to dst (zeros if N == 0).
func (v SumVec) Mean(dst []float32, s VecSum) []float32 {
	for _, e := range s.Sum {
		if s.N == 0 {
			dst = append(dst, 0)
		} else {
			dst = append(dst, e/float32(s.N))
		}
	}
	return dst
}

func (v SumVec) Width() int     { return v.cb() + v.Dim*v.el() }
func (v SumVec) Version() uint8 { return 1 }
func (v SumVec) Spec() []byte {
	f := 0
	if v.F16 {
		f = 1
	}
	return spec(idSumVec, 1, v.Dim, f, v.cb())
}

func (v SumVec) Put(dst []byte, s VecSum) []byte {
	v.check(s)
	dst = putU(dst, s.N, v.cb())
	for _, e := range s.Sum {
		if v.F16 {
			dst = putU(dst, uint64(f32toh(e)), 2)
		} else {
			dst = putU(dst, uint64(math.Float32bits(e)), 4)
		}
	}
	return dst
}

func (v SumVec) Get(src []byte) (VecSum, int, error) {
	w := v.Width()
	if len(src) < w {
		return VecSum{}, 0, ErrShort
	}
	s := VecSum{N: getU(src, v.cb()), Sum: make([]float32, v.Dim)}
	p := v.cb()
	for i := range s.Sum {
		if v.F16 {
			s.Sum[i] = htof32(intconv.Wrap[uint16](getU(src[p:], 2)))
		} else {
			s.Sum[i] = math.Float32frombits(intconv.Wrap[uint32](getU(src[p:], 4)))
		}
		p += v.el()
	}
	return s, w, nil
}

// f32toh converts to IEEE binary16, round to nearest even.
func f32toh(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23) & 0xff
	mant := b & 0x7fffff
	if exp == 0xff {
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
		half := mant >> shift
		rem := mant & (1<<shift - 1)
		mid := uint32(1) << (shift - 1)
		if rem > mid || (rem == mid && half&1 == 1) {
			half++
		}
		return sign | intconv.Wrap[uint16](half)
	}
	half := uint32(e)<<10 | mant>>13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && half&1 == 1) {
		half++
	}
	return sign | intconv.Wrap[uint16](half)
}

func htof32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		v := float32(mant) * (1.0 / 16777216)
		if sign != 0 {
			v = -v
		}
		return v
	case 0x1f:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}
