package fp16

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// roundTripValues are values with a known exact or near-exact half representation.
var roundTripValues = []float32{0, 1, -1, 0.5, 65504, 6.1e-5, 5.96e-8, 3.14159, -1234.5, 1e-9}

// nearestHalf is the float64 oracle of FromFloat32: the nearer of the two
// neighbouring half values, ties to even.
func nearestHalf(t *testing.T, f float32) uint16 {
	t.Helper()
	h := FromFloat32(f)
	lo, hi := h, h
	switch {
	case ToFloat32(h) > f && h > 0:
		lo = h - 1
	case ToFloat32(h) < f && h < 0x7bff:
		hi = h + 1
	}
	if lo == hi {
		return h
	}
	dl := math.Abs(float64(f) - float64(ToFloat32(lo)))
	dh := math.Abs(float64(ToFloat32(hi)) - float64(f))
	if dh < dl || (dh == dl && hi&1 == 0) {
		return hi
	}
	return lo
}

func TestFromFloat32(t *testing.T) {
	t.Run("rounds to nearest, ties to even", func(t *testing.T) {
		for bits := uint32(0x33000000); bits < 0x477fe000; bits += 4099 { // ~2^-25 .. 65504
			f := math.Float32frombits(bits)
			assert.Equalf(t, nearestHalf(t, f), FromFloat32(f), "%v", f)
		}
	})

	t.Run("saturates to infinity above the half range", func(t *testing.T) {
		assert.Equal(t, uint16(0x7c00), FromFloat32(1e9))
		assert.Equal(t, uint16(0xfc00), FromFloat32(-1e9))
	})

	t.Run("keeps NaN a NaN", func(t *testing.T) {
		assert.Equal(t, uint16(0x7e00), FromFloat32(float32(math.NaN())))
	})

	t.Run("keeps infinity an infinity", func(t *testing.T) {
		assert.Equal(t, uint16(0x7c00), FromFloat32(float32(math.Inf(1))))
		assert.Equal(t, uint16(0xfc00), FromFloat32(float32(math.Inf(-1))))
	})

	t.Run("flushes values below the smallest subnormal to a signed zero", func(t *testing.T) {
		assert.Equal(t, uint16(0x0000), FromFloat32(1e-9))
		assert.Equal(t, uint16(0x8000), FromFloat32(-1e-9))
	})

	t.Run("gives every half value back bit for bit", func(t *testing.T) {
		for h := 0; h < 1<<16; h++ {
			f := ToFloat32(uint16(h))
			if math.IsNaN(float64(f)) {
				continue
			}
			require.Equalf(t, uint16(h), FromFloat32(f), "half %04x -> %v", h, f)
		}
	})
}

func TestToFloat32(t *testing.T) {
	t.Run("converts the named values exactly", func(t *testing.T) {
		cases := map[uint16]float32{
			0x0000: 0,
			0x3c00: 1,
			0xbc00: -1,
			0x3800: 0.5,
			0x7bff: 65504,
			0x0400: 6.103515625e-05, // smallest normal
			0x0001: 5.9604644775390625e-08,
		}
		for h, want := range cases {
			assert.Equalf(t, want, ToFloat32(h), "half %04x", h)
		}
	})

	t.Run("normalises subnormals", func(t *testing.T) {
		for h := uint16(1); h < 0x0400; h++ {
			assert.Equalf(t, float32(h)*5.9604644775390625e-08, ToFloat32(h), "half %04x", h)
		}
	})

	t.Run("keeps the sign of zero", func(t *testing.T) {
		assert.Equal(t, uint32(0x80000000), math.Float32bits(ToFloat32(0x8000)))
	})

	t.Run("maps the exponent-all-ones values to infinity and NaN", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(ToFloat32(0x7c00)), 1))
		assert.True(t, math.IsInf(float64(ToFloat32(0xfc00)), -1))
		assert.True(t, math.IsNaN(float64(ToFloat32(0x7e00))))
	})
}

func TestRound(t *testing.T) {
	t.Run("is ToFloat32 of FromFloat32", func(t *testing.T) {
		for _, v := range roundTripValues {
			assert.Equalf(t, ToFloat32(FromFloat32(v)), Round(v), "%v", v)
		}
	})

	t.Run("stays within half precision of its input", func(t *testing.T) {
		for _, v := range roundTripValues {
			assert.InDeltaf(t, float64(v), float64(Round(v)), math.Abs(float64(v))*1e-3+6e-8, "%v", v)
		}
	})

	t.Run("is idempotent", func(t *testing.T) {
		for _, v := range roundTripValues {
			assert.Equalf(t, Round(v), Round(Round(v)), "%v", v)
		}
	})
}

func TestFromFloat32s(t *testing.T) {
	src := []float32{0, 1.5, -2.25, 100, 1e-3}

	t.Run("converts every element", func(t *testing.T) {
		dst := make([]uint16, len(src))
		FromFloat32s(dst, src)
		for i, v := range src {
			assert.Equalf(t, FromFloat32(v), dst[i], "index %d", i)
		}
	})

	t.Run("leaves the tail of a longer dst untouched", func(t *testing.T) {
		dst := []uint16{0, 0, 0, 0, 0, 0xffff}
		FromFloat32s(dst, src)
		assert.Equal(t, uint16(0xffff), dst[len(src)])
	})

	t.Run("does nothing for an empty src", func(t *testing.T) {
		dst := []uint16{0xffff}
		FromFloat32s(dst, nil)
		assert.Equal(t, []uint16{0xffff}, dst)
	})
}

func TestToFloat32s(t *testing.T) {
	src := []uint16{0x0000, 0x3e00, 0xc100, 0x5640, 0x1041}

	t.Run("converts every element", func(t *testing.T) {
		dst := make([]float32, len(src))
		ToFloat32s(dst, src)
		for i, v := range src {
			assert.Equalf(t, ToFloat32(v), dst[i], "index %d", i)
		}
	})

	t.Run("round trips a slice through FromFloat32s", func(t *testing.T) {
		in := []float32{0, 1.5, -2.25, 100, 1e-3}
		half := make([]uint16, len(in))
		FromFloat32s(half, in)
		back := make([]float32, len(in))
		ToFloat32s(back, half)
		for i, v := range in {
			assert.Equalf(t, Round(v), back[i], "index %d", i)
		}
	})

	t.Run("leaves the tail of a longer dst untouched", func(t *testing.T) {
		dst := make([]float32, len(src)+1)
		dst[len(src)] = 7
		ToFloat32s(dst, src)
		assert.Equal(t, float32(7), dst[len(src)])
	})
}

// FuzzFromFloat32 feeds the half conversion the bit patterns a checkpoint can
// carry: no input may panic, and every finite result must round trip.
func FuzzFromFloat32(f *testing.F) {
	for _, v := range roundTripValues {
		f.Add(math.Float32bits(v))
	}
	f.Add(uint32(0x7f800000))
	f.Add(uint32(0xffc00000))
	f.Fuzz(func(t *testing.T, bits uint32) {
		in := math.Float32frombits(bits)
		h := FromFloat32(in)
		back := ToFloat32(h)
		if math.IsNaN(float64(in)) {
			assert.True(t, math.IsNaN(float64(back)))
			return
		}
		assert.Equal(t, h, FromFloat32(back), "the half value must be a fixed point")
	})
}

// FuzzToFloat32 checks that no half bit pattern panics and that converting
// back reproduces the same pattern whenever the value is not a NaN.
func FuzzToFloat32(f *testing.F) {
	for _, h := range []uint16{0x0000, 0x8000, 0x0001, 0x0400, 0x3c00, 0x7bff, 0x7c00, 0x7e00} {
		f.Add(h)
	}
	f.Fuzz(func(t *testing.T, h uint16) {
		v := ToFloat32(h)
		if math.IsNaN(float64(v)) {
			return
		}
		assert.Equal(t, h, FromFloat32(v))
	})
}
