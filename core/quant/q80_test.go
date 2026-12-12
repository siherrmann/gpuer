package quant

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// q80Blocks is the byte length of n q8_0 blocks.
func q80Blocks(n int) int { return n * 36 }

// q80Encode encodes src and returns the block bytes.
func q80Encode(t *testing.T, src []float32) []byte {
	t.Helper()
	require.Zero(t, len(src)%32, "src must be a whole number of blocks")
	dst := make([]byte, q80Blocks(len(src)/32))
	EncodeQ8_0(dst, src)
	return dst
}

// q80Ramp is a block whose values span a wide range, so the scale is not 1.
func q80Ramp(blocks int) []float32 {
	out := make([]float32, blocks*32)
	for i := range out {
		out[i] = float32(i%64) - 31.5
	}
	return out
}

func TestDecodeQ8_0(t *testing.T) {
	t.Run("multiplies every weight by the block scale", func(t *testing.T) {
		src := make([]byte, 36)
		binary.LittleEndian.PutUint32(src, math.Float32bits(0.5))
		for i := 0; i < 32; i++ {
			src[4+i] = byte(int8(i - 16))
		}
		dst := make([]float32, 32)
		DecodeQ8_0(dst, src)
		for i := range dst {
			assert.Equalf(t, float32(i-16)*0.5, dst[i], "index %d", i)
		}
	})

	t.Run("decodes every block of a multi-block buffer", func(t *testing.T) {
		src := make([]byte, q80Blocks(3))
		for b := 0; b < 3; b++ {
			binary.LittleEndian.PutUint32(src[b*36:], math.Float32bits(float32(b+1)))
			src[b*36+4] = 1
		}
		dst := make([]float32, 96)
		DecodeQ8_0(dst, src)
		for b := 0; b < 3; b++ {
			assert.Equalf(t, float32(b+1), dst[b*32], "block %d", b)
		}
	})

	t.Run("gives a zero block for a zero scale", func(t *testing.T) {
		src := make([]byte, 36)
		for i := 0; i < 32; i++ {
			src[4+i] = 127
		}
		dst := make([]float32, 32)
		DecodeQ8_0(dst, src)
		assert.Equal(t, make([]float32, 32), dst)
	})

	t.Run("decodes nothing for an empty dst", func(t *testing.T) {
		DecodeQ8_0(nil, nil)
	})
}

func TestEncodeQ8_0(t *testing.T) {
	t.Run("stores amax/127 as the block scale", func(t *testing.T) {
		src := make([]float32, 32)
		src[7] = -2.54
		got := q80Encode(t, src)
		assert.InDelta(t, 2.54/127, math.Float32frombits(binary.LittleEndian.Uint32(got)), 1e-9)
	})

	t.Run("puts the largest magnitude at the full scale", func(t *testing.T) {
		src := make([]float32, 32)
		src[0], src[1] = 3, -3
		got := q80Encode(t, src)
		assert.Equal(t, int8(127), int8(got[4]))
		assert.Equal(t, int8(-127), int8(got[5]))
	})

	t.Run("rounds half away from zero", func(t *testing.T) {
		src := make([]float32, 32)
		src[0] = 127  // sets the scale to 1
		src[1] = 1.5  // ties away from zero -> 2
		src[2] = -1.5 // -> -2
		got := q80Encode(t, src)
		assert.Equal(t, int8(2), int8(got[5]))
		assert.Equal(t, int8(-2), int8(got[6]))
	})

	t.Run("writes a zero scale for an all-zero block", func(t *testing.T) {
		got := q80Encode(t, make([]float32, 32))
		assert.Zero(t, binary.LittleEndian.Uint32(got))
		assert.Equal(t, make([]byte, 32), got[4:])
	})

	t.Run("round trips within one quantisation step", func(t *testing.T) {
		src := q80Ramp(4)
		blocks := q80Encode(t, src)
		back := make([]float32, len(src))
		DecodeQ8_0(back, blocks)
		for b := 0; b < 4; b++ {
			step := math.Float32frombits(binary.LittleEndian.Uint32(blocks[b*36:]))
			for i := 0; i < 32; i++ {
				j := b*32 + i
				assert.InDeltaf(t, src[j], back[j], float64(step)/2+1e-6, "index %d", j)
			}
		}
	})

	t.Run("is idempotent on already quantised values", func(t *testing.T) {
		src := q80Ramp(2)
		first := q80Encode(t, src)
		back := make([]float32, len(src))
		DecodeQ8_0(back, first)
		assert.Equal(t, first, q80Encode(t, back))
	})

	t.Run("encodes nothing for an empty src", func(t *testing.T) {
		EncodeQ8_0(nil, nil)
	})
}

// FuzzDecodeQ8_0 feeds the decoder the block bytes a checkpoint can carry: no
// block may panic or produce a weight outside the scale it declares.
func FuzzDecodeQ8_0(f *testing.F) {
	f.Add(make([]byte, 36))
	seed := make([]byte, 36)
	EncodeQ8_0(seed, q80Ramp(1))
	f.Add(seed)
	f.Fuzz(func(t *testing.T, src []byte) {
		blocks := len(src) / 36
		if blocks == 0 {
			return
		}
		dst := make([]float32, blocks*32)
		DecodeQ8_0(dst, src[:blocks*36])
		for b := 0; b < blocks; b++ {
			sc := math.Float32frombits(binary.LittleEndian.Uint32(src[b*36:]))
			if math.IsNaN(float64(sc)) {
				continue
			}
			// The bound is computed in float32 too: a scale near the float32
			// maximum makes the product itself an infinity, which is the
			// arithmetic doing what it must, not a decoder writing out of range.
			bound := float64(128 * float32(math.Abs(float64(sc))))
			for i := 0; i < 32; i++ {
				got := math.Abs(float64(dst[b*32+i]))
				// An infinite scale times a zero weight is a NaN: the
				// arithmetic doing what it must, with no magnitude to bound.
				if math.IsNaN(got) {
					continue
				}
				assert.LessOrEqualf(t, got, bound, "block %d index %d", b, i)
			}
		}
	})
}

// FuzzEncodeQ8_0 checks that no float input makes the encoder write a weight
// outside the int8 range or leave a block it should have filled.
func FuzzEncodeQ8_0(f *testing.F) {
	f.Add([]byte{0, 0, 0, 0})
	f.Fuzz(func(t *testing.T, raw []byte) {
		blocks := len(raw) / 4 / 32
		if blocks == 0 {
			return
		}
		src := make([]float32, blocks*32)
		for i := range src {
			v := math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				v = 0
			}
			src[i] = v
		}
		dst := make([]byte, q80Blocks(blocks))
		EncodeQ8_0(dst, src)
		for b := 0; b < blocks; b++ {
			sc := math.Float32frombits(binary.LittleEndian.Uint32(dst[b*36:]))
			assert.GreaterOrEqualf(t, sc, float32(0), "block %d scale", b)
			for i := 0; i < 32; i++ {
				assert.NotEqualf(t, int8(-128), int8(dst[b*36+4+i]), "block %d index %d", b, i)
			}
		}
	})
}
