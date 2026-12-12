package chunkstore

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestFloatBits(t *testing.T) {
	t.Run("is the IEEE bit pattern, so a fingerprint is exact", func(t *testing.T) {
		assert.Equal(t, math.Float64bits(1.5), floatBits(1.5))
	})

	t.Run("two values that differ in the last bit differ", func(t *testing.T) {
		assert.NotEqual(t, floatBits(10000.0), floatBits(math.Nextafter(10000.0, 1e9)))
	})
}

func TestRoundUp(t *testing.T) {
	t.Run("leaves a multiple alone", func(t *testing.T) {
		assert.Equal(t, 64, roundUp(64, 32))
		assert.Zero(t, roundUp(0, 32))
	})

	t.Run("rounds up to the next multiple", func(t *testing.T) {
		assert.Equal(t, 32, roundUp(1, 32))
		assert.Equal(t, 64, roundUp(33, 32))
	})

	t.Run("an alignment of one changes nothing", func(t *testing.T) {
		for n := 0; n < 5; n++ {
			require.Equalf(t, n, roundUp(n, 1), "n=%d", n)
		}
	})
}

func TestMathFloat32bits(t *testing.T) {
	t.Run("round trips through mathFloat32frombits", func(t *testing.T) {
		for _, v := range []float32{0, 1, -1.5, 1e20} {
			require.Equalf(t, v, mathFloat32frombits(mathFloat32bits(v)), "value %v", v)
		}
	})
}

func TestMathFloat32frombits(t *testing.T) {
	t.Run("is the standard decoding", func(t *testing.T) {
		assert.Equal(t, math.Float32frombits(0x3f800000), mathFloat32frombits(0x3f800000))
	})
}
