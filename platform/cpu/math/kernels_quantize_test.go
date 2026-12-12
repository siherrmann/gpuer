package math

import (
	le "encoding/binary"
	stdmath "math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestQuantizeQ8_0(t *testing.T) {
	// two blocks: a ramp with a known amax, and an all-zero block
	vals := make([]float32, 64)
	for i := 0; i < 32; i++ {
		vals[i] = float32(i-16) * 0.25 // amax 4.0 (i=0) -> d = 4/127
	}
	t.Run("f32 source: scale, rounding and zero block", func(t *testing.T) {
		src := make([]byte, 64*4)
		for i, v := range vals {
			le.LittleEndian.PutUint32(src[4*i:], stdmath.Float32bits(v))
		}
		dst := make([]byte, 2*q8_0BlockBytes)
		quantizeQ8_0(src, backend.QUANT_FP_32, 2, dst)

		d := float32(4.0) / 127
		assert.Equal(t, float32ToFP16(d), le.LittleEndian.Uint16(dst))
		id := 1 / d
		for j := 0; j < 32; j++ {
			assert.Equal(t, int8(stdmath.Round(float64(vals[j]*id))), int8(dst[2+j]), "q[%d]", j)
		}
		for j := 0; j < q8_0BlockBytes; j++ {
			assert.Zero(t, dst[q8_0BlockBytes+j], "zero block byte %d", j)
		}
		assert.Equal(t, int8(-127), int8(dst[2]), "the amax value maps to +-127")
	})
	t.Run("dequantised error is at most half a step plus the fp16 rounding of the scale, for f32 f16 and bf16 sources", func(t *testing.T) {
		rows := make([]float32, 256)
		for i := range rows {
			rows[i] = float32(stdmath.Sin(float64(i)*0.37)) * float32(1+i%7)
		}
		for _, st := range []backend.QuantType{backend.QUANT_FP_32, backend.QUANT_FP_16, backend.QUANT_BF_16} {
			src := make([]byte, len(rows)*4)
			ref := make([]float32, len(rows))
			switch st {
			case backend.QUANT_FP_32:
				for i, v := range rows {
					le.LittleEndian.PutUint32(src[4*i:], stdmath.Float32bits(v))
					ref[i] = v
				}
				src = src[:len(rows)*4]
			case backend.QUANT_FP_16:
				for i, v := range rows {
					le.LittleEndian.PutUint16(src[2*i:], float32ToFP16(v))
					ref[i] = fp16ToFloat32(float32ToFP16(v))
				}
				src = src[:len(rows)*2]
			case backend.QUANT_BF_16:
				for i, v := range rows {
					u := uint16(stdmath.Float32bits(v) >> 16)
					le.LittleEndian.PutUint16(src[2*i:], u)
					ref[i] = stdmath.Float32frombits(uint32(u) << 16)
				}
				src = src[:len(rows)*2]
			}
			nb := len(rows) / 32
			dst := make([]byte, nb*q8_0BlockBytes)
			quantizeQ8_0(src, st, nb, dst)
			back := make([]float32, len(rows))
			dequantRow(backend.QUANT_Q_8_0, dst, back, len(rows))
			for b := 0; b < nb; b++ {
				d := blockScaleHalf(dst[b*q8_0BlockBytes:], 0)
				for j := 0; j < 32; j++ {
					require.LessOrEqual(t, stdmath.Abs(float64(back[b*32+j]-ref[b*32+j])), float64(d)*(0.5+127.0/2048)+1e-6, "type %v block %d elem %d", st, b, j)
				}
			}
		}
	})
	t.Run("kernel is registered and callable by name", func(t *testing.T) {
		e := &MathEngine{}
		assert.True(t, e.HasKernel("quantize_q8_0_kernel"))
	})
}
