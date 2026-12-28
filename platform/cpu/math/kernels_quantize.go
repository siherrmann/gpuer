package math

import (
	le "encoding/binary"
	stdmath "math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Load-time quantiser kernels (the CPU side of platform/rocm/shaders/quantization.hip quantize_q8_0_kernel).

const q8_0BlockBytes = 34

// quantizeQ8_0 quantises numBlocks blocks of 32 values of type srcType (FP32, FP16 or BF16) taken from src into block_q8_0 bytes in dst:
// fp16 scale d = amax/127, int8 q = round(x/d) (half away from zero), exactly ggml's quantize_row_q8_0_ref and the GPU kernel.
func quantizeQ8_0(src []byte, srcType backend.QuantType, numBlocks int, dst []byte) {
	parallelFor(numBlocks, 1<<10, func(lo, hi int) {
		var v [32]float32
		for b := lo; b < hi; b++ {
			var amax float32
			for j := 0; j < 32; j++ {
				i := b*32 + j
				var x float32
				switch srcType {
				case backend.QUANT_BF_16:
					x = stdmath.Float32frombits(uint32(le.LittleEndian.Uint16(src[2*i:])) << 16)
				case backend.QUANT_FP_16:
					x = fp16ToFloat32(le.LittleEndian.Uint16(src[2*i:]))
				default:
					x = stdmath.Float32frombits(le.LittleEndian.Uint32(src[4*i:]))
				}
				v[j] = x
				if a := float32(stdmath.Abs(float64(x))); a > amax {
					amax = a
				}
			}
			d := amax / 127
			var id float32
			if d != 0 {
				id = 1 / d
			}
			out := dst[b*q8_0BlockBytes:]
			le.LittleEndian.PutUint16(out, float32ToFP16(d))
			for j := 0; j < 32; j++ {
				out[2+j] = intconv.Wrap[byte](int8(stdmath.Round(float64(v[j] * id))))
			}
		}
	})
}

func init() {
	// quantize_q8_0_kernel(in, out, numBlocks, srcType): see the HIP kernel for the contract.
	regKernel(backend.KERNEL_QUANTIZE_Q8_0, func(a *kargs) error {
		in, out := a.bytes(0), a.bytes(1)
		numBlocks, srcType := a.n(2), a.n(3)
		if a.err != nil {
			return a.err
		}
		quantizeQ8_0(in, backend.QuantType(srcType), numBlocks, out)
		return nil
	})
}
