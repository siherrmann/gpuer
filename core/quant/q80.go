// Package quant holds the host side of the quantised block formats the kernels
// read: today the q8_0 block (a float32 scale and 32 int8 weights in 36 bytes),
// used by the KV chunk store and by the tests that check a kernel against its
// Go reference. The device kernels dequantise the same layout themselves.
package quant

import (
	"encoding/binary"
	"math"

	"github.com/siherrmann/gpuer/core/intconv"
)

// DecodeQ8_0 expands blocks of 36 bytes (float32 scale + 32 int8) into dst.
// len(dst) must be a whole number of 32-element blocks and src must hold 36
// bytes for each of them; a caller reading a file checks both lengths first.
func DecodeQ8_0(dst []float32, src []byte) {
	for b := 0; b*32 < len(dst); b++ {
		blk := src[b*36 : b*36+36]
		sc := math.Float32frombits(binary.LittleEndian.Uint32(blk[0:]))
		for i := 0; i < 32; i++ {
			dst[b*32+i] = float32(intconv.Wrap[int8](blk[4+i])) * sc
		}
	}
}

// EncodeQ8_0 is the inverse of DecodeQ8_0 with the kernel rounding (scale =
// amax/127, round half away from zero). len(src) must be a whole number of
// 32-element blocks and dst must hold 36 bytes for each of them.
func EncodeQ8_0(dst []byte, src []float32) {
	for b := 0; b*32 < len(src); b++ {
		blk := dst[b*36 : b*36+36]
		var amax float32
		for i := 0; i < 32; i++ {
			if a := float32(math.Abs(float64(src[b*32+i]))); a > amax {
				amax = a
			}
		}
		sc := amax / 127
		var inv float32
		if sc > 0 {
			inv = 1 / sc
		}
		binary.LittleEndian.PutUint32(blk[0:], math.Float32bits(sc))
		for i := 0; i < 32; i++ {
			q := math.Round(float64(src[b*32+i] * inv))
			q = math.Max(-127, math.Min(127, q))
			blk[4+i] = intconv.Wrap[byte](int8(q))
		}
	}
}
