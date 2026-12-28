package fixtures

import "github.com/siherrmann/gpuer/core/intconv"

// Q4KBytes returns the byte size of a rows x cols Q4_K weight matrix.
func Q4KBytes(rows, cols int) int64 {
	numSB := (cols + 255) / 256
	return int64(rows) * int64(numSB) * 144
}

// FillPseudoRandom writes sparse deterministic bytes into buf (bandwidth-
// representative filler, not well-formed quantised data).
func FillPseudoRandom(buf []byte) {
	x := uint32(0x9e3779b9)
	for i := 0; i < len(buf); i += 64 {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		buf[i] = intconv.Wrap[byte](x)
		if i+7 < len(buf) {
			buf[i+7] = intconv.Wrap[byte](x >> 8)
		}
	}
}

// FillPseudoRandomQ4K fills buf with Q4_K blocks whose d/dmin half-floats are
// always small finite values; a trailing partial block is filled by
// FillPseudoRandom.
func FillPseudoRandomQ4K(buf []byte) {
	const blockSize = 144
	x := uint32(0x9e3779b9)
	next := func() uint32 {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		return x
	}
	safeHalf := func(r uint32) uint16 {
		exp := uint16(12 + (r % 5))
		mant := intconv.Wrap[uint16](r>>8) & 0x03FF
		return (exp << 10) | mant
	}
	for off := 0; off+blockSize <= len(buf); off += blockSize {
		d := safeHalf(next())
		dmin := safeHalf(next())
		buf[off+0] = intconv.Wrap[byte](d)
		buf[off+1] = byte(d >> 8)
		buf[off+2] = intconv.Wrap[byte](dmin)
		buf[off+3] = byte(dmin >> 8)
		for i := off + 4; i < off+blockSize; i += 64 {
			r := next()
			buf[i] = intconv.Wrap[byte](r)
			if i+7 < off+blockSize {
				buf[i+7] = intconv.Wrap[byte](r >> 8)
			}
		}
	}
	if rem := len(buf) % blockSize; rem != 0 {
		FillPseudoRandom(buf[len(buf)-rem:])
	}
}

// FillWellFormedKBlocks fills buf with deterministic pseudo-random quantised
// blocks of blockSize bytes (18/34: Q4_0/Q8_0, 144/176: Q4_K/Q5_K, 210: Q6_K)
// whose f16 scale fields are always small finite values, so GEMV/GEMM outputs
// stay finite.
func FillWellFormedKBlocks(buf []byte, blockSize int) {
	x := uint32(0x9E3779B9)
	next := func() uint32 {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		return x
	}

	safeHalf := func(r uint32) uint16 {
		return (uint16(12+(r%5)) << 10) | (intconv.Wrap[uint16](r>>8) & 0x03FF)
	}
	putHalf := func(off int, h uint16) {
		buf[off] = intconv.Wrap[byte](h)
		buf[off+1] = byte(h >> 8)
	}
	for off := 0; off+blockSize <= len(buf); off += blockSize {
		for i := 0; i < blockSize; i++ {
			buf[off+i] = intconv.Wrap[byte](next())
		}
		switch blockSize {
		case 18, 34:
			putHalf(off+0, safeHalf(next()))
		case 144, 176:
			putHalf(off+0, safeHalf(next()))
			putHalf(off+2, safeHalf(next()))
		case 210:
			putHalf(off+208, safeHalf(next()))
		}
	}
}

// Int32Bytes serialises v as little-endian bytes.
func Int32Bytes(v []int32) []byte {
	b := make([]byte, len(v)*4)
	for i, x := range v {
		b[i*4], b[i*4+1], b[i*4+2], b[i*4+3] = intconv.Wrap[byte](x), intconv.Wrap[byte](x>>8), intconv.Wrap[byte](x>>16), intconv.Wrap[byte](x>>24)
	}
	return b
}
