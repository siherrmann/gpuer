package math

import (
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/membytes"
)

const (
	Q_4_0_BLOCK_BYTES = 18  // fp16 scale + 16 nibble bytes per 32 weights
	Q_8_0_BLOCK_BYTES = 34  // fp16 scale + 32 int8 weights
	QUANT_BLOCK       = 32  // weights per block of the non-K formats
	Q_6_K_BLOCK_BYTES = 210 // bytes per 256-weight q6_K super-block
	Q_4_K_BLOCK_BYTES = 144 // bytes per 256-weight q4_K super-block
)

// Vector kernels with a portable fallback. Each dispatcher takes the AVX2
// assembly path when the CPU supports it and pure Go otherwise; the two are
// checked against each other in simd_test.go.

// dotF32 is the dot product of a and b over their shared length, using the AVX2 path when available. Both paths accumulate
// in float64 (the product of two float32 values is exact there) and round once at the end: the partial sums of an
// interleaved float32 accumulation grow large and cancel on inputs such as a DFT basis against a tone, which cost the
// weak bins of a log-mel spectrum 15x the error of a plain sequential sum.
func dotF32(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	if hasAVX2 && n >= 8 {
		n8 := n &^ 7
		s := dotF32AVX2(&a[0], &b[0], n8)
		for i := n8; i < n; i++ {
			s += float64(a[i]) * float64(b[i])
		}
		return float32(s)
	}
	return dotF32Go(a[:n], b[:n])
}

// dotF32Go is the portable dotF32: four float64 partial sums over the length of a (b must be at least as long).
func dotF32Go(a, b []float32) float32 {
	var s0, s1, s2, s3 float64
	n := len(a)
	b = b[:n]
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += float64(a[i]) * float64(b[i])
		s1 += float64(a[i+1]) * float64(b[i+1])
		s2 += float64(a[i+2]) * float64(b[i+2])
		s3 += float64(a[i+3]) * float64(b[i+3])
	}
	for ; i < n; i++ {
		s0 += float64(a[i]) * float64(b[i])
	}
	return float32((s0 + s1) + (s2 + s3))
}

// sumF32 is the sum of x, accumulated in float64 like dotF32.
func sumF32(x []float32) float32 {
	var s float64
	for _, v := range x {
		s += float64(v)
	}
	return float32(s)
}

// expShiftSumF32 sets dst[i] = fastExp(src[i]*scale - shift) over src (dst may be src) and returns the sum of those
// values, accumulated in float64 like dotF32: the normaliser of a softmax.
func expShiftSumF32(dst, src []float32, scale, shift float32) float32 {
	var s float64
	for i, v := range src {
		e := fastExp(v*scale - shift)
		dst[i] = e
		s += float64(e)
	}
	return float32(s)
}

// meanVarF32 is the mean and the (biased) variance of x, both accumulated in
// float64 over two passes: the variance sums squared deviations from the mean
// rather than subtracting the squared mean, which cancels for rows far from 0.
func meanVarF32(x []float32) (mean, variance float32) {
	if len(x) == 0 {
		return 0, 0
	}
	var s float64
	for _, v := range x {
		s += float64(v)
	}
	m := s / float64(len(x))
	var q float64
	for _, v := range x {
		d := float64(v) - m
		q += d * d
	}
	return float32(m), float32(q / float64(len(x)))
}

// axpyF32To64 sets y += alpha*x elementwise over the length of x (y must be at least as long), widening to float64:
// the accumulation step of a dot product summed in float64 (see dotF32) one input value at a time.
func axpyF32To64(alpha float32, x []float32, y []float64) {
	a := float64(alpha)
	y = y[:len(x)]
	i := 0
	if hasAVX2 && len(x) >= 4 {
		i = len(x) &^ 3
		axpyF32To64AVX2(alpha, &x[0], &y[0], i)
	}
	for ; i < len(x); i++ {
		y[i] += a * float64(x[i])
	}
}

// axpyF32 sets y += alpha*x elementwise (over the shared length of x and
// y), using the AVX2 path when available.
func axpyF32(alpha float32, x, y []float32) {
	n := len(x)
	if len(y) < n {
		n = len(y)
	}
	if hasAVX2 && n >= 8 {
		n8 := n &^ 7
		axpyF32AVX2(alpha, &x[0], &y[0], n8)
		for i := n8; i < n; i++ {
			y[i] += alpha * x[i]
		}
		return
	}
	for i := 0; i < n; i++ {
		y[i] += alpha * x[i]
	}
}

// float32Bytes reinterprets s as its underlying bytes.
func float32Bytes(s []float32) []byte {
	if len(s) == 0 {
		return nil
	}
	return membytes.Of(s)
}

// ptrAt returns a pointer to b[off].
func ptrAt(b []byte, off int) unsafe.Pointer {
	return unsafe.Pointer(&b[off]) // #nosec G103 -- the address of host memory for a call that takes one
}

// unsafeBytesI32 reinterprets s as its underlying bytes.
func unsafeBytesI32(s []int32) []byte {
	if len(s) == 0 {
		return nil
	}
	return membytes.Of(s)
}

// q4KScaleMin unpacks the 6-bit scale and min for K-quant sub-block j from
// the packed 12-byte scales array s (GGUF block_q4_k/q5_k layout).
func q4KScaleMin(s []byte, j int) (sc, m uint8) {
	if j < 4 {
		return s[j] & 63, s[j+4] & 63
	}
	return (s[j+4] & 0x0F) | ((s[j-4] >> 6) << 4), (s[j+4] >> 4) | ((s[j] >> 6) << 4)
}

// dequantRowFast is dequantRow, taking the AVX2 dequantizer for a
// block-aligned k when available and falling back to dequantRow otherwise.
func dequantRowFast(qt backend.QuantType, row []byte, out []float32, k int) {
	if hasAVX2 && k > 0 {
		switch qt {
		case backend.QUANT_Q_4_0:
			if k%32 == 0 {
				dequantQ4_0AVX2(&row[0], &out[0], k/32)
				return
			}
		case backend.QUANT_Q_4_1:
			if k%32 == 0 {
				dequantQ4_1AVX2(&row[0], &out[0], k/32)
				return
			}
		case backend.QUANT_Q_8_0:
			if k%32 == 0 {
				dequantQ8_0AVX2(&row[0], &out[0], k/32)
				return
			}
		case backend.QUANT_PQ_2_0:
			if k%128 == 0 {
				dequantPQ2_0AVX2(&row[0], &out[0], k/128)
				return
			}
		case backend.QUANT_Q_4_K:
			if k%256 == 0 {
				dequantQ4_KAVX2(&row[0], &out[0], k/256)
				return
			}
		case backend.QUANT_Q_5_K:
			if k%256 == 0 {
				dequantQ5_KAVX2(&row[0], &out[0], k/256)
				return
			}
		case backend.QUANT_Q_6_K:
			if k%256 == 0 {
				dequantQ6_KAVX2(&row[0], &out[0], k/256)
				return
			}
		}
	}
	dequantRow(qt, row, out, k)
}

// dotF32x2x4 dots two weight rows w0, w1 against the first rows (<= 4) of a
// (stride lda), writing w0's results to out[0:rows] and w1's to out[4:4+rows],
// using the AVX2 path when available. Both paths accumulate in float64 like
// dotF32. Each result is summed in the same order whatever rows is (the AVX2
// path always computes four rows, a holds four), so one activation row gets the
// same bits alone as in a batch.
func dotF32x2x4(w0, w1, a []float32, lda, rows int, out *[8]float32) {
	n := len(w0)
	if hasAVX2 && n >= 4 {
		n4 := n &^ 3
		var acc [8]float64
		dotF32x2x4AVX2(&w0[0], &w1[0], &a[0], lda, n4, &acc)
		for i := n4; i < n; i++ {
			for r := 0; r < 4; r++ {
				v := float64(a[r*lda+i])
				acc[r] += float64(w0[i]) * v
				acc[4+r] += float64(w1[i]) * v
			}
		}
		for i, v := range acc {
			out[i] = float32(v)
		}
		return
	}
	for r := 0; r < rows; r++ {
		out[r] = dotF32Go(w0, a[r*lda:r*lda+n])
		out[4+r] = dotF32Go(w1, a[r*lda:r*lda+n])
	}
}
