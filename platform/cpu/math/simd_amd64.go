//go:build amd64 && !purego

package math

import "github.com/siherrmann/gpuer/core/intconv"

func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)
func xgetbv() (eax, edx uint32)

// hasAVX2 is true when the CPU and OS support the AVX2+FMA+F16C kernels in
// simd_amd64.s.
var hasAVX2 = detectAVX2()

func detectAVX2() bool {
	maxLeaf, _, _, _ := cpuid(0, 0)
	if maxLeaf < 7 {
		return false
	}
	_, _, ecx1, _ := cpuid(1, 0)
	const (
		fma     = 1 << 12
		osxsave = 1 << 27
		avx     = 1 << 28
		f16c    = 1 << 29
	)
	if ecx1&(fma|osxsave|avx|f16c) != fma|osxsave|avx|f16c {
		return false
	}
	if xcr0, _ := xgetbv(); xcr0&6 != 6 {
		return false
	}
	_, ebx7, _, _ := cpuid(7, 0)
	return ebx7&(1<<5) != 0
}

// dotF32AVX2 computes the dot product of the first n elements of a and b
// (n must be a multiple of 8) using AVX2+FMA, widening to float64 and
// accumulating there (see dotF32).
func dotF32AVX2(a, b *float32, n int) float64

// axpyF32To64AVX2 sets y[:n] += alpha*x[:n] in float64 (n must be a multiple
// of 4) using AVX2+FMA.
func axpyF32To64AVX2(alpha float32, x *float32, y *float64, n int)

// axpyF32AVX2 sets y[:n] += alpha*x[:n] (n must be a multiple of 8) using
// AVX2+FMA.
func axpyF32AVX2(alpha float32, x, y *float32, n int)

// smtWidth returns the number of logical threads sharing one physical core
// (SMT/hyperthreading width) on AMD and Intel CPUs, defaulting to 1 if it
// cannot be determined.
func smtWidth() int {
	maxLeaf, ebx, ecx, edx := cpuid(0, 0)
	vendor := string([]byte{intconv.Wrap[byte](ebx), intconv.Wrap[byte](ebx >> 8), intconv.Wrap[byte](ebx >> 16), byte(ebx >> 24),
		intconv.Wrap[byte](edx), intconv.Wrap[byte](edx >> 8), intconv.Wrap[byte](edx >> 16), byte(edx >> 24),
		intconv.Wrap[byte](ecx), intconv.Wrap[byte](ecx >> 8), intconv.Wrap[byte](ecx >> 16), byte(ecx >> 24)})
	switch vendor {
	case "AuthenticAMD":
		if maxExt, _, _, _ := cpuid(0x80000000, 0); maxExt >= 0x8000001E {
			if _, _, ecx1, _ := cpuid(0x80000001, 0); ecx1&(1<<22) != 0 {
				if _, b, _, _ := cpuid(0x8000001E, 0); (b>>8)&0xFF >= 1 {
					return int((b>>8)&0xFF) + 1
				}
			}
		}
	case "GenuineIntel":
		if maxLeaf >= 0xB {
			if _, b, c, _ := cpuid(0xB, 0); (c>>8)&0xFF == 1 && b&0xFFFF >= 1 {
				return int(b & 0xFFFF)
			}
		}
	}
	return 1
}

// dequantQ8_0AVX2 decodes nb block_q8_0 blocks (34 B / 32 values) to
// float32.
func dequantQ8_0AVX2(w *byte, out *float32, nb int)

// dequantQ4_0AVX2 decodes nb block_q4_0 blocks (18 B / 32 values) to
// float32.
func dequantQ4_0AVX2(w *byte, out *float32, nb int)

// dequantQ4_1AVX2 decodes nb block_q4_1 blocks (20 B / 32 values) to float32.
func dequantQ4_1AVX2(w *byte, out *float32, nb int)

// dequantPQ2_0AVX2 decodes nb Prism PQ2_0 blocks (34 B / 128 values) to
// float32.
func dequantPQ2_0AVX2(w *byte, out *float32, nb int)

// dequantQ4_KAVX2 decodes nsb block_q4_k super-blocks (144 B / 256 values)
// to float32.
func dequantQ4_KAVX2(w *byte, out *float32, nsb int)

// dequantQ5_KAVX2 decodes nsb block_q5_k super-blocks (176 B / 256 values)
// to float32.
func dequantQ5_KAVX2(w *byte, out *float32, nsb int)

// dequantQ6_KAVX2 decodes nsb block_q6_k super-blocks (210 B / 256 values)
// to float32.
func dequantQ6_KAVX2(w *byte, out *float32, nsb int)

// dotF32x2x4AVX2 dots two weight rows w0, w1 (length n, a multiple of 4)
// against 4 rows of a (stride lda) using AVX2+FMA, accumulating in float64
// (see dotF32), writing w0's results to out[0:4] and w1's to out[4:8].
func dotF32x2x4AVX2(w0, w1, a *float32, lda, n int, out *[8]float64)
