//go:build !amd64 || purego

package math

// No vector kernels on this build: every dispatcher in simd.go takes its
// pure-Go path because hasAVX2 is false. The stubs below only satisfy the
// compiler.

const hasAVX2 = false

func dotF32AVX2(a, b *float32, n int) float64         { panic("unreachable") }
func axpyF32AVX2(alpha float32, x, y *float32, n int) { panic("unreachable") }

func smtWidth() int { return 1 }

func dequantQ8_0AVX2(w *byte, out *float32, nb int)                  { panic("unreachable") }
func dequantQ4_0AVX2(w *byte, out *float32, nb int)                  { panic("unreachable") }
func dequantQ4_1AVX2(w *byte, out *float32, nb int)                  { panic("unreachable") }
func dequantPQ2_0AVX2(w *byte, out *float32, nb int)                 { panic("unreachable") }
func dequantQ4_KAVX2(w *byte, out *float32, nsb int)                 { panic("unreachable") }
func dequantQ5_KAVX2(w *byte, out *float32, nsb int)                 { panic("unreachable") }
func dequantQ6_KAVX2(w *byte, out *float32, nsb int)                 { panic("unreachable") }
func axpyF32To64AVX2(alpha float32, x *float32, y *float64, n int)   { panic("unreachable") }
func dotF32x2x4AVX2(w0, w1, a *float32, lda, n int, out *[8]float64) { panic("unreachable") }
