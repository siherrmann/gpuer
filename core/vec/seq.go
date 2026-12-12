package vec

import "math"

// DotSeq is the inner product summed strictly left to right in float32 (no unrolling). Unlike Dot, whose four partial sums are part of the contract of
// the fitted indexes, DotSeq keeps the plain summation order of the structure memory (filler/segment boundary signal, filler/emergent unit vectors), so
// results stay bit-identical to the loops it replaced.
func DotSeq(a, b []float32) float32 {
	var s float32
	b = b[:len(a)]
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// Norm is the Euclidean norm, sqrt(DotSeq(a, a)).
func Norm(a []float32) float32 { return float32(math.Sqrt(float64(DotSeq(a, a)))) }

// Cosine is the cosine similarity of a and b (0 if either is the zero vector).
func Cosine(a, b []float32) float32 {
	na, nb := Norm(a), Norm(b)
	if na == 0 || nb == 0 {
		return 0
	}
	return DotSeq(a, b) / (na * nb)
}
