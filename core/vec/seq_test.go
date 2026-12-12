package vec

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDotSeq(t *testing.T) {
	t.Run("sums strictly left to right", func(t *testing.T) {
		a := []float32{1, 2, 3, 4, 5}
		b := []float32{5, 4, 3, 2, 1}
		var want float32
		for i := range a {
			want += a[i] * b[i]
		}
		assert.Equal(t, want, DotSeq(a, b))
	})

	t.Run("is zero for empty vectors", func(t *testing.T) {
		assert.Zero(t, DotSeq(nil, nil))
	})

	t.Run("reads only the first len(a) elements of b", func(t *testing.T) {
		assert.Equal(t, float32(5), DotSeq([]float32{1, 2}, []float32{1, 2, 1000}))
	})
}

func TestNorm(t *testing.T) {
	t.Run("is the Euclidean length", func(t *testing.T) {
		assert.Equal(t, float32(5), Norm([]float32{3, 4}))
	})

	t.Run("is zero for the zero vector", func(t *testing.T) {
		assert.Zero(t, Norm(make([]float32, 8)))
	})

	t.Run("is one for a unit vector", func(t *testing.T) {
		assert.InDelta(t, 1.0, Norm([]float32{0, 1, 0}), 1e-7)
	})
}

func TestCosine(t *testing.T) {
	a := []float32{1, 2, 3, 4, 5}

	t.Run("is one for a vector against itself", func(t *testing.T) {
		assert.InDelta(t, 1.0, Cosine(a, a), 1e-4)
	})

	t.Run("is minus one for a vector against its negation", func(t *testing.T) {
		neg := make([]float32, len(a))
		for i := range a {
			neg[i] = -a[i]
		}
		assert.InDelta(t, -1.0, Cosine(a, neg), 1e-4)
	})

	t.Run("is zero for orthogonal vectors", func(t *testing.T) {
		assert.InDelta(t, 0.0, Cosine([]float32{1, 0}, []float32{0, 1}), 1e-7)
	})

	t.Run("is zero when either side is the zero vector", func(t *testing.T) {
		assert.Zero(t, Cosine(a, make([]float32, len(a))))
		assert.Zero(t, Cosine(make([]float32, len(a)), a))
	})
}
