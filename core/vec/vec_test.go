package vec

import (
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
)

// randomPair returns two deterministic pseudo-random vectors of n elements.
func randomPair(n int) (a, b []float32) {
	rng := rand.New(rand.NewSource(int64(n) + 1))
	a, b = make([]float32, n), make([]float32, n)
	for i := range a {
		a[i], b[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64())
	}
	return a, b
}

// unrolledLengths covers the 4-wide body of the loops and every tail length.
var unrolledLengths = []int{0, 1, 3, 4, 7, 256}

func TestAxpy(t *testing.T) {
	t.Run("adds a*x for every tail length", func(t *testing.T) {
		for _, n := range unrolledLengths {
			x, y := randomPair(n)
			got := append([]float32(nil), y...)
			Axpy(2, x, got)
			for i := range got {
				assert.Equalf(t, y[i]+2*x[i], got[i], "n=%d index %d", n, i)
			}
		}
	})

	t.Run("leaves y unchanged for a of zero", func(t *testing.T) {
		x, y := randomPair(9)
		got := append([]float32(nil), y...)
		Axpy(0, x, got)
		assert.Equal(t, y, got)
	})

	t.Run("writes only the first len(x) elements of y", func(t *testing.T) {
		y := []float32{0, 0, 7}
		Axpy(1, []float32{1, 1}, y)
		assert.Equal(t, []float32{1, 1, 7}, y)
	})
}
