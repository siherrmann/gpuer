// Package vec holds the small float32 vector helpers the offline index builders use (squared distance, dot product, axpy, nearest centroid, parallel
// loop) and HashEmbedder, a deterministic token embedder. The summation order is part of the contract: fitted indexes are
// reproducible bit for bit. This is offline / library arithmetic, not model
// math.
package vec

// Axpy computes y += a*x.
func Axpy(a float32, x, y []float32) {
	n := len(x)
	y = y[:n]
	i := 0
	for ; i+4 <= n; i += 4 {
		y[i] += a * x[i]
		y[i+1] += a * x[i+1]
		y[i+2] += a * x[i+2]
		y[i+3] += a * x[i+3]
	}
	for ; i < n; i++ {
		y[i] += a * x[i]
	}
}
