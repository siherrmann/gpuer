package page

import (
	"math"
	"math/rand"
	"sort"

	"github.com/siherrmann/gpuer/core/graph"
	"github.com/siherrmann/gpuer/core/intconv"
)

// SpectralEmbed returns k (<=8) smooth low-frequency coordinates per node (n x k, row major): subspace iteration
// on (I + D^-1/2 A D^-1/2)/2 with the trivial eigenvector deflated, then scaled by D^-1/2.
func SpectralEmbed(g *graph.Graph, k, iters int, seed int64) []float32 {
	n := g.N()
	deg := make([]float64, n)
	for u := 0; u < n; u++ {
		_, w := g.Row(int32(u))
		for _, x := range w {
			deg[u] += float64(x)
		}
		if deg[u] == 0 {
			deg[u] = 1e-9
		}
	}
	triv := make([]float64, n)
	var tn float64
	for u := range triv {
		triv[u] = math.Sqrt(deg[u])
		tn += deg[u]
	}
	tn = math.Sqrt(tn)
	for u := range triv {
		triv[u] /= tn
	}
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	X := make([][]float64, k)
	for c := range X {
		X[c] = make([]float64, n)
		for u := range X[c] {
			X[c][u] = rng.NormFloat64()
		}
	}
	orth := func() {
		for c := 0; c < k; c++ {
			for _, b := range append([][]float64{triv}, X[:c]...) {
				var d float64
				for u := 0; u < n; u++ {
					d += X[c][u] * b[u]
				}
				for u := 0; u < n; u++ {
					X[c][u] -= d * b[u]
				}
			}
			var s float64
			for u := 0; u < n; u++ {
				s += X[c][u] * X[c][u]
			}
			s = math.Sqrt(s) + 1e-300
			for u := 0; u < n; u++ {
				X[c][u] /= s
			}
		}
	}
	orth()
	Y := make([]float64, n)
	for it := 0; it < iters; it++ {
		for c := 0; c < k; c++ {
			x := X[c]
			graph.Par(n, func(lo, hi int) {
				for u := lo; u < hi; u++ {
					to, w := g.Row(intconv.To[int32](u))
					var s float64
					for i, v := range to {
						s += float64(w[i]) * x[v] / math.Sqrt(deg[u]*deg[v])
					}
					Y[u] = 0.5*x[u] + 0.5*s
				}
			})
			copy(x, Y)
		}
		orth()
	}
	out := make([]float32, n*k)
	for u := 0; u < n; u++ {
		for c := 0; c < k; c++ {
			out[u*k+c] = float32(X[c][u] / math.Sqrt(deg[u]))
		}
	}
	return out
}

// SpectralOrder orders nodes by the Fiedler-like first coordinate (dim=1) or along a Hilbert curve over the
// first 3 spectral coordinates (dim=3).
func SpectralOrder(g *graph.Graph, dim, iters int) []int32 {
	k := 3
	if dim == 1 {
		k = 1
	}
	e := SpectralEmbed(g, k, iters, 1)
	if dim == 1 {
		o := ArrivalOrder(g.N())
		sort.Slice(o, func(a, b int) bool { return e[o[a]] < e[o[b]] })
		return o
	}
	return CurveOrder(e, true)
}
