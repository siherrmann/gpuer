package page

import (
	"math"
	"math/rand"
	"sort"

	"github.com/siherrmann/gpuer/core/graph"
)

const curveBits = 16

// hilbertKey maps 3 quantised axes (curveBits each) to the index along the 3D Hilbert curve (Skilling's transform).
func hilbertKey(x [3]uint32) uint64 {
	const n = 3
	m := uint32(1) << (curveBits - 1)
	for q := m; q > 1; q >>= 1 {
		p := q - 1
		for i := 0; i < n; i++ {
			if x[i]&q != 0 {
				x[0] ^= p
			} else {
				t := (x[0] ^ x[i]) & p
				x[0] ^= t
				x[i] ^= t
			}
		}
	}
	for i := 1; i < n; i++ {
		x[i] ^= x[i-1]
	}
	var t uint32
	for q := m; q > 1; q >>= 1 {
		if x[n-1]&q != 0 {
			t ^= q - 1
		}
	}
	for i := 0; i < n; i++ {
		x[i] ^= t
	}
	return interleave(x)
}

func interleave(x [3]uint32) uint64 {
	var k uint64
	for b := curveBits - 1; b >= 0; b-- {
		for i := 0; i < 3; i++ {
			k = k<<1 | uint64((x[i]>>uint(b))&1)
		}
	}
	return k
}

func mortonKey(x [3]uint32) uint64 { return interleave(x) }

// quantise maps coords (n x 3, row major) to curveBits-bit integers per axis (1st..99.9th percentile clip).
func quantise(c []float32) [][3]uint32 {
	n := len(c) / 3
	q := make([][3]uint32, n)
	if n == 0 { // no percentile to take: an empty graph has no order either
		return q
	}
	for a := 0; a < 3; a++ {
		col := make([]float32, n)
		for i := 0; i < n; i++ {
			col[i] = c[i*3+a]
		}
		s := col
		if n > 200000 { // percentile from a sample
			r := rand.New(rand.NewSource(1)) // #nosec G404 -- seeded so that a run can be repeated, not security
			s = make([]float32, 100000)
			for i := range s {
				s[i] = col[r.Intn(n)]
			}
		} else {
			s = append([]float32(nil), col...)
		}
		sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
		lo, hi := s[len(s)/100], s[len(s)-1-len(s)/1000]
		if hi <= lo {
			hi = lo + 1
		}
		for i := 0; i < n; i++ {
			f := (col[i] - lo) / (hi - lo)
			f = float32(math.Max(0, math.Min(1, float64(f))))
			q[i][a] = uint32(f * float32((1<<curveBits)-1))
		}
	}
	return q
}

// CurveOrder orders nodes along a Hilbert (hilbert=true) or Morton curve over 3-dim coordinates (n x 3).
func CurveOrder(coords []float32, hilbert bool) []int32 {
	q := quantise(coords)
	n := len(q)
	keys := make([]uint64, n)
	graph.Par(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			if hilbert {
				keys[i] = hilbertKey(q[i])
			} else {
				keys[i] = mortonKey(q[i])
			}
		}
	})
	o := ArrivalOrder(n)
	sort.Slice(o, func(a, b int) bool {
		if keys[o[a]] != keys[o[b]] {
			return keys[o[a]] < keys[o[b]]
		}
		return o[a] < o[b]
	})
	return o
}

// PCA3 projects n vectors of dimension d (row major) onto their 3 leading principal axes (power iteration, deflation).
func PCA3(v []float32, d int) []float32 {
	n := len(v) / d
	mean := make([]float64, d)
	for i := 0; i < n; i++ {
		for j := 0; j < d; j++ {
			mean[j] += float64(v[i*d+j])
		}
	}
	for j := range mean {
		mean[j] /= float64(n)
	}
	axes := make([][]float64, 0, 3)
	rng := rand.New(rand.NewSource(3)) // #nosec G404 -- seeded so that a run can be repeated, not security
	for a := 0; a < 3; a++ {
		w := make([]float64, d)
		for j := range w {
			w[j] = rng.NormFloat64()
		}
		for it := 0; it < 30; it++ {
			nw := make([]float64, d)
			step := max(1, n/50000)
			for i := 0; i < n; i += step {
				var dot float64
				for j := 0; j < d; j++ {
					dot += (float64(v[i*d+j]) - mean[j]) * w[j]
				}
				for j := 0; j < d; j++ {
					nw[j] += dot * (float64(v[i*d+j]) - mean[j])
				}
			}
			for _, p := range axes {
				var dp float64
				for j := range nw {
					dp += nw[j] * p[j]
				}
				for j := range nw {
					nw[j] -= dp * p[j]
				}
			}
			var s float64
			for _, x := range nw {
				s += x * x
			}
			s = math.Sqrt(s) + 1e-12
			for j := range nw {
				nw[j] /= s
			}
			w = nw
		}
		axes = append(axes, w)
	}
	out := make([]float32, n*3)
	graph.Par(n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			for a := 0; a < 3; a++ {
				var s float64
				for j := 0; j < d; j++ {
					s += (float64(v[i*d+j]) - mean[j]) * axes[a][j]
				}
				out[i*3+a] = float32(s)
			}
		}
	})
	return out
}

// RandProj3 projects onto 3 random directions (the weak baseline for Hilbert on embeddings).
func RandProj3(v []float32, d int, seed int64) []float32 {
	n := len(v) / d
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	r := make([]float32, 3*d)
	for i := range r {
		r[i] = float32(rng.NormFloat64())
	}
	out := make([]float32, n*3)
	for i := 0; i < n; i++ {
		for a := 0; a < 3; a++ {
			var s float32
			for j := 0; j < d; j++ {
				s += v[i*d+j] * r[a*d+j]
			}
			out[i*3+a] = s
		}
	}
	return out
}
