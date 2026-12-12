package page

import (
	"math"
	"math/rand"
	"sort"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gridCoords lays n*n*n points on a unit grid, row major in x, y, z.
func gridCoords(n int) []float32 {
	out := make([]float32, 0, n*n*n*3)
	for x := 0; x < n; x++ {
		for y := 0; y < n; y++ {
			for z := 0; z < n; z++ {
				out = append(out, float32(x), float32(y), float32(z))
			}
		}
	}
	return out
}

// clustered draws n points of dimension d in c well separated gaussian blobs
// and returns them with the blob of every point.
func clustered(n, d, c int, seed int64) (v []float32, lab []int) {
	r := rand.New(rand.NewSource(seed))
	centres := make([][]float64, c)
	for i := range centres {
		centres[i] = make([]float64, d)
		for j := range centres[i] {
			centres[i][j] = float64(r.Intn(2)*40 - 20)
		}
	}
	v = make([]float32, n*d)
	lab = make([]int, n)
	for i := 0; i < n; i++ {
		k := r.Intn(c)
		lab[i] = k
		for j := 0; j < d; j++ {
			v[i*d+j] = float32(centres[k][j] + r.NormFloat64())
		}
	}
	return
}

func TestHilbertKey(t *testing.T) {
	// On a 3-bit grid the key must be a bijection with unit steps between
	// consecutive keys. hilbertKey works on curveBits axes, so the 8x8x8 grid
	// sits in the low bits and the step check follows the bijectivity check.
	type pt struct {
		k       uint64
		x, y, z int
	}
	var ps []pt
	for x := 0; x < 8; x++ {
		for y := 0; y < 8; y++ {
			for z := 0; z < 8; z++ {
				ps = append(ps, pt{hilbertKey([3]uint32{uint32(x), uint32(y), uint32(z)}), x, y, z})
			}
		}
	}
	sort.Slice(ps, func(i, j int) bool { return ps[i].k < ps[j].k })

	t.Run("is injective", func(t *testing.T) {
		for i := 1; i < len(ps); i++ {
			require.NotEqualf(t, ps[i-1].k, ps[i].k, "point %d", i)
		}
	})

	t.Run("the low corner occupies a contiguous key range", func(t *testing.T) {
		assert.Equal(t, uint64(511), ps[len(ps)-1].k-ps[0].k)
	})

	t.Run("consecutive keys are neighbours on the grid", func(t *testing.T) {
		for i := 1; i < len(ps); i++ {
			d := abs(ps[i].x-ps[i-1].x) + abs(ps[i].y-ps[i-1].y) + abs(ps[i].z-ps[i-1].z)
			require.Equalf(t, 1, d, "step %d", i)
		}
	})

	t.Run("the origin is the first key", func(t *testing.T) {
		assert.Zero(t, hilbertKey([3]uint32{0, 0, 0}))
	})
}

func TestInterleave(t *testing.T) {
	t.Run("the axes take turns, x first", func(t *testing.T) {
		assert.Equal(t, uint64(0b100), interleave([3]uint32{1, 0, 0}))
		assert.Equal(t, uint64(0b010), interleave([3]uint32{0, 1, 0}))
		assert.Equal(t, uint64(0b001), interleave([3]uint32{0, 0, 1}))
	})

	t.Run("the origin is zero", func(t *testing.T) {
		assert.Zero(t, interleave([3]uint32{0, 0, 0}))
	})

	t.Run("uses the low curveBits of every axis", func(t *testing.T) {
		k := interleave([3]uint32{1 << (curveBits - 1), 0, 0})
		assert.Equal(t, uint64(1)<<(3*curveBits-1), k, "the top bit of x is the top bit of the key")
	})

	t.Run("is injective on the low bits", func(t *testing.T) {
		seen := map[uint64]bool{}
		for x := uint32(0); x < 8; x++ {
			for y := uint32(0); y < 8; y++ {
				for z := uint32(0); z < 8; z++ {
					k := interleave([3]uint32{x, y, z})
					require.Falsef(t, seen[k], "%d,%d,%d collides", x, y, z)
					seen[k] = true
				}
			}
		}
	})
}

func TestMortonKey(t *testing.T) {
	t.Run("is the interleaving of the axes", func(t *testing.T) {
		p := [3]uint32{5, 9, 17}
		assert.Equal(t, interleave(p), mortonKey(p))
	})

	t.Run("orders the first octant before the second", func(t *testing.T) {
		assert.Less(t, mortonKey([3]uint32{1, 1, 1}), mortonKey([3]uint32{8, 0, 0}))
	})
}

func TestQuantise(t *testing.T) {
	t.Run("maps every axis into the curve's bit range", func(t *testing.T) {
		q := quantise(gridCoords(4))
		require.Len(t, q, 64)
		for _, p := range q {
			for a := 0; a < 3; a++ {
				require.LessOrEqual(t, p[a], uint32((1<<curveBits)-1))
			}
		}
	})

	t.Run("keeps the order along an axis", func(t *testing.T) {
		c := []float32{0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0}
		q := quantise(c)
		for i := 1; i < len(q); i++ {
			require.GreaterOrEqualf(t, q[i][0], q[i-1][0], "point %d", i)
		}
		assert.Greater(t, q[3][0], q[0][0])
	})

	t.Run("clips the tails, so one outlier does not flatten the rest", func(t *testing.T) {
		// The clip is the 1st to the 99.9th percentile, so it takes 1000 points
		// for one outlier to fall outside it.
		const n = 1000
		c := make([]float32, n*3)
		for i := 0; i < n; i++ {
			c[i*3] = float32(i)
		}
		c[(n-1)*3] = 1e9 // the outlier
		q := quantise(c)
		assert.Equal(t, uint32((1<<curveBits)-1), q[n-1][0], "clipped to the top of the range")
		assert.Greater(t, q[900][0], uint32(1)<<(curveBits-1), "the body still spreads over the range")
	})

	t.Run("a constant axis does not divide by zero", func(t *testing.T) {
		q := quantise(make([]float32, 30))
		for _, p := range q {
			assert.Zero(t, p[0])
		}
	})
}

func TestCurveOrder(t *testing.T) {
	t.Run("is a permutation", func(t *testing.T) {
		assert.True(t, isPerm(CurveOrder(gridCoords(8), true)))
		assert.True(t, isPerm(CurveOrder(gridCoords(8), false)))
	})

	t.Run("is deterministic", func(t *testing.T) {
		c := gridCoords(6)
		assert.Equal(t, CurveOrder(c, true), CurveOrder(c, true))
	})

	t.Run("keeps neighbours on the grid close in the order", func(t *testing.T) {
		// The point of a space-filling curve: a page of consecutive nodes is a
		// compact region of space, so the mean step is short.
		c := gridCoords(8)
		o := CurveOrder(c, true)
		var steps float64
		for i := 1; i < len(o); i++ {
			a, b := o[i-1], o[i]
			d := abs(int(c[a*3])-int(c[b*3])) + abs(int(c[a*3+1])-int(c[b*3+1])) + abs(int(c[a*3+2])-int(c[b*3+2]))
			steps += float64(d)
		}
		assert.Less(t, steps/float64(len(o)-1), 1.5, "the Hilbert order walks the grid in near-unit steps")
	})

	t.Run("Hilbert walks the grid in shorter steps than Morton", func(t *testing.T) {
		c := gridCoords(8)
		mean := func(o []int32) float64 {
			var s float64
			for i := 1; i < len(o); i++ {
				a, b := o[i-1], o[i]
				s += float64(abs(int(c[a*3])-int(c[b*3])) + abs(int(c[a*3+1])-int(c[b*3+1])) + abs(int(c[a*3+2])-int(c[b*3+2])))
			}
			return s / float64(len(o)-1)
		}
		assert.Less(t, mean(CurveOrder(c, true)), mean(CurveOrder(c, false)))
	})

	t.Run("ties keep the node order", func(t *testing.T) {
		assert.Equal(t, ArrivalOrder(5), CurveOrder(make([]float32, 15), true))
	})

	t.Run("of nothing is empty", func(t *testing.T) {
		assert.Empty(t, CurveOrder(nil, true))
	})
}

func TestPCA3(t *testing.T) {
	t.Run("projects onto three axes", func(t *testing.T) {
		v, _ := clustered(500, 8, 4, 1)
		assert.Len(t, PCA3(v, 8), 500*3)
	})

	t.Run("keeps the separation of well separated blobs", func(t *testing.T) {
		// The leading axes carry the between-blob variance, so the projection
		// must keep members of a blob closer to each other than to the rest.
		v, lab := clustered(600, 12, 4, 2)
		p := PCA3(v, 12)
		dist := func(i, j int) float64 {
			var s float64
			for a := 0; a < 3; a++ {
				d := float64(p[i*3+a] - p[j*3+a])
				s += d * d
			}
			return math.Sqrt(s)
		}
		var same, other float64
		var ns, no int
		for i := 0; i < 600; i++ {
			for j := i + 1; j < 600; j++ {
				if lab[i] == lab[j] {
					same += dist(i, j)
					ns++
				} else {
					other += dist(i, j)
					no++
				}
			}
		}
		assert.Less(t, same/float64(ns), other/float64(no)/2)
	})

	t.Run("is deterministic", func(t *testing.T) {
		v, _ := clustered(200, 6, 3, 3)
		assert.Equal(t, PCA3(v, 6), PCA3(v, 6))
	})

	t.Run("centres the projection on the mean", func(t *testing.T) {
		v, _ := clustered(400, 6, 3, 4)
		p := PCA3(v, 6)
		for a := 0; a < 3; a++ {
			var s float64
			for i := 0; i < 400; i++ {
				s += float64(p[i*3+a])
			}
			assert.InDeltaf(t, 0, s/400, 1e-3, "axis %d", a)
		}
	})
}

func TestRandProj3(t *testing.T) {
	t.Run("projects onto three directions", func(t *testing.T) {
		v, _ := clustered(300, 8, 3, 5)
		assert.Len(t, RandProj3(v, 8, 1), 300*3)
	})

	t.Run("the same seed gives the same projection", func(t *testing.T) {
		v, _ := clustered(100, 8, 3, 6)
		assert.Equal(t, RandProj3(v, 8, 1), RandProj3(v, 8, 1))
	})

	t.Run("another seed gives another projection", func(t *testing.T) {
		v, _ := clustered(100, 8, 3, 7)
		assert.NotEqual(t, RandProj3(v, 8, 1), RandProj3(v, 8, 2))
	})

	t.Run("separates blobs worse than the principal axes", func(t *testing.T) {
		// Why PCA3 exists: three random directions mix the between-blob variance
		// with the noise of the other dimensions.
		v, lab := clustered(400, 32, 4, 8)
		ratio := func(p []float32) float64 {
			var same, other float64
			var ns, no int
			for i := 0; i < 400; i++ {
				for j := i + 1; j < 400; j++ {
					var s float64
					for a := 0; a < 3; a++ {
						d := float64(p[i*3+a] - p[j*3+a])
						s += d * d
					}
					if lab[i] == lab[j] {
						same += math.Sqrt(s)
						ns++
					} else {
						other += math.Sqrt(s)
						no++
					}
				}
			}
			return (same / float64(ns)) / (other / float64(no))
		}
		assert.Greater(t, ratio(RandProj3(v, 32, 1)), ratio(PCA3(v, 32)))
	})
}
