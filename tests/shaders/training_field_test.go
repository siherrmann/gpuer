package shaders

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// trFieldRow mirrors mgt_field_row: dense while the level fits the table, hashed otherwise.
func trFieldRow(x, y, z, res, tableSize uint32) uint32 {
	side := res + 1
	if uint64(side)*uint64(side)*uint64(side) <= uint64(tableSize) {
		return (z*side+y)*side + x
	}
	return (x ^ y*2654435761 ^ z*805459861) & (tableSize - 1)
}

// trFieldCell mirrors mgt_field_cell in float32.
func trFieldCell(p, res float32) (uint32, float32) {
	x := float32(math.Min(math.Max(float64(p), 0), 1)) * res
	c := float32(math.Min(math.Floor(float64(x)), float64(res-1)))
	return uint32(c), x - c
}

// trFieldCorners calls fn with the table row and weight of the 8 corners of point p in level l.
func trFieldCorners(p []float32, res float32, l int, tableSize uint32, fn func(row int, w float64)) {
	var b [3]uint32
	var f [3]float32
	for a := range 3 {
		b[a], f[a] = trFieldCell(p[a], res)
	}
	for k := range 8 {
		d := [3]uint32{uint32(k & 1), uint32(k >> 1 & 1), uint32(k >> 2 & 1)}
		w := 1.0
		for a := range 3 {
			if d[a] == 1 {
				w *= float64(f[a])
			} else {
				w *= 1 - float64(f[a])
			}
		}
		fn(l*int(tableSize)+int(trFieldRow(b[0]+d[0], b[1]+d[1], b[2]+d[2], uint32(res), tableSize)), w)
	}
}

// trFieldGrid is a hash grid test case: positions, table and level resolutions.
type trFieldGrid struct {
	name      string
	n, feats  int
	log2Table int
	levelRes  []float32
	pos       []float32
}

func trFieldGrids() []trFieldGrid {
	bounds := []float32{0, 0, 0, 1, 1, 1, 0, 1, 0.5, 1, 0, 1, 0.999999, 1e-7, 1}
	return []trFieldGrid{
		{"DenseLevels", 300, 2, 12, []float32{2, 5, 9}, trSeq(701, 900, 0, 1)},
		{"HashedLevels", 300, 4, 8, []float32{16, 63, 400, 2048}, trSeq(702, 900, 0, 1)},
		{"DenseAndHashedEightFeatures", 257, 8, 10, []float32{4, 9, 10, 128}, trSeq(703, 771, 0, 1)},
		{"PointsOnZeroAndOne", 5, 2, 10, []float32{3, 7, 50}, bounds},
	}
}

func TestHashgridFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trFieldGrids() {
		t.Run(tc.name, func(t *testing.T) {
			levels, tableSize := len(tc.levelRes), uint32(1)<<tc.log2Table
			table := trSeq(704, levels*int(tableSize)*tc.feats, -1, 1)
			out := tc.n * levels * tc.feats
			dPos, dTable, dRes, dFeat := trUp(t, h, tc.pos), trUp(t, h, table), trUp(t, h, tc.levelRes), trZeros(t, h, out*4)
			trRun(t, h, backend.KERNEL_HASHGRID_FWD, trG1(tc.n*levels), [3]uint32{256, 1, 1}, []backend.DevicePtr{dPos, dTable, dRes, dFeat},
				int32(tc.n), int32(levels), int32(tc.feats), int32(tc.log2Table))

			want := make([]float64, out)
			for i := range tc.n {
				for l, res := range tc.levelRes {
					trFieldCorners(tc.pos[i*3:i*3+3], res, l, tableSize, func(row int, w float64) {
						for c := range tc.feats {
							want[(i*levels+l)*tc.feats+c] += w * float64(table[row*tc.feats+c])
						}
					})
				}
			}
			trNear(t, h.DownloadFloats(t, dFeat, out), want, 1e-5, 1e-5, tc.name)
		})
	}
}

func TestHashgridBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trFieldGrids() {
		t.Run(tc.name, func(t *testing.T) {
			levels, tableSize := len(tc.levelRes), uint32(1)<<tc.log2Table
			rows := levels * int(tableSize) * tc.feats
			dFeat := trSeq(705, tc.n*levels*tc.feats, -1, 1)
			start := trSeq(706, rows, -1, 1)
			dPos, dG, dRes, dTable := trUp(t, h, tc.pos), trUp(t, h, dFeat), trUp(t, h, tc.levelRes), trUp(t, h, start)
			trRun(t, h, backend.KERNEL_HASHGRID_BWD, trG1(tc.n*levels), [3]uint32{256, 1, 1}, []backend.DevicePtr{dPos, dG, dRes, dTable},
				int32(tc.n), int32(levels), int32(tc.feats), int32(tc.log2Table))

			want := make([]float64, rows)
			for i, v := range start {
				want[i] = float64(v)
			}
			for i := range tc.n {
				for l, res := range tc.levelRes {
					trFieldCorners(tc.pos[i*3:i*3+3], res, l, tableSize, func(row int, w float64) {
						for c := range tc.feats {
							want[row*tc.feats+c] += w * float64(dFeat[(i*levels+l)*tc.feats+c])
						}
					})
				}
			}
			trNear(t, h.DownloadFloats(t, dTable, rows), want, 1e-4, 1e-5, tc.name)
		})
	}
}

// trFieldJitter mirrors mgt_field_jitter.
func trFieldJitter(r, seed uint32) float32 {
	if seed == 0 {
		return 0.5
	}
	h := r*747796405 + seed*2891336453
	h = ((h >> ((h >> 28) + 4)) ^ h) * 277803737
	h = (h >> 22) ^ h
	return float32(h>>8) * (1.0 / 16777216.0)
}

// trFieldMarch mirrors ray_march_kernel in float32.
func trFieldMarch(rayO, rayD, occ []float32, rays, samples, steps, grid int, lo [3]float32, size float32, seed uint32) (pos, dir, delta []float32) {
	pos, dir, delta = make([]float32, rays*samples*3), make([]float32, rays*samples*3), make([]float32, rays*samples)
	f32min := func(a, b float32) float32 { return float32(math.Min(float64(a), float64(b))) }
	f32max := func(a, b float32) float32 { return float32(math.Max(float64(a), float64(b))) }
	for r := range rays {
		o, d := rayO[r*3:r*3+3], rayD[r*3:r*3+3]
		tmin, tmax := float32(-3.4e38), float32(3.4e38)
		for a := range 3 {
			da := d[a]
			if math.Abs(float64(da)) < 1e-9 {
				da = float32(math.Copysign(1e-9, float64(da)))
			}
			t0, t1 := (lo[a]-o[a])/da, (lo[a]+size-o[a])/da
			tmin, tmax = f32max(tmin, f32min(t0, t1)), f32min(tmax, f32max(t0, t1))
		}
		dt := size * 1.7320508 / float32(steps)
		t := f32max(tmin, 0) + trFieldJitter(uint32(r), seed)*dt
		kept := 0
		for k := 0; k < steps && kept < samples && t < tmax; k, t = k+1, t+dt {
			var q [3]float32
			var c [3]int
			for a := range 3 {
				q[a] = f32min(f32max((o[a]+t*d[a]-lo[a])/size, 0), 1)
				c[a] = min(int(q[a]*float32(grid)), grid-1)
			}
			if occ[(c[0]*grid+c[1])*grid+c[2]] <= 0.5 {
				continue
			}
			s := r*samples + kept
			copy(pos[s*3:s*3+3], q[:])
			delta[s] = dt
			kept++
		}
		for s := r * samples; s < (r+1)*samples; s++ {
			copy(dir[s*3:s*3+3], d)
		}
	}
	return pos, dir, delta
}

func TestRayMarchKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	const rays, grid = 200, 16
	lo, size := [3]float32{-1, -0.5, 0}, float32(2)
	rayO, rayD := make([]float32, rays*3), make([]float32, rays*3)
	targets, origins := trSeq(711, rays*3, 0.2, 0.8), trSeq(712, rays*3, -1, 1)
	for r := range rays {
		var n float64
		for a := range 3 {
			rayO[r*3+a] = lo[a] + size*0.5 + 3*origins[r*3+a]
			rayD[r*3+a] = lo[a] + size*targets[r*3+a] - rayO[r*3+a]
			n += float64(rayD[r*3+a]) * float64(rayD[r*3+a])
		}
		for a := range 3 {
			rayD[r*3+a] = float32(float64(rayD[r*3+a]) / math.Sqrt(n))
		}
	}
	// a ray that misses the box, one inside it along an axis, one parallel to two faces
	copy(rayO[0:6], []float32{5, 5, 5, 0, 0, 1})
	copy(rayD[0:6], []float32{0, 0, 1, 1, 0, 0})
	copy(rayO[6:9], []float32{-3, 0.25, 0.5})
	copy(rayD[6:9], []float32{1, 0, 0})
	occ := trSeq(713, grid*grid*grid, 0, 1)

	for _, tc := range []struct {
		name           string
		samples, steps int
		seed           uint32
	}{{"MidpointsSeedZero", 24, 64, 0}, {"Jittered", 24, 64, 7}, {"FewSlotsManySteps", 4, 128, 3}} {
		t.Run(tc.name, func(t *testing.T) {
			ns := rays * tc.samples
			dO, dD, dOcc := trUp(t, h, rayO), trUp(t, h, rayD), trUp(t, h, occ)
			dPos, dDir, dDelta := trUp(t, h, trSeq(714, ns*3, 5, 6)), trZeros(t, h, ns*12), trUp(t, h, trSeq(715, ns, 5, 6))
			trRun(t, h, backend.KERNEL_RAY_MARCH, trG1(rays), [3]uint32{256, 1, 1}, []backend.DevicePtr{dO, dD, dOcc, dPos, dDir, dDelta},
				int32(rays), int32(tc.samples), int32(tc.steps), int32(grid), lo[0], lo[1], lo[2], size, tc.seed)

			pos, dir, delta := trFieldMarch(rayO, rayD, occ, rays, tc.samples, tc.steps, grid, lo, size, tc.seed)
			trNear(t, h.DownloadFloats(t, dDelta, ns), trF64(delta), 1e-6, 0, "delta")
			trNear(t, h.DownloadFloats(t, dPos, ns*3), trF64(pos), 1e-5, 0, "pos")
			trNear(t, h.DownloadFloats(t, dDir, ns*3), trF64(dir), 0, 0, "dir")
			assert.Zero(t, delta[0], "the ray that misses the box keeps no sample")
			assert.NotZero(t, delta[2*tc.samples], "the axis-parallel ray hits the box")
		})
	}
}

// trF64 widens v.
func trF64(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

func TestShEncodeKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		dirs []float32
	}{
		{"RandomUnitDirections", nil},
		{"Axes", []float32{1, 0, 0, 0, 1, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0, 0, 0, -1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dirs := tc.dirs
			if dirs == nil {
				dirs = trSeq(721, 300*3, -1, 1)
				for i := 0; i < len(dirs); i += 3 {
					n := float32(math.Sqrt(float64(dirs[i]*dirs[i] + dirs[i+1]*dirs[i+1] + dirs[i+2]*dirs[i+2])))
					dirs[i], dirs[i+1], dirs[i+2] = dirs[i]/n, dirs[i+1]/n, dirs[i+2]/n
				}
			}
			n := len(dirs) / 3
			dDir, dSH := trUp(t, h, dirs), trZeros(t, h, n*64)
			trRun(t, h, backend.KERNEL_SH_ENCODE, trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dDir, dSH}, int32(n))

			want := make([]float64, n*16)
			for i := range n {
				x, y, z := float64(dirs[i*3]), float64(dirs[i*3+1]), float64(dirs[i*3+2])
				xx, yy, zz := x*x, y*y, z*z
				copy(want[i*16:], []float64{
					0.28209479177387814, -0.48860251190291987 * y, 0.48860251190291987 * z, -0.48860251190291987 * x,
					1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.94617469575755997*zz - 0.31539156525251999, -1.0925484305920792 * x * z,
					0.54627421529603959 * (xx - yy), 0.59004358992664352 * y * (yy - 3*xx), 2.8906114426405538 * x * y * z, 0.45704579946446572 * y * (1 - 5*zz),
					0.3731763325901154 * z * (5*zz - 3), 0.45704579946446572 * x * (1 - 5*zz), 1.4453057213202769 * z * (xx - yy), 0.59004358992664352 * x * (3*yy - xx),
				})
			}
			trNear(t, h.DownloadFloats(t, dSH, n*16), want, 1e-6, 1e-5, tc.name)
		})
	}
}

// trFieldRender is a volume rendering test case: raw network outputs with row strides, deltas and backgrounds.
type trFieldRender struct {
	name                          string
	rays, samples, ldSigma, ldRgb int
	sigmaRaw, rgbRaw, delta, bg   []float32
}

func trFieldRenders() []trFieldRender {
	mk := func(name string, rays, samples int, seed int64, edit func(c *trFieldRender)) trFieldRender {
		c := trFieldRender{name: name, rays: rays, samples: samples, ldSigma: 16, ldRgb: 8,
			sigmaRaw: trSeq(seed, rays*samples*16, -3, 3), rgbRaw: trSeq(seed+1, rays*samples*8, -4, 4),
			delta: trSeq(seed+2, rays*samples, 0, 0.1), bg: trSeq(seed+3, rays*3, 0, 1)}
		if edit != nil {
			edit(&c)
		}
		return c
	}
	return []trFieldRender{
		mk("Random", 150, 32, 731, nil),
		mk("SigmaAboveClamp", 20, 16, 735, func(c *trFieldRender) {
			for i := 0; i < len(c.sigmaRaw); i += 16 * 3 {
				c.sigmaRaw[i] = 20
			}
		}),
		mk("ZeroDeltaSlots", 40, 24, 739, func(c *trFieldRender) {
			for r := range c.rays {
				for s := c.samples / 2; s < c.samples; s++ {
					c.delta[r*c.samples+s] = 0
				}
			}
			for s := range c.samples {
				c.delta[s] = 0
			}
		}),
	}
}

// trFieldRenderFwd is the float64 reference of volume_render_fwd_kernel.
func trFieldRenderFwd(c trFieldRender) (color, acc []float64) {
	color, acc = make([]float64, c.rays*3), make([]float64, c.rays)
	for r := range c.rays {
		T, A, C := 1.0, 0.0, [3]float64{}
		for i := range c.samples {
			s := r*c.samples + i
			sigma, col := trFieldSample(c, s)
			alpha := 1 - math.Exp(-sigma*float64(c.delta[s]))
			w := T * alpha
			for a := range 3 {
				C[a] += w * col[a]
			}
			A += w
			T *= 1 - alpha
		}
		for a := range 3 {
			color[r*3+a] = C[a] + float64(c.bg[r*3+a])*(1-A)
		}
		acc[r] = A
	}
	return color, acc
}

// trFieldSample is the density and color of sample s.
func trFieldSample(c trFieldRender, s int) (float64, [3]float64) {
	sigma := math.Exp(math.Min(float64(c.sigmaRaw[s*c.ldSigma]), 15))
	var col [3]float64
	for a := range 3 {
		col[a] = 1 / (1 + math.Exp(-float64(c.rgbRaw[s*c.ldRgb+a])))
	}
	return sigma, col
}

// trFieldRenderBwd is the float64 reference of volume_render_bwd_kernel: the gradients of sigmaRaw (column 0) and rgbRaw (columns 0..2).
func trFieldRenderBwd(c trFieldRender, dColor, dAcc []float32) (dSigma, dRgb []float64) {
	color, acc := trFieldRenderFwd(c)
	dSigma, dRgb = make([]float64, c.rays*c.samples), make([]float64, c.rays*c.samples*3)
	for r := range c.rays {
		var C [3]float64
		for a := range 3 {
			C[a] = color[r*3+a] - float64(c.bg[r*3+a])*(1-acc[r])
		}
		T, Ap, Cp := 1.0, 0.0, [3]float64{}
		for i := range c.samples {
			s := r*c.samples + i
			sigma, col := trFieldSample(c, s)
			alpha := 1 - math.Exp(-sigma*float64(c.delta[s]))
			w := T * alpha
			for a := range 3 {
				Cp[a] += w * col[a]
			}
			Ap += w
			T *= 1 - alpha
			dA := float64(c.delta[s]) * (T - (acc[r] - Ap))
			g := float64(dAcc[r]) * dA
			for a := range 3 {
				dC := float64(c.delta[s]) * (T*col[a] - (C[a] - Cp[a]))
				g += float64(dColor[r*3+a]) * (dC - float64(c.bg[r*3+a])*dA)
				dRgb[s*3+a] = float64(dColor[r*3+a]) * w * col[a] * (1 - col[a])
			}
			dSigma[s] = g * sigma
		}
	}
	return dSigma, dRgb
}

func TestVolumeRenderFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trFieldRenders() {
		t.Run(tc.name, func(t *testing.T) {
			dS, dR, dDelta, dBg := trUp(t, h, tc.sigmaRaw), trUp(t, h, tc.rgbRaw), trUp(t, h, tc.delta), trUp(t, h, tc.bg)
			dColor, dAcc := trZeros(t, h, tc.rays*12), trZeros(t, h, tc.rays*4)
			trRun(t, h, backend.KERNEL_VOLUME_RENDER_FWD, trG1(tc.rays), [3]uint32{256, 1, 1}, []backend.DevicePtr{dS, dR, dDelta, dBg, dColor, dAcc},
				int32(tc.rays), int32(tc.samples), int32(tc.ldSigma), int32(tc.ldRgb))
			color, acc := trFieldRenderFwd(tc)
			trNear(t, h.DownloadFloats(t, dColor, tc.rays*3), color, 1e-5, 1e-5, "color")
			trNear(t, h.DownloadFloats(t, dAcc, tc.rays), acc, 1e-5, 1e-5, "acc")
		})
	}
}

func TestVolumeRenderBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trFieldRenders() {
		t.Run(tc.name, func(t *testing.T) {
			ns := tc.rays * tc.samples
			dColor, dAcc := trSeq(741, tc.rays*3, -1, 1), trSeq(742, tc.rays, -1, 1)
			sentinel := trSeq(743, ns*tc.ldSigma, 5, 6)
			dS, dR, dDelta, dBg := trUp(t, h, tc.sigmaRaw), trUp(t, h, tc.rgbRaw), trUp(t, h, tc.delta), trUp(t, h, tc.bg)
			dDC, dDA := trUp(t, h, dColor), trUp(t, h, dAcc)
			dGS, dGR := trUp(t, h, sentinel), trUp(t, h, trSeq(744, ns*tc.ldRgb, 5, 6))
			trRun(t, h, backend.KERNEL_VOLUME_RENDER_BWD, trG1(tc.rays), [3]uint32{256, 1, 1}, []backend.DevicePtr{dS, dR, dDelta, dBg, dDC, dDA, dGS, dGR},
				int32(tc.rays), int32(tc.samples), int32(tc.ldSigma), int32(tc.ldRgb))

			dSigma, dRgb := trFieldRenderBwd(tc, dColor, dAcc)
			wantS, wantR := trF64(sentinel), make([]float64, ns*tc.ldRgb)
			for s := range ns {
				wantS[s*tc.ldSigma] = dSigma[s]
				copy(wantR[s*tc.ldRgb:], dRgb[s*3:s*3+3])
			}
			trNear(t, h.DownloadFloats(t, dGS, ns*tc.ldSigma), wantS, 1e-5, 1e-4, "dSigmaRaw (other columns untouched)")
			trNear(t, h.DownloadFloats(t, dGR, ns*tc.ldRgb), wantR, 1e-6, 1e-4, "dRgbRaw (padding columns zero)")
		})
	}
	t.Run("ReferenceMatchesFiniteDifferences", func(t *testing.T) {
		tc := trFieldRenders()[0]
		tc.rays = 3
		dColor, dAcc := trSeq(745, tc.rays*3, -1, 1), trSeq(746, tc.rays, -1, 1)
		objective := func() float64 {
			color, acc := trFieldRenderFwd(tc)
			var l float64
			for i, v := range color {
				l += float64(dColor[i]) * v
			}
			for i, v := range acc {
				l += float64(dAcc[i]) * v
			}
			return l
		}
		dSigma, dRgb := trFieldRenderBwd(tc, dColor, dAcc)
		// central difference over the step the float32 input can actually take
		numeric := func(v *float32) float64 {
			old := *v
			hi, lo := old+1e-3, old-1e-3
			*v = hi
			up := objective()
			*v = lo
			down := objective()
			*v = old
			return (up - down) / (float64(hi) - float64(lo))
		}
		near := func(want, got float64, what string, args ...any) {
			assert.LessOrEqual(t, math.Abs(want-got), 1e-5+1e-3*math.Abs(want), append([]any{what}, args...)...)
		}
		for s := range tc.rays * tc.samples {
			require.Less(t, tc.sigmaRaw[s*tc.ldSigma], float32(15))
			near(numeric(&tc.sigmaRaw[s*tc.ldSigma]), dSigma[s], "dSigma[%d]", s)
			for a := range 3 {
				near(numeric(&tc.rgbRaw[s*tc.ldRgb+a]), dRgb[s*3+a], "dRgb[%d,%d]", s, a)
			}
		}
	})
}

func TestVolumeLossKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name        string
		rays        int
		alphaWeight float32
	}{{"WithAlphaTerm", 333, 0.1}, {"ColorOnly", 64, 0}, {"SingleRay", 1, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			color, acc := trSeq(751, tc.rays*3, 0, 1), trSeq(752, tc.rays, 0, 1)
			target, bg := trSeq(753, tc.rays*4, 0, 1), trSeq(754, tc.rays*3, 0, 1)
			target[3] = 0
			if tc.rays > 1 {
				target[7] = 1
			}
			dC, dA, dT, dBg := trUp(t, h, color), trUp(t, h, acc), trUp(t, h, target), trUp(t, h, bg)
			gC, gA, gL := trZeros(t, h, tc.rays*12), trZeros(t, h, tc.rays*4), trZeros(t, h, tc.rays*4)
			trRun(t, h, backend.KERNEL_VOLUME_LOSS, trG1(tc.rays), [3]uint32{256, 1, 1}, []backend.DevicePtr{dC, dA, dT, dBg, gC, gA, gL},
				int32(tc.rays), tc.alphaWeight)

			wantC, wantA, wantL := make([]float64, tc.rays*3), make([]float64, tc.rays), make([]float64, tc.rays)
			n := float64(tc.rays)
			for r := range tc.rays {
				a := float64(target[r*4+3])
				for c := range 3 {
					e := float64(color[r*3+c]) - (float64(target[r*4+c])*a + float64(bg[r*3+c])*(1-a))
					wantC[r*3+c] = 2 * e / (3 * n)
					wantL[r] += e * e / (3 * n)
				}
				ea := float64(acc[r]) - a
				wantA[r] = 2 * float64(tc.alphaWeight) * ea / n
				wantL[r] += float64(tc.alphaWeight) * ea * ea / n
			}
			trNear(t, h.DownloadFloats(t, gC, tc.rays*3), wantC, 1e-7, 1e-5, "dColor")
			trNear(t, h.DownloadFloats(t, gA, tc.rays), wantA, 1e-7, 1e-5, "dAcc")
			trNear(t, h.DownloadFloats(t, gL, tc.rays), wantL, 1e-8, 1e-5, "loss")
		})
	}
}
