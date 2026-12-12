package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRmsnormKernel(t *testing.T) {
	t.Run("rmsnorm kernel via a compiled program", func(t *testing.T) {
		const eps = 1e-6
		for _, rows := range []int{1, 3, 40} {
			for _, dim := range []int{7, 64, 130, 5120} {
				for _, nt := range []uint32{0, 1} {
					for _, mode := range []string{"weights", "actpool", "inplace"} {
						t.Run(fmt.Sprintf("rows=%d/dim=%d/nt=%d/%s", rows, dim, nt, mode), func(t *testing.T) {
							n := rows * dim
							e := newKEnv(t, 2*n+dim+16, dim*4+64, 0)
							r := rand.New(rand.NewSource(int64(rows*1000 + dim)))
							in, gamma := ktRand(r, n, 4), ktRand(r, dim, 1)
							copy(e.Act, in)
							var al ktAlloc
							inOff, outOff := al.take(n), al.take(n)
							copy(e.Act[inOff:], in)
							gOff := uint64(64)
							flags := nt
							if mode == "actpool" {
								gOff = al.take(dim)
								copy(e.Act[gOff:], gamma)
								flags |= program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT
							} else {
								ktPutW(e, int(gOff), gamma)
							}
							if mode == "inplace" {
								outOff = inOff
							}
							e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
								return p.RMSNormBatched(inOff, gOff, outOff, dim, eps, flags, rows)
							})
							want := refRMSNorm(in, gamma, rows, dim, eps, nt == 0, nil)
							ktClose(t, want, e.Act[outOff:outOff+uint64(n)], 1e-6, 2e-6, "rmsnorm")
						})
					}
				}
			}
		}
	})
	t.Run("rmsnorm with residual add via a compiled program", func(t *testing.T) {
		const eps = 1e-6
		for _, rows := range []int{1, 5} {
			for _, dim := range []int{33, 2048} {
				for _, nt := range []uint32{0, 1} {
					for _, inPlace := range []bool{false, true} {
						t.Run(fmt.Sprintf("rows=%d/dim=%d/nt=%d/inplace=%v", rows, dim, nt, inPlace), func(t *testing.T) {
							n := rows * dim
							e := newKEnv(t, 4*n, dim*4+64, 0)
							r := rand.New(rand.NewSource(int64(dim + rows)))
							in, gamma, res := ktRand(r, n, 3), ktRand(r, dim, 1), ktRand(r, n, 2)
							var al ktAlloc
							inOff, resOff, outOff := al.take(n), al.take(n), al.take(n)
							copy(e.Act[inOff:], in)
							copy(e.Act[resOff:], res)
							ktPutW(e, 64, gamma)
							if inPlace {
								outOff = resOff
							}
							e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
								return p.RMSNormBatchedWithResidualAdd(inOff, 64, outOff, resOff, dim, eps, nt, rows)
							})
							want := refRMSNorm(in, gamma, rows, dim, eps, nt == 0, res)
							ktClose(t, want, e.Act[outOff:outOff+uint64(n)], 1e-6, 2e-6, "rmsnorm_add")
						})
					}
				}
			}
		}
	})
	grid := [3]uint32{1, 1, 1}
	t.Run("plain kernel normalizes with a standard gamma", func(t *testing.T) {
		out := f32Ptr(make([]float32, 2))
		require.NoError(t, callKernel(t, "rmsnorm_kernel", grid, grid, f32Ptr([]float32{3, 4}), f32Ptr([]float32{1, 2}), out, uint32(2), uint32(1), float32(0)))
		inv := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, 3*inv, float64(toFloat32Slice(out)[0]), 1e-5)
		assert.InDelta(t, 4*inv*2, float64(toFloat32Slice(out)[1]), 1e-5)
	})
	t.Run("residual kernel adds the residual", func(t *testing.T) {
		out := f32Ptr(make([]float32, 2))
		require.NoError(t, callKernel(t, "rmsnorm_add_kernel", grid, grid, f32Ptr([]float32{3, 4}), nil, out, f32Ptr([]float32{100, 200}), uint32(2), uint32(1), float32(0)))
		inv := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, 100+3*inv, float64(toFloat32Slice(out)[0]), 1e-4)
		assert.InDelta(t, 200+4*inv, float64(toFloat32Slice(out)[1]), 1e-4)
	})
	t.Run("in place dispatch is safe", func(t *testing.T) {
		buf := f32Ptr([]float32{3, 4})
		require.NoError(t, callKernel(t, "rmsnorm_kernel", grid, grid, buf, nil, buf, uint32(2), uint32(1), float32(1e-6)))
		inv := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, 3*inv, float64(toFloat32Slice(buf)[0]), 1e-5)
	})
	t.Run("short residual errors", func(t *testing.T) {
		err := callKernel(t, "rmsnorm_add_kernel", grid, grid, f32Ptr([]float32{3, 4}), nil, f32Ptr(make([]float32, 2)), f32Ptr(make([]float32, 1)), uint32(2), uint32(1), float32(0))
		assert.ErrorContains(t, err, "holds")
	})
	t.Run("missing scalar arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, "rmsnorm_kernel", grid, grid, f32Ptr(make([]float32, 2)), nil, f32Ptr(make([]float32, 2))))
	})
	t.Run("zero dimension is a no-op", func(t *testing.T) {
		out := f32Ptr([]float32{7})
		require.NoError(t, callKernel(t, "rmsnorm_kernel", grid, grid, f32Ptr([]float32{1}), nil, out, uint32(0), uint32(1), float32(0)))
		assert.Equal(t, []float32{7}, toFloat32Slice(out))
	})

}

func TestRmsApply(t *testing.T) {
	t.Run("fused residual rmsnorm kernel via a compiled program", func(t *testing.T) {
		const eps = 1e-6
		for _, rows := range []int{1, 4} {
			for _, dim := range []int{64, 5120} {
				for _, nt := range []uint32{0, 1} {
					for _, hiddenIsA := range []bool{false, true} {
						t.Run(fmt.Sprintf("rows=%d/dim=%d/nt=%d/hiddenIsA=%v", rows, dim, nt, hiddenIsA), func(t *testing.T) {
							n := rows * dim
							e := newKEnv(t, 4*n, dim*4+64, 0)
							r := rand.New(rand.NewSource(int64(dim*7 + rows)))
							a, b, gamma := ktRand(r, n, 2), ktRand(r, n, 2), ktRand(r, dim, 1)
							var al ktAlloc
							aOff, bOff, hOff, oOff := al.take(n), al.take(n), al.take(n), al.take(n)
							if hiddenIsA {
								hOff = aOff
							}
							copy(e.Act[aOff:], a)
							copy(e.Act[bOff:], b)
							ktPutW(e, 64, gamma)
							const scaleB = 0.5
							cmds := ktRun(e, func(p *program.ProgramBuilder) *program.ProgramBuilder {
								return p.ResidualAdd(aOff, bOff, hOff, n, scaleB).
									RMSNormBatched(hOff, 64, oOff, dim, eps, nt, rows)
							})
							require.Equal(t, 1, cmds, "add+norm should fuse into a single add_rmsnorm command")
							sum := make([]float32, n)
							sum64 := make([]float64, n)
							for i := range sum {
								sum[i] = a[i] + scaleB*b[i]
								sum64[i] = float64(a[i]) + scaleB*float64(b[i])
							}
							ktClose(t, sum64, e.Act[hOff:hOff+uint64(n)], 1e-6, 1e-6, "hidden")
							want := refRMSNorm(sum, gamma, rows, dim, eps, nt == 0, nil)
							ktClose(t, want, e.Act[oOff:oOff+uint64(n)], 1e-6, 2e-6, "normed")
						})
					}
				}
			}
		}
	})
	x := []float32{1, 2}
	gamma := []float32{10, 20}
	res := []float32{100, 200}
	cases := []struct {
		name       string
		gamma, res []float32
		gemma      bool
		want       []float32
	}{
		{"no gamma no residual", nil, nil, false, []float32{0.5, 1}},
		{"no gamma with residual", nil, res, false, []float32{100.5, 201}},
		{"gemma gamma", gamma, nil, true, []float32{5.5, 21}},
		{"gemma gamma with residual", gamma, res, true, []float32{105.5, 221}},
		{"standard gamma", gamma, nil, false, []float32{5, 20}},
		{"standard gamma with residual", gamma, res, false, []float32{105, 220}},
		{"gemma flag is ignored without gamma", nil, nil, true, []float32{0.5, 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			out := make([]float32, 2)
			rmsApply(out, x, c.gamma, c.res, 0.5, c.gemma)
			assert.Equal(t, c.want, out)
		})
	}
	t.Run("only len(x) outputs are written", func(t *testing.T) {
		out := []float32{9, 9, 9}
		rmsApply(out, x, nil, nil, 1, false)
		assert.Equal(t, []float32{1, 2, 9}, out)
	})
	t.Run("in place application is safe", func(t *testing.T) {
		buf := []float32{1, 2}
		rmsApply(buf, buf, gamma, nil, 0.5, false)
		assert.Equal(t, []float32{5, 20}, buf)
	})
	t.Run("short gamma panics", func(t *testing.T) {
		assert.Panics(t, func() { rmsApply(make([]float32, 2), x, []float32{1}, nil, 1, false) })
	})

}

func TestNormRows(t *testing.T) {
	t.Run("layernorm kernel via a compiled program", func(t *testing.T) {
		const eps = 1e-5
		for _, rows := range []int{1, 6} {
			for _, dim := range []int{5, 32, 320, 1280} {
				t.Run(fmt.Sprintf("rows=%d/dim=%d", rows, dim), func(t *testing.T) {
					n := rows * dim
					e := newKEnv(t, 2*n, 64+2*dim*4+64, 0)
					r := rand.New(rand.NewSource(int64(dim + rows)))
					in := ktRand(r, n, 3)
					for i := range in {
						in[i] += 1.5
					}
					gamma, beta := ktRand(r, dim, 1), ktRand(r, dim, 1)
					copy(e.Act, in)
					ktPutW(e, 64, gamma)
					ktPutW(e, 64+dim*4, beta)
					e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
						return p.LayerNorm(0, 64, uint64(64+dim*4), uint64(n), rows, dim, eps)
					})
					want := make([]float64, n)
					for r := 0; r < rows; r++ {
						var mean float64
						for c := 0; c < dim; c++ {
							mean += float64(in[r*dim+c])
						}
						mean /= float64(dim)
						var v float64
						for c := 0; c < dim; c++ {
							d := float64(in[r*dim+c]) - mean
							v += d * d
						}
						v /= float64(dim)
						for c := 0; c < dim; c++ {
							want[r*dim+c] = (float64(in[r*dim+c])-mean)/math.Sqrt(v+eps)*float64(gamma[c]) + float64(beta[c])
						}
					}
					ktClose(t, want, e.Act[n:2*n], 2e-6, 2e-6, "layernorm")
				})
			}
		}
	})
	withGrid := func(x uint32) *kargs {
		return &kargs{kc: &cpu.KernelCall{Name: "k", Grid: [3]uint32{x, 1, 1}}}
	}
	t.Run("grid width is the row count", func(t *testing.T) {
		assert.Equal(t, 7, normRows(withGrid(7)))
		assert.Equal(t, 2, normRows(withGrid(2)))
	})
	t.Run("zero or one wide grid is a single row", func(t *testing.T) {
		assert.Equal(t, 1, normRows(withGrid(0)))
		assert.Equal(t, 1, normRows(withGrid(1)))
	})

}

func TestRmsInvScale(t *testing.T) {
	t.Run("direct kernel edge cases", func(t *testing.T) {
		const dim, rows = 96, 3
		r := rand.New(rand.NewSource(11))
		in := ktRand(r, rows*dim, 3)
		out := make([]float32, rows*dim)
		grid, blk := [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1}

		require.NoError(t, callKernel(t, "rmsnorm_kernel", grid, blk, f32Ptr(in), nil, f32Ptr(out), uint32(dim), uint32(1), float32(0)))
		ktClose(t, refRMSNorm(in, nil, rows, dim, 1e-6, false, nil), out, 1e-6, 2e-6, "nil gamma, eps<=0")

		require.Error(t, callKernel(t, "rmsnorm_kernel", grid, blk, f32Ptr(in), nil, f32Ptr(make([]float32, dim)), uint32(dim), uint32(1), float32(1e-6)))

		gamma := ktRand(r, dim, 1)
		require.NoError(t, callKernel(t, "rmsnorm_kernel", grid, blk, f32Ptr(in), f32Ptr(gamma), f32Ptr(out), uint32(dim), uint32(0), float32(1e-6)))
		ktClose(t, refRMSNorm(in, gamma, rows, dim, 1e-6, true, nil), out, 1e-6, 2e-6, "gemma rmsnorm_kernel")

		zeros := make([]float32, dim)
		require.NoError(t, callKernel(t, "rmsnorm_kernel", [3]uint32{1, 1, 1}, blk, f32Ptr(zeros), f32Ptr(gamma), f32Ptr(out[:dim]), uint32(dim), uint32(1), float32(1e-6)))
		for i := 0; i < dim; i++ {
			require.Equal(t, float32(0), out[i])
		}
	})
	t.Run("inverse root mean square", func(t *testing.T) {
		got := rmsInvScale([]float32{3, 4}, 0.5)
		assert.InDelta(t, 1/math.Sqrt(12.5+0.5), float64(got), 1e-6)
	})
	t.Run("invalid eps falls back to 1e-6", func(t *testing.T) {
		want := 1 / math.Sqrt(12.5+1e-6)
		assert.InDelta(t, want, float64(rmsInvScale([]float32{3, 4}, 0)), 1e-6)
		assert.InDelta(t, want, float64(rmsInvScale([]float32{3, 4}, -1)), 1e-6)
		assert.InDelta(t, want, float64(rmsInvScale([]float32{3, 4}, float32(math.NaN()))), 1e-6)
	})
	t.Run("zero input scales by one over sqrt eps", func(t *testing.T) {
		assert.InDelta(t, 1000.0, float64(rmsInvScale(make([]float32, 8), 1e-6)), 1e-2)
	})
	t.Run("non finite results fall back to one", func(t *testing.T) {
		assert.Equal(t, float32(1), rmsInvScale(nil, 1e-6))
		assert.Equal(t, float32(1), rmsInvScale([]float32{float32(math.NaN()), 1}, 1e-6))
	})
	t.Run("infinite input gives a zero scale", func(t *testing.T) {
		assert.Equal(t, float32(0), rmsInvScale([]float32{float32(math.Inf(1)), 1}, 1e-6))
	})
	t.Run("scale invariance", func(t *testing.T) {
		a := rmsInvScale([]float32{1, 2, 3}, 1e-9)
		b := rmsInvScale([]float32{10, 20, 30}, 1e-9)
		assert.InDelta(t, float64(a), float64(b)*10, 1e-4)
	})

}

// BenchmarkRmsnormKernel measures the three rmsnorm forms at the hidden size
// of a decode step (5120).
func BenchmarkRmsnormKernel(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	const hidden = 5120
	x, y, w, h := ktRand(r, hidden, 2), ktRand(r, hidden, 2), ktRand(r, hidden, 1), ktRand(r, hidden, 1)
	z := make([]float32, hidden)
	b.Run("rmsnorm/5120", func(b *testing.B) {
		benchKernel(b, "rmsnorm_kernel", [3]uint32{1, 1, 1}, f32Ptr(x), f32Ptr(w), f32Ptr(z), uint32(hidden), uint32(1), float32(1e-6))
	})
	b.Run("rmsnorm_add/5120", func(b *testing.B) {
		benchKernel(b, "rmsnorm_add_kernel", [3]uint32{1, 1, 1}, f32Ptr(x), f32Ptr(w), f32Ptr(z), f32Ptr(h), uint32(hidden), uint32(1), float32(1e-6))
	})
	b.Run("add_rmsnorm/5120", func(b *testing.B) {
		benchKernel(b, "add_rmsnorm_kernel", [3]uint32{1, 1, 1}, f32Ptr(h), f32Ptr(y), f32Ptr(x), f32Ptr(w), f32Ptr(z), uint32(hidden), uint32(1), float32(1e-6), float32(1))
	})
}

func TestRmsnormGroupedKernel(t *testing.T) {
	t.Run("normalises every group on its own with its own gain", func(t *testing.T) {
		const rows, groups, dim = 2, 3, 8
		in := make([]float32, rows*groups*dim)
		gamma := make([]float32, groups*dim)
		for i := range in {
			in[i] = float32(i%7) - 3 + float32(i/dim)
		}
		for i := range gamma {
			gamma[i] = 0.1 * float32(i%5)
		}
		out := make([]float32, len(in))
		require.NoError(t, callKernel(t, "rmsnorm_grouped_kernel", [3]uint32{rows * groups, 1, 1}, g1x1,
			f32Ptr(in), f32Ptr(gamma), f32Ptr(out), dim, groups, 0, float32(1e-6)))
		for gi := 0; gi < rows*groups; gi++ {
			x := in[gi*dim : (gi+1)*dim]
			var ss float64
			for _, v := range x {
				ss += float64(v) * float64(v)
			}
			inv := 1 / math.Sqrt(ss/dim+1e-6)
			for c := 0; c < dim; c++ {
				want := float64(x[c]) * inv * (1 + float64(gamma[(gi%groups)*dim+c]))
				assert.InDelta(t, want, out[gi*dim+c], 1e-5, "group %d element %d", gi, c)
			}
		}
	})
	t.Run("a short gain errors", func(t *testing.T) {
		err := callKernel(t, "rmsnorm_grouped_kernel", [3]uint32{2, 1, 1}, g1x1, tinyBuf(8), tinyBuf(4), tinyBuf(8), 4, 2, 0, float32(1e-6))
		assert.Error(t, err)
	})
}
