package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestF32Room(t *testing.T) {
	t.Run("group norm kernel via a compiled program", func(t *testing.T) {
		const eps = 1e-5
		for _, tc := range []struct {
			batch, ch, h, w, groups int
			gamma, beta, inPlace    bool
		}{
			{1, 8, 4, 4, 2, true, true, false},
			{2, 32, 8, 8, 8, true, true, false},
			{2, 32, 8, 8, 8, false, false, false},
			{1, 32, 8, 8, 32, true, false, true},
			{1, 6, 5, 3, 1, false, true, false},
			{1, 64, 32, 32, 32, true, true, false},
		} {
			t.Run(fmt.Sprintf("%+v", tc), func(t *testing.T) {
				n := tc.batch * tc.ch * tc.h * tc.w
				var al ktAlloc
				al.take(1)
				inOff, outOff := al.take(n), al.take(n)
				gOff, bOff := al.take(tc.ch), al.take(tc.ch)
				e := newKEnv(t, int(al.next), 0, 0)
				r := rand.New(rand.NewSource(int64(n)))
				in, gamma, beta := ktRand(r, n, 3), ktRand(r, tc.ch, 1), ktRand(r, tc.ch, 1)
				copy(e.Act[inOff:], in)
				copy(e.Act[gOff:], gamma)
				copy(e.Act[bOff:], beta)
				if tc.inPlace {
					outOff = inOff
				}
				if !tc.gamma {
					gOff = 0
				}
				if !tc.beta {
					bOff = 0
				}
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.GroupNorm(inOff, gOff, bOff, outOff, tc.batch, tc.ch, tc.h, tc.w, tc.groups, eps, true)
				})
				cpg, sp := tc.ch/tc.groups, tc.h*tc.w
				want := make([]float64, n)
				for b := 0; b < tc.batch; b++ {
					for g := 0; g < tc.groups; g++ {
						var mean, v float64
						for c := 0; c < cpg; c++ {
							for i := 0; i < sp; i++ {
								mean += float64(in[(b*tc.ch+g*cpg+c)*sp+i])
							}
						}
						mean /= float64(cpg * sp)
						for c := 0; c < cpg; c++ {
							for i := 0; i < sp; i++ {
								d := float64(in[(b*tc.ch+g*cpg+c)*sp+i]) - mean
								v += d * d
							}
						}
						v /= float64(cpg * sp)
						for c := 0; c < cpg; c++ {
							ch := g*cpg + c
							gv, bv := 1.0, 0.0
							if tc.gamma {
								gv = float64(gamma[ch])
							}
							if tc.beta {
								bv = float64(beta[ch])
							}
							for i := 0; i < sp; i++ {
								idx := (b*tc.ch+ch)*sp + i
								want[idx] = (float64(in[idx])-mean)/math.Sqrt(v+eps)*gv + bv
							}
						}
					}
				}
				ktClose(t, want, e.Act[outOff:outOff+uint64(n)], 3e-5, 3e-5, "groupnorm")
			})
		}
	})
	t.Run("nearest upsample and nchw bias kernels via a compiled program", func(t *testing.T) {
		const batch, ch, h, w, sf = 2, 3, 5, 4, 2
		inN, outN := batch*ch*h*w, batch*ch*h*w*sf*sf
		var al ktAlloc
		al.take(1)
		inOff, upOff, biasOff, outOff := al.take(inN), al.take(outN), al.take(ch), al.take(outN)
		e := newKEnv(t, int(al.next), 0, 0)
		r := rand.New(rand.NewSource(3))
		in, bias := ktRand(r, inN, 2), ktRand(r, ch, 2)
		copy(e.Act[inOff:], in)
		copy(e.Act[biasOff:], bias)
		e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.NearestUpsample2D(inOff, upOff, batch, ch, h, w, sf).
				BiasAddNCHW(upOff, biasOff, outOff, batch, ch, h*sf*w*sf, true)
		})
		for b := 0; b < batch; b++ {
			for c := 0; c < ch; c++ {
				for y := 0; y < h*sf; y++ {
					for x := 0; x < w*sf; x++ {
						up := in[((b*ch+c)*h+y/sf)*w+x/sf]
						require.Equal(t, up, e.Act[int(upOff)+((b*ch+c)*h*sf+y)*w*sf+x])
						require.Equal(t, up+bias[c], e.Act[int(outOff)+((b*ch+c)*h*sf+y)*w*sf+x])
					}
				}
			}
		}
	})
	t.Run("cfg guidance and rescale kernels via a compiled program", func(t *testing.T) {
		for _, n := range []int{5, 4 * 64 * 64, 4099} {
			for _, rf := range []float32{0, 0.7, 1} {
				for _, degenerate := range []bool{false, true} {
					t.Run(fmt.Sprintf("n=%d/rf=%v/degenerate=%v", n, rf, degenerate), func(t *testing.T) {
						e := newKEnv(t, 3*n, 0, 0)
						r := rand.New(rand.NewSource(int64(n)))
						cond, uncond := ktRand(r, n, 3), ktRand(r, n, 3)
						if degenerate {
							copy(uncond, cond)
						}
						copy(e.Act, cond)
						copy(e.Act[n:], uncond)
						const scale = 7.5
						e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
							p = p.CFGGuidance(0, uint64(n), uint64(2*n), n, scale)
							if rf > 0 {
								p = p.CFGRescale(0, uint64(2*n), n, rf)
							}
							return p
						})
						guided := make([]float64, n)
						for i := range guided {
							guided[i] = float64(uncond[i]) + scale*(float64(cond[i])-float64(uncond[i]))
						}
						want := guided
						if rf > 0 {
							var mc, mg float64
							for i := range guided {
								mc += float64(cond[i])
								mg += guided[i]
							}
							mc, mg = mc/float64(n), mg/float64(n)
							var vc, vg float64
							for i := range guided {
								vc += (float64(cond[i]) - mc) * (float64(cond[i]) - mc)
								vg += (guided[i] - mg) * (guided[i] - mg)
							}
							sc, sg := math.Sqrt(vc/float64(n)), math.Sqrt(vg/float64(n))
							ratio := 1.0
							if sg > 1e-8 {
								ratio = sc / sg
							}
							factor := float64(rf)*ratio + (1 - float64(rf))
							want = make([]float64, n)
							for i := range want {
								want[i] = guided[i] * factor
							}
						}
						ktClose(t, want, e.Act[2*n:3*n], 1e-5, 1e-5, "cfg")
					})
				}
			}
		}
	})
	t.Run("concat dual embedding kernel via a compiled program", func(t *testing.T) {
		const ctx, d1, d2 = 7, 5, 3
		e := newKEnv(t, ctx*(d1+d2)+ctx*d1+ctx*d2, 0, 0)
		r := rand.New(rand.NewSource(9))
		a, b := ktRand(r, ctx*d1, 1), ktRand(r, ctx*d2, 1)
		copy(e.Act, a)
		copy(e.Act[ctx*d1:], b)
		outOff := uint64(ctx*d1 + ctx*d2)
		e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.ConcatDualEmb(0, uint64(ctx*d1), outOff, ctx, d1, d2)
		})
		for tk := 0; tk < ctx; tk++ {
			for c := 0; c < d1+d2; c++ {
				var want float32
				if c < d1 {
					want = a[tk*d1+c]
				} else {
					want = b[tk*d2+c-d1]
				}
				require.Equal(t, want, e.Act[int(outOff)+tk*(d1+d2)+c])
			}
		}
	})
	t.Run("cfg rescale with a degenerate standard deviation", func(t *testing.T) {
		const n = 4096
		cond := ktRand(rand.New(rand.NewSource(2)), n, 3)
		out := make([]float32, n)
		for i := range out {
			out[i] = 2.5
		}
		require.NoError(t, callKernel(t, "cfg_rescale_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(cond), f32Ptr(out), int32(n), float32(0.7)))
		for i := range out {
			require.Equal(t, float32(2.5), out[i])
		}
	})
	t.Run("views the first n floats", func(t *testing.T) {
		a := newArgs(devF([]float32{1, 2, 3}))
		assert.Equal(t, []float32{1, 2}, f32Room(a, 0, 2))
	})
	t.Run("non-positive n yields nil", func(t *testing.T) {
		a := newArgs(devF([]float32{1}))
		assert.Nil(t, f32Room(a, 0, 0))
		assert.Nil(t, f32Room(a, 0, -1))
	})
	t.Run("short buffer yields nil without recording an error", func(t *testing.T) {
		a := newArgs(devF([]float32{1}))
		assert.Nil(t, f32Room(a, 0, 2))
		assert.NoError(t, a.err)
	})
	t.Run("missing nil and scalar arguments yield nil without an error", func(t *testing.T) {
		assert.Nil(t, f32Room(newArgs(), 0, 1))
		assert.Nil(t, f32Room(newArgs(nil), 0, 1))
		a := newArgs(int32(4))
		assert.Nil(t, f32Room(a, 0, 1))
		assert.NoError(t, a.err)
	})
	t.Run("unregistered kernels reject bad group norm groups", func(t *testing.T) {
		err := callKernel(t, "groupnorm_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(make([]float32, 4)), nil, nil, f32Ptr(make([]float32, 4)),
			int32(1), int32(2), int32(1), int32(2), int32(0), float32(1e-5), int32(0), int32(0))
		assert.ErrorContains(t, err, "numGroups")
	})
	t.Run("nearest upsample rejects a zero scale factor", func(t *testing.T) {
		err := callKernel(t, "nearest_upsample2d_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)), int32(1), int32(1), int32(2), int32(2), int32(0))
		assert.ErrorContains(t, err, "scaleFactor")
	})
	t.Run("short kernel buffers are reported", func(t *testing.T) {
		err := callKernel(t, "cfg_guidance_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)), int32(4), float32(2))
		assert.Error(t, err)
	})

}

func TestKargs_convGeom(t *testing.T) {
	t.Run("conv2d kernel via a compiled program", func(t *testing.T) {
		for _, c := range convCases {
			for _, inW := range []bool{false, true} {
				t.Run(fmt.Sprintf("%+v/weightsInW=%v", c, inW), func(t *testing.T) {
					inN := c.batch * c.inC * c.inH * c.inW
					wN := c.outC * c.inC * c.kH * c.kW
					outH, outW := (c.inH-c.kH+2*c.pH)/c.sH+1, (c.inW-c.kW+2*c.pW)/c.sW+1
					outN := c.batch * c.outC * outH * outW
					var al ktAlloc
					al.take(1)
					inOff, outOff := al.take(inN), al.take(outN)
					wOff, bOff := al.take(wN), al.take(c.outC)
					e := newKEnv(t, int(al.next), (wN+c.outC)*4+128, 0)
					r := rand.New(rand.NewSource(int64(inN + wN)))
					in, w, bias := ktRand(r, inN, 1), ktRand(r, wN, 0.5), ktRand(r, c.outC, 1)
					copy(e.Act[inOff:], in)
					wArg, bArg := wOff, bOff
					if inW {
						ktPutW(e, 64, w)
						ktPutW(e, 64+wN*4, bias)
						wArg, bArg = 64, uint64(64+wN*4)
					} else {
						copy(e.Act[wOff:], w)
						copy(e.Act[bOff:], bias)
					}
					e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
						return p.Conv2D(inOff, wArg, bArg, outOff, c.batch, c.inC, c.outC, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW, !inW)
					})
					want := refConv2D(f64s(in), f64s(w), f64s(bias), c.batch, c.inC, c.outC, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW)
					ktClose(t, want, e.Act[outOff:outOff+uint64(outN)], 2e-5, 2e-5, "conv2d")
				})
			}
		}
	})
	t.Run("conv transpose 2d kernel via a compiled program", func(t *testing.T) {
		for _, c := range []convCase{
			{1, 2, 3, 4, 4, 2, 2, 2, 2, 0, 0},
			{1, 3, 5, 6, 5, 3, 3, 1, 1, 1, 1},
			{2, 4, 3, 5, 5, 4, 4, 2, 2, 1, 1},
			{1, 4, 4, 8, 8, 3, 3, 3, 2, 1, 0},
		} {
			t.Run(fmt.Sprintf("%+v", c), func(t *testing.T) {
				inN := c.batch * c.inC * c.inH * c.inW
				wN := c.inC * c.outC * c.kH * c.kW
				outH, outW := (c.inH-1)*c.sH-2*c.pH+c.kH, (c.inW-1)*c.sW-2*c.pW+c.kW
				outN := c.batch * c.outC * outH * outW
				var al ktAlloc
				al.take(1)
				inOff, outOff := al.take(inN), al.take(outN)
				wOff, bOff := al.take(wN), al.take(c.outC)
				e := newKEnv(t, int(al.next), 0, 0)
				r := rand.New(rand.NewSource(int64(inN + wN)))
				in, w, bias := ktRand(r, inN, 1), ktRand(r, wN, 0.5), ktRand(r, c.outC, 1)
				copy(e.Act[inOff:], in)
				copy(e.Act[wOff:], w)
				copy(e.Act[bOff:], bias)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.ConvTranspose2D(inOff, wOff, bOff, outOff, c.batch, c.inC, c.outC, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW, true)
				})
				want := refConvT2D(f64s(in), f64s(w), f64s(bias), c.batch, c.inC, c.outC, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW)
				ktClose(t, want, e.Act[outOff:outOff+uint64(outN)], 2e-5, 2e-5, "conv_transpose2d")
			})
		}
	})
	t.Run("pool2d kernel via a compiled program", func(t *testing.T) {
		for _, c := range []convCase{
			{1, 2, 0, 6, 6, 2, 2, 2, 2, 0, 0},
			{2, 3, 0, 7, 9, 3, 3, 2, 2, 1, 1},
			{1, 4, 0, 8, 8, 3, 3, 1, 1, 1, 1},
		} {
			for _, isMax := range []bool{true, false} {
				t.Run(fmt.Sprintf("%+v/max=%v", c, isMax), func(t *testing.T) {
					inN := c.batch * c.inC * c.inH * c.inW
					outH, outW := (c.inH-c.kH+2*c.pH)/c.sH+1, (c.inW-c.kW+2*c.pW)/c.sW+1
					outN := c.batch * c.inC * outH * outW
					e := newKEnv(t, inN+outN, 0, 0)
					in := ktRand(rand.New(rand.NewSource(int64(inN))), inN, 4)
					copy(e.Act, in)
					e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
						return p.Pool2D(0, uint64(inN), c.batch, c.inC, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW, isMax)
					})
					want := make([]float64, outN)
					for pl := 0; pl < c.batch*c.inC; pl++ {
						for oh := 0; oh < outH; oh++ {
							for ow := 0; ow < outW; ow++ {
								best, sum, cnt := math.Inf(-1), 0.0, 0
								for kh := 0; kh < c.kH; kh++ {
									for kw := 0; kw < c.kW; kw++ {
										ih, iw := oh*c.sH-c.pH+kh, ow*c.sW-c.pW+kw
										if ih < 0 || ih >= c.inH || iw < 0 || iw >= c.inW {
											continue
										}
										v := float64(in[(pl*c.inH+ih)*c.inW+iw])
										best = math.Max(best, v)
										sum += v
										cnt++
									}
								}
								if isMax {
									want[(pl*outH+oh)*outW+ow] = best
								} else {
									want[(pl*outH+oh)*outW+ow] = sum / float64(cnt)
								}
							}
						}
					}
					ktClose(t, want, e.Act[inN:inN+outN], 1e-6, 1e-6, "pool2d")
				})
			}
		}
	})
	t.Run("with output channels", func(t *testing.T) {
		a := newArgs(int32(1), int32(2), int32(3), int32(4), int32(5), int32(6), int32(7), int32(8), int32(9), int32(10), int32(11))
		g := a.convGeom(0, true)
		assert.Equal(t, convGeom{batch: 1, inC: 2, outC: 3, inH: 4, inW: 5, kH: 6, kW: 7, sH: 8, sW: 9, pH: 10, pW: 11}, g)
		assert.NoError(t, a.err)
	})
	t.Run("without output channels", func(t *testing.T) {
		a := newArgs(int32(1), int32(2), int32(4), int32(5), int32(6), int32(7), int32(8), int32(9), int32(10), int32(11))
		g := a.convGeom(0, false)
		assert.Equal(t, convGeom{batch: 1, inC: 2, inH: 4, inW: 5, kH: 6, kW: 7, sH: 8, sW: 9, pH: 10, pW: 11}, g)
	})
	t.Run("first offset skips leading arguments", func(t *testing.T) {
		a := newArgs(devF([]float32{1}), devF([]float32{1}), int32(1), int32(2), int32(3), int32(4), int32(5), int32(6), int32(7), int32(8), int32(9), int32(10), int32(11))
		g := a.convGeom(2, true)
		assert.Equal(t, 1, g.batch)
		assert.Equal(t, 11, g.pW)
	})
	t.Run("missing arguments record an error", func(t *testing.T) {
		a := newArgs(int32(1), int32(2))
		a.convGeom(0, true)
		assert.Error(t, a.err)
	})

}

func TestI32N(t *testing.T) {
	t.Run("euler schedule kernel via a compiled program", func(t *testing.T) {
		for _, tc := range []struct{ train, steps int }{{1000, 20}, {1000, 1}, {1000, 50}, {100, 7}, {1, 3}} {
			t.Run(fmt.Sprintf("%+v", tc), func(t *testing.T) {
				steps := tc.steps
				e := newKEnv(t, 5*steps+8, 0, 0)
				const bs, be = 0.00085, 0.012
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.ComputeEulerSchedule(0, uint64(steps), uint64(2*steps), uint64(3*steps), uint64(4*steps), tc.train, steps, bs, be)
				})
				cum := make([]float64, tc.train)
				sig := make([]float64, tc.train)
				prod := 1.0
				for k := 0; k < tc.train; k++ {
					f := 0.0
					if tc.train > 1 {
						f = float64(k) / float64(tc.train-1)
					}
					sb := math.Sqrt(bs) + f*(math.Sqrt(be)-math.Sqrt(bs))
					prod *= 1 - sb*sb
					cum[k] = prod
					sig[k] = math.Sqrt((1 - prod) / prod)
				}
				sigmas := make([]float64, steps+1)
				for i := 0; i < steps; i++ {
					tF := float64(tc.train - 1)
					if steps > 1 {
						tF -= float64(i) * float64(tc.train-1) / float64(steps-1)
					}
					tInt := int(math.Round(tF))
					require.Equal(t, int32(tInt), int32(math.Float32bits(e.Act[i])), "timestep %d", i)
					lo, hi := int(math.Floor(tF)), min(int(math.Ceil(tF)), tc.train-1)
					w := tF - float64(lo)
					sigmas[i] = sig[lo]*(1-w) + sig[hi]*w
					require.InDelta(t, sigmas[i], float64(e.Act[steps+i]), 1e-4*math.Max(1, sigmas[i]), "sigma %d", i)
					require.InDelta(t, math.Sqrt(1-cum[tInt]), float64(e.Act[3*steps+i]), 1e-5, "sqrt(1-alpha) %d", i)
					require.InDelta(t, math.Sqrt(cum[tInt]), float64(e.Act[4*steps+i]), 1e-5, "sqrt(alpha) %d", i)
				}
				for i := 0; i < steps; i++ {
					require.InDelta(t, sigmas[i+1]-sigmas[i], float64(e.Act[2*steps+i]), 1e-4*math.Max(1, math.Abs(sigmas[i+1]-sigmas[i])), "dt %d", i)
				}
			})
		}
	})
	t.Run("views the first n words as int32", func(t *testing.T) {
		a := newArgs(i32Ptr([]int32{-3, 7, 9}))
		assert.Equal(t, []int32{-3, 7}, i32N(a, 0, 2))
		assert.NoError(t, a.err)
	})
	t.Run("non-positive n yields nil", func(t *testing.T) {
		a := newArgs(i32Ptr([]int32{1}))
		assert.Nil(t, i32N(a, 0, 0))
		assert.Nil(t, i32N(a, 0, -4))
	})
	t.Run("buffer shorter than n records an error", func(t *testing.T) {
		a := newArgs(i32Ptr([]int32{1}))
		assert.Nil(t, i32N(a, 0, 3))
		assert.ErrorContains(t, a.err, "need 3")
	})
	t.Run("nil and missing arguments record an error", func(t *testing.T) {
		a := newArgs(nil)
		assert.Nil(t, i32N(a, 0, 1))
		assert.Error(t, a.err)
		b := newArgs()
		assert.Nil(t, i32N(b, 0, 1))
		assert.Error(t, b.err)
	})

}

func TestTapRange(t *testing.T) {
	cases := []struct {
		name                        string
		tap, stride, pad, inW, outW int
		wantLo, wantHi              int
	}{
		{"unpadded unit stride covers every output", 0, 1, 0, 5, 4, 0, 4},
		{"left padding skips the first outputs", 0, 1, 1, 5, 5, 1, 5},
		{"right tap reaches fewer outputs", 2, 1, 0, 5, 4, 0, 3},
		{"stride two with padding", 0, 2, 1, 5, 3, 1, 3},
		{"tap beyond the input", 5, 1, 0, 1, 3, 0, 0},
		{"padding larger than the output clamps lo", 0, 1, 10, 2, 3, 3, 3},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			lo, hi := tapRange(c.tap, c.stride, c.pad, c.inW, c.outW)
			assert.Equal(t, c.wantLo, lo, "lo")
			assert.Equal(t, c.wantHi, hi, "hi")
		})
	}
	t.Run("range always selects in-bounds input columns", func(t *testing.T) {
		for _, stride := range []int{1, 2, 3} {
			for _, pad := range []int{0, 1, 2} {
				for tap := 0; tap < 4; tap++ {
					const inW = 9
					outW := (inW-4+2*pad)/stride + 1
					lo, hi := tapRange(tap, stride, pad, inW, outW)
					for ow := 0; ow < outW; ow++ {
						col := ow*stride - pad + tap
						inside := col >= 0 && col < inW
						assert.Equal(t, inside, ow >= lo && ow < hi, "stride=%d pad=%d tap=%d ow=%d", stride, pad, tap, ow)
					}
				}
			}
		}
	})

}
