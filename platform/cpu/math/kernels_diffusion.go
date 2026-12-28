package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

// Diffusion / vision kernels (nn.metal, attention.metal): NCHW group norm,
// convolutions, pooling, upsampling, classifier-free guidance, the Euler
// scheduler setup and spatial cross-attention.
//
// Each output element is accumulated in the same order MathEngine's reference
// implementation uses (bias first, then input channel, kernel row, kernel
// column), so a compiled program and a direct MathEngine call agree bit for bit
// while the work is spread over the worker pool. All shapes come from scalar
// arguments; buffer view sizes are not trusted (see f32N).

// i32N is f32N reinterpreted as a []int32 of n elements.
func i32N(a *kargs, i, n int) []int32 {
	f := f32N(a, i, n)
	if f == nil {
		return nil
	}
	return membytes.As[int32](membytes.Of(f))[:n]
}

// f32Room returns argument i's buffer as a []float32 of exactly n elements,
// or nil if the buffer is missing or holds fewer than n elements.
func f32Room(a *kargs, i, n int) []float32 {
	p, err := a.kc.Buf(i)
	if err != nil || p == nil {
		return nil
	}
	b := p.Bytes()
	if len(b) < n*4 || n <= 0 {
		return nil
	}
	return membytes.As[float32](b)[:n]
}

// convGeom is the geometry shared by conv2d / conv_transpose2d / pool2d.
type convGeom struct {
	batch, inC, outC, inH, inW, kH, kW, sH, sW, pH, pW int
}

func (a *kargs) convGeom(first int, hasOutC bool) convGeom {
	g := convGeom{batch: a.n(first), inC: a.n(first + 1)}
	k := first + 2
	if hasOutC {
		g.outC = a.n(k)
		k++
	}
	g.inH, g.inW, g.kH, g.kW = a.n(k), a.n(k+1), a.n(k+2), a.n(k+3)
	g.sH, g.sW, g.pH, g.pW = a.n(k+4), a.n(k+5), a.n(k+6), a.n(k+7)
	return g
}

// tapRange returns the [lo, hi) range of output positions along one spatial
// axis for which kernel tap `tap` lands inside the (padded) input of width
// inW at the given stride/pad, clamped to outW.
func tapRange(tap, stride, pad, inW, outW int) (lo, hi int) {
	if n := pad - tap; n > 0 {
		lo = (n + stride - 1) / stride
	}
	num := inW - 1 + pad - tap
	if num < 0 {
		return 0, 0
	}
	hi = min(num/stride+1, outW)
	if lo > hi {
		lo = hi
	}
	return lo, hi
}

func init() {
	regKernel(backend.KERNEL_GROUPNORM, func(a *kargs) error {
		batch, ch, h, w := nonNeg(a.n(4)), nonNeg(a.n(5)), nonNeg(a.n(6)), nonNeg(a.n(7))
		groups, eps := a.n(8), a.fl(9)
		hasGamma, hasBeta := a.n(10) != 0, a.n(11) != 0
		if a.err != nil {
			return a.err
		}
		if groups < 1 {
			return fmt.Errorf("groupnorm_kernel: numGroups %d", groups)
		}
		total := batch * ch * h * w
		in, out := f32N(a, 0, total), f32N(a, 3, total)
		var gamma, beta []float32
		if hasGamma {
			gamma = f32N(a, 1, ch)
		}
		if hasBeta {
			beta = f32N(a, 2, ch)
		}
		if a.err != nil {
			return a.err
		}
		spatial := h * w
		cpg := max(1, ch/groups)
		gsize := cpg * spatial
		parallelMACs(batch*groups, gsize*3, func(lo, hi int) {
			for u := lo; u < hi; u++ {
				b, g := u/groups, u%groups
				off := (b*ch + g*cpg) * spatial
				if off+gsize > total {
					continue
				}
				grp := in[off : off+gsize]
				mean, variance := meanVarF32(grp)
				invStd := float32(1.0 / math.Sqrt(math.Max(0, float64(variance))+float64(eps)))
				for c := 0; c < cpg; c++ {
					cIdx := g*cpg + c
					gv, bv := float32(1), float32(0)
					if gamma != nil && cIdx < len(gamma) {
						gv = gamma[cIdx]
					}
					if beta != nil && cIdx < len(beta) {
						bv = beta[cIdx]
					}
					src := in[off+c*spatial : off+(c+1)*spatial]
					dst := out[off+c*spatial : off+(c+1)*spatial]
					for i, v := range src {
						dst[i] = (v-mean)*invStd*gv + bv
					}
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_NEAREST_UPSAMPLE2D, func(a *kargs) error {
		batch, ch, inH, inW, sf := nonNeg(a.n(2)), nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5)), a.n(6)
		if a.err != nil {
			return a.err
		}
		if sf < 1 {
			return fmt.Errorf("nearest_upsample2d_kernel: scaleFactor %d", sf)
		}
		outH, outW := inH*sf, inW*sf
		in, out := f32N(a, 0, batch*ch*inH*inW), f32N(a, 1, batch*ch*outH*outW)
		if a.err != nil {
			return a.err
		}
		parallelFor(batch*ch*outH, max(1, GRAIN_STREAM/max(outW, 1)), func(lo, hi int) {
			for u := lo; u < hi; u++ {
				y, plane := u%outH, u/outH
				src := in[plane*inH*inW+min(y/sf, inH-1)*inW:][:inW]
				dst := out[u*outW : (u+1)*outW]
				for x := range dst {
					dst[x] = src[min(x/sf, inW-1)]
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_CONV2D, func(a *kargs) error {
		g := a.convGeom(4, true)
		if a.err != nil {
			return a.err
		}
		if g.sH <= 0 || g.sW <= 0 || g.kH <= 0 || g.kW <= 0 {
			return fmt.Errorf("conv2d_kernel: degenerate geometry k=%dx%d s=%dx%d", g.kH, g.kW, g.sH, g.sW)
		}
		outH := (g.inH-g.kH+2*g.pH)/g.sH + 1
		outW := (g.inW-g.kW+2*g.pW)/g.sW + 1
		if outH <= 0 || outW <= 0 || g.batch <= 0 || g.outC <= 0 {
			return nil
		}
		in := f32N(a, 0, g.batch*g.inC*g.inH*g.inW)
		wt := f32N(a, 1, g.outC*g.inC*g.kH*g.kW)
		bias := f32Opt(a, 2, g.outC)
		out := f32N(a, 3, g.batch*g.outC*outH*outW)
		if a.err != nil {
			return a.err
		}
		parallelMACs(g.batch*g.outC*outH, outW*g.inC*g.kH*g.kW, func(lo, hi int) {
			for u := lo; u < hi; u++ {
				oh, oc, b := u%outH, (u/outH)%g.outC, u/(outH*g.outC)
				orow := out[u*outW : (u+1)*outW]
				var bv float32
				if bias != nil {
					bv = bias[oc]
				}
				for i := range orow {
					orow[i] = bv
				}
				for ic := 0; ic < g.inC; ic++ {
					plane := in[(b*g.inC+ic)*g.inH*g.inW:]
					wbase := (oc*g.inC + ic) * g.kH * g.kW
					for kh := 0; kh < g.kH; kh++ {
						ih := oh*g.sH - g.pH + kh
						if ih < 0 || ih >= g.inH {
							continue
						}
						irow := plane[ih*g.inW : (ih+1)*g.inW]
						for kw := 0; kw < g.kW; kw++ {
							wv := wt[wbase+kh*g.kW+kw]
							lo, hi := tapRange(kw, g.sW, g.pW, g.inW, outW)
							if lo >= hi {
								continue
							}
							if g.sW == 1 {
								src := irow[lo-g.pW+kw : hi-g.pW+kw]
								dst := orow[lo:hi]
								for i, v := range src {
									dst[i] += v * wv
								}
								continue
							}
							for ow := lo; ow < hi; ow++ {
								orow[ow] += irow[ow*g.sW-g.pW+kw] * wv
							}
						}
					}
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_CONV_TRANSPOSE2D, func(a *kargs) error {
		g := a.convGeom(4, true)
		if a.err != nil {
			return a.err
		}
		if g.sH <= 0 || g.sW <= 0 || g.kH <= 0 || g.kW <= 0 {
			return fmt.Errorf("conv_transpose2d_kernel: degenerate geometry k=%dx%d s=%dx%d", g.kH, g.kW, g.sH, g.sW)
		}
		outH := (g.inH-1)*g.sH - 2*g.pH + g.kH
		outW := (g.inW-1)*g.sW - 2*g.pW + g.kW
		if outH <= 0 || outW <= 0 || g.batch <= 0 || g.outC <= 0 {
			return nil
		}
		in := f32N(a, 0, g.batch*g.inC*g.inH*g.inW)
		wt := f32N(a, 1, g.inC*g.outC*g.kH*g.kW)
		bias := f32Opt(a, 2, g.outC)
		out := f32N(a, 3, g.batch*g.outC*outH*outW)
		if a.err != nil {
			return a.err
		}
		parallelMACs(g.batch*g.outC*outH, outW*g.inC*g.kH*g.kW/(g.sH*g.sW)+1, func(lo, hi int) {
			for u := lo; u < hi; u++ {
				oh, oc, b := u%outH, (u/outH)%g.outC, u/(outH*g.outC)
				orow := out[u*outW : (u+1)*outW]
				var bv float32
				if bias != nil {
					bv = bias[oc]
				}
				for i := range orow {
					orow[i] = bv
				}
				for ic := 0; ic < g.inC; ic++ {
					plane := in[(b*g.inC+ic)*g.inH*g.inW:]
					wbase := (ic*g.outC + oc) * g.kH * g.kW
					for ih := 0; ih < g.inH; ih++ {
						kh := oh + g.pH - ih*g.sH
						if kh < 0 || kh >= g.kH {
							continue
						}
						irow := plane[ih*g.inW : (ih+1)*g.inW]
						wrow := wt[wbase+kh*g.kW : wbase+(kh+1)*g.kW]
						for iw, v := range irow {
							ox0 := iw*g.sW - g.pW
							for kw, wv := range wrow {
								if ox := ox0 + kw; ox >= 0 && ox < outW {
									orow[ox] += v * wv
								}
							}
						}
					}
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_POOL2D, func(a *kargs) error {
		g := a.convGeom(2, false)
		isMax := a.n(12) != 0
		if a.err != nil {
			return a.err
		}
		if g.sH <= 0 || g.sW <= 0 || g.kH <= 0 || g.kW <= 0 {
			return fmt.Errorf("pool2d_kernel: degenerate geometry k=%dx%d s=%dx%d", g.kH, g.kW, g.sH, g.sW)
		}
		outH := (g.inH-g.kH+2*g.pH)/g.sH + 1
		outW := (g.inW-g.kW+2*g.pW)/g.sW + 1
		if outH <= 0 || outW <= 0 || g.batch <= 0 || g.inC <= 0 {
			return nil
		}
		planes := g.batch * g.inC
		in := f32N(a, 0, planes*g.inH*g.inW)
		out := f32N(a, 1, planes*outH*outW)
		if a.err != nil {
			return a.err
		}
		parallelMACs(planes*outH, outW*g.kH*g.kW, func(lo, hi int) {
			for u := lo; u < hi; u++ {
				oh, plane := u%outH, u/outH
				src := in[plane*g.inH*g.inW : (plane+1)*g.inH*g.inW]
				orow := out[u*outW : (u+1)*outW]
				for ow := range orow {
					val := float32(0)
					if isMax {
						val = -1e30
					}
					count := 0
					for kh := 0; kh < g.kH; kh++ {
						ih := oh*g.sH - g.pH + kh
						if ih < 0 || ih >= g.inH {
							continue
						}
						for kw := 0; kw < g.kW; kw++ {
							iw := ow*g.sW - g.pW + kw
							if iw < 0 || iw >= g.inW {
								continue
							}
							v := src[ih*g.inW+iw]
							if isMax {
								if v > val {
									val = v
								}
							} else {
								val += v
								count++
							}
						}
					}
					if !isMax && count > 0 {
						val /= float32(count)
					}
					orow[ow] = val
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_CFG_GUIDANCE, func(a *kargs) error {
		n, scale := nonNeg(a.n(3)), a.fl(4)
		cond, uncond, out := f32N(a, 0, n), f32N(a, 1, n), f32N(a, 2, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
			cs, us, os := cond[lo:hi], uncond[lo:hi], out[lo:hi]
			for i := range os {
				os[i] = us[i] + scale*(cs[i]-us[i])
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_CFG_RESCALE, func(a *kargs) error {
		n, rf := nonNeg(a.n(2)), a.fl(3)
		cond, out := f32N(a, 0, n), f32N(a, 1, n)
		if a.err != nil {
			return a.err
		}
		if n == 0 {
			return nil
		}
		var sumC, sumO float64
		for i := 0; i < n; i++ {
			sumC += float64(cond[i])
			sumO += float64(out[i])
		}
		meanC, meanO := sumC/float64(n), sumO/float64(n)
		var sqC, sqO float64
		for i := 0; i < n; i++ {
			dc, do := float64(cond[i])-meanC, float64(out[i])-meanO
			sqC += dc * dc
			sqO += do * do
		}
		stdC := float32(math.Sqrt(sqC / float64(n)))
		stdO := float32(math.Sqrt(sqO / float64(n)))
		ratio := float32(1)
		if stdO > 1e-8 {
			ratio = stdC / stdO
		}
		factor := rf*ratio + (1 - rf)
		parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
			os := out[lo:hi]
			for i := range os {
				os[i] *= factor
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_CONCAT_DUAL_EMB, func(a *kargs) error {
		ctx, d1, d2 := nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5))
		if a.err != nil {
			return a.err
		}
		e1, e2, out := f32N(a, 0, ctx*d1), f32N(a, 1, ctx*d2), f32N(a, 2, ctx*(d1+d2))
		if a.err != nil {
			return a.err
		}
		parallelFor(ctx, max(1, GRAIN_STREAM/max(d1+d2, 1)), func(lo, hi int) {
			for t := lo; t < hi; t++ {
				o := out[t*(d1+d2) : (t+1)*(d1+d2)]
				copy(o[:d1], e1[t*d1:(t+1)*d1])
				copy(o[d1:], e2[t*d2:(t+1)*d2])
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_BIAS_ADD_NCHW, func(a *kargs) error {
		batch, ch, sp := nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5))
		if a.err != nil {
			return a.err
		}
		total := batch * ch * sp
		in, bias, out := f32N(a, 0, total), f32N(a, 1, ch), f32N(a, 2, total)
		if a.err != nil {
			return a.err
		}
		parallelFor(batch*ch, max(1, GRAIN_STREAM/max(sp, 1)), func(lo, hi int) {
			for p := lo; p < hi; p++ {
				bv := bias[p%ch]
				src, dst := in[p*sp:(p+1)*sp], out[p*sp:(p+1)*sp]
				for i, v := range src {
					dst[i] = v + bv
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_EULER_SCHEDULE, func(a *kargs) error {
		nTrain, steps, bStart, bEnd := a.n(5), a.n(6), a.fl(7), a.fl(8)
		if a.err != nil {
			return a.err
		}
		if nTrain <= 0 || steps <= 0 {
			return nil
		}
		var tsOut []int32
		if a.has(0) {
			tsOut = i32N(a, 0, steps)
		}
		sigOut, dtOut := f32Opt(a, 1, steps), f32Opt(a, 2, steps)
		sq1m, sqa := f32Opt(a, 3, steps), f32Opt(a, 4, steps)
		if a.err != nil {
			return a.err
		}
		sqrtBS, sqrtBE := math.Sqrt(float64(bStart)), math.Sqrt(float64(bEnd))
		invTrain := 0.0
		if nTrain > 1 {
			invTrain = 1 / float64(nTrain-1)
		}
		alphasCum := make([]float32, nTrain)
		allSigmas := make([]float32, nTrain)
		prod := 1.0
		for k := 0; k < nTrain; k++ {
			sb := sqrtBS + float64(k)*invTrain*(sqrtBE-sqrtBS)
			prod *= 1.0 - sb*sb
			alphasCum[k] = float32(prod)
			allSigmas[k] = float32(math.Sqrt((1.0 - prod) / prod))
		}
		sigmas := make([]float32, steps+1)
		for i := 0; i < steps; i++ {
			tF := float64(nTrain - 1)
			if steps > 1 {
				tF -= float64(i) * float64(nTrain-1) / float64(steps-1)
			}
			tInt := min(max(int(math.Round(tF)), 0), nTrain-1)
			if tsOut != nil {
				tsOut[i] = intconv.To[int32](tInt)
			}
			lo := max(int(math.Floor(tF)), 0)
			hi := min(int(math.Ceil(tF)), nTrain-1)
			w := float32(tF - float64(lo))
			s := allSigmas[lo]*(1.0-w) + allSigmas[hi]*w
			sigmas[i] = s
			if sigOut != nil {
				sigOut[i] = s
			}
			ac := alphasCum[tInt]
			if sq1m != nil {
				sq1m[i] = float32(math.Sqrt(float64(1.0 - ac)))
			}
			if sqa != nil {
				sqa[i] = float32(math.Sqrt(float64(ac)))
			}
		}
		if sigOut != nil {
			if full := f32Room(a, 1, steps+1); full != nil {
				full[steps] = 0
			}
		}
		if dtOut != nil {
			for i := 0; i < steps; i++ {
				dtOut[i] = sigmas[i+1] - sigmas[i]
			}
		}
		return nil
	})

}
