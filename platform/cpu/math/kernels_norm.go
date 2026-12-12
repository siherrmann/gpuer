package math

import (
	"math"

	"github.com/siherrmann/gpuer/backend"
)

// Normalization kernels (rmsnorm.metal). One dispatch normalizes `rows` rows,
// where rows is the X extent of the launch grid (one threadgroup per row on the
// GPU). Row r of every [rows x dim] tensor starts at r*dim.
//
// normType (masked with 0xFF): 0 = Gemma RMSNorm, scale (1 + gamma); anything
// else = standard RMSNorm, scale gamma. An absent gamma means a scale of one.
// The arithmetic matches the shaders' order ((x * invScale) * scale) and
// MathEngine.RMSNorm, so an in-place dispatch (out == in) is safe: a row's sum
// of squares is reduced before any of it is overwritten.

// normRows returns the dispatch's row count from the launch grid's X
// extent, defaulting to 1.
func normRows(a *kargs) int {
	if r := int(a.kc.Grid[0]); r > 1 {
		return r
	}
	return 1
}

// rmsInvScale returns the RMS-norm inverse scale 1/sqrt(mean(x^2)+eps) for
// x, substituting a default eps if eps is non-positive or NaN and falling
// back to 1 if the result is non-finite.
func rmsInvScale(x []float32, eps float32) float32 {
	if eps <= 0 || eps != eps {
		eps = 1e-6
	}
	mean := dotF32(x, x) / float32(len(x))
	inv := float32(1.0 / math.Sqrt(float64(mean+eps)))
	if inv != inv || math.IsInf(float64(inv), 0) {
		return 1
	}
	return inv
}

// rmsApply writes out = (res +) x*inv*scale, where scale is 1 if gamma is
// nil, (1+gamma) if gemma, else gamma; res is skipped if nil.
func rmsApply(out, x, gamma, res []float32, inv float32, gemma bool) {
	n := len(x)
	out = out[:n]
	switch {
	case gamma == nil && res == nil:
		for i, v := range x {
			out[i] = v * inv
		}
	case gamma == nil:
		res = res[:n]
		for i, v := range x {
			out[i] = res[i] + v*inv
		}
	case gemma && res == nil:
		gamma = gamma[:n]
		for i, v := range x {
			out[i] = v * inv * (1 + gamma[i])
		}
	case gemma:
		gamma, res = gamma[:n], res[:n]
		for i, v := range x {
			out[i] = res[i] + v*inv*(1+gamma[i])
		}
	case res == nil:
		gamma = gamma[:n]
		for i, v := range x {
			out[i] = v * inv * gamma[i]
		}
	default:
		gamma, res = gamma[:n], res[:n]
		for i, v := range x {
			out[i] = res[i] + v*inv*gamma[i]
		}
	}
}

// rmsnormKernel is rmsnorm_kernel / rmsnorm_add_kernel:
// RMS-normalizes each row (optionally adding a residual) in place over the
// row's own reduced sum of squares.
func rmsnormKernel(a *kargs, withResidual bool) error {
	s := 3
	if withResidual {
		s = 4
	}
	dim, normType, eps := nonNeg(a.n(s)), a.un(s+1), a.fl(s+2)
	if a.err != nil {
		return a.err
	}
	rows := normRows(a)
	total := rows * dim
	in, out := f32N(a, 0, total), f32N(a, 2, total)
	gamma := f32Opt(a, 1, dim)
	var res []float32
	if withResidual {
		res = f32N(a, 3, total)
	}
	if a.err != nil {
		return a.err
	}
	gemma := normType&0xFF == 0
	parallelMACs(rows, dim*3, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			x := in[r*dim : (r+1)*dim]
			var rr []float32
			if res != nil {
				rr = res[r*dim : (r+1)*dim]
			}
			rmsApply(out[r*dim:(r+1)*dim], x, gamma, rr, rmsInvScale(x, eps), gemma)
		}
	})
	return nil
}

// rmsnormGroupedKernel is rmsnorm_grouped_kernel: RMS-normalizes every group of dim floats on its own, group g of a
// row scaled by gamma[g*dim ...]; the launch grid's X extent is rows*groups.
func rmsnormGroupedKernel(a *kargs) error {
	dim, groups, normType, eps := nonNeg(a.n(3)), nonNeg(a.n(4)), a.un(5), a.fl(6)
	if a.err != nil {
		return a.err
	}
	if groups < 1 {
		groups = 1
	}
	n := normRows(a)
	total := n * dim
	in, out := f32N(a, 0, total), f32N(a, 2, total)
	gamma := f32Opt(a, 1, groups*dim)
	if a.err != nil {
		return a.err
	}
	gemma := normType&0xFF == 0
	parallelMACs(n, dim*3, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			x := in[r*dim : (r+1)*dim]
			var g []float32
			if gamma != nil {
				g = gamma[(r%groups)*dim : (r%groups+1)*dim]
			}
			rmsApply(out[r*dim:(r+1)*dim], x, g, nil, rmsInvScale(x, eps), gemma)
		}
	})
	return nil
}

func init() {
	regKernel(backend.KERNEL_RMSNORM, func(a *kargs) error { return rmsnormKernel(a, false) })
	regKernel(backend.KERNEL_RMSNORM_GROUPED, rmsnormGroupedKernel)
	regKernel(backend.KERNEL_RMSNORM_ADD, func(a *kargs) error { return rmsnormKernel(a, true) })
	regKernel(backend.KERNEL_ADD_RMSNORM, func(a *kargs) error {
		dim, normType, eps, addScale := nonNeg(a.n(5)), a.un(6), a.fl(7), a.fl(8)
		if a.err != nil {
			return a.err
		}
		rows := normRows(a)
		total := rows * dim
		addA, addB, hidden := f32N(a, 0, total), f32N(a, 1, total), f32N(a, 2, total)
		gamma := f32Opt(a, 3, dim)
		out := f32N(a, 4, total)
		if a.err != nil {
			return a.err
		}
		gemma := normType&0xFF == 0
		parallelMACs(rows, dim*4, func(lo, hi int) {
			for r := lo; r < hi; r++ {
				h := hidden[r*dim : (r+1)*dim]
				pa, pb := addA[r*dim:(r+1)*dim], addB[r*dim:(r+1)*dim]
				for i := range h {
					h[i] = pa[i] + addScale*pb[i]
				}
				rmsApply(out[r*dim:(r+1)*dim], h, gamma, nil, rmsInvScale(h, eps), gemma)
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_LAYERNORM, func(a *kargs) error {
		dim, eps := nonNeg(a.n(4)), a.fl(5)
		if a.err != nil {
			return a.err
		}
		rows := normRows(a)
		total := rows * dim
		in, out := f32N(a, 0, total), f32N(a, 3, total)
		gamma, beta := f32Opt(a, 1, dim), f32Opt(a, 2, dim)
		if a.err != nil {
			return a.err
		}
		parallelMACs(rows, dim*3, func(lo, hi int) {
			for r := lo; r < hi; r++ {
				row, dst := in[r*dim:(r+1)*dim], out[r*dim:(r+1)*dim]
				mean, variance := meanVarF32(row)
				invStd := float32(1.0 / math.Sqrt(math.Max(0, float64(variance))+float64(eps)))
				for c, v := range row {
					val := (v - mean) * invStd
					if gamma != nil {
						val *= gamma[c]
					}
					if beta != nil {
						val += beta[c]
					}
					dst[c] = val
				}
			}
		})
		return nil
	})
}
