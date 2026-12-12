package math

import (
	"fmt"
	stdmath "math"

	"github.com/siherrmann/gpuer/backend"
)

func init() {
	regKernel(backend.KERNEL_INKLING_DEPTH_MIX, kInklingDepthMix)
	regKernel(backend.KERNEL_INKLING_ROW_CLIP, kInklingRowClip)
	regKernel(backend.KERNEL_INKLING_SHORT_CONV, kInklingShortConv)
	regKernel(backend.KERNEL_INKLING_CONV_HISTORY, kInklingConvHistory)
	regKernel(backend.KERNEL_INKLING_LOOP_PREP, kInklingLoopPrep)
	regKernel(backend.KERNEL_INKLING_LOOP_MIX, kInklingLoopMix)
}

// inklingMaxStates bounds the states of one depth mix (7 bank states plus cur).
const inklingMaxStates = 8

// kInklingDepthMix is inkling_depth_mix_kernel: per row, a softmax over the RMS-normalized states (bank states, then
// cur) scored against every query, out[q] = sum_s w_qs * n_s.
func kInklingDepthMix(a *kargs) error {
	const name = backend.KERNEL_INKLING_DEPTH_MIX
	bank, cur, queries, out := a.f32(0), a.f32(1), a.f32(2), a.f32(3)
	rows, h, nBank, nQuery := a.n(4), a.n(5), a.n(6), a.n(7)
	bankStride, outStride := a.n(8), a.n(9)
	eps := a.fl(10)
	if a.err != nil {
		return a.err
	}
	if nBank < 0 || nBank+1 > inklingMaxStates || nQuery < 1 || nQuery > 4 {
		return fmt.Errorf("%s: unsupported %d bank states / %d queries", name, nBank, nQuery)
	}
	if err := needLen(name, "cur", len(cur), rows*h); err != nil {
		return err
	}
	if nBank > 0 {
		if err := needLen(name, "bank", len(bank), (nBank-1)*bankStride+rows*h); err != nil {
			return err
		}
	}
	if err := needLen(name, "queries", len(queries), nQuery*h); err != nil {
		return err
	}
	if err := needLen(name, "out", len(out), (nQuery-1)*outStride+rows*h); err != nil {
		return err
	}
	ns := nBank + 1
	invSqrtH := 1 / stdmath.Sqrt(float64(h))
	parallelFor(rows, 1, func(lo, hi int) {
		var states [inklingMaxStates][]float32
		var inv [inklingMaxStates]float64
		var w [inklingMaxStates]float64
		for r := lo; r < hi; r++ {
			for s := 0; s < ns; s++ {
				if s < nBank {
					states[s] = bank[s*bankStride+r*h : s*bankStride+(r+1)*h]
				} else {
					states[s] = cur[r*h : (r+1)*h]
				}
				var ss float64
				for _, v := range states[s] {
					ss += float64(v) * float64(v)
				}
				inv[s] = 1 / stdmath.Sqrt(ss/float64(h)+float64(eps))
			}
			for q := 0; q < nQuery; q++ {
				qw := queries[q*h : (q+1)*h]
				mx := stdmath.Inf(-1)
				for s := 0; s < ns; s++ {
					var d float64
					for c, v := range states[s] {
						d += float64(qw[c]) * float64(v)
					}
					w[s] = d * inv[s] * invSqrtH
					mx = stdmath.Max(mx, w[s])
				}
				var sum float64
				for s := 0; s < ns; s++ {
					w[s] = stdmath.Exp(w[s] - mx)
					sum += w[s]
				}
				o := out[q*outStride+r*h : q*outStride+(r+1)*h]
				for c := range o {
					var acc float64
					for s := 0; s < ns; s++ {
						acc += w[s] * inv[s] * float64(states[s][c])
					}
					o[c] = float32(acc / sum)
				}
			}
		}
	})
	return nil
}

// inklingTau is the log-scaled position factor of the Inkling 2 full-attention layers: 1 + alpha*log(max(1, (pos+1)/floor)).
func inklingTau(pos int32, alpha, floor float32) float32 {
	v := (float64(pos) + 1) / float64(floor)
	if v < 1 {
		v = 1
	}
	return float32(1 + float64(alpha)*stdmath.Log(v))
}

// kInklingRowClip is inkling_row_clip_kernel: per row optional channel scale, then the L2 clip (or a gamma-less RMS
// norm), then the optional log-scaled position factor.
func kInklingRowClip(a *kargs) error {
	const name = backend.KERNEL_INKLING_ROW_CLIP
	in, out, scale := a.f32(0), a.f32(1), a.f32(2)
	rows, width, heads := a.n(3), a.n(4), a.n(5)
	flags := a.un(6)
	t, alpha, floor := a.fl(7), a.fl(8), a.fl(9)
	seqPos := a.i32(10)
	if a.err != nil {
		return a.err
	}
	heads = max(heads, 1)
	if err := needLen(name, "in", len(in), rows*width); err != nil {
		return err
	}
	if err := needLen(name, "out", len(out), rows*width); err != nil {
		return err
	}
	if flags&1 != 0 {
		if err := needLen(name, "scale", len(scale), heads*width); err != nil {
			return err
		}
	}
	if flags&2 != 0 {
		if err := needLen(name, "seqPos", len(seqPos), (rows+heads-1)/heads); err != nil {
			return err
		}
	}
	parallelFor(rows, max(1, GRAIN_STREAM/max(width, 1)), func(lo, hi int) {
		buf := make([]float64, width)
		for r := lo; r < hi; r++ {
			x := in[r*width : (r+1)*width]
			var ss float64
			for c, v := range x {
				f := float64(v)
				if flags&1 != 0 {
					f *= float64(scale[(r%heads)*width+c])
				}
				buf[c] = f
				ss += f * f
			}
			var k float64
			if flags&4 != 0 {
				k = 1 / stdmath.Sqrt(ss/float64(width)+float64(t))
			} else {
				k = float64(t) / stdmath.Max(stdmath.Sqrt(ss), float64(t))
			}
			if flags&2 != 0 {
				k *= float64(inklingTau(seqPos[r/heads], alpha, floor))
			}
			o := out[r*width : (r+1)*width]
			for c := range o {
				o[c] = float32(buf[c] * k)
			}
		}
	})
	return nil
}

// kInklingShortConv is inkling_short_conv_kernel: the causal short convolution with residual and scale, static
// per-channel taps plus optional input-dependent per-head taps; taps before the tile come from the history, padding
// rows (negative position) are left zero.
func kInklingShortConv(a *kargs) error {
	const name = backend.KERNEL_INKLING_SHORT_CONV
	in, w, hist, taps, out, seqPos := a.f32(0), a.f32(1), a.f32(2), a.f32(3), a.f32(4), a.i32(5)
	numRows, convDim, ks, rps, heads := a.n(6), a.n(7), a.n(8), a.n(9), a.n(10)
	scale := a.fl(11)
	if a.err != nil {
		return a.err
	}
	rps = max(rps, 1)
	if ks < 2 || ks > 8 {
		return fmt.Errorf("%s: unsupported kernel size %d", name, ks)
	}
	if heads > 0 && convDim%heads != 0 {
		return fmt.Errorf("%s: %d channels do not split into %d heads", name, convDim, heads)
	}
	batchB := (numRows + rps - 1) / rps
	hs := ks - 1
	for _, c := range []struct {
		what      string
		have, ned int
	}{
		{"x", len(in), numRows * convDim}, {"out", len(out), numRows * convDim}, {"w", len(w), convDim * ks},
		{"history", len(hist), batchB * convDim * hs}, {"seqPos", len(seqPos), numRows},
	} {
		if err := needLen(name, c.what, c.have, c.ned); err != nil {
			return err
		}
	}
	if heads > 0 {
		if err := needLen(name, "taps", len(taps), numRows*heads*ks); err != nil {
			return err
		}
	}
	headW := 1
	if heads > 0 {
		headW = convDim / heads
	}
	parallelFor(numRows, max(1, GRAIN_TRANSC/max(convDim, 1)), func(lo, hi int) {
		var xs [8][]float32
		var hj [8]int
		for r := lo; r < hi; r++ {
			b := r / rps
			tileStart := b * rps
			p0 := int(seqPos[tileStart])
			p := int(seqPos[r])
			orow := out[r*convDim : (r+1)*convDim]
			if p < 0 {
				clear(orow)
				continue
			}
			histB := hist[b*convDim*hs:]
			// xs[k] is the input row at position p - (ks-1) + k (nil: before the sequence or the carried history).
			for k := 0; k < ks; k++ {
				pTap := p - (ks - 1) + k
				local := pTap - p0
				xs[k], hj[k] = nil, -1
				switch {
				case local >= 0 && local < rps:
					xs[k] = in[(tileStart+local)*convDim : (tileStart+local+1)*convDim]
				case pTap >= 0:
					if j := local + hs; j >= 0 && j < hs {
						hj[k] = j
					}
				}
			}
			tap := func(k, c int) float32 {
				if xs[k] != nil {
					return xs[k][c]
				}
				if hj[k] >= 0 {
					return histB[c*hs+hj[k]]
				}
				return 0
			}
			xr := in[r*convDim : (r+1)*convDim]
			for c := 0; c < convDim; c++ {
				wc := w[c*ks : (c+1)*ks]
				acc := xr[c]
				for k := 0; k < ks; k++ {
					acc += wc[k] * tap(k, c)
				}
				if heads > 0 {
					tr := taps[(r*heads+c/headW)*ks : (r*heads+c/headW+1)*ks]
					for l := 0; l < ks; l++ {
						acc += tr[l] * tap(ks-1-l, c)
					}
				}
				orow[c] = acc * scale
			}
		}
	})
	return nil
}

// kInklingConvHistory is inkling_conv_history_kernel: causal_conv1d_update_history_kernel with the row positions
// always bound (x, history, seqPos | C, K, rowsPerSeq, batchB), so padding rows never enter a history.
func kInklingConvHistory(a *kargs) error {
	x, hist, seqPos := a.f32(0), a.f32(1), a.i32(2)
	convDim, ks, rps, batchB := a.n(3), a.n(4), a.n(5), a.n(6)
	if a.err != nil {
		return a.err
	}
	if seqPos == nil {
		return fmt.Errorf("inkling_conv_history_kernel: no row positions bound")
	}
	return causalConvUpdateHistory(x, hist, seqPos, convDim, ks, rps, batchB)
}

// kInklingLoopPrep is inkling_loop_prep_kernel: out[r] = [x[r]/rms(x[r]), m[r]/rms(m[r])].
func kInklingLoopPrep(a *kargs) error {
	const name = backend.KERNEL_INKLING_LOOP_PREP
	x, m, out := a.f32(0), a.f32(1), a.f32(2)
	rows, h := a.n(3), a.n(4)
	eps := a.fl(5)
	if a.err != nil {
		return a.err
	}
	if err := needLen(name, "x", len(x), rows*h); err != nil {
		return err
	}
	if err := needLen(name, "m", len(m), rows*h); err != nil {
		return err
	}
	if err := needLen(name, "out", len(out), 2*rows*h); err != nil {
		return err
	}
	norm := func(src, dst []float32) {
		var ss float64
		for _, v := range src {
			ss += float64(v) * float64(v)
		}
		inv := 1 / stdmath.Sqrt(ss/float64(len(src))+float64(eps))
		for i, v := range src {
			dst[i] = float32(float64(v) * inv)
		}
	}
	parallelFor(rows, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			o := out[2*r*h : 2*(r+1)*h]
			norm(x[r*h:(r+1)*h], o[:h])
			norm(m[r*h:(r+1)*h], o[h:])
		}
	})
	return nil
}

// kInklingLoopMix is inkling_loop_mix_kernel: out = x - tanh(f)*x + tanh(g)*m.
func kInklingLoopMix(a *kargs) error {
	const name = backend.KERNEL_INKLING_LOOP_MIX
	x, m, g, f, out := a.f32(0), a.f32(1), a.f32(2), a.f32(3), a.f32(4)
	n := a.n(5)
	if a.err != nil {
		return a.err
	}
	for _, c := range []struct {
		what string
		have int
	}{{"x", len(x)}, {"m", len(m)}, {"g", len(g)}, {"f", len(f)}, {"out", len(out)}} {
		if err := needLen(name, c.what, c.have, n); err != nil {
			return err
		}
	}
	parallelFor(n, GRAIN_TRANSC, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			fv := float32(stdmath.Tanh(float64(f[i])))
			gv := float32(stdmath.Tanh(float64(g[i])))
			out[i] = x[i] - fv*x[i] + gv*m[i]
		}
	})
	return nil
}
