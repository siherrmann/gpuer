package math

import (
	stdmath "math"

	"github.com/siherrmann/gpuer/backend"
)

// Hyper-connection kernels (hyperconn.metal): the residual stream of a Qwen4 layer is hc streams of dim floats per
// row; a block reads a sigmoid-weighted mean of the streams (hc_mix) and writes its output back into every stream
// with a per-stream sigmoid gate (sigmoid_gated_add). ple_ngram_gate is the per-stream gate of Qwen4's n-gram
// per-layer embedding.

func init() {
	regKernel(backend.KERNEL_HC_MIX, kHCMix)
	regKernel(backend.KERNEL_SIGMOID_GATED_ADD, kSigmoidGatedAdd)
	regKernel(backend.KERNEL_PLE_NGRAM_GATE, kPLENgramGate)
}

// sigmoid32 is 1/(1+e^-x) in float32.
func sigmoid32(x float32) float32 { return 1 / (1 + float32(stdmath.Exp(float64(-x)))) }

// kHCMix is hc_mix_kernel: out[r, c] = (1/streams) * sum_s sigmoid(mixLogit[r, s, c]) * normed[r, s, c].
func kHCMix(a *kargs) error {
	rows, streams, dim := nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5))
	if a.err != nil {
		return a.err
	}
	normed, mix, out := f32N(a, 0, rows*streams*dim), f32N(a, 1, rows*streams*dim), f32N(a, 2, rows*dim)
	if a.err != nil {
		return a.err
	}
	parallelMACs(rows, streams*dim*4, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			for c := 0; c < dim; c++ {
				var sum float32
				for s := 0; s < streams; s++ {
					j := (r*streams+s)*dim + c
					sum += normed[j] / (1 + float32(stdmath.Exp(float64(-mix[j]))))
				}
				out[r*dim+c] = sum / float32(streams)
			}
		}
	})
	return nil
}

// kSigmoidGatedAdd is sigmoid_gated_add_kernel: acc[r, s, c] += y[r, c] * scale * sigmoid(logit[r, s]).
func kSigmoidGatedAdd(a *kargs) error {
	rows, streams, dim, scale := nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5)), a.fl(6)
	if a.err != nil {
		return a.err
	}
	y, logit, acc := f32N(a, 0, rows*dim), f32N(a, 1, rows*streams), f32N(a, 2, rows*streams*dim)
	if a.err != nil {
		return a.err
	}
	parallelMACs(rows*streams, dim, func(lo, hi int) {
		for rs := lo; rs < hi; rs++ {
			g := scale * sigmoid32(logit[rs])
			yr := y[(rs/streams)*dim : (rs/streams+1)*dim]
			dst := acc[rs*dim : (rs+1)*dim]
			for c := range dst {
				dst[c] = dst[c] + yr[c]*g
			}
		}
	})
	return nil
}

// kPLENgramGate is ple_ngram_gate_kernel: per (row, stream) d = key . query / sqrt(dim),
// out = sigmoid(sign(d) * sqrt(max(|d|, 1e-6))) * value; the launch grid's X extent is rows*streams.
func kPLENgramGate(a *kargs) error {
	streams, dim := nonNeg(a.n(4)), nonNeg(a.n(5))
	if a.err != nil {
		return a.err
	}
	if streams < 1 {
		streams = 1
	}
	n := normRows(a)
	key, query, value, out := f32N(a, 0, n*dim), f32N(a, 1, n*dim), f32N(a, 2, (n/streams)*dim), f32N(a, 3, n*dim)
	if a.err != nil {
		return a.err
	}
	parallelMACs(n, dim*2, func(lo, hi int) {
		for rs := lo; rs < hi; rs++ {
			d := dotF32(key[rs*dim:(rs+1)*dim], query[rs*dim:(rs+1)*dim]) / float32(stdmath.Sqrt(float64(dim)))
			g := float32(stdmath.Sqrt(float64(max(float32(stdmath.Abs(float64(d))), 1e-6))))
			switch {
			case d < 0:
				g = -g
			case d == 0:
				g = 0
			}
			gate := sigmoid32(g)
			v := value[(rs/streams)*dim : (rs/streams+1)*dim]
			o := out[rs*dim : (rs+1)*dim]
			for c := range o {
				o[c] = gate * v[c]
			}
		}
	})
	return nil
}
