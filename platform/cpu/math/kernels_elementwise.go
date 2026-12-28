package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
)

const (
	K_GRAIN_TRANSC = 1024 // elements per chunk for the kernels dominated by exp, erf or tanh
)

// Elementwise / activation kernels (elementwise.metal, activation.metal,
// quantization.metal's add_and_scale). Argument order is the Metal
// [[buffer(N)]] order: buffers, then scalars.
//
// The GPU kernels ignore the size of the buffer view the compile layer binds and
// address memory purely from their scalar arguments (the compiled rmsnorm, for
// one, binds a [dim] view for a [rows x dim] dispatch), so these kernels do the
// same: f32N reads the first n floats of the underlying allocation and fails
// cleanly if the allocation is shorter, rather than trusting the view size.

// f32N returns argument i's buffer as a []float32 of exactly n elements,
// failing a if the buffer is nil or holds fewer than n floats.
func f32N(a *kargs, i, n int) []float32 {
	if n <= 0 {
		return nil
	}
	p, err := a.kc.Buf(i)
	if err != nil {
		a.fail(err)
		return nil
	}
	if p == nil {
		a.fail(fmt.Errorf("kernel %s: buffer %d is nil, need %d floats", a.kc.Name, i, n))
		return nil
	}
	b := p.Bytes()
	if len(b) < n*4 {
		a.fail(fmt.Errorf("kernel %s: buffer %d holds %d floats, need %d", a.kc.Name, i, len(b)/4, n))
		return nil
	}
	return membytes.As[float32](b)[:n]
}

// f32Opt is f32N but returns nil, without failing a, when argument i is
// absent.
func f32Opt(a *kargs, i, n int) []float32 {
	if !a.has(i) {
		return nil
	}
	return f32N(a, i, n)
}

// nonNeg clamps n to 0 if negative.
func nonNeg(n int) int {
	if n < 0 {
		return 0
	}
	return n
}

// regUnary registers a kernel named name that applies body to an input
// buffer (arg 0) and writes to an output buffer (arg 1), both of size n
// (scalar arg 2), parallelized over chunks of grain elements.
func regUnary(name string, grain int, body func(dst, src []float32)) {
	regKernel(name, func(a *kargs) error {
		n := nonNeg(a.n(2))
		in, out := f32N(a, 0, n), f32N(a, 1, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, grain, func(lo, hi int) { body(out[lo:hi], in[lo:hi]) })
		return nil
	})
}

// regBinary registers a kernel named name that applies body to two input
// buffers (args 0, 1) and writes to an output buffer (arg 2), all of size n
// (scalar arg 3), parallelized over chunks of grain elements.
func regBinary(name string, grain int, body func(dst, x, y []float32)) {
	regKernel(name, func(a *kargs) error {
		n := nonNeg(a.n(3))
		x, y, out := f32N(a, 0, n), f32N(a, 1, n), f32N(a, 2, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, grain, func(lo, hi int) { body(out[lo:hi], x[lo:hi], y[lo:hi]) })
		return nil
	})
}

// geluTanhVal computes the tanh-approximated GELU activation of x.
func geluTanhVal(x float32) float32 {
	if x > 10 {
		return x
	}
	if x < -10 {
		return 0
	}
	y := 0.7978845608 * (x + 0.044715*x*x*x)
	if y > 10 {
		y = 10
	} else if y < -10 {
		y = -10
	}
	return 0.5 * x * (1 + fastTanh(y))
}

func init() {
	const expBlock = 256
	regKernel(backend.KERNEL_ADD_SCALED, func(a *kargs) error {
		dim, scale := nonNeg(a.n(3)), a.fl(4)
		x, y, o := f32N(a, 0, dim), f32N(a, 1, dim), f32N(a, 2, dim)
		if a.err != nil {
			return a.err
		}
		parallelFor(dim, GRAIN_STREAM, func(lo, hi int) {
			xs, ys, os := x[lo:hi], y[lo:hi], o[lo:hi]
			for i := range os {
				os[i] = xs[i] + ys[i]*scale
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_ADD_AND_SCALE, func(a *kargs) error {
		scale, n := a.fl(3), nonNeg(a.n(4))
		x, y, o := f32N(a, 0, n), f32N(a, 1, n), f32N(a, 2, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
			xs, ys, os := x[lo:hi], y[lo:hi], o[lo:hi]
			for i := range os {
				os[i] = (xs[i] + ys[i]) * scale
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_SCALE, func(a *kargs) error {
		n, factor := nonNeg(a.n(2)), a.fl(3)
		in, out := f32N(a, 0, n), f32N(a, 1, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
			is, os := in[lo:hi], out[lo:hi]
			for i := range os {
				os[i] = is[i] * factor
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_BIAS_ADD, func(a *kargs) error {
		rows, cols := nonNeg(a.n(3)), nonNeg(a.n(4))
		total := rows * cols
		in, bias, out := f32N(a, 0, total), f32N(a, 1, cols), f32N(a, 2, total)
		if a.err != nil {
			return a.err
		}
		parallelFor(rows, max(1, GRAIN_STREAM/max(cols, 1)), func(lo, hi int) {
			bs := bias[:cols]
			for r := lo; r < hi; r++ {
				ir, or := in[r*cols:(r+1)*cols], out[r*cols:(r+1)*cols]
				for c := range or {
					or[c] = ir[c] + bs[c]
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_CLAMP, func(a *kargs) error {
		lo32, hi32, n := a.fl(2), a.fl(3), nonNeg(a.n(4))
		in, out := f32N(a, 0, n), f32N(a, 1, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
			is, os := in[lo:hi], out[lo:hi]
			for i, v := range is {
				if v < lo32 {
					v = lo32
				}
				if v > hi32 {
					v = hi32
				}
				os[i] = v
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_LOG_EPSILON, func(a *kargs) error {
		n, floor := nonNeg(a.n(2)), a.fl(3)
		in, out := f32N(a, 0, n), f32N(a, 1, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, K_GRAIN_TRANSC, func(lo, hi int) {
			is, os := in[lo:hi], out[lo:hi]
			for i, v := range is {
				os[i] = float32(math.Log(float64(v + floor)))
			}
		})
		return nil
	})

	regBinary(backend.KERNEL_ADD, GRAIN_STREAM, func(dst, x, y []float32) {
		for i := range dst {
			dst[i] = x[i] + y[i]
		}
	})
	regBinary(backend.KERNEL_MUL, GRAIN_STREAM, func(dst, x, y []float32) {
		for i := range dst {
			dst[i] = x[i] * y[i]
		}
	})

	regBinary(backend.KERNEL_SWIGLU, K_GRAIN_TRANSC, func(dst, gate, up []float32) {
		var e [expBlock]float32
		for lo := 0; lo < len(dst); lo += expBlock {
			hi := min(lo+expBlock, len(dst))
			g, u, d := gate[lo:hi], up[lo:hi], dst[lo:hi]
			expNegBlock(e[:], g)
			for i, gv := range g {
				d[i] = (gv / (1 + e[i])) * u[i]
			}
		}
	})
	regBinary(backend.KERNEL_GEGLU, K_GRAIN_TRANSC, func(dst, gate, up []float32) {
		for i := range dst {
			dst[i] = geluTanhVal(gate[i]) * up[i]
		}
	})

	regUnary(backend.KERNEL_SILU, K_GRAIN_TRANSC, func(dst, src []float32) {
		var e [expBlock]float32
		for lo := 0; lo < len(dst); lo += expBlock {
			hi := min(lo+expBlock, len(dst))
			s, d := src[lo:hi], dst[lo:hi]
			expNegBlock(e[:], s)
			for i, x := range s {
				d[i] = x / (1 + e[i])
			}
		}
	})
	regUnary(backend.KERNEL_SIGMOID, K_GRAIN_TRANSC, func(dst, src []float32) {
		var e [expBlock]float32
		for lo := 0; lo < len(dst); lo += expBlock {
			hi := min(lo+expBlock, len(dst))
			s, d := src[lo:hi], dst[lo:hi]
			expNegBlock(e[:], s)
			for i := range s {
				d[i] = 1 / (1 + e[i])
			}
		}
	})
	regUnary(backend.KERNEL_GELU, K_GRAIN_TRANSC, func(dst, src []float32) {
		for i, x := range src {
			dst[i] = geluErf(x)
		}
	})
	regUnary(backend.KERNEL_GELU_TANH, K_GRAIN_TRANSC, func(dst, src []float32) {
		for i, x := range src {
			dst[i] = geluTanhVal(x)
		}
	})
	regUnary(backend.KERNEL_QUICK_GELU, K_GRAIN_TRANSC, func(dst, src []float32) {
		for i, x := range src {
			dst[i] = x / (1 + fastExp(-1.702*x))
		}
	})
	regUnary(backend.KERNEL_RELU, GRAIN_STREAM, func(dst, src []float32) {
		for i, x := range src {
			if x < 0 {
				x = 0
			}
			dst[i] = x
		}
	})
	regUnary(backend.KERNEL_EXP, K_GRAIN_TRANSC, func(dst, src []float32) {
		for i, x := range src {
			dst[i] = float32(math.Exp(float64(x)))
		}
	})
}

// expNegBlock computes e[i] = exp(-x[i]) for a block, with fastExp's algorithm
// inlined by hand: the call per element is what makes fastExp latency-bound in
// the SiLU/SwiGLU/sigmoid loops. Same constants and error (~1.5e-7 relative).

func expNegBlock(e, x []float32) {
	const (
		hi   = 88.3762626647949
		lo   = -87.3365478515625
		log2 = 1.44269504088896341
		c1   = 0.693359375
		c2   = -2.12194440e-4
	)
	e = e[:len(x)]
	for i, v := range x {
		v = -v
		if v > hi {
			v = hi
		} else if v < lo {
			e[i] = 0
			continue
		}
		fx := v*log2 + 0.5
		n := int32(fx)
		if float32(n) > fx {
			n--
		}
		fn := float32(n)
		v -= fn * c1
		v -= fn * c2
		z := v * v
		y := ((((((1.9875691500e-4*v+1.3981999507e-3)*v+8.3334519073e-3)*v+4.1665795894e-2)*v+1.6666665459e-1)*v+5.0000001201e-1)*z + v + 1)
		e[i] = y * math.Float32frombits(intconv.Wrap[uint32](n+127)<<23)
	}
}

// kGrainTransc is the chunk size (elements) for exp/erf/tanh-bound kernels.
// A chunk of 1024 is ~4-5 us of work, comfortably above the ~1-2 us it takes a
// spinning pool worker to pick it up, so a 5120-wide decode vector fans out over
// several cores instead of running as two coarse chunks.
