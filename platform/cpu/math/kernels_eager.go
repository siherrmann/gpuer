package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// "Eager" kernels: the named kernels the MathEngine's eager ops (and the
// diffusion / vision / audio pipelines) dispatch one op at a time rather than
// through a compiled program. This file holds the small elementwise, norm,
// scheduler-step, layout and RoPE kernels; kernels_eager2.go holds the matmul
// family, quantization, attention, recurrent and audio kernels.
//
// Semantics follow the Metal shaders (platform/metal/math/shaders/*.metal)
// with the ROCm port as tie-breaker. As everywhere in this package, extents come
// from the scalar arguments, never from the (advisory) buffer view sizes: the
// helpers below read the underlying allocation and fail cleanly when it is too
// short.

// allocBytes returns argument i's buffer as raw bytes, failing a if the
// buffer is nil (and n > 0) or smaller than n bytes.
func allocBytes(a *kargs, i, n int) []byte {
	p, err := a.kc.Buf(i)
	if err != nil {
		a.fail(err)
		return nil
	}
	if p == nil {
		if n > 0 {
			a.fail(fmt.Errorf("kernel %s: buffer %d is nil, need %d bytes", a.kc.Name, i, n))
		}
		return nil
	}
	b := p.Bytes()
	if len(b) < n {
		a.fail(fmt.Errorf("kernel %s: buffer %d holds %d bytes, need %d", a.kc.Name, i, len(b), n))
		return nil
	}
	return b
}

// allocF32 is allocBytes reinterpreted as a []float32 of n elements.
func allocF32(a *kargs, i, n int) []float32 {
	b := allocBytes(a, i, n*4)
	if len(b) < 4 {
		return nil
	}
	return unsafeF32(b[:len(b)&^3])
}

// wrapF32 wraps argument i's first n*4 bytes as a backend.DevicePtr for
// reuse with MathEngine methods, or returns nil if the buffer is absent.
func wrapF32(a *kargs, i, n int) backend.DevicePtr {
	if !a.has(i) {
		return nil
	}
	b := allocBytes(a, i, n*4)
	if b == nil {
		return nil
	}
	return cpu.WrapBytes(b[:n*4])
}

// eagerEng backs the wrappers that reuse MathEngine methods. Those methods keep
// no engine state.
var (
	eagerEng = &MathEngine{}
	eagerCtx backend.DriverContext
)

func init() {
	regUnary(backend.KERNEL_SQRT, GRAIN_STREAM, func(dst, src []float32) {
		for i, x := range src {
			dst[i] = float32(math.Sqrt(float64(x)))
		}
	})

	regKernel(backend.KERNEL_SOFTCAP, func(a *kargs) error {
		capVal, n := a.fl(2), nonNeg(a.n(3))
		in, out := f32N(a, 0, n), f32N(a, 1, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, GRAIN_TRANSC, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				out[i] = capVal * fastTanh(in[i]/capVal)
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_CONCAT, func(a *kargs) error {
		outer, ia, ib := nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5))
		inner := ia + ib
		x, y, out := f32N(a, 0, outer*ia), f32N(a, 1, outer*ib), f32N(a, 2, outer*inner)
		if a.err != nil {
			return a.err
		}
		parallelFor(outer, max(1, GRAIN_STREAM/max(inner, 1)), func(lo, hi int) {
			for o := lo; o < hi; o++ {
				copy(out[o*inner:o*inner+ia], x[o*ia:(o+1)*ia])
				copy(out[o*inner+ia:(o+1)*inner], y[o*ib:(o+1)*ib])
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_BATCHNORM1D, func(a *kargs) error {
		ch, length, eps := nonNeg(a.n(6)), nonNeg(a.n(7)), a.fl(8)
		in, out := f32N(a, 0, ch*length), f32N(a, 5, ch*length)
		gamma, beta, mean, vr := f32N(a, 1, ch), f32N(a, 2, ch), f32N(a, 3, ch), f32N(a, 4, ch)
		if a.err != nil {
			return a.err
		}
		parallelFor(ch, max(1, GRAIN_STREAM/max(length, 1)), func(lo, hi int) {
			for c := lo; c < hi; c++ {
				inv := float32(1 / math.Sqrt(float64(vr[c]+eps)))
				g, b, m := gamma[c], beta[c], mean[c]
				src, dst := in[c*length:(c+1)*length], out[c*length:(c+1)*length]
				for t, v := range src {
					dst[t] = (v-m)*inv*g + b
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_EULER_STEP, func(a *kargs) error {
		n, dt := nonNeg(a.n(3)), a.fl(7)
		s, m, p := f32N(a, 0, n), f32N(a, 1, n), f32N(a, 2, n)
		if a.err != nil {
			return a.err
		}
		parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				p[i] = s[i] + m[i]*dt
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_TRANSPOSE_PLE, func(a *kargs) error {
		seq, layers, dim := nonNeg(a.n(2)), nonNeg(a.n(3)), nonNeg(a.n(4))
		total := seq * layers * dim
		in, out := f32N(a, 0, total), f32N(a, 1, total)
		if a.err != nil {
			return a.err
		}
		parallelFor(seq, max(1, GRAIN_STREAM/max(layers*dim, 1)), func(lo, hi int) {
			for s := lo; s < hi; s++ {
				for l := 0; l < layers; l++ {
					copy(out[(l*seq+s)*dim:(l*seq+s+1)*dim], in[(s*layers+l)*dim:(s*layers+l+1)*dim])
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_IDEFICS3_MERGE, func(a *kargs) error {
		gridH, gridW, sf, ch := nonNeg(a.n(2)), nonNeg(a.n(3)), a.n(4), nonNeg(a.n(5))
		if sf <= 0 {
			return fmt.Errorf("idefics3_merge_kernel: scaleFactor %d", sf)
		}
		groupH, groupW := gridH/sf, gridW/sf
		merged := sf * sf * ch
		total := groupH * groupW * merged
		in, out := f32N(a, 0, gridH*gridW*ch), f32N(a, 1, total)
		if a.err != nil {
			return a.err
		}
		parallelFor(groupH*groupW, max(1, GRAIN_STREAM/max(merged, 1)), func(lo, hi int) {
			for tok := lo; tok < hi; tok++ {
				gy, gx := tok/groupW, tok%groupW
				dst := out[tok*merged : (tok+1)*merged]
				for sub := 0; sub < sf*sf; sub++ {
					py := gy*sf + sub/sf
					px := gx*sf + sub%sf
					copy(dst[sub*ch:(sub+1)*ch], in[(py*gridW+px)*ch:(py*gridW+px+1)*ch])
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_ROPE2D3D, func(a *kargs) error {
		batch, seq, heads, hd, dims := nonNeg(a.n(2)), nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5)), a.n(6)
		theta := a.fl(7)
		total := batch * seq * heads * hd
		if a.err != nil {
			return a.err
		}
		if total == 0 {
			return nil
		}
		q, k := wrapF32(a, 0, total), wrapF32(a, 1, total)
		if a.err != nil {
			return a.err
		}
		return eagerEng.RoPE2D3D(eagerCtx, q, k, batch, seq, heads, hd, dims, theta)
	})

	regKernel(backend.KERNEL_ROPE_AXIAL, ropeAxial)

	regKernel(backend.KERNEL_VISION_ROPE2D, func(a *kargs) error {
		seq, heads, hd := nonNeg(a.n(4)), nonNeg(a.n(5)), nonNeg(a.n(6))
		theta := float64(a.fl(7))
		half := hd / 2
		quarter := half / 2
		total := seq * heads * hd
		if a.err != nil {
			return a.err
		}
		if total == 0 {
			return nil
		}
		q, k := f32N(a, 0, total), f32Opt(a, 1, total)
		hPos, wPos := i32N(a, 2, seq), i32N(a, 3, seq)
		if a.err != nil {
			return a.err
		}
		invFreq := make([]float64, half)
		for j := range invFreq {
			invFreq[j] = 1 / math.Pow(theta, float64(2*j)/float64(half))
		}
		parallelFor(seq, max(1, 4096/max(half*heads, 1)), func(lo, hi int) {
			cs := make([]float32, half)
			sn := make([]float32, half)
			for tok := lo; tok < hi; tok++ {
				hp, wp := float64(hPos[tok]), float64(wPos[tok])
				for i := 0; i < half; i++ {
					var freq float64
					if i < quarter {
						freq = hp * invFreq[i]
					} else {
						freq = wp * invFreq[i-quarter]
					}
					cs[i], sn[i] = float32(math.Cos(freq)), float32(math.Sin(freq))
				}
				for h := 0; h < heads; h++ {
					base := (tok*heads + h) * hd
					rotateHalf(q[base:base+hd], cs, sn, half)
					if k != nil {
						rotateHalf(k[base:base+hd], cs, sn, half)
					}
				}
			}
		})
		return nil
	})

}

// ropeAxial is rope_axial_kernel(x, hPos, wPos, rows, heads, headDim, theta): neighbouring dims are a pair, the first half
// of a head's pairs turns with the row on the even frequencies, the second with the column on the odd ones.
func ropeAxial(a *kargs) error {
	rows, heads, hd, theta := nonNeg(a.n(3)), nonNeg(a.n(4)), nonNeg(a.n(5)), float64(a.fl(6))
	if a.err != nil {
		return a.err
	}
	if hd%4 != 0 {
		return fmt.Errorf("%s: heads of %d dims, need a multiple of 4", backend.KERNEL_ROPE_AXIAL, hd)
	}
	x, hPos, wPos := f32N(a, 0, rows*heads*hd), i32N(a, 1, rows), i32N(a, 2, rows)
	if a.err != nil {
		return a.err
	}
	pairs := hd / 2
	parallelFor(rows, max(1, 4096/max(pairs*heads, 1)), func(lo, hi int) {
		cs, sn := make([]float32, pairs), make([]float32, pairs)
		for row := lo; row < hi; row++ {
			for t := range pairs {
				pos, f := hPos[row], 2*t
				if t >= pairs/2 {
					pos, f = wPos[row], 2*t-pairs+1
				}
				ang := float64(pos) / math.Pow(theta, float64(2*f)/float64(hd))
				cs[t], sn[t] = float32(math.Cos(ang)), float32(math.Sin(ang))
			}
			for i := row * heads * pairs; i < (row+1)*heads*pairs; i++ {
				t, a, b := i%pairs, x[2*i], x[2*i+1]
				x[2*i], x[2*i+1] = a*cs[t]-b*sn[t], a*sn[t]+b*cs[t]
			}
		}
	})
	return nil
}

// rotateHalf applies rotary embedding in place to v's two halves (NeoX
// convention: pairs (i, i+half)), using precomputed per-position cos/sin.
func rotateHalf(v []float32, cs, sn []float32, half int) {
	lo, hi := v[:half], v[half:2*half]
	for i := 0; i < half; i++ {
		x1, x2 := lo[i], hi[i]
		lo[i] = x1*cs[i] - x2*sn[i]
		hi[i] = x1*sn[i] + x2*cs[i]
	}
}
