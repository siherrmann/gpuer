package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	DQ_F_32  dqFmt = iota // dense float32, nothing to decode
	DQ_Q_4_0              // block_q4_0
	DQ_Q_8_0              // block_q8_0
	DQ_FP_8               // 8-bit float
	DQ_BF_16              // bfloat16
	DQ_FP_16              // float16
	DQ_Q_4_K              // block_q4_K
	DQ_Q_5_K              // block_q5_K
	DQ_Q_6_K              // block_q6_K
)

// matmulKernel is matmul_kernel / matmul_tiled_kernel: computes C = A*B (or
// their transposes) via gemmF32, deriving default leading dimensions from
// m/n/k when none are given and just clearing C when k is 0.
func matmulKernel(a *kargs) error {
	m, n, k := a.n(3), a.n(4), a.n(5)
	transA, transB := a.n(6) != 0, a.n(7) != 0
	lda, ldb, ldc := a.n(8), a.n(9), a.n(10)
	if a.err != nil {
		return a.err
	}
	if m <= 0 || n <= 0 {
		return nil
	}
	if lda <= 0 {
		lda = k
		if transA {
			lda = m
		}
	}
	if ldb <= 0 {
		ldb = n
		if transB {
			ldb = k
		}
	}
	if ldc <= 0 {
		ldc = n
	}
	c := allocF32(a, 2, (m-1)*ldc+n)
	if k <= 0 {
		if a.err == nil {
			for r := 0; r < m; r++ {
				clear(c[r*ldc : r*ldc+n])
			}
		}
		return a.err
	}
	aNeed, bNeed := (m-1)*lda+k, (k-1)*ldb+n
	if transA {
		aNeed = (k-1)*lda + m
	}
	if transB {
		bNeed = (n-1)*ldb + k
	}
	av, bv := allocF32(a, 0, aNeed), allocF32(a, 1, bNeed)
	if a.err != nil {
		return a.err
	}
	return gemmF32(transA, transB, m, n, k, 1, av, lda, bv, ldb, 0, c, ldc)
}

func init() {
	regKernel(backend.KERNEL_GEMM_F32, matmulKernel)

}

// dqFmt is a storage format the dequantize kernels decode.
type dqFmt int

// dqFormat maps a GGUF/driver quant type code to its dqFmt, treating an
// unrecognized code (and code 3 when matmul is true) as plain fp32.
func dqFormat(code int, matmul bool) dqFmt {
	switch code {
	case 0:
		return DQ_Q_4_0
	case 1:
		return DQ_Q_8_0
	case 2:
		return DQ_FP_8
	case 3:
		if !matmul {
			return DQ_BF_16
		}
	case 4:
		return DQ_FP_16
	case 12:
		return DQ_Q_4_K
	case 13:
		return DQ_Q_5_K
	case 14:
		return DQ_Q_6_K
	case 30:
		return DQ_BF_16
	}
	return DQ_F_32
}

// unit returns the number of elements and the byte size of one quantization
// block (or single element, for unblocked formats) for f.
func (f dqFmt) unit() (elems, blockBytes int) {
	switch f {
	case DQ_Q_4_0:
		return 32, 18
	case DQ_Q_8_0:
		return 32, 34
	case DQ_FP_8:
		return 1, 1
	case DQ_BF_16, DQ_FP_16:
		return 1, 2
	case DQ_Q_4_K:
		return 256, 144
	case DQ_Q_5_K:
		return 256, Q_5_K_BLOCK_BYTES
	case DQ_Q_6_K:
		return 256, 210
	}
	return 1, 4
}

// bytesFor returns the byte size needed to store n elements in format f.
func (f dqFmt) bytesFor(n int) int {
	e, b := f.unit()
	return (n + e - 1) / e * b
}

// dequantInto dequantizes n elements of format f from in into out, in
// parallel over blocks/units.
func dequantInto(in []byte, out []float32, n int, f dqFmt) {
	elems, bb := f.unit()
	units := (n + elems - 1) / elems
	parallelFor(units, max(1, (1<<14)/elems), func(lo, hi int) {
		switch f {
		case DQ_Q_4_0:
			for b := lo; b < hi; b++ {
				scale := blockScaleHalf(in, b*bb)
				for i := 0; i < 32 && b*32+i < n; i++ {
					nib := (in[b*bb+2+i%16] >> ((i / 16) * 4)) & 0x0F
					out[b*32+i] = (float32(nib) - 8) * scale
				}
			}
		case DQ_Q_8_0:
			for b := lo; b < hi; b++ {
				scale := blockScaleHalf(in, b*bb)
				for i := 0; i < 32 && b*32+i < n; i++ {
					out[b*32+i] = float32(intconv.Wrap[int8](in[b*bb+2+i])) * scale
				}
			}
		case DQ_FP_8:
			for i := lo; i < hi; i++ {
				out[i] = float32(intconv.Wrap[int8](in[i])) / 127
			}
		case DQ_BF_16:
			for i := lo; i < hi; i++ {
				out[i] = math.Float32frombits(uint32(in[2*i])<<16 | uint32(in[2*i+1])<<24)
			}
		case DQ_FP_16:
			for i := lo; i < hi; i++ {
				out[i] = fp16ToFloat32(uint16(in[2*i]) | uint16(in[2*i+1])<<8)
			}
		case DQ_Q_4_K, DQ_Q_5_K, DQ_Q_6_K:
			for b := lo; b < hi; b++ {
				cnt := min(256, n-b*256)
				switch f {
				case DQ_Q_4_K:
					dequantizeQ4_K(in[b*bb:(b+1)*bb], out[b*256:], cnt)
				case DQ_Q_5_K:
					dequantizeQ5_K(in[b*bb:(b+1)*bb], out[b*256:], cnt)
				default:
					dequantizeQ6_K(in[b*bb:(b+1)*bb], out[b*256:], cnt)
				}
			}
		default:
			for i := lo; i < hi; i++ {
				out[i] = math.Float32frombits(uint32(in[4*i]) | uint32(in[4*i+1])<<8 | uint32(in[4*i+2])<<16 | uint32(in[4*i+3])<<24)
			}
		}
	})
}

func init() {
	regKernel(backend.KERNEL_DEQUANTIZE, func(a *kargs) error {
		n, code := nonNeg(a.n(2)), a.n(3)
		if a.err != nil {
			return a.err
		}
		f := dqFormat(code, false)
		in := allocBytes(a, 0, f.bytesFor(n))
		out := f32N(a, 1, n)
		if a.err != nil || n == 0 {
			return a.err
		}
		dequantInto(in, out, n, f)
		return nil
	})

}

// Attention-kernel registrations.
func init() {
	regKernel(backend.KERNEL_CROSS_ATTENTION, func(a *kargs) error {
		batch, sq, skv, heads, hd := nonNeg(a.n(4)), nonNeg(a.n(5)), nonNeg(a.n(6)), nonNeg(a.n(7)), nonNeg(a.n(8))
		scale, causal := a.fl(9), a.n(10) != 0
		if a.err != nil {
			return a.err
		}
		nq, nkv := batch*heads*sq*hd, batch*heads*skv*hd
		if nq == 0 {
			return nil
		}
		q, out := wrapF32(a, 0, nq), wrapF32(a, 3, nq)
		k, v := wrapF32(a, 1, nkv), wrapF32(a, 2, nkv)
		if a.err != nil {
			return a.err
		}
		return eagerEng.CrossAttentionCausal(eagerCtx, q, k, v, out, batch, sq, skv, heads, hd, scale, causal)
	})

	regKernel(backend.KERNEL_WINDOWED_ATTENTION, func(a *kargs) error {
		numSegs, numTokens, heads, hd := nonNeg(a.n(5)), nonNeg(a.n(6)), nonNeg(a.n(7)), nonNeg(a.n(8))
		scale, qStart, qCount := a.fl(9), a.n(10), a.n(11)
		if a.err != nil {
			return a.err
		}
		if qCount <= 0 || heads == 0 || hd == 0 {
			return nil
		}
		if qStart < 0 || qStart+qCount > numTokens {
			return fmt.Errorf("windowed_attention_kernel: query range [%d,%d) outside %d tokens", qStart, qStart+qCount, numTokens)
		}
		rs := heads * hd
		q, k, v := f32N(a, 0, numTokens*rs), f32N(a, 1, numTokens*rs), f32N(a, 2, numTokens*rs)
		out := f32N(a, 4, numTokens*rs)
		segs := i32N(a, 3, numSegs+1)
		if a.err != nil {
			return a.err
		}
		for w := 0; w <= numSegs; w++ {
			if int(segs[w]) < 0 || int(segs[w]) > numTokens {
				return fmt.Errorf("windowed_attention_kernel: segs[%d]=%d outside [0,%d]", w, segs[w], numTokens)
			}
		}
		parallelMACs(qCount*heads, numTokens*hd*2, func(lo, hi int) {
			sp := getF32(numTokens)
			defer f32Pool.Put(sp)
			sc := *sp
			for idx := lo; idx < hi; idx++ {
				h, i := idx/qCount, qStart+idx%qCount
				start, end := 0, numTokens
				for w := 0; w < numSegs; w++ {
					if i >= int(segs[w]) && i < int(segs[w+1]) {
						start, end = int(segs[w]), int(segs[w+1])
						break
					}
				}
				qi := q[i*rs+h*hd : i*rs+(h+1)*hd]
				dst := out[i*rs+h*hd : i*rs+(h+1)*hd]
				softmaxAV(dst, sc[:max(end-start, 0)], func(j int) []float32 {
					return k[(start+j)*rs+h*hd : (start+j)*rs+(h+1)*hd]
				}, func(j int) []float32 {
					return v[(start+j)*rs+h*hd : (start+j)*rs+(h+1)*hd]
				}, qi, scale, nil)
			}
		})
		return nil
	})
}

// softmaxAV computes one query's softmax(q.K^T * mul [+ bias]) * V into dst,
// using sc as scratch for the len(sc) attended key/value rows produced by
// kj/vj.
func softmaxAV(dst, sc []float32, kj, vj func(int) []float32, q []float32, mul float32, bias func(int, float32) float32) {
	maxS := float32(-1e30)
	for j := range sc {
		s := dotF32(q, kj(j)) * mul
		if bias != nil {
			s = bias(j, s)
		}
		sc[j] = s
		if s > maxS {
			maxS = s
		}
	}
	sum := expShiftSumF32(sc, sc, 1, maxS)
	clear(dst)
	for j := range sc {
		axpyF32(sc[j], vj(j), dst)
	}
	inv := float32(1)
	if sum > 0 {
		inv = 1 / sum
	}
	for d := range dst {
		dst[d] *= inv
	}
}

// STFT kernel registration.
func init() {
	regKernel(backend.KERNEL_STFT, func(a *kargs) error {
		sig, fft, hop, win, batch := nonNeg(a.n(2)), a.n(3), a.n(4), a.n(5), nonNeg(a.n(6))
		if a.err != nil {
			return a.err
		}
		if fft <= 0 || hop <= 0 || win <= 0 {
			return fmt.Errorf("stft_kernel: fftSize=%d hopSize=%d windowSize=%d must be positive", fft, hop, win)
		}
		frames := (sig-win)/hop + 1
		bins := fft/2 + 1
		if frames <= 0 || batch == 0 {
			return nil
		}
		in, out := f32N(a, 0, batch*sig), f32N(a, 1, batch*frames*bins*2)
		if a.err != nil {
			return a.err
		}
		window := make([]float64, win)
		for n := range window {
			window[n] = 0.5 * (1 - math.Cos(2*math.Pi*float64(n)/float64(win)))
		}
		cosT, sinT := make([]float64, fft), make([]float64, fft)
		for m := range cosT {
			ang := -2 * math.Pi * float64(m) / float64(fft)
			cosT[m], sinT[m] = math.Cos(ang), math.Sin(ang)
		}
		parallelMACs(batch*frames, bins*win*2, func(lo, hi int) {
			xw := make([]float64, win)
			for it := lo; it < hi; it++ {
				b, f := it/frames, it%frames
				for n := 0; n < win; n++ {
					var x float64
					if idx := f*hop + n; idx < sig {
						x = float64(in[b*sig+idx])
					}
					xw[n] = x * window[n]
				}
				o := out[it*bins*2 : (it+1)*bins*2]
				for k := 0; k < bins; k++ {
					var re, im float64
					m := 0
					for n := 0; n < win; n++ {
						re += xw[n] * cosT[m]
						im += xw[n] * sinT[m]
						if m += k; m >= fft {
							m -= fft
						}
					}
					o[2*k], o[2*k+1] = float32(re), float32(im)
				}
			}
		})
		return nil
	})
}

// gemm_axpby_kernel is the alpha/beta epilogue of the BLAS-less Gemm fallback:
// C[r*ldc+c] = alpha*tmp[r*N+c] + beta*C[r*ldc+c], tmp contiguous (M x N).
// beta == 0 must not read C (BLAS contract: C may hold NaN).
func init() {
	regKernel(backend.KERNEL_GEMM_AXPBY, func(a *kargs) error {
		m, n, ldc := nonNeg(a.n(2)), nonNeg(a.n(3)), nonNeg(a.n(4))
		alpha, beta := a.fl(5), a.fl(6)
		if a.err != nil {
			return a.err
		}
		if m == 0 || n == 0 {
			return nil
		}
		if ldc < n {
			return fmt.Errorf("gemm_axpby_kernel: ldc %d < n %d", ldc, n)
		}
		tmp := f32N(a, 0, m*n)
		c := f32N(a, 1, (m-1)*ldc+n)
		if a.err != nil {
			return a.err
		}
		parallelFor(m, max(1, (1<<14)/n), func(lo, hi int) {
			for r := lo; r < hi; r++ {
				t, row := tmp[r*n:r*n+n], c[r*ldc:r*ldc+n]
				if beta == 0 {
					for i, v := range t {
						row[i] = alpha * v
					}
				} else {
					for i, v := range t {
						row[i] = alpha*v + beta*row[i]
					}
				}
			}
		})
		return nil
	})
}
