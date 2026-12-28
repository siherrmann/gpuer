package math

import (
	"fmt"
	stdmath "math"
	"sort"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// packedOps (backend.MathEngine): the extract / packed-encoder operations on the CPU platform. Same contract and the same
// kernels-in-spirit as the rocm / cuda / metal implementations (platform/*/shaders/packed.*): one op surface, this is simply how
// the CPU platform executes it (AVX2 GEMM + worker pool for the dense layers, pool-parallel loops for the rest).

// GemmWeightType: the CPU multiplies fp32 weights directly; fp16 weights are accepted (widened on the fly).
func (e *MathEngine) GemmWeightType() backend.QuantType { return backend.QUANT_FP_32 }

func (e *MathEngine) ConvertF32ToF16(ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
	src := toFloat32Slice(in)
	op, ok := out.(*cpu.DevicePtr)
	if !ok || len(src) < n || int(op.Size()) < 2*n {
		return fmt.Errorf("ConvertF32ToF16: bad buffers for %d elements", n)
	}
	dst := membytes.As[uint16](op.Bytes())[:n]
	parallelFor(n, 1<<14, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			dst[i] = float32ToFP16(src[i])
		}
	})
	return nil
}

// float32ToFP16 converts with round-to-nearest-even (overflow to inf, subnormals kept).
func float32ToFP16(f float32) uint16 {
	b := stdmath.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int32(b>>23) & 0xFF
	mant := b & 0x7FFFFF
	if exp == 0xFF { // inf / nan
		if mant != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}
	e := exp - 127 + 15
	if e >= 31 {
		return sign | 0x7C00
	}
	if e <= 0 {
		if e < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint32(14 - e)
		half := uint32(1) << (shift - 1)
		r := mant >> shift
		rem := mant & ((1 << shift) - 1)
		if rem > half || (rem == half && r&1 == 1) {
			r++
		}
		return sign | intconv.Wrap[uint16](r)
	}
	r := uint32(e)<<10 | mant>>13
	rem := mant & 0x1FFF
	if rem > 0x1000 || (rem == 0x1000 && r&1 == 1) {
		r++ // may carry into the exponent, which is the correct rounding up
	}
	return sign | intconv.Wrap[uint16](r)
}

func (e *MathEngine) GemmBiasAct(ctx backend.DriverContext, a, w, bias, c backend.DevicePtr, m, k, n int, act backend.ActKind, wType backend.QuantType) error {
	if m <= 0 || n <= 0 {
		return nil
	}
	as, cs := toFloat32Slice(a), toFloat32Slice(c)
	var ws []float32
	switch wType {
	case backend.QUANT_FP_32:
		ws = toFloat32Slice(w)
	case backend.QUANT_FP_16:
		wp, ok := w.(*cpu.DevicePtr)
		if !ok || int(wp.Size()) < 2*n*k {
			return fmt.Errorf("GemmBiasAct: fp16 weight buffer too small for %dx%d", n, k)
		}
		h := membytes.As[uint16](wp.Bytes())[:n*k]
		ws = make([]float32, n*k)
		parallelFor(n*k, 1<<14, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				ws[i] = fp16ToFloat32(h[i])
			}
		})
	default:
		return fmt.Errorf("GemmBiasAct: unsupported weight type %v", wType)
	}
	if err := gemmF32(false, true, m, n, k, 1, as, k, ws, k, 0, cs, n); err != nil {
		return err
	}
	var bs []float32
	if bias != nil {
		bs = toFloat32Slice(bias)
	}
	if bs == nil && act == backend.ACT_NONE {
		return nil
	}
	parallelFor(m, max(1, 4096/n), func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := cs[r*n : (r+1)*n]
			for j := range row {
				v := row[j]
				if bs != nil {
					v += bs[j]
				}
				switch act {
				case backend.ACT_GELU:
					v = geluErf(v)
				case backend.ACT_RELU:
					if v < 0 {
						v = 0
					}
				}
				row[j] = v
			}
		}
	})
	return nil
}

func (e *MathEngine) DisentangledAttentionPacked(ctx backend.DriverContext, q, k, v, posKey, posQuery, out backend.DevicePtr, lay *backend.PackedLayout,
	nHeads, headDim, posEbdSize, positionBuckets, maxRelativePositions int, scale float32, useC2P, useP2C bool) error {
	Q, K, V, PK, PQ, O := toFloat32Slice(q), toFloat32Slice(k), toFloat32Slice(v), toFloat32Slice(posKey), toFloat32Slice(posQuery), toFloat32Slice(out)
	tokStart, tokLen := toInt32Slice(lay.TokStart), toInt32Slice(lay.TokLen)
	hidden := nHeads * headDim
	T := lay.T
	inv := 1 / scale
	parallelMACs(T*nHeads, 2*lay.MaxLen*headDim, func(lo, hi int) {
		sp := make([]float32, lay.MaxLen)
		for it := lo; it < hi; it++ {
			i, h := it/nHeads, it%nHeads
			start, n := int(tokStart[i]), int(tokLen[i])
			li := i - start
			qi := Q[i*hidden+h*headDim : i*hidden+(h+1)*headDim]
			mx := float32(-1e30)
			for j := 0; j < n; j++ {
				kj := K[(start+j)*hidden+h*headDim : (start+j)*hidden+(h+1)*headDim]
				s := dotF32(qi, kj)
				if useC2P || useP2C {
					pos := clampIntCPU(relativePositionBucketCPU(li-j, positionBuckets, maxRelativePositions)+posEbdSize, 0, 2*posEbdSize-1)
					if useC2P {
						pk := PK[pos*hidden+h*headDim : pos*hidden+(h+1)*headDim]
						s += dotF32(qi, pk)
					}
					if useP2C {
						pq := PQ[pos*hidden+h*headDim : pos*hidden+(h+1)*headDim]
						s += dotF32(kj, pq)
					}
				}
				s *= inv
				sp[j] = s
				if s > mx {
					mx = s
				}
			}
			var l64 float64
			for j := 0; j < n; j++ {
				ex := float32(stdmath.Exp(float64(sp[j] - mx)))
				sp[j] = ex
				l64 += float64(ex)
			}
			l := float32(l64)
			oi := O[i*hidden+h*headDim : i*hidden+(h+1)*headDim]
			for d := range oi {
				oi[d] = 0
			}
			for j := 0; j < n; j++ {
				p := sp[j]
				vj := V[(start+j)*hidden+h*headDim : (start+j)*hidden+(h+1)*headDim]
				for d := 0; d < headDim; d++ {
					oi[d] += p * vj[d]
				}
			}
			il := 1 / l
			for d := range oi {
				oi[d] *= il
			}
		}
	})
	return nil
}

func (e *MathEngine) BiLSTMPacked(ctx backend.DriverContext, gx, hhT, out, wordStart, wordLen backend.DevicePtr, nSeq, totalWords, H, dirs int) error {
	if dirs != 1 && dirs != 2 {
		return fmt.Errorf("BiLSTMPacked: dirs %d (1 = forward only, 2 = bidirectional)", dirs)
	}
	G, HH, O := toFloat32Slice(gx), toFloat32Slice(hhT), toFloat32Slice(out)
	ws, wl := toInt32Slice(wordStart), toInt32Slice(wordLen)
	H4 := 4 * H
	gxStride := totalWords * H4
	sigm := func(x float32) float32 { return float32(1 / (1 + stdmath.Exp(-float64(x)))) }
	parallelForT(nSeq*dirs, 1, 0, func(lo, hi int) {
		hs := make([]float32, H)
		cs := make([]float32, H)
		pre := make([]float32, H4)
		for it := lo; it < hi; it++ {
			s, dir := it/dirs, it%dirs
			whh := HH[dir*H*H4 : (dir+1)*H*H4]
			g := G[dir*gxStride : (dir+1)*gxStride]
			n, start := int(wl[s]), int(ws[s])
			for u := range hs {
				hs[u], cs[u] = 0, 0
			}
			for step := 0; step < n; step++ {
				t := step
				if dir == 1 {
					t = n - 1 - step
				}
				copy(pre, g[(start+t)*H4:(start+t+1)*H4])
				for kk := 0; kk < H; kk++ {
					hv := hs[kk]
					if hv == 0 {
						continue
					}
					row := whh[kk*H4 : (kk+1)*H4]
					for r := range pre {
						pre[r] += row[r] * hv
					}
				}
				for u := 0; u < H; u++ {
					ig, fg := sigm(pre[u]), sigm(pre[H+u])
					gg := float32(stdmath.Tanh(float64(pre[2*H+u])))
					og := sigm(pre[3*H+u])
					cn := fg*cs[u] + ig*gg
					hn := og * float32(stdmath.Tanh(float64(cn)))
					cs[u], hs[u] = cn, hn
					O[(start+t)*dirs*H+dir*H+u] = hn
				}
			}
		}
	})
	return nil
}

func (e *MathEngine) SpanHiddenPacked(ctx backend.DriverContext, a, b, bias, out, wordEnd backend.DevicePtr, nWords, maxWidth, mid int) error {
	A, B, b1, O := toFloat32Slice(a), toFloat32Slice(b), toFloat32Slice(bias), toFloat32Slice(out)
	we := toInt32Slice(wordEnd)
	parallelMACs(nWords*maxWidth, mid, func(lo, hi int) {
		for s := lo; s < hi; s++ {
			w, width := s/maxWidth, s%maxWidth
			en := w + width
			if en >= int(we[w]) {
				en = w
			}
			ar, br, or := A[w*mid:(w+1)*mid], B[en*mid:(en+1)*mid], O[s*mid:(s+1)*mid]
			for c := range or {
				v := ar[c] + br[c] + b1[c]
				if v < 0 {
					v = 0
				}
				or[c] = v
			}
		}
	})
	return nil
}

func (e *MathEngine) RelBiasAttentionPacked(ctx backend.DriverContext, q, k, v, bias, out backend.DevicePtr, lay *backend.PackedLayout,
	nHeads, headDim, maxDist int, scale float32) error {
	Q, K, V, B, O := toFloat32Slice(q), toFloat32Slice(k), toFloat32Slice(v), toFloat32Slice(bias), toFloat32Slice(out)
	tokStart, tokLen := toInt32Slice(lay.TokStart), toInt32Slice(lay.TokLen)
	hidden := nHeads * headDim
	parallelMACs(lay.T*nHeads, 2*lay.MaxLen*headDim, func(lo, hi int) {
		sp := make([]float32, lay.MaxLen)
		for it := lo; it < hi; it++ {
			i, h := it/nHeads, it%nHeads
			start, n := int(tokStart[i]), int(tokLen[i])
			li := i - start
			qi := Q[i*hidden+h*headDim : i*hidden+(h+1)*headDim]
			mx := float32(-1e30)
			for j := 0; j < n; j++ {
				kj := K[(start+j)*hidden+h*headDim : (start+j)*hidden+(h+1)*headDim]
				s := dotF32(qi, kj)*scale + B[(clampIntCPU(j-li, -maxDist, maxDist)+maxDist)*nHeads+h]
				sp[j] = s
				if s > mx {
					mx = s
				}
			}
			var l64 float64
			for j := 0; j < n; j++ {
				ex := float32(stdmath.Exp(float64(sp[j] - mx)))
				sp[j] = ex
				l64 += float64(ex)
			}
			l := float32(l64)
			oi := O[i*hidden+h*headDim : i*hidden+(h+1)*headDim]
			for d := range oi {
				oi[d] = 0
			}
			for j := 0; j < n; j++ {
				p := sp[j]
				vj := V[(start+j)*hidden+h*headDim : (start+j)*hidden+(h+1)*headDim]
				for d := 0; d < headDim; d++ {
					oi[d] += p * vj[d]
				}
			}
			il := 1 / l
			for d := range oi {
				oi[d] *= il
			}
		}
	})
	return nil
}

// SpanNMS: threshold + greedy non-maximum suppression, the sequential reference procedure of the backend contract (sort the
// candidates by score descending, ties in generation order start, width, label; keep a candidate that overlaps no kept one) run
// per sequence on the worker pool. work is unused here (the GPU platforms need it for their rounds).
func (e *MathEngine) SpanNMS(ctx backend.DriverContext, probs, wordStart, wordLen, work, outSel, outScore backend.DevicePtr,
	nSeq, totalWords, maxWidth, nLabels int, threshold float32) error {
	P, ws, wl := toFloat32Slice(probs), toInt32Slice(wordStart), toInt32Slice(wordLen)
	sel, sc := toInt32Slice(outSel), toFloat32Slice(outScore)
	MW, L := maxWidth, nLabels
	if len(P) < totalWords*MW*L || len(sel) < 2*totalWords || len(sc) < totalWords {
		return fmt.Errorf("SpanNMS: buffers too small for %d words x %d widths x %d labels", totalWords, MW, L)
	}
	type cand struct {
		start, end, label int
		score             float32
	}
	parallelForT(nSeq, 1, 0, func(lo, hi int) {
		for s := lo; s < hi; s++ {
			w0, nw := int(ws[s]), int(wl[s])
			for w := 0; w < nw; w++ {
				sel[2*(w0+w)], sel[2*(w0+w)+1], sc[w0+w] = -1, 0, 0
			}
			var cands []cand
			for start := 0; start < nw; start++ {
				for width := 0; width < MW && start+width < nw; width++ {
					base := ((w0+start)*MW + width) * L
					for c := 0; c < L; c++ {
						if p := P[base+c]; p > threshold {
							cands = append(cands, cand{start, start + width, c, p})
						}
					}
				}
			}
			sort.SliceStable(cands, func(i, j int) bool { return cands[i].score > cands[j].score })
			var kept []cand
			for _, c := range cands {
				overlaps := false
				for _, k := range kept {
					if !(c.start > k.end || k.start > c.end) {
						overlaps = true
						break
					}
				}
				if !overlaps {
					kept = append(kept, c)
					sel[2*(w0+c.start)], sel[2*(w0+c.start)+1], sc[w0+c.start] = intconv.To[int32](c.label), intconv.To[int32](c.end-c.start), c.score
				}
			}
		}
	})
	return nil
}

// ThresholdCompact: ordered stream compaction of vals[i] > threshold.
func (e *MathEngine) ThresholdCompact(ctx backend.DriverContext, vals, outIdx, outVal, count backend.DevicePtr, n int, threshold float32) error {
	V, oi, ov, cnt := toFloat32Slice(vals), toInt32Slice(outIdx), toFloat32Slice(outVal), toInt32Slice(count)
	if len(V) < n || len(oi) < n || len(ov) < n || len(cnt) < 1 {
		return fmt.Errorf("ThresholdCompact: buffers too small for %d elements", n)
	}
	k := 0
	for i := 0; i < n; i++ {
		if V[i] > threshold {
			oi[k], ov[k] = int32(i), V[i]
			k++
		}
	}
	cnt[0] = int32(k)
	return nil
}

// NativeQuantMatMul (backend.NativeQuantSupport): QuantizedMatMul decodes weight rows into a per-task scratch row and never
// materialises the matrix, for every block format with block-aligned rows (quantRowBytes).
func (e *MathEngine) NativeQuantMatMul(qt backend.QuantType, k int) bool {
	switch qt {
	case backend.QUANT_Q_4_0, backend.QUANT_Q_4_1, backend.QUANT_Q_8_0, backend.QUANT_Q_4_K, backend.QUANT_Q_5_K, backend.QUANT_Q_6_K, backend.QUANT_PQ_2_0, backend.QUANT_FP_16, backend.QUANT_BF_16:
		_, aligned := quantRowBytes(qt, k)
		return k > 0 && aligned
	}
	return false
}
