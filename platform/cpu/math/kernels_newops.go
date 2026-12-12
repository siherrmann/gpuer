package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
)

// CPU implementations of the ops added for Kyutai Pocket TTS (CachedSelfAttention[Batched],
// Conv1D, ConvTranspose1D, ELU, RoPEInterleaved[Batched]), nvidia/nemotron's FastConformer
// (DepthwiseConv2D), Gemma 4's vision tower (Gemma4VisionRoPE) and LayerScale folding
// (RowScale/VarianceNorm) -- see their doc comments in backend/math*.go for the exact
// semantics each must match. Plain scalar Go, mirroring the style of Conv2D/RoPE2D3D/
// VisionRoPE2D above: correct first, no SIMD tier yet.

func (e *MathEngine) ELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, alpha float32) error {
	return unary("ELU", in, out, numElements, GRAIN_TRANSC, func(x float32) float32 {
		if x > 0 {
			return x
		}
		return alpha * (fastExp(x) - 1)
	})
}

// RowScale multiplies every element of each row by that row's scalar factor
// in scale.
func (e *MathEngine) RowScale(ctx backend.DriverContext, in, scale, out backend.DevicePtr, rows, cols int) error {
	x, s, o := toFloat32Slice(in), toFloat32Slice(scale), toFloat32Slice(out)
	if err := checkLen("RowScale", rows*cols, len(x), len(o)); err != nil {
		return err
	}
	if err := checkLen("RowScale scale", rows, len(s)); err != nil {
		return err
	}
	parallelFor(rows, 1, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := x[r*cols : (r+1)*cols]
			out := o[r*cols : (r+1)*cols]
			f := s[r]
			for i, v := range row {
				out[i] = v * f
			}
		}
	})
	return nil
}

// VarianceNorm normalizes each row by its unbiased variance (no mean
// subtraction from the output), optionally scaling by a per-column alpha.
func (e *MathEngine) VarianceNorm(ctx backend.DriverContext, in, alpha, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32) error {
	x, o := toFloat32Slice(in), toFloat32Slice(out)
	if err := checkLen("VarianceNorm", batchSeq*hiddenDim, len(x), len(o)); err != nil {
		return err
	}
	var a []float32
	if alpha != nil {
		a = toFloat32Slice(alpha)
		if err := checkLen("VarianceNorm alpha", hiddenDim, len(a)); err != nil {
			return err
		}
	}
	if hiddenDim < 2 {
		return fmt.Errorf("cpu VarianceNorm: hiddenDim=%d needs at least 2 for an unbiased variance", hiddenDim)
	}
	parallelFor(batchSeq, 1, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			xs := x[row*hiddenDim : (row+1)*hiddenDim]
			os := o[row*hiddenDim : (row+1)*hiddenDim]
			var sum float64
			for _, v := range xs {
				sum += float64(v)
			}
			mean := sum / float64(hiddenDim)
			var ss float64
			for _, v := range xs {
				d := float64(v) - mean
				ss += d * d
			}
			variance := ss / float64(hiddenDim-1)
			inv := float32(1.0 / math.Sqrt(variance+float64(eps)))
			for i, v := range xs {
				scale := inv
				if a != nil {
					scale *= a[i]
				}
				os[i] = v * scale
			}
		}
	})
	return nil
}

// RoPEInterleaved applies interleaved-pair rotary embeddings in place to a
// single row of Q (and K, if given) at position pos.
func (e *MathEngine) RoPEInterleaved(ctx backend.DriverContext, q, k backend.DevicePtr, numHeads, numKVHeads, headDim, pos int, theta float32) error {
	return ropeInterleavedRows(toFloat32Slice(q), devOrNil(k), numHeads, numKVHeads, headDim, pos, 1, theta)
}

// RoPEInterleavedBatched is RoPEInterleaved over numRows consecutive
// positions starting at startPos.
func (e *MathEngine) RoPEInterleavedBatched(ctx backend.DriverContext, q, k backend.DevicePtr, numRows, numHeads, numKVHeads, headDim, startPos int, theta float32) error {
	return ropeInterleavedRows(toFloat32Slice(q), devOrNil(k), numHeads, numKVHeads, headDim, startPos, numRows, theta)
}

func devOrNil(p backend.DevicePtr) []float32 {
	if p == nil {
		return nil
	}
	return toFloat32Slice(p)
}

func ropeInterleavedRows(qs, ks []float32, numHeads, numKVHeads, headDim, startPos, numRows int, theta float32) error {
	pairs := headDim / 2
	rotate := func(buf []float32, base int, cs, sn []float32) {
		for j := 0; j < pairs; j++ {
			off1 := base + 2*j
			off2 := off1 + 1
			a, b := buf[off1], buf[off2]
			buf[off1] = a*cs[j] - b*sn[j]
			buf[off2] = a*sn[j] + b*cs[j]
		}
	}
	parallelFor(numRows, 1, func(lo, hi int) {
		cs := make([]float32, pairs)
		sn := make([]float32, pairs)
		for r := lo; r < hi; r++ {
			pos := float64(startPos + r)
			for j := 0; j < pairs; j++ {
				freq := pos / math.Pow(float64(theta), float64(2*j)/float64(headDim))
				cs[j] = float32(math.Cos(freq))
				sn[j] = float32(math.Sin(freq))
			}
			for h := 0; h < numHeads; h++ {
				rotate(qs, (r*numHeads+h)*headDim, cs, sn)
			}
			if ks != nil {
				for h := 0; h < numKVHeads; h++ {
					rotate(ks, (r*numKVHeads+h)*headDim, cs, sn)
				}
			}
		}
	})
	return nil
}

// Gemma4VisionRoPE applies Gemma 4's 2D vision rotary embeddings in place to
// Q (and K, if given): the first half of each head rotated by x position,
// the second half by y position.
func (e *MathEngine) Gemma4VisionRoPE(ctx backend.DriverContext, q, k, xPos, yPos backend.DevicePtr, seqLen, numHeads, headDim int, theta float32) error {
	qSlice := toFloat32Slice(q)
	var kSlice []float32
	if k != nil {
		kSlice = toFloat32Slice(k)
	}
	xPosSlice := toInt32Slice(xPos)
	yPosSlice := toInt32Slice(yPos)

	half := headDim / 2
	quarter := half / 2

	rotateHalf := func(buf []float32, base, halfBase int, pos float64) {
		for m := 0; m < quarter; m++ {
			freq := pos / math.Pow(float64(theta), float64(2*m)/float64(half))
			c := float32(math.Cos(freq))
			s := float32(math.Sin(freq))
			i1 := base + halfBase + m
			i2 := i1 + quarter
			a, b := buf[i1], buf[i2]
			buf[i1] = a*c - b*s
			buf[i2] = a*s + b*c
		}
	}
	for tok := 0; tok < seqLen; tok++ {
		xp := float64(xPosSlice[tok])
		yp := float64(yPosSlice[tok])
		for h := 0; h < numHeads; h++ {
			base := (tok*numHeads + h) * headDim
			rotateHalf(qSlice, base, 0, xp)
			rotateHalf(qSlice, base, half, yp)
			if kSlice != nil {
				rotateHalf(kSlice, base, 0, xp)
				rotateHalf(kSlice, base, half, yp)
			}
		}
	}
	return nil
}

// DepthwiseConv2D runs a 2D convolution with one filter per input channel
// (groups == channels), adding bias if given.
func (e *MathEngine) DepthwiseConv2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW int) error {
	inSlice := toFloat32Slice(in)
	wSlice := toFloat32Slice(weight)
	var bSlice []float32
	if bias != nil {
		bSlice = toFloat32Slice(bias)
	}
	outSlice := toFloat32Slice(out)

	parallelFor(channels, 1, func(lo, hi int) {
		for c := lo; c < hi; c++ {
			var b0 float32
			if bSlice != nil && c < len(bSlice) {
				b0 = bSlice[c]
			}
			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					val := b0
					for kh := 0; kh < kH; kh++ {
						ih := oh*sH - padTop + kh
						if ih < 0 || ih >= inH {
							continue
						}
						for kw := 0; kw < kW; kw++ {
							iw := ow*sW - padLeft + kw
							if iw < 0 || iw >= inW {
								continue
							}
							val += inSlice[(c*inH+ih)*inW+iw] * wSlice[(c*kH+kh)*kW+kw]
						}
					}
					outSlice[(c*outH+oh)*outW+ow] = val
				}
			}
		}
	})
	return nil
}

// Conv1D runs a grouped, dilated 1D convolution, adding bias if given.
func (e *MathEngine) Conv1D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, inChan, outChan, inT, kernel, stride, dilation, groups, outT int) error {
	if groups <= 0 {
		groups = 1
	}
	inSlice := toFloat32Slice(in)
	wSlice := toFloat32Slice(weight)
	var bSlice []float32
	if bias != nil {
		bSlice = toFloat32Slice(bias)
	}
	outSlice := toFloat32Slice(out)

	inPerGroup := inChan / groups
	outPerGroup := outChan / groups

	parallelFor(outChan, 1, func(lo, hi int) {
		for oc := lo; oc < hi; oc++ {
			g := oc / outPerGroup
			icBase := g * inPerGroup
			var b0 float32
			if bSlice != nil && oc < len(bSlice) {
				b0 = bSlice[oc]
			}
			wRow := wSlice[oc*inPerGroup*kernel : (oc+1)*inPerGroup*kernel]
			for ot := 0; ot < outT; ot++ {
				val := b0
				base := ot * stride
				for ic := 0; ic < inPerGroup; ic++ {
					inRow := inSlice[(icBase+ic)*inT : (icBase+ic+1)*inT]
					wk := wRow[ic*kernel : (ic+1)*kernel]
					for k := 0; k < kernel; k++ {
						t := base + k*dilation
						if t >= inT {
							continue
						}
						val += inRow[t] * wk[k]
					}
				}
				outSlice[oc*outT+ot] = val
			}
		}
	})
	return nil
}

// ConvTranspose1D runs a grouped 1D transposed convolution, initializing
// out to bias (or zero) and scatter-accumulating each input sample's
// contribution.
func (e *MathEngine) ConvTranspose1D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, inChan, outChan, inT, kernel, stride, groups, outT int) error {
	if groups <= 0 {
		groups = 1
	}
	inSlice := toFloat32Slice(in)
	wSlice := toFloat32Slice(weight)
	outSlice := toFloat32Slice(out)

	inPerGroup := inChan / groups
	outPerGroup := outChan / groups

	if bias != nil {
		bSlice := toFloat32Slice(bias)
		for oc := 0; oc < outChan; oc++ {
			var b0 float32
			if oc < len(bSlice) {
				b0 = bSlice[oc]
			}
			row := outSlice[oc*outT : (oc+1)*outT]
			for i := range row {
				row[i] = b0
			}
		}
	} else {
		for i := range outSlice[:outChan*outT] {
			outSlice[i] = 0
		}
	}

	for g := 0; g < groups; g++ {
		for icLocal := 0; icLocal < inPerGroup; icLocal++ {
			ic := g*inPerGroup + icLocal
			inRow := inSlice[ic*inT : (ic+1)*inT]
			wBase := ic * outPerGroup * kernel
			for ocLocal := 0; ocLocal < outPerGroup; ocLocal++ {
				oc := g*outPerGroup + ocLocal
				outRow := outSlice[oc*outT : (oc+1)*outT]
				wk := wSlice[wBase+ocLocal*kernel : wBase+(ocLocal+1)*kernel]
				for it := 0; it < inT; it++ {
					v := inRow[it]
					if v == 0 {
						continue
					}
					for k := 0; k < kernel; k++ {
						ot := it*stride + k
						if ot < outT {
							outRow[ot] += v * wk[k]
						}
					}
				}
			}
		}
	}
	return nil
}

// CachedSelfAttention runs single-query softmax attention of q against the
// K/V cache's [windowStart, validLen) window, writing zero output for an
// empty window.
func (e *MathEngine) CachedSelfAttention(ctx backend.DriverContext, q, kCache, vCache, out backend.DevicePtr, nHeads, headDim, cacheCapacity, validLen, windowStart int, scale float32) error {
	qs := toFloat32Slice(q)
	kc := toFloat32Slice(kCache)
	vc := toFloat32Slice(vCache)
	os := toFloat32Slice(out)
	if windowStart < 0 {
		windowStart = 0
	}
	// A window that starts at or past validLen holds no position: the output is
	// zero (same as the device kernels), so the score buffer is empty, not negative.
	window := max(validLen-windowStart, 0)
	parallelFor(nHeads, 1, func(lo, hi int) {
		scores := make([]float32, window)
		for h := lo; h < hi; h++ {
			qh := qs[h*headDim : (h+1)*headDim]
			maxS := float32(math.Inf(-1))
			for p := windowStart; p < validLen; p++ {
				kh := kc[(p*nHeads+h)*headDim : (p*nHeads+h+1)*headDim]
				dot := dotF32(qh, kh) * scale
				scores[p-windowStart] = dot
				if dot > maxS {
					maxS = dot
				}
			}
			sum := expShiftSumF32(scores, scores, 1, maxS)
			oh := os[h*headDim : (h+1)*headDim]
			for i := range oh {
				oh[i] = 0
			}
			if sum == 0 {
				continue
			}
			inv := 1 / sum
			for p := windowStart; p < validLen; p++ {
				w := scores[p-windowStart] * inv
				if w == 0 {
					continue
				}
				vh := vc[(p*nHeads+h)*headDim : (p*nHeads+h+1)*headDim]
				for i, v := range vh {
					oh[i] += w * v
				}
			}
		}
	})
	return nil
}

// CachedSelfAttentionBatched is CachedSelfAttention over numQueries
// consecutive query rows starting at queryStart, each causally attending to
// the cache up to its own position, with a sliding window of the given
// context length if context > 0.
func (e *MathEngine) CachedSelfAttentionBatched(ctx backend.DriverContext, q, kCache, vCache, out backend.DevicePtr, nHeads, headDim, cacheCapacity, queryStart, numQueries, context int, scale float32) error {
	qs := toFloat32Slice(q)
	kc := toFloat32Slice(kCache)
	vc := toFloat32Slice(vCache)
	os := toFloat32Slice(out)

	parallelFor(numQueries*nHeads, 1, func(lo, hi int) {
		for idx := lo; idx < hi; idx++ {
			r, h := idx/nHeads, idx%nHeads
			pos := queryStart + r
			windowStart := 0
			if context > 0 && pos-context+1 > 0 {
				windowStart = pos - context + 1
			}
			qh := qs[(r*nHeads+h)*headDim : (r*nHeads+h+1)*headDim]
			scores := make([]float32, pos-windowStart+1)
			maxS := float32(math.Inf(-1))
			for p := windowStart; p <= pos; p++ {
				kh := kc[(p*nHeads+h)*headDim : (p*nHeads+h+1)*headDim]
				dot := dotF32(qh, kh) * scale
				scores[p-windowStart] = dot
				if dot > maxS {
					maxS = dot
				}
			}
			sum := expShiftSumF32(scores, scores, 1, maxS)
			oh := os[(r*nHeads+h)*headDim : (r*nHeads+h+1)*headDim]
			for i := range oh {
				oh[i] = 0
			}
			if sum == 0 {
				continue
			}
			inv := 1 / sum
			for p := windowStart; p <= pos; p++ {
				w := scores[p-windowStart] * inv
				if w == 0 {
					continue
				}
				vh := vc[(p*nHeads+h)*headDim : (p*nHeads+h+1)*headDim]
				for i, v := range vh {
					oh[i] += w * v
				}
			}
		}
	})
	return nil
}
