package math

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

type MathEngine struct {
	driver      *cpu.Driver
	KVCachePool backend.DevicePtr
}

func NewMathEngine(driver *cpu.Driver) *MathEngine {
	return &MathEngine{
		driver: driver,
	}
}

func (e *MathEngine) SetKVCachePool(pool backend.DevicePtr) {
	e.KVCachePool = pool
}

func (e *MathEngine) Close() error {
	return nil
}

func (e *MathEngine) Gemm(transposeA, transposeB bool, m, n, k int, alpha float32, A backend.DevicePtr, lda int, B backend.DevicePtr, ldb int, beta float32, C backend.DevicePtr, ldc int, stream backend.Stream) error {
	return gemmF32(transposeA, transposeB, m, n, k, alpha, toFloat32Slice(A), lda, toFloat32Slice(B), ldb, beta, toFloat32Slice(C), ldc)
}

func (e *MathEngine) MatMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, m, n, k int, transposeA, transposeB bool) error {
	lda := k
	if transposeA {
		lda = m
	}
	ldb := n
	if transposeB {
		ldb = k
	}
	ldc := n
	return e.Gemm(transposeA, transposeB, m, n, k, 1.0, A, lda, B, ldb, 0.0, C, ldc, ctx.Stream)
}

// MatMulCustom is MatMul; the CPU backend has no custom-kernel variant to
// pick instead.
func (e *MathEngine) MatMulCustom(ctx backend.DriverContext, A, B, C backend.DevicePtr, m, n, k int, transposeA, transposeB bool) error {
	return e.MatMul(ctx, A, B, C, m, n, k, transposeA, transposeB)
}

// halfToFloat32 converts an IEEE 754 half-precision (fp16) bit pattern to
// float32.
func halfToFloat32(h uint16) float32 {
	return fp16ToFloat32(h)
}

// blockScaleHalf reads the fp16 scale at offset in inBytes and returns it
// as a float32.
func blockScaleHalf(inBytes []byte, offset int) float32 {
	return halfToFloat32(uint16(inBytes[offset]) | uint16(inBytes[offset+1])<<8)
}

func (e *MathEngine) Dequantize(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, quantType backend.QuantType) error {
	inBytes := in.(*cpu.DevicePtr).Bytes()
	outSlice := toFloat32Slice(out)

	if quantType == backend.QUANT_PQ_2_0 {
		dequantPQ2_0(inBytes, outSlice, numElements)
		return nil
	}
	if quantType == backend.QUANT_Q_4_1 {
		dequantQ4_1(inBytes, outSlice, (numElements+31)/32*32)
		return nil
	}
	switch quantType {
	case backend.QUANT_Q_4_K:
		dequantizeQ4_K(inBytes, outSlice, numElements)
		return nil
	case backend.QUANT_Q_5_K:
		dequantizeQ5_K(inBytes, outSlice, numElements)
		return nil
	case backend.QUANT_Q_6_K:
		dequantizeQ6_K(inBytes, outSlice, numElements)
		return nil
	}
	if quantType == backend.QUANT_Q_4_0 {
		numBlocks := (numElements + 31) / 32
		for b := 0; b < numBlocks; b++ {
			blockOffset := b * 18
			if blockOffset+18 > len(inBytes) {
				break
			}
			scale := blockScaleHalf(inBytes, blockOffset)
			for i := 0; i < 32; i++ {
				idx := b*32 + i
				if idx >= numElements {
					break
				}
				byteIdx := blockOffset + 2 + i%16
				shift := (i / 16) * 4
				nibble := int((inBytes[byteIdx] >> shift) & 0x0F)
				outSlice[idx] = (float32(nibble) - 8.0) * scale
			}
		}
	} else if quantType == backend.QUANT_Q_8_0 {
		numBlocks := (numElements + 31) / 32
		for b := 0; b < numBlocks; b++ {
			blockOffset := b * 34
			if blockOffset+34 > len(inBytes) {
				break
			}
			scale := blockScaleHalf(inBytes, blockOffset)
			for i := 0; i < 32; i++ {
				idx := b*32 + i
				if idx >= numElements {
					break
				}
				val := int8(inBytes[blockOffset+2+i])
				outSlice[idx] = float32(val) * scale
			}
		}
	} else if quantType == backend.QUANT_FP_8 {
		for i := 0; i < numElements; i++ {
			if i >= len(inBytes) {
				break
			}
			outSlice[i] = float32(int8(inBytes[i])) / 127.0
		}
	} else if quantType == backend.QUANT_BF_16 || quantType == backend.QUANT_FP_16 {
		for i := 0; i < numElements && 2*i+2 <= len(inBytes); i++ {
			bits := uint16(inBytes[2*i]) | uint16(inBytes[2*i+1])<<8
			if quantType == backend.QUANT_BF_16 {
				outSlice[i] = math.Float32frombits(uint32(bits) << 16)
			} else {
				outSlice[i] = fp16ToFloat32(bits)
			}
		}
	} else {
		for i := 0; i < numElements; i++ {
			if i*4+4 <= len(inBytes) {
				outSlice[i] = *(*float32)(unsafe.Pointer(&inBytes[i*4]))
			}
		}
	}
	return nil
}

// dequantizeBytesToFloats dequantizes numElements elements of quantType
// from inBytes into a freshly allocated []float32.
func dequantizeBytesToFloats(inBytes []byte, numElements int, quantType backend.QuantType) []float32 {
	out := make([]float32, numElements)
	switch quantType {
	case backend.QUANT_Q_4_0:
		numBlocks := (numElements + 31) / 32
		for b := 0; b < numBlocks; b++ {
			blockOffset := b * 18
			if blockOffset+18 > len(inBytes) {
				break
			}
			scale := blockScaleHalf(inBytes, blockOffset)
			for i := 0; i < 32; i++ {
				idx := b*32 + i
				if idx >= numElements {
					break
				}
				byteIdx := blockOffset + 2 + i%16
				shift := (i / 16) * 4
				nibble := int((inBytes[byteIdx] >> shift) & 0x0F)
				out[idx] = (float32(nibble) - 8.0) * scale
			}
		}
	case backend.QUANT_Q_8_0:
		numBlocks := (numElements + 31) / 32
		for b := 0; b < numBlocks; b++ {
			blockOffset := b * 34
			if blockOffset+34 > len(inBytes) {
				break
			}
			scale := blockScaleHalf(inBytes, blockOffset)
			for i := 0; i < 32; i++ {
				idx := b*32 + i
				if idx >= numElements {
					break
				}
				val := int8(inBytes[blockOffset+2+i])
				out[idx] = float32(val) * scale
			}
		}
	case backend.QUANT_Q_4_K:
		dequantizeQ4_K(inBytes, out, numElements)
	case backend.QUANT_Q_6_K:
		dequantizeQ6_K(inBytes, out, numElements)
	case backend.QUANT_PQ_2_0:
		dequantPQ2_0(inBytes, out, numElements)
	default:
		for i := 0; i < numElements; i++ {
			if i*4+4 <= len(inBytes) {
				out[i] = *(*float32)(unsafe.Pointer(&inBytes[i*4]))
			}
		}
	}
	return out
}

// QuantizedMatMul computes C = A * op(B) where B is a quantized weight
// matrix (quantTypeB) dequantized on the fly.
func (e *MathEngine) QuantizedMatMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, transposeA, transposeB bool, quantTypeB backend.QuantType) error {
	return quantMatMul(toFloat32Slice(A), B.(*cpu.DevicePtr).Bytes(), toFloat32Slice(C), M, N, K, transposeA, quantTypeB)
}

// QuantizedMatMulHalf is QuantizedMatMul: the CPU has no fp16 matrix units, so it keeps fp32.
func (e *MathEngine) QuantizedMatMulHalf(ctx backend.DriverContext, A, B, C backend.DevicePtr, M, N, K int, quantTypeB backend.QuantType) error {
	return e.QuantizedMatMul(ctx, A, B, C, M, N, K, false, false, quantTypeB)
}

// VisionRoPE2D applies 2D vision rotary embeddings in place to Q and K: the
// first half of each head rotated by height position, the second half by
// width position.
func (e *MathEngine) VisionRoPE2D(ctx backend.DriverContext, q, k, hPos, wPos backend.DevicePtr, seqLen, numHeads, headDim int, theta float32) error {
	qSlice := toFloat32Slice(q)
	kSlice := toFloat32Slice(k)
	hPosSlice := toInt32Slice(hPos)
	wPosSlice := toInt32Slice(wPos)

	halfHead := headDim / 2
	quarter := halfHead / 2

	for tok := 0; tok < seqLen; tok++ {
		hp := float64(hPosSlice[tok])
		wp := float64(wPosSlice[tok])
		for h := 0; h < numHeads; h++ {
			base := (tok*numHeads + h) * headDim
			for i := 0; i < halfHead; i++ {
				var posVal float64
				var freqIdx int
				if i < quarter {
					posVal, freqIdx = hp, i
				} else {
					posVal, freqIdx = wp, i-quarter
				}
				freq := posVal / math.Pow(float64(theta), float64(2*freqIdx)/float64(halfHead))
				cosVal := float32(math.Cos(freq))
				sinVal := float32(math.Sin(freq))

				q1 := qSlice[base+i]
				q2 := qSlice[base+i+halfHead]
				qSlice[base+i] = q1*cosVal - q2*sinVal
				qSlice[base+i+halfHead] = q1*sinVal + q2*cosVal

				if kSlice != nil {
					k1 := kSlice[base+i]
					k2 := kSlice[base+i+halfHead]
					kSlice[base+i] = k1*cosVal - k2*sinVal
					kSlice[base+i+halfHead] = k1*sinVal + k2*cosVal
				}
			}
		}
	}
	return nil
}

func (e *MathEngine) Conv2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error {
	inSlice := toFloat32Slice(in)
	wSlice := toFloat32Slice(weight)
	bSlice := toFloat32Slice(bias)
	outSlice := toFloat32Slice(out)

	outH := (inH-kH+2*pH)/sH + 1
	outW := (inW-kW+2*pW)/sW + 1

	for b := 0; b < batch; b++ {
		for oc := 0; oc < outChan; oc++ {
			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					var val float32 = 0.0
					if bSlice != nil && oc < len(bSlice) {
						val = bSlice[oc]
					}

					for ic := 0; ic < inChan; ic++ {
						for kh := 0; kh < kH; kh++ {
							ih := oh*sH - pH + kh
							if ih < 0 || ih >= inH {
								continue
							}
							for kw := 0; kw < kW; kw++ {
								iw := ow*sW - pW + kw
								if iw < 0 || iw >= inW {
									continue
								}
								inIdx := ((b*inChan+ic)*inH+ih)*inW + iw
								wIdx := ((oc*inChan+ic)*kH+kh)*kW + kw
								val += inSlice[inIdx] * wSlice[wIdx]
							}
						}
					}

					outIdx := ((b*outChan+oc)*outH+oh)*outW + ow
					outSlice[outIdx] = val
				}
			}
		}
	}
	return nil
}

func (e *MathEngine) TransposePermute(ctx backend.DriverContext, in, out backend.DevicePtr, shape, perm []int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	ndims := len(shape)
	inStrides := make([]int, ndims)
	inStrides[ndims-1] = 1
	for i := ndims - 2; i >= 0; i-- {
		inStrides[i] = inStrides[i+1] * shape[i+1]
	}

	outShape := make([]int, ndims)
	outStrides := make([]int, ndims)
	for i := 0; i < ndims; i++ {
		outShape[i] = shape[perm[i]]
	}
	outStrides[ndims-1] = 1
	for i := ndims - 2; i >= 0; i-- {
		outStrides[i] = outStrides[i+1] * outShape[i+1]
	}

	totalSize := 1
	for _, s := range shape {
		totalSize *= s
	}

	for idx := 0; idx < totalSize; idx++ {
		rem := idx
		outCoords := make([]int, ndims)
		for i := 0; i < ndims; i++ {
			outCoords[i] = rem / outStrides[i]
			rem = rem % outStrides[i]
		}

		inCoords := make([]int, ndims)
		for i := 0; i < ndims; i++ {
			inCoords[perm[i]] = outCoords[i]
		}

		inIdx := 0
		for i := 0; i < ndims; i++ {
			inIdx += inCoords[i] * inStrides[i]
		}
		outSlice[idx] = inSlice[inIdx]
	}
	return nil
}

func (e *MathEngine) STFT(ctx backend.DriverContext, in, out backend.DevicePtr, batch, signalLen, fftSize, hopSize, windowSize int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	numFrames := (signalLen-windowSize)/hopSize + 1
	fftBins := fftSize/2 + 1

	for b := 0; b < batch; b++ {
		for f := 0; f < numFrames; f++ {
			start := b*signalLen + f*hopSize
			for k := 0; k < fftBins; k++ {
				var realPart, imagPart float32
				for n := 0; n < windowSize; n++ {
					sigVal := inSlice[start+n]
					win := float32(0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(windowSize))))
					angle := 2.0 * math.Pi * float64(k*n) / float64(fftSize)
					realPart += sigVal * win * float32(math.Cos(angle))
					imagPart -= sigVal * win * float32(math.Sin(angle))
				}
				outIdx := ((b*numFrames+f)*fftBins + k) * 2
				if outIdx+1 < len(outSlice) {
					outSlice[outIdx] = realPart
					outSlice[outIdx+1] = imagPart
				}
			}
		}
	}
	return nil
}

func fp16ToFloat32(val uint16) float32 {
	sign := uint32(val&0x8000) << 16
	exp := uint32(val&0x7C00) >> 10
	mant := uint32(val & 0x03FF)

	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x0400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x03FF
	} else if exp == 0x1F {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}

	exp = exp + (127 - 15)
	mant = mant << 13
	return math.Float32frombits(sign | (exp << 23) | mant)
}

func dequantizeQ4_K(in []byte, out []float32, numElements int) {
	numSuperBlocks := (numElements + 255) / 256
	for sb := 0; sb < numSuperBlocks; sb++ {
		sbOffset := sb * 144
		if sbOffset+144 > len(in) {
			break
		}
		sbBytes := in[sbOffset : sbOffset+144]

		d := fp16ToFloat32(uint16(sbBytes[0]) | (uint16(sbBytes[1]) << 8))
		dmin := fp16ToFloat32(uint16(sbBytes[2]) | (uint16(sbBytes[3]) << 8))

		scales := sbBytes[4:16]
		qs := sbBytes[16:144]

		outBase := sb * 256

		getScaleMin := func(is int) (uint8, uint8) {
			if is < 4 {
				return scales[is] & 0x3F, scales[is+4] & 0x3F
			}
			d8 := (scales[is+4] & 0x0F) | ((scales[is-4] >> 6) << 4)
			m8 := (scales[is+4] >> 4) | ((scales[is] >> 6) << 4)
			return d8, m8
		}

		for b := 0; b < 4; b++ {
			dSc0, mSc0 := getScaleMin(2 * b)
			dSc1, mSc1 := getScaleMin(2*b + 1)

			sc0 := d * float32(dSc0)
			m0 := dmin * float32(mSc0)
			sc1 := d * float32(dSc1)
			m1 := dmin * float32(mSc1)

			for l := 0; l < 32; l++ {
				qByte := qs[b*32+l]
				p0 := outBase + b*64 + l
				p1 := outBase + b*64 + 32 + l

				if p0 < numElements {
					out[p0] = float32(qByte&0x0F)*sc0 - m0
				}
				if p1 < numElements {
					out[p1] = float32(qByte>>4)*sc1 - m1
				}
			}
		}
	}
}

func dequantizeQ6_K(in []byte, out []float32, numElements int) {
	numSuperBlocks := (numElements + 255) / 256
	for sb := 0; sb < numSuperBlocks; sb++ {
		sbOffset := sb * 210
		if sbOffset+210 > len(in) {
			break
		}
		sbBytes := in[sbOffset : sbOffset+210]

		ql := sbBytes[0:128]
		qh := sbBytes[128:192]
		scales := sbBytes[192:208]
		d := fp16ToFloat32(uint16(sbBytes[208]) | (uint16(sbBytes[209]) << 8))

		outBase := sb * 256

		for n := 0; n < 256; n += 128 {
			qlOff := n / 2
			qhOff := n / 4
			scOff := n / 16

			for l := 0; l < 32; l++ {
				is := scOff + l/16
				q1 := int((ql[qlOff+l]&0x0F)|(((qh[qhOff+l]>>0)&3)<<4)) - 32
				q2 := int((ql[qlOff+l+32]&0x0F)|(((qh[qhOff+l]>>2)&3)<<4)) - 32
				q3 := int((ql[qlOff+l]>>4)|(((qh[qhOff+l]>>4)&3)<<4)) - 32
				q4 := int((ql[qlOff+l+32]>>4)|(((qh[qhOff+l]>>6)&3)<<4)) - 32

				f1 := d * float32(int8(scales[is+0])) * float32(q1)
				f2 := d * float32(int8(scales[is+2])) * float32(q2)
				f3 := d * float32(int8(scales[is+4])) * float32(q3)
				f4 := d * float32(int8(scales[is+6])) * float32(q4)

				p1 := outBase + n + l
				p2 := outBase + n + l + 32
				p3 := outBase + n + l + 64
				p4 := outBase + n + l + 96

				if p1 < numElements {
					out[p1] = f1
				}
				if p2 < numElements {
					out[p2] = f2
				}
				if p3 < numElements {
					out[p3] = f3
				}
				if p4 < numElements {
					out[p4] = f4
				}
			}
		}
	}
}

// GatherLogits gathers, for each batch row, the logit at each of n given
// token indices, writing -Inf for an out-of-range index.
func (e *MathEngine) GatherLogits(ctx backend.DriverContext, logits, indices, out backend.DevicePtr, n, vocabSize, batchTokens int) error {
	L := toFloat32Slice(logits)
	idx := toInt32Slice(indices)
	O := toFloat32Slice(out)

	for b := 0; b < batchTokens; b++ {
		for i := 0; i < n; i++ {
			at := b*n + i
			if at >= len(idx) || at >= len(O) {
				break
			}
			token := int(idx[at])
			if token < 0 || token >= vocabSize {
				O[at] = float32(math.Inf(-1))
				continue
			}
			source := b*vocabSize + token
			if source >= len(L) {
				O[at] = float32(math.Inf(-1))
				continue
			}
			O[at] = L[source]
		}
	}
	return nil
}

func (e *MathEngine) GroupNorm(ctx backend.DriverContext, in, gamma, beta, out backend.DevicePtr, batch, channels, height, width, numGroups int, eps float32) error {
	inSlice := toFloat32Slice(in)
	gSlice := toFloat32Slice(gamma)
	bSlice := toFloat32Slice(beta)
	outSlice := toFloat32Slice(out)

	channelsPerGroup := channels / numGroups
	elementsPerGroup := channelsPerGroup * height * width

	for b := 0; b < batch; b++ {
		batchOffset := b * channels * height * width
		for g := 0; g < numGroups; g++ {
			groupOffset := batchOffset + g*elementsPerGroup

			mean, variance := meanVarF32(inSlice[groupOffset : groupOffset+elementsPerGroup])
			invStd := float32(1.0 / math.Sqrt(math.Max(0.0, float64(variance))+float64(eps)))

			for c := 0; c < channelsPerGroup; c++ {
				cIdx := g*channelsPerGroup + c
				gammaVal := float32(1.0)
				if cIdx < len(gSlice) {
					gammaVal = gSlice[cIdx]
				}
				betaVal := float32(0.0)
				if cIdx < len(bSlice) {
					betaVal = bSlice[cIdx]
				}

				chanOffset := groupOffset + c*height*width
				for spatial := 0; spatial < height*width; spatial++ {
					normVal := (inSlice[chanOffset+spatial] - mean) * invStd
					outSlice[chanOffset+spatial] = normVal*gammaVal + betaVal
				}
			}
		}
	}
	return nil
}

// BatchNorm1D normalizes each channel of a [channels x length] tensor using
// the given running mean/variance, then scales by gamma and shifts by beta.
func (e *MathEngine) BatchNorm1D(ctx backend.DriverContext, in, gamma, beta, mean, variance, out backend.DevicePtr, channels, length int, eps float32) error {
	inSlice := toFloat32Slice(in)
	gSlice := toFloat32Slice(gamma)
	bSlice := toFloat32Slice(beta)
	mSlice := toFloat32Slice(mean)
	vSlice := toFloat32Slice(variance)
	outSlice := toFloat32Slice(out)

	for c := 0; c < channels; c++ {
		invStd := float32(1.0 / math.Sqrt(float64(vSlice[c])+float64(eps)))
		gammaVal := gSlice[c]
		betaVal := bSlice[c]
		meanVal := mSlice[c]
		base := c * length
		for t := 0; t < length; t++ {
			outSlice[base+t] = (inSlice[base+t]-meanVal)*invStd*gammaVal + betaVal
		}
	}
	return nil
}

func (e *MathEngine) ConvTranspose2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error {
	inSlice := toFloat32Slice(in)
	wSlice := toFloat32Slice(weight)
	bSlice := toFloat32Slice(bias)
	outSlice := toFloat32Slice(out)

	outH := (inH-1)*sH - 2*pH + kH
	outW := (inW-1)*sW - 2*pW + kW

	for b := 0; b < batch; b++ {
		for oc := 0; oc < outChan; oc++ {
			bVal := float32(0.0)
			if oc < len(bSlice) {
				bVal = bSlice[oc]
			}
			outOffset := (b*outChan + oc) * outH * outW
			for i := 0; i < outH*outW; i++ {
				outSlice[outOffset+i] = bVal
			}
		}
	}

	for b := 0; b < batch; b++ {
		for ic := 0; ic < inChan; ic++ {
			inBatchOffset := (b*inChan + ic) * inH * inW
			for iy := 0; iy < inH; iy++ {
				for ix := 0; ix < inW; ix++ {
					val := inSlice[inBatchOffset+iy*inW+ix]
					if val == 0 {
						continue
					}
					for oc := 0; oc < outChan; oc++ {
						wOffset := (ic*outChan + oc) * kH * kW
						outBatchOffset := (b*outChan + oc) * outH * outW

						for ky := 0; ky < kH; ky++ {
							oy := iy*sH + ky - pH
							if oy < 0 || oy >= outH {
								continue
							}
							for kx := 0; kx < kW; kx++ {
								ox := ix*sW + kx - pW
								if ox < 0 || ox >= outW {
									continue
								}
								wVal := wSlice[wOffset+ky*kW+kx]
								outSlice[outBatchOffset+oy*outW+ox] += val * wVal
							}
						}
					}
				}
			}
		}
	}
	return nil
}

func (e *MathEngine) Concat(ctx backend.DriverContext, A, B, out backend.DevicePtr, outerDim, innerDimA, innerDimB int) error {
	aSlice := toFloat32Slice(A)
	bSlice := toFloat32Slice(B)
	outSlice := toFloat32Slice(out)
	outInner := innerDimA + innerDimB

	for o := 0; o < outerDim; o++ {
		copy(outSlice[o*outInner:o*outInner+innerDimA], aSlice[o*innerDimA:(o+1)*innerDimA])
		copy(outSlice[o*outInner+innerDimA:(o+1)*outInner], bSlice[o*innerDimB:(o+1)*innerDimB])
	}
	return nil
}

func (e *MathEngine) TensorConcat(ctx backend.DriverContext, dInputs []backend.DevicePtr, dOut backend.DevicePtr, dim int, shapes [][]int) error {
	if len(dInputs) == 0 {
		return nil
	}
	if len(dInputs) == 1 {
		return ctx.Driver.MemcpyD2D(dOut, 0, dInputs[0], 0, dInputs[0].Size())
	}
	if len(shapes) < len(dInputs) {
		return fmt.Errorf("TensorConcat: shapes length mismatch")
	}

	outerDim := 1
	for i := 0; i < dim; i++ {
		outerDim *= shapes[0][i]
	}

	inInnerDims := make([]int, len(dInputs))
	totalInner := 0
	for idx, sh := range shapes {
		inner := 1
		for i := dim; i < len(sh); i++ {
			inner *= sh[i]
		}
		inInnerDims[idx] = inner
		totalInner += inner
	}

	if len(dInputs) == 2 {
		return e.Concat(ctx, dInputs[0], dInputs[1], dOut, outerDim, inInnerDims[0], inInnerDims[1])
	}

	for b := 0; b < outerDim; b++ {
		currOffset := int64(b * totalInner * 4)
		for i, dIn := range dInputs {
			inBytes := int64(inInnerDims[i] * 4)
			srcOffset := int64(b * inInnerDims[i] * 4)
			if err := ctx.Driver.MemcpyD2D(dOut, currOffset, dIn, srcOffset, inBytes); err != nil {
				return err
			}
			currOffset += inBytes
		}
	}
	return nil
}

func (e *MathEngine) Slice(ctx backend.DriverContext, in, out backend.DevicePtr, outerDim, innerDim, sliceStart, sliceLen int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	for o := 0; o < outerDim; o++ {
		srcStart := o*innerDim + sliceStart
		copy(outSlice[o*sliceLen:(o+1)*sliceLen], inSlice[srcStart:srcStart+sliceLen])
	}
	return nil
}

func (e *MathEngine) CrossAttention(ctx backend.DriverContext, q, k, v, out backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32) error {
	return e.CrossAttentionCausal(ctx, q, k, v, out, batch, seqLenQ, seqLenKV, nHeads, headDim, scale, false)
}

// relativePositionBucketCPU maps a relative position to its T5-style
// logarithmic bucket: small offsets (within bucketSize/2) map to
// themselves, larger ones are compressed logarithmically up to
// maxPosition.
func relativePositionBucketCPU(relPos, bucketSize, maxPosition int) int {
	mid := bucketSize / 2
	absPos := relPos
	if absPos < 0 {
		absPos = -absPos
	}
	if relPos < mid && relPos > -mid {
		absPos = mid - 1
	}
	if absPos <= mid {
		return relPos
	}
	sign := 1
	if relPos < 0 {
		sign = -1
	}
	logPos := int(math.Ceil(math.Log(float64(absPos)/float64(mid))/math.Log(float64(maxPosition-1)/float64(mid))*float64(mid-1))) + mid
	return logPos * sign
}

func clampIntCPU(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// WindowedAttention runs online-softmax attention for queryCount query rows
// starting at queryStart, each restricted to the [segStart, segEnd) segment
// (from segs) its own position falls in.
func (e *MathEngine) WindowedAttention(ctx backend.DriverContext, q, k, v, segs, out backend.DevicePtr, numSegs, numTokens, nHeads, headDim int, scale float32, queryStart, queryCount int) error {
	qSlice := toFloat32Slice(q)
	kSlice := toFloat32Slice(k)
	vSlice := toFloat32Slice(v)
	outSlice := toFloat32Slice(out)
	segsSlice := toInt32Slice(segs)

	rowStride := nHeads * headDim

	for iLocal := 0; iLocal < queryCount; iLocal++ {
		i := queryStart + iLocal
		segStart, segEnd := 0, numTokens
		for w := 0; w < numSegs; w++ {
			if int(segsSlice[w]) <= i && i < int(segsSlice[w+1]) {
				segStart, segEnd = int(segsSlice[w]), int(segsSlice[w+1])
				break
			}
		}

		for h := 0; h < nHeads; h++ {
			qi := qSlice[i*rowStride+h*headDim : i*rowStride+h*headDim+headDim]

			m := float32(-1e30)
			l := float32(0)
			oLocal := make([]float32, headDim)

			for j := segStart; j < segEnd; j++ {
				kj := kSlice[j*rowStride+h*headDim : j*rowStride+h*headDim+headDim]
				s := dotF32(qi, kj) * scale

				newMax := m
				if s > newMax {
					newMax = s
				}
				var alpha float32
				if j != segStart {
					alpha = float32(math.Exp(float64(m - newMax)))
				}
				beta := float32(math.Exp(float64(s - newMax)))
				if j == segStart {
					l = beta
				} else {
					l = l*alpha + beta
				}
				m = newMax

				vj := vSlice[j*rowStride+h*headDim : j*rowStride+h*headDim+headDim]
				for d := 0; d < headDim; d++ {
					oLocal[d] = oLocal[d]*alpha + beta*vj[d]
				}
			}

			invL := float32(1)
			if l > 0 {
				invL = 1 / l
			}
			oi := outSlice[i*rowStride+h*headDim : i*rowStride+h*headDim+headDim]
			for d := 0; d < headDim; d++ {
				oi[d] = oLocal[d] * invL
			}
		}
	}
	return nil
}

func (e *MathEngine) Sqrt(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		outSlice[i] = float32(math.Sqrt(float64(inSlice[i])))
	}
	return nil
}

func (e *MathEngine) Exp(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		outSlice[i] = float32(math.Exp(float64(inSlice[i])))
	}
	return nil
}

func (e *MathEngine) LogEpsilon(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, floor float32) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		outSlice[i] = float32(math.Log(float64(inSlice[i] + floor)))
	}
	return nil
}

func (e *MathEngine) Clamp(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, minVal, maxVal float32) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		v := inSlice[i]
		if v < minVal {
			v = minVal
		} else if v > maxVal {
			v = maxVal
		}
		outSlice[i] = v
	}
	return nil
}

func (e *MathEngine) NearestUpsample2D(ctx backend.DriverContext, in, out backend.DevicePtr, batch, channels, inH, inW, scaleFactor int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	outH := inH * scaleFactor
	outW := inW * scaleFactor

	for b := 0; b < batch; b++ {
		for c := 0; c < channels; c++ {
			inOffset := (b*channels + c) * inH * inW
			outOffset := (b*channels + c) * outH * outW

			for y := 0; y < outH; y++ {
				srcY := y / scaleFactor
				for x := 0; x < outW; x++ {
					srcX := x / scaleFactor
					outSlice[outOffset+y*outW+x] = inSlice[inOffset+srcY*inW+srcX]
				}
			}
		}
	}
	return nil
}

func (e *MathEngine) CFGGuidance(ctx backend.DriverContext, cond, uncond, out backend.DevicePtr, numElements int, scale float32) error {
	cSlice := toFloat32Slice(cond)
	uSlice := toFloat32Slice(uncond)
	oSlice := toFloat32Slice(out)
	for i := 0; i < numElements && i < len(oSlice); i++ {
		cn := cSlice[i]
		un := uSlice[i]
		oSlice[i] = un + scale*(cn-un)
	}
	return nil
}

func (e *MathEngine) EulerStep(ctx backend.DriverContext, sample, modelOutput, prevSample backend.DevicePtr, numElements int, sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff float32) error {
	sSlice := toFloat32Slice(sample)
	mSlice := toFloat32Slice(modelOutput)
	pSlice := toFloat32Slice(prevSample)
	for i := 0; i < numElements && i < len(pSlice); i++ {
		s := sSlice[i]
		m := mSlice[i]
		pSlice[i] = s + m*dtCoeff
	}
	return nil
}

func (e *MathEngine) ComputeEulerSchedule(ctx backend.DriverContext, outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha backend.DevicePtr, numTrainTimesteps, numInferenceSteps int, betaStart, betaEnd float32) error {
	if numTrainTimesteps <= 0 || numInferenceSteps <= 0 {
		return nil
	}
	sqrtBetaStart := math.Sqrt(float64(betaStart))
	sqrtBetaEnd := math.Sqrt(float64(betaEnd))

	alphasCumprod := make([]float32, numTrainTimesteps)
	allSigmas := make([]float32, numTrainTimesteps)
	var prod float64 = 1.0
	for k := 0; k < numTrainTimesteps; k++ {
		sqrtBeta := sqrtBetaStart + float64(k)/float64(numTrainTimesteps-1)*(sqrtBetaEnd-sqrtBetaStart)
		beta := sqrtBeta * sqrtBeta
		alpha := 1.0 - beta
		prod *= alpha
		alphasCumprod[k] = float32(prod)
		allSigmas[k] = float32(math.Sqrt((1.0 - prod) / prod))
	}

	var tSlice []int32
	if outTimesteps != nil {
		tSlice = unsafe.Slice((*int32)(unsafe.Pointer(&outTimesteps.(*cpu.DevicePtr).Bytes()[0])), numInferenceSteps)
	}
	var sSlice []float32
	if outSigmas != nil {
		sSlice = toFloat32Slice(outSigmas)
	}
	var dtSlice []float32
	if outDtCoeffs != nil {
		dtSlice = toFloat32Slice(outDtCoeffs)
	}
	var sq1mSlice []float32
	if outSqrtOneMinusAlpha != nil {
		sq1mSlice = toFloat32Slice(outSqrtOneMinusAlpha)
	}
	var sqaSlice []float32
	if outSqrtAlpha != nil {
		sqaSlice = toFloat32Slice(outSqrtAlpha)
	}

	sigmas := make([]float32, numInferenceSteps+1)
	for i := 0; i < numInferenceSteps; i++ {
		tF := float64(numTrainTimesteps - 1)
		if numInferenceSteps > 1 {
			tF -= float64(i) * float64(numTrainTimesteps-1) / float64(numInferenceSteps-1)
		}
		tInt := int(math.Round(tF))
		if tInt < 0 {
			tInt = 0
		}
		if tInt >= numTrainTimesteps {
			tInt = numTrainTimesteps - 1
		}
		if tSlice != nil && i < len(tSlice) {
			tSlice[i] = int32(tInt)
		}

		lowIdx := int(math.Floor(tF))
		highIdx := int(math.Ceil(tF))
		if lowIdx < 0 {
			lowIdx = 0
		}
		if highIdx >= numTrainTimesteps {
			highIdx = numTrainTimesteps - 1
		}
		weight := float32(tF - float64(lowIdx))
		s := allSigmas[lowIdx]*(1.0-weight) + allSigmas[highIdx]*weight
		sigmas[i] = s
		if sSlice != nil && i < len(sSlice) {
			sSlice[i] = s
		}

		ac := alphasCumprod[tInt]
		if sq1mSlice != nil && i < len(sq1mSlice) {
			sq1mSlice[i] = float32(math.Sqrt(float64(1.0 - ac)))
		}
		if sqaSlice != nil && i < len(sqaSlice) {
			sqaSlice[i] = float32(math.Sqrt(float64(ac)))
		}
	}
	sigmas[numInferenceSteps] = 0.0
	if sSlice != nil && numInferenceSteps < len(sSlice) {
		sSlice[numInferenceSteps] = 0.0
	}

	for i := 0; i < numInferenceSteps; i++ {
		if dtSlice != nil && i < len(dtSlice) {
			dtSlice[i] = sigmas[i+1] - sigmas[i]
		}
	}
	return nil
}

func (e *MathEngine) ConcatDualEmb(ctx backend.DriverContext, emb1, emb2, out backend.DevicePtr, contextLen, dim1, dim2 int) error {
	e1 := toFloat32Slice(emb1)
	e2 := toFloat32Slice(emb2)
	o := toFloat32Slice(out)
	totalDim := dim1 + dim2
	for i := 0; i < contextLen; i++ {
		outOffset := i * totalDim
		copy(o[outOffset:outOffset+dim1], e1[i*dim1:(i+1)*dim1])
		copy(o[outOffset+dim1:(i+1)*totalDim], e2[i*dim2:(i+1)*dim2])
	}
	return nil
}

func (e *MathEngine) BiasAddNCHW(ctx backend.DriverContext, in, bias, out backend.DevicePtr, batch, channels, spatial int) error {
	inSlice := toFloat32Slice(in)
	bSlice := toFloat32Slice(bias)
	outSlice := toFloat32Slice(out)
	totalElements := batch * channels * spatial
	for i := 0; i < totalElements && i < len(outSlice); i++ {
		c := (i / spatial) % channels
		outSlice[i] = inSlice[i] + bSlice[c]
	}
	return nil
}

func (e *MathEngine) Idefics3Merge(ctx backend.DriverContext, in, out backend.DevicePtr, gridH, gridW, scaleFactor, channels int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)
	if len(inSlice) == 0 || len(outSlice) == 0 {
		return nil
	}
	groupH := gridH / scaleFactor
	groupW := gridW / scaleFactor
	numTokens := groupH * groupW
	mergedDim := scaleFactor * scaleFactor * channels
	totalElements := numTokens * mergedDim

	for id := 0; id < totalElements && id < len(outSlice); id++ {
		tokIdx := id / mergedDim
		inTokOffset := id % mergedDim
		gy := tokIdx / groupW
		gx := tokIdx % groupW
		localPatchIdx := inTokOffset / channels
		c := inTokOffset % channels
		ly := localPatchIdx / scaleFactor
		lx := localPatchIdx % scaleFactor
		py := gy*scaleFactor + ly
		px := gx*scaleFactor + lx
		patchIdx := py*gridW + px
		inIdx := patchIdx*channels + c
		if inIdx < len(inSlice) {
			outSlice[id] = inSlice[inIdx]
		}
	}
	return nil
}

func toFloat32Slice(ptr backend.DevicePtr) []float32 {
	if ptr == nil {
		return nil
	}
	dPtr, ok := ptr.(*cpu.DevicePtr)
	if !ok || dPtr.Size() == 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&dPtr.Bytes()[0])), dPtr.Size()/4)
}

func toInt32Slice(ptr backend.DevicePtr) []int32 {
	if ptr == nil {
		return nil
	}
	dPtr, ok := ptr.(*cpu.DevicePtr)
	if !ok || dPtr.Size() == 0 {
		return nil
	}
	return unsafe.Slice((*int32)(unsafe.Pointer(&dPtr.Bytes()[0])), dPtr.Size()/4)
}

func (e *MathEngine) TransposePLE(ctx backend.DriverContext, in, out backend.DevicePtr, seqLen, numLayers, pleDim int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)
	for id := 0; id < seqLen*numLayers*pleDim && id < len(inSlice); id++ {
		d := id % pleDim
		l := (id / pleDim) % numLayers
		s := id / (pleDim * numLayers)
		outIdx := (l*seqLen+s)*pleDim + d
		if outIdx < len(outSlice) {
			outSlice[outIdx] = inSlice[id]
		}
	}
	return nil
}

// DispatchKernel looks up kernelName in the CPU kernel registry and invokes
// it with buffers followed by args as its argument list.
func (e *MathEngine) DispatchKernel(
	ctx backend.DriverContext,
	kernelName string,
	grid, threadgroup [3]uint32,
	buffers []backend.DevicePtr,
	args []any,
	_ ...int,
) error {
	fn, ok := cpu.LookupKernel(kernelName)
	if !ok {
		return fmt.Errorf("%w: cpu backend has no kernel %q", backend.ErrBatchUnsupported, kernelName)
	}
	all := make([]any, 0, len(buffers)+len(args))
	for _, b := range buffers {
		all = append(all, b)
	}
	all = append(all, args...)
	return fn(&cpu.KernelCall{Name: kernelName, Grid: grid, Block: threadgroup, Args: all})
}

// Module returns the CPU backend's kernel module.
func (m *MathEngine) Module() backend.Module { return cpu.KernelModule() }

func (m *MathEngine) GetKernel(name string) uintptr { return 0 }

// MaxThreadsPerThreadgroup is unused on the CPU backend, which has no
// threadgroup concept; it always returns 0.
func (m *MathEngine) MaxThreadsPerThreadgroup(kernelName string) int { return 0 }

// HasKernel reports whether the CPU backend implements the named kernel (see
// backend.KernelSupport).
func (e *MathEngine) HasKernel(name string) bool {
	_, ok := cpu.LookupKernel(name)
	return ok
}
