package math

import (
	binenc "encoding/binary"
	leb "encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"sort"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/require"
)

// kenv builds, compiles (compile.CompileProgram) and replays a program on the CPU driver like the model runner; pools are plain Go slices.
type kenv struct {
	t      testing.TB
	Driver *cpu.Driver
	Bufs   compile.PlannedBuffers

	Act     []float32 // activation pool (float-addressed offsets)
	W       []byte    // weights pool (byte-addressed offsets)
	KV      []float32 // KV cache pool (float-addressed)
	StateU  []uint32  // program.VMRuntimeState words
	SeqPos  []int32
	DeltaSt []float32
	ConvHis []float32
}

func f32Ptr(s []float32) *cpu.DevicePtr {
	return cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4))
}

func u32Ptr(s []uint32) *cpu.DevicePtr {
	return cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4))
}

func i32Ptr(s []int32) *cpu.DevicePtr {
	return cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4))
}

func newKEnv(t testing.TB, actFloats, weightBytes, kvFloats int) *kenv {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	e := &kenv{
		t: t, Driver: d,
		Act:     make([]float32, max(actFloats, 16)),
		W:       make([]byte, max(weightBytes, 16)),
		KV:      make([]float32, max(kvFloats, 16)),
		StateU:  make([]uint32, 16),
		SeqPos:  make([]int32, 64),
		DeltaSt: make([]float32, 1<<16),
		ConvHis: make([]float32, 1<<16),
	}
	e.Bufs = compile.PlannedBuffers{
		ActPool:             f32Ptr(e.Act),
		Weights:             cpu.WrapBytes(e.W),
		KV:                  f32Ptr(e.KV),
		State:               u32Ptr(e.StateU),
		SeqPos:              i32Ptr(e.SeqPos),
		DeltaNetState:       f32Ptr(e.DeltaSt),
		DeltaNetConvHistory: f32Ptr(e.ConvHis),
	}
	return e
}

func (e *kenv) run(build func(b *program.ProgramBuilder) *program.ProgramBuilder) {
	e.t.Helper()
	prog, err := build(program.NewProgramBuilder()).Build()
	require.NoError(e.t, err)
	e.runProgram(prog)
}

func (e *kenv) runProgram(prog *program.KernelProgram) {
	e.t.Helper()
	c, err := compile.CompileProgram(e.Driver, cpu.KernelModule(), prog, e.Bufs)
	require.NoError(e.t, err)
	require.NoError(e.t, e.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, nil, c.Resources))
	c.Release()
}

func callKernel(t testing.TB, name string, grid, block [3]uint32, args ...any) error {
	t.Helper()
	fn, ok := cpu.LookupKernel(name)
	require.Truef(t, ok, "kernel %s is not registered", name)
	return fn(&cpu.KernelCall{Name: name, Grid: grid, Block: block, Args: args})
}

var _ = backend.ErrBatchUnsupported

func newKEnvNoSeq(t testing.TB, actFloats, weightBytes, kvFloats int) *kenv {
	e := newKEnv(t, actFloats, weightBytes, kvFloats)
	e.Bufs.SeqPos = nil
	return e
}

func (e *MathEngine) RMSNormRef(ctx backend.DriverContext, in, weight, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32, normType ...backend.NormType) error {
	inSlice := toFloat32Slice(in)
	wSlice := toFloat32Slice(weight)
	outSlice := toFloat32Slice(out)

	nT := backend.NORM_TYPE_STANDARD
	if len(normType) > 0 {
		nT = normType[0]
	}

	for b := 0; b < batchSeq; b++ {
		offset := b * hiddenDim
		var sum float32
		for c := 0; c < hiddenDim; c++ {
			v := inSlice[offset+c]
			sum += v * v
		}
		mean := sum / float32(hiddenDim)
		invRms := 1.0 / math.Sqrt(float64(mean+eps))
		for c := 0; c < hiddenDim; c++ {
			scale := wSlice[c]
			if nT == backend.NORM_TYPE_GEMMA {
				scale = 1.0 + wSlice[c]
			}
			outSlice[offset+c] = (inSlice[offset+c] * float32(invRms)) * scale
		}
	}
	return nil
}

func (e *MathEngine) SoftCapRef(ctx backend.DriverContext, in, out backend.DevicePtr, capVal float32, n int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)
	for i := 0; i < n; i++ {
		outSlice[i] = capVal * float32(math.Tanh(float64(inSlice[i]/capVal)))
	}
	return nil
}

func (e *MathEngine) SoftmaxRef(ctx backend.DriverContext, in, out backend.DevicePtr, rows, cols int, scale float32) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	for r := 0; r < rows; r++ {
		offset := r * cols
		var maxScore float32 = -1e30
		for c := 0; c < cols; c++ {
			v := inSlice[offset+c] * scale
			if v > maxScore {
				maxScore = v
			}
		}

		var sumExp float32
		for c := 0; c < cols; c++ {
			expVal := float32(math.Exp(float64(inSlice[offset+c]*scale - maxScore)))
			outSlice[offset+c] = expVal
			sumExp += expVal
		}

		for c := 0; c < cols; c++ {
			outSlice[offset+c] /= sumExp
		}
	}
	return nil
}

func (e *MathEngine) SwiGLURef(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	gateSlice := toFloat32Slice(gate)
	upSlice := toFloat32Slice(up)
	outSlice := toFloat32Slice(out)

	for i := 0; i < numElements; i++ {
		g := float64(gateSlice[i])
		sigmoid := 1.0 / (1.0 + math.Exp(-g))
		outSlice[i] = float32(g*sigmoid) * upSlice[i]
	}
	return nil
}

func (e *MathEngine) GeGLURef(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	gateSlice := toFloat32Slice(gate)
	upSlice := toFloat32Slice(up)
	outSlice := toFloat32Slice(out)

	for i := 0; i < numElements; i++ {
		g := float64(gateSlice[i])
		geluG := 0.5 * g * (1.0 + math.Erf(g/math.Sqrt(2.0)))
		outSlice[i] = float32(geluG) * upSlice[i]
	}
	return nil
}

func (e *MathEngine) ResidualAddRef(ctx backend.DriverContext, accum, residual backend.DevicePtr, size int) error {
	accumSlice := toFloat32Slice(accum)
	resSlice := toFloat32Slice(residual)

	for i := 0; i < size; i++ {
		accumSlice[i] += resSlice[i]
	}
	return nil
}

func (e *MathEngine) GELURef(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	for i := 0; i < numElements; i++ {
		x := float64(inSlice[i])
		outSlice[i] = float32(0.5 * x * (1.0 + math.Erf(x/math.Sqrt(2.0))))
	}
	return nil
}

func (e *MathEngine) GELUTanhRef(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	for i := 0; i < numElements; i++ {
		x := float64(inSlice[i])
		outSlice[i] = float32(0.5 * x * (1.0 + math.Tanh(math.Sqrt(2.0/math.Pi)*(x+0.044715*x*x*x))))
	}
	return nil
}

func (e *MathEngine) QuickGELURef(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	inSlice := toFloat32Slice(in)
	outSlice := toFloat32Slice(out)

	for i := 0; i < numElements; i++ {
		x := inSlice[i]
		sigArg := 1.702 * x
		sigmoid := 1.0 / (1.0 + float32(math.Exp(float64(-sigArg))))
		outSlice[i] = x * sigmoid
	}
	return nil
}

func (e *MathEngine) LayerNormRef(ctx backend.DriverContext, in, gamma, beta, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32) error {
	inSlice := toFloat32Slice(in)
	gSlice := toFloat32Slice(gamma)
	bSlice := toFloat32Slice(beta)
	outSlice := toFloat32Slice(out)

	for b := 0; b < batchSeq; b++ {
		offset := b * hiddenDim
		var sum float32
		for c := 0; c < hiddenDim; c++ {
			sum += inSlice[offset+c]
		}
		mean := sum / float32(hiddenDim)

		var variance float32
		for c := 0; c < hiddenDim; c++ {
			diff := inSlice[offset+c] - mean
			variance += diff * diff
		}
		variance /= float32(hiddenDim)
		invStd := float32(1.0 / math.Sqrt(math.Max(0.0, float64(variance))+float64(eps)))

		for c := 0; c < hiddenDim; c++ {
			val := (inSlice[offset+c] - mean) * float32(invStd)
			if gSlice != nil {
				val *= gSlice[c]
			}
			if bSlice != nil {
				val += bSlice[c]
			}
			outSlice[offset+c] = val
		}
	}
	return nil
}

func (e *MathEngine) RoPE2D3DRef(ctx backend.DriverContext, q, k backend.DevicePtr, batchSize, seqLen, numHeads, headDim, dims int, theta float32) error {
	qSlice := toFloat32Slice(q)
	kSlice := toFloat32Slice(k)

	for b := 0; b < batchSize; b++ {
		for s := 0; s < seqLen; s++ {
			for h := 0; h < numHeads; h++ {
				qOffset := (((b*seqLen+s)*numHeads + h) * headDim)
				for d := 0; d < dims; d++ {
					pos := float64(s)
					for i := 0; i < headDim/dims; i += 2 {
						freqIdx := i
						freq := pos / math.Pow(float64(theta), float64(freqIdx)/float64(headDim/dims))
						cosVal := float32(math.Cos(freq))
						sinVal := float32(math.Sin(freq))

						off1 := qOffset + d*(headDim/dims) + i
						off2 := qOffset + d*(headDim/dims) + i + 1

						if off2 < len(qSlice) {
							q0 := qSlice[off1]
							q1 := qSlice[off2]
							qSlice[off1] = q0*cosVal - q1*sinVal
							qSlice[off2] = q0*sinVal + q1*cosVal
						}
					}
				}
			}
			if kSlice != nil {
				numKVHeads := numHeads
				for h := 0; h < numKVHeads; h++ {
					kOffset := (((b*seqLen+s)*numKVHeads + h) * headDim)
					for d := 0; d < dims; d++ {
						pos := float64(s)
						for i := 0; i < headDim/dims; i += 2 {
							freqIdx := i
							freq := pos / math.Pow(float64(theta), float64(freqIdx)/float64(headDim/dims))
							cosVal := float32(math.Cos(freq))
							sinVal := float32(math.Sin(freq))

							off1 := kOffset + d*(headDim/dims) + i
							off2 := kOffset + d*(headDim/dims) + i + 1

							if off2 < len(kSlice) {
								k0 := kSlice[off1]
								k1 := kSlice[off2]
								kSlice[off1] = k0*cosVal - k1*sinVal
								kSlice[off2] = k0*sinVal + k1*cosVal
							}
						}
					}
				}
			}
		}
	}
	return nil
}

func (e *MathEngine) ElementwiseMulRef(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	a := toFloat32Slice(A)
	b := toFloat32Slice(B)
	c := toFloat32Slice(C)
	for i := 0; i < numElements; i++ {
		c[i] = a[i] * b[i]
	}
	return nil
}

func (e *MathEngine) ElementwiseAddRef(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	a := toFloat32Slice(A)
	b := toFloat32Slice(B)
	c := toFloat32Slice(C)
	for i := 0; i < numElements; i++ {
		c[i] = a[i] + b[i]
	}
	return nil
}

func (e *MathEngine) ScaleRef(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, factor float32) error {
	input := toFloat32Slice(in)
	output := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		output[i] = input[i] * factor
	}
	return nil
}

func (e *MathEngine) BiasAddRef(ctx backend.DriverContext, in, bias, out backend.DevicePtr, numRows, numCols int) error {
	input := toFloat32Slice(in)
	b := toFloat32Slice(bias)
	output := toFloat32Slice(out)
	for r := 0; r < numRows; r++ {
		for c := 0; c < numCols; c++ {
			output[r*numCols+c] = input[r*numCols+c] + b[c]
		}
	}
	return nil
}

func (e *MathEngine) ReLURef(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	input := toFloat32Slice(in)
	output := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		val := input[i]
		if val < 0 {
			val = 0
		}
		output[i] = val
	}
	return nil
}

func (e *MathEngine) SiLURef(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	input := toFloat32Slice(in)
	output := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		x := input[i]
		output[i] = x * (1.0 / (1.0 + float32(math.Exp(float64(-x)))))
	}
	return nil
}

func (e *MathEngine) SigmoidRef(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	input := toFloat32Slice(in)
	output := toFloat32Slice(out)
	for i := 0; i < numElements; i++ {
		x := input[i]
		output[i] = 1.0 / (1.0 + float32(math.Exp(float64(-x))))
	}
	return nil
}

func (e *MathEngine) GPUTopKBatchRef(ctx backend.DriverContext, logits, outVals, outIdx backend.DevicePtr, K, vocabSize, batchTokens int) error {
	L := toFloat32Slice(logits)
	ov := toFloat32Slice(outVals)
	oi := toInt32Slice(outIdx)
	for b := 0; b < batchTokens; b++ {
		off := b * vocabSize
		for k := 0; k < K; k++ {
			bi, bv := -1, float32(-1e30)
			for i := 0; i < vocabSize && off+i < len(L); i++ {
				if L[off+i] > bv {
					bv, bi = L[off+i], i
				}
			}
			if b*K+k < len(ov) {
				ov[b*K+k] = bv
			}
			if b*K+k < len(oi) {
				oi[b*K+k] = int32(bi)
			}
			if bi >= 0 && off+bi < len(L) {
				L[off+bi] = float32(-1e30)
			}
		}
	}
	return nil
}

func (e *MathEngine) EmbeddingLookupRef(ctx backend.DriverContext, table, out backend.DevicePtr, tokenID, embDim int, quantType backend.QuantType, scale float32) error {
	tSlice := toFloat32Slice(table)
	outSlice := toFloat32Slice(out)
	if scale == 0.0 {
		scale = 1.0
	}
	offset := tokenID * embDim
	for i := 0; i < embDim && (offset+i) < len(tSlice) && i < len(outSlice); i++ {
		outSlice[i] = tSlice[offset+i] * scale
	}
	return nil
}

func (e *MathEngine) BatchEmbeddingLookupRef(ctx backend.DriverContext, table, out, tokenIDs backend.DevicePtr, seqLen, embDim int, quantType backend.QuantType, scale float32) error {
	tokSlice := toInt32Slice(tokenIDs)
	tSlice := toFloat32Slice(table)
	outSlice := toFloat32Slice(out)
	if scale == 0.0 {
		scale = 1.0
	}
	for s := 0; s < seqLen && s < len(tokSlice); s++ {
		tokenID := int(tokSlice[s])
		srcOffset := tokenID * embDim
		dstOffset := s * embDim
		for i := 0; i < embDim && (srcOffset+i) < len(tSlice) && (dstOffset+i) < len(outSlice); i++ {
			outSlice[dstOffset+i] = tSlice[srcOffset+i] * scale
		}
	}
	return nil
}

func (e *MathEngine) CrossAttentionCausalRef(ctx backend.DriverContext, q, k, v, out backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32, isCausal bool) error {
	qSlice := toFloat32Slice(q)
	kSlice := toFloat32Slice(k)
	vSlice := toFloat32Slice(v)
	outSlice := toFloat32Slice(out)

	for b := 0; b < batch; b++ {
		for h := 0; h < nHeads; h++ {
			for i := 0; i < seqLenQ; i++ {
				qOffset := ((b*nHeads+h)*seqLenQ + i) * headDim
				qRow := qSlice[qOffset : qOffset+headDim]

				limit := seqLenKV
				if isCausal && i < seqLenKV {
					limit = i + 1
				}

				maxLogit := float32(-1e30)
				scores := make([]float32, limit)
				for j := 0; j < limit; j++ {
					kOffset := ((b*nHeads+h)*seqLenKV + j) * headDim
					kRow := kSlice[kOffset : kOffset+headDim]
					var dot float32
					for d := 0; d < headDim; d++ {
						dot += qRow[d] * kRow[d]
					}
					dot *= scale
					scores[j] = dot
					if dot > maxLogit {
						maxLogit = dot
					}
				}

				var sumExp float32
				for j := 0; j < limit; j++ {
					scores[j] = float32(math.Exp(float64(scores[j] - maxLogit)))
					sumExp += scores[j]
				}

				invSum := float32(1.0) / sumExp
				outOffset := ((b*nHeads+h)*seqLenQ + i) * headDim
				for d := 0; d < headDim; d++ {
					var val float32
					for j := 0; j < limit; j++ {
						vOffset := ((b*nHeads+h)*seqLenKV + j) * headDim
						val += scores[j] * vSlice[vOffset+d]
					}
					outSlice[outOffset+d] = val * invSum
				}
			}
		}
	}
	return nil
}

func (e *MathEngine) AddAndScaleRef(ctx backend.DriverContext, A, B, out backend.DevicePtr, scale float32, numElements int) error {
	aSlice := toFloat32Slice(A)
	bSlice := toFloat32Slice(B)
	outSlice := toFloat32Slice(out)
	for i := 0; i < numElements && i < len(aSlice) && i < len(bSlice) && i < len(outSlice); i++ {
		outSlice[i] = (aSlice[i] + bSlice[i]) * scale
	}
	return nil
}

func benchQuantGEMV(b *testing.B, qt backend.QuantType, n, k, m int) {
	rng := rand.New(rand.NewSource(1))
	rowBytes, _ := quantRowBytes(qt, k)
	mats := 1
	for int64(mats)*int64(n*rowBytes) < 1<<30 {
		mats++
	}
	ws := make([][]byte, mats)
	for i := range ws {
		ws[i] = make([]byte, n*rowBytes)
		rng.Read(ws[i])
		switch qt {
		case backend.QUANT_Q_4_0, backend.QUANT_Q_8_0:
			bb := Q_4_0_BLOCK_BYTES
			if qt == backend.QUANT_Q_8_0 {
				bb = Q_8_0_BLOCK_BYTES
			}
			h := floatToHalfBits(0.01)
			for o := 0; o+bb <= len(ws[i]); o += bb {
				ws[i][o], ws[i][o+1] = byte(h), byte(h>>8)
			}
		case backend.QUANT_Q_4_K:
			h := floatToHalfBits(0.01)
			for o := 0; o+144 <= len(ws[i]); o += 144 {
				ws[i][o], ws[i][o+1] = byte(h), byte(h>>8)
				ws[i][o+2], ws[i][o+3] = byte(h), byte(h>>8)
			}
		case backend.QUANT_Q_6_K:
			h := floatToHalfBits(0.01)
			for o := 0; o+210 <= len(ws[i]); o += 210 {
				ws[i][o+208], ws[i][o+209] = byte(h), byte(h>>8)
			}
		}
	}
	a := randFloats(rng, m*k, 1)
	c := make([]float32, m*n)
	b.SetBytes(int64(n * rowBytes))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := quantMatMul(a, ws[i%mats], c, m, n, k, false, qt); err != nil {
			b.Fatal(err)
		}
	}
}

func benchEngine() (*MathEngine, backend.DriverContext) {
	return NewMathEngine(nil), backend.DriverContext{}
}

// halfBitsToFloat64 decodes binary16 independently of fp16ToFloat32, as the fp16 reference.
func halfBitsToFloat64(h uint16) float64 {
	sign := 1.0
	if h&0x8000 != 0 {
		sign = -1.0
	}
	exp := int(h>>10) & 0x1F
	frac := float64(h & 0x3FF)
	switch exp {
	case 0:
		return sign * frac * math.Pow(2, -24)
	case 31:
		if frac == 0 {
			return sign * math.Inf(1)
		}
		return math.NaN()
	}
	return sign * (1 + frac/1024) * math.Pow(2, float64(exp-15))
}

func q4_1Rows(rows, k int, d, m uint16, nibble byte) []byte {
	b := make([]byte, rows*k/32*20)
	for i := 0; i < len(b); i += 20 {
		b[i], b[i+1], b[i+2], b[i+3] = byte(d), byte(d>>8), byte(m), byte(m>>8)
		for j := 4; j < 20; j++ {
			b[i+j] = nibble | nibble<<4
		}
	}
	return b
}

type sampRound struct {
	rows, tile, k, histCap int
	topV                   []float32
	topI                   []int32
	meta, tree, hist       []int32
	gScores                []float32
	gIdx                   []int32
	out                    []int32
}

func newSampRound(rows, tile, k, histCap int) *sampRound {
	return &sampRound{
		rows: rows, tile: tile, k: k, histCap: histCap,
		topV: make([]float32, rows*tile*k), topI: make([]int32, rows*tile*k),
		meta: make([]int32, rows*backend.SamplerMetaInts), tree: make([]int32, rows*2*tile), hist: make([]int32, max(rows*histCap, 1)),
		gScores: make([]float32, rows*2), gIdx: make([]int32, rows*2),
		out: make([]int32, rows*backend.SamplerOutStride(tile)),
	}
}

func (s *sampRound) setMeta(row, field int, v int32) { s.meta[row*backend.SamplerMetaInts+field] = v }

func (s *sampRound) setMetaF(row, field int, v float32) {
	s.meta[row*backend.SamplerMetaInts+field] = int32(math.Float32bits(v))
}

func (s *sampRound) slot(row, slot int, vals []float32, ids []int32) {
	copy(s.topV[(row*s.tile+slot)*s.k:], vals)
	copy(s.topI[(row*s.tile+slot)*s.k:], ids)
}

func (s *sampRound) result(row int) []int32 {
	n := backend.SamplerOutStride(s.tile)
	return s.out[row*n : (row+1)*n]
}

func (s *sampRound) args(seed uint64) backend.SampleRoundArgs {
	return backend.SampleRoundArgs{
		Rows: s.rows, Tile: s.tile, K: s.k, HistCap: s.histCap, GramWidth: 2,
		TopV: devF(s.topV), TopI: devI(s.topI), Meta: devI(s.meta), Tree: devI(s.tree), Hist: devI(s.hist),
		GramScores: devF(s.gScores), GramIdx: devI(s.gIdx), Out: devI(s.out), Seed: seed,
	}
}

func egRand(r *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (r.Float32()*2 - 1) * scale
	}
	return out
}

func egNear(t *testing.T, want []float64, got []float32, tol float64, what string) {
	t.Helper()
	require.Len(t, got, len(want), what)
	for i := range want {
		require.InDeltaf(t, want[i], float64(got[i]), tol*(1+math.Abs(want[i])), "%s[%d]", what, i)
	}
}

func egNormRef(in, gamma []float32, row, dim int, eps float64) []float64 {
	var ss float64
	for d := 0; d < dim; d++ {
		ss += float64(in[row*dim+d]) * float64(in[row*dim+d])
	}
	inv := 1 / math.Sqrt(ss/float64(dim)+eps)
	o := make([]float64, dim)
	for d := range o {
		o[d] = float64(in[row*dim+d]) * inv * float64(gamma[d])
	}
	return o
}

func egGeluRef(x float64) float64 { return 0.5 * x * (1 + math.Tanh(0.7978845608*(x+0.044715*x*x*x))) }

func lstmCellRef(gx, whh []float32, h, c []float64, H int) (hn, cn []float64) {
	H4 := 4 * H
	pre := make([]float64, H4)
	for r := range pre {
		pre[r] = float64(gx[r])
		for k := 0; k < H; k++ {
			pre[r] += h[k] * float64(whh[k*H4+r])
		}
	}
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	hn, cn = make([]float64, H), make([]float64, H)
	for u := 0; u < H; u++ {
		cn[u] = sig(pre[H+u])*c[u] + sig(pre[u])*math.Tanh(pre[2*H+u])
		hn[u] = sig(pre[3*H+u]) * math.Tanh(cn[u])
	}
	return hn, cn
}

func packedLayoutFor(lens []int) *backend.PackedLayout {
	var start, length []int32
	off, maxLen := 0, 0
	for _, n := range lens {
		for q := 0; q < n; q++ {
			start, length = append(start, int32(off)), append(length, int32(n))
		}
		off += n
		maxLen = max(maxLen, n)
	}
	return &backend.PackedLayout{TokStart: i32Ptr(start), TokLen: i32Ptr(length), T: off, MaxLen: maxLen}
}

func f64s32(s []float32) []float64 {
	r := make([]float64, len(s))
	for i := range s {
		r[i] = float64(s[i])
	}
	return r
}

// packedAttnRef is a float64 attention over packed sequences; score returns the full pre-softmax score of query token li against key j.
func packedAttnRef(lens []int, nHeads, headDim int, q, k, v []float32, score func(h, li, j int, qi, kj []float64) float64) []float64 {
	hidden := nHeads * headDim
	out := make([]float64, len(q))
	off := 0
	for _, n := range lens {
		for li := 0; li < n; li++ {
			for h := 0; h < nHeads; h++ {
				qi := f64s32(q[(off+li)*hidden+h*headDim : (off+li)*hidden+(h+1)*headDim])
				sc := make([]float64, n)
				mx := math.Inf(-1)
				for j := 0; j < n; j++ {
					sc[j] = score(h, li, j, qi, f64s32(k[(off+j)*hidden+h*headDim:(off+j)*hidden+(h+1)*headDim]))
					mx = math.Max(mx, sc[j])
				}
				var sum float64
				for j := range sc {
					sc[j] = math.Exp(sc[j] - mx)
					sum += sc[j]
				}
				for j := 0; j < n; j++ {
					for d := 0; d < headDim; d++ {
						out[(off+li)*hidden+h*headDim+d] += sc[j] / sum * float64(v[(off+j)*hidden+h*headDim+d])
					}
				}
			}
		}
		off += n
	}
	return out
}

func wordsPtr(w []uint32) *cpu.DevicePtr {
	return cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&w[0])), len(w)*4))
}

// hostCompact is the oracle: it runs the moves in order on a copy of the pool, slot-granular.
func hostCompact(pool []uint32, tab []int64, moves []int32, nReg, rows, maxMoves int, rowStride uint64, slotWordsOf func(hd int) uint64, offWords func(off int64) uint64) []uint32 {
	out := append([]uint32(nil), pool...)
	ms := 1 + 2*maxMoves
	for r := 0; r < nReg; r++ {
		nKV, hd, headSlots, ring := int(tab[r*5+1]), int(tab[r*5+2]), uint64(tab[r*5+3]), int(tab[r*5+4])
		sw := slotWordsOf(hd)
		for row := 0; row < rows; row++ {
			base := uint64(row)*rowStride + offWords(tab[r*5])
			for h := 0; h < nKV; h++ {
				head := base + uint64(h)*headSlots*sw
				for j := 0; j < int(moves[row*ms]); j++ {
					s, d := int(moves[row*ms+1+2*j]), int(moves[row*ms+2+2*j])
					if ring > 0 {
						s, d = s%ring, d%ring
					}
					for k := uint64(0); k < sw; k++ {
						out[head+uint64(d)*sw+k] = out[head+uint64(s)*sw+k]
					}
				}
			}
		}
	}
	return out
}

func q8Plane(vals []float32) []byte {
	out := make([]byte, len(vals)/32*36)
	for b := 0; b < len(vals)/32; b++ {
		var amax float32
		for _, v := range vals[b*32 : b*32+32] {
			amax = max(amax, float32(math.Abs(float64(v))))
		}
		scale := amax / 127
		blk := out[b*36:]
		leb.LittleEndian.PutUint32(blk, math.Float32bits(scale))
		for l := 0; l < 32; l++ {
			q := 0
			if scale > 0 {
				q = int(math.Round(float64(vals[b*32+l] / scale)))
			}
			blk[4+l] = byte(int8(q))
		}
	}
	return out
}

func q8Decode(b []byte, n int) []float32 {
	out := make([]float32, n)
	for blk := 0; blk < n/32; blk++ {
		scale := math.Float32frombits(leb.LittleEndian.Uint32(b[blk*36:]))
		for l := 0; l < 32; l++ {
			out[blk*32+l] = float32(int8(b[blk*36+4+l])) * scale
		}
	}
	return out
}

// kshiftRef rotates one head vector in float64: neox pairs (i, i+hd/2), otherwise (2i, 2i+1); only the first rot dims rotate.
func kshiftRef(v []float32, rot int, neox bool, theta float64, delta int) []float64 {
	hd := len(v)
	out := f64s32(v)
	for i := 0; i < rot/2; i++ {
		ia, ib := 2*i, 2*i+1
		if neox {
			ia, ib = i, i+hd/2
		}
		ang := float64(delta) / math.Pow(theta, float64(2*i)/float64(rot))
		c, s := math.Cos(ang), math.Sin(ang)
		out[ia], out[ib] = float64(v[ia])*c-float64(v[ib])*s, float64(v[ia])*s+float64(v[ib])*c
	}
	return out
}

// fillWellFormedForBench makes the fp16 block scales finite so the products stay finite.
func fillWellFormedForBench(qt backend.QuantType, w []byte, rowBytes int) {
	var blk, off1, off2 int
	switch qt {
	case backend.QUANT_Q_4_K:
		blk, off1, off2 = 144, 0, 2
	case backend.QUANT_Q_5_K:
		blk, off1, off2 = 176, 0, 2
	case backend.QUANT_Q_6_K:
		blk, off1, off2 = 210, 208, -1
	case backend.QUANT_Q_8_0:
		blk, off1, off2 = 34, 0, -1
	case backend.QUANT_Q_4_0:
		blk, off1, off2 = 18, 0, -1
	default:
		blk, off1, off2 = 34, 0, -1
	}
	for i := 0; i+blk <= len(w); i += blk {
		w[i+off1], w[i+off1+1] = 0x00, 0x2c // ~0.0625
		if off2 >= 0 {
			w[i+off2], w[i+off2+1] = 0x00, 0x2c
		}
	}
}

func devF(s []float32) *cpu.DevicePtr {
	return cpu.WrapBytes(float32Bytes(s))
}

func devI(s []int32) *cpu.DevicePtr {
	return cpu.WrapBytes(unsafeBytesI32(s))
}

func clone(s []float32) []float32 { return append([]float32(nil), s...) }

func assertClose(t *testing.T, name string, got, want []float32, rel, abs float32) {
	t.Helper()
	require.Equal(t, len(want), len(got), "%s: length", name)
	for i := range got {
		g, w := got[i], want[i]
		if g == w || (g != g && w != w) {
			continue
		}
		require.Truef(t, relClose(g, w, rel, abs), "%s: index %d got %v want %v", name, i, g, w)
	}
}

type unaryOp func(backend.DriverContext, backend.DevicePtr, backend.DevicePtr, int) error

func applyUnary(t *testing.T, op unaryOp, in []float32) []float32 {
	t.Helper()
	out := make([]float32, len(in))
	require.NoError(t, op(backend.DriverContext{}, devF(in), devF(out), len(in)))
	return out
}

func testEngine() *MathEngine { return NewMathEngine(cpu.NewDriver()) }

func gemmNaive(transA, transB bool, m, n, k int, alpha float32, a []float32, lda int, b []float32, ldb int, beta float32, c []float32, ldc int) []float32 {
	out := append([]float32(nil), c...)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float64
			for p := 0; p < k; p++ {
				var av, bv float32
				if transA {
					av = a[p*lda+i]
				} else {
					av = a[i*lda+p]
				}
				if transB {
					bv = b[j*ldb+p]
				} else {
					bv = b[p*ldb+j]
				}
				sum += float64(av) * float64(bv)
			}
			prev := float32(0)
			if beta != 0 {
				prev = beta * c[i*ldc+j]
			}
			out[i*ldc+j] = alpha*float32(sum) + prev
		}
	}
	return out
}

func newArgs(args ...any) *kargs {
	return &kargs{kc: &cpu.KernelCall{Name: "test_kernel", Args: args}}
}

func kaRand(seed int64, n int, lo, hi float32) []float32 {
	r := rand.New(rand.NewSource(seed))
	out := make([]float32, n)
	for i := range out {
		out[i] = lo + (hi-lo)*r.Float32()
	}
	return out
}

func kaAttendRef(q, k, v []float32, base, hd int, positions []int, slotOf func(int) int, scale, softcap float64) []float64 {
	out := make([]float64, hd)
	if len(positions) == 0 {
		return out
	}
	sc := make([]float64, len(positions))
	mx := math.Inf(-1)
	for i, s := range positions {
		o := base + slotOf(s)*hd
		var d float64
		for j := 0; j < hd; j++ {
			d += float64(q[j]) * float64(k[o+j])
		}
		d *= scale
		if softcap > 0 {
			d = softcap * math.Tanh(d/softcap)
		}
		sc[i] = d
		mx = math.Max(mx, d)
	}
	var den float64
	for i := range sc {
		sc[i] = math.Exp(sc[i] - mx)
		den += sc[i]
	}
	for i, s := range positions {
		o := base + slotOf(s)*hd
		w := sc[i] / den
		for j := 0; j < hd; j++ {
			out[j] += w * float64(v[o+j])
		}
	}
	return out
}

func kaRange(lo, hi int) []int {
	var p []int
	for s := lo; s < hi; s++ {
		p = append(p, s)
	}
	return p
}

func kaClose(t *testing.T, name string, got []float32, want []float64, tol float64) {
	t.Helper()
	require.Equal(t, len(want), len(got), name)
	worst, at := 0.0, -1
	for i := range want {
		d := math.Abs(float64(got[i]) - want[i])
		if d > worst || math.IsNaN(d) {
			worst, at = d, i
		}
	}
	if at >= 0 {
		require.Falsef(t, math.IsNaN(float64(got[at])), "%s: NaN at %d", name, at)
		require.LessOrEqualf(t, worst, tol, "%s: max |diff| %.3g at %d (got %v want %v)", name, worst, at, got[at], want[at])
	}
}

func kaDecodeRef(q, k, v []float32, nHeads, nKV, hd, maxSeq, tokenPos, window int, circular bool, scale, softcap float64) []float64 {
	seqLen := tokenPos + 1
	sStart := 0
	if window > 0 && seqLen > window {
		sStart = seqLen - window
	}
	slotOf := func(s int) int {
		if window > 0 && circular {
			return s % window
		}
		return s
	}
	gqa := nHeads / nKV
	stride := maxSeq
	if window > 0 && circular {
		stride = window // ring length R == window here
	}
	out := make([]float64, 0, nHeads*hd)
	for h := 0; h < nHeads; h++ {
		kvh := h / gqa
		out = append(out, kaAttendRef(q[h*hd:(h+1)*hd], k, v, kvh*stride*hd, hd, kaRange(sStart, seqLen), slotOf, scale, softcap)...)
	}
	return out
}

type kaShape struct{ nHeads, nKV, hd int }

var kaShapes = []kaShape{
	{8, 2, 64}, {8, 8, 128}, {24, 4, 256}, {16, 2, 256}, {6, 3, 128}, {4, 1, 64},
}

func runDecodePair(t *testing.T, partialName string, q []float32, kArg, vArg any, nHeads, nKV, hd, window int, scale, softcap float32, circular bool, state []uint32) []float32 {
	t.Helper()
	part := make([]float32, nHeads*16*(hd+2))
	out := make([]float32, nHeads*hd)
	circ := uint32(0)
	if circular {
		circ = uint32(window) // ring length R
	}
	grid, blk := [3]uint32{16, 1, 1}, [3]uint32{256, 1, 1}
	require.NoError(t, callKernel(t, partialName, grid, blk,
		f32Ptr(q), kArg, vArg, f32Ptr(part), u32Ptr(state),
		uint32(1), uint32(nHeads), uint32(nKV), uint32(hd), uint32(window), scale, softcap, circ))
	require.NoError(t, callKernel(t, "flash_decode_merge_kernel", grid, blk,
		f32Ptr(part), f32Ptr(out), u32Ptr(state), uint32(1), uint32(nHeads), uint32(hd), uint32(window)))
	return out
}

func kaDequantBlock(blk []byte, q4 bool, e int) float32 {
	f := func(o int) float32 {
		return math.Float32frombits(uint32(blk[o]) | uint32(blk[o+1])<<8 | uint32(blk[o+2])<<16 | uint32(blk[o+3])<<24)
	}
	if !q4 {
		return float32(int8(blk[4+e])) * f(0)
	}
	b := blk[8+e/2]
	nib := b & 0xF
	if e%2 == 1 {
		nib = b >> 4
	}
	return float32(nib)*f(0) + f(4)
}

// fakeRows is a tiny kvRows implementation of an unknown concrete type.
type fakeRows struct{}

func (fakeRows) tile(baseF int, slots []int, kr, vr [][]float32, buf []float32) {}

func (fakeRows) scratch() int { return 0 }

// decodeArgs builds the argument list of the batched partial kernel for B=1.
func decodeArgs(q, k, v, part any, state []uint32, nHeads, nKV, hd, window int, scale float32, ring int) []any {
	return []any{q, k, v, part, u32Ptr(state), uint32(1), uint32(nHeads), uint32(nKV), uint32(hd), uint32(window), scale, float32(0), uint32(ring)}
}

func kdRand(r *rand.Rand, n int, lo, hi float32) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = lo + (hi-lo)*r.Float32()
	}
	return x
}

func kdL2Rows(x []float32, hd int) {
	for o := 0; o+hd <= len(x); o += hd {
		var ss float64
		for i := 0; i < hd; i++ {
			ss += float64(x[o+i]) * float64(x[o+i])
		}
		inv := float32(1 / math.Sqrt(ss))
		for i := 0; i < hd; i++ {
			x[o+i] *= inv
		}
	}
}

func kdClose(t *testing.T, what string, got, want []float64, tol float64) {
	t.Helper()
	require.Equal(t, len(want), len(got), what)
	worst, at := 0.0, -1
	for i := range want {
		e := math.Abs(got[i]-want[i]) / (1 + math.Abs(want[i]))
		if e > worst || math.IsNaN(e) {
			worst, at = e, i
		}
	}
	require.Falsef(t, at >= 0 && (worst > tol || math.IsNaN(worst)),
		"%s: worst rel error %.3g at %d (got %v want %v), tol %.3g", what, worst, at, got[max(at, 0)], want[max(at, 0)], tol)
}

func kdF64(x []float32) []float64 {
	o := make([]float64, len(x))
	for i, v := range x {
		o[i] = float64(v)
	}
	return o
}

type kdCfg struct {
	nV, nK, d, B int
}

// kdTokens holds the whole per-sequence token stream, indexed [b][n].
type kdTokens struct {
	q, k, v, beta, alpha, z [][]float32 // per sequence, flattened [n, heads(, d)]
	ssmA, dtBias, normW     []float32
}

func kdMakeTokens(r *rand.Rand, c kdCfg, n int) kdTokens {
	tk := kdTokens{}
	for b := 0; b < c.B; b++ {
		q := kdRand(r, n*c.nK*c.d, -1, 1)
		k := kdRand(r, n*c.nK*c.d, -1, 1)
		kdL2Rows(q, c.d)
		kdL2Rows(k, c.d)
		scale := float32(1 / math.Sqrt(float64(c.d)))
		for i := range q {
			q[i] *= scale
		}
		tk.q = append(tk.q, q)
		tk.k = append(tk.k, k)
		tk.v = append(tk.v, kdRand(r, n*c.nV*c.d, -2, 2))
		tk.beta = append(tk.beta, kdRand(r, n*c.nV, -3, 3))
		tk.alpha = append(tk.alpha, kdRand(r, n*c.nV, -3, 3))
		tk.z = append(tk.z, kdRand(r, n*c.nV*c.d, -3, 3))
	}
	tk.normW = kdRand(r, c.d, 0.5, 1.5)
	tk.dtBias = kdRand(r, c.nV, -1, 1)
	tk.ssmA = kdRand(r, c.nV, -2, -0.1)
	return tk
}

func kdRefGDR(c kdCfg, tk kdTokens, b, n int, state [][][]float64) []float64 {
	d := c.d
	out := make([]float64, n*c.nV*d)
	sigmoid := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	for t := 0; t < n; t++ {
		for vh := 0; vh < c.nV; vh++ {
			kh := vh % c.nK
			qv := kdF64(tk.q[b][(t*c.nK+kh)*d : (t*c.nK+kh+1)*d])
			kv := kdF64(tk.k[b][(t*c.nK+kh)*d : (t*c.nK+kh+1)*d])
			vv := kdF64(tk.v[b][(t*c.nV+vh)*d : (t*c.nV+vh+1)*d])
			beta := sigmoid(float64(tk.beta[b][t*c.nV+vh]))
			a := float64(tk.alpha[b][t*c.nV+vh]) + float64(tk.dtBias[vh])
			sp := math.Log(1 + math.Exp(a))
			if a > 20 {
				sp = a
			}
			decay := math.Exp(sp * float64(tk.ssmA[vh]))
			S := state[vh]
			for i := 0; i < d; i++ {
				for j := 0; j < d; j++ {
					S[i][j] *= decay
				}
			}
			delta := make([]float64, d)
			for j := 0; j < d; j++ {
				var kvMem float64
				for i := 0; i < d; i++ {
					kvMem += S[i][j] * kv[i]
				}
				delta[j] = beta * (vv[j] - kvMem)
			}
			for i := 0; i < d; i++ {
				for j := 0; j < d; j++ {
					S[i][j] += kv[i] * delta[j]
				}
			}
			raw := make([]float64, d)
			var ss float64
			for j := 0; j < d; j++ {
				for i := 0; i < d; i++ {
					raw[j] += S[i][j] * qv[i]
				}
				ss += raw[j] * raw[j]
			}
			inv := 1 / math.Sqrt(ss/float64(d)+1e-6)
			for j := 0; j < d; j++ {
				g := float64(tk.z[b][(t*c.nV+vh)*d+j])
				out[(t*c.nV+vh)*d+j] = raw[j] * inv * float64(tk.normW[j]) * (g * sigmoid(g))
			}
		}
	}
	return out
}

func kdNewState(c kdCfg) [][][]float64 {
	s := make([][][]float64, c.nV)
	for h := range s {
		s[h] = make([][]float64, c.d)
		for i := range s[h] {
			s[h][i] = make([]float64, c.d)
		}
	}
	return s
}

func kdRunGDRChunk(t *testing.T, e *kenv, c kdCfg, tk kdTokens, start, n int) [][]float64 {
	t.Helper()
	rows := c.B * n
	qE, vE, sE := rows*c.nK*c.d, rows*c.nV*c.d, rows*c.nV
	qOff := 0
	kOff := qOff + qE
	vOff := kOff + qE
	bOff := vOff + vE
	aOff := bOff + sE
	zOff := aOff + sE
	oOff := zOff + vE
	total := oOff + vE
	if len(e.Act) < total {
		e.Act = make([]float32, total)
		e.Bufs.ActPool = f32Ptr(e.Act)
	}
	for b := 0; b < c.B; b++ {
		r0 := b * n
		copy(e.Act[qOff+r0*c.nK*c.d:], tk.q[b][start*c.nK*c.d:(start+n)*c.nK*c.d])
		copy(e.Act[kOff+r0*c.nK*c.d:], tk.k[b][start*c.nK*c.d:(start+n)*c.nK*c.d])
		copy(e.Act[vOff+r0*c.nV*c.d:], tk.v[b][start*c.nV*c.d:(start+n)*c.nV*c.d])
		copy(e.Act[bOff+r0*c.nV:], tk.beta[b][start*c.nV:(start+n)*c.nV])
		copy(e.Act[aOff+r0*c.nV:], tk.alpha[b][start*c.nV:(start+n)*c.nV])
		copy(e.Act[zOff+r0*c.nV*c.d:], tk.z[b][start*c.nV*c.d:(start+n)*c.nV*c.d])
	}
	e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
		return p.GatedDeltaRule(0, uint64(qOff), 0, uint64(oOff), c.B, n, c.nV, c.nK, c.d, 1e-6, backend.DELTANET_GATE_SILU)
	})
	res := make([][]float64, c.B)
	for b := 0; b < c.B; b++ {
		res[b] = kdF64(e.Act[oOff+b*n*c.nV*c.d : oOff+(b+1)*n*c.nV*c.d])
	}
	return res
}

func kdNewGDREnv(t *testing.T, c kdCfg, tk kdTokens) *kenv {
	e := newKEnvNoSeq(t, 16, 4*(2*c.nV+c.d), 0)
	wf := unsafe.Slice((*float32)(unsafe.Pointer(&e.W[0])), len(e.W)/4)
	copy(wf, tk.ssmA)
	copy(wf[c.nV:], tk.dtBias)
	copy(wf[2*c.nV:], tk.normW)
	e.DeltaSt = make([]float32, c.B*c.nV*c.d*c.d)
	e.Bufs.DeltaNetState = f32Ptr(e.DeltaSt)
	return e
}

func runGDRPlan(t *testing.T, c kdCfg, chunks []int, tol float64) {
	r := rand.New(rand.NewSource(int64(1000*c.nV + c.d + 7*len(chunks))))
	total := 0
	for _, n := range chunks {
		total += n
	}
	tk := kdMakeTokens(r, c, total)
	e := kdNewGDREnv(t, c, tk)

	states := make([][][][]float64, c.B)
	for b := range states {
		states[b] = kdNewState(c)
	}
	start := 0
	for ci, n := range chunks {
		got := kdRunGDRChunk(t, e, c, tk, start, n)
		for b := 0; b < c.B; b++ {
			sub2 := kdSlice(tk, c, b, start, n)
			want := kdRefGDR(c, sub2, 0, n, states[b])
			kdClose(t, fmt.Sprintf("chunk %d seq %d out", ci, b), got[b], want, tol)
		}
		start += n
	}
	for b := 0; b < c.B; b++ {
		var want, gotS []float64
		for h := 0; h < c.nV; h++ {
			for i := 0; i < c.d; i++ {
				want = append(want, states[b][h][i]...)
			}
		}
		gotS = kdF64(e.DeltaSt[b*c.nV*c.d*c.d : (b+1)*c.nV*c.d*c.d])
		kdClose(t, fmt.Sprintf("state seq %d", b), gotS, want, tol)
	}
}

func kdSlice(tk kdTokens, c kdCfg, b, start, n int) kdTokens {
	return kdTokens{
		q:      [][]float32{tk.q[b][start*c.nK*c.d : (start+n)*c.nK*c.d]},
		k:      [][]float32{tk.k[b][start*c.nK*c.d : (start+n)*c.nK*c.d]},
		v:      [][]float32{tk.v[b][start*c.nV*c.d : (start+n)*c.nV*c.d]},
		beta:   [][]float32{tk.beta[b][start*c.nV : (start+n)*c.nV]},
		alpha:  [][]float32{tk.alpha[b][start*c.nV : (start+n)*c.nV]},
		z:      [][]float32{tk.z[b][start*c.nV*c.d : (start+n)*c.nV*c.d]},
		ssmA:   tk.ssmA,
		dtBias: tk.dtBias,
		normW:  tk.normW,
	}
}

var kdGDRConfigs = []kdCfg{
	{4, 2, 8, 1},
	{6, 3, 16, 2},
	{8, 8, 32, 3},
	{48, 16, 128, 1}, // Qwen3.5/3.8-like: 48 value heads, 16 key heads, head dim 128
	{12, 4, 128, 2},
}

func kdRefConv(x []float32, w []float32, n, convDim, ks int) []float64 {
	y := make([]float64, n*convDim)
	for t := 0; t < n; t++ {
		for c := 0; c < convDim; c++ {
			var s float64
			for kk := 0; kk < ks; kk++ {
				p := t - (ks - 1) + kk
				if p < 0 {
					continue
				}
				s += float64(x[p*convDim+c]) * float64(w[c*ks+kk])
			}
			y[t*convDim+c] = s / (1 + math.Exp(-s))
		}
	}
	return y
}

type kdConvCfg struct{ B, convDim, ks int }

func runConvPlan(t *testing.T, c kdConvCfg, chunks []int) {
	r := rand.New(rand.NewSource(int64(c.convDim*31 + c.ks + len(chunks))))
	total := 0
	for _, n := range chunks {
		total += n
	}
	x := make([][]float32, c.B)
	for b := range x {
		x[b] = kdRand(r, total*c.convDim, -2, 2)
	}
	w := kdRand(r, c.convDim*c.ks, -1, 1)

	histLen := c.B * c.convDim * (c.ks - 1)
	e := newKEnvNoSeq(t, 16, c.convDim*c.ks*4, 0)
	e.ConvHis = make([]float32, histLen)
	e.Bufs.DeltaNetConvHistory = f32Ptr(e.ConvHis)
	copy(unsafe.Slice((*float32)(unsafe.Pointer(&e.W[0])), len(e.W)/4), w)

	start := 0
	for ci, n := range chunks {
		rows := c.B * n
		inOff, outOff := 0, rows*c.convDim
		e.Act = make([]float32, 2*rows*c.convDim)
		e.Bufs.ActPool = f32Ptr(e.Act)
		e.SeqPos = make([]int32, rows)
		e.Bufs.SeqPos = i32Ptr(e.SeqPos)
		for b := 0; b < c.B; b++ {
			copy(e.Act[inOff+b*n*c.convDim:], x[b][start*c.convDim:(start+n)*c.convDim])
			for j := 0; j < n; j++ {
				e.SeqPos[b*n+j] = int32(start + j)
			}
		}
		e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.CausalConv1DSiLU(uint64(inOff), 0, 0, uint64(outOff), rows, c.convDim, c.ks, n)
		})
		for b := 0; b < c.B; b++ {
			want := kdRefConv(x[b], w, start+n, c.convDim, c.ks)[start*c.convDim:]
			got := kdF64(e.Act[outOff+b*n*c.convDim : outOff+(b+1)*n*c.convDim])
			kdClose(t, fmt.Sprintf("chunk %d seq %d", ci, b), got, want, 1e-5)
		}
		start += n
	}
	for b := 0; b < c.B; b++ {
		for ch := 0; ch < c.convDim; ch++ {
			for j := 0; j < c.ks-1; j++ {
				p := total - (c.ks - 1) + j
				var want float32
				if p >= 0 {
					want = x[b][p*c.convDim+ch]
				}
				require.Equal(t, want, e.ConvHis[(b*c.convDim+ch)*(c.ks-1)+j], "history b=%d c=%d j=%d", b, ch, j)
			}
		}
	}
}

// kdPointerArgDriver reports NeedsPointerArgICBKernels, so CompileProgram binds the per-row seqPos buffer (ragged prefill tiles).
type kdPointerArgDriver struct{ *cpu.Driver }

func (kdPointerArgDriver) NeedsPointerArgICBKernels() bool { return true }

func (e *kenv) runProgramPointerArg(prog *program.KernelProgram) {
	e.t.Helper()
	d := kdPointerArgDriver{e.Driver}
	c, err := compile.CompileProgram(d, cpu.KernelModule(), prog, e.Bufs)
	require.NoError(e.t, err)
	require.NoError(e.t, e.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, nil, c.Resources))
	c.Release()
}

func (e *kenv) runPointerArg(build func(b *program.ProgramBuilder) *program.ProgramBuilder) {
	e.t.Helper()
	prog, err := build(program.NewProgramBuilder()).Build()
	require.NoError(e.t, err)
	e.runProgramPointerArg(prog)
}

var g1x1 = [3]uint32{1, 1, 1}

func tinyBuf(n int) *cpu.DevicePtr { return f32Ptr(make([]float32, max(n, 1))) }

func refConv2D(in, w, bias []float64, batch, inC, outC, inH, inW, kH, kW, sH, sW, pH, pW int) []float64 {
	outH, outW := (inH-kH+2*pH)/sH+1, (inW-kW+2*pW)/sW+1
	out := make([]float64, batch*outC*outH*outW)
	for b := 0; b < batch; b++ {
		for oc := 0; oc < outC; oc++ {
			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					v := bias[oc]
					for ic := 0; ic < inC; ic++ {
						for kh := 0; kh < kH; kh++ {
							for kw := 0; kw < kW; kw++ {
								ih, iw := oh*sH-pH+kh, ow*sW-pW+kw
								if ih < 0 || ih >= inH || iw < 0 || iw >= inW {
									continue
								}
								v += in[((b*inC+ic)*inH+ih)*inW+iw] * w[((oc*inC+ic)*kH+kh)*kW+kw]
							}
						}
					}
					out[((b*outC+oc)*outH+oh)*outW+ow] = v
				}
			}
		}
	}
	return out
}

func refConvT2D(in, w, bias []float64, batch, inC, outC, inH, inW, kH, kW, sH, sW, pH, pW int) []float64 {
	outH, outW := (inH-1)*sH-2*pH+kH, (inW-1)*sW-2*pW+kW
	out := make([]float64, batch*outC*outH*outW)
	for b := 0; b < batch; b++ {
		for oc := 0; oc < outC; oc++ {
			for i := 0; i < outH*outW; i++ {
				out[(b*outC+oc)*outH*outW+i] = bias[oc]
			}
		}
		for ic := 0; ic < inC; ic++ {
			for iy := 0; iy < inH; iy++ {
				for ix := 0; ix < inW; ix++ {
					for oc := 0; oc < outC; oc++ {
						for ky := 0; ky < kH; ky++ {
							for kx := 0; kx < kW; kx++ {
								oy, ox := iy*sH+ky-pH, ix*sW+kx-pW
								if oy < 0 || oy >= outH || ox < 0 || ox >= outW {
									continue
								}
								out[((b*outC+oc)*outH+oy)*outW+ox] += in[((b*inC+ic)*inH+iy)*inW+ix] * w[((ic*outC+oc)*kH+ky)*kW+kx]
							}
						}
					}
				}
			}
		}
	}
	return out
}

func f64s(x []float32) []float64 {
	o := make([]float64, len(x))
	for i, v := range x {
		o[i] = float64(v)
	}
	return o
}

type convCase struct {
	batch, inC, outC, inH, inW, kH, kW, sH, sW, pH, pW int
}

var convCases = []convCase{
	{1, 1, 1, 5, 5, 3, 3, 1, 1, 1, 1},
	{1, 3, 4, 8, 8, 3, 3, 1, 1, 1, 1},
	{2, 5, 9, 9, 7, 3, 3, 2, 2, 1, 1}, // odd channel counts, stride 2
	{1, 4, 6, 10, 10, 1, 1, 1, 1, 0, 0},
	{1, 3, 8, 16, 16, 7, 7, 2, 2, 3, 3},
	{2, 8, 8, 12, 12, 5, 3, 1, 2, 2, 0},
	{1, 16, 16, 32, 32, 3, 3, 1, 1, 1, 1},
}

func keHalf(f float32) uint16 {
	if f == 0 {
		return 0
	}
	sign := uint16(0)
	if f < 0 {
		sign, f = 0x8000, -f
	}
	e := int(math.Floor(math.Log2(float64(f))))
	m := float64(f)/math.Ldexp(1, e) - 1
	return sign | uint16(e+15)<<10 | uint16(math.Round(m*1024))
}

func keHalfVal(h uint16) float64 {
	sign := 1.0
	if h&0x8000 != 0 {
		sign = -1
	}
	e := int(h>>10) & 0x1F
	m := float64(h & 0x3FF)
	if e == 0 {
		return sign * math.Ldexp(m, -24)
	}
	return sign * math.Ldexp(1+m/1024, e-15)
}

func keBlocks(rng *rand.Rand, n int, q4 bool) ([]byte, []float64) {
	nb := (n + 31) / 32
	size := 34
	if q4 {
		size = 18
	}
	buf := make([]byte, nb*size)
	want := make([]float64, n)
	for b := 0; b < nb; b++ {
		h := keHalf(0.02 + rng.Float32()*0.3)
		buf[b*size], buf[b*size+1] = byte(h), byte(h>>8)
		for i := 0; i < 32; i++ {
			var v float64
			if q4 {
				nib := byte(rng.Intn(16))
				buf[b*size+2+i%16] |= nib << ((i / 16) * 4)
				v = (float64(nib) - 8) * keHalfVal(h)
			} else {
				q := int8(rng.Intn(256) - 128)
				buf[b*size+2+i] = byte(q)
				v = float64(q) * keHalfVal(h)
			}
			if b*32+i < n {
				want[b*32+i] = v
			}
		}
	}
	return buf, want
}

func unsafeBytes(f []float32) []byte {
	return f32Ptr(f).Bytes()[:len(f)*4]
}

func keSuperBlocks(rng *rand.Rand, n, blockBytes int) []byte {
	nsb := (n + 255) / 256
	buf := make([]byte, nsb*blockBytes)
	rng.Read(buf)
	for b := 0; b < nsb; b++ {
		for j := 0; j < 2; j++ {
			h := keHalf(0.01 + rng.Float32()*0.1)
			buf[b*blockBytes+2*j], buf[b*blockBytes+2*j+1] = byte(h), byte(h>>8)
		}
		if blockBytes == 210 {
			h := keHalf(0.01 + rng.Float32()*0.1)
			buf[b*blockBytes+208], buf[b*blockBytes+209] = byte(h), byte(h>>8)
		}
	}
	return buf
}

func keAttnRef(q []float32, key, val func(j int) []float32, keys []int, scale float64, bias func(j int) float64) []float64 {
	hd := len(q)
	out := make([]float64, hd)
	if len(keys) == 0 {
		return out
	}
	s := make([]float64, len(keys))
	mx := math.Inf(-1)
	for x, j := range keys {
		kv := key(j)
		for d := 0; d < hd; d++ {
			s[x] += float64(q[d]) * float64(kv[d])
		}
		s[x] *= scale
		if bias != nil {
			s[x] += bias(j)
		}
		mx = math.Max(mx, s[x])
	}
	var sum float64
	for x := range s {
		s[x] = math.Exp(s[x] - mx)
		sum += s[x]
	}
	for x, j := range keys {
		vv := val(j)
		for d := 0; d < hd; d++ {
			out[d] += s[x] / sum * float64(vv[d])
		}
	}
	return out
}

func keRand(seed int64, n int, amp float32) []float32 {
	rng := rand.New(rand.NewSource(seed))
	out := make([]float32, n)
	for i := range out {
		out[i] = (rng.Float32()*2 - 1) * amp
	}
	return out
}

func keBytes(b []byte) *cpu.DevicePtr { return cpu.WrapBytes(b) }

func keRun(t *testing.T, name string, grid, block [3]uint32, args ...any) {
	t.Helper()
	require.NoError(t, callKernel(t, name, grid, block, args...))
}

func keClose(t *testing.T, name string, got []float32, want []float64, atol, rtol float64) {
	t.Helper()
	require.Equal(t, len(want), len(got), name)
	for i := range want {
		d := math.Abs(float64(got[i]) - want[i])
		if d > atol+rtol*math.Abs(want[i]) || math.IsNaN(float64(got[i])) {
			require.Failf(t, "mismatch", "%s[%d]: got %g want %g (|d|=%g)", name, i, got[i], want[i], d)
		}
	}
}

func keF64(x []float32) []float64 {
	o := make([]float64, len(x))
	for i, v := range x {
		o[i] = float64(v)
	}
	return o
}

func b2i(b bool) int32 {
	if b {
		return 1
	}
	return 0
}

func keI32Buf(v int32) *cpu.DevicePtr { return i32Ptr([]int32{v}) }

func ktPutW(e *kenv, byteOff int, v []float32) {
	copy(unsafe.Slice((*float32)(unsafe.Pointer(&e.W[byteOff])), len(v)), v)
}

// ktAlloc is a bump allocator over the activation pool (float offsets).
type ktAlloc struct{ next uint64 }

func (a *ktAlloc) take(n int) uint64 {
	off := a.next
	a.next += uint64(n)
	return off
}

func ktRun(e *kenv, build func(b *program.ProgramBuilder) *program.ProgramBuilder) int {
	e.t.Helper()
	prog, err := build(program.NewProgramBuilder()).Build()
	require.NoError(e.t, err)
	c, err := compile.CompileProgram(e.Driver, cpu.KernelModule(), prog, e.Bufs)
	require.NoError(e.t, err)
	require.NoError(e.t, e.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, nil, c.Resources))
	n := c.NumCommands
	c.Release()
	return n
}

func ktRand(r *rand.Rand, n int, scale float32) []float32 { return randFloats(r, n, scale) }

func ktClose(t *testing.T, want []float64, got []float32, atol, rtol float64, what string) {
	t.Helper()
	require.Equal(t, len(want), len(got), what)
	for i := range want {
		tol := atol + rtol*math.Abs(want[i])
		{
			d := math.Abs(want[i] - float64(got[i]))
			require.Truef(t, (d <= tol), "%s: element %d got %v want %v (|diff| %g > tol %g)", what, i, got[i], want[i], d, tol)
		}
	}
}

func siluRef(x float64) float64 { return x / (1 + math.Exp(-x)) }

func sigmoidRef(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func geluErfRef(x float64) float64 { return 0.5 * x * (1 + math.Erf(x/math.Sqrt2)) }

func geluTanhRef(x float64) float64 {
	if x > 10 {
		return x
	}
	if x < -10 {
		return 0
	}
	y := 0.7978845608 * (x + 0.044715*x*x*x)
	y = math.Max(-10, math.Min(10, y))
	return 0.5 * x * (1 + math.Tanh(y))
}

func benchKernel(b *testing.B, name string, grid [3]uint32, args ...any) {
	b.Helper()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if err := callKernel(b, name, grid, [3]uint32{256, 1, 1}, args...); err != nil {
			b.Fatal(err)
		}
	}
}

func q5KRef(row []byte, k int) []float32 {
	out := make([]float32, k)
	for sb := 0; sb < k/256; sb++ {
		blk := row[sb*176 : (sb+1)*176]
		d, dmin := blockScaleHalf(blk, 0), blockScaleHalf(blk, 2)
		scales, qh, qs := blk[4:16], blk[16:48], blk[48:176]
		for i := 0; i < 256; i++ {
			j, within := i/64, i%64
			half, l := within/32, within%32
			is := 2*j + half
			sc, m := q4KScaleMin(scales, is)
			q := qs[32*j+l] & 0x0F
			if half == 1 {
				q = qs[32*j+l] >> 4
			}
			v := float32(q)
			if qh[l]>>(2*j+half)&1 != 0 {
				v += 16
			}
			out[sb*256+i] = d*float32(sc)*v - dmin*float32(m)
		}
	}
	return out
}

func kaBytesPtr(b []byte) *cpu.DevicePtr { return cpu.WrapBytes(b) }

func kaF32Bytes(s []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

func kaF64ToF32(x []float64) []float32 {
	o := make([]float32, len(x))
	for i, v := range x {
		o[i] = float32(v)
	}
	return o
}

func kaRopeRef(vec []float32, hd, rotDim, pos int, theta float64, neox bool) []float64 {
	out := make([]float64, hd)
	for i, v := range vec {
		out[i] = float64(v)
	}
	for i := 0; i < rotDim/2; i++ {
		f := float64(pos) / math.Pow(theta, float64(2*i)/float64(rotDim))
		c, s := math.Cos(f), math.Sin(f)
		ia, ib := 2*i, 2*i+1
		if neox {
			ia, ib = i, i+hd/2
		}
		a, b := float64(vec[ia]), float64(vec[ib])
		out[ia] = a*c - b*s
		out[ib] = a*s + b*c
	}
	return out
}

func kaCopy(x []float32) []float32 { return append([]float32(nil), x...) }

func kaQuantBound(t *testing.T, blk []byte, q4 bool, src []float32, what string) {
	t.Helper()
	step := math.Float32frombits(uint32(blk[0]) | uint32(blk[1])<<8 | uint32(blk[2])<<16 | uint32(blk[3])<<24)
	for e := 0; e < 32; e++ {
		d := math.Abs(float64(kaDequantBlock(blk, q4, e) - src[e]))
		require.LessOrEqualf(t, d, float64(step)*0.5+1e-6, "%s elem %d", what, e)
	}
}

func kaRMSRef(x []float32, gamma []float32, eps float64, gemma bool) []float64 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	inv := 1 / math.Sqrt(ss/float64(len(x))+eps)
	out := make([]float64, len(x))
	for i, v := range x {
		g := 1.0
		if gamma != nil {
			g = float64(gamma[i])
			if gemma {
				g += 1
			}
		}
		out[i] = float64(v) * inv * g
	}
	return out
}

// kvState builds the runtime state words: tokenPos, maxSeqLen, active rows, per-sequence KV floats, tokens per sequence.
func kvState(tokenPos, maxSeq, active, perSeq, tPerSeq int) []uint32 {
	s := make([]uint32, 16)
	s[0], s[1], s[3], s[12], s[13] = uint32(tokenPos), uint32(maxSeq), uint32(active), uint32(perSeq), uint32(tPerSeq)
	return s
}

func lebFloat(v float32) []byte {
	b := make([]byte, 4)
	binenc.LittleEndian.PutUint32(b, math.Float32bits(v))
	return b
}

var one3 = [3]uint32{1, 1, 1}

func kvShiftPlane(n int) []float32 {
	p := make([]float32, n)
	for i := range p {
		p[i] = float32(i%13) - 6
	}
	return p
}

func memheadParams(cp, kappa, eps, gE, gC, nLive float32) []float32 {
	p := make([]float32, backend.MemHeadParamLen)
	p[0], p[1], p[2], p[3], p[4], p[5] = cp, kappa, eps, gE, gC, nLive
	return p
}

func refRMSNorm(in, gamma []float32, rows, dim int, eps float64, gemma bool, res []float32) []float64 {
	out := make([]float64, rows*dim)
	for r := 0; r < rows; r++ {
		var ss float64
		for c := 0; c < dim; c++ {
			v := float64(in[r*dim+c])
			ss += v * v
		}
		inv := 1 / math.Sqrt(ss/float64(dim)+eps)
		for c := 0; c < dim; c++ {
			scale := 1.0
			if gamma != nil {
				scale = float64(gamma[c])
				if gemma {
					scale += 1
				}
			}
			v := float64(in[r*dim+c]) * inv * scale
			if res != nil {
				v += float64(res[r*dim+c])
			}
			out[r*dim+c] = v
		}
	}
	return out
}

func ksPack(t testing.TB, r *rand.Rand, code program.VMQuantType, rows, k int, scale float32) ([]byte, []float32) {
	t.Helper()
	w := randFloats(r, rows*k, scale)
	switch code {
	case program.QUANT_FP_32:
		buf := make([]byte, 0, rows*k*4)
		for _, v := range w {
			b := math.Float32bits(v)
			buf = append(buf, byte(b), byte(b>>8), byte(b>>16), byte(b>>24))
		}
		return buf, w
	case program.QUANT_BF_16:
		buf := make([]byte, 0, rows*k*2)
		ref := make([]float32, len(w))
		for i, v := range w {
			b := math.Float32bits(v)
			b += 0x7fff + (b>>16)&1
			hi := uint16(b >> 16)
			buf = append(buf, byte(hi), byte(hi>>8))
			ref[i] = math.Float32frombits(uint32(hi) << 16)
		}
		return buf, ref
	case program.QUANT_FP_16:
		buf := make([]byte, 0, rows*k*2)
		ref := make([]float32, len(w))
		for i, v := range w {
			h := floatToHalfBits(v)
			buf = append(buf, byte(h), byte(h>>8))
			ref[i] = halfToFloat32(h)
		}
		return buf, ref
	case program.QUANT_Q_4_0:
		return packRows(packQ4_0GGUF, w, rows, k)
	case program.QUANT_Q_8_0:
		return packRows(packQ8_0GGUF, w, rows, k)
	case program.QUANT_Q_6_K:
		return packRows(func(x []float32) ([]byte, []float32) { return packQ6_KGGUF(x, r) }, w, rows, k)
	case program.QUANT_Q_4_K:
		rb := k / 256 * 144
		buf := make([]byte, rows*rb)
		r.Read(buf)
		for s := 0; s < rows*k/256; s++ {
			blk := buf[s*144 : (s+1)*144]
			h := floatToHalfBits(0.0008 * (1 + r.Float32()))
			blk[0], blk[1] = byte(h), byte(h>>8)
			h = floatToHalfBits(0.0004 * r.Float32())
			blk[2], blk[3] = byte(h), byte(h>>8)
		}
		ref := make([]float32, rows*k)
		for j := 0; j < rows; j++ {
			dequantRow(backend.QUANT_Q_4_K, buf[j*rb:(j+1)*rb], ref[j*k:(j+1)*k], k)
		}
		return buf, ref
	}
	require.FailNowf(t, "unsupported quant", "ksPack: unsupported quant %d", code)
	return nil, nil
}

func naiveTopK(row []float32, K int) ([]float32, []int32) {
	type e struct {
		v float32
		i int32
	}
	var es []e
	for i, v := range row {
		if !math.IsNaN(float64(v)) && !math.IsInf(float64(v), -1) {
			es = append(es, e{v, int32(i)})
		}
	}
	sort.SliceStable(es, func(a, b int) bool { return es[a].v > es[b].v })
	vals, idx := make([]float32, K), make([]int32, K)
	for k := 0; k < K; k++ {
		if k < len(es) {
			vals[k], idx[k] = es[k].v, es[k].i
		} else {
			vals[k], idx[k] = float32(math.Inf(-1)), -1
		}
	}
	return vals, idx
}

func refPermute(in []float32, shape, perm []int) []float32 {
	nd := len(shape)
	inStride := make([]int, nd)
	s := 1
	for d := nd - 1; d >= 0; d-- {
		inStride[d] = s
		s *= shape[d]
	}
	outShape := make([]int, nd)
	for d := range perm {
		outShape[d] = shape[perm[d]]
	}
	out := make([]float32, len(in))
	coord := make([]int, nd)
	for idx := range out {
		rem := idx
		for d := nd - 1; d >= 0; d-- {
			coord[d] = rem % outShape[d]
			rem /= outShape[d]
		}
		off := 0
		for d := 0; d < nd; d++ {
			off += coord[d] * inStride[perm[d]]
		}
		out[idx] = in[off]
	}
	return out
}

func softmaxRefRow(x []float32, scale float64, visible int) []float64 {
	out := make([]float64, len(x))
	mx := math.Inf(-1)
	for c := 0; c < visible; c++ {
		mx = math.Max(mx, float64(x[c])*scale)
	}
	var sum float64
	for c := 0; c < visible; c++ {
		out[c] = math.Exp(float64(x[c])*scale - mx)
		sum += out[c]
	}
	for c := 0; c < visible; c++ {
		out[c] /= sum
	}
	return out
}

func float32ToBytes(s []float32) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

func gatherFixture(t *testing.T, d backend.GPUDriver, logits []float32, indices []int32, outLen int) (backend.DevicePtr, backend.DevicePtr, backend.DevicePtr) {
	t.Helper()

	logitsPtr, err := d.Alloc(int64(len(logits)) * 4)
	require.NoError(t, err)
	indicesPtr, err := d.Alloc(int64(len(indices)) * 4)
	require.NoError(t, err)
	outPtr, err := d.Alloc(int64(outLen) * 4)
	require.NoError(t, err)

	require.NoError(t, d.MemcpyH2D(logitsPtr, unsafe.Slice((*byte)(unsafe.Pointer(&logits[0])), len(logits)*4)))
	require.NoError(t, d.MemcpyH2D(indicesPtr, unsafe.Slice((*byte)(unsafe.Pointer(&indices[0])), len(indices)*4)))
	return logitsPtr, indicesPtr, outPtr
}

func readFloats(t *testing.T, d backend.GPUDriver, ptr backend.DevicePtr, n int) []float32 {
	t.Helper()
	raw := make([]byte, n*4)
	require.NoError(t, d.MemcpyD2H(raw, ptr))
	return unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), n)
}

func f32Of(t *testing.T, p *cpu.DevicePtr) []float32 {
	t.Helper()
	return toFloat32Slice(p)
}

func newCPUCtx(t *testing.T) (*cpu.Driver, backend.DriverContext) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	return d, backend.DriverContext{Driver: d}
}

func halfBuf(n int) (*cpu.DevicePtr, []uint16) {
	b := make([]byte, 2*n)
	return cpu.WrapBytes(b), unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n)
}

func denseRef(a []float32, wDeq []float32, m, n, k int, transposeA bool) []float64 {
	out := make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var s float64
			for p := 0; p < k; p++ {
				av := a[i*k+p]
				if transposeA {
					av = a[p*m+i]
				}
				s += float64(av) * float64(wDeq[j*k+p])
			}
			out[i*n+j] = s
		}
	}
	return out
}

func packRows(pack func([]float32) ([]byte, []float32), w []float32, n, k int) ([]byte, []float32) {
	var buf []byte
	var deq []float32
	for j := 0; j < n; j++ {
		b, d := pack(w[j*k : (j+1)*k])
		buf = append(buf, b...)
		deq = append(deq, d...)
	}
	return buf, deq
}

func randFloats(r *rand.Rand, n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = (r.Float32()*2 - 1) * scale
	}
	return out
}

func packQ4_0GGUF(x []float32) ([]byte, []float32) {
	nb := len(x) / 32
	buf := make([]byte, nb*Q_4_0_BLOCK_BYTES)
	ref := make([]float32, len(x))
	for b := 0; b < nb; b++ {
		blk := x[b*32 : (b+1)*32]
		var amax float32
		for _, v := range blk {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax = a
			}
		}
		d := amax / 8
		if d == 0 {
			d = 1
		}
		hd := floatToHalfBits(d)
		d = halfToFloat32(hd)
		buf[b*18] = byte(hd)
		buf[b*18+1] = byte(hd >> 8)
		for i := 0; i < 32; i++ {
			q := int(math.Round(float64(blk[i]/d))) + 8
			if q < 0 {
				q = 0
			}
			if q > 15 {
				q = 15
			}
			ref[b*32+i] = float32(q-8) * d
			if i < 16 {
				buf[b*18+2+i] |= byte(q)
			} else {
				buf[b*18+2+i-16] |= byte(q) << 4
			}
		}
	}
	return buf, ref
}

func packQ8_0GGUF(x []float32) ([]byte, []float32) {
	nb := len(x) / 32
	buf := make([]byte, nb*Q_8_0_BLOCK_BYTES)
	ref := make([]float32, len(x))
	for b := 0; b < nb; b++ {
		blk := x[b*32 : (b+1)*32]
		var amax float32
		for _, v := range blk {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax = a
			}
		}
		d := amax / 127
		if d == 0 {
			d = 1
		}
		hd := floatToHalfBits(d)
		d = halfToFloat32(hd)
		buf[b*34] = byte(hd)
		buf[b*34+1] = byte(hd >> 8)
		for i := 0; i < 32; i++ {
			q := int(math.Round(float64(blk[i] / d)))
			if q > 127 {
				q = 127
			}
			if q < -128 {
				q = -128
			}
			buf[b*34+2+i] = byte(int8(q))
			ref[b*32+i] = float32(q) * d
		}
	}
	return buf, ref
}

func floatToHalfBits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>16) & 0x8000
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	h := sign | uint16(exp)<<10 | uint16(mant>>13)
	if mant&0x1000 != 0 {
		h++
	}
	return h
}

func relClose(a, b, rel, abs float32) bool {
	d := float32(math.Abs(float64(a - b)))
	return d <= abs || d <= rel*float32(math.Max(math.Abs(float64(a)), math.Abs(float64(b))))
}

func packQ6_KGGUF(x []float32, r *rand.Rand) ([]byte, []float32) {
	nsb := len(x) / 256
	buf := make([]byte, nsb*Q_6_K_BLOCK_BYTES)
	ref := make([]float32, len(x))
	for sb := 0; sb < nsb; sb++ {
		blk := buf[sb*Q_6_K_BLOCK_BYTES : (sb+1)*Q_6_K_BLOCK_BYTES]
		src := x[sb*256 : (sb+1)*256]
		var amax float32
		for _, v := range src {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax = a
			}
		}
		d := amax / 32 / 100
		if d == 0 {
			d = 0.001
		}
		hd := floatToHalfBits(d)
		d = halfToFloat32(hd)
		blk[208], blk[209] = byte(hd), byte(hd>>8)
		var sc [16]int8
		for i := range sc {
			sc[i] = int8(r.Intn(100) + 20)
			if r.Intn(4) == 0 {
				sc[i] = -sc[i]
			}
			blk[192+i] = byte(sc[i])
		}
		var q [256]int
		for i := range q {
			g := i / 16
			v := int(math.Round(float64(src[i] / (d * float32(sc[g])))))
			if v < -32 {
				v = -32
			}
			if v > 31 {
				v = 31
			}
			q[i] = v + 32
			ref[sb*256+i] = d * float32(sc[g]) * float32(v)
		}
		for h := 0; h < 2; h++ {
			for l := 0; l < 32; l++ {
				q0, q1 := q[128*h+l], q[128*h+32+l]
				q2, q3 := q[128*h+64+l], q[128*h+96+l]
				blk[64*h+l] = byte(q0&0xF | (q2&0xF)<<4)
				blk[64*h+32+l] = byte(q1&0xF | (q3&0xF)<<4)
				blk[128+32*h+l] = byte(q0>>4 | (q1>>4)<<2 | (q2>>4)<<4 | (q3>>4)<<6)
			}
		}
	}
	return buf, ref
}

// q8Block builds one Q8_0 block with scale d (half bits) and the given quants.
func q8Block(d uint16, q func(i int) int8) []byte {
	b := make([]byte, Q_8_0_BLOCK_BYTES)
	b[0], b[1] = byte(d), byte(d>>8)
	for i := 0; i < 32; i++ {
		b[2+i] = byte(q(i))
	}
	return b
}

func onesQ8(n int) ([]int8, []float32) {
	xq := make([]int8, n*32)
	for i := range xq {
		xq[i] = 1
	}
	xs := make([]float32, n)
	for i := range xs {
		xs[i] = 1
	}
	return xq, xs
}
