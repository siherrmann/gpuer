package math

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/platform/cpu"
)

const (
	// GRAIN_STREAM is the elements per chunk of a memory-bound streaming op.
	GRAIN_STREAM = 1 << 15
	// GRAIN_TRANSC is the elements per chunk of an op dominated by exp, erf or tanh.
	GRAIN_TRANSC = 1 << 12
)

// Elementwise, normalization, activation and sampling ops.
//
// Large tensors are split across the worker pool; small ones (a decode step's
// 5120-wide vectors) run inline, where a dispatch would cost more than the op.
// exp/erf/tanh use float32 polynomial approximations (about 1-2 ulp) instead of
// the float64 math package -- SwiGLU over a 17408-wide FFN otherwise costs
// ~0.5 ms per layer.

// fastExp approximates exp(x) in float32 via a range reduction plus a
// degree-6 polynomial, trading ~1-2 ulp of accuracy for speed over math.Exp.
func fastExp(x float32) float32 {
	const (
		hi   = 88.3762626647949
		lo   = -87.3365478515625
		log2 = 1.44269504088896341
		c1   = 0.693359375
		c2   = -2.12194440e-4
	)
	if x > hi {
		x = hi
	} else if x < lo {
		return 0
	}
	fx := x*log2 + 0.5
	n := int32(fx)
	if float32(n) > fx {
		n--
	}
	fn := float32(n)
	x -= fn * c1
	x -= fn * c2
	z := x * x
	y := ((((((1.9875691500e-4*x+1.3981999507e-3)*x+8.3334519073e-3)*x+4.1665795894e-2)*x+1.6666665459e-1)*x+5.0000001201e-1)*z + x + 1)
	return y * math.Float32frombits(intconv.Wrap[uint32](n+127)<<23)
}

// fastErf approximates erf(x) in float32 using the Abramowitz-Stegun
// rational approximation built on fastExp.
func fastErf(x float32) float32 {
	sign := float32(1)
	if x < 0 {
		sign, x = -1, -x
	}
	const (
		p  = 0.3275911
		a1 = 0.254829592
		a2 = -0.284496736
		a3 = 1.421413741
		a4 = -1.453152027
		a5 = 1.061405429
	)
	t := 1 / (1 + p*x)
	poly := ((((a5*t+a4)*t+a3)*t+a2)*t + a1) * t
	return sign * (1 - poly*fastExp(-x*x))
}

// fastTanh approximates tanh(x) in float32 from fastExp, saturating to +-1
// beyond |x| > 9.
func fastTanh(x float32) float32 {
	if x > 9 {
		return 1
	}
	if x < -9 {
		return -1
	}
	e := fastExp(2 * x)
	return (e - 1) / (e + 1)
}

func checkLen(op string, n int, lens ...int) error {
	for _, l := range lens {
		if l < n {
			return fmt.Errorf("cpu %s: buffer holds %d elements, need %d", op, l, n)
		}
	}
	return nil
}

func (e *MathEngine) RMSNorm(ctx backend.DriverContext, in, weight, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32, normType ...backend.NormType) error {
	x, w, o := toFloat32Slice(in), toFloat32Slice(weight), toFloat32Slice(out)
	if err := checkLen("RMSNorm", batchSeq*hiddenDim, len(x), len(o)); err != nil {
		return err
	}
	if err := checkLen("RMSNorm weight", hiddenDim, len(w)); err != nil {
		return err
	}
	gemma := len(normType) > 0 && normType[0] == backend.NORM_TYPE_GEMMA
	parallelMACs(batchSeq, hiddenDim*2, func(lo, hi int) {
		for b := lo; b < hi; b++ {
			row := x[b*hiddenDim : (b+1)*hiddenDim]
			dst := o[b*hiddenDim : (b+1)*hiddenDim]
			mean := dotF32(row, row) / float32(hiddenDim)
			inv := float32(1.0 / math.Sqrt(float64(mean+eps)))
			if gemma {
				for c, v := range row {
					dst[c] = (v * inv) * (1 + w[c])
				}
			} else {
				for c, v := range row {
					dst[c] = (v * inv) * w[c]
				}
			}
		}
	})
	return nil
}

func (e *MathEngine) LayerNorm(ctx backend.DriverContext, in, gamma, beta, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32) error {
	x, g, bt, o := toFloat32Slice(in), toFloat32Slice(gamma), toFloat32Slice(beta), toFloat32Slice(out)
	if err := checkLen("LayerNorm", batchSeq*hiddenDim, len(x), len(o)); err != nil {
		return err
	}
	parallelMACs(batchSeq, hiddenDim*3, func(lo, hi int) {
		for b := lo; b < hi; b++ {
			row := x[b*hiddenDim : (b+1)*hiddenDim]
			dst := o[b*hiddenDim : (b+1)*hiddenDim]
			mean, variance := meanVarF32(row)
			invStd := float32(1.0 / math.Sqrt(math.Max(0.0, float64(variance))+float64(eps)))
			for c, v := range row {
				val := (v - mean) * invStd
				if g != nil {
					val *= g[c]
				}
				if bt != nil {
					val += bt[c]
				}
				dst[c] = val
			}
		}
	})
	return nil
}

func (e *MathEngine) Softmax(ctx backend.DriverContext, in, out backend.DevicePtr, rows, cols int, scale float32) error {
	x, o := toFloat32Slice(in), toFloat32Slice(out)
	if err := checkLen("Softmax", rows*cols, len(x), len(o)); err != nil {
		return err
	}
	parallelFor(rows, max(1, GRAIN_TRANSC/max(cols, 1)), func(lo, hi int) {
		for r := lo; r < hi; r++ {
			row := x[r*cols : (r+1)*cols]
			dst := o[r*cols : (r+1)*cols]
			maxScore := float32(-1e30)
			for _, v := range row {
				if s := v * scale; s > maxScore {
					maxScore = s
				}
			}
			inv := 1 / expShiftSumF32(dst, row, scale, maxScore)
			for c := range dst {
				dst[c] *= inv
			}
		}
	})
	return nil
}

func (e *MathEngine) SoftCap(ctx backend.DriverContext, in, out backend.DevicePtr, capVal float32, n int) error {
	x, o := toFloat32Slice(in), toFloat32Slice(out)
	if err := checkLen("SoftCap", n, len(x), len(o)); err != nil {
		return err
	}
	parallelFor(n, GRAIN_TRANSC, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			o[i] = capVal * fastTanh(x[i]/capVal)
		}
	})
	return nil
}

func (e *MathEngine) SwiGLU(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	g, u, o := toFloat32Slice(gate), toFloat32Slice(up), toFloat32Slice(out)
	if err := checkLen("SwiGLU", numElements, len(g), len(u), len(o)); err != nil {
		return err
	}
	parallelFor(numElements, GRAIN_TRANSC, func(lo, hi int) {
		gs, us, os := g[lo:hi], u[lo:hi], o[lo:hi]
		for i, v := range gs {
			os[i] = (v / (1 + fastExp(-v))) * us[i]
		}
	})
	return nil
}

// geluErf computes the exact (erf-based) GELU activation of x.
func geluErf(x float32) float32 {
	return 0.5 * x * (1 + fastErf(x*0.70710678118654752))
}

// GeGLU applies the tanh-approximated GELU gate to gate, elementwise, and
// multiplies by up.
func (e *MathEngine) GeGLU(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	g, u, o := toFloat32Slice(gate), toFloat32Slice(up), toFloat32Slice(out)
	if err := checkLen("GeGLU", numElements, len(g), len(u), len(o)); err != nil {
		return err
	}
	parallelFor(numElements, GRAIN_TRANSC, func(lo, hi int) {
		gs, us, os := g[lo:hi], u[lo:hi], o[lo:hi]
		for i, v := range gs {
			os[i] = geluTanhVal(v) * us[i]
		}
	})
	return nil
}

func (e *MathEngine) GELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	return unary("GELU", in, out, numElements, GRAIN_TRANSC, geluErf)
}

func (e *MathEngine) GELUTanh(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	return unary("GELUTanh", in, out, numElements, GRAIN_TRANSC, func(x float32) float32 {
		return 0.5 * x * (1 + fastTanh(0.7978845608028654*(x+0.044715*x*x*x)))
	})
}

func (e *MathEngine) QuickGELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	return unary("QuickGELU", in, out, numElements, GRAIN_TRANSC, func(x float32) float32 {
		return x / (1 + fastExp(-1.702*x))
	})
}

func (e *MathEngine) SiLU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	return unary("SiLU", in, out, numElements, GRAIN_TRANSC, func(x float32) float32 {
		return x / (1 + fastExp(-x))
	})
}

func (e *MathEngine) Sigmoid(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	return unary("Sigmoid", in, out, numElements, GRAIN_TRANSC, func(x float32) float32 {
		return 1 / (1 + fastExp(-x))
	})
}

func (e *MathEngine) ReLU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	return unary("ReLU", in, out, numElements, GRAIN_STREAM, func(x float32) float32 {
		if x < 0 {
			return 0
		}
		return x
	})
}

func (e *MathEngine) Scale(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, factor float32) error {
	x, o := toFloat32Slice(in), toFloat32Slice(out)
	if err := checkLen("Scale", numElements, len(x), len(o)); err != nil {
		return err
	}
	parallelFor(numElements, GRAIN_STREAM, func(lo, hi int) {
		xs, os := x[lo:hi], o[lo:hi]
		for i, v := range xs {
			os[i] = v * factor
		}
	})
	return nil
}

// unary applies f elementwise to the first n elements of in, writing to out,
// parallelizing over chunks of size grain; op names the caller for error
// messages.
func unary(op string, in, out backend.DevicePtr, n, grain int, f func(float32) float32) error {
	x, o := toFloat32Slice(in), toFloat32Slice(out)
	if err := checkLen(op, n, len(x), len(o)); err != nil {
		return err
	}
	parallelFor(n, grain, func(lo, hi int) {
		xs, os := x[lo:hi], o[lo:hi]
		for i, v := range xs {
			os[i] = f(v)
		}
	})
	return nil
}

func binary(op string, a, b, c backend.DevicePtr, n int, f func(x, y float32) float32) error {
	x, y, o := toFloat32Slice(a), toFloat32Slice(b), toFloat32Slice(c)
	if err := checkLen(op, n, len(x), len(y), len(o)); err != nil {
		return err
	}
	parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
		xs, ys, os := x[lo:hi], y[lo:hi], o[lo:hi]
		for i, v := range xs {
			os[i] = f(v, ys[i])
		}
	})
	return nil
}

func (e *MathEngine) ElementwiseAdd(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	x, y, o := toFloat32Slice(A), toFloat32Slice(B), toFloat32Slice(C)
	if err := checkLen("ElementwiseAdd", numElements, len(x), len(y), len(o)); err != nil {
		return err
	}
	parallelFor(numElements, GRAIN_STREAM, func(lo, hi int) {
		xs, ys, os := x[lo:hi], y[lo:hi], o[lo:hi]
		for i, v := range xs {
			os[i] = v + ys[i]
		}
	})
	return nil
}

func (e *MathEngine) ElementwiseMul(ctx backend.DriverContext, A, B, C backend.DevicePtr, numElements int) error {
	return binary("ElementwiseMul", A, B, C, numElements, func(x, y float32) float32 { return x * y })
}

func (e *MathEngine) ResidualAdd(ctx backend.DriverContext, accum, residual backend.DevicePtr, size int) error {
	a, r := toFloat32Slice(accum), toFloat32Slice(residual)
	if err := checkLen("ResidualAdd", size, len(a), len(r)); err != nil {
		return err
	}
	parallelFor(size, GRAIN_STREAM, func(lo, hi int) {
		as, rs := a[lo:hi], r[lo:hi]
		for i, v := range rs {
			as[i] += v
		}
	})
	return nil
}

func (e *MathEngine) AddAndScale(ctx backend.DriverContext, A, B, out backend.DevicePtr, scale float32, numElements int) error {
	a, b, o := toFloat32Slice(A), toFloat32Slice(B), toFloat32Slice(out)
	n := min(numElements, len(a), len(b), len(o))
	parallelFor(n, GRAIN_STREAM, func(lo, hi int) {
		as, bs, os := a[lo:hi], b[lo:hi], o[lo:hi]
		for i, v := range as {
			os[i] = (v + bs[i]) * scale
		}
	})
	return nil
}

func (e *MathEngine) BiasAdd(ctx backend.DriverContext, in, bias, out backend.DevicePtr, numRows, numCols int) error {
	x, bs, o := toFloat32Slice(in), toFloat32Slice(bias), toFloat32Slice(out)
	if err := checkLen("BiasAdd", numRows*numCols, len(x), len(o)); err != nil {
		return err
	}
	if err := checkLen("BiasAdd bias", numCols, len(bs)); err != nil {
		return err
	}
	parallelFor(numRows, max(1, GRAIN_STREAM/max(numCols, 1)), func(lo, hi int) {
		for r := lo; r < hi; r++ {
			xr, or := x[r*numCols:(r+1)*numCols], o[r*numCols:(r+1)*numCols]
			for c, v := range xr {
				or[c] = v + bs[c]
			}
		}
	})
	return nil
}

// RoPE2D3D applies multi-axis rotary position embeddings in place to q (and
// k, if non-nil), splitting headDim into dims independent rotation groups
// each sized headDim/dims (e.g. 2D/3D vision RoPE), using position bs%seqLen
// within each group.
func (e *MathEngine) RoPE2D3D(ctx backend.DriverContext, q, k backend.DevicePtr, batchSize, seqLen, numHeads, headDim, dims int, theta float32) error {
	qs, ks := toFloat32Slice(q), toFloat32Slice(k)
	if dims <= 0 || headDim <= 0 {
		return fmt.Errorf("cpu RoPE2D3D: invalid headDim=%d dims=%d", headDim, dims)
	}
	per := headDim / dims
	pairs := (per + 1) / 2
	pow := make([]float64, pairs)
	for j := range pow {
		pow[j] = math.Pow(float64(theta), float64(2*j)/float64(per))
	}
	rotate := func(buf []float32, base int, cs, sn []float32) {
		for d := 0; d < dims; d++ {
			for j := 0; j < pairs; j++ {
				off1 := base + d*per + 2*j
				off2 := off1 + 1
				if off2 < len(buf) {
					a, b := buf[off1], buf[off2]
					buf[off1] = a*cs[j] - b*sn[j]
					buf[off2] = a*sn[j] + b*cs[j]
				}
			}
		}
	}
	parallelMACs(batchSize*seqLen, numHeads*headDim*2, func(lo, hi int) {
		cs := make([]float32, pairs)
		sn := make([]float32, pairs)
		for bs := lo; bs < hi; bs++ {
			pos := float64(bs % seqLen)
			for j := range cs {
				freq := pos / pow[j]
				cs[j] = float32(math.Cos(freq))
				sn[j] = float32(math.Sin(freq))
			}
			for h := 0; h < numHeads; h++ {
				base := (bs*numHeads + h) * headDim
				rotate(qs, base, cs, sn)
				if ks != nil {
					rotate(ks, base, cs, sn)
				}
			}
		}
	})
	return nil
}

// topKList is a descending (value, index) list of fixed length K, seeded with
// the same (-1e30, -1) sentinel the scalar version reported for "no candidate".
type topKList struct {
	vals []float32
	idx  []int32
}

func newTopK(k int) topKList {
	t := topKList{vals: make([]float32, k), idx: make([]int32, k)}
	for i := range t.vals {
		t.vals[i], t.idx[i] = -1e30, -1
	}
	return t
}

// offer inserts (v, i) into the descending top-K list if v beats the
// current minimum, shifting smaller entries down to keep the list sorted.
func (t *topKList) offer(v float32, i int32) {
	last := len(t.vals) - 1
	if !(v > t.vals[last]) {
		return
	}
	p := last
	for p > 0 && v > t.vals[p-1] {
		t.vals[p], t.idx[p] = t.vals[p-1], t.idx[p-1]
		p--
	}
	t.vals[p], t.idx[p] = v, i
}

// GPUTopKBatch finds, for each of batchTokens rows of vocabSize logits, the
// K largest values and their indices, writing them in descending order to
// outVals/outIdx. Each row is split into chunks found in parallel and then
// merged.
func (e *MathEngine) GPUTopKBatch(ctx backend.DriverContext, logits, outVals, outIdx backend.DevicePtr, K, vocabSize, batchTokens int) error {
	L, ov, oi := toFloat32Slice(logits), toFloat32Slice(outVals), toInt32Slice(outIdx)
	if K <= 0 {
		return nil
	}
	for b := 0; b < batchTokens; b++ {
		off := b * vocabSize
		if off >= len(L) {
			break
		}
		row := L[off:min(off+vocabSize, len(L))]

		nChunks := 1
		if len(row) >= 1<<15 {
			nChunks = max(1, min(threadCount()*2, len(row)/(1<<14)))
		}
		size := (len(row) + nChunks - 1) / nChunks
		parts := make([]topKList, nChunks)
		parallelFor(nChunks, 1, func(clo, chi int) {
			for c := clo; c < chi; c++ {
				t := newTopK(K)
				lo, hi := c*size, min((c+1)*size, len(row))
				for i := lo; i < hi; i++ {
					if v := row[i]; v > t.vals[K-1] {
						t.offer(v, intconv.To[int32](i))
					}
				}
				parts[c] = t
			}
		})
		res := parts[0]
		for _, p := range parts[1:] {
			for k := 0; k < K && p.idx[k] >= 0; k++ {
				res.offer(p.vals[k], p.idx[k])
			}
		}
		for k := 0; k < K; k++ {
			if at := b*K + k; at < len(ov) {
				ov[at] = res.vals[k]
			}
			if at := b*K + k; at < len(oi) {
				oi[at] = res.idx[k]
			}
			if res.idx[k] >= 0 {
				row[res.idx[k]] = -1e30
			}
		}
	}
	return nil
}

// embedRowBytes returns the byte stride of one embedding-table row of
// embDim elements stored as quant type qt.
func embedRowBytes(qt backend.QuantType, embDim int) (int, bool) {
	// Quantized rows are padded to whole blocks (embedRowKernelBytes), so a
	// dim that is not a block multiple still has a well defined row stride.
	return embedRowKernelBytes(qt, embDim), true
}

// embedRow dequantizes the tokenID-th row (embDim elements, quant type qt)
// out of table into dst and applies scale, reporting false if table is too
// small or the row is out of bounds. Negative tokenID is treated as 0, the
// same contract the GPU kernels use.
func embedRow(table []byte, tokenID, embDim int, qt backend.QuantType, dst []float32, scale float32) bool {
	if tokenID < 0 {
		tokenID = 0 // contract shared with the GPU kernels: negative ids read row 0
	}
	if tokenID < 0 {
		tokenID = 0 // same contract as the GPU kernels: a negative id reads row 0
	}
	if embDim <= 0 || len(dst) == 0 {
		return false
	}
	rowBytes, ok := embedRowBytes(qt, embDim)
	if !ok {
		return false
	}
	start := tokenID * rowBytes
	if start < 0 || start+rowBytes > len(table) {
		return false
	}
	row := table[start : start+rowBytes]
	if len(dst) > embDim {
		dst = dst[:embDim]
	}
	switch qt {
	case backend.QUANT_Q_4_0, backend.QUANT_Q_4_1, backend.QUANT_Q_8_0, backend.QUANT_Q_4_K, backend.QUANT_Q_5_K, backend.QUANT_Q_6_K, backend.QUANT_PQ_2_0:
		if be, _ := embedBlock(qt); len(dst) < embDim || (be > 0 && embDim%be != 0) {
			padded := (embDim + be - 1) / be * be
			tmp := make([]float32, padded)
			dequantRow(qt, row, tmp, padded)
			copy(dst, tmp)
		} else {
			dequantRow(qt, row, dst, embDim)
		}
	case backend.QUANT_FP_16:
		for i := range dst {
			dst[i] = fp16ToFloat32(uint16(row[2*i]) | uint16(row[2*i+1])<<8)
		}
	case backend.QUANT_BF_16:
		for i := range dst {
			dst[i] = math.Float32frombits((uint32(row[2*i]) | uint32(row[2*i+1])<<8) << 16)
		}
	case backend.QUANT_FP_8:
		for i := range dst {
			dst[i] = float32(intconv.Wrap[int8](row[i])) / 127.0
		}
	default:
		for i := range dst {
			dst[i] = *(*float32)(ptrAt(row, 4*i))
		}
	}
	if scale != 1 {
		for i := range dst {
			dst[i] *= scale
		}
	}
	return true
}

func tableBytes(table backend.DevicePtr) []byte {
	if p, ok := table.(*cpu.DevicePtr); ok && p != nil && p.Size() > 0 {
		return p.Bytes()
	}
	return nil
}

// EmbeddingLookup dequantizes a single token's embedding row from table into
// out.
func (e *MathEngine) EmbeddingLookup(ctx backend.DriverContext, table, out backend.DevicePtr, tokenID, embDim int, quantType backend.QuantType, scale float32) error {
	if scale == 0 {
		scale = 1
	}
	embedRow(tableBytes(table), tokenID, embDim, quantType, toFloat32Slice(out), scale)
	return nil
}

func (e *MathEngine) BatchEmbeddingLookup(ctx backend.DriverContext, table, out, tokenIDs backend.DevicePtr, seqLen, embDim int, quantType backend.QuantType, scale float32) error {
	toks, tb, o := toInt32Slice(tokenIDs), tableBytes(table), toFloat32Slice(out)
	if scale == 0 {
		scale = 1
	}
	n := min(seqLen, len(toks))
	parallelMACs(n, embDim*2, func(lo, hi int) {
		for s := lo; s < hi; s++ {
			if s*embDim >= len(o) {
				return
			}
			embedRow(tb, int(toks[s]), embDim, quantType, o[s*embDim:], scale)
		}
	})
	return nil
}

func (e *MathEngine) CrossAttentionCausal(ctx backend.DriverContext, q, k, v, out backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32, isCausal bool) error {
	qs, ks, vs, os := toFloat32Slice(q), toFloat32Slice(k), toFloat32Slice(v), toFloat32Slice(out)
	if err := checkLen("CrossAttention q/out", batch*nHeads*seqLenQ*headDim, len(qs), len(os)); err != nil {
		return err
	}
	if err := checkLen("CrossAttention k/v", batch*nHeads*seqLenKV*headDim, len(ks), len(vs)); err != nil {
		return err
	}
	if seqLenKV <= 0 {
		return nil
	}
	parallelMACs(batch*nHeads*seqLenQ, seqLenKV*headDim*2, func(lo, hi int) {
		sp := getF32(seqLenKV)
		scores := *sp
		for idx := lo; idx < hi; idx++ {
			i := idx % seqLenQ
			bh := idx / seqLenQ
			qOff := idx * headDim
			qRow := qs[qOff : qOff+headDim]

			limit := seqLenKV
			if isCausal && i < seqLenKV {
				limit = i + 1
			}
			kvBase := bh * seqLenKV * headDim
			maxLogit := float32(-1e30)
			for j := 0; j < limit; j++ {
				s := dotF32(qRow, ks[kvBase+j*headDim:kvBase+(j+1)*headDim]) * scale
				scores[j] = s
				if s > maxLogit {
					maxLogit = s
				}
			}
			var sumExp float32
			for j := 0; j < limit; j++ {
				scores[j] = fastExp(scores[j] - maxLogit)
				sumExp += scores[j]
			}
			dst := os[qOff : qOff+headDim]
			for d := range dst {
				dst[d] = 0
			}
			for j := 0; j < limit; j++ {
				axpyF32(scores[j], vs[kvBase+j*headDim:kvBase+(j+1)*headDim], dst)
			}
			inv := 1 / sumExp
			for d := range dst {
				dst[d] *= inv
			}
		}
		f32Pool.Put(sp)
	})
	return nil
}
