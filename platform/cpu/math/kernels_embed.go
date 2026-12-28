package math

import (
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Embedding / PLE / logit-gather kernels (quantization.metal's embedding
// lookups, nn.metal's ple_update_batched_kernel and gather_logits_kernel).
//
// Two different quantization-code conventions reach these kernels, exactly as
// on Metal, and they must not be confused:
//
//   - the eager embedding kernels (embedding_lookup / _device_index,
//     embedding_lookup_batched) take backend.QuantType numbers verbatim
//     (0 Q4_0, 1 Q8_0, 2 FP8, 3 FP32, 4 FP16, 12 Q4_K, 13 Q5_K, 14 Q6_K,
//     30 BF16) -- see eagerQuantToBackend;
//   - the ICB kernels (ple_update_batched) take
//     program.VMQuantType codes (0 FP32, 1 FP16, 2 Q4_K, 3 Q8_0, 4 Q6_K,
//     5 BF16, 6 Q5_K, 7 Q4_0) plus the aliases 12/13/14/8/30 the Metal source
//     also accepts -- see vmQuantToBackend.

func init() {
	regKernel(backend.KERNEL_EMBEDDING_LOOKUP, func(a *kargs) error {
		table, out := a.bytes(0), a.f32(1)
		tok, dim, qt, scale := a.n(2), a.n(3), a.n(4), a.fl(5)
		if a.err != nil {
			return a.err
		}
		embedRowKernel(table, tok, dim, eagerQuantToBackend(qt), out, scale)
		return nil
	})

	regKernel(backend.KERNEL_EMBEDDING_LOOKUP_BATCHED, func(a *kargs) error {
		table, out, ids := a.bytes(0), a.f32(1), a.i32(2)
		seqLen, dim, qt, scale := a.n(3), a.n(4), a.n(5), a.fl(6)
		if a.err != nil {
			return a.err
		}
		bq := eagerQuantToBackend(qt)
		n := min(seqLen, len(ids))
		if dim > 0 {
			n = min(n, len(out)/dim)
		}
		parallelMACs(n, dim*2, func(lo, hi int) {
			for s := lo; s < hi; s++ {
				embedRowKernel(table, int(ids[s]), dim, bq, out[s*dim:(s+1)*dim], scale)
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_GATHER_LOGITS, func(a *kargs) error {
		logits, idx, out := a.f32(0), a.i32(1), a.f32(2)
		n, vocab, batch := a.n(3), a.n(4), a.n(5)
		if a.err != nil {
			return a.err
		}
		total := batch * n
		if n <= 0 || total <= 0 {
			return nil
		}
		total = min(total, len(idx), len(out))
		negInf := float32(math.Inf(-1))
		for id := 0; id < total; id++ {
			b := id / n
			tok := int(idx[id])
			src := b*vocab + tok
			if tok < 0 || tok >= vocab || src >= len(logits) {
				out[id] = negInf
				continue
			}
			out[id] = logits[src]
		}
		return nil
	})

	regKernel(backend.KERNEL_PLE_UPDATE_BATCHED, pleUpdateBatched)
}

// vmQuantToBackend maps a program.VMQuantType code (and its Metal-accepted
// aliases) to the corresponding backend.QuantType, defaulting to fp32.
func vmQuantToBackend(code uint32) backend.QuantType {
	switch code & 0xFF {
	case 1:
		return backend.QUANT_FP_16
	case 2, 12:
		return backend.QUANT_Q_4_K
	case 3, 8:
		return backend.QUANT_Q_8_0
	case 4, 14:
		return backend.QUANT_Q_6_K
	case 5, 30:
		return backend.QUANT_BF_16
	case 6, 13:
		return backend.QUANT_Q_5_K
	case 7:
		return backend.QUANT_Q_4_0
	}
	return backend.QUANT_FP_32
}

// eagerQuantToBackend maps a backend.QuantType numeric code (the eager
// embedding kernels' convention) to a backend.QuantType, defaulting to
// fp32.
func eagerQuantToBackend(code int) backend.QuantType {
	switch code {
	case 0:
		return backend.QUANT_Q_4_0
	case 1:
		return backend.QUANT_Q_8_0
	case 2:
		return backend.QUANT_FP_8
	case 4:
		return backend.QUANT_FP_16
	case 12:
		return backend.QUANT_Q_4_K
	case 13:
		return backend.QUANT_Q_5_K
	case 14:
		return backend.QUANT_Q_6_K
	case 30:
		return backend.QUANT_BF_16
	case int(backend.QUANT_Q_4_1):
		return backend.QUANT_Q_4_1
	case int(backend.QUANT_PQ_2_0):
		return backend.QUANT_PQ_2_0
	}
	return backend.QUANT_FP_32
}

// embedBlock returns the element count and byte size of one quantization
// block for qt, or (0, 0) for an unblocked format.
func embedBlock(qt backend.QuantType) (elems, bytes int) {
	switch qt {
	case backend.QUANT_Q_4_0:
		return 32, Q_4_0_BLOCK_BYTES
	case backend.QUANT_Q_4_1:
		return 32, 20
	case backend.QUANT_Q_8_0:
		return 32, Q_8_0_BLOCK_BYTES
	case backend.QUANT_Q_4_K:
		return 256, 144
	case backend.QUANT_Q_5_K:
		return 256, Q_5_K_BLOCK_BYTES
	case backend.QUANT_Q_6_K:
		return 256, 210
	case backend.QUANT_PQ_2_0:
		return 128, PQ_2_0_BLOCK_BYTES
	}
	return 0, 0
}

// embedRowKernelBytes returns the byte stride of one embedding-table row of
// dim elements stored as quant type qt.
func embedRowKernelBytes(qt backend.QuantType, dim int) int {
	if be, bb := embedBlock(qt); be > 0 {
		return (dim + be - 1) / be * bb
	}
	switch qt {
	case backend.QUANT_BF_16, backend.QUANT_FP_16:
		return dim * 2
	case backend.QUANT_FP_8:
		return dim
	}
	return dim * 4
}

// embedRowKernel dequantizes the tok-th row (dim elements, quant type qt)
// out of table into dst and applies scale, reporting false if table is too
// small for that row. Negative tok is treated as 0.
func embedRowKernel(table []byte, tok, dim int, qt backend.QuantType, dst []float32, scale float32) bool {
	if dim <= 0 || len(dst) < dim {
		return false
	}
	if tok < 0 {
		tok = 0
	}
	rb := embedRowKernelBytes(qt, dim)
	start := int64(tok) * int64(rb)
	if start+int64(rb) > int64(len(table)) {
		return false
	}
	row := table[start : start+int64(rb)]
	dst = dst[:dim]
	switch qt {
	case backend.QUANT_FP_8:
		for i := range dst {
			dst[i] = float32(intconv.Wrap[int8](row[i])) / 127.0
		}
	default:
		if be, _ := embedBlock(qt); be > 0 && dim%be != 0 {
			padded := (dim + be - 1) / be * be
			tmp := make([]float32, padded)
			dequantRow(qt, row, tmp, padded)
			copy(dst, tmp)
		} else {
			dequantRow(qt, row, dst, dim)
		}
	}
	if scale != 1 {
		for i := range dst {
			dst[i] *= scale
		}
	}
	return true
}

// kRawBytes returns argument i's full buffer contents (unclamped, unlike
// kargs.bytes), or nil if the buffer is missing or empty.
func kRawBytes(a *kargs, i int) []byte {
	p, err := a.kc.Buf(i)
	if err != nil {
		a.fail(err)
		return nil
	}
	if p == nil || p.Size() == 0 {
		return nil
	}
	return p.Bytes()
}

func kRawF32(a *kargs, i int) []float32 {
	b := kRawBytes(a, i)
	if len(b) < 4 {
		return nil
	}
	return unsafeF32(b)
}

func kRawI32(a *kargs, i int) []int32 {
	f := kRawF32(a, i)
	if f == nil {
		return nil
	}
	return unsafeI32(f)
}

// pleUpdateBatched is ple_update_batched_kernel: projects the input
// activations, optionally adds a per-token PLE embedding lookup, then
// RMS-normalizes (with gamma) and blends the two contributions into out.
func pleUpdateBatched(a *kargs) error {
	tokIds := kRawI32(a, 0)
	inA := kRawF32(a, 1)
	embd := a.bytes(2)
	proj := a.f32(3)
	gamma := a.f32(4)
	out := kRawF32(a, 5)
	state := a.u32(6)
	dimM, dimN, dimK := a.n(7), a.n(8), a.n(9)
	projScale, flags := a.fl(10), a.un(11)
	if a.err != nil {
		return a.err
	}
	batch := 1
	if len(state) > 3 {
		batch = int(intconv.Wrap[int32](state[3]))
	}
	if batch < 1 {
		batch = 1
	}
	if dimM <= 0 || dimN <= 0 {
		return nil
	}
	total := dimM * dimN
	if len(inA) < batch*dimK {
		return errShort("ple_update_batched_kernel inA", len(inA), batch*dimK)
	}
	if len(out) < batch*total {
		return errShort("ple_update_batched_kernel out", len(out), batch*total)
	}
	if proj != nil && len(proj) < total*dimK {
		return errShort("ple_update_batched_kernel modelProj", len(proj), total*dimK)
	}
	qt := vmQuantToBackend(flags)

	projBuf := getF32(batch * total)
	defer f32Pool.Put(projBuf)
	pv := *projBuf
	if proj == nil {
		clear(pv)
	} else {
		parallelMACs(total, batch*dimK, func(lo, hi int) {
			for e := lo; e < hi; e++ {
				w := proj[e*dimK : (e+1)*dimK]
				for t := 0; t < batch; t++ {
					pv[t*total+e] = dotF32(inA[t*dimK:(t+1)*dimK], w) * projScale
				}
			}
		})
	}

	var tokVals []float32
	if embd != nil {
		tvBuf := getF32(batch * total)
		defer f32Pool.Put(tvBuf)
		tokVals = *tvBuf
		parallelMACs(batch, total*2, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				tok := 0
				if tokIds != nil && t < len(tokIds) {
					tok = int(tokIds[t])
				}
				if tok < 0 || tok >= 262144 {
					tok = 0
				}
				row := tokVals[t*total : (t+1)*total]
				if !embedRowKernel(embd, tok, total, qt, row, 1) {
					clear(row)
				}
			}
		})
	}

	const invSqrt2 = 0.7071067811865475
	tokScale := float32(math.Sqrt(float64(dimN)))
	parallelMACs(batch*dimM, dimN*4, func(lo, hi int) {
		for item := lo; item < hi; item++ {
			t, l := item/dimM, item%dimM
			p := pv[t*total+l*dimN : t*total+(l+1)*dimN]
			var sumSq float32
			for _, v := range p {
				sumSq += v * v
			}
			inv := float32(1 / math.Sqrt(float64(sumSq/float32(dimN)+1e-6)))
			o := out[(l*batch+t)*dimN : (l*batch+t+1)*dimN]
			for e := 0; e < dimN; e++ {
				g := float32(1)
				if gamma != nil && e < len(gamma) {
					g = gamma[e]
				}
				var tv float32
				if tokVals != nil {
					tv = tokVals[t*total+l*dimN+e]
				}
				o[e] = (p[e]*inv*g + tv*tokScale) * invSqrt2
			}
		}
	})
	return nil
}
