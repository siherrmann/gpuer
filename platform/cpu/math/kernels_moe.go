package math

import (
	binenc "encoding/binary"
	"fmt"
	stdmath "math"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Mixture-of-experts kernels, the CPU mirror of rocm/shaders/moe.hip. See that file for the layout
// contract: expert weights are reached through a table of 64-bit addresses (one per expert; each
// points at gate|up|down matrices, gate and up of matBytes each, or up|down without a gate), pair p = token*topK + slot, and the router
// emits the inverse mapping (per-expert pair lists + a compacted active-expert list).
//
//	moe_route[_wide]       logits, ids, wts, counts, pairs, active, nActive, usage       | nTok, nExperts, topK, flags, scale
//	moe_route_bias[_wide]  the same buffers, bias                                        | the same scalars
//	moe_gate_up_<format>   x, table, counts, pairs, active, nActive, out                 | nTok, inDim, outDim, topK, matBytes
//	moe_gate_up_situ_*     the same buffers                                              | the same scalars, beta, linBeta
//	moe_up_<format>        the same buffers (experts without a gate)                     | the same scalars, bound
//	moe_down_<format>      as moe_gate_up; the rows of x are indexed by pair
//	moe_combine            y, wts, shared, hidden, out                                   | nTok, H, topK, hasShared

const (
	moeFlagSigmoid = 1
	moeFlagRenorm  = 2
	moeMaxExperts  = 256 // of moe_route_kernel and moe_route_bias_kernel
	moeWideExperts = 512 // of their wide variants
)

// moeRouteKey is the value a router candidate is ranked by: NaN and -inf rank as the lowest finite float, below every
// finite logit, as in moe_route_kernel, so a row of them still selects topK distinct experts (lowest index first).
func moeRouteKey(v float32) float32 {
	if !(v >= -stdmath.MaxFloat32) {
		return -stdmath.MaxFloat32
	}
	return v
}

// moeRoute is the host algorithm of moe_route_kernel: scores (sigmoid, or softmax over experts), top-K
// of distinct experts with the lowest expert index winning ties and NaN or -inf ranking lowest (moeRouteKey),
// optional renormalisation, then the per-expert inverse lists, which have room for room experts. With a bias (nil: none)
// the top-K is chosen by sigmoid(logit) + bias[e] while the weights stay sigmoid(logit) (Inkling 2). Pair order inside an
// expert's list is token order (the GPU kernel's is unspecified).
func moeRoute(logits []float32, ids []int32, wts []float32, counts, pairs, active []int32, nActive []int32, usage []uint32, bias []float32,
	room, nTok, nExperts, topK int, flags uint32, scale float32) error {
	if bias != nil && (flags&moeFlagSigmoid == 0 || len(bias) < nExperts) {
		return fmt.Errorf("moe_route_bias: the selection bias needs sigmoid scores and %d entries", nExperts)
	}
	if nExperts > room || topK > 16 || topK > nExperts {
		return fmt.Errorf("moe_route: unsupported geometry experts=%d topK=%d", nExperts, topK)
	}
	for e := 0; e < room; e++ {
		counts[e] = 0
	}
	sc := make([]float32, nExperts)
	taken := make([]bool, nExperts)
	for t := 0; t < nTok; t++ {
		row := logits[t*nExperts : (t+1)*nExperts]
		// Selection runs on the raw logits (sigmoid/softmax are monotonic; fp32 sigmoid saturates to 1.0 above ~17),
		// or on sigmoid + bias when a selection bias is bound.
		copy(sc, row)
		if bias != nil {
			for e, v := range row {
				sc[e] = float32(1/(1+stdmath.Exp(-float64(v)))) + bias[e]
			}
		}
		for e, v := range sc {
			sc[e] = moeRouteKey(v)
		}
		mx := float32(stdmath.Inf(-1))
		var sum float64
		if flags&moeFlagSigmoid == 0 {
			for _, v := range sc {
				if v > mx {
					mx = v
				}
			}
			for _, v := range sc {
				sum += stdmath.Exp(float64(v - mx))
			}
		}
		var selV [16]float32
		var selE [16]int
		var total float32
		for e := range taken {
			taken[e] = false
		}
		for k := 0; k < topK; k++ {
			bi := -1
			for e := 0; e < nExperts; e++ {
				if !taken[e] && (bi < 0 || sc[e] > sc[bi]) {
					bi = e
				}
			}
			taken[bi] = true
			switch {
			case flags&moeFlagSigmoid == 0:
				selV[k] = float32(stdmath.Exp(float64(sc[bi]-mx)) / sum)
			case bias != nil:
				selV[k] = float32(1 / (1 + stdmath.Exp(-float64(row[bi]))))
			default:
				selV[k] = float32(1 / (1 + stdmath.Exp(-float64(sc[bi]))))
			}
			selE[k] = bi
			total += selV[k]
		}
		norm := float32(1)
		if flags&moeFlagRenorm != 0 {
			norm = 1 / total
		}
		for k := 0; k < topK; k++ {
			e := selE[k]
			pair := t*topK + k
			pos := int(counts[e])
			counts[e]++
			pairs[e*nTok+pos] = intconv.To[int32](pair)
			ids[pair] = intconv.To[int32](e)
			wts[pair] = selV[k] * norm * scale
			if usage != nil {
				usage[e]++
			}
		}
	}
	n := 0
	for e := 0; e < room; e++ {
		if counts[e] > 0 {
			active[n] = int32(e)
			n++
		}
	}
	nActive[0] = int32(n)
	return nil
}

// moeFP8BRow decodes k FP8 (E4M3) values stored behind one fp32 scale per 128 of them (block: fp32 scale | 128 codes).
func moeFP8BRow(row []byte, out []float32, k int) {
	for b := 0; b < k/128; b++ {
		blk := row[b*132:][:132]
		scale := stdmath.Float32frombits(binenc.LittleEndian.Uint32(blk))
		for i, v := range blk[4:] {
			out[b*128+i] = scale * moeE4M3(v)
		}
	}
}

// moeE4M3 is the value of an FP8 code of the E4M3 format (sign, 4 exponent bits of bias 7, 3 mantissa bits, no
// infinities; the code of NaN decodes as 480).
func moeE4M3(v byte) float32 {
	exp, frac := int(v>>3&15), float64(v&7)
	if exp == 0 {
		exp = 1
	} else {
		frac += 8
	}
	x := float32(stdmath.Ldexp(frac, exp-10))
	if v&0x80 != 0 {
		return -x
	}
	return x
}

// moeMXFP4Values are the 16 codes of an MXFP4 value (sign, 2 exponent bits, 1 mantissa bit) times 2.
var moeMXFP4Values = [16]float32{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}

// moeMXFP4Row decodes k MXFP4 values stored behind one exponent byte per 32 of them (block: exponent | 16 bytes, whose low
// nibbles are the values 0..15 and whose high ones 16..31).
func moeMXFP4Row(row []byte, out []float32, k int) {
	for b := 0; b < k/32; b++ {
		blk, o := row[b*17:][:17], out[b*32:][:32]
		d := float32(stdmath.Ldexp(1, int(blk[0])-128))
		for i, v := range blk[1:] {
			o[i], o[i+16] = moeMXFP4Values[v&15]*d, moeMXFP4Values[v>>4]*d
		}
	}
}

// moeDequantRow decodes one row of k values of a plain expert unit in format qt (backend.MoEFormats).
func moeDequantRow(qt backend.QuantType, row []byte, out []float32, k int) {
	switch qt {
	case backend.QUANT_P_5_1:
		dequantP5_1(row, out, k)
	case backend.QUANT_FP_8_B:
		moeFP8BRow(row, out, k)
	case backend.QUANT_MX_FP_4:
		moeMXFP4Row(row, out, k)
	default:
		dequantRow(qt, row, out, k)
	}
}

// moeSwiGLU is the activation of gated experts: up * gate * sigmoid(gate).
func moeSwiGLU(g, u float32) float32 {
	return u * (g / (1 + float32(stdmath.Exp(float64(-g)))))
}

// moeSiTU is the SiTU activation of the Inkling 2 experts: beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb) (lb <= 0: u).
func moeSiTU(g, u, beta, lb float32) float32 {
	gd, ud := float64(g), float64(u)
	act := float64(beta) * stdmath.Tanh(gd/float64(beta)) / (1 + stdmath.Exp(-gd))
	if lb > 0 {
		ud = float64(lb) * stdmath.Tanh(ud/float64(lb))
	}
	return float32(act * ud)
}

// moeSquareReLU is the activation of experts without a gate: max(0, bound*tanh(up/bound))^2.
func moeSquareReLU(u, bound float32) float32 {
	p := max(bound*float32(stdmath.Tanh(float64(u/bound))), 0)
	return p * p
}

// moeExpertGEMV runs one projection of every active expert, whose weights are in format qt. act takes the products of the
// row of the gate matrix and of the up matrix (MOE_UP: of the up matrix and 0); MOE_DOWN does not call it.
func moeExpertGEMV(projection backend.MoEProjection, qt backend.QuantType, x []float32, table []byte, counts, pairs, active []int32, nActive int,
	out []float32, nTok, inDim, outDim, topK, matBytes int, act func(g, u float32) float32) error {
	elems, blockBytes, ok := backend.MoEBlock(qt)
	if !ok || inDim%elems != 0 {
		return fmt.Errorf("moe expert: a row of %d values is no whole number of blocks of format %d", inDim, qt)
	}
	rowBytes := inDim / elems * blockBytes
	gated := projection == backend.MOE_GATE_UP || projection == backend.MOE_GATE_UP_SITU
	first := 0 // offset of the first matrix in the unit
	if projection == backend.MOE_DOWN {
		first = 2 * matBytes
	}
	parallelFor(nActive*outDim, 16, func(lo, hi int) {
		wg := make([]float32, inDim)
		wu := make([]float32, inDim)
		for idx := lo; idx < hi; idx++ {
			e, row := int(active[idx/outDim]), idx%outDim
			n := int(counts[e])
			if n == 0 {
				continue
			}
			unit := *(*unsafe.Pointer)(unsafe.Pointer(&table[e*8]))                                             // #nosec G103 -- the table holds the addresses of the expert blocks, which stay pinned while a kernel runs
			moeDequantRow(qt, unsafe.Slice((*byte)(unsafe.Add(unit, first+row*rowBytes)), rowBytes), wg, inDim) // #nosec G103 -- the row lies inside the expert block whose layout the header states
			if gated {
				moeDequantRow(qt, unsafe.Slice((*byte)(unsafe.Add(unit, matBytes+row*rowBytes)), rowBytes), wu, inDim) // #nosec G103 -- the row lies inside the expert block whose layout the header states
			}
			for i := 0; i < n; i++ {
				pair := int(pairs[e*nTok+i])
				src := pair // down reads the activation row of the pair, the others the hidden row of its token
				if projection != backend.MOE_DOWN {
					src = pair / topK
				}
				xr := x[src*inDim : (src+1)*inDim]
				a := dotF32(wg, xr)
				if gated {
					a = act(a, dotF32(wu, xr))
				} else if projection == backend.MOE_UP {
					a = act(a, 0)
				}
				out[pair*outDim+row] = a
			}
		}
	})
	return nil
}

// moeRouteKernel is the router kernel for layers of up to room experts, with the selection bias as argument 8 if biased.
func moeRouteKernel(room int, biased bool) func(a *kargs) error {
	return func(a *kargs) error {
		logits, ids, wts := a.f32(0), a.i32(1), a.f32(2)
		counts, pairs, active, nActive := a.i32(3), a.i32(4), a.i32(5), a.i32(6)
		var usage []uint32
		if a.has(7) {
			usage = a.u32(7)
		}
		var bias []float32
		at := 8 // first scalar
		if biased {
			bias, at = a.f32(8), 9
		}
		nTok, nExperts, topK := a.n(at), a.n(at+1), a.n(at+2)
		flags, scale := a.un(at+3), a.fl(at+4)
		if a.err != nil {
			return a.err
		}
		if biased && bias == nil {
			return fmt.Errorf("moe_route_bias: no bias bound")
		}
		return moeRoute(logits, ids, wts, counts, pairs, active, nActive, usage, bias, room, nTok, nExperts, topK, flags, scale)
	}
}

// moeExpertKernel is the kernel of a projection of plain expert units in format qt.
func moeExpertKernel(projection backend.MoEProjection, qt backend.QuantType) func(a *kargs) error {
	return func(a *kargs) error {
		x, table, counts, pairs, active, nActive, out := a.f32(0), a.bytes(1), a.i32(2), a.i32(3), a.i32(4), a.i32(5), a.f32(6)
		nTok, inDim, outDim, topK, matBytes := a.n(7), a.n(8), a.n(9), a.n(10), a.n(11)
		act := moeSwiGLU
		switch projection {
		case backend.MOE_GATE_UP_SITU:
			beta, lb := a.fl(12), a.fl(13)
			if a.err == nil && !(beta > 0) {
				return fmt.Errorf("moe expert: SiTU with beta %g", beta)
			}
			act = func(g, u float32) float32 { return moeSiTU(g, u, beta, lb) }
		case backend.MOE_UP:
			bound := a.fl(12)
			if a.err == nil && !(bound > 0) {
				return fmt.Errorf("moe expert: squared ReLU with bound %g", bound)
			}
			act = func(u, _ float32) float32 { return moeSquareReLU(u, bound) }
		}
		if a.err != nil {
			return a.err
		}
		return moeExpertGEMV(projection, qt, x, table, counts, pairs, active, int(nActive[0]), out, nTok, inDim, outDim, topK, matBytes, act)
	}
}

func init() {
	regKernel(backend.KERNEL_MOE_ROUTE, moeRouteKernel(moeMaxExperts, false))
	regKernel(backend.KERNEL_MOE_ROUTE_BIAS, moeRouteKernel(moeMaxExperts, true))
	regKernel(backend.KERNEL_MOE_ROUTE_WIDE, moeRouteKernel(moeWideExperts, false))
	regKernel(backend.KERNEL_MOE_ROUTE_BIAS_WIDE, moeRouteKernel(moeWideExperts, true))
	for _, projection := range []backend.MoEProjection{backend.MOE_GATE_UP, backend.MOE_GATE_UP_SITU, backend.MOE_UP, backend.MOE_DOWN} {
		for _, qt := range backend.MoEFormats {
			regKernel(backend.MoEExpertKernel(projection, false, qt), moeExpertKernel(projection, qt))
		}
	}
	regKernel(backend.KERNEL_MOE_COMBINE, func(a *kargs) error {
		y, wts, shared, hidden, out := a.f32(0), a.f32(1), a.f32(2), a.f32(3), a.f32(4)
		nTok, h, topK := a.n(5), a.n(6), a.n(7)
		hasShared := a.un(8) != 0
		if a.err != nil {
			return a.err
		}
		parallelFor(nTok, 1, func(lo, hi int) {
			for t := lo; t < hi; t++ {
				for c := 0; c < h; c++ {
					acc := hidden[t*h+c]
					if hasShared {
						acc += shared[t*h+c]
					}
					for k := 0; k < topK; k++ {
						acc += wts[t*topK+k] * y[(t*topK+k)*h+c]
					}
					out[t*h+c] = acc
				}
			}
		})
		return nil
	})
}

func init() {
	// moe_router_logits_kernel: x [nTok, K], w [nExperts, K] -> out [nTok, nExperts], exact fp32.
	regKernel(backend.KERNEL_MOE_ROUTER_LOGITS, func(a *kargs) error {
		x, w, out := a.f32(0), a.f32(1), a.f32(2)
		nTok, k, nExperts := a.n(3), a.n(4), a.n(5)
		if a.err != nil {
			return a.err
		}
		if len(x) < nTok*k || len(w) < nExperts*k || len(out) < nTok*nExperts {
			return fmt.Errorf("moe_router_logits_kernel: buffers too small for tokens=%d K=%d experts=%d", nTok, k, nExperts)
		}
		parallelFor(nTok*nExperts, 64, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				t, e := i/nExperts, i%nExperts
				xr, wr := x[t*k:(t+1)*k], w[e*k:(e+1)*k]
				out[i] = dotF32(wr, xr)
			}
		})
		return nil
	})
}
