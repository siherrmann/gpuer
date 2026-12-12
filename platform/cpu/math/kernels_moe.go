package math

import (
	"fmt"
	stdmath "math"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
)

// Mixture-of-experts kernels, the CPU mirror of rocm/shaders/moe.hip. See that file for the layout
// contract: expert weights are reached through a table of 64-bit addresses (one per expert; each
// points at gate|up|down matrices of matBytes each), pair p = token*topK + slot, and the router
// emits the inverse mapping (per-expert pair lists + a compacted active-expert list).
//
//	moe_route          logits, ids, wts, counts, pairs, active, nActive, usage | nTok, nExperts, topK, flags, scale
//	moe_gate_up_q4_1   x, table, counts, pairs, active, nActive, out          | nTok, inDim, outDim, topK, matBytes
//	moe_down_q4_1      (same signature; x rows are indexed by pair)
//	moe_combine        y, wts, shared, hidden, out                            | nTok, H, topK, hasShared

const (
	moeFlagSigmoid = 1
	moeFlagRenorm  = 2
	moeMaxExperts  = 256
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
// optional renormalisation, then the per-expert inverse lists. Pair order inside an expert's list is token order (the GPU kernel's is unspecified).
func moeRoute(logits []float32, ids []int32, wts []float32, counts, pairs, active []int32, nActive []int32, usage []uint32,
	nTok, nExperts, topK int, flags uint32, scale float32) error {
	return moeRouteBias(logits, ids, wts, counts, pairs, active, nActive, usage, nil, nTok, nExperts, topK, flags, scale)
}

// moeRouteBias is moeRoute with an optional selection bias (Inkling 2): when bias is non-nil the top-K is chosen by
// sigmoid(logit) + bias[e] while the weights stay sigmoid(logit).
func moeRouteBias(logits []float32, ids []int32, wts []float32, counts, pairs, active []int32, nActive []int32, usage []uint32, bias []float32,
	nTok, nExperts, topK int, flags uint32, scale float32) error {
	if bias != nil && (flags&moeFlagSigmoid == 0 || len(bias) < nExperts) {
		return fmt.Errorf("moe_route_bias: the selection bias needs sigmoid scores and %d entries", nExperts)
	}
	if nExperts > moeMaxExperts || topK > 16 || topK > nExperts {
		return fmt.Errorf("moe_route: unsupported geometry experts=%d topK=%d", nExperts, topK)
	}
	for e := 0; e < moeMaxExperts; e++ {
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
			pairs[e*nTok+pos] = int32(pair)
			ids[pair] = int32(e)
			wts[pair] = selV[k] * norm * scale
			if usage != nil {
				usage[e]++
			}
		}
	}
	n := 0
	for e := 0; e < moeMaxExperts; e++ {
		if counts[e] > 0 {
			active[n] = int32(e)
			n++
		}
	}
	nActive[0] = int32(n)
	return nil
}

// moeExpertGEMV runs the gate/up (gateUp) or down expert products for every active expert.
func moeExpertGEMV(x []float32, table []byte, counts, pairs, active []int32, nActive int, out []float32,
	nTok, inDim, outDim, topK, matBytes int, gateUp bool) {
	moeExpertGEMVAct(x, table, counts, pairs, active, nActive, out, nTok, inDim, outDim, topK, matBytes, gateUp, nil)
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

// moeExpertGEMVAct is moeExpertGEMV with the gate/up activation act(gate, up) (nil: SwiGLU).
func moeExpertGEMVAct(x []float32, table []byte, counts, pairs, active []int32, nActive int, out []float32,
	nTok, inDim, outDim, topK, matBytes int, gateUp bool, act func(g, u float32) float32) {
	rowsPerExpert := outDim
	total := nActive * rowsPerExpert
	rowBytes := inDim / 32 * 20
	parallelFor(total, 16, func(lo, hi int) {
		wg := make([]float32, inDim)
		wu := make([]float32, inDim)
		for idx := lo; idx < hi; idx++ {
			ae, row := idx/rowsPerExpert, idx%rowsPerExpert
			e := int(active[ae])
			n := int(counts[e])
			if n == 0 {
				continue
			}
			p := *(*unsafe.Pointer)(unsafe.Pointer(&table[e*8]))
			unit := unsafe.Slice((*byte)(p), 3*matBytes)
			if gateUp {
				dequantQ4_1(unit[row*rowBytes:(row+1)*rowBytes], wg, inDim)
				dequantQ4_1(unit[matBytes+row*rowBytes:matBytes+(row+1)*rowBytes], wu, inDim)
			} else {
				dequantQ4_1(unit[2*matBytes+row*rowBytes:2*matBytes+(row+1)*rowBytes], wg, inDim)
			}
			for i := 0; i < n; i++ {
				pair := int(pairs[e*nTok+i])
				var xr []float32
				if gateUp {
					tok := pair / topK
					xr = x[tok*inDim : (tok+1)*inDim]
				} else {
					xr = x[pair*inDim : (pair+1)*inDim]
				}
				a := dotF32(wg[:inDim], xr)
				if gateUp {
					b := dotF32(wu[:inDim], xr)
					if act != nil {
						a = act(a, b)
					} else {
						a = b * (a / (1 + float32(stdmath.Exp(float64(-a)))))
					}
				}
				out[pair*outDim+row] = a
			}
		}
	})
}

func init() {
	regKernel(backend.KERNEL_MOE_ROUTE, func(a *kargs) error {
		logits, ids, wts := a.f32(0), a.i32(1), a.f32(2)
		counts, pairs, active, nActive := a.i32(3), a.i32(4), a.i32(5), a.i32(6)
		var usage []uint32
		if a.has(7) {
			usage = a.u32(7)
		}
		nTok, nExperts, topK := a.n(8), a.n(9), a.n(10)
		flags, scale := a.un(11), a.fl(12)
		if a.err != nil {
			return a.err
		}
		return moeRoute(logits, ids, wts, counts, pairs, active, nActive, usage, nTok, nExperts, topK, flags, scale)
	})
	expert := func(name string, gateUp bool) {
		regKernel(name, func(a *kargs) error {
			x, table, counts, pairs, active, nActive, out := a.f32(0), a.bytes(1), a.i32(2), a.i32(3), a.i32(4), a.i32(5), a.f32(6)
			nTok, inDim, outDim, topK, matBytes := a.n(7), a.n(8), a.n(9), a.n(10), a.n(11)
			if a.err != nil {
				return a.err
			}
			if inDim%32 != 0 {
				return fmt.Errorf("%s: inDim %d is not a whole number of q4_1 blocks", name, inDim)
			}
			moeExpertGEMV(x, table, counts, pairs, active, int(nActive[0]), out, nTok, inDim, outDim, topK, matBytes, gateUp)
			return nil
		})
	}
	expert(backend.KERNEL_MOE_GATE_UP_Q4_1, true)
	regKernel(backend.KERNEL_MOE_GATE_UP_SITU_Q4_1, func(a *kargs) error {
		x, table, counts, pairs, active, nActive, out := a.f32(0), a.bytes(1), a.i32(2), a.i32(3), a.i32(4), a.i32(5), a.f32(6)
		nTok, inDim, outDim, topK, matBytes := a.n(7), a.n(8), a.n(9), a.n(10), a.n(11)
		beta, lb := a.fl(12), a.fl(13)
		if a.err != nil {
			return a.err
		}
		if inDim%32 != 0 || beta <= 0 {
			return fmt.Errorf("moe_gate_up_situ_q4_1_kernel: inDim %d (q4_1 blocks) / beta %g unsupported", inDim, beta)
		}
		moeExpertGEMVAct(x, table, counts, pairs, active, int(nActive[0]), out, nTok, inDim, outDim, topK, matBytes, true,
			func(g, u float32) float32 { return moeSiTU(g, u, beta, lb) })
		return nil
	})
	regKernel(backend.KERNEL_MOE_ROUTE_BIAS, func(a *kargs) error {
		logits, ids, wts := a.f32(0), a.i32(1), a.f32(2)
		counts, pairs, active, nActive := a.i32(3), a.i32(4), a.i32(5), a.i32(6)
		var usage []uint32
		if a.has(7) {
			usage = a.u32(7)
		}
		bias := a.f32(8)
		nTok, nExperts, topK := a.n(9), a.n(10), a.n(11)
		flags, scale := a.un(12), a.fl(13)
		if a.err != nil {
			return a.err
		}
		if bias == nil {
			return fmt.Errorf("moe_route_bias_kernel: no bias bound")
		}
		return moeRouteBias(logits, ids, wts, counts, pairs, active, nActive, usage, bias, nTok, nExperts, topK, flags, scale)
	})
	expert(backend.KERNEL_MOE_DOWN_Q4_1, false)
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
	_ = backend.QUANT_Q_4_1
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
