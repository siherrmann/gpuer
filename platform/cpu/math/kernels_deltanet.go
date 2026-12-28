package math

import (
	"fmt"
	stdmath "math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// Gated DeltaNet (Qwen3.5 "qwen35" hybrid) kernels, ported from
// platform/metal/math/shaders/deltanet.metal (with the ROCm twin's ragged
// prefill-tile handling, platform/rocm/shaders/deltanet.hip).
//
// Argument order follows the Metal [[buffer(N)]] order: buffers, then scalars,
// then trailing buffers (core/engine/compile/compileRecurrent.go, compileNorm.go).

// The per-row seqPos trailing buffer is always bound by core/engine/compile; an
// eager caller that never pads passes a null one, which the kernels read as "every
// row is real", exactly like the GPU kernels.

func init() {
	regKernel(backend.KERNEL_DEINTERLEAVE_HALVES, kDeinterleaveHalves)
	regKernel(backend.KERNEL_DEINTERLEAVE_QKV, kDeinterleaveQKV)
	regKernel(backend.KERNEL_CAUSAL_CONV1D_SILU, kCausalConv1DSiLU)
	regKernel(backend.KERNEL_CAUSAL_CONV1D_UPDATE_HISTORY, kCausalConv1DUpdateHistory)
	regKernel(backend.KERNEL_L2NORM_QK, kL2NormQK)
	regKernel(backend.KERNEL_GATED_DELTA_RULE, kGatedDeltaRule)
}

func needLen(name string, what string, have, want int) error {
	if have < want {
		return fmt.Errorf("%s: %s has %d elements, need %d", name, what, have, want)
	}
	return nil
}

// kDeinterleaveHalves is deinterleave_halves_kernel: splits each row of
// interleaved [2*hd] pairs into separate [hd] outA/outB rows.
func kDeinterleaveHalves(a *kargs) error {
	in, outA, outB := a.f32(0), a.f32(1), a.f32(2)
	seqLen, nh, hd := a.n(3), a.n(4), a.n(5)
	if a.err != nil {
		return a.err
	}
	rows := seqLen * nh
	if err := needLen("deinterleave_halves", "in", len(in), rows*2*hd); err != nil {
		return err
	}
	if err := needLen("deinterleave_halves", "outA", len(outA), rows*hd); err != nil {
		return err
	}
	if err := needLen("deinterleave_halves", "outB", len(outB), rows*hd); err != nil {
		return err
	}
	grain := max(1, GRAIN_STREAM/max(hd, 1))
	parallelFor(rows, grain, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			src := in[r*2*hd : (r+1)*2*hd]
			copy(outA[r*hd:(r+1)*hd], src[:hd])
			copy(outB[r*hd:(r+1)*hd], src[hd:])
		}
	})
	return nil
}

// kDeinterleaveQKV is deinterleave_qkv_kernel: splits each row's packed
// [key|key|value] slice into separate contiguous Q, K, V blocks of out.
func kDeinterleaveQKV(a *kargs) error {
	in, out := a.f32(0), a.f32(1)
	rows, keyDim, valueDim := a.n(2), a.n(3), a.n(4)
	if a.err != nil {
		return a.err
	}
	convDim := 2*keyDim + valueDim
	if err := needLen("deinterleave_qkv", "in", len(in), rows*convDim); err != nil {
		return err
	}
	if err := needLen("deinterleave_qkv", "out", len(out), rows*convDim); err != nil {
		return err
	}
	kBase := rows * keyDim
	vBase := kBase + rows*keyDim
	grain := max(1, GRAIN_STREAM/max(convDim, 1))
	parallelFor(rows, grain, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			src := in[r*convDim : (r+1)*convDim]
			copy(out[r*keyDim:(r+1)*keyDim], src[:keyDim])
			copy(out[kBase+r*keyDim:kBase+(r+1)*keyDim], src[keyDim:2*keyDim])
			copy(out[vBase+r*valueDim:vBase+(r+1)*valueDim], src[2*keyDim:])
		}
	})
	return nil
}

// kCausalConv1DSiLU is causal_conv1d_silu_kernel: applies a per-channel
// causal 1D convolution (taps drawn from the current tile or the carried
// history) followed by SiLU, skipping padded rows.
func kCausalConv1DSiLU(a *kargs) error {
	in, w, hist, out, seqPos := a.f32(0), a.f32(1), a.f32(2), a.f32(3), a.i32(4)
	numRows, convDim, ks, rps := a.n(5), a.n(6), a.n(7), a.n(8)
	if a.err != nil {
		return a.err
	}
	if rps <= 0 {
		rps = 1
	}
	if ks < 1 || ks > 16 {
		return fmt.Errorf("causal_conv1d_silu: unsupported kernelSize %d", ks)
	}
	batchB := (numRows + rps - 1) / rps
	if err := needLen("causal_conv1d_silu", "mixedIn", len(in), numRows*convDim); err != nil {
		return err
	}
	if err := needLen("causal_conv1d_silu", "mixedOut", len(out), numRows*convDim); err != nil {
		return err
	}
	if err := needLen("causal_conv1d_silu", "convWeight", len(w), convDim*ks); err != nil {
		return err
	}
	if err := needLen("causal_conv1d_silu", "history", len(hist), batchB*convDim*(ks-1)); err != nil {
		return err
	}
	if err := needLen("causal_conv1d_silu", "seqPos", len(seqPos), numRows); err != nil {
		return err
	}
	hs := ks - 1

	type tap struct {
		mode int
		row  int
		j    int
	}
	parallelFor(numRows*convDim, GRAIN_TRANSC, func(lo, hi int) {
		var taps [16]tap // kernelSize <= 16, the bound every platform shares (a dilated kernel keeps its zero taps)
		for g := lo; g < hi; {
			r := g / convDim
			c0 := g % convDim
			c1 := min(convDim, c0+(hi-g))
			g += c1 - c0

			b := r / rps
			tileStart := b * rps
			p0 := int(seqPos[tileStart])
			p := int(seqPos[r])
			if p < 0 {
				// A padding row (see PadRowSkip): nothing to compute.
				clear(out[r*convDim+c0 : r*convDim+c1])
				continue
			}
			histB := hist[b*convDim*hs:]
			for kk := 0; kk < ks; kk++ {
				pTap := p - (ks - 1) + kk
				localOff := pTap - p0
				switch {
				case localOff >= 0 && localOff < rps:
					taps[kk] = tap{mode: 1, row: (tileStart + localOff) * convDim}
				case pTap >= 0:
					j := localOff + (ks - 1)
					if j >= 0 && j < hs {
						taps[kk] = tap{mode: 2, j: j}
					} else {
						taps[kk] = tap{}
					}
				default:
					taps[kk] = tap{}
				}
			}
			orow := out[r*convDim : (r+1)*convDim]
			for c := c0; c < c1; c++ {
				wc := w[c*ks : (c+1)*ks]
				var sum float32
				for kk := 0; kk < ks; kk++ {
					var x float32
					switch taps[kk].mode {
					case 1:
						x = in[taps[kk].row+c]
					case 2:
						x = histB[c*hs+taps[kk].j]
					}
					sum += x * wc[kk]
				}
				orow[c] = sum / (1 + fastExp(-sum))
			}
		}
	})
	return nil
}

// kCausalConv1DUpdateHistory is causal_conv1d_update_history_kernel: carries
// forward each channel's last (kernelSize-1) input values as history for the
// next tile, counting only real (non-padding, non-duplicate) rows.
func kCausalConv1DUpdateHistory(a *kargs) error {
	const convUpdateSeqPosArg = 6
	in, hist := a.f32(0), a.f32(1)
	convDim, ks, rps, batchB := a.n(2), a.n(3), a.n(4), a.n(5)
	var seqPos []int32
	if a.has(convUpdateSeqPosArg) {
		seqPos = a.i32(convUpdateSeqPosArg)
	}
	if a.err != nil {
		return a.err
	}
	return causalConvUpdateHistory(in, hist, seqPos, convDim, ks, rps, batchB)
}

// causalConvUpdateHistory is the body of the conv history update: each channel keeps the last kernelSize-1 real inputs
// of the tile (seqPos nil: every row is real).
func causalConvUpdateHistory(in, hist []float32, seqPos []int32, convDim, ks, rps, batchB int) error {
	if ks <= 1 || ks > 16 {
		return nil
	}
	if rps <= 0 {
		rps = 1
	}
	hs := ks - 1
	if err := needLen("causal_conv1d_update_history", "mixedIn", len(in), batchB*rps*convDim); err != nil {
		return err
	}
	if err := needLen("causal_conv1d_update_history", "history", len(hist), batchB*convDim*hs); err != nil {
		return err
	}
	if seqPos != nil {
		if err := needLen("causal_conv1d_update_history", "seqPos", len(seqPos), batchB*rps); err != nil {
			return err
		}
	}
	parallelFor(batchB*convDim, GRAIN_TRANSC, func(lo, hi int) {
		var nh [15]float32 // kernelSize-1 <= 15, the bound every platform shares
		for g := lo; g < hi; g++ {
			b := g / convDim
			c := g % convDim
			tileStart := b * rps
			h := hist[b*convDim*hs+c*hs : b*convDim*hs+(c+1)*hs]
			eff := rps
			if seqPos != nil {
				// Rows with a negative position are padding (see PadRowSkip): only the
				// leading real rows count. A tile that is all padding leaves the history
				// as it was.
				eff = 0
				for eff < rps && seqPos[tileStart+eff] >= 0 {
					eff++
				}
				if eff == 0 {
					continue
				}
				for eff > 1 && seqPos[tileStart+eff-1] == seqPos[tileStart+eff-2] {
					eff--
				}
			}
			for j := 0; j < hs; j++ {
				lt := eff - hs + j
				if lt >= 0 {
					nh[j] = in[(tileStart+lt)*convDim+c]
				} else if oldJ := lt + hs; oldJ >= 0 && oldJ < hs {
					nh[j] = h[oldJ]
				} else {
					nh[j] = 0
				}
			}
			copy(h, nh[:hs])
		}
	})
	return nil
}

// kL2NormQK is l2norm_qk_kernel: L2-normalizes each [hd]-wide Q/K row in
// place.
func kL2NormQK(a *kargs) error {
	qk := a.f32(0)
	seqLen, nh, hd := a.n(1), a.n(2), a.n(3)
	eps := a.fl(4)
	if a.err != nil {
		return a.err
	}
	rows := seqLen * nh
	if err := needLen("l2norm_qk", "qk", len(qk), rows*hd); err != nil {
		return err
	}
	grain := max(1, GRAIN_STREAM/max(hd, 1))
	parallelFor(rows, grain, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			v := qk[r*hd : (r+1)*hd]
			ss := dotF32(v, v)
			inv := float32(1 / stdmath.Sqrt(float64(ss)+float64(eps)))
			for i := range v {
				v[i] *= inv
			}
		}
	})
	return nil
}

// decayAxpy sets y = y*decay + alpha*x elementwise, 4-wide unrolled.
func decayAxpy(decay, alpha float32, x, y []float32) {
	n := len(y)
	x = x[:n]
	i := 0
	for ; i+4 <= n; i += 4 {
		y[i] = y[i]*decay + alpha*x[i]
		y[i+1] = y[i+1]*decay + alpha*x[i+1]
		y[i+2] = y[i+2]*decay + alpha*x[i+2]
		y[i+3] = y[i+3]*decay + alpha*x[i+3]
	}
	for ; i < n; i++ {
		y[i] = y[i]*decay + alpha*x[i]
	}
}

// kGatedDeltaRule is gated_delta_rule_kernel: runs the gated delta-rule
// recurrence sequentially over each batch's rps rows, updating the per-head
// [d x d] state and writing the gated, RMS-normalized output row, skipping
// padding rows and reusing the previous row's output for duplicated
// positions. The output gate is silu(z) or sigmoid(z) by the backend.DeltaNetGate at argument 15.
func kGatedDeltaRule(a *kargs) error {
	const gatedDeltaSeqPosArg = 18
	state, q, k, v := a.f32(0), a.f32(1), a.f32(2), a.f32(3)
	betaRaw, alphaRaw, z, normW, out := a.f32(4), a.f32(5), a.f32(6), a.f32(7), a.f32(8)
	rps, nV, nK, d := a.n(9), a.n(10), a.n(11), a.n(12)
	eps := a.fl(13)
	batchB := a.n(14)
	sigmoidGate := intconv.To[backend.DeltaNetGate](a.n(15)) == backend.DELTANET_GATE_SIGMOID
	dtBias, ssmA := a.f32(16), a.f32(17)
	var seqPos []int32
	if a.has(gatedDeltaSeqPosArg) {
		seqPos = a.i32(gatedDeltaSeqPosArg)
	}
	if a.err != nil {
		return a.err
	}
	if batchB <= 0 {
		batchB = 1
	}
	if rps <= 0 {
		rps = 1
	}
	if nK <= 0 || nV <= 0 || d <= 0 {
		return fmt.Errorf("gated_delta_rule: bad dims numVHeads=%d numKHeads=%d headDim=%d", nV, nK, d)
	}
	rows := batchB * rps
	const nm = "gated_delta_rule"
	for _, c := range []struct {
		what       string
		have, want int
	}{
		{"state", len(state), batchB * nV * d * d},
		{"q", len(q), rows * nK * d},
		{"k", len(k), rows * nK * d},
		{"v", len(v), rows * nV * d},
		{"betaRaw", len(betaRaw), rows * nV},
		{"alphaRaw", len(alphaRaw), rows * nV},
		{"z", len(z), rows * nV * d},
		{"normWeight", len(normW), d},
		{"out", len(out), rows * nV * d},
		{"dtBias", len(dtBias), nV},
		{"ssmA", len(ssmA), nV},
	} {
		if err := needLen(nm, c.what, c.have, c.want); err != nil {
			return err
		}
	}
	if seqPos != nil {
		if err := needLen(nm, "seqPos", len(seqPos), rows); err != nil {
			return err
		}
	}

	items := batchB * nV
	parallelMACs(items, rps*d*d*3, func(lo, hi int) {
		scratch := make([]float32, 3*d)
		kvm, aa, delta := scratch[:d], scratch[d:2*d], scratch[2*d:]
		for it := lo; it < hi; it++ {
			b, vh := it/nV, it%nV
			kh := vh % nK
			S := state[it*d*d : (it+1)*d*d]
			for t := 0; t < rps; t++ {
				row := b*rps + t
				oRow := out[(row*nV+vh)*d : (row*nV+vh+1)*d]
				if seqPos != nil && seqPos[row] < 0 {
					// A padding row (see PadRowSkip): no output, and the state stays put.
					clear(oRow)
					continue
				}
				if seqPos != nil && t > 0 && seqPos[row] == seqPos[row-1] {
					copy(oRow, out[((row-1)*nV+vh)*d:((row-1)*nV+vh+1)*d])
					continue
				}
				qr := q[(row*nK+kh)*d : (row*nK+kh+1)*d]
				kr := k[(row*nK+kh)*d : (row*nK+kh+1)*d]
				vr := v[(row*nV+vh)*d : (row*nV+vh+1)*d]

				beta := float32(1 / (1 + stdmath.Exp(-float64(betaRaw[row*nV+vh]))))
				av := float64(alphaRaw[row*nV+vh]) + float64(dtBias[vh])
				sp := av
				if av <= 20 {
					sp = stdmath.Log(1 + stdmath.Exp(av))
				}
				decay := float32(stdmath.Exp(sp * float64(ssmA[vh])))

				kq := dotF32(kr, qr)

				for c := range kvm {
					kvm[c], aa[c] = 0, 0
				}
				for i := 0; i < d; i++ {
					Si := S[i*d : (i+1)*d]
					axpyF32(kr[i], Si, kvm)
					axpyF32(qr[i], Si, aa)
				}
				var ss64 float64
				for c := 0; c < d; c++ {
					dl := beta * (vr[c] - decay*kvm[c])
					delta[c] = dl
					o := decay*aa[c] + dl*kq
					aa[c] = o
					ss64 += float64(o) * float64(o)
				}
				ss := float32(ss64)

				for i := 0; i < d; i++ {
					decayAxpy(decay, kr[i], delta, S[i*d:(i+1)*d])
				}

				invRMS := float32(1 / stdmath.Sqrt(float64(ss)/float64(d)+float64(eps)))
				zr := z[(row*nV+vh)*d : (row*nV+vh+1)*d]
				for c := 0; c < d; c++ {
					g := zr[c]
					act := g / (1 + fastExp(-g))
					if sigmoidGate {
						act = 1 / (1 + fastExp(-g))
					}
					oRow[c] = aa[c] * invRMS * normW[c] * act
				}
			}
		}
	})
	return nil
}
