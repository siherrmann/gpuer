package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// trConvCases are the conv shapes; grid > 0 launches that many threadgroups instead of one thread per output, so a thread
// takes several grid-stride steps (GridStride: 3 x 256 threads over 300 x 7 outputs, the channel carries over each step).
var trConvCases = []struct {
	name    string
	t, c, k int
	grid    uint32
}{{"Short", 7, 5, 4, 0}, {"KernelWiderThanSequence", 3, 4, 6, 0}, {"SingleStep", 1, 3, 4, 0}, {"KernelOne", 5, 3, 1, 0},
	{"GridStride", 300, 7, 4, 3}}

// trConvGrid is the launch of a conv kernel over n outputs: one thread per output, or tc.grid threadgroups when set.
func trConvGrid(n int, grid uint32) [3]uint32 {
	if grid > 0 {
		return [3]uint32{grid, 1, 1}
	}
	return trG1(n)
}

var trConvActs = []struct {
	name string
	act  int
}{{"NoActivation", -1}, {"Silu", 0}, {"Sigmoid", 4}}

// trConvPre is the depthwise causal pre-activation conv at (t, c).
func trConvPre(x, w []float32, t, c, cn, k int) float64 {
	var s float64
	for j := 0; j < k; j++ {
		if tt := t - (k - 1) + j; tt >= 0 {
			s += float64(w[c*k+j]) * float64(x[tt*cn+c])
		}
	}
	return s
}

func trConvAct(p float64, act int) float64 {
	if act < 0 {
		return p
	}
	return trAct(p, act)
}

func trConvDAct(p float64, act int) float64 {
	if act < 0 {
		return 1
	}
	return trActGrad(p, act)
}

func TestCausalConv1dTrainFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trConvCases {
		for _, ac := range trConvActs {
			t.Run(tc.name+"/"+ac.name, func(t *testing.T) {
				x, w := trSeq(171, tc.t*tc.c, -2, 2), trSeq(172, tc.c*tc.k, -1, 1)
				dX, dW, dY := trUp(t, h, x), trUp(t, h, w), trZeros(t, h, tc.t*tc.c*4)
				trRun(t, h, "causal_conv1d_fwd_kernel", trConvGrid(tc.t*tc.c, tc.grid), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dW, dY},
					int32(tc.t), int32(tc.c), int32(tc.k), int32(ac.act))
				want := make([]float64, tc.t*tc.c)
				for ti := 0; ti < tc.t; ti++ {
					for c := 0; c < tc.c; c++ {
						want[ti*tc.c+c] = trConvAct(trConvPre(x, w, ti, c, tc.c, tc.k), ac.act)
					}
				}
				trNear(t, h.DownloadFloats(t, dY, len(want)), want, 1e-5, 1e-5, "y")
			})
		}
	}
}

func TestCausalConv1dTrainBwdDxKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trConvCases {
		for _, ac := range trConvActs {
			t.Run(tc.name+"/"+ac.name, func(t *testing.T) {
				x, w, dy := trSeq(173, tc.t*tc.c, -2, 2), trSeq(174, tc.c*tc.k, -1, 1), trSeq(175, tc.t*tc.c, -1, 1)
				dX, dW, dDy, dDx := trUp(t, h, x), trUp(t, h, w), trUp(t, h, dy), trZeros(t, h, tc.t*tc.c*4)
				trRun(t, h, "causal_conv1d_bwd_dx_kernel", trConvGrid(tc.t*tc.c, tc.grid), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dW, dDy, dDx},
					int32(tc.t), int32(tc.c), int32(tc.k), int32(ac.act))
				want := make([]float64, tc.t*tc.c)
				for tp := 0; tp < tc.t; tp++ {
					for c := 0; c < tc.c; c++ {
						for j := 0; j < tc.k; j++ {
							ti := tp + (tc.k - 1) - j
							if ti >= tc.t {
								continue
							}
							d := float64(dy[ti*tc.c+c]) * trConvDAct(trConvPre(x, w, ti, c, tc.c, tc.k), ac.act)
							want[tp*tc.c+c] += float64(w[c*tc.k+j]) * d
						}
					}
				}
				trNear(t, h.DownloadFloats(t, dDx, len(want)), want, 1e-5, 1e-5, "dx")
			})
		}
	}
}

func TestCausalConv1dTrainBwdDwKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trConvCases {
		for _, ac := range trConvActs {
			t.Run(tc.name+"/"+ac.name, func(t *testing.T) {
				x, w, dy := trSeq(176, tc.t*tc.c, -2, 2), trSeq(177, tc.c*tc.k, -1, 1), trSeq(178, tc.t*tc.c, -1, 1)
				dw0 := trSeq(179, tc.c*tc.k, -1, 1)
				dX, dW, dDy, dDw := trUp(t, h, x), trUp(t, h, w), trUp(t, h, dy), trUp(t, h, dw0)
				trRun(t, h, "causal_conv1d_bwd_dw_kernel", trConvGrid(tc.c*tc.k, tc.grid), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dW, dDy, dDw},
					int32(tc.t), int32(tc.c), int32(tc.k), int32(ac.act))
				want := make([]float64, tc.c*tc.k)
				for c := 0; c < tc.c; c++ {
					for j := 0; j < tc.k; j++ {
						want[c*tc.k+j] = float64(dw0[c*tc.k+j])
						for ti := 0; ti < tc.t; ti++ {
							tt := ti - (tc.k - 1) + j
							if tt < 0 {
								continue
							}
							d := float64(dy[ti*tc.c+c]) * trConvDAct(trConvPre(x, w, ti, c, tc.c, tc.k), ac.act)
							want[c*tc.k+j] += d * float64(x[tt*tc.c+c])
						}
					}
				}
				trNear(t, h.DownloadFloats(t, dDw, len(want)), want, 1e-5, 1e-5, "dw")
			})
		}
	}
}

func TestDeltaReduceHeadsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name         string
		t, nv, nk, d int
	}{{"GroupedValueHeads", 4, 6, 2, 8}, {"EqualHeads", 3, 2, 2, 16}, {"SingleKeyHead", 3, 3, 1, 5}} {
		t.Run(tc.name, func(t *testing.T) {
			dqh, dkh := trSeq(181, tc.nv*tc.t*tc.d, -1, 1), trSeq(182, tc.nv*tc.t*tc.d, -1, 1)
			n := tc.t * tc.nk * tc.d
			dQh, dKh, dQ, dK := trUp(t, h, dqh), trUp(t, h, dkh), trZeros(t, h, n*4), trZeros(t, h, n*4)
			trRun(t, h, "delta_rule_reduce_heads_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dQh, dKh, dQ, dK},
				int32(tc.t), int32(tc.nv), int32(tc.nk), int32(tc.d))
			wantQ, wantK := make([]float64, n), make([]float64, n)
			for ti := 0; ti < tc.t; ti++ {
				for kh := 0; kh < tc.nk; kh++ {
					for c := 0; c < tc.d; c++ {
						for vh := kh; vh < tc.nv; vh += tc.nk {
							wantQ[(ti*tc.nk+kh)*tc.d+c] += float64(dqh[(vh*tc.t+ti)*tc.d+c])
							wantK[(ti*tc.nk+kh)*tc.d+c] += float64(dkh[(vh*tc.t+ti)*tc.d+c])
						}
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dQ, n), wantQ, 1e-6, 1e-6, "dq")
			trNear(t, h.DownloadFloats(t, dK, n), wantK, 1e-6, 1e-6, "dk")
		})
	}
}

func TestDeltaFwdD64Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trDeltaFwdCases(t, h, "delta_rule_fwd_d64_kernel", 64, 64)
}

func TestDeltaBwdD64Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trDeltaBwdCases(t, h, "delta_rule_bwd_d64_kernel", 64, 64)
}

func TestDeltaFwdD128Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trDeltaFwdCases(t, h, "delta_rule_fwd_d128_kernel", 128, 128)
}

func TestDeltaBwdD128Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trDeltaBwdCases(t, h, "delta_rule_bwd_d128_kernel", 128, 128)
}

func TestDeltaFwdW128Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trNeedWaveKernels(t, h)
	trDeltaFwdCases(t, h, "delta_rule_fwd_wave_d128_kernel", 128, 256)
}

func TestDeltaBwdW128Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trNeedWaveKernels(t, h)
	trDeltaBwdCases(t, h, "delta_rule_bwd_wave_d128_kernel", 128, 256)
}

type trDeltaCase struct {
	name             string
	nv, nk, t, every int
}

var trDeltaCases = []trDeltaCase{
	{"OneStep", 2, 1, 1, 4},
	{"SequenceNotMultipleOfEvery", 2, 1, 5, 2},
	{"GroupedValueHeads", 4, 2, 4, 3},
	{"EveryOne", 2, 2, 3, 1},
}

// trDeltaIn holds the inputs of one gated delta-rule case.
type trDeltaIn struct {
	q, k, v, br, ar, a, dt []float32
}

func trDeltaInputs(tc trDeltaCase, d int) trDeltaIn {
	return trDeltaIn{
		q:  trSeq(191, tc.t*tc.nk*d, -0.5, 0.5),
		k:  trSeq(192, tc.t*tc.nk*d, -0.5, 0.5),
		v:  trSeq(193, tc.t*tc.nv*d, -1, 1),
		br: trSeq(194, tc.t*tc.nv, -1, 1),
		ar: trSeq(195, tc.t*tc.nv, -1, 1),
		a:  trSeq(196, tc.nv, -2, -0.1),
		dt: trSeq(197, tc.nv, -1, 1),
	}
}

// trDeltaRef runs the gated delta rule in float64 and returns o, the chunk checkpoints and the per-step states (state before step t at index t, final state last) per value head.
func trDeltaRef(in trDeltaIn, tc trDeltaCase, d int) (o []float64, ckpt []float64, states [][][]float64) {
	nck := (tc.t + tc.every - 1) / tc.every
	o = make([]float64, tc.t*tc.nv*d)
	ckpt = make([]float64, tc.nv*nck*d*d)
	states = make([][][]float64, tc.nv)
	for vh := 0; vh < tc.nv; vh++ {
		kh := vh % tc.nk
		s := make([]float64, d*d)
		states[vh] = make([][]float64, tc.t+1)
		for ti := 0; ti < tc.t; ti++ {
			states[vh][ti] = append([]float64(nil), s...)
			if ti%tc.every == 0 {
				copy(ckpt[(vh*nck+ti/tc.every)*d*d:], s)
			}
			sp := trSoftplus(float64(in.ar[ti*tc.nv+vh]) + float64(in.dt[vh]))
			dec := math.Exp(sp * float64(in.a[vh]))
			beta := trSigmoid(float64(in.br[ti*tc.nv+vh]))
			kv := in.k[(ti*tc.nk+kh)*d:]
			qv := in.q[(ti*tc.nk+kh)*d:]
			for c := 0; c < d; c++ {
				var m float64
				for i := 0; i < d; i++ {
					m += s[i*d+c] * float64(kv[i])
				}
				m *= dec
				delta := beta * (float64(in.v[(ti*tc.nv+vh)*d+c]) - m)
				var oc float64
				for i := 0; i < d; i++ {
					s[i*d+c] = s[i*d+c]*dec + float64(kv[i])*delta
					oc += s[i*d+c] * float64(qv[i])
				}
				o[(ti*tc.nv+vh)*d+c] = oc
			}
		}
		states[vh][tc.t] = append([]float64(nil), s...)
	}
	return o, ckpt, states
}

func trSoftplus(x float64) float64 {
	if x > 20 {
		return x
	}
	return math.Log1p(math.Exp(x))
}

func trSigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

type trDeltaGrads struct {
	dqh, dkh, dv, dbr, dar, dA, dDt []float64
}

// trDeltaBwdRef is the reverse-mode gradient of trDeltaRef for the output gradient dO.
func trDeltaBwdRef(in trDeltaIn, dO []float32, tc trDeltaCase, d int, states [][][]float64) trDeltaGrads {
	g := trDeltaGrads{
		dqh: make([]float64, tc.nv*tc.t*d), dkh: make([]float64, tc.nv*tc.t*d), dv: make([]float64, tc.t*tc.nv*d),
		dbr: make([]float64, tc.t*tc.nv), dar: make([]float64, tc.t*tc.nv), dA: make([]float64, tc.nv), dDt: make([]float64, tc.nv),
	}
	for vh := 0; vh < tc.nv; vh++ {
		kh := vh % tc.nk
		dS := make([]float64, d*d)
		for ti := tc.t - 1; ti >= 0; ti-- {
			prev, cur := states[vh][ti], states[vh][ti+1]
			araw := float64(in.ar[ti*tc.nv+vh]) + float64(in.dt[vh])
			sp := trSoftplus(araw)
			av := float64(in.a[vh])
			dec := math.Exp(sp * av)
			beta := trSigmoid(float64(in.br[ti*tc.nv+vh]))
			kv := in.k[(ti*tc.nk+kh)*d:]
			qv := in.q[(ti*tc.nk+kh)*d:]
			var dbeta, ddec float64
			for c := 0; c < d; c++ {
				doc := float64(dO[(ti*tc.nv+vh)*d+c])
				var m, ddelta float64
				for i := 0; i < d; i++ {
					m += prev[i*d+c] * float64(kv[i])
					g.dqh[(vh*tc.t+ti)*d+i] += cur[i*d+c] * doc
					dS[i*d+c] += float64(qv[i]) * doc
					ddelta += dS[i*d+c] * float64(kv[i])
				}
				m *= dec
				e := float64(in.v[(ti*tc.nv+vh)*d+c]) - m
				delta := beta * e
				dm := -beta * ddelta
				g.dv[(ti*tc.nv+vh)*d+c] = beta * ddelta
				dbeta += ddelta * e
				for i := 0; i < d; i++ {
					g.dkh[(vh*tc.t+ti)*d+i] += dS[i*d+c]*delta + dec*prev[i*d+c]*dm
					dSd := dS[i*d+c] + float64(kv[i])*dm
					ddec += dSd * prev[i*d+c]
					dS[i*d+c] = dec * dSd
				}
			}
			g.dbr[ti*tc.nv+vh] = dbeta * beta * (1 - beta)
			dal := ddec * dec * av * trSigmoid(araw)
			g.dar[ti*tc.nv+vh] = dal
			g.dA[vh] += ddec * dec * sp
			g.dDt[vh] += dal
		}
	}
	return g
}

func trDeltaFwdCases(t *testing.T, h *harness.Harness, kernel string, d, block int) {
	for _, tc := range trDeltaCases {
		t.Run(tc.name, func(t *testing.T) {
			in := trDeltaInputs(tc, d)
			nck := (tc.t + tc.every - 1) / tc.every
			dQ, dK, dV, dBr, dAr := trUp(t, h, in.q), trUp(t, h, in.k), trUp(t, h, in.v), trUp(t, h, in.br), trUp(t, h, in.ar)
			dA, dDt := trUp(t, h, in.a), trUp(t, h, in.dt)
			dO, dCkpt := trZeros(t, h, tc.t*tc.nv*d*4), trZeros(t, h, tc.nv*nck*d*d*4)
			trRun(t, h, kernel, [3]uint32{uint32(tc.nv), 1, 1}, [3]uint32{uint32(block), 1, 1},
				[]backend.DevicePtr{dQ, dK, dV, dBr, dAr, dA, dDt, dO, dCkpt}, int32(tc.t), int32(tc.nv), int32(tc.nk), int32(tc.every))
			wantO, wantCkpt, _ := trDeltaRef(in, tc, d)
			trNear(t, h.DownloadFloats(t, dO, len(wantO)), wantO, 1e-4, 1e-4, "o")
			trNear(t, h.DownloadFloats(t, dCkpt, len(wantCkpt)), wantCkpt, 1e-4, 1e-4, "ckpt")
		})
	}
}

func trDeltaBwdCases(t *testing.T, h *harness.Harness, kernel string, d, block int) {
	for _, tc := range trDeltaCases {
		t.Run(tc.name, func(t *testing.T) {
			in := trDeltaInputs(tc, d)
			dOut := trSeq(198, tc.t*tc.nv*d, -1, 1)
			_, ckpt, states := trDeltaRef(in, tc, d)
			ckptF := make([]float32, len(ckpt))
			for i, v := range ckpt {
				ckptF[i] = float32(v)
			}
			dQ, dK, dV, dBr, dAr := trUp(t, h, in.q), trUp(t, h, in.k), trUp(t, h, in.v), trUp(t, h, in.br), trUp(t, h, in.ar)
			dA, dDt, dDo, dCkpt := trUp(t, h, in.a), trUp(t, h, in.dt), trUp(t, h, dOut), trUp(t, h, ckptF)
			scratch := trZeros(t, h, tc.nv*(tc.every+1)*d*d*4)
			oQh, oKh, oV := trZeros(t, h, tc.nv*tc.t*d*4), trZeros(t, h, tc.nv*tc.t*d*4), trZeros(t, h, tc.t*tc.nv*d*4)
			oBr, oAr := trZeros(t, h, tc.t*tc.nv*4), trZeros(t, h, tc.t*tc.nv*4)
			oA, oDt := trZeros(t, h, tc.nv*4), trZeros(t, h, tc.nv*4)
			trRun(t, h, kernel, [3]uint32{uint32(tc.nv), 1, 1}, [3]uint32{uint32(block), 1, 1},
				[]backend.DevicePtr{dQ, dK, dV, dBr, dAr, dA, dDt, dDo, dCkpt, scratch, oQh, oKh, oV, oBr, oAr, oA, oDt},
				int32(tc.t), int32(tc.nv), int32(tc.nk), int32(tc.every))
			want := trDeltaBwdRef(in, dOut, tc, d, states)
			for _, c := range []struct {
				name string
				p    backend.DevicePtr
				want []float64
			}{{"dqh", oQh, want.dqh}, {"dkh", oKh, want.dkh}, {"dv", oV, want.dv}, {"dbr", oBr, want.dbr}, {"dar", oAr, want.dar}, {"dA", oA, want.dA}, {"dDt", oDt, want.dDt}} {
				trNear(t, h.DownloadFloats(t, c.p, len(c.want)), c.want, 2e-4, 5e-4, fmt.Sprintf("%s/%s", kernel, c.name))
			}
		})
	}
}
