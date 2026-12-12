package shaders

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

var trNormCases = []struct {
	name        string
	groups, dim int
}{{"Narrow", 3, 70}, {"WiderThanBlock", 2, 300}, {"SingleGroup", 1, 33}}

func TestRmsnormFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		for _, wc := range []struct {
			name   string
			hasW   bool
			offset float32
		}{{"Weighted", true, 0}, {"WeightOffset", true, 1}, {"Unweighted", false, 0}} {
			t.Run(tc.name+"/"+wc.name, func(t *testing.T) {
				const eps = 1e-6
				n := tc.groups * tc.dim
				x, w := trSeq(81, n, -2, 2), trSeq(82, tc.dim, -1, 1)
				dX, dW, dY, dInv := trUp(t, h, x), trUp(t, h, w), trZeros(t, h, n*4), trZeros(t, h, tc.groups*4)
				trRun(t, h, "rmsnorm_fwd_kernel", [3]uint32{uint32(tc.groups), 1, 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dX, dW, dY, dInv}, int32(tc.dim), float32(eps), wc.offset, trFlag(wc.hasW))
				wantY, wantInv := make([]float64, n), make([]float64, tc.groups)
				for g := 0; g < tc.groups; g++ {
					wantInv[g] = trInvRMS(x[g*tc.dim:(g+1)*tc.dim], eps)
					for j := 0; j < tc.dim; j++ {
						sc := 1.0
						if wc.hasW {
							sc = float64(w[j]) + float64(wc.offset)
						}
						wantY[g*tc.dim+j] = float64(x[g*tc.dim+j]) * wantInv[g] * sc
					}
				}
				trNear(t, h.DownloadFloats(t, dY, n), wantY, 1e-5, 1e-5, "y")
				trNear(t, h.DownloadFloats(t, dInv, tc.groups), wantInv, 1e-5, 1e-5, "inv")
			})
		}
	}
}

func TestRmsnormBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		for _, wc := range []struct {
			name   string
			hasW   bool
			offset float32
		}{{"Weighted", true, 0}, {"WeightOffset", true, 1}, {"Unweighted", false, 0}} {
			t.Run(tc.name+"/"+wc.name, func(t *testing.T) {
				n := tc.groups * tc.dim
				x, w, dy := trSeq(83, n, -2, 2), trSeq(84, tc.dim, -1, 1), trSeq(85, n, -1, 1)
				inv := make([]float32, tc.groups)
				for g := range inv {
					inv[g] = float32(trInvRMS(x[g*tc.dim:(g+1)*tc.dim], 1e-6))
				}
				dX, dW, dInv, dDy, dDx := trUp(t, h, x), trUp(t, h, w), trUp(t, h, inv), trUp(t, h, dy), trZeros(t, h, n*4)
				trRun(t, h, "rmsnorm_bwd_kernel", [3]uint32{uint32(tc.groups), 1, 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dX, dW, dInv, dDy, dDx}, int32(tc.dim), wc.offset, trFlag(wc.hasW))
				want := make([]float64, n)
				for g := 0; g < tc.groups; g++ {
					r := float64(inv[g])
					scale := func(j int) float64 {
						if wc.hasW {
							return float64(w[j]) + float64(wc.offset)
						}
						return 1
					}
					var s float64
					for j := 0; j < tc.dim; j++ {
						s += float64(dy[g*tc.dim+j]) * scale(j) * float64(x[g*tc.dim+j])
					}
					coef := s * r * r * r / float64(tc.dim)
					for j := 0; j < tc.dim; j++ {
						want[g*tc.dim+j] = float64(dy[g*tc.dim+j])*scale(j)*r - coef*float64(x[g*tc.dim+j])
					}
				}
				trNear(t, h.DownloadFloats(t, dDx, n), want, 1e-4, 1e-4, "dx")
			})
		}
	}
}

func TestRmsnormDwKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.groups * tc.dim
			x, dy, dw0 := trSeq(86, n, -2, 2), trSeq(87, n, -1, 1), trSeq(88, tc.dim, -1, 1)
			inv := make([]float32, tc.groups)
			for g := range inv {
				inv[g] = float32(trInvRMS(x[g*tc.dim:(g+1)*tc.dim], 1e-6))
			}
			dX, dInv, dDy, dDw := trUp(t, h, x), trUp(t, h, inv), trUp(t, h, dy), trUp(t, h, dw0)
			trRun(t, h, "rmsnorm_dw_kernel", trG1(tc.dim), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dInv, dDy, dDw}, int32(tc.groups), int32(tc.dim))
			want := make([]float64, tc.dim)
			for j := range want {
				want[j] = float64(dw0[j])
				for g := 0; g < tc.groups; g++ {
					want[j] += float64(dy[g*tc.dim+j]) * float64(x[g*tc.dim+j]) * float64(inv[g])
				}
			}
			trNear(t, h.DownloadFloats(t, dDw, tc.dim), want, 1e-5, 1e-5, "dw")
		})
	}
}

func TestL2normFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		t.Run(tc.name, func(t *testing.T) {
			const eps = 1e-6
			n := tc.groups * tc.dim
			x := trSeq(89, n, -2, 2)
			dX, dY, dInv := trUp(t, h, x), trZeros(t, h, n*4), trZeros(t, h, tc.groups*4)
			trRun(t, h, "l2norm_fwd_kernel", [3]uint32{uint32(tc.groups), 1, 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dX, dY, dInv}, int32(tc.dim), float32(eps))
			wantY, wantInv := make([]float64, n), make([]float64, tc.groups)
			for g := 0; g < tc.groups; g++ {
				var ss float64
				for j := 0; j < tc.dim; j++ {
					ss += float64(x[g*tc.dim+j]) * float64(x[g*tc.dim+j])
				}
				wantInv[g] = 1 / math.Sqrt(ss+eps)
				for j := 0; j < tc.dim; j++ {
					wantY[g*tc.dim+j] = float64(x[g*tc.dim+j]) * wantInv[g]
				}
			}
			trNear(t, h.DownloadFloats(t, dY, n), wantY, 1e-5, 1e-5, "y")
			trNear(t, h.DownloadFloats(t, dInv, tc.groups), wantInv, 1e-5, 1e-5, "inv")
		})
	}
}

func TestL2normBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.groups * tc.dim
			x, dy := trSeq(90, n, -2, 2), trSeq(91, n, -1, 1)
			inv := make([]float32, tc.groups)
			for g := range inv {
				var ss float64
				for j := 0; j < tc.dim; j++ {
					ss += float64(x[g*tc.dim+j]) * float64(x[g*tc.dim+j])
				}
				inv[g] = float32(1 / math.Sqrt(ss+1e-6))
			}
			dX, dInv, dDy, dDx := trUp(t, h, x), trUp(t, h, inv), trUp(t, h, dy), trZeros(t, h, n*4)
			trRun(t, h, "l2norm_bwd_kernel", [3]uint32{uint32(tc.groups), 1, 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dX, dInv, dDy, dDx}, int32(tc.dim))
			want := make([]float64, n)
			for g := 0; g < tc.groups; g++ {
				r := float64(inv[g])
				var s float64
				for j := 0; j < tc.dim; j++ {
					s += float64(dy[g*tc.dim+j]) * float64(x[g*tc.dim+j]) * r
				}
				for j := 0; j < tc.dim; j++ {
					want[g*tc.dim+j] = r * (float64(dy[g*tc.dim+j]) - float64(x[g*tc.dim+j])*r*s)
				}
			}
			trNear(t, h.DownloadFloats(t, dDx, n), want, 1e-4, 1e-4, "dx")
		})
	}
}

func TestGatedRmsnormFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		t.Run(tc.name, func(t *testing.T) {
			const eps = 1e-6
			n := tc.groups * tc.dim
			o, z, w := trSeq(92, n, -2, 2), trSeq(93, n, -3, 3), trSeq(94, tc.dim, -1, 1)
			dO, dZ, dW, dY, dInv := trUp(t, h, o), trUp(t, h, z), trUp(t, h, w), trZeros(t, h, n*4), trZeros(t, h, tc.groups*4)
			trRun(t, h, "gated_rmsnorm_fwd_kernel", [3]uint32{uint32(tc.groups), 1, 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dO, dZ, dW, dY, dInv}, int32(tc.dim), float32(eps))
			wantY, wantInv := make([]float64, n), make([]float64, tc.groups)
			for g := 0; g < tc.groups; g++ {
				wantInv[g] = trInvRMS(o[g*tc.dim:(g+1)*tc.dim], eps)
				for j := 0; j < tc.dim; j++ {
					i := g*tc.dim + j
					wantY[i] = float64(o[i]) * wantInv[g] * float64(w[j]) * trAct(float64(z[i]), 0)
				}
			}
			trNear(t, h.DownloadFloats(t, dY, n), wantY, 1e-5, 1e-5, "y")
			trNear(t, h.DownloadFloats(t, dInv, tc.groups), wantInv, 1e-5, 1e-5, "inv")
		})
	}
}

func TestGatedRmsnormBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.groups * tc.dim
			o, z, w, dy := trSeq(95, n, -2, 2), trSeq(96, n, -3, 3), trSeq(97, tc.dim, -1, 1), trSeq(98, n, -1, 1)
			inv := make([]float32, tc.groups)
			for g := range inv {
				inv[g] = float32(trInvRMS(o[g*tc.dim:(g+1)*tc.dim], 1e-6))
			}
			dO, dZ, dW, dInv, dDy := trUp(t, h, o), trUp(t, h, z), trUp(t, h, w), trUp(t, h, inv), trUp(t, h, dy)
			dDo, dDz := trZeros(t, h, n*4), trZeros(t, h, n*4)
			trRun(t, h, "gated_rmsnorm_bwd_kernel", [3]uint32{uint32(tc.groups), 1, 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dO, dZ, dW, dInv, dDy, dDo, dDz}, int32(tc.dim))
			wantO, wantZ := make([]float64, n), make([]float64, n)
			for g := 0; g < tc.groups; g++ {
				r := float64(inv[g])
				var s float64
				for j := 0; j < tc.dim; j++ {
					i := g*tc.dim + j
					s += float64(dy[i]) * float64(w[j]) * trAct(float64(z[i]), 0) * float64(o[i]) * r
				}
				mean := s / float64(tc.dim)
				for j := 0; j < tc.dim; j++ {
					i := g*tc.dim + j
					u := float64(o[i]) * r
					wantZ[i] = float64(dy[i]) * u * float64(w[j]) * trActGrad(float64(z[i]), 0)
					du := float64(dy[i]) * float64(w[j]) * trAct(float64(z[i]), 0)
					wantO[i] = r * (du - u*mean)
				}
			}
			trNear(t, h.DownloadFloats(t, dDo, n), wantO, 1e-4, 1e-4, "dO")
			trNear(t, h.DownloadFloats(t, dDz, n), wantZ, 1e-4, 1e-4, "dz")
		})
	}
}

func TestGatedRmsnormDwKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trNormCases {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.groups * tc.dim
			o, z, dy, dw0 := trSeq(99, n, -2, 2), trSeq(100, n, -3, 3), trSeq(101, n, -1, 1), trSeq(102, tc.dim, -1, 1)
			inv := make([]float32, tc.groups)
			for g := range inv {
				inv[g] = float32(trInvRMS(o[g*tc.dim:(g+1)*tc.dim], 1e-6))
			}
			dO, dZ, dInv, dDy, dDw := trUp(t, h, o), trUp(t, h, z), trUp(t, h, inv), trUp(t, h, dy), trUp(t, h, dw0)
			trRun(t, h, "gated_rmsnorm_dw_kernel", trG1(tc.dim), [3]uint32{256, 1, 1}, []backend.DevicePtr{dO, dZ, dInv, dDy, dDw}, int32(tc.groups), int32(tc.dim))
			want := make([]float64, tc.dim)
			for j := range want {
				want[j] = float64(dw0[j])
				for g := 0; g < tc.groups; g++ {
					i := g*tc.dim + j
					want[j] += float64(dy[i]) * float64(o[i]) * float64(inv[g]) * trAct(float64(z[i]), 0)
				}
			}
			trNear(t, h.DownloadFloats(t, dDw, tc.dim), want, 1e-5, 1e-5, "dw")
		})
	}
}

// trInvRMS is 1/sqrt(mean(x^2)+eps) of one group.
func trInvRMS(x []float32, eps float64) float64 {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	return 1 / math.Sqrt(ss/float64(len(x))+eps)
}
