package shaders

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

func TestSumsqPartialKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		n    int
	}{{"SingleBlock", 700}, {"MultipleBlocksWithTail", 2500}, {"SingleElement", 1}, {"ExactBlock", 1024}} {
		t.Run(tc.name, func(t *testing.T) {
			x := trSeq(121, tc.n, -2, 2)
			nb := (tc.n + 1023) / 1024
			dX, dP := trUp(t, h, x), trZeros(t, h, nb*4)
			trRun(t, h, "sumsq_partial_kernel", [3]uint32{uint32(nb), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dP}, int32(tc.n))
			want := make([]float64, nb)
			for i, v := range x {
				want[i/1024] += float64(v) * float64(v)
			}
			trNear(t, h.DownloadFloats(t, dP, nb), want, 1e-4, 1e-5, tc.name)
		})
	}
}

func TestAdamwStepKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		n    int
		wd   float32
		step int
	}{{"FirstStep", 300, 0, 1}, {"WeightDecay", 300, 0.1, 3}, {"Single", 1, 0.01, 2}} {
		t.Run(tc.name, func(t *testing.T) {
			const lr, b1, b2, eps = 0.01, 0.9, 0.999, 1e-8
			w, g := trSeq(122, tc.n, -1, 1), trSeq(123, tc.n, -1, 1)
			m, v := trSeq(124, tc.n, -0.1, 0.1), trSeq(125, tc.n, 0, 0.1)
			bc1 := float32(1 - math.Pow(b1, float64(tc.step)))
			bc2 := float32(1 - math.Pow(b2, float64(tc.step)))

			dW, dG, dM, dV := trUp(t, h, w), trUp(t, h, g), trUp(t, h, m), trUp(t, h, v)
			trRun(t, h, "adamw_step_kernel", trG1(tc.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dW, dG, dM, dV},
				int32(tc.n), float32(lr), float32(b1), float32(b2), float32(eps), tc.wd, bc1, bc2)

			wantW, wantM, wantV := make([]float64, tc.n), make([]float64, tc.n), make([]float64, tc.n)
			for i := range w {
				mi := b1*float64(m[i]) + (1-b1)*float64(g[i])
				vi := b2*float64(v[i]) + (1-b2)*float64(g[i])*float64(g[i])
				upd := (mi / float64(bc1)) / (math.Sqrt(vi/float64(bc2)) + eps)
				wantM[i], wantV[i] = mi, vi
				wantW[i] = float64(w[i]) - lr*(upd+float64(tc.wd)*float64(w[i]))
			}
			trNear(t, h.DownloadFloats(t, dW, tc.n), wantW, 1e-5, 1e-5, "w")
			trNear(t, h.DownloadFloats(t, dM, tc.n), wantM, 1e-6, 1e-5, "m")
			trNear(t, h.DownloadFloats(t, dV, tc.n), wantV, 1e-6, 1e-5, "v")
		})
	}
}
