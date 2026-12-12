package shaders

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/assert"
)

func TestCeRowsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name string
		v    int
		capV float32
		seed float32
	}{
		{"ForwardOnly", 300, 0, 0},
		{"ForwardOnlySoftcap", 300, 4, 0},
		{"Gradient", 300, 0, 1},
		{"GradientScaled", 70, 0, 0.25},
		{"GradientSoftcap", 300, 4, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const rows = 4
			v := tc.v
			logits := trSeq(111, rows*v, -6, 6)
			tgt := []float32{3, float32(v - 1), 0, 17}
			// row 2 targets its own argmax so correct_rows is exercised both ways
			best := 0
			for j := 1; j < v; j++ {
				if logits[2*v+j] > logits[2*v+best] {
					best = j
				}
			}
			tgt[2] = float32(best)
			w := []float32{1, 0.5, 2, 0}

			dL, dT, dW := trUp(t, h, logits), trUp(t, h, tgt), trUp(t, h, w)
			dLoss, dCorrect := trZeros(t, h, rows*4), trZeros(t, h, rows*4)
			trRun(t, h, "ce_rows_kernel", [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dL, dT, dW, dLoss, dCorrect}, int32(v), tc.capV, tc.seed)

			wantLoss, wantCorrect := make([]float64, rows), make([]float64, rows)
			wantLogits := make([]float64, rows*v)
			for r := 0; r < rows; r++ {
				z := make([]float64, v)
				arg := 0
				for j := 0; j < v; j++ {
					x := float64(logits[r*v+j])
					z[j] = x
					if tc.capV > 0 {
						z[j] = float64(tc.capV) * math.Tanh(x/float64(tc.capV))
					}
					if z[j] > z[arg] {
						arg = j
					}
				}
				var sum float64
				for _, zz := range z {
					sum += math.Exp(zz - z[arg])
				}
				lse := z[arg] + math.Log(sum)
				target := int(tgt[r])
				wantLoss[r] = float64(w[r]) * (lse - z[target])
				if arg == target {
					wantCorrect[r] = float64(w[r])
				}
				for j := 0; j < v; j++ {
					if tc.seed == 0 {
						wantLogits[r*v+j] = float64(logits[r*v+j])
						continue
					}
					p := math.Exp(z[j] - lse)
					if j == target {
						p--
					}
					g := float64(w[r]) * float64(tc.seed) * p
					if tc.capV > 0 {
						rr := z[j] / float64(tc.capV)
						g *= 1 - rr*rr
					}
					wantLogits[r*v+j] = g
				}
			}
			trNear(t, h.DownloadFloats(t, dLoss, rows), wantLoss, 1e-4, 1e-4, "loss")
			trNear(t, h.DownloadFloats(t, dCorrect, rows), wantCorrect, 1e-6, 0, "correct")
			trNear(t, h.DownloadFloats(t, dL, rows*v), wantLogits, 1e-5, 1e-4, "logits")
			if tc.seed == 0 {
				assert.Equal(t, logits, h.DownloadFloats(t, dL, rows*v), "forward-only leaves the logits bit-identical")
			}
		})
	}
}
