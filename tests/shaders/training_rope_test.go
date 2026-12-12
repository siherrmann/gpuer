package shaders

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

func TestRopeTrainKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                       string
		rows, nheads, headDim, rot int
		style, posOffset           int
		inverse                    bool
	}{
		{"NeoXFull", 5, 3, 16, 16, 0, 0, false},
		{"InterleavedFull", 5, 3, 16, 16, 1, 0, false},
		{"NeoXPartialRotary", 4, 2, 32, 16, 0, 0, false},
		{"InterleavedPartialRotary", 4, 2, 32, 8, 1, 0, false},
		{"PositionOffset", 4, 2, 16, 16, 0, 100, false},
		{"InverseNeoX", 5, 3, 16, 16, 0, 7, true},
		{"InverseInterleaved", 5, 3, 16, 16, 1, 7, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const theta = 10000.0
			n := tc.rows * tc.nheads * tc.headDim
			x := trSeq(141, n, -2, 2)
			dX, dY := trUp(t, h, x), trZeros(t, h, n*4)
			trRun(t, h, "rope_train_kernel", trG1(tc.rows*tc.rot/2), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dY},
				int32(tc.rows), int32(tc.nheads), int32(tc.headDim), int32(tc.rot), float32(theta), int32(tc.style), int32(tc.posOffset), trFlag(tc.inverse))

			want := make([]float64, n)
			for i, v := range x {
				want[i] = float64(v)
			}
			half := tc.rot / 2
			for r := 0; r < tc.rows; r++ {
				for p := 0; p < half; p++ {
					ang := float64(tc.posOffset+r) * math.Pow(theta, -2*float64(p)/float64(tc.rot))
					c, s := math.Cos(ang), math.Sin(ang)
					if tc.inverse {
						s = -s
					}
					c0, c1 := p, p+half
					if tc.style == 1 {
						c0, c1 = 2*p, 2*p+1
					}
					for hd := 0; hd < tc.nheads; hd++ {
						base := (r*tc.nheads + hd) * tc.headDim
						a, b := float64(x[base+c0]), float64(x[base+c1])
						want[base+c0] = a*c - b*s
						want[base+c1] = a*s + b*c
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dY, n), want, 1e-5, 1e-5, tc.name)
		})
	}
}
