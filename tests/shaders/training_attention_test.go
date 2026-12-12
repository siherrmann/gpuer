package shaders

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

func TestAttnBwdDeltaKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		rows int
		hd   int
	}{{"Hd64", 6, 64}, {"Hd256", 3, 256}, {"OddWidth", 4, 37}} {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.rows * tc.hd
			dO, o := trSeq(131, n, -2, 2), trSeq(132, n, -2, 2)
			dDo, dOut, dDelta := trUp(t, h, dO), trUp(t, h, o), trZeros(t, h, tc.rows*4)
			trRun(t, h, "attn_bwd_delta_kernel", [3]uint32{uint32(tc.rows), 1, 1}, [3]uint32{128, 1, 1}, []backend.DevicePtr{dDo, dOut, dDelta}, int32(tc.hd))
			want := make([]float64, tc.rows)
			for r := range want {
				for c := 0; c < tc.hd; c++ {
					want[r] += float64(dO[r*tc.hd+c]) * float64(o[r*tc.hd+c])
				}
			}
			trNear(t, h.DownloadFloats(t, dDelta, tc.rows), want, 1e-4, 1e-5, tc.name)
		})
	}
}
