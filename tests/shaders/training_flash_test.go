package shaders

import (
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

func TestCvtF32F16Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name   string
		n      int
		mul    float32
		hasMul bool
	}{{"NoMultiplier", 300, 1, false}, {"DeviceMultiplier", 300, 0.25, true}, {"Single", 1, 2, true}} {
		t.Run(tc.name, func(t *testing.T) {
			src := trSeq(411, tc.n, -100, 100)
			src[0] = 1e6 // saturates to the f16 maximum
			mulBuf := trUp(t, h, []float32{tc.mul})
			if !tc.hasMul {
				mulBuf = nil
			}
			dSrc, dDst := trUp(t, h, src), trZeros(t, h, tc.n*2)
			trRun(t, h, "cast_f32_f16_device_scale_kernel", trG1(tc.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dSrc, dDst, mulBuf}, uint64(tc.n))
			got := trDownU16(t, h, dDst, tc.n)
			want := make([]float64, tc.n)
			vals := make([]float32, tc.n)
			for i, b := range got {
				vals[i] = trF16Val(b)
				want[i] = float64(src[i] * tc.mul)
			}
			want[0] = 65504 * float64(trSign(float64(tc.mul)))
			trNear(t, vals, want, 1e-3, 1e-3, tc.name)
		})
	}
}

func trSign(x float64) float64 {
	if x < 0 {
		return -1
	}
	return 1
}

func TestFlashPrepTKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name       string
		t, nKV, hd int
		mul        float32
	}{{"TwoHeads", 40, 2, 64, 1}, {"PartialColumnBlock", 40, 3, 32, 0.5}, {"WholeTile", 64, 1, 64, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			tp := (tc.t + 63) &^ 63
			c := tc.nKV * tc.hd
			v := trSeq(412, tc.t*c, -4, 4)
			dV, dMul, dVt := trUp(t, h, v), trUp(t, h, []float32{tc.mul}), trZeros(t, h, c*tp*2)
			trRun(t, h, "flash_prep_t_kernel", [3]uint32{uint32(tp / 64), uint32((c + 63) / 64), 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dV, dVt, dMul},
				int32(tc.t), int32(tp), int32(tc.nKV), int32(tc.hd))
			got := trDownU16(t, h, dVt, c*tp)
			vals := make([]float32, len(got))
			want := make([]float64, len(got))
			for cc := 0; cc < c; cc++ {
				for ti := 0; ti < tp; ti++ {
					vals[cc*tp+ti] = trF16Val(got[cc*tp+ti])
					if ti < tc.t {
						want[cc*tp+ti] = float64(v[ti*c+cc] * tc.mul)
					}
				}
			}
			trNear(t, vals, want, 1e-3, 1e-3, tc.name)
		})
	}
}

func TestAttnFlashFwdH64Kernel(t *testing.T) { trFlashFwdCases(t, 64) }

func TestAttnFlashFwdH128Kernel(t *testing.T) { trFlashFwdCases(t, 128) }

func TestAttnFlashFwdH256Kernel(t *testing.T) { trFlashFwdCases(t, 256) }

func TestAttnFlashFwdH512Kernel(t *testing.T) { trFlashFwdCases(t, 512) }

func trFlashFwdCases(t *testing.T, hd int) {
	h := harness.New(t)
	defer h.Close()

	rb := 64
	if hd == 512 {
		rb = 32
	}
	for _, tc := range trFlashCases(hd) {
		t.Run(tc.name, func(t *testing.T) {
			d := trFlashNew(hd, tc)
			vt := trTransposeF16(d.vBits, tc.t, tc.nKV*hd, d.tp)
			dQ, dK, dVt := trUpU16(t, h, d.qBits), trUpU16(t, h, d.kBits), trUpU16(t, h, vt)
			dO, dLse := trZeros(t, h, tc.t*tc.nH*hd*4), trZeros(t, h, tc.t*tc.nH*4)
			dSeg, dSinks := trUp(t, h, d.seg), trUp(t, h, d.sinks)
			trRun(t, h, fmt.Sprintf("flash_attention_fwd_h%d_kernel", hd), [3]uint32{uint32((tc.t + rb - 1) / rb), uint32(tc.nH), 1}, [3]uint32{128, 1, 1},
				[]backend.DevicePtr{dQ, dK, dVt, dO, dLse, dSeg, dSinks},
				int32(tc.t), int32(d.tp), int32(tc.nH), int32(tc.nKV), int32(tc.window), trFlag(tc.bidir), tc.scale, tc.capV, trFlag(tc.useSeg), trFlag(tc.hasSink), int32(hd))

			want := trFlashReference(d)
			trNearScaled(t, h.DownloadFloats(t, dO, len(want.o)), want.o, 1e-2, "o")
			trNear(t, h.DownloadFloats(t, dLse, len(want.lse)), want.lse, 5e-3, 1e-3, "lse")
		})
	}
}
