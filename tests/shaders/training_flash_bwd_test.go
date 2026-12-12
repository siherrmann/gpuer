package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/assert"
)

func TestFlashAbsmaxKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		x    []float32
	}{
		{"Random", trSeq(421, 5000, -3, 3)},
		{"AllZero", make([]float32, 700)},
		{"NegativeMaximum", append(trSeq(422, 999, -1, 1), -9.5)},
		{"Single", []float32{-0.25}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var mx float32
			for _, v := range tc.x {
				mx = float32(math.Max(float64(mx), math.Abs(float64(v))))
			}
			dX, dOut := trUp(t, h, tc.x), trZeros(t, h, 16)
			trRun(t, h, "flash_absmax_kernel", [3]uint32{uint32(max((len(tc.x)+1023)/1024, 1)), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dOut}, uint64(len(tc.x)))
			got := trDownU32(t, h, dOut, 4)
			assert.Equal(t, math.Float32bits(mx), got[0], "bits of max abs")
		})
	}
}

func TestFlashDscKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		mx   float32
		dsc  float32
	}{
		{"SmallGradient", 0.3, 128},
		{"ExactlyAtTarget", 64, 1},
		{"LargeGradient", 100, 0.5},
		{"AllZero", 0, 1},
		{"Infinite", float32(math.Inf(1)), 1},
		{"NotANumber", float32(math.NaN()), 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dStats := trUp(t, h, []float32{tc.mx, -7, -7, -7})
			trRun(t, h, "flash_dsc_kernel", [3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, []backend.DevicePtr{dStats})
			got := h.DownloadFloats(t, dStats, 4)
			trNear(t, got[1:3], []float64{float64(tc.dsc), 1 / float64(tc.dsc)}, 0, 1e-6, "dsc and 1/dsc")
		})
	}
}

func TestFlashRowstatsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name      string
		t, tp, nH int
	}{{"PaddedRows", 40, 64, 3}, {"NoPadding", 64, 64, 2}, {"SingleRow", 1, 64, 2}} {
		t.Run(tc.name, func(t *testing.T) {
			lse, delta := trSeq(431, tc.t*tc.nH, -3, 3), trSeq(432, tc.t*tc.nH, -3, 3)
			dLse, dDelta, dStats := trUp(t, h, lse), trUp(t, h, delta), trUp(t, h, []float32{0, 8, 0.125, 0})
			dLseT, dDT := trUp(t, h, trSeq(433, tc.nH*tc.tp, 5, 6)), trUp(t, h, trSeq(434, tc.nH*tc.tp, 5, 6))
			trRun(t, h, "flash_rowstats_kernel", trG1(tc.nH*tc.tp), [3]uint32{256, 1, 1}, []backend.DevicePtr{dLse, dDelta, dStats, dLseT, dDT},
				int32(tc.t), int32(tc.tp), int32(tc.nH))
			wantL, wantD := make([]float64, tc.nH*tc.tp), make([]float64, tc.nH*tc.tp)
			for hd := 0; hd < tc.nH; hd++ {
				for q := 0; q < tc.t; q++ {
					wantL[hd*tc.tp+q] = float64(lse[q*tc.nH+hd])
					wantD[hd*tc.tp+q] = 8 * float64(delta[q*tc.nH+hd])
				}
			}
			trNear(t, h.DownloadFloats(t, dLseT, len(wantL)), wantL, 0, 0, "lseT")
			trNear(t, h.DownloadFloats(t, dDT, len(wantD)), wantD, 1e-6, 1e-6, "dT")
		})
	}
}

func TestAttnFlashBwdDqH64Kernel(t *testing.T) { trFlashDqCases(t, 64) }

func TestAttnFlashBwdDqH128Kernel(t *testing.T) { trFlashDqCases(t, 128) }

func TestAttnFlashBwdDqH256Kernel(t *testing.T) { trFlashDqCases(t, 256) }

func TestAttnFlashBwdDqH512Kernel(t *testing.T) { trFlashDqCases(t, 512) }

func TestAttnFlashBwdDkvH64Kernel(t *testing.T) {
	trFlashDkvCases(t, "flash_attention_bwd_dkv_h64_kernel", 64, true, true)
}

func TestAttnFlashBwdDkvH128Kernel(t *testing.T) {
	trFlashDkvCases(t, "flash_attention_bwd_dkv_h128_kernel", 128, true, true)
}

func TestAttnFlashBwdDvH256Kernel(t *testing.T) {
	trFlashDkvCases(t, "flash_attention_bwd_dv_h256_kernel", 256, true, false)
}

func TestAttnFlashBwdDkH256Kernel(t *testing.T) {
	trFlashDkvCases(t, "flash_attention_bwd_dk_h256_kernel", 256, false, true)
}

func TestAttnFlashBwdDvH512Kernel(t *testing.T) {
	trFlashDkvCases(t, "flash_attention_bwd_dv_h512_kernel", 512, true, false)
}

func TestAttnFlashBwdDkH512Kernel(t *testing.T) {
	trFlashDkvCases(t, "flash_attention_bwd_dk_h512_kernel", 512, false, true)
}

// trFlashBwdFix is the device-side input of the fused backward kernels for one case, built the way the trainer prepares it.
type trFlashBwdFix struct {
	d               *trFlashData
	ref             trFlashRef
	stats, lseT, dT []float32
	doBits          []uint16
	kt, qt, dot     []uint16
}

func trFlashBwdNew(hd int, tc trFlashCase) *trFlashBwdFix {
	f := &trFlashBwdFix{d: trFlashNew(hd, tc)}
	d := f.d
	f.ref = trFlashReference(d)
	var mx float64
	for _, v := range d.dO {
		mx = math.Max(mx, math.Abs(float64(v)))
	}
	dsc := math.Exp2(math.Floor(math.Log2(64 / mx)))
	f.stats = []float32{float32(mx), float32(dsc), float32(1 / dsc), 0}
	scaled := make([]float32, len(d.dO))
	for i, v := range d.dO {
		scaled[i] = v * float32(dsc)
	}
	f.doBits, _ = trToF16(scaled)
	f.lseT, f.dT = make([]float32, tc.nH*d.tp), make([]float32, tc.nH*d.tp)
	qw := tc.nH * hd
	for h := 0; h < tc.nH; h++ {
		for q := 0; q < tc.t; q++ {
			var delta float64
			for c := 0; c < hd; c++ {
				delta += float64(d.dO[q*qw+h*hd+c]) * f.ref.o[q*qw+h*hd+c]
			}
			f.lseT[h*d.tp+q] = float32(f.ref.lse[q*tc.nH+h])
			f.dT[h*d.tp+q] = float32(dsc * delta)
		}
	}
	f.kt = trTransposeF16(d.kBits, tc.t, tc.nKV*hd, d.tp)
	f.qt = trTransposeF16(d.qBits, tc.t, qw, d.tp)
	f.dot = trTransposeF16(f.doBits, tc.t, qw, d.tp)
	return f
}

func trFlashDqCases(t *testing.T, hd int) {
	h := harness.New(t)
	defer h.Close()

	rb := 64
	if hd == 512 {
		rb = 32
	}
	for _, tc := range trFlashCases(hd) {
		t.Run(tc.name, func(t *testing.T) {
			f := trFlashBwdNew(hd, tc)
			d := f.d
			dQ, dK, dV, dDo, dKt := trUpU16(t, h, d.qBits), trUpU16(t, h, d.kBits), trUpU16(t, h, d.vBits), trUpU16(t, h, f.doBits), trUpU16(t, h, f.kt)
			dLseT, dDT, dStats, dDq, dSeg := trUp(t, h, f.lseT), trUp(t, h, f.dT), trUp(t, h, f.stats), trZeros(t, h, tc.t*tc.nH*hd*4), trUp(t, h, d.seg)
			trRun(t, h, fmt.Sprintf("flash_attention_bwd_dq_h%d_kernel", hd), [3]uint32{uint32((tc.t + rb - 1) / rb), uint32(tc.nH), 1}, [3]uint32{128, 1, 1},
				[]backend.DevicePtr{dQ, dK, dV, dDo, dKt, dLseT, dDT, dStats, dDq, dSeg},
				int32(tc.t), int32(d.tp), int32(tc.nH), int32(tc.nKV), int32(tc.window), trFlag(tc.bidir), tc.scale, tc.capV, trFlag(tc.useSeg), int32(hd))
			trNearScaled(t, h.DownloadFloats(t, dDq, len(f.ref.dq)), f.ref.dq, 3e-2, "dq")
		})
	}
}

// trFlashDkvCases checks a dK/dV kernel: wantV/wantK say which outputs it writes; the other stays untouched (zero).
func trFlashDkvCases(t *testing.T, kernel string, hd int, wantV, wantK bool) {
	h := harness.New(t)
	defer h.Close()

	rb := 64
	if hd == 512 {
		rb = 32
	}
	for _, tc := range trFlashCases(hd) {
		t.Run(tc.name, func(t *testing.T) {
			f := trFlashBwdNew(hd, tc)
			d := f.d
			kw := tc.nKV * hd
			dQ, dK, dV, dDo := trUpU16(t, h, d.qBits), trUpU16(t, h, d.kBits), trUpU16(t, h, d.vBits), trUpU16(t, h, f.doBits)
			dQt, dDot := trUpU16(t, h, f.qt), trUpU16(t, h, f.dot)
			dLseT, dDT, dStats := trUp(t, h, f.lseT), trUp(t, h, f.dT), trUp(t, h, f.stats)
			oDk, oDv := trZeros(t, h, tc.t*kw*4), trZeros(t, h, tc.t*kw*4)
			dSeg, dSegEnd := trUp(t, h, d.seg), trUp(t, h, d.segEnd)
			trRun(t, h, kernel, [3]uint32{uint32((tc.t + rb - 1) / rb), uint32(tc.nKV), 1}, [3]uint32{128, 1, 1},
				[]backend.DevicePtr{dQ, dK, dV, dDo, dQt, dDot, dLseT, dDT, dStats, oDk, oDv, dSeg, dSegEnd},
				int32(tc.t), int32(d.tp), int32(tc.nH), int32(tc.nKV), int32(tc.window), trFlag(tc.bidir), tc.scale, tc.capV, trFlag(tc.useSeg), int32(hd))

			zeros := make([]float64, tc.t*kw)
			gotK, gotV := h.DownloadFloats(t, oDk, tc.t*kw), h.DownloadFloats(t, oDv, tc.t*kw)
			if wantK {
				trNearScaled(t, gotK, f.ref.dk, 3e-2, "dk")
			} else {
				trNear(t, gotK, zeros, 0, 0, "dk untouched")
			}
			if wantV {
				trNearScaled(t, gotV, f.ref.dv, 3e-2, "dv")
			} else {
				trNear(t, gotV, zeros, 0, 0, "dv untouched")
			}
		})
	}
}
