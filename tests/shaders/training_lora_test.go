package shaders

import (
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/assert"
)

// trLoraCases pick a rank inside each fragment count: NJ fragments of 16 columns serve ranks up to 16 * NJ.
var trLoraCases = []struct {
	nj, r, m, k int
}{{1, 8, 70, 48}, {1, 16, 16, 32}, {2, 24, 33, 64}, {2, 32, 70, 48}, {4, 48, 20, 32}, {4, 64, 130, 96}}

// trLoraSkinny checks one skinny adapter product: tails[m][n] = scale * sum_k X[m][k] W[n][k], written bf16 into X at column K + n.
func trLoraSkinny(t *testing.T, h *harness.Harness, kernel string, nj, r, m, k int, hasOut bool, scale float32) {
	ldx := k + r
	x := trSeq(341, m*ldx, -1, 1)
	w := trSeq(342, r*k, -1, 1)
	xb, wb := make([]uint16, len(x)), make([]uint16, len(w))
	for i, v := range x {
		xb[i] = trBF16Bits(v)
	}
	for i, v := range w {
		wb[i] = trBF16Bits(v)
	}
	dX, dW := trUpU16(t, h, xb), trUpU16(t, h, wb)
	grid := [3]uint32{uint32((m + 63) / 64), 1, 1}
	bufs := []backend.DevicePtr{dX, dW}
	var dT backend.DevicePtr
	if hasOut {
		dT = trZeros(t, h, m*r*4)
		bufs = append(bufs, dT)
	}
	scalars := []any{int32(m), int32(k), int32(r), int32(ldx)}
	if !hasOut {
		scalars = append(scalars, scale)
	}
	trRun(t, h, kernel, grid, [3]uint32{128, 1, 1}, bufs, scalars...)

	want := make([]float64, m*r)
	for i := 0; i < m; i++ {
		for n := 0; n < r; n++ {
			for kk := 0; kk < k; kk++ {
				want[i*r+n] += float64(trBF16Val(xb[i*ldx+kk])) * float64(trBF16Val(wb[n*k+kk]))
			}
			want[i*r+n] *= float64(scale)
		}
	}
	gotX := trDownU16(t, h, dX, len(xb))
	tail := make([]float32, m*r)
	for i := 0; i < m; i++ {
		for n := 0; n < r; n++ {
			tail[i*r+n] = trBF16Val(gotX[i*ldx+k+n])
		}
		assert.Equal(t, xb[i*ldx:i*ldx+k], gotX[i*ldx:i*ldx+k], "row %d: input columns stay untouched", i)
	}
	trNear(t, tail, want, 1e-2, 1e-2, "bf16 tails")
	if hasOut {
		trNear(t, h.DownloadFloats(t, dT, m*r), want, 2e-3, 1e-3, "f32 out")
	}
}

func TestLoraTN1Kernel(t *testing.T) { trLoraTCases(t, 1) }

func TestLoraTN2Kernel(t *testing.T) { trLoraTCases(t, 2) }

func TestLoraTN4Kernel(t *testing.T) { trLoraTCases(t, 4) }

func TestLoraDtN1Kernel(t *testing.T) { trLoraDtCases(t, 1) }

func TestLoraDtN2Kernel(t *testing.T) { trLoraDtCases(t, 2) }

func TestLoraDtN4Kernel(t *testing.T) { trLoraDtCases(t, 4) }

func trLoraTCases(t *testing.T, nj int) {
	h := harness.New(t)
	defer h.Close()
	for _, tc := range trLoraCases {
		if tc.nj == nj {
			t.Run(fmt.Sprintf("Rank%d_M%d_K%d", tc.r, tc.m, tc.k), func(t *testing.T) {
				trLoraSkinny(t, h, fmt.Sprintf("lora_t_n%d_kernel", nj), nj, tc.r, tc.m, tc.k, true, 1)
			})
		}
	}
}

func trLoraDtCases(t *testing.T, nj int) {
	h := harness.New(t)
	defer h.Close()
	for _, tc := range trLoraCases {
		if tc.nj == nj {
			t.Run(fmt.Sprintf("Rank%d_M%d_K%d", tc.r, tc.m, tc.k), func(t *testing.T) {
				trLoraSkinny(t, h, fmt.Sprintf("lora_dt_n%d_kernel", nj), nj, tc.r, tc.m, tc.k, false, 0.5)
			})
		}
	}
}

func TestLoraTailKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name               string
		rows, in, r, extra int
	}{{"Rank8", 40, 32, 8, 0}, {"Rank16", 7, 16, 16, 8}, {"ManyRows", 700, 16, 8, 0}} {
		t.Run(tc.name, func(t *testing.T) {
			const scale = 0.5
			ldw := tc.in + tc.r + tc.extra
			b := trSeq(351, tc.rows*tc.r, -2, 2)
			init := make([]uint16, tc.rows*ldw)
			for i := range init {
				init[i] = 0x1234
			}
			dB, dW := trUp(t, h, b), trUpU16(t, h, init)
			trRun(t, h, "lora_tail_kernel", trG1(tc.rows*tc.r), [3]uint32{256, 1, 1}, []backend.DevicePtr{dB, dW},
				int32(tc.rows), int32(tc.in), int32(tc.r), int32(ldw), float32(scale))
			got := trDownU16(t, h, dW, len(init))
			for o := 0; o < tc.rows; o++ {
				for c := 0; c < ldw; c++ {
					want := uint16(0x1234)
					if c >= tc.in && c < tc.in+tc.r {
						want = trBF16Bits(scale * b[o*tc.r+c-tc.in])
					}
					if got[o*ldw+c] != want {
						assert.Equal(t, want, got[o*ldw+c], "row %d col %d", o, c)
						return
					}
				}
			}
		})
	}
}

func TestLoraBtKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name   string
		out, r int
	}{{"Rank8", 40, 8}, {"Rank16", 300, 16}, {"SingleRow", 1, 8}} {
		t.Run(tc.name, func(t *testing.T) {
			b := trSeq(361, tc.out*tc.r, -2, 2)
			dB, dBt := trUp(t, h, b), trZeros(t, h, tc.out*tc.r*2)
			trRun(t, h, "lora_bt_kernel", trG1(tc.out*tc.r), [3]uint32{256, 1, 1}, []backend.DevicePtr{dB, dBt}, int32(tc.out), int32(tc.r))
			got := trDownU16(t, h, dBt, tc.out*tc.r)
			for o := 0; o < tc.out; o++ {
				for j := 0; j < tc.r; j++ {
					if got[j*tc.out+o] != trBF16Bits(b[o*tc.r+j]) {
						assert.Equal(t, trBF16Bits(b[o*tc.r+j]), got[j*tc.out+o], "o %d j %d", o, j)
						return
					}
				}
			}
		})
	}
}

func TestCvtF32Bf16MulKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name string
		n    int
		mul  float32
	}{{"Scaled", 1000, 0.37}, {"Negative", 17, -2}, {"Identity", 64, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			src := trSeq(371, tc.n, -50, 50)
			dSrc, dDst := trUp(t, h, src), trZeros(t, h, tc.n*2)
			trRun(t, h, "cast_f32_bf16_mul_kernel", trG1(tc.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dSrc, dDst}, uint64(tc.n), tc.mul)
			got := trDownU16(t, h, dDst, tc.n)
			for i, v := range src {
				if got[i] != trBF16Bits(tc.mul*v) {
					assert.Equal(t, trBF16Bits(tc.mul*v), got[i], "index %d", i)
					return
				}
			}
		})
	}
}
