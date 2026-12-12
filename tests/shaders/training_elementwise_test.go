package shaders

import (
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

var trEWSizes = []struct {
	name string
	n    int
}{{"Vector", 64}, {"Scalar", 37}, {"Single", 1}}

var trActNames = []string{"Silu", "Gelu", "GeluTanh", "Relu", "Sigmoid"}

func TestActFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for kind, name := range trActNames {
		for _, sz := range trEWSizes {
			t.Run(name+"/"+sz.name, func(t *testing.T) {
				x := trSeq(21, sz.n, -4, 4)
				dX, dY := trUp(t, h, x), trZeros(t, h, sz.n*4)
				trRun(t, h, "activation_fwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dY}, int32(sz.n), int32(kind))
				want := make([]float64, sz.n)
				for i, v := range x {
					want[i] = trAct(float64(v), kind)
				}
				trNear(t, h.DownloadFloats(t, dY, sz.n), want, 1e-5, 1e-5, name)
			})
		}
	}
}

func TestActBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for kind, name := range trActNames {
		for _, sz := range trEWSizes {
			t.Run(name+"/"+sz.name, func(t *testing.T) {
				x, dy := trSeq(22, sz.n, -4, 4), trSeq(23, sz.n, -1, 1)
				dX, dDy, dDx := trUp(t, h, x), trUp(t, h, dy), trZeros(t, h, sz.n*4)
				trRun(t, h, "activation_bwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dDy, dDx}, int32(sz.n), int32(kind))
				want := make([]float64, sz.n)
				for i := range x {
					want[i] = float64(dy[i]) * trActGrad(float64(x[i]), kind)
				}
				trNear(t, h.DownloadFloats(t, dDx, sz.n), want, 1e-5, 1e-5, name)
			})
		}
	}
}

func TestGluFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for kind, name := range trActNames {
		for _, sz := range trEWSizes {
			t.Run(name+"/"+sz.name, func(t *testing.T) {
				gate, up := trSeq(24, sz.n, -4, 4), trSeq(25, sz.n, -2, 2)
				dG, dU, dY := trUp(t, h, gate), trUp(t, h, up), trZeros(t, h, sz.n*4)
				trRun(t, h, "glu_fwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dG, dU, dY}, int32(sz.n), int32(kind))
				want := make([]float64, sz.n)
				for i := range gate {
					want[i] = trAct(float64(gate[i]), kind) * float64(up[i])
				}
				trNear(t, h.DownloadFloats(t, dY, sz.n), want, 1e-5, 1e-5, name)
			})
		}
	}
}

func TestGluBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for kind, name := range trActNames {
		for _, sz := range trEWSizes {
			t.Run(name+"/"+sz.name, func(t *testing.T) {
				gate, up, dy := trSeq(26, sz.n, -4, 4), trSeq(27, sz.n, -2, 2), trSeq(28, sz.n, -1, 1)
				dG, dU, dDy := trUp(t, h, gate), trUp(t, h, up), trUp(t, h, dy)
				dDg, dDu := trZeros(t, h, sz.n*4), trZeros(t, h, sz.n*4)
				trRun(t, h, "glu_bwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dG, dU, dDy, dDg, dDu}, int32(sz.n), int32(kind))
				wantG, wantU := make([]float64, sz.n), make([]float64, sz.n)
				for i := range gate {
					g := float64(gate[i])
					wantG[i] = float64(dy[i]) * float64(up[i]) * trActGrad(g, kind)
					wantU[i] = float64(dy[i]) * trAct(g, kind)
				}
				trNear(t, h.DownloadFloats(t, dDg, sz.n), wantG, 1e-5, 1e-5, name+"/dgate")
				trNear(t, h.DownloadFloats(t, dDu, sz.n), wantU, 1e-5, 1e-5, name+"/dup")
			})
		}
	}
}

func TestSoftcapFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			const capVal = 5.0
			x := trSeq(31, sz.n, -40, 40)
			dX, dY := trUp(t, h, x), trZeros(t, h, sz.n*4)
			trRun(t, h, "softcap_fwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dY}, int32(sz.n), float32(capVal))
			want := make([]float64, sz.n)
			for i, v := range x {
				want[i] = capVal * math.Tanh(float64(v)/capVal)
			}
			trNear(t, h.DownloadFloats(t, dY, sz.n), want, 1e-5, 1e-5, "softcap")
		})
	}
}

func TestSoftcapBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			const capVal = 5.0
			x, dy := trSeq(32, sz.n, -40, 40), trSeq(33, sz.n, -1, 1)
			y := make([]float32, sz.n)
			for i, v := range x {
				y[i] = float32(capVal * math.Tanh(float64(v)/capVal))
			}
			dYf, dDy, dDx := trUp(t, h, y), trUp(t, h, dy), trZeros(t, h, sz.n*4)
			trRun(t, h, "softcap_bwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dYf, dDy, dDx}, int32(sz.n), float32(capVal))
			want := make([]float64, sz.n)
			for i := range x {
				th := math.Tanh(float64(x[i]) / capVal)
				want[i] = float64(dy[i]) * (1 - th*th)
			}
			trNear(t, h.DownloadFloats(t, dDx, sz.n), want, 1e-5, 1e-5, "softcap bwd")
		})
	}
}

func TestMulFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			a, b := trSeq(34, sz.n, -2, 2), trSeq(35, sz.n, -2, 2)
			dA, dB, dY := trUp(t, h, a), trUp(t, h, b), trZeros(t, h, sz.n*4)
			trRun(t, h, "mul_fwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dA, dB, dY}, int32(sz.n))
			want := make([]float64, sz.n)
			for i := range a {
				want[i] = float64(a[i]) * float64(b[i])
			}
			trNear(t, h.DownloadFloats(t, dY, sz.n), want, 1e-6, 1e-6, "mul")
		})
	}
}

func TestMulBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			a, b, dy := trSeq(36, sz.n, -2, 2), trSeq(37, sz.n, -2, 2), trSeq(38, sz.n, -1, 1)
			dA, dB, dDy := trUp(t, h, a), trUp(t, h, b), trUp(t, h, dy)
			dDa, dDb := trZeros(t, h, sz.n*4), trZeros(t, h, sz.n*4)
			trRun(t, h, "mul_bwd_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dA, dB, dDy, dDa, dDb}, int32(sz.n))
			wantA, wantB := make([]float64, sz.n), make([]float64, sz.n)
			for i := range a {
				wantA[i] = float64(dy[i]) * float64(b[i])
				wantB[i] = float64(dy[i]) * float64(a[i])
			}
			trNear(t, h.DownloadFloats(t, dDa, sz.n), wantA, 1e-6, 1e-6, "da")
			trNear(t, h.DownloadFloats(t, dDb, sz.n), wantB, 1e-6, 1e-6, "db")
		})
	}
}

func TestTscaleKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			x := trSeq(39, sz.n, -2, 2)
			dX, dY := trUp(t, h, x), trZeros(t, h, sz.n*4)
			trRun(t, h, "scale_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dY}, int32(sz.n), float32(-0.75))
			want := make([]float64, sz.n)
			for i := range x {
				want[i] = float64(x[i]) * -0.75
			}
			trNear(t, h.DownloadFloats(t, dY, sz.n), want, 1e-6, 1e-6, "tscale")
		})
	}
	t.Run("InPlace", func(t *testing.T) {
		x := trSeq(40, 64, -2, 2)
		dX := trUp(t, h, x)
		trRun(t, h, "scale_kernel", trG1(64), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dX}, int32(64), float32(2))
		want := make([]float64, 64)
		for i := range x {
			want[i] = float64(x[i]) * 2
		}
		trNear(t, h.DownloadFloats(t, dX, 64), want, 1e-6, 1e-6, "tscale in place")
	})
}

func TestAddKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			a, b := trSeq(41, sz.n, -2, 2), trSeq(42, sz.n, -2, 2)
			dA, dB, dY := trUp(t, h, a), trUp(t, h, b), trZeros(t, h, sz.n*4)
			trRun(t, h, "add_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dA, dB, dY}, int32(sz.n))
			want := make([]float64, sz.n)
			for i := range a {
				want[i] = float64(a[i]) + float64(b[i])
			}
			trNear(t, h.DownloadFloats(t, dY, sz.n), want, 1e-6, 1e-6, "add")
		})
	}
}

func TestAddInplaceKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			dst, src := trSeq(43, sz.n, -2, 2), trSeq(44, sz.n, -2, 2)
			dD, dS := trUp(t, h, dst), trUp(t, h, src)
			trRun(t, h, "add_scaled_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dD, dS, dD}, int32(sz.n), float32(1))
			want := make([]float64, sz.n)
			for i := range dst {
				want[i] = float64(dst[i]) + float64(src[i])
			}
			trNear(t, h.DownloadFloats(t, dD, sz.n), want, 1e-6, 1e-6, "add_scaled in place")
		})
	}
}

func TestFillKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			dX := trUp(t, h, trSeq(45, sz.n+4, -2, 2))
			trRun(t, h, "fill_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX}, int32(sz.n), float32(3.5))
			got := h.DownloadFloats(t, dX, sz.n+4)
			for i := 0; i < sz.n; i++ {
				require.Equal(t, float32(3.5), got[i], "index %d", i)
			}
		})
	}
	t.Run("LeavesTailUntouched", func(t *testing.T) {
		src := trSeq(46, 12, -2, 2)
		dX := trUp(t, h, src)
		trRun(t, h, "fill_kernel", trG1(8), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX}, int32(8), float32(1))
		got := h.DownloadFloats(t, dX, 12)
		require.Equal(t, src[8:], got[8:])
	})
}

var trSliceCases = []struct {
	name                   string
	rows, xcols, start, ln int
}{{"Middle", 5, 13, 3, 6}, {"FirstColumns", 4, 8, 0, 3}, {"LastColumns", 4, 8, 5, 3}}

func TestSliceColsFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trSliceCases {
		t.Run(tc.name, func(t *testing.T) {
			x := trSeq(51, tc.rows*tc.xcols, -2, 2)
			n := tc.rows * tc.ln
			dX, dY := trUp(t, h, x), trZeros(t, h, n*4)
			trRun(t, h, "slice_cols_fwd_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dY},
				int32(tc.rows), int32(tc.xcols), int32(tc.start), int32(tc.ln))
			want := make([]float64, n)
			for r := 0; r < tc.rows; r++ {
				for c := 0; c < tc.ln; c++ {
					want[r*tc.ln+c] = float64(x[r*tc.xcols+tc.start+c])
				}
			}
			trNear(t, h.DownloadFloats(t, dY, n), want, 0, 0, tc.name)
		})
	}
}

func TestSliceColsBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trSliceCases {
		t.Run(tc.name, func(t *testing.T) {
			dy := trSeq(52, tc.rows*tc.ln, -2, 2)
			n := tc.rows * tc.xcols
			dDy, dDx := trUp(t, h, dy), trUp(t, h, trSeq(53, n, 5, 6))
			trRun(t, h, "slice_cols_bwd_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dDy, dDx},
				int32(tc.rows), int32(tc.xcols), int32(tc.start), int32(tc.ln))
			want := make([]float64, n)
			for r := 0; r < tc.rows; r++ {
				for c := 0; c < tc.ln; c++ {
					want[r*tc.xcols+tc.start+c] = float64(dy[r*tc.ln+c])
				}
			}
			trNear(t, h.DownloadFloats(t, dDx, n), want, 0, 0, tc.name)
		})
	}
}

var trHeadSliceCases = []struct {
	name                             string
	rows, nheads, stride, offset, ln int
}{{"Middle", 3, 4, 10, 2, 5}, {"HeadStart", 2, 3, 8, 0, 4}, {"HeadEnd", 2, 3, 8, 4, 4}}

func TestHeadSliceFwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trHeadSliceCases {
		t.Run(tc.name, func(t *testing.T) {
			x := trSeq(54, tc.rows*tc.nheads*tc.stride, -2, 2)
			n := tc.rows * tc.nheads * tc.ln
			dX, dY := trUp(t, h, x), trZeros(t, h, n*4)
			trRun(t, h, "head_slice_fwd_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dX, dY},
				int32(tc.rows), int32(tc.nheads), int32(tc.stride), int32(tc.offset), int32(tc.ln))
			want := make([]float64, n)
			for r := 0; r < tc.rows; r++ {
				for hd := 0; hd < tc.nheads; hd++ {
					for j := 0; j < tc.ln; j++ {
						want[(r*tc.nheads+hd)*tc.ln+j] = float64(x[(r*tc.nheads+hd)*tc.stride+tc.offset+j])
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dY, n), want, 0, 0, tc.name)
		})
	}
}

func TestHeadSliceBwdKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trHeadSliceCases {
		t.Run(tc.name, func(t *testing.T) {
			dy := trSeq(55, tc.rows*tc.nheads*tc.ln, -2, 2)
			n := tc.rows * tc.nheads * tc.stride
			dDy, dDx := trUp(t, h, dy), trUp(t, h, trSeq(56, n, 5, 6))
			trRun(t, h, "head_slice_bwd_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dDy, dDx},
				int32(tc.rows), int32(tc.nheads), int32(tc.stride), int32(tc.offset), int32(tc.ln))
			want := make([]float64, n)
			for r := 0; r < tc.rows; r++ {
				for hd := 0; hd < tc.nheads; hd++ {
					for j := 0; j < tc.ln; j++ {
						want[(r*tc.nheads+hd)*tc.stride+tc.offset+j] = float64(dy[(r*tc.nheads+hd)*tc.ln+j])
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dDx, n), want, 0, 0, tc.name)
		})
	}
}

func TestAxpyKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, sz := range trEWSizes {
		t.Run(sz.name, func(t *testing.T) {
			dst, src := trSeq(57, sz.n, -2, 2), trSeq(58, sz.n, -2, 2)
			dD, dS := trUp(t, h, dst), trUp(t, h, src)
			trRun(t, h, "add_scaled_kernel", trG1(sz.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dD, dS, dD}, int32(sz.n), float32(0.3))
			want := make([]float64, sz.n)
			for i := range dst {
				want[i] = float64(dst[i]) + 0.3*float64(src[i])
			}
			trNear(t, h.DownloadFloats(t, dD, sz.n), want, 1e-6, 1e-6, "axpy")
		})
	}
}

func TestBiasAddRowsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name       string
		rows, cols int
	}{{"Wide", 5, 37}, {"SingleRow", 1, 9}, {"SingleColumn", 7, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.rows * tc.cols
			y, b := trSeq(59, n, -2, 2), trSeq(60, tc.cols, -2, 2)
			dY, dB := trUp(t, h, y), trUp(t, h, b)
			trRun(t, h, "bias_add_rows_kernel", trG1(n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dY, dB}, int32(tc.rows), int32(tc.cols))
			want := make([]float64, n)
			for i := range y {
				want[i] = float64(y[i]) + float64(b[i%tc.cols])
			}
			trNear(t, h.DownloadFloats(t, dY, n), want, 1e-6, 1e-6, tc.name)
		})
	}
}

func TestColsumAccKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name       string
		rows, cols int
	}{{"Wide", 9, 300}, {"SingleRow", 1, 20}, {"SingleColumn", 7, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			dy, g := trSeq(61, tc.rows*tc.cols, -2, 2), trSeq(62, tc.cols, -2, 2)
			dDy, dG := trUp(t, h, dy), trUp(t, h, g)
			trRun(t, h, "colsum_acc_kernel", trG1(tc.cols), [3]uint32{256, 1, 1}, []backend.DevicePtr{dDy, dG}, int32(tc.rows), int32(tc.cols))
			want := make([]float64, tc.cols)
			for c := range want {
				want[c] = float64(g[c])
				for r := 0; r < tc.rows; r++ {
					want[c] += float64(dy[r*tc.cols+c])
				}
			}
			trNear(t, h.DownloadFloats(t, dG, tc.cols), want, 1e-5, 1e-5, tc.name)
		})
	}
}

func TestCopyColsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name                     string
		rows, n, dstCols, dstOff int
	}{{"Middle", 4, 5, 13, 4}, {"Start", 3, 4, 9, 0}, {"End", 3, 4, 9, 5}} {
		t.Run(tc.name, func(t *testing.T) {
			src := trSeq(63, tc.rows*tc.n, -2, 2)
			dstInit := trSeq(64, tc.rows*tc.dstCols, 5, 6)
			dS, dD := trUp(t, h, src), trUp(t, h, dstInit)
			trRun(t, h, "copy_cols_kernel", trG1(tc.rows*tc.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dS, dD},
				int32(tc.rows), int32(tc.n), int32(tc.dstCols), int32(tc.dstOff))
			want := make([]float64, len(dstInit))
			for i, v := range dstInit {
				want[i] = float64(v)
			}
			for r := 0; r < tc.rows; r++ {
				for c := 0; c < tc.n; c++ {
					want[r*tc.dstCols+tc.dstOff+c] = float64(src[r*tc.n+c])
				}
			}
			trNear(t, h.DownloadFloats(t, dD, len(want)), want, 0, 0, tc.name)
		})
	}
}

func TestGatherRowsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Permuted", func(t *testing.T) {
		const srcRows, cols = 8, 6
		idx := []float32{5, 0, 7, 2}
		src := trSeq(65, srcRows*cols, -2, 2)
		dS, dI, dD := trUp(t, h, src), trUp(t, h, idx), trZeros(t, h, len(idx)*cols*4)
		trRun(t, h, "gather_rows_kernel", trG1(len(idx)*cols), [3]uint32{256, 1, 1}, []backend.DevicePtr{dS, dI, dD}, int32(len(idx)), int32(cols))
		want := make([]float64, len(idx)*cols)
		for i, r := range idx {
			for c := 0; c < cols; c++ {
				want[i*cols+c] = float64(src[int(r)*cols+c])
			}
		}
		trNear(t, h.DownloadFloats(t, dD, len(want)), want, 0, 0, "gather")
	})
	t.Run("RepeatedIndex", func(t *testing.T) {
		const cols = 5
		idx := []float32{1, 1, 1}
		src := trSeq(66, 3*cols, -2, 2)
		dS, dI, dD := trUp(t, h, src), trUp(t, h, idx), trZeros(t, h, len(idx)*cols*4)
		trRun(t, h, "gather_rows_kernel", trG1(len(idx)*cols), [3]uint32{256, 1, 1}, []backend.DevicePtr{dS, dI, dD}, int32(len(idx)), int32(cols))
		got := h.DownloadFloats(t, dD, len(idx)*cols)
		for i := range idx {
			require.Equal(t, src[cols:2*cols], got[i*cols:(i+1)*cols])
		}
	})
}

func TestScatterRowsKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Permuted", func(t *testing.T) {
		const dstRows, cols = 8, 6
		idx := []float32{5, 0, 7, 2}
		src := trSeq(67, len(idx)*cols, -2, 2)
		init := trSeq(68, dstRows*cols, 5, 6)
		dS, dI, dD := trUp(t, h, src), trUp(t, h, idx), trUp(t, h, init)
		trRun(t, h, "scatter_rows_kernel", trG1(len(idx)*cols), [3]uint32{256, 1, 1}, []backend.DevicePtr{dS, dI, dD}, int32(len(idx)), int32(cols))
		want := make([]float64, len(init))
		for i, v := range init {
			want[i] = float64(v)
		}
		for i, r := range idx {
			for c := 0; c < cols; c++ {
				want[int(r)*cols+c] = float64(src[i*cols+c])
			}
		}
		trNear(t, h.DownloadFloats(t, dD, len(want)), want, 0, 0, "scatter")
	})
}

func TestScatterAddRowsScaledKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Weighted", func(t *testing.T) {
		const dstRows, cols = 8, 6
		idx := []float32{5, 0, 7, 2}
		w := []float32{0.5, -1, 2, 0.25}
		src := trSeq(69, len(idx)*cols, -2, 2)
		init := trSeq(70, dstRows*cols, -1, 1)
		dS, dI, dW, dD := trUp(t, h, src), trUp(t, h, idx), trUp(t, h, w), trUp(t, h, init)
		trRun(t, h, "scatter_add_rows_scaled_kernel", trG1(len(idx)*cols), [3]uint32{256, 1, 1}, []backend.DevicePtr{dS, dI, dW, dD}, int32(len(idx)), int32(cols))
		want := make([]float64, len(init))
		for i, v := range init {
			want[i] = float64(v)
		}
		for i, r := range idx {
			for c := 0; c < cols; c++ {
				want[int(r)*cols+c] += float64(w[i]) * float64(src[i*cols+c])
			}
		}
		trNear(t, h.DownloadFloats(t, dD, len(want)), want, 1e-6, 1e-6, "scatter add")
	})
}

func TestRowdotKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name    string
		n, cols int
	}{{"Rows", 300, 7}, {"SingleRow", 1, 33}, {"SingleColumn", 9, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			a, b := trSeq(71, tc.n*tc.cols, -2, 2), trSeq(72, tc.n*tc.cols, -2, 2)
			dA, dB, dO := trUp(t, h, a), trUp(t, h, b), trZeros(t, h, tc.n*4)
			trRun(t, h, "rowdot_kernel", trG1(tc.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dA, dB, dO}, int32(tc.n), int32(tc.cols))
			want := make([]float64, tc.n)
			for r := range want {
				for c := 0; c < tc.cols; c++ {
					want[r] += float64(a[r*tc.cols+c]) * float64(b[r*tc.cols+c])
				}
			}
			trNear(t, h.DownloadFloats(t, dO, tc.n), want, 1e-5, 1e-5, tc.name)
		})
	}
}
