package shaders

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestWmmaPeakKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trNeedWaveKernels(t, h)

	// the operand bit patterns are tiny bf16 values, so the sums underflow: the probe is checked for writing every thread slot, not for a value
	for _, iters := range []int{0, 3} {
		t.Run(fmt.Sprintf("Iters%d", iters), func(t *testing.T) {
			const blocks, threads = 3, 256
			sentinel := make([]float32, blocks*threads)
			for i := range sentinel {
				sentinel[i] = float32(math.NaN())
			}
			dOut := trUp(t, h, sentinel)
			trRun(t, h, "wmma_peak_kernel", [3]uint32{blocks, 1, 1}, [3]uint32{threads, 1, 1}, []backend.DevicePtr{dOut}, int32(iters))
			for i, v := range h.DownloadFloats(t, dOut, blocks*threads) {
				require.False(t, math.IsNaN(float64(v)) || math.IsInf(float64(v), 0), "slot %d not written with a finite value", i)
			}
		})
	}
}

func TestCvtF32Bf16Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name         string
		n, srcOffset int
	}{{"Multiple4Aligned", 64, 0}, {"Tail", 37, 0}, {"MisalignedSource", 40, 1}, {"Single", 1, 0}} {
		t.Run(tc.name, func(t *testing.T) {
			src := trSeq(301, tc.n+tc.srcOffset, -100, 100)
			dSrc := trUp(t, h, src)
			dDst := trZeros(t, h, tc.n*2+8)
			view := dSrc.Offset(int64(tc.srcOffset)*4, int64(tc.n)*4)
			trRun(t, h, "cast_f32_bf16_kernel", trG1(tc.n), [3]uint32{256, 1, 1}, []backend.DevicePtr{view, dDst}, uint64(tc.n))
			got := trDownU16(t, h, dDst, tc.n+4)
			for i := 0; i < tc.n; i++ {
				require.Equal(t, trBF16Bits(src[tc.srcOffset+i]), got[i], "index %d", i)
			}
			assert.Equal(t, []uint16{0, 0, 0, 0}, got[tc.n:], "nothing written past n")
		})
	}
}

func TestCvtF32Bf162dKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name                     string
		batch, rows, cols, ld, d int
	}{{"WideSourceRows", 2, 3, 8, 24, 8}, {"ColumnsNotMultipleOf4", 2, 3, 10, 16, 16}, {"SingleColumn", 1, 5, 1, 4, 8}} {
		t.Run(tc.name, func(t *testing.T) {
			sS, sD := tc.rows*tc.ld, tc.rows*tc.d
			src := trSeq(302, tc.batch*sS, -10, 10)
			dSrc, dDst := trUp(t, h, src), trZeros(t, h, tc.batch*sD*2)
			total := tc.batch * tc.rows * ((tc.cols + 3) / 4)
			trRun(t, h, "cast_f32_bf16_2d_kernel", trG1(total), [3]uint32{256, 1, 1}, []backend.DevicePtr{dSrc, dDst},
				int32(tc.batch), int32(tc.rows), int32(tc.cols), int32(tc.ld), int32(tc.d), uint64(sS), uint64(sD))
			got := trDownU16(t, h, dDst, tc.batch*sD)
			for z := 0; z < tc.batch; z++ {
				for r := 0; r < tc.rows; r++ {
					for c := 0; c < tc.d; c++ {
						want := uint16(0)
						if c < tc.cols {
							want = trBF16Bits(src[z*sS+r*tc.ld+c])
						}
						require.Equal(t, want, got[z*sD+r*tc.d+c], "z %d r %d c %d", z, r, c)
					}
				}
			}
		})
	}
}

func TestCvtF32Bf16P3Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name   string
		kmajor bool
		loMask int
	}{{"RowKLoMiddle", false, 2}, {"RowKLoLast", false, 4}, {"KMajorLoMiddle", true, 2}, {"KMajorLoLast", true, 4}, {"AllHi", false, 0}} {
		t.Run(tc.name, func(t *testing.T) {
			const batch, rows, cols, ld = 2, 5, 6, 8
			ldd, sD := 3*cols+2, 5*(3*cols+2)
			if tc.kmajor {
				ldd, sD = 8, 3*rows*8
			}
			sS := rows * ld
			src := trSeq(303, batch*sS, -10, 10)
			dSrc, dDst := trUp(t, h, src), trZeros(t, h, batch*sD*2)
			km := trFlag(tc.kmajor)
			trRun(t, h, "cast_f32_bf16_p3_kernel", trG1(batch*rows*cols), [3]uint32{256, 1, 1}, []backend.DevicePtr{dSrc, dDst},
				int32(batch), int32(rows), int32(cols), int32(ld), int32(ldd), uint64(sS), uint64(sD), km, int32(tc.loMask))
			got := trDownU16(t, h, dDst, batch*sD)
			for z := 0; z < batch; z++ {
				for r := 0; r < rows; r++ {
					for c := 0; c < cols; c++ {
						v := src[z*sS+r*ld+c]
						hi := trBF16Bits(v)
						lo := trBF16Bits(v - trBF16Val(hi))
						for g := 0; g < 3; g++ {
							want := hi
							if tc.loMask>>g&1 == 1 {
								want = lo
							}
							idx := z*sD + r*ldd + g*cols + c
							if tc.kmajor {
								idx = z*sD + (g*rows+r)*ldd + c
							}
							require.Equal(t, want, got[idx], "z %d r %d c %d g %d", z, r, c, g)
						}
					}
				}
			}
		})
	}
}

// trQuantFormat describes a quantised block layout: element count, bytes, f16 scale offsets and a decoder for one element.
type trQuantFormat struct {
	name        string
	quantType   int32
	elems, size int
	scaleAt     []int
	decode      func(b []byte, j int) float64
	exact       bool
}

func trHalfAt(b []byte, at int) float64 { return float64(trF16Val(uint16(b[at]) | uint16(b[at+1])<<8)) }

var trQuantFormats = []trQuantFormat{
	{"Q4_0", 0, 32, 18, []int{0}, func(b []byte, j int) float64 {
		v := b[2+j&15]
		nib := v & 15
		if j >= 16 {
			nib = v >> 4
		}
		return (float64(nib) - 8) * trHalfAt(b, 0)
	}, true},
	{"Q8_0", 1, 32, 34, []int{0}, func(b []byte, j int) float64 { return float64(int8(b[2+j])) * trHalfAt(b, 0) }, true},
	{"Q4_1", 33, 32, 20, []int{0, 2}, func(b []byte, j int) float64 {
		v := b[4+j&15]
		nib := v & 15
		if j >= 16 {
			nib = v >> 4
		}
		return float64(nib)*trHalfAt(b, 0) + trHalfAt(b, 2)
	}, false},
	{"PQ2_0", 142, 128, 34, []int{0}, func(b []byte, j int) float64 {
		return float64(int(b[2+j>>2]>>(uint(j&3)*2)&3)-1) * trHalfAt(b, 0)
	}, true},
	// The K-quant products (an f16 scale times a 6-bit sub-scale times the quant) need at most 25 bits, so f32 rounds them
	// once whatever the evaluation order: exact like the formats above.
	{"Q4_K", 12, 256, 144, []int{0, 2}, func(b []byte, j int) float64 { return float64(refQ4KWeight(b, j)) }, true},
	{"Q5_K", 13, 256, 176, []int{0, 2}, func(b []byte, j int) float64 {
		s, l := j/32, j%32
		sc, mn := scaleMinK4(s, b[4:16])
		q := int(b[48+(s/2)*32+l]>>(uint(s%2)*4)) & 0x0F
		q |= int(b[16+l]>>uint(s)&1) << 4
		return float64(q)*trHalfAt(b, 0)*float64(sc) - trHalfAt(b, 2)*float64(mn)
	}, true},
	{"Q6_K", 14, 256, 210, []int{208}, func(b []byte, j int) float64 { return float64(refQ6KWeight(b, j)) }, true},
}

func TestDequantBf16Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, f := range trQuantFormats {
		for _, padded := range []bool{false, true} {
			name := f.name + "/Compact"
			if padded {
				name = f.name + "/PaddedRows"
			}
			t.Run(name, func(t *testing.T) {
				rows, cols := 3, f.elems*2
				blocks := rows * cols / f.elems
				rng := rand.New(rand.NewSource(311))
				data := make([]byte, blocks*f.size)
				rng.Read(data)
				for b := 0; b < blocks; b++ {
					for _, at := range f.scaleAt {
						hb := trF16Bits(float32(rng.Float64()*2 - 1))
						data[b*f.size+at], data[b*f.size+at+1] = byte(hb), byte(hb>>8)
					}
				}
				ldd := cols
				if padded {
					ldd = cols + 8
				}
				n := rows * cols
				dIn, dOut := trUpBytes(t, h, data), trZeros(t, h, rows*ldd*2)
				trRun(t, h, "dequantize_to_bf16_kernel", trG1(n/8), [3]uint32{256, 1, 1}, []backend.DevicePtr{dIn, dOut}, uint64(n), f.quantType, int32(cols), int32(ldd))
				got := trDownU16(t, h, dOut, rows*ldd)
				for r := 0; r < rows; r++ {
					for c := 0; c < cols; c++ {
						e := r*cols + c
						want := f.decode(data[e/f.elems*f.size:], e%f.elems)
						g := float64(trBF16Val(got[r*ldd+c]))
						if f.exact {
							require.Equal(t, float64(trBF16Round(float32(want))), g, "row %d col %d", r, c)
						} else {
							require.InDelta(t, want, g, math.Abs(want)/100+1e-6, "row %d col %d", r, c)
						}
					}
				}
			})
		}
	}
	t.Run("PlainF32Copy", func(t *testing.T) {
		const rows, cols = 2, 16
		src := trSeq(312, rows*cols, -5, 5)
		dIn, dOut := trUp(t, h, src), trZeros(t, h, rows*cols*2)
		trRun(t, h, "dequantize_to_bf16_kernel", trG1(rows*cols/8), [3]uint32{256, 1, 1}, []backend.DevicePtr{dIn, dOut}, uint64(rows*cols), int32(-1), int32(cols), int32(cols))
		got := trDownU16(t, h, dOut, rows*cols)
		for i, v := range src {
			require.Equal(t, trBF16Bits(v), got[i], "index %d", i)
		}
	})
}

// trGemm2Op is one bf16 operand as stored: element (r, c) of batch z at [z*stride + r*ld + c].
type trGemm2Op struct {
	rowK     bool
	rows, ld int
	stride   int
	batches  int
	data     []float32
	bits     []uint16
	cols     int
}

func trGemm2Operand(seed int64, rowK bool, m, k, batches int) trGemm2Op {
	rows, cols := m, k
	if !rowK {
		rows, cols = k, m
	}
	ld := (cols + 7) &^ 7
	op := trGemm2Op{rowK: rowK, rows: rows, cols: cols, ld: ld, stride: rows * ld, batches: batches}
	op.data = trSeq(seed, batches*op.stride, -1, 1)
	op.bits = make([]uint16, len(op.data))
	for i, v := range op.data {
		op.bits[i] = trBF16Bits(v)
		op.data[i] = trBF16Val(op.bits[i])
	}
	return op
}

// at is the logical element (i, k) of an operand whose outer dimension is i (M or N) and reduction dimension is k.
func (o trGemm2Op) at(z, i, k int) float64 {
	if o.rowK {
		return float64(o.data[z*o.stride+i*o.ld+k])
	}
	return float64(o.data[z*o.stride+k*o.ld+i])
}

func trGemm2Cases(t *testing.T, kernel string, aRowK, bRowK bool) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name                 string
		m, n, k, batch, bdiv int
		accumulate           bool
		ksplit, kslice       int
	}{
		{"Plain", 150, 130, 44, 1, 1, false, 1, 44},
		{"Accumulate", 70, 90, 40, 1, 1, true, 1, 40},
		{"BatchedSharedB", 40, 50, 32, 3, 2, false, 1, 32},
		{"SplitK", 33, 37, 96, 1, 1, false, 2, 64},
		{"ManyTiles", 1100, 200, 72, 1, 1, false, 1, 72}, // > 8 M tiles on every platform: the swizzle's partial last group
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nb := (tc.batch + tc.bdiv - 1) / tc.bdiv
			a := trGemm2Operand(321, aRowK, tc.m, tc.k, tc.batch)
			b := trGemm2Operand(322, bRowK, tc.n, tc.k, nb)
			ldc, sC := tc.n, tc.m*tc.n
			c0 := trSeq(323, tc.batch*sC*tc.ksplit, -1, 1)
			sSplit := tc.batch * sC

			dA, dB, dC := trUpU16(t, h, a.bits), trUpU16(t, h, b.bits), trUp(t, h, c0)
			tile, threads := backend.Gemm2Tile(h.Driver.Name())
			tiles := ((tc.n + tile - 1) / tile) * ((tc.m + tile - 1) / tile)
			trRun(t, h, kernel, [3]uint32{uint32(tiles), uint32(tc.batch * tc.ksplit), 1}, [3]uint32{uint32(threads), 1, 1}, []backend.DevicePtr{dA, dB, dC},
				int32(tc.m), int32(tc.n), int32(tc.k), int32(a.ld), int32(b.ld), int32(ldc), trFlag(tc.accumulate),
				uint64(a.stride), uint64(b.stride), uint64(sC), int32(tc.bdiv), int32(tc.ksplit), int32(tc.kslice), uint64(sSplit))

			got := h.DownloadFloats(t, dC, len(c0))
			want := make([]float64, len(c0))
			for i, v := range c0 {
				want[i] = float64(v)
			}
			for p := 0; p < tc.ksplit; p++ {
				kLo, kHi := p*tc.kslice, min((p+1)*tc.kslice, tc.k)
				for z := 0; z < tc.batch; z++ {
					for m := 0; m < tc.m; m++ {
						for n := 0; n < tc.n; n++ {
							var s float64
							for k := kLo; k < kHi; k++ {
								s += a.at(z, m, k) * b.at(z/tc.bdiv, n, k)
							}
							idx := p*sSplit + z*sC + m*ldc + n
							if tc.accumulate {
								s += float64(c0[idx])
							}
							want[idx] = s
						}
					}
				}
			}
			trNear(t, got, want, 2e-3, 1e-3, tc.name)
		})
	}
}

func TestGemm2Bf16NtKernel(t *testing.T) { trGemm2Cases(t, "gemm_bf16_nt_kernel", true, true) }

func TestGemm2Bf16NnKernel(t *testing.T) { trGemm2Cases(t, "gemm_bf16_nn_kernel", true, false) }

func TestGemm2Bf16TnKernel(t *testing.T) { trGemm2Cases(t, "gemm_bf16_tn_kernel", false, false) }

func TestGemm2Bf16TtKernel(t *testing.T) { trGemm2Cases(t, "gemm_bf16_tt_kernel", false, true) }

func TestGemm2SplitkReduceKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range []struct {
		name       string
		accumulate bool
		ksplit     int
	}{{"Overwrite", false, 3}, {"Accumulate", true, 3}, {"SinglePartial", false, 1}} {
		t.Run(tc.name, func(t *testing.T) {
			const m, n, batch, ldw, ldc = 5, 7, 2, 8, 10
			sCw, sC := m*ldw, m*ldc
			sSplit := batch * sCw
			ws, c0 := trSeq(331, tc.ksplit*sSplit, -1, 1), trSeq(332, batch*sC, -1, 1)
			dW, dC := trUp(t, h, ws), trUp(t, h, c0)
			trRun(t, h, "gemm_splitk_reduce_kernel", trG1(batch*m*n), [3]uint32{256, 1, 1}, []backend.DevicePtr{dW, dC},
				int32(m), int32(n), int32(ldw), uint64(sCw), uint64(sSplit), int32(ldc), uint64(sC), trFlag(tc.accumulate), int32(tc.ksplit), int32(batch))
			want := make([]float64, len(c0))
			for i, v := range c0 {
				want[i] = float64(v)
			}
			for z := 0; z < batch; z++ {
				for r := 0; r < m; r++ {
					for c := 0; c < n; c++ {
						var s float64
						for p := 0; p < tc.ksplit; p++ {
							s += float64(ws[p*sSplit+z*sCw+r*ldw+c])
						}
						idx := z*sC + r*ldc + c
						if tc.accumulate {
							s += float64(c0[idx])
						}
						want[idx] = s
					}
				}
			}
			trNear(t, h.DownloadFloats(t, dC, len(want)), want, 1e-5, 1e-5, "C")
		})
	}
}
