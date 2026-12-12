package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

type trHadCase struct {
	name               string
	rows, width, block int
	mode, perm         uint32
	bwd                bool
}

// trHadCases covers every block size in both directions with each sign mode, plus a grouped-head permutation.
func trHadCases(blocks []int) []trHadCase {
	var out []trHadCase
	for _, block := range blocks {
		for _, mode := range []uint32{0, 1, 2, 3} {
			for _, bwd := range []bool{false, true} {
				dir := "Forward"
				if bwd {
					dir = "Backward"
				}
				out = append(out, trHadCase{fmt.Sprintf("Block%d/Mode%d/%s", block, mode, dir), 3, 2 * block, block, mode, 0, bwd})
			}
		}
	}
	// perm packs hd | nk << 12 | rep << 22: 8 key heads width, 2 key heads, 2 value repeats = 32 columns
	perm := uint32(8 | 2<<12 | 2<<22)
	for _, bwd := range []bool{false, true} {
		dir := "Forward"
		if bwd {
			dir = "Backward"
		}
		out = append(out, trHadCase{"Permuted/" + dir, 3, 32, 32, 3, perm, bwd})
	}
	return out
}

func TestHadamardTrainKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	for _, tc := range trHadCases([]int{1, 2, 8, 32, 64, 256, 1024}) {
		t.Run(tc.name, func(t *testing.T) {
			in, signs, want := trHadInputs(tc)
			dIn, dOut, dSigns := trUp(t, h, in), trZeros(t, h, len(in)*4), trUp(t, h, signs)
			nb := tc.width / tc.block
			trRun(t, h, "hadamard_train_kernel", [3]uint32{uint32(tc.rows * nb), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dIn, dOut, dSigns},
				int32(tc.width), int32(tc.block), tc.mode, tc.perm, trFlag(tc.bwd))
			trNear(t, h.DownloadFloats(t, dOut, len(in)), want, 1e-4, 1e-4, tc.name)
		})
	}
}

func TestHadamardWaveKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	trNeedWaveKernels(t, h)

	for _, tc := range trHadCases([]int{32, 64, 128, 256, 512, 1024}) {
		t.Run(tc.name, func(t *testing.T) {
			in, signs, want := trHadInputs(tc)
			dIn, dOut, dSigns := trUp(t, h, in), trZeros(t, h, len(in)*4), trUp(t, h, signs)
			total := tc.rows * tc.width / tc.block
			trRun(t, h, "hadamard_train_wave_kernel", [3]uint32{uint32((total + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, []backend.DevicePtr{dIn, dOut, dSigns},
				int32(tc.width), int32(tc.block), tc.mode, tc.perm, trFlag(tc.bwd), int32(total))
			trNear(t, h.DownloadFloats(t, dOut, len(in)), want, 1e-4, 1e-4, tc.name)
		})
	}
}

func trHadInputs(tc trHadCase) (in, signs []float32, want []float64) {
	in = trSeq(151, tc.rows*tc.width, -2, 2)
	signs = make([]float32, tc.width)
	for i := range signs {
		signs[i] = 1
		if (i*7+3)%5 < 2 {
			signs[i] = -1
		}
	}
	return in, signs, trHadamardRef(in, signs, tc)
}

// trHadamardRef applies the normalised Walsh-Hadamard transform per block with the sign and permutation rules of hadamard_train_kernel.
func trHadamardRef(in, signs []float32, tc trHadCase) []float64 {
	src := func(k int) int {
		hd, nk, rep := int(tc.perm&0xfff), int(tc.perm>>12&0x3ff), int(tc.perm>>22&0x3ff)
		if tc.perm == 0 || hd <= 0 || nk <= 0 || rep <= 1 {
			return k
		}
		r2 := k / hd
		return k%hd + hd*(r2/rep+nk*(r2%rep))
	}
	out := make([]float64, len(in))
	nb := tc.width / tc.block
	for row := 0; row < tc.rows; row++ {
		for b := 0; b < nb; b++ {
			v := make([]float64, tc.block)
			for i := range v {
				k := b*tc.block + i
				if !tc.bwd {
					v[i] = float64(in[row*tc.width+src(k)])
					if tc.mode&1 != 0 {
						v[i] *= float64(signs[k])
					}
				} else {
					v[i] = float64(in[row*tc.width+k])
					if tc.mode&2 != 0 {
						v[i] *= float64(signs[k])
					}
				}
			}
			for step := 1; step < tc.block; step <<= 1 {
				for i := 0; i < tc.block; i += 2 * step {
					for j := i; j < i+step; j++ {
						v[j], v[j+step] = v[j]+v[j+step], v[j]-v[j+step]
					}
				}
			}
			for i := range v {
				k := b*tc.block + i
				g := v[i] / math.Sqrt(float64(tc.block))
				if !tc.bwd {
					if tc.mode&2 != 0 {
						g *= float64(signs[k])
					}
					out[row*tc.width+k] = g
				} else {
					if tc.mode&1 != 0 {
						g *= float64(signs[k])
					}
					out[row*tc.width+src(k)] = g
				}
			}
		}
	}
	return out
}
