package math

import (
	"fmt"
	stdmath "math"

	"github.com/siherrmann/gpuer/backend"
)

const (
	PQ_2_0_BLOCK_BYTES = 34 // fp16 scale + 128 2-bit codes per Prism pq2_0 block
)

// Prism PQ2_0 (ggml type 142) and the Hadamard activation transform of Hadamard-folded checkpoints.
// Reference: platform/rocm/shaders/hadamard.hip and kquant.hip (mg_gemv_pq2_0).

// dequantPQ2_0 dequantizes k elements of Prism PQ2_0 (ggml type 142) ternary
// Hadamard-folded data from row into out.
func dequantPQ2_0(row []byte, out []float32, k int) {
	for b := 0; b*128 < k; b++ {
		blk := row[b*PQ_2_0_BLOCK_BYTES:]
		d := blockScaleHalf(blk, 0)
		codes := blk[2:PQ_2_0_BLOCK_BYTES]
		n := k - b*128
		if n >= 128 {
			lut := [4]float32{-d, 0, d, 2 * d}
			o := out[b*128 : b*128+128]
			for i, c := range codes {
				q := o[4*i : 4*i+4 : 4*i+4]
				q[0], q[1], q[2], q[3] = lut[c&3], lut[c>>2&3], lut[c>>4&3], lut[c>>6]
			}
			continue
		}
		o := out[b*128 : b*128+n]
		for j := range o {
			o[j] = float32(int(codes[j>>2]>>(uint(j&3)*2))&3-1) * d
		}
	}
}

// hadamardRows applies an in-place-safe (unless permuted) fast
// Walsh-Hadamard transform of size block to each of nb=width/block segments
// of every row, with optional pre/post random sign flips (mode bits) and an
// optional index permutation (perm) for Hadamard-folded checkpoints.
func hadamardRows(in, out, signs []float32, rows, width, block int, mode, perm uint32) error {
	if block <= 0 || block&(block-1) != 0 || width < block || width%block != 0 {
		return fmt.Errorf("hadamard: bad geometry width=%d block=%d", width, block)
	}
	if len(in) < rows*width || len(out) < rows*width {
		return fmt.Errorf("hadamard: buffers hold %d/%d floats, need %d", len(in), len(out), rows*width)
	}
	if mode&3 != 0 && len(signs) < width {
		return fmt.Errorf("hadamard: signs hold %d floats, need %d", len(signs), width)
	}
	hd, nk, rep := int(perm&0xFFF), int((perm>>12)&0x3FF), int((perm>>22)&0x3FF)
	doPerm := perm != 0 && hd > 0 && nk > 0 && rep > 1
	if doPerm && &in[0] == &out[0] {
		return fmt.Errorf("hadamard: a permuted transform cannot run in place")
	}
	before, after := mode&1 != 0, mode&2 != 0
	scale := float32(1 / stdmath.Sqrt(float64(block)))
	nb := width / block
	parallelFor(rows*nb, 1, func(lo, hi int) {
		buf := make([]float32, block)
		for item := lo; item < hi; item++ {
			r, b := item/nb, item%nb
			src := in[r*width : (r+1)*width]
			dst := out[r*width : (r+1)*width]
			for i := 0; i < block; i++ {
				k := b*block + i
				s := k
				if doPerm {
					r2 := k / hd
					s = k%hd + hd*(r2/rep+nk*(r2%rep))
				}
				v := src[s]
				if before {
					v *= signs[k]
				}
				buf[i] = v
			}
			for h := 1; h < block; h <<= 1 {
				for i := 0; i < block; i += h << 1 {
					for j := i; j < i+h; j++ {
						x, y := buf[j], buf[j+h]
						buf[j], buf[j+h] = x+y, x-y
					}
				}
			}
			for i := 0; i < block; i++ {
				k := b*block + i
				v := buf[i] * scale
				if after {
					v *= signs[k]
				}
				dst[k] = v
			}
		}
	})
	return nil
}

func init() {
	regKernel(backend.KERNEL_HADAMARD_TRANSFORM, func(a *kargs) error {
		in, out, signs := a.f32(0), a.f32(1), a.f32(2)
		rows, width, block := a.n(3), a.n(4), a.n(5)
		mode, perm := a.un(6), a.un(7)
		if a.err != nil {
			return a.err
		}
		return hadamardRows(in, out, signs, rows, width, block, mode, perm)
	})
}
