package math

import (
	"fmt"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// Generic tensor-shape and row-wise kernels (nn.metal slice / transpose_permute,
// activation.metal softmax). Like the other CPU kernels these implement the whole
// dispatch and address memory from their scalar arguments only.

// overlapF32 reports whether the backing memory of x and y overlaps.
func overlapF32(x, y []float32) bool {
	if len(x) == 0 || len(y) == 0 {
		return false
	}
	xs := uintptr(unsafe.Pointer(&x[0])) // #nosec G103 -- only the address is read, for the alignment or overlap check
	ys := uintptr(unsafe.Pointer(&y[0])) // #nosec G103 -- only the address is read, for the alignment or overlap check
	return xs < ys+uintptr(len(y))*4 && ys < xs+uintptr(len(x))*4
}

// int4Arg reads argument i as a 4-element int32 vector, accepting a [4]int32,
// a []int32 (copied/zero-padded to 4), or a 16+ byte device buffer.
func int4Arg(a *kargs, i int) [4]int32 {
	var out [4]int32
	if i >= len(a.kc.Args) {
		a.fail(fmt.Errorf("kernel %s: int4 argument %d missing", a.kc.Name, i))
		return out
	}
	switch v := a.kc.Args[i].(type) {
	case [4]int32:
		return v
	case []int32:
		copy(out[:], v)
		return out
	case *cpu.DevicePtr:
		b := v.Bytes()
		if len(b) < 16 {
			a.fail(fmt.Errorf("kernel %s: int4 argument %d is a %d-byte buffer", a.kc.Name, i, len(b)))
			return out
		}
		return [4]int32(membytes.As[int32](b))
	}
	a.fail(fmt.Errorf("kernel %s: argument %d is %T, want an int4", a.kc.Name, i, a.kc.Args[i]))
	return out
}

func init() {
	regKernel(backend.KERNEL_SLICE, func(a *kargs) error {
		outer, inner, start, sl := nonNeg(a.n(2)), a.n(3), a.n(4), nonNeg(a.n(5))
		if a.err != nil {
			return a.err
		}
		if outer == 0 || sl == 0 {
			return nil
		}
		if start < 0 {
			return fmt.Errorf("slice_kernel: negative sliceStart %d", start)
		}
		in := f32N(a, 0, (outer-1)*inner+start+sl)
		out := f32N(a, 1, outer*sl)
		if a.err != nil {
			return a.err
		}
		if overlapF32(in, out) {
			for o := 0; o < outer; o++ {
				copy(out[o*sl:(o+1)*sl], in[o*inner+start:o*inner+start+sl])
			}
			return nil
		}
		parallelFor(outer, max(1, GRAIN_STREAM/sl), func(lo, hi int) {
			for o := lo; o < hi; o++ {
				copy(out[o*sl:(o+1)*sl], in[o*inner+start:o*inner+start+sl])
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_TRANSPOSE_PERMUTE, func(a *kargs) error {
		nd, total := a.n(2), nonNeg(a.n(3))
		inS, outS, perm := int4Arg(a, 4), int4Arg(a, 5), int4Arg(a, 6)
		if a.err != nil {
			return a.err
		}
		if nd < 1 || nd > 4 {
			return fmt.Errorf("transpose_permute_kernel: ndims %d out of range 1..4", nd)
		}
		if total == 0 {
			return nil
		}
		in, out := f32N(a, 0, total), f32N(a, 1, total)
		if a.err != nil {
			return a.err
		}
		var ext [4]int
		for d := 0; d < nd; d++ {
			if outS[d] <= 0 {
				return fmt.Errorf("transpose_permute_kernel: non-positive out stride %d", outS[d])
			}
			if d == 0 {
				ext[d] = total / int(outS[0])
			} else {
				ext[d] = int(outS[d-1] / outS[d]) // #nosec G602 -- d > 0 in this branch
			}
		}
		var step [4]int
		for d := 0; d < nd; d++ {
			if perm[d] < 0 || int(perm[d]) >= nd {
				return fmt.Errorf("transpose_permute_kernel: perm[%d]=%d out of range", d, perm[d])
			}
			step[d] = int(inS[perm[d]])
		}
		inner := ext[nd-1]
		if inner <= 0 {
			return nil
		}
		rows := total / inner
		iStep := step[nd-1]
		parallelFor(rows, max(1, GRAIN_STREAM/inner), func(lo, hi int) {
			for r := lo; r < hi; r++ {
				rem := r
				base := 0
				for d := nd - 2; d >= 0; d-- {
					c := rem % ext[d]
					rem /= ext[d]
					base += c * step[d]
				}
				dst := out[r*inner : (r+1)*inner]
				if iStep == 1 {
					copy(dst, in[base:base+inner])
					continue
				}
				for j := range dst {
					dst[j] = in[base+j*iStep]
				}
			}
		})
		return nil
	})

	regKernel(backend.KERNEL_SOFTMAX, func(a *kargs) error {
		return softmaxKernel(a, false)
	})
	regKernel(backend.KERNEL_SOFTMAX_CAUSAL, func(a *kargs) error {
		return softmaxKernel(a, true)
	})
}

func softmaxKernel(a *kargs, causal bool) error {
	rows, cols, scale := nonNeg(a.n(2)), nonNeg(a.n(3)), a.fl(4)
	rowOffset := 0
	if causal {
		rowOffset = a.n(5)
	}
	total := rows * cols
	in, out := f32N(a, 0, total), f32N(a, 1, total)
	if a.err != nil {
		return a.err
	}
	parallelFor(rows, max(1, K_GRAIN_TRANSC/max(cols, 1)), func(lo, hi int) {
		for r := lo; r < hi; r++ {
			src, dst := in[r*cols:(r+1)*cols], out[r*cols:(r+1)*cols]
			vis := cols
			if causal {
				vis = min(cols, max(0, rowOffset+r+1))
			}
			maxVal := float32(-1e30)
			for _, v := range src[:vis] {
				if s := v * scale; s > maxVal {
					maxVal = s
				}
			}
			sum := expShiftSumF32(dst, src[:vis], scale, maxVal)
			var inv float32
			if sum > 0 {
				inv = 1 / sum
			}
			for c := 0; c < vis; c++ {
				dst[c] *= inv
			}
			for c := vis; c < cols; c++ {
				dst[c] = 0
			}
		}
	})
	return nil
}
