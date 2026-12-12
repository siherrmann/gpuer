//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathAct.go: the activation-dtype ops of backend.actOps on Metal (fp16 activations); kernels in shaders/act.metal, launch
// geometry from the former private EmbeddingGemma path. UNTESTED ON HARDWARE.

func (e *MathEngine) ActivationDType() backend.DType { return backend.DTYPE_F16 }

// actDispatch launches name with an explicit threadgroup count (grid) and threadgroup size (block).
func (e *MathEngine) actDispatch(ctx backend.DriverContext, name backend.KernelName, grid, block [3]int, buffers []backend.DevicePtr, args []any) error {
	if grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 {
		return nil
	}
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(string(name))
	if ps == 0 {
		return fmt.Errorf("%s not found in the Metal library", name)
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32(grid[0]), uint32(grid[1]), uint32(grid[2])},
		[3]uint32{uint32(block[0]), uint32(block[1]), uint32(block[2])}, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) CastToAct(ctx backend.DriverContext, in, out backend.DevicePtr, n int, scale float32) error {
	return e.actDispatch(ctx, backend.KERNEL_CAST_F32_F16, [3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{in, out}, []any{uint64(n), scale})
}

func (e *MathEngine) RMSNormToAct(ctx backend.DriverContext, in, gamma, out backend.DevicePtr, rows, dim int, eps float32) error {
	return e.actDispatch(ctx, backend.KERNEL_RMSNORM_F16, [3]int{rows, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{in, gamma, out}, []any{int32(dim), eps})
}

func (e *MathEngine) RMSNormAddToAct(ctx backend.DriverContext, in, gamma, resid, out backend.DevicePtr, rows, dim int, eps, outScale float32) error {
	// out == nil binds nothing at buffer 3; the kernel tests for a null pointer.
	return e.actDispatch(ctx, backend.KERNEL_RMSNORM_ADD_F16, [3]int{rows, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{in, gamma, resid, out}, []any{int32(dim), eps, outScale})
}

func (e *MathEngine) RoPEInvFreq(ctx backend.DriverContext, out backend.DevicePtr, headDim int, theta float32) error {
	if headDim/2 > 1024 {
		return fmt.Errorf("RoPEInvFreq: headDim %d exceeds the single-threadgroup limit (2048)", headDim)
	}
	return e.actDispatch(ctx, backend.KERNEL_ROPE_INVFREQ, [3]int{1, 1, 1}, [3]int{max(headDim/2, 1), 1, 1},
		[]backend.DevicePtr{out}, []any{int32(headDim), theta})
}

func (e *MathEngine) QKVPrep(ctx backend.DriverContext, qkv, qGamma, kGamma, pos, invFreq backend.DevicePtr, tokens, nHeads, nKVHeads, headDim int, eps float32) error {
	if headDim%2 != 0 || headDim/2 > 1024 {
		return fmt.Errorf("QKVPrep: unsupported headDim %d", headDim)
	}
	return e.actDispatch(ctx, backend.KERNEL_QKV_PREP_F16, [3]int{tokens * (nHeads + 2*nKVHeads), 1, 1}, [3]int{headDim / 2, 1, 1},
		[]backend.DevicePtr{qkv, qGamma, kGamma, pos, invFreq}, []any{int32(nHeads), int32(nKVHeads), int32(headDim), eps})
}

func (e *MathEngine) GeGLUConcatAct(ctx backend.DriverContext, in, out backend.DevicePtr, rows, inter int) error {
	if inter%8 != 0 {
		return fmt.Errorf("GeGLUConcatAct: inter %d is not a multiple of 8", inter)
	}
	total8 := rows * inter / 8
	return e.actDispatch(ctx, backend.KERNEL_GEGLU_CAT_F16, [3]int{(total8 + 255) / 256, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{in, out}, []any{int32(inter), int32(total8)})
}

func (e *MathEngine) GeGLUAct(ctx backend.DriverContext, a, b, out backend.DevicePtr, n int) error {
	return e.actDispatch(ctx, backend.KERNEL_GEGLU_F16, [3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{a, b, out}, []any{int32(n)})
}

func (e *MathEngine) VarlenAttentionAct(ctx backend.DriverContext, qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen backend.DevicePtr, tiles, nHeads, nKVHeads, headDim, window int) error {
	if headDim%32 != 0 || headDim > 512 {
		return fmt.Errorf("VarlenAttentionAct: metal attention needs head dims that are multiples of 32 and <= 512, got %d", headDim)
	}
	return e.actDispatch(ctx, backend.KERNEL_VARLEN_ATTENTION_F16, [3]int{tiles, nHeads, 1}, [3]int{128, 1, 1},
		[]backend.DevicePtr{qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen},
		[]any{int32(nHeads), int32(nKVHeads), int32(headDim), int32(window)})
}

func (e *MathEngine) GemmAct(ctx backend.DriverContext, a, w, out backend.DevicePtr, m, n, k int, out32 bool) error {
	var o32 int32
	if out32 {
		o32 = 1
	}
	if m%8 != 0 || n%8 != 0 || k%8 != 0 { // the simdgroup kernel works on 8x8 matrices: any other shape takes the portable tiled kernel
		return e.actDispatch(ctx, backend.KERNEL_GEMM_F16, [3]int{(n + 63) / 64, (m + 63) / 64, 1}, [3]int{256, 1, 1},
			[]backend.DevicePtr{a, w, out}, []any{int32(m), int32(n), int32(k), o32})
	}
	return e.actDispatch(ctx, backend.KERNEL_GEMM_WMMA_F16, [3]int{(n + 31) / 32, (m + 31) / 32, 1}, [3]int{128, 1, 1},
		[]backend.DevicePtr{a, w, out}, []any{int32(m), int32(n), int32(k), o32})
}

func (e *MathEngine) EmbeddingLookupScaled(ctx backend.DriverContext, ids, table, out backend.DevicePtr, rows, dim int, scale float32) error {
	return e.actDispatch(ctx, backend.KERNEL_EMBEDDING_LOOKUP_SCALED, [3]int{rows, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{ids, table, out}, []any{int32(dim), scale})
}

func (e *MathEngine) SegmentMeanPool(ctx backend.DriverContext, x, seqStart, seqLen, out backend.DevicePtr, nSeq, dim int) error {
	return e.actDispatch(ctx, backend.KERNEL_SEGMENT_MEAN_POOL, [3]int{nSeq, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{x, seqStart, seqLen, out}, []any{int32(dim)})
}

func (e *MathEngine) SegmentMatMul(ctx backend.DriverContext, a, w, out, seqLen backend.DevicePtr, nSeq, n, k int) error {
	if k > 2048 {
		return fmt.Errorf("SegmentMatMul: k %d exceeds the 2048 threadgroup staging of gemm_segment_kernel", k)
	}
	return e.actDispatch(ctx, backend.KERNEL_GEMM_SEGMENT, [3]int{(n + 255) / 256, nSeq, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{a, w, out, seqLen}, []any{int32(n), int32(k)})
}

func (e *MathEngine) L2NormRows(ctx backend.DriverContext, x backend.DevicePtr, rows, dim int) error {
	return e.actDispatch(ctx, backend.KERNEL_L2NORM_ROWS, [3]int{rows, 1, 1}, [3]int{256, 1, 1},
		[]backend.DevicePtr{x}, []any{int32(dim)})
}
