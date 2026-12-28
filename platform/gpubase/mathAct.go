package gpubase

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// HalfGemmVendor is implemented by a BLASVendor whose library offers GemmEx on fp16 operands (hipBLAS / cuBLAS): C[m,n] =
// A[m,k] . W[n,k]^T, fp32 accumulation, C fp32 (out32) or fp16. A negative result means "library unavailable".
type HalfGemmVendor interface {
	GemmEx16(handle uintptr, a, w, c uintptr, m, n, k int, out32 bool) int
}

func (e *MathEngineBase) ActivationDType() backend.DType { return backend.DTYPE_F16 }

func (e *MathEngineBase) actLaunch(ctx backend.DriverContext, name backend.KernelName, grid, block [3]int, args ...any) error {
	fn := e.getKernel(string(name))
	if fn == nil {
		return fmt.Errorf("%s not loaded (rebuild the platform kernel library)", name)
	}
	return e.Driver.LaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, ctx.Stream, args...)
}

func (e *MathEngineBase) CastToAct(ctx backend.DriverContext, in, out backend.DevicePtr, n int, scale float32) error {
	if n <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_CAST_F32_F16, [3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, in, out, uint64(n), scale)
}

func (e *MathEngineBase) RMSNormToAct(ctx backend.DriverContext, in, gamma, out backend.DevicePtr, rows, dim int, eps float32) error {
	if rows <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_RMSNORM_F16, [3]int{rows, 1, 1}, [3]int{256, 1, 1}, in, gamma, out, intconv.To[int32](dim), eps)
}

func (e *MathEngineBase) RMSNormAddToAct(ctx backend.DriverContext, in, gamma, resid, out backend.DevicePtr, rows, dim int, eps, outScale float32) error {
	if rows <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_RMSNORM_ADD_F16, [3]int{rows, 1, 1}, [3]int{256, 1, 1}, in, gamma, resid, out, intconv.To[int32](dim), eps, outScale)
}

func (e *MathEngineBase) RoPEInvFreq(ctx backend.DriverContext, out backend.DevicePtr, headDim int, theta float32) error {
	return e.actLaunch(ctx, backend.KERNEL_ROPE_INVFREQ, [3]int{1, 1, 1}, [3]int{max(headDim/2, 1), 1, 1}, out, intconv.To[int32](headDim), theta)
}

func (e *MathEngineBase) QKVPrep(ctx backend.DriverContext, qkv, qGamma, kGamma, pos, invFreq backend.DevicePtr, tokens, nHeads, nKVHeads, headDim int, eps float32) error {
	if tokens <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_QKV_PREP_F16, [3]int{tokens * (nHeads + 2*nKVHeads), 1, 1}, [3]int{headDim / 2, 1, 1},
		qkv, qGamma, kGamma, pos, invFreq, intconv.To[int32](nHeads), intconv.To[int32](nKVHeads), intconv.To[int32](headDim), eps)
}

func (e *MathEngineBase) GeGLUConcatAct(ctx backend.DriverContext, in, out backend.DevicePtr, rows, inter int) error {
	if rows <= 0 {
		return nil
	}
	if inter%8 != 0 {
		return fmt.Errorf("GeGLUConcatAct: inter %d is not a multiple of 8", inter)
	}
	total8 := rows * inter / 8
	return e.actLaunch(ctx, backend.KERNEL_GEGLU_CAT_F16, [3]int{(total8 + 255) / 256, 1, 1}, [3]int{256, 1, 1}, in, out, intconv.To[int32](inter), intconv.To[int32](total8))
}

func (e *MathEngineBase) GeGLUAct(ctx backend.DriverContext, a, b, out backend.DevicePtr, n int) error {
	if n <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_GEGLU_F16, [3]int{(n + 255) / 256, 1, 1}, [3]int{256, 1, 1}, a, b, out, intconv.To[int32](n))
}

func (e *MathEngineBase) VarlenAttentionAct(ctx backend.DriverContext, qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen backend.DevicePtr, tiles, nHeads, nKVHeads, headDim, window int) error {
	if tiles <= 0 {
		return nil
	}
	var grid, block [3]int
	if e.Vendor.Label() == "CUDA" {
		if headDim%32 != 0 || headDim > 512 {
			return fmt.Errorf("VarlenAttentionAct: CUDA needs head dims that are multiples of 32 and <= 512, got %d", headDim)
		}
		grid, block = [3]int{tiles, nHeads, 1}, [3]int{128, 1, 1}
	} else {
		if headDim > 512 || headDim < 1 {
			return fmt.Errorf("VarlenAttentionAct: ROCm supports head dims up to 512, got %d", headDim)
		}
		if (headDim == 256 || headDim == 512) && e.getKernel(backend.KERNEL_VARLEN_ATTENTION_WMMA_F16) != nil {
			// gfx12 / wave32: WMMA flash attention
			return e.actLaunch(ctx, backend.KERNEL_VARLEN_ATTENTION_WMMA_F16, [3]int{tiles, nHeads, headDim / 256}, [3]int{32, 1, 1}, qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen,
				intconv.To[int32](nHeads), intconv.To[int32](nKVHeads), int32(headDim), intconv.To[int32](window))
		}
		// every other architecture (and a wave64 build): one 256-thread block per (tile, head)
		grid, block = [3]int{tiles, nHeads, 1}, [3]int{256, 1, 1}
	}
	return e.actLaunch(ctx, backend.KERNEL_VARLEN_ATTENTION_F16, grid, block, qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen,
		intconv.To[int32](nHeads), intconv.To[int32](nKVHeads), intconv.To[int32](headDim), intconv.To[int32](window))
}

func (e *MathEngineBase) GemmAct(ctx backend.DriverContext, a, w, out backend.DevicePtr, m, n, k int, out32 bool) error {
	if m <= 0 || n <= 0 {
		return nil
	}
	if hv, ok := e.Vendor.(HalfGemmVendor); ok && e.BlasHandle != 0 {
		if c, ok := e.Driver.(interface{ EnsureCurrent() func() }); ok {
			defer c.EnsureCurrent()() // the BLAS library needs the device current on the calling OS thread
		}
		var sh uintptr
		if ctx.Stream != nil {
			sh = ctx.Stream.Handle()
		}
		if res := e.Vendor.SetStream(e.BlasHandle, sh); res != 0 {
			return fmt.Errorf("%s set stream failed: code %d", e.Vendor.Label(), res)
		}
		if res := hv.GemmEx16(e.BlasHandle, a.Uintptr(), w.Uintptr(), out.Uintptr(), m, n, k, out32); res >= 0 {
			if res != 0 {
				return fmt.Errorf("%s GemmEx m=%d n=%d k=%d failed: status %d", e.Vendor.Label(), m, n, k, res)
			}
			return nil
		}
	}
	// no vendor library on this machine: the platform's own tiled kernel
	o := int32(0)
	if out32 {
		o = 1
	}
	if e.getKernel(backend.KERNEL_GEMM_WMMA_F16) != nil && k%16 == 0 {
		// gfx12 / wave32: 64x64 tiles on the WMMA matrix units, 4 waves
		return e.actLaunch(ctx, backend.KERNEL_GEMM_WMMA_F16, [3]int{(n + 63) / 64, (m + 63) / 64, 1}, [3]int{128, 1, 1}, a, w, out, intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), o)
	}
	// every other architecture, CUDA without cuBLAS, shapes the matrix-unit kernel cannot take: the portable tiled kernel (any m, n, k)
	return e.actLaunch(ctx, backend.KERNEL_GEMM_F16, [3]int{(n + 63) / 64, (m + 63) / 64, 1}, [3]int{256, 1, 1}, a, w, out, intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), o)
}

func (e *MathEngineBase) EmbeddingLookupScaled(ctx backend.DriverContext, ids, table, out backend.DevicePtr, rows, dim int, scale float32) error {
	if rows <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_EMBEDDING_LOOKUP_SCALED, [3]int{rows, 1, 1}, [3]int{256, 1, 1}, ids, table, out, intconv.To[int32](dim), scale)
}

func (e *MathEngineBase) SegmentMeanPool(ctx backend.DriverContext, x, seqStart, seqLen, out backend.DevicePtr, nSeq, dim int) error {
	if nSeq <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_SEGMENT_MEAN_POOL, [3]int{nSeq, 1, 1}, [3]int{256, 1, 1}, x, seqStart, seqLen, out, intconv.To[int32](dim))
}

func (e *MathEngineBase) SegmentMatMul(ctx backend.DriverContext, a, w, out, seqLen backend.DevicePtr, nSeq, n, k int) error {
	if nSeq <= 0 {
		return nil
	}
	if k > 2048 {
		return fmt.Errorf("SegmentMatMul: k %d exceeds 2048", k)
	}
	return e.actLaunch(ctx, backend.KERNEL_GEMM_SEGMENT, [3]int{(n + 255) / 256, nSeq, 1}, [3]int{256, 1, 1}, a, w, out, seqLen, intconv.To[int32](n), intconv.To[int32](k))
}

func (e *MathEngineBase) L2NormRows(ctx backend.DriverContext, x backend.DevicePtr, rows, dim int) error {
	if rows <= 0 {
		return nil
	}
	return e.actLaunch(ctx, backend.KERNEL_L2NORM_ROWS, [3]int{rows, 1, 1}, [3]int{256, 1, 1}, x, intconv.To[int32](dim))
}
