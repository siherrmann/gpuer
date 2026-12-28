package gpubase

import (
	"errors"
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

// packedOps (backend.MathEngine) for the CUDA / ROCm platforms: GemmBiasAct, ConvertF32ToF16, DisentangledAttentionPacked,
// BiLSTMPacked, SpanHiddenPacked. Kernels: platform/{rocm,cuda}/shaders/packed.{hip,cu}.

func (e *MathEngineBase) GemmWeightType() backend.QuantType { return backend.QUANT_FP_16 }

// ConvertF32ToF16 is CastToAct without a scale: both are cast_f32_f16_kernel.
func (e *MathEngineBase) ConvertF32ToF16(ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
	return e.CastToAct(ctx, in, out, n, 1)
}

func (e *MathEngineBase) GemmBiasAct(ctx backend.DriverContext, a, w, bias, c backend.DevicePtr, m, k, n int, act backend.ActKind, wType backend.QuantType) error {
	if wType != backend.QUANT_FP_16 {
		return fmt.Errorf("GemmBiasAct: %s needs fp16 weights (ConvertF32ToF16), got type %v", e.Vendor.Label(), wType)
	}
	if m <= 0 || n <= 0 {
		return nil
	}
	hasBias := int32(1)
	if bias == nil {
		hasBias, bias = 0, c // never read
	}
	if rp, ok := e.Driver.(interface{ GEMMRowsPerBlock() int }); ok && rp.GEMMRowsPerBlock() >= 256 && k%32 == 0 {
		if fn := e.getKernel(backend.KERNEL_PACKED_GEMM_F16_WMMA); fn != nil { // gfx12 matrix units
			return e.Driver.LaunchKernel(fn, (n+127)/128, (m+127)/128, 1, 256, 1, 1, 0, ctx.Stream,
				a, w, bias, c, intconv.To[int32](m), intconv.To[int32](k), intconv.To[int32](n), int32(act), hasBias)
		}
	}
	fn := e.getKernel(backend.KERNEL_PACKED_GEMM_F16)
	if fn == nil {
		return errors.New("packed_gemm_f16 kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, (n+63)/64, (m+63)/64, 1, 256, 1, 1, 0, ctx.Stream,
		a, w, bias, c, intconv.To[int32](m), intconv.To[int32](k), intconv.To[int32](n), int32(act), hasBias)
}

func b2i(b bool) int32 {
	if b {
		return 1
	}
	return 0
}

func (e *MathEngineBase) DisentangledAttentionPacked(ctx backend.DriverContext, q, k, v, posKey, posQuery, out backend.DevicePtr, lay *backend.PackedLayout,
	nHeads, headDim, posEbdSize, positionBuckets, maxRelativePositions int, scale float32, useC2P, useP2C bool) error {
	hidden := nHeads * headDim
	// dynamic shared memory budget: 64 KB LDS on RDNA, 48 KB without opt-in on CUDA
	budget := 60000
	if e.Vendor.Label() == "CUDA" {
		budget = 48 * 1024
	}
	if tiled := e.getKernel(backend.KERNEL_PACKED_DEB_ATTN_TILED); tiled != nil && lay.Tiles != nil && headDim%4 == 0 && headDim <= 64 {
		if shm := ((16+32+94)*(headDim+4) + 16*lay.MaxLen + 16) * 4; shm <= budget {
			return e.Driver.LaunchKernel(tiled, lay.NTiles, nHeads, 1, 256, 1, 1, shm, ctx.Stream,
				q, k, v, posKey, posQuery, out, lay.Tiles, lay.TokStart, lay.TokLen,
				intconv.To[int32](hidden), intconv.To[int32](headDim), intconv.To[int32](posEbdSize), intconv.To[int32](positionBuckets), intconv.To[int32](maxRelativePositions), intconv.To[int32](lay.MaxLen),
				scale, b2i(useC2P), b2i(useP2C))
		}
	}
	wave := e.getKernel(backend.KERNEL_PACKED_DEB_ATTN_WAVE)
	if wave == nil {
		return errors.New("packed_deb_attn kernels not loaded")
	}
	if headDim < 1 || headDim > 128 {
		return fmt.Errorf("DisentangledAttentionPacked: head dim %d (the wave kernel serves 1 to 128)", headDim)
	}
	shm := (4*headDim + 4*lay.MaxLen) * 4
	if shm > budget {
		return fmt.Errorf("DisentangledAttentionPacked: sequence length %d needs %d bytes of shared memory", lay.MaxLen, shm)
	}
	return e.Driver.LaunchKernel(wave, (lay.T+3)/4, nHeads, 1, 128, 1, 1, shm, ctx.Stream,
		q, k, v, posKey, posQuery, out, lay.TokStart, lay.TokLen, intconv.To[int32](lay.T),
		intconv.To[int32](hidden), int32(headDim), intconv.To[int32](posEbdSize), intconv.To[int32](positionBuckets), intconv.To[int32](maxRelativePositions), intconv.To[int32](lay.MaxLen),
		scale, b2i(useC2P), b2i(useP2C))
}

func (e *MathEngineBase) BiLSTMPacked(ctx backend.DriverContext, gx, hhT, out, wordStart, wordLen backend.DevicePtr, nSeq, totalWords, hiddenDim, dirs int) error {
	if dirs != 1 && dirs != 2 {
		return fmt.Errorf("BiLSTMPacked: dirs %d (1 = forward only, 2 = bidirectional)", dirs)
	}
	fn := e.getKernel(backend.KERNEL_PACKED_BILSTM)
	if fn == nil {
		return errors.New("packed_bilstm kernel not loaded")
	}
	H := hiddenDim
	// sequences per block: as many as fit 48 KB of shared memory (S * 6H floats), at most 8
	S := max(1, min(49152/(6*H*4), 8))
	return e.Driver.LaunchKernel(fn, (nSeq+S-1)/S, dirs, 1, 512, 1, 1, S*6*H*4, ctx.Stream,
		gx, hhT, out, wordStart, wordLen, intconv.To[int32](nSeq), intconv.To[int32](H), intconv.To[int32](dirs*H), int32(S), intconv.To[int32](totalWords*4*H))
}

func (e *MathEngineBase) SpanHiddenPacked(ctx backend.DriverContext, a, b, bias, out, wordEnd backend.DevicePtr, nWords, maxWidth, mid int) error {
	fn := e.getKernel(backend.KERNEL_PACKED_SPAN_HIDDEN)
	if fn == nil {
		return errors.New("packed_span_hidden kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, nWords*maxWidth, 1, 1, 256, 1, 1, 0, ctx.Stream, a, b, bias, out, wordEnd, intconv.To[int32](maxWidth), intconv.To[int32](mid))
}

func (e *MathEngineBase) RelBiasAttentionPacked(ctx backend.DriverContext, q, k, v, bias, out backend.DevicePtr, lay *backend.PackedLayout,
	nHeads, headDim, maxDist int, scale float32) error {
	fn := e.getKernel(backend.KERNEL_PACKED_RELBIAS_ATTN_WAVE)
	if fn == nil {
		return errors.New("packed_relbias_attn kernel not loaded")
	}
	if headDim%32 != 0 || headDim > 128 {
		return fmt.Errorf("RelBiasAttentionPacked: head dim %d (needs a multiple of 32 up to 128)", headDim)
	}
	budget := 60000 // dynamic shared memory: 64 KB LDS on RDNA, 48 KB without opt-in on CUDA
	if e.Vendor.Label() == "CUDA" {
		budget = 48 * 1024
	}
	shm := (4*headDim + 4*lay.MaxLen) * 4
	if shm > budget {
		return fmt.Errorf("RelBiasAttentionPacked: sequence length %d needs %d bytes of shared memory", lay.MaxLen, shm)
	}
	return e.Driver.LaunchKernel(fn, (lay.T+3)/4, nHeads, 1, 128, 1, 1, shm, ctx.Stream,
		q, k, v, bias, out, lay.TokStart, lay.TokLen, intconv.To[int32](lay.T),
		intconv.To[int32](nHeads*headDim), intconv.To[int32](headDim), intconv.To[int32](nHeads), intconv.To[int32](maxDist), intconv.To[int32](lay.MaxLen), scale)
}

func (e *MathEngineBase) SpanNMS(ctx backend.DriverContext, probs, wordStart, wordLen, work, outSel, outScore backend.DevicePtr,
	nSeq, totalWords, maxWidth, nLabels int, threshold float32) error {
	fn := e.getKernel(backend.KERNEL_PACKED_SPAN_NMS)
	if fn == nil {
		return errors.New("packed_span_nms kernel not loaded")
	}
	if nSeq <= 0 || totalWords <= 0 {
		return nil
	}
	return e.Driver.LaunchKernel(fn, nSeq, 1, 1, 256, 1, 1, 0, ctx.Stream,
		probs, wordStart, wordLen, work, outSel, outScore, intconv.To[int32](maxWidth), intconv.To[int32](nLabels), intconv.To[int32](totalWords*maxWidth), threshold)
}

func (e *MathEngineBase) ThresholdCompact(ctx backend.DriverContext, vals, outIdx, outVal, count backend.DevicePtr, n int, threshold float32) error {
	fn := e.getKernel(backend.KERNEL_PACKED_THRESHOLD_COMPACT)
	if fn == nil {
		return errors.New("packed_threshold_compact kernel not loaded")
	}
	return e.Driver.LaunchKernel(fn, 1, 1, 1, 1024, 1, 1, 0, ctx.Stream, vals, outIdx, outVal, count, intconv.To[int32](n), threshold)
}

// NativeQuantMatMul (backend.NativeQuantSupport): the fused dequantise+GEMV kernels of QuantizedMatMul exist for the block formats
// below (same names quantizedGEMV launches) and need whole blocks per row; dense fp16 has no alignment requirement.
func (e *MathEngineBase) NativeQuantMatMul(qt backend.QuantType, k int) bool {
	var kernel string
	switch qt {
	case backend.QUANT_FP_16:
		return e.HasKernel(backend.KERNEL_GEMV_F16)
	case backend.QUANT_Q_4_K:
		kernel = "gemv_q4_K_kernel"
	case backend.QUANT_Q_5_K:
		kernel = "gemv_q5_K_kernel"
	case backend.QUANT_Q_6_K:
		kernel = "gemv_q6_K_kernel"
	case backend.QUANT_Q_8_0:
		kernel = backend.KERNEL_GEMV_Q8_0
	case backend.QUANT_Q_4_0:
		kernel = backend.KERNEL_GEMV_Q4_0
	case backend.QUANT_Q_4_1:
		kernel = backend.KERNEL_GEMV_Q4_1
	case backend.QUANT_PQ_2_0:
		kernel = backend.KERNEL_GEMV_PQ2_0
	default:
		return false
	}
	block, _, _ := backend.QuantBlock(qt)
	return k > 0 && k%block == 0 && e.HasKernel(kernel)
}
