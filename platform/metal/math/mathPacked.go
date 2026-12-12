//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// packedOps (backend.MathEngine) on Metal: GemmBiasAct, ConvertF32ToF16, DisentangledAttentionPacked, RelBiasAttentionPacked, BiLSTMPacked,
// SpanHiddenPacked, SpanNMS, ThresholdCompact. The kernels are in shaders/packed.metal, part of the one Metal library (like every
// other kernel; since W35 there is no separate lazily compiled packed library). Written without access to Apple hardware.
// UNTESTED ON APPLE HARDWARE.
//
// The packed kernels address a fixed 32-lane sub-group (lane = thread & 31): an Apple simdgroup is 32 lanes wide.

func (e *MathEngine) packedKernel(name string) (uintptr, error) {
	if err := e.initLoader(); err != nil {
		return 0, err
	}
	ps := e.getKernelPS(name)
	if ps == 0 {
		return 0, fmt.Errorf("packed kernel %s not found in the Metal library", name)
	}
	return ps, nil
}

func (e *MathEngine) GemmWeightType() backend.QuantType { return backend.QUANT_FP_16 }

// ConvertF32ToF16 is CastToAct without a scale: both are cast_f32_f16_kernel.
func (e *MathEngine) ConvertF32ToF16(ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
	return e.CastToAct(ctx, in, out, n, 1)
}

func (e *MathEngine) GemmBiasAct(ctx backend.DriverContext, a, w, bias, c backend.DevicePtr, m, k, n int, act backend.ActKind, wType backend.QuantType) error {
	if wType != backend.QUANT_FP_16 {
		return fmt.Errorf("GemmBiasAct: Metal needs fp16 weights (ConvertF32ToF16), got type %v", wType)
	}
	if m <= 0 || n <= 0 {
		return nil
	}
	ps, err := e.packedKernel(backend.KERNEL_PACKED_GEMM_F16)
	if err != nil {
		return err
	}
	hasBias := int32(1)
	if bias == nil {
		hasBias, bias = 0, c // never read
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32((n + 63) / 64), uint32((m + 63) / 64), 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{a, w, bias, c}, []any{int32(m), int32(k), int32(n), int32(act), hasBias}, e.getQueue(ctx))
}

func (e *MathEngine) DisentangledAttentionPacked(ctx backend.DriverContext, q, k, v, posKey, posQuery, out backend.DevicePtr, lay *backend.PackedLayout,
	nHeads, headDim, posEbdSize, positionBuckets, maxRelativePositions int, scale float32, useC2P, useP2C bool) error {
	if headDim < 1 || headDim > 128 {
		return fmt.Errorf("DisentangledAttentionPacked: head dim %d (the Metal kernel needs 1..128)", headDim)
	}
	ps, err := e.packedKernel(backend.KERNEL_PACKED_DEB_ATTN_WAVE)
	if err != nil {
		return err
	}
	b2i := func(b bool) int32 {
		if b {
			return 1
		}
		return 0
	}
	shm := (4*headDim + 4*lay.MaxLen) * 4
	if shm > 32*1024 {
		return fmt.Errorf("DisentangledAttentionPacked: sequence length %d needs %d bytes of threadgroup memory", lay.MaxLen, shm)
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32((lay.T + 3) / 4), uint32(nHeads), 1}, [3]uint32{128, 1, 1},
		[]backend.DevicePtr{q, k, v, posKey, posQuery, out, lay.TokStart, lay.TokLen},
		[]any{int32(lay.T), int32(nHeads * headDim), int32(headDim), int32(posEbdSize), int32(positionBuckets), int32(maxRelativePositions),
			int32(lay.MaxLen), scale, b2i(useC2P), b2i(useP2C)}, e.getQueue(ctx), shm)
}

func (e *MathEngine) BiLSTMPacked(ctx backend.DriverContext, gx, hhT, out, wordStart, wordLen backend.DevicePtr, nSeq, totalWords, hiddenDim, dirs int) error {
	if dirs != 1 && dirs != 2 {
		return fmt.Errorf("BiLSTMPacked: dirs %d (1 = forward only, 2 = bidirectional)", dirs)
	}
	ps, err := e.packedKernel(backend.KERNEL_PACKED_BILSTM)
	if err != nil {
		return err
	}
	H := hiddenDim
	S := max(1, min(32*1024/(6*H*4), 8)) // threadgroup memory budget 32 KB
	return e.loader.DispatchCompute(ps, [3]uint32{uint32((nSeq + S - 1) / S), uint32(dirs), 1}, [3]uint32{512, 1, 1},
		[]backend.DevicePtr{gx, hhT, out, wordStart, wordLen},
		[]any{int32(nSeq), int32(H), int32(dirs * H), int32(S), int32(totalWords * 4 * H)}, e.getQueue(ctx), S*6*H*4)
}

func (e *MathEngine) SpanHiddenPacked(ctx backend.DriverContext, a, b, bias, out, wordEnd backend.DevicePtr, nWords, maxWidth, mid int) error {
	ps, err := e.packedKernel(backend.KERNEL_PACKED_SPAN_HIDDEN)
	if err != nil {
		return err
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32(nWords * maxWidth), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{a, b, bias, out, wordEnd}, []any{int32(maxWidth), int32(mid)}, e.getQueue(ctx))
}

func (e *MathEngine) RelBiasAttentionPacked(ctx backend.DriverContext, q, k, v, bias, out backend.DevicePtr, lay *backend.PackedLayout,
	nHeads, headDim, maxDist int, scale float32) error {
	if headDim%32 != 0 || headDim > 128 {
		return fmt.Errorf("RelBiasAttentionPacked: head dim %d (the Metal kernel needs a multiple of 32 up to 128)", headDim)
	}
	ps, err := e.packedKernel(backend.KERNEL_PACKED_RELBIAS_ATTN_WAVE)
	if err != nil {
		return err
	}
	shm := (4*headDim + 4*lay.MaxLen) * 4
	if shm > 32*1024 {
		return fmt.Errorf("RelBiasAttentionPacked: sequence length %d needs %d bytes of threadgroup memory", lay.MaxLen, shm)
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32((lay.T + 3) / 4), uint32(nHeads), 1}, [3]uint32{128, 1, 1},
		[]backend.DevicePtr{q, k, v, bias, out, lay.TokStart, lay.TokLen},
		[]any{int32(lay.T), int32(nHeads * headDim), int32(headDim), int32(nHeads), int32(maxDist), int32(lay.MaxLen), scale}, e.getQueue(ctx), shm)
}

func (e *MathEngine) SpanNMS(ctx backend.DriverContext, probs, wordStart, wordLen, work, outSel, outScore backend.DevicePtr,
	nSeq, totalWords, maxWidth, nLabels int, threshold float32) error {
	ps, err := e.packedKernel(backend.KERNEL_PACKED_SPAN_NMS)
	if err != nil {
		return err
	}
	if nSeq <= 0 || totalWords <= 0 {
		return nil
	}
	return e.loader.DispatchCompute(ps, [3]uint32{uint32(nSeq), 1, 1}, [3]uint32{256, 1, 1},
		[]backend.DevicePtr{probs, wordStart, wordLen, work, outSel, outScore},
		[]any{int32(maxWidth), int32(nLabels), int32(totalWords * maxWidth), threshold}, e.getQueue(ctx))
}

func (e *MathEngine) ThresholdCompact(ctx backend.DriverContext, vals, outIdx, outVal, count backend.DevicePtr, n int, threshold float32) error {
	ps, err := e.packedKernel(backend.KERNEL_PACKED_THRESHOLD_COMPACT)
	if err != nil {
		return err
	}
	return e.loader.DispatchCompute(ps, [3]uint32{1, 1, 1}, [3]uint32{1024, 1, 1},
		[]backend.DevicePtr{vals, outIdx, outVal, count}, []any{int32(n), threshold}, e.getQueue(ctx))
}

// NativeQuantMatMul (backend.NativeQuantSupport): QuantizedMatMul picks a GEMV pipeline per quant type (mathGemm.go); the block formats
// need whole blocks per row. UNTESTED on hardware (written on Windows, vet only).
func (e *MathEngine) NativeQuantMatMul(qt backend.QuantType, k int) bool {
	var kernel backend.KernelName
	switch qt {
	case backend.QUANT_Q_4_K:
		kernel = backend.KERNEL_GEMV_Q4_K
	case backend.QUANT_Q_5_K:
		kernel = backend.KERNEL_GEMV_Q5_K
	case backend.QUANT_Q_6_K:
		kernel = backend.KERNEL_GEMV_Q6_K
	case backend.QUANT_Q_8_0:
		kernel = backend.KERNEL_GEMV_Q8_0
	case backend.QUANT_Q_4_0:
		kernel = backend.KERNEL_GEMV_Q4_0
	case backend.QUANT_Q_4_1:
		kernel = backend.KERNEL_GEMV_Q4_1
	case backend.QUANT_PQ_2_0:
		kernel = backend.KERNEL_GEMV_PQ2_0
	case backend.QUANT_FP_16:
		return e.HasKernel(string(backend.KERNEL_GEMV_F16))
	default:
		return false
	}
	block, _, _ := backend.QuantBlock(qt)
	return k > 0 && k%block == 0 && e.HasKernel(string(kernel))
}
