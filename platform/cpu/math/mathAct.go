package math

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// The actOps of backend/mathAct.go on the CPU: "act" tensors are fp32 here (no fp16 units; the fp32 GEMM is the fast path). Each op
// runs the whole-dispatch Go form of the kernel in kernels_embedgemma.go with the GPU argument list.

func (e *MathEngine) ActivationDType() backend.DType { return backend.DTYPE_F32 }

func actRun(fn func(*kargs) error, grid [3]uint32, args ...any) error {
	return fn(&kargs{kc: &cpu.KernelCall{Grid: grid, Block: [3]uint32{1, 1, 1}, Args: args}})
}

func (e *MathEngine) CastToAct(ctx backend.DriverContext, in, out backend.DevicePtr, n int, scale float32) error {
	return actRun(egCast, [3]uint32{1, 1, 1}, in, out, intconv.To[uint64](n), scale)
}

func (e *MathEngine) RMSNormToAct(ctx backend.DriverContext, in, gamma, out backend.DevicePtr, rows, dim int, eps float32) error {
	return actRun(egRMSNorm, [3]uint32{intconv.To[uint32](rows), 1, 1}, in, gamma, out, intconv.To[int32](dim), eps)
}

func (e *MathEngine) RMSNormAddToAct(ctx backend.DriverContext, in, gamma, resid, out backend.DevicePtr, rows, dim int, eps, outScale float32) error {
	return actRun(egRMSNormAdd, [3]uint32{intconv.To[uint32](rows), 1, 1}, in, gamma, resid, out, intconv.To[int32](dim), eps, outScale)
}

func (e *MathEngine) RoPEInvFreq(ctx backend.DriverContext, out backend.DevicePtr, headDim int, theta float32) error {
	return actRun(egInvFreq, [3]uint32{1, 1, 1}, out, intconv.To[int32](headDim), theta)
}

func (e *MathEngine) QKVPrep(ctx backend.DriverContext, qkv, qGamma, kGamma, pos, invFreq backend.DevicePtr, tokens, nHeads, nKVHeads, headDim int, eps float32) error {
	return actRun(egQKVPrep, [3]uint32{intconv.To[uint32](tokens * (nHeads + 2*nKVHeads)), 1, 1}, qkv, qGamma, kGamma, pos, invFreq,
		intconv.To[int32](nHeads), intconv.To[int32](nKVHeads), intconv.To[int32](headDim), eps)
}

func (e *MathEngine) GeGLUConcatAct(ctx backend.DriverContext, in, out backend.DevicePtr, rows, inter int) error {
	return actRun(egGegluCat, [3]uint32{1, 1, 1}, in, out, intconv.To[int32](inter), intconv.To[int32](rows*inter/8))
}

func (e *MathEngine) GeGLUAct(ctx backend.DriverContext, a, b, out backend.DevicePtr, n int) error {
	return actRun(egGeglu2, [3]uint32{1, 1, 1}, a, b, out, intconv.To[int32](n))
}

func (e *MathEngine) VarlenAttentionAct(ctx backend.DriverContext, qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen backend.DevicePtr, tiles, nHeads, nKVHeads, headDim, window int) error {
	return actRun(egAttention, [3]uint32{intconv.To[uint32](tiles), intconv.To[uint32](nHeads), 1}, qkv, out, tileTok0, tileCnt, tileSeqStart, tileSeqLen,
		intconv.To[int32](nHeads), intconv.To[int32](nKVHeads), intconv.To[int32](headDim), intconv.To[int32](window))
}

func (e *MathEngine) GemmAct(ctx backend.DriverContext, a, w, out backend.DevicePtr, m, n, k int, out32 bool) error {
	o := int32(0)
	if out32 {
		o = 1
	}
	return actRun(egGemm, [3]uint32{1, 1, 1}, a, w, out, intconv.To[int32](m), intconv.To[int32](n), intconv.To[int32](k), o)
}

func (e *MathEngine) EmbeddingLookupScaled(ctx backend.DriverContext, ids, table, out backend.DevicePtr, rows, dim int, scale float32) error {
	return actRun(egLookup, [3]uint32{intconv.To[uint32](rows), 1, 1}, ids, table, out, intconv.To[int32](dim), scale)
}

func (e *MathEngine) SegmentMeanPool(ctx backend.DriverContext, x, seqStart, seqLen, out backend.DevicePtr, nSeq, dim int) error {
	return actRun(egMeanPool, [3]uint32{intconv.To[uint32](nSeq), 1, 1}, x, seqStart, seqLen, out, intconv.To[int32](dim))
}

func (e *MathEngine) SegmentMatMul(ctx backend.DriverContext, a, w, out, seqLen backend.DevicePtr, nSeq, n, k int) error {
	return actRun(egMatmulF32, [3]uint32{intconv.To[uint32]((n + 255) / 256), intconv.To[uint32](nSeq), 1}, a, w, out, seqLen, intconv.To[int32](n), intconv.To[int32](k))
}

func (e *MathEngine) L2NormRows(ctx backend.DriverContext, x backend.DevicePtr, rows, dim int) error {
	return actRun(egL2Norm, [3]uint32{intconv.To[uint32](rows), 1, 1}, x, intconv.To[int32](dim))
}
