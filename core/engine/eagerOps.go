package engine

import (
	"github.com/siherrmann/gpuer/backend"
)

// Eager, single-dispatch GPU operations for callers building a model out of
// individual MathEngine calls rather than a compiled program (diffusion, VLM,
// audio host paths). Each function here does ONLY the actual GPU dispatch —
// allocating the output buffer and resolving which MathEngine to use are the
// caller's concern (that needs a buffer pool / weight resolver, which is
// modelrunner-shaped state gpuer does not and should not know about).
//
// These carry real correctness fixes found when modelrunner's diffusion, VLM
// and audio packages each carried their own copy of these dispatches until
// they were unified (round 3): a nil weight must yield the zeroed output
// buffer rather than a dispatch (one copy was missing that guard), dense
// matmul must route around MPSMatrixMultiplication (confirmed to corrupt
// results at the large M these pipelines run at), and the norm epsilon is an
// explicit parameter (two copies silently disagreed on it). Moving the
// dispatch itself here means there is one place these fixes live, not one
// place per caller that could drift again.

// EagerMatMul dispatches one matrix product. A nil engine or a nil B operand
// is a no-op, so a caller can leave an optional projection out.
func EagerMatMul(ctx backend.DriverContext, eng backend.MathEngine, dA, dB, dOut backend.DevicePtr, m, n, k int, transA, transB bool) error {
	if eng == nil || dB == nil {
		return nil
	}
	return eng.MatMulCustom(ctx, dA, dB, dOut, m, n, k, transA, transB)
}

// EagerLayerNorm dispatches one LayerNorm. A nil engine or a nil gain is a
// no-op, so a caller can leave an optional norm out.
func EagerLayerNorm(ctx backend.DriverContext, eng backend.MathEngine, dWeight, dBias, dIn, dOut backend.DevicePtr, seqLen, embDim int, eps float32) error {
	if eng == nil || dWeight == nil {
		return nil
	}
	return eng.LayerNorm(ctx, dIn, dWeight, dBias, dOut, seqLen, embDim, eps)
}

// bufferZeroer is the optional driver capability that writes zero BYTES over
// a device buffer. Detected by type assertion so backends without it need no
// stub.
type bufferZeroer interface {
	ZeroBuffer(ptr backend.DevicePtr, n int64) error
}

// ZeroDeviceRange clears n bytes of a device buffer, through the driver when
// it can zero a buffer itself and with a host upload otherwise.
func ZeroDeviceRange(ctx backend.DriverContext, buf backend.DevicePtr, n int64) error {
	if z, ok := ctx.Driver.(bufferZeroer); ok {
		if err := z.ZeroBuffer(buf, n); err == nil {
			return nil
		}
	}
	return ctx.Driver.MemcpyH2D(buf, make([]byte, n))
}

// EagerCrossAttentionWithScores runs cross attention through the score,
// softmax and weighted-V steps, allocating its scratch through alloc and
// giving it back through free.
func EagerCrossAttentionWithScores(ctx backend.DriverContext, eng backend.MathEngine, alloc func(int64) (backend.DevicePtr, error), free func(backend.DevicePtr), dQ, dK, dV, dOut backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32) error {
	if eng == nil {
		return nil
	}
	qHeadStride := int64(seqLenQ * headDim * 4)
	kvHeadStride := int64(seqLenKV * headDim * 4)
	outHeadStride := int64(seqLenQ * headDim * 4)
	totalHeads := batch * nHeads

	chunkM := 1024
	if chunkM > seqLenQ {
		chunkM = seqLenQ
	}

	for h := 0; h < totalHeads; h++ {
		qSlice := dQ.Offset(int64(h)*qHeadStride, qHeadStride)
		kSlice := dK.Offset(int64(h)*kvHeadStride, kvHeadStride)
		vSlice := dV.Offset(int64(h)*kvHeadStride, kvHeadStride)
		outSlice := dOut.Offset(int64(h)*outHeadStride, outHeadStride)

		for chunk := 0; chunk < seqLenQ; chunk += chunkM {
			curChunkM := chunkM
			if chunk+curChunkM > seqLenQ {
				curChunkM = seqLenQ - chunk
			}

			qChunk := qSlice.Offset(int64(chunk*headDim*4), int64(curChunkM*headDim*4))
			outChunk := outSlice.Offset(int64(chunk*headDim*4), int64(curChunkM*headDim*4))

			dScoresChunk, errSc := alloc(int64(curChunkM * seqLenKV * 4))
			if errSc != nil {
				return errSc
			}

			if err := eng.MatMulCustom(ctx, qChunk, kSlice, dScoresChunk, curChunkM, seqLenKV, headDim, false, false); err != nil {
				free(dScoresChunk)
				return err
			}
			if err := eng.Softmax(ctx, dScoresChunk, dScoresChunk, curChunkM, seqLenKV, scale); err != nil {
				free(dScoresChunk)
				return err
			}
			if err := eng.MatMulCustom(ctx, dScoresChunk, vSlice, outChunk, curChunkM, headDim, seqLenKV, false, false); err != nil {
				free(dScoresChunk)
				return err
			}
			free(dScoresChunk)
		}
	}
	return nil
}

// The functions below are thin, signature-preserving passthroughs to
// backend.MathEngine primitives that modalities (audio, diffusion, VLM,
// LLM) used to call directly -- the same "no GPU calls in modelrunner"
// split as the rest of this file, just for ops simple enough (no buffer
// allocation, no engine-selection logic) that the wrapper is a one-liner.
// Keeping them here rather than letting callers reach the interface
// directly is what makes it possible to fix a dispatch bug (wrong method,
// missing nil guard) in one place instead of at every call site -- see
// EagerMatMul above for why that mattered in practice.

func EagerElementwiseAdd(ctx backend.DriverContext, eng backend.MathEngine, a, b, c backend.DevicePtr, numElements int) error {
	if eng == nil {
		return nil
	}
	return eng.ElementwiseAdd(ctx, a, b, c, numElements)
}

func EagerElementwiseMul(ctx backend.DriverContext, eng backend.MathEngine, a, b, c backend.DevicePtr, numElements int) error {
	if eng == nil {
		return nil
	}
	return eng.ElementwiseMul(ctx, a, b, c, numElements)
}

func EagerResidualAdd(ctx backend.DriverContext, eng backend.MathEngine, accum, residual backend.DevicePtr, size int) error {
	if eng == nil {
		return nil
	}
	return eng.ResidualAdd(ctx, accum, residual, size)
}

func EagerTransposePermute(ctx backend.DriverContext, eng backend.MathEngine, in, out backend.DevicePtr, shape, perm []int) error {
	if eng == nil {
		return nil
	}
	return eng.TransposePermute(ctx, in, out, shape, perm)
}

func EagerEmbeddingLookup(ctx backend.DriverContext, eng backend.MathEngine, table, out backend.DevicePtr, tokenID, embDim int, quantType backend.QuantType, scale float32) error {
	if eng == nil {
		return nil
	}
	return eng.EmbeddingLookup(ctx, table, out, tokenID, embDim, quantType, scale)
}

func EagerGELUTanh(ctx backend.DriverContext, eng backend.MathEngine, in, out backend.DevicePtr, numElements int) error {
	if eng == nil {
		return nil
	}
	return eng.GELUTanh(ctx, in, out, numElements)
}

// EagerRoPEInterleavedBatched rotates numRows of Q and K from startPos on. A
// nil engine is a no-op.
func EagerRoPEInterleavedBatched(ctx backend.DriverContext, eng backend.MathEngine, q, k backend.DevicePtr, numRows, numHeads, numKVHeads, headDim, startPos int, theta float32) error {
	if eng == nil {
		return nil
	}
	return eng.RoPEInterleavedBatched(ctx, q, k, numRows, numHeads, numKVHeads, headDim, startPos, theta)
}

// EagerQuantizedMatMul: single-dispatch quantised matmul. No production caller any more (the LM head is a recorded program); kept as the
// reference dispatch of the real-weights test modalities/llm/w15_kv_real_test.go.
func EagerQuantizedMatMul(ctx backend.DriverContext, eng backend.MathEngine, a, b, c backend.DevicePtr, m, n, k int, transA, transB bool, quantTypeB backend.QuantType) error {
	if eng == nil || b == nil {
		return nil
	}
	return eng.QuantizedMatMul(ctx, a, b, c, m, n, k, transA, transB, quantTypeB)
}
