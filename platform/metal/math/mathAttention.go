//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathAttention.go: the Metal implementations of backend.Attention.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) Softmax(ctx backend.DriverContext, in, out backend.DevicePtr, rows, cols int, scale float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_SOFTMAX)
	grid := [3]uint32{uint32(rows), 1, 1}
	threadgroup := [3]uint32{32, 1, 1}
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(rows), int32(cols), float32(scale)}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) CrossAttention(ctx backend.DriverContext, q, k, v, out backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32) error {
	return e.CrossAttentionCausal(ctx, q, k, v, out, batch, seqLenQ, seqLenKV, nHeads, headDim, scale, false)
}

func (e *MathEngine) CrossAttentionCausal(ctx backend.DriverContext, q, k, v, out backend.DevicePtr, batch, seqLenQ, seqLenKV, nHeads, headDim int, scale float32, isCausal bool) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_CROSS_ATTENTION); ps != 0 {
			buffers := []backend.DevicePtr{q, k, v, out}
			causalVal := int32(0)
			if isCausal {
				causalVal = 1
			}
			args := []any{
				int32(batch),
				int32(seqLenQ),
				int32(seqLenKV),
				int32(nHeads),
				int32(headDim),
				float32(scale),
				int32(causalVal),
			}
			return e.dispatch1D(ctx, ps, batch*seqLenQ*nHeads, buffers, args)
		}
	}
	return fmt.Errorf("cross_attention_kernel missing")
}

func (e *MathEngine) WindowedAttention(ctx backend.DriverContext, q, k, v, segs, out backend.DevicePtr, numSegs, numTokens, nHeads, headDim int, scale float32, queryStart, queryCount int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_WINDOWED_ATTENTION)
	if ps == 0 {
		return fmt.Errorf("windowed_attention_kernel missing")
	}
	buffers := []backend.DevicePtr{q, k, v, segs, out}
	args := []any{
		int32(numSegs),
		int32(numTokens),
		int32(nHeads),
		int32(headDim),
		float32(scale),
		int32(queryStart),
		int32(queryCount),
	}
	return e.dispatch1D(ctx, ps, queryCount*nHeads, buffers, args)
}

// CachedSelfAttention runs single-query self-attention for q against the first validLen entries of kCache/vCache (starting at windowStart), one threadgroup per head.
func (e *MathEngine) CachedSelfAttention(ctx backend.DriverContext, q, kCache, vCache, out backend.DevicePtr, nHeads, headDim, cacheCapacity, validLen, windowStart int, scale float32) error {
	if headDim <= 0 || headDim > backend.CachedSelfAttentionMaxHeadDim {
		return fmt.Errorf("CachedSelfAttention: headDim=%d outside (0, %d]", headDim, backend.CachedSelfAttentionMaxHeadDim)
	}
	if err := e.initLoader(); err != nil {
		return err
	}
	if validLen > cacheCapacity {
		return fmt.Errorf("CachedSelfAttention: validLen=%d exceeds cacheCapacity=%d", validLen, cacheCapacity)
	}
	ps := e.getKernelPS(backend.KERNEL_CACHED_SELF_ATTENTION)
	buffers := []backend.DevicePtr{q, kCache, vCache, out}
	args := []any{
		int32(nHeads), int32(headDim), int32(cacheCapacity),
		int32(validLen), int32(windowStart), scale,
	}
	const lanes = 32
	tgMem := (lanes*headDim + 3*lanes) * 4
	return e.loader.DispatchCompute(ps,
		[3]uint32{uint32(nHeads), 1, 1}, [3]uint32{lanes, 1, 1},
		buffers, args, e.getQueue(ctx), tgMem)
}

// CachedSelfAttentionBatched runs cached self-attention for numQueries consecutive queries starting at queryStart against context entries of kCache/vCache, one threadgroup per (head, query).
func (e *MathEngine) CachedSelfAttentionBatched(ctx backend.DriverContext, q, kCache, vCache, out backend.DevicePtr, nHeads, headDim, cacheCapacity, queryStart, numQueries, context int, scale float32) error {
	if headDim <= 0 || headDim > backend.CachedSelfAttentionMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionBatched: headDim=%d outside (0, %d]", headDim, backend.CachedSelfAttentionMaxHeadDim)
	}
	if err := e.initLoader(); err != nil {
		return err
	}
	if queryStart+numQueries > cacheCapacity {
		return fmt.Errorf("CachedSelfAttentionBatched: queries [%d,%d) exceed cacheCapacity=%d", queryStart, queryStart+numQueries, cacheCapacity)
	}
	if numQueries <= 0 {
		return nil
	}
	ps := e.getKernelPS(backend.KERNEL_CACHED_SELF_ATTENTION_BATCHED)
	buffers := []backend.DevicePtr{q, kCache, vCache, out}
	args := []any{
		int32(nHeads), int32(headDim), int32(cacheCapacity),
		int32(queryStart), int32(numQueries), int32(context), scale,
	}
	const lanes = 32
	tgMem := (lanes*headDim + 3*lanes) * 4
	return e.loader.DispatchCompute(ps,
		[3]uint32{uint32(nHeads), uint32(numQueries), 1}, [3]uint32{lanes, 1, 1},
		buffers, args, e.getQueue(ctx), tgMem)
}
