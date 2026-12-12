package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// The stateOps of backend/mathState.go on the CPU: read the position word from the state block, then run the scalar op. (The CPU
// "compiled" form replays the op list at every Launch, so the state block is read at replay time -- same contract as the GPUs.)

func statePos(state backend.DevicePtr) int {
	return int(toInt32Slice(state)[backend.StateTokenPos])
}

func (e *MathEngine) CachedSelfAttentionDev(ctx backend.DriverContext, q, kCache, vCache, out, state backend.DevicePtr, nHeads, headDim, cacheCapacity, window int, scale float32) error {
	// The CPU has no threadgroup scratch to bound, but the op's contract is one contract: a program that runs here
	// must run on the GPUs too, so the head bound is refused here as well.
	if headDim <= 0 || headDim > backend.StateAttnMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionDev: headDim=%d outside (0, %d]", headDim, backend.StateAttnMaxHeadDim)
	}
	validLen := statePos(state) + 1
	windowStart := 0
	if window > 0 && validLen > window {
		windowStart = validLen - window
	}
	return e.CachedSelfAttention(ctx, q, kCache, vCache, out, nHeads, headDim, cacheCapacity, validLen, windowStart, scale)
}

func (e *MathEngine) CachedSelfAttentionBatchedDev(ctx backend.DriverContext, q, kCache, vCache, out, state backend.DevicePtr, nHeads, headDim, cacheCapacity, numQueries, context int, scale float32) error {
	if headDim <= 0 || headDim > backend.StateAttnMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionBatchedDev: headDim=%d outside (0, %d]", headDim, backend.StateAttnMaxHeadDim)
	}
	return e.CachedSelfAttentionBatched(ctx, q, kCache, vCache, out, nHeads, headDim, cacheCapacity, statePos(state), numQueries, context, scale)
}

func (e *MathEngine) RoPEInterleavedDev(ctx backend.DriverContext, q, k, state backend.DevicePtr, numHeads, numKVHeads, headDim int, theta float32) error {
	return e.RoPEInterleaved(ctx, q, k, numHeads, numKVHeads, headDim, statePos(state), theta)
}

func (e *MathEngine) RoPEInterleavedBatchedDev(ctx backend.DriverContext, q, k, state backend.DevicePtr, numRows, numHeads, numKVHeads, headDim int, theta float32) error {
	return e.RoPEInterleavedBatched(ctx, q, k, numRows, numHeads, numKVHeads, headDim, statePos(state), theta)
}

func (e *MathEngine) WriteRowsDev(ctx backend.DriverContext, src, dst, state backend.DevicePtr, rows, rowElems int) error {
	total := rows * rowElems
	if total <= 0 {
		return nil
	}
	s := toFloat32Slice(src)
	d := toFloat32Slice(dst)
	copy(d[statePos(state)*rowElems:], s[:total])
	return nil
}
