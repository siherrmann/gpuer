package gpubase

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

func (e *MathEngineBase) stateLaunch(ctx backend.DriverContext, name string, grid, block [3]int, shared int, args ...any) error {
	fn := e.getKernel(name)
	if fn == nil {
		return fmt.Errorf("%s not loaded (rebuild the platform kernel library)", name)
	}
	return e.Driver.LaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared, ctx.Stream, args...)
}

func (e *MathEngineBase) CachedSelfAttentionDev(ctx backend.DriverContext, q, kCache, vCache, out, state backend.DevicePtr, nHeads, headDim, cacheCapacity, window int, scale float32) error {
	if headDim <= 0 || headDim > backend.StateAttnMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionDev: headDim=%d outside (0, %d]", headDim, backend.StateAttnMaxHeadDim)
	}
	return e.stateLaunch(ctx, backend.KERNEL_CACHED_SELF_ATTENTION_DEV, [3]int{nHeads, 1, 1}, [3]int{32, 1, 1}, (32*headDim+3*32)*4,
		q, kCache, vCache, out, state, intconv.To[int32](nHeads), int32(headDim), intconv.To[int32](cacheCapacity), intconv.To[int32](window), scale)
}

func (e *MathEngineBase) CachedSelfAttentionBatchedDev(ctx backend.DriverContext, q, kCache, vCache, out, state backend.DevicePtr, nHeads, headDim, cacheCapacity, numQueries, context int, scale float32) error {
	if numQueries <= 0 {
		return nil
	}
	if headDim <= 0 || headDim > backend.StateAttnMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionBatchedDev: headDim=%d outside (0, %d]", headDim, backend.StateAttnMaxHeadDim)
	}
	return e.stateLaunch(ctx, backend.KERNEL_CACHED_SELF_ATTENTION_BATCHED_DEV, [3]int{nHeads, numQueries, 1}, [3]int{32, 1, 1}, (32*headDim+96)*4,
		q, kCache, vCache, out, state, intconv.To[int32](nHeads), int32(headDim), intconv.To[int32](cacheCapacity), intconv.To[int32](numQueries), intconv.To[int32](context), scale)
}

func (e *MathEngineBase) RoPEInterleavedDev(ctx backend.DriverContext, q, k, state backend.DevicePtr, numHeads, numKVHeads, headDim int, theta float32) error {
	total := numHeads * (headDim / 2)
	return e.stateLaunch(ctx, backend.KERNEL_ROPE_INTERLEAVED_DEV, [3]int{(total + 255) / 256, 1, 1}, [3]int{256, 1, 1}, 0,
		q, k, state, intconv.To[uint32](numHeads), intconv.To[uint32](numKVHeads), intconv.To[uint32](headDim), theta)
}

func (e *MathEngineBase) RoPEInterleavedBatchedDev(ctx backend.DriverContext, q, k, state backend.DevicePtr, numRows, numHeads, numKVHeads, headDim int, theta float32) error {
	if numRows <= 0 {
		return nil
	}
	perRow := numHeads * (headDim / 2)
	return e.stateLaunch(ctx, backend.KERNEL_ROPE_INTERLEAVED_BATCHED_DEV, [3]int{(perRow + 63) / 64, numRows, 1}, [3]int{64, 1, 1}, 0,
		q, k, state, intconv.To[uint32](numRows), intconv.To[uint32](numHeads), intconv.To[uint32](numKVHeads), intconv.To[uint32](headDim), theta)
}

func (e *MathEngineBase) WriteRowsDev(ctx backend.DriverContext, src, dst, state backend.DevicePtr, rows, rowElems int) error {
	total := rows * rowElems
	if total <= 0 {
		return nil
	}
	return e.stateLaunch(ctx, backend.KERNEL_WRITE_ROWS_DEV, [3]int{(total + 255) / 256, 1, 1}, [3]int{256, 1, 1}, 0,
		src, dst, state, intconv.To[int32](total), intconv.To[int32](rowElems))
}
