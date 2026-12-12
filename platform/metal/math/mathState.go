//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// The stateOps of backend/mathState.go for Metal: the scalar op's kernel with the position read from state[0]
// (shaders/attention.metal + rope.metal: *_dev_kernel). The attention kernels size their threadgroup scratch
// statically, for backend.StateAttnMaxHeadDim.

func (e *MathEngine) stateDispatch(ctx backend.DriverContext, name string, grid, tg [3]uint32, buffers []backend.DevicePtr, args []any, tgMem ...int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(name)
	if ps == 0 {
		return fmt.Errorf("%s not found in the Metal library", name)
	}
	return e.loader.DispatchCompute(ps, grid, tg, buffers, args, e.getQueue(ctx), tgMem...)
}

func (e *MathEngine) CachedSelfAttentionDev(ctx backend.DriverContext, q, kCache, vCache, out, state backend.DevicePtr, nHeads, headDim, cacheCapacity, window int, scale float32) error {
	if headDim <= 0 || headDim > backend.StateAttnMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionDev: headDim=%d outside (0, %d]", headDim, backend.StateAttnMaxHeadDim)
	}
	const lanes = 32
	return e.stateDispatch(ctx, backend.KERNEL_CACHED_SELF_ATTENTION_DEV, [3]uint32{uint32(nHeads), 1, 1}, [3]uint32{lanes, 1, 1},
		[]backend.DevicePtr{q, kCache, vCache, out, state},
		[]any{int32(nHeads), int32(headDim), int32(cacheCapacity), int32(window), scale})
}

func (e *MathEngine) CachedSelfAttentionBatchedDev(ctx backend.DriverContext, q, kCache, vCache, out, state backend.DevicePtr, nHeads, headDim, cacheCapacity, numQueries, context int, scale float32) error {
	if numQueries <= 0 {
		return nil
	}
	if headDim <= 0 || headDim > backend.StateAttnMaxHeadDim {
		return fmt.Errorf("CachedSelfAttentionBatchedDev: headDim=%d outside (0, %d]", headDim, backend.StateAttnMaxHeadDim)
	}
	const lanes = 32
	return e.stateDispatch(ctx, backend.KERNEL_CACHED_SELF_ATTENTION_BATCHED_DEV, [3]uint32{uint32(nHeads), uint32(numQueries), 1}, [3]uint32{lanes, 1, 1},
		[]backend.DevicePtr{q, kCache, vCache, out, state},
		[]any{int32(nHeads), int32(headDim), int32(cacheCapacity), int32(numQueries), int32(context), scale})
}

func (e *MathEngine) RoPEInterleavedDev(ctx backend.DriverContext, q, k, state backend.DevicePtr, numHeads, numKVHeads, headDim int, theta float32) error {
	if headDim%2 != 0 {
		return fmt.Errorf("RoPEInterleavedDev: headDim=%d is odd", headDim)
	}
	total := uint32(numHeads * (headDim / 2))
	tg := min(total, 256)
	if tg == 0 {
		return nil
	}
	return e.stateDispatch(ctx, backend.KERNEL_ROPE_INTERLEAVED_DEV, [3]uint32{(total + tg - 1) / tg, 1, 1}, [3]uint32{tg, 1, 1},
		[]backend.DevicePtr{q, k, state}, []any{uint32(numHeads), uint32(numKVHeads), uint32(headDim), theta})
}

func (e *MathEngine) RoPEInterleavedBatchedDev(ctx backend.DriverContext, q, k, state backend.DevicePtr, numRows, numHeads, numKVHeads, headDim int, theta float32) error {
	if headDim%2 != 0 {
		return fmt.Errorf("RoPEInterleavedBatchedDev: headDim=%d is odd", headDim)
	}
	if numRows <= 0 {
		return nil
	}
	perRow := numHeads * (headDim / 2)
	tg := uint32(64)
	if perRow < 64 {
		tg = uint32(perRow)
	}
	return e.stateDispatch(ctx, backend.KERNEL_ROPE_INTERLEAVED_BATCHED_DEV, [3]uint32{(uint32(perRow) + tg - 1) / tg, uint32(numRows), 1}, [3]uint32{tg, 1, 1},
		[]backend.DevicePtr{q, k, state}, []any{uint32(numRows), uint32(numHeads), uint32(numKVHeads), uint32(headDim), theta})
}

func (e *MathEngine) WriteRowsDev(ctx backend.DriverContext, src, dst, state backend.DevicePtr, rows, rowElems int) error {
	total := uint32(rows * rowElems)
	if total == 0 {
		return nil
	}
	const tg = 256
	return e.stateDispatch(ctx, backend.KERNEL_WRITE_ROWS_DEV, [3]uint32{(total + tg - 1) / tg, 1, 1}, [3]uint32{tg, 1, 1},
		[]backend.DevicePtr{src, dst, state}, []any{int32(total), int32(rowElems)})
}
