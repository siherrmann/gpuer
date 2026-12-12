//go:build metal || darwin

package math

import (
	"errors"

	"github.com/siherrmann/gpuer/backend"
)

// mathTree.go: engine entry point for the speculative-decoding tree-verification KV compaction (kv_tree_compact_kernel /
// kv_tree_compact_quant_kernel, shaders/kv_tree.metal, part of the one Metal library). UNTESTED ON APPLE HARDWARE.

// KVTreeCompact moves the accepted path of a tree-verification round to its contiguous KV slots.
// table holds nRegions 5-int64 entries {float offset, kv heads, head dim, slots per head, ring
// length}, moves holds rows x (1 + 2*maxMoves) int32 (count, then (src slot, dst slot) pairs).
// blockBytes 0 addresses an fp32 pool (kv_tree_compact_kernel); otherwise a quantised pool whose
// 32-float blocks are blockBytes bytes (kv_tree_compact_quant_kernel). Same contract as
// gpubase.MathEngineBase.KVTreeCompact; see shaders/kv_tree.metal.
func (e *MathEngine) KVTreeCompact(ctx backend.DriverContext, kv, table, moves backend.DevicePtr, nRegions, rows, maxMoves int, perSeqFloats uint64, blockBytes int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	name := backend.KERNEL_KV_TREE_COMPACT
	if blockBytes > 0 {
		name = backend.KERNEL_KV_TREE_COMPACT_QUANT
	}
	ps := e.getKernelPS(name)
	if ps == 0 {
		return errors.New(name + " not loaded")
	}
	if nRegions < 1 || rows < 1 {
		return nil
	}
	grid := [3]uint32{uint32(nRegions), uint32(rows), 1}
	tg := [3]uint32{256, 1, 1}
	buffers := []backend.DevicePtr{kv, table, moves}
	if blockBytes > 0 {
		return e.loader.DispatchCompute(ps, grid, tg, buffers, []any{int32(maxMoves), perSeqFloats, int32(blockBytes)}, e.getQueue(ctx))
	}
	return e.loader.DispatchCompute(ps, grid, tg, buffers, []any{int32(maxMoves), perSeqFloats}, e.getQueue(ctx))
}

// KShift rotates N slots of every head of a K plane forward by p.Delta positions, in place, in the pool format (fp32 or q8_0):
// kv_shift_k_kernel in shaders/kv_cache.metal. Same contract as gpubase.MathEngineBase.KShift (backend.KShiftOps).
func (e *MathEngine) KShift(ctx backend.DriverContext, p backend.KShiftParams) error {
	rot, fmtCode, ok, err := p.Check()
	if err != nil || !ok {
		return err
	}
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_KV_SHIFT_K)
	if ps == 0 {
		return errors.New("kv_shift_k_kernel not loaded")
	}
	neox := int32(0)
	if p.NeoX {
		neox = 1
	}
	grid := [3]uint32{uint32(p.N), uint32(p.Heads), 1}
	tg := [3]uint32{256, 1, 1}
	return e.loader.DispatchCompute(ps, grid, tg, []backend.DevicePtr{p.Plane},
		[]any{int32(p.Slot0), int32(p.N), int32(p.HeadStrideVecs), int32(p.HeadDim), int32(rot), neox, p.Theta, int32(p.Delta), fmtCode}, e.getQueue(ctx))
}

var _ backend.KShiftOps = (*MathEngine)(nil)
