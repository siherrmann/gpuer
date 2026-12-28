package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileAttnMass lowers program.OP_ATTN_BLOCK_MASS (the attention measurement tap, backend/attnmass.go) to attn_block_mass[_<fmt>]_kernel: one 32-lane block per
// (row, head). The K cache is read in the format of the KV pool (fp32, or the quantized pool's q8_0 / q4_1 blocks, dequantized in the kernel). Buffers: Q, K cache,
// the AttnMass accumulator buffer, state; scalars: batch, nHeads, nKVHeads, headDim, window, scale, softcap, ring, slot; trailing: the sink logits (nil: none), the
// per-row position buffer.
func compileAttnMass(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	switch {
	case bufs.AttnMass == nil:
		return nil, 0, fmt.Errorf("CompileProgram: OP_ATTN_BLOCK_MASS at index %d needs PlannedBuffers.AttnMass", i)
	case bufs.State == nil:
		return nil, 0, fmt.Errorf("CompileProgram: OP_ATTN_BLOCK_MASS at index %d needs bufs.State", i)
	}
	nHeads, nKVHeads, headDim := intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimK)
	if nHeads == 0 || nHeads > backend.AttnMassMaxHeads || nKVHeads == 0 || headDim == 0 || headDim%4 != 0 || headDim > backend.AttnMassMaxHeadDim || nHeads%nKVHeads != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_ATTN_BLOCK_MASS at index %d has unsupported geometry (heads %d, kv heads %d, head dim %d)", i, nHeads, nKVHeads, headDim)
	}
	batchN := op.Pad[0]
	if batchN < 1 {
		batchN = 1
	}
	qElems := intconv.Wrap[int32](batchN * nHeads * headDim)
	kernel := backend.KERNEL_ATTN_BLOCK_MASS
	kBuf := kvF(bufs, op.AuxOffset, 0)
	if bufs.KVQuant != nil {
		if headDim%32 != 0 {
			return nil, 0, fmt.Errorf("CompileProgram: OP_ATTN_BLOCK_MASS at index %d reads a %s KV pool but head dim %d is not a multiple of 32", i, bufs.KVQuantFmt, headDim)
		}
		kernel = backend.AttnMassKernel(bufs.KVQuantFmt)
		kBuf = kvqF(bufs, op.AuxOffset, 0)
	}
	var sinkBuf backend.DevicePtr // nil: no sink (the kernel tests the pointer)
	if op.Pad[3] != 0 {
		sinkBuf = wByte(bufs, uint64(op.Pad[4])|uint64(op.Pad[5])<<32, nHeads*4)
	}
	return []plannedCmd{{
		kernel: kernel,
		grid:   [3]uint32{batchN * nHeads, 1, 1}, tg: [3]uint32{32, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, qElems), kBuf, bufs.AttnMass, bufs.State,
		},
		constOffsets: []int64{
			pool.add(batchN), pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim),
			pool.add(op.Flags), pool.add(op.ScalarParam1), pool.add(op.ScalarParam2), pool.add(op.Pad[1]), pool.add(op.Pad[2]),
		},
		trailingBufArgs: []backend.DevicePtr{sinkBuf, bufs.SeqPos},
		barrierAfter:    true,
	}}, 1, nil
}
