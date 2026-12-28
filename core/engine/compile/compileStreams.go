package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// flashMaskedSpread is the number of threadgroups up to which the masked attention gives every query head its own:
// about what a device runs at once.
const flashMaskedSpread = 256

// checkStreamKernels reports a driver without the kernels of the ops in program/streams.go (the StreamKernels
// capability) for op i.
func checkStreamKernels(driver backend.GPUDriver, i int) error {
	if h, ok := driver.(interface{ StreamKernels() bool }); !ok || !h.StreamKernels() {
		return fmt.Errorf("CompileProgram: the op at index %d needs the stream kernels, which this driver does not have", i)
	}
	return nil
}

// checkTokenPool reports what an op that addresses single tokens of the KV pool misses for op i: one unchunked pool
// (kernels stride over whole sequences), the state block and a position per row.
func checkTokenPool(bufs PlannedBuffers, i int) error {
	if (bufs.KV == nil && bufs.KVQuant == nil) || len(bufs.KVChunks.Buffers) > 0 || bufs.State == nil || bufs.SeqPos == nil {
		return fmt.Errorf("CompileProgram: the op at index %d needs a KV pool in one piece, bufs.State and bufs.SeqPos", i)
	}
	return nil
}

// compileClampedSquareReLU lowers the OP_CLAMPED_SQUARE_RELU micro-op at i to one clamped_square_relu_kernel dispatch
// and reports how many micro-ops it consumed.
func compileClampedSquareReLU(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	if err := checkStreamKernels(driver, i); err != nil {
		return nil, 0, err
	}
	op := ops[i]
	n := intconv.Wrap[uint32](op.DimM) * intconv.Wrap[uint32](op.DimN)
	return []plannedCmd{{
		kernel: backend.KERNEL_CLAMPED_SQUARE_RELU,
		grid:   [3]uint32{(n + 255) / 256, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.OutOffset, intconv.Wrap[int32](n))},
		constOffsets: []int64{pool.add(n), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}

// compileStreamRead lowers the OP_STREAM_READ micro-op at i to one stream_read_kernel dispatch, one threadgroup per
// row, and reports how many micro-ops it consumed.
func compileStreamRead(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	if err := checkStreamKernels(driver, i); err != nil {
		return nil, 0, err
	}
	op := ops[i]
	rows, streams, dim := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	return []plannedCmd{{
		kernel: backend.KERNEL_STREAM_READ,
		grid:   [3]uint32{rows, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.Wrap[int32](rows*streams*dim)), wByte(bufs, op.InBOffset, streams*4), wByte(bufs, op.AuxOffset, dim*4),
			actF(bufs, op.OutOffset, intconv.Wrap[int32](rows*dim)),
		},
		constOffsets: []int64{pool.add(rows), pool.add(streams), pool.add(dim), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}

// compileStreamWrite lowers the OP_STREAM_WRITE micro-op at i to one stream_write_kernel dispatch and reports how many
// micro-ops it consumed.
func compileStreamWrite(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	if err := checkStreamKernels(driver, i); err != nil {
		return nil, 0, err
	}
	op := ops[i]
	rows, streams, dim := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	return []plannedCmd{{
		kernel: backend.KERNEL_STREAM_WRITE,
		grid:   [3]uint32{(rows*dim + 255) / 256, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.OutOffset, intconv.Wrap[int32](rows*streams*dim)), wByte(bufs, op.InBOffset, streams*streams*4), wByte(bufs, op.AuxOffset, streams*4),
			actF(bufs, op.InAOffset, intconv.Wrap[int32](rows*dim)),
		},
		constOffsets: []int64{pool.add(rows), pool.add(streams), pool.add(dim)},
		barrierAfter: true,
	}}, 1, nil
}

// compileDeltaProduct lowers the OP_DELTA_PRODUCT micro-op at i to one delta_product_kernel dispatch, one threadgroup
// per head of every sequence, and reports how many micro-ops it consumed.
func compileDeltaProduct(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	if err := checkStreamKernels(driver, i); err != nil {
		return nil, 0, err
	}
	if bufs.DeltaNetState == nil || bufs.SeqPos == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_DELTA_PRODUCT at index %d needs bufs.DeltaNetState and bufs.SeqPos", i)
	}
	op := ops[i]
	seqs, rowsPerSeq, heads, updates := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK), op.Pad[0]
	d := program.DeltaProduct{Heads: int(heads), Updates: int(updates)}
	rows := intconv.Wrap[int32](seqs * rowsPerSeq)
	outDim := heads * program.DELTA_PRODUCT_VALUE
	return []plannedCmd{{
		kernel: backend.KERNEL_DELTA_PRODUCT,
		grid:   [3]uint32{seqs * heads, 1, 1}, tg: [3]uint32{program.DELTA_PRODUCT_VALUE, 1, 1},
		bufArgs: []backend.DevicePtr{
			deltaStateF(bufs, program.Join64(op.Pad[1], op.Pad[2]), int64(seqs)*int64(d.StateFloats())),
			actF(bufs, op.InAOffset, rows*intconv.To[int32](d.MixedDim())), actF(bufs, op.InBOffset, rows*intconv.To[int32](d.ControlDim())),
			wByte(bufs, op.AuxOffset, heads*4), wByte(bufs, op.IndexOffset, heads*4), wByte(bufs, program.Join64(op.Pad[3], op.Pad[4]), outDim*4),
			actF(bufs, op.OutOffset, rows*intconv.Wrap[int32](outDim)), bufs.SeqPos,
		},
		constOffsets: []int64{
			pool.add(rowsPerSeq), pool.add(seqs), pool.add(heads), pool.add(updates), pool.add(op.ScalarParam1), pool.add(op.ScalarParam2),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileTokenSelect lowers the OP_TOKEN_SELECT micro-op at i to token_select kernel dispatches for the pool's KV
// format, one threadgroup per row and one dispatch per program.TokenSelectRows rows, which share the score scratch,
// and reports how many micro-ops it consumed.
func compileTokenSelect(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	if err := checkStreamKernels(driver, i); err != nil {
		return nil, 0, err
	}
	if err := checkTokenPool(bufs, i); err != nil {
		return nil, 0, err
	}
	op := ops[i]
	rows, heads, keyDim, top, slots := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK), op.Pad[0], op.Pad[1]
	pass := intconv.To[uint32](program.TokenSelectRows(int(rows), int(slots)))
	var cmds []plannedCmd
	for first := uint32(0); first < rows; first += pass {
		n := min(pass, rows-first)
		cmds = append(cmds, plannedCmd{
			kernel: backend.TokenSelectKernel(bufs.KVQuantFmt),
			grid:   [3]uint32{n, 1, 1}, tg: [3]uint32{256, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, intconv.Wrap[int32](rows*heads*keyDim)), actF(bufs, op.InBOffset, intconv.Wrap[int32](rows*heads)), kvPlane(bufs, op.AuxOffset),
				actF(bufs, op.IndexOffset, intconv.Wrap[int32](pass*slots)), actF(bufs, op.OutOffset, intconv.Wrap[int32](rows)*intconv.To[int32](program.TokenMaskWords(int(slots)))),
				bufs.State, bufs.SeqPos,
			},
			constOffsets: []int64{pool.add(first), pool.add(n), pool.add(heads), pool.add(keyDim), pool.add(top), pool.add(slots)},
			barrierAfter: true,
		})
	}
	return cmds, 1, nil
}

// compileFlashAttentionMasked lowers the OP_FLASH_ATTENTION_MASKED micro-op at i to one flash_attention_masked kernel
// dispatch for the pool's KV format and reports how many micro-ops it consumed. A threadgroup reads the marked keys
// once for up to program.FLASH_MASKED_HEAD_GROUP query heads of a K/V head; few rows would leave most of the device
// idle that way, so there every query head gets a threadgroup of its own.
func compileFlashAttentionMasked(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	if err := checkStreamKernels(driver, i); err != nil {
		return nil, 0, err
	}
	if err := checkTokenPool(bufs, i); err != nil {
		return nil, 0, err
	}
	op := ops[i]
	rows, heads, headDim, kvHeads, slots := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK), op.Pad[0], op.Pad[1]
	groups := heads / min(heads/kvHeads, program.FLASH_MASKED_HEAD_GROUP)
	if rows*heads <= flashMaskedSpread {
		groups = heads
	}
	n := intconv.Wrap[int32](rows * heads * headDim)
	return []plannedCmd{{
		kernel: backend.FlashAttentionMaskedKernel(bufs.KVQuantFmt),
		grid:   [3]uint32{groups, rows, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, n), kvPlane(bufs, op.AuxOffset), kvPlane(bufs, op.InBOffset),
			actF(bufs, op.IndexOffset, intconv.Wrap[int32](rows)*intconv.To[int32](program.TokenMaskWords(int(slots)))), actF(bufs, op.OutOffset, n), bufs.State, bufs.SeqPos,
		},
		constOffsets: []int64{pool.add(rows), pool.add(heads), pool.add(kvHeads), pool.add(headDim), pool.add(slots), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}
