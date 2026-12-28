package compile

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileRMSNormGrouped lowers the OP_RMS_NORM_GROUPED micro-op at i to one rmsnorm_grouped_kernel dispatch, one
// threadgroup per group of every row, and reports how many micro-ops it consumed.
func compileRMSNormGrouped(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	dim, groups, rows := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	n := intconv.Wrap[int32](rows * groups * dim)
	return []plannedCmd{{
		kernel: backend.KERNEL_RMSNORM_GROUPED,
		grid:   [3]uint32{rows * groups, 1, 1}, tg: [3]uint32{ADD_NORM_THREADS, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, n), wByte(bufs, op.InBOffset, groups*dim*4), actF(bufs, op.OutOffset, n),
		},
		constOffsets: []int64{pool.add(dim), pool.add(groups), pool.add(op.Flags & 0xFF), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}

// compileHCMix lowers the OP_HC_MIX micro-op at i to one hc_mix_kernel dispatch and reports how many micro-ops it
// consumed.
func compileHCMix(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows, streams, dim := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	return []plannedCmd{{
		kernel: backend.KERNEL_HC_MIX,
		grid:   [3]uint32{(rows*dim + 255) / 256, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.Wrap[int32](rows*streams*dim)), actF(bufs, op.InBOffset, intconv.Wrap[int32](rows*streams*dim)),
			actF(bufs, op.OutOffset, intconv.Wrap[int32](rows*dim)),
		},
		constOffsets: []int64{pool.add(rows), pool.add(streams), pool.add(dim)},
		barrierAfter: true,
	}}, 1, nil
}

// compileSigmoidGatedAdd lowers the OP_SIGMOID_GATED_ADD micro-op at i to one sigmoid_gated_add_kernel dispatch and
// reports how many micro-ops it consumed.
func compileSigmoidGatedAdd(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows, streams, dim := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	return []plannedCmd{{
		kernel: backend.KERNEL_SIGMOID_GATED_ADD,
		grid:   [3]uint32{(rows*streams*dim + 255) / 256, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.Wrap[int32](rows*dim)), actF(bufs, op.InBOffset, intconv.Wrap[int32](rows*streams)),
			actF(bufs, op.OutOffset, intconv.Wrap[int32](rows*streams*dim)),
		},
		constOffsets: []int64{pool.add(rows), pool.add(streams), pool.add(dim), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}

// compilePLENgramGate lowers the OP_PLE_NGRAM_GATE micro-op at i to one ple_ngram_gate_kernel dispatch, one
// threadgroup per (row, stream), and reports how many micro-ops it consumed.
func compilePLENgramGate(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows, streams, dim := intconv.Wrap[uint32](op.DimM), intconv.Wrap[uint32](op.DimN), intconv.Wrap[uint32](op.DimK)
	n := intconv.Wrap[int32](rows * streams * dim)
	return []plannedCmd{{
		kernel: backend.KERNEL_PLE_NGRAM_GATE,
		grid:   [3]uint32{rows * streams, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, n), actF(bufs, op.InBOffset, n), actF(bufs, op.AuxOffset, intconv.Wrap[int32](rows*dim)),
			actF(bufs, op.OutOffset, n),
		},
		constOffsets: []int64{pool.add(streams), pool.add(dim)},
		barrierAfter: true,
	}}, 1, nil
}
