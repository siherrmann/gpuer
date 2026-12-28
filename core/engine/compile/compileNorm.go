package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

const (
	ADD_NORM_THREADS = uint32(256) // threadgroup size of the fused add + normalise kernels
)

// compileNorm.go: CompileProgram's normalization opcodes -- program.OP_LAYER_NORM,
// program.OP_RMS_NORM, program.OP_QK_NORM, program.OpL2NormQK. Split out of compile.go (which had grown
// to 2846 lines and a 47-case switch) the same way platform/metal/math.go
// was split into mathNorm.go/mathGemm.go/etc. -- one file per opcode family,
// same package, no new import edge. See compile.go's own top-of-file comment
// for the full file map.
//
// Every compileXxx function here follows CompileProgram's one uniform
// contract: given the op stream and the index of the op to compile, return
// the planned command(s) it produces and how many source ops it consumed
// (almost always 1; program.OP_ADD_RESIDUAL's add-then-norm fusion lookahead is the
// one exception in this file). The caller (CompileProgram's switch) does
// `planned = append(planned, cmds...); i += consumed` uniformly for every
// opcode, so no case here manages `i` itself.

// addNormThreads is add_rmsnorm_kernel's threadgroup size. It MUST
// equal MG_RMSNORM_WIDE_TG in shaders/rmsnorm.metal, which sizes that kernel's
// cross-simdgroup reduction; dispatching a different width silently drops or
// double-counts part of the sum of squares.

// compileRMSNorm lowers the OP_RMS_NORM micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileRMSNorm(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	batchM := uint32(1)
	if op.DimK > 1 {
		batchM = uint32(op.DimK)
	}
	weightArg := func() backend.DevicePtr {
		if op.Flags&program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT != 0 {
			return actF(bufs, op.InBOffset, op.DimM)
		}
		return wByte(bufs, op.InBOffset, intconv.Wrap[uint32](op.DimM)*4)
	}
	if op.Flags&program.RMS_NORM_ADD_RESIDUAL_BIT != 0 {
		return []plannedCmd{{
			kernel: backend.KERNEL_RMSNORM_ADD,
			grid:   [3]uint32{batchM, 1, 1}, tg: [3]uint32{ADD_NORM_THREADS, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, op.DimM), weightArg(),
				actF(bufs, op.OutOffset, op.DimM), actF(bufs, op.IndexOffset, op.DimM),
			},
			constOffsets: []int64{
				pool.add(intconv.Wrap[uint32](op.DimM)),
				pool.add(uint32(op.Flags & 0xFF)),
				pool.add(op.ScalarParam1),
			},
			barrierAfter: true,
		}}, 1, nil
	}
	if op.Flags&^(uint32(0xFF)|program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT) != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_RMS_NORM at index %d has unrecognized flag bits 0x%x", i, op.Flags&^(uint32(0xFF)|program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT))
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_RMSNORM,
		grid:   [3]uint32{batchM, 1, 1}, tg: [3]uint32{ADD_NORM_THREADS, 1, 1},
		bufArgs: []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), weightArg(), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](op.DimM)),
			pool.add(uint32(op.Flags & 0xFF)),
			pool.add(op.ScalarParam1),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileLayerNorm lowers the OP_LAYER_NORM micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileLayerNorm(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows := uint32(1)
	if op.DimK > 0 {
		rows = uint32(op.DimK)
	}
	n := op.DimM * int32(rows)
	return []plannedCmd{{
		kernel: backend.KERNEL_LAYERNORM,
		grid:   [3]uint32{rows, 1, 1}, tg: [3]uint32{32, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, n),
			wByte(bufs, op.InBOffset, intconv.Wrap[uint32](op.DimM)*4),
			wByte(bufs, op.AuxOffset, intconv.Wrap[uint32](op.DimM)*4),
			actF(bufs, op.OutOffset, n),
		},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(op.ScalarParam1),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileQKNorm lowers the OP_QK_NORM micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileQKNorm(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	nHeads := intconv.Wrap[uint32](op.DimN)
	nKVHeads := intconv.Wrap[uint32](op.DimM)
	headDim := intconv.Wrap[uint32](op.DimK)
	qElems := intconv.Wrap[int32](nHeads * headDim)
	kElems := intconv.Wrap[int32](nKVHeads * headDim)
	var vArg backend.DevicePtr
	if op.ScalarParam2 > 0 {
		vArg = actF(bufs, uint64(op.ScalarParam2), kElems)
	}
	if op.Flags&program.QK_NORM_FUSE_V_CACHE_BIT != 0 {
		if bufs.KVQuant != nil {
			return nil, 0, fmt.Errorf("CompileProgram: OP_QK_NORM at index %d fuses the V-cache write into fp32 KV, which a quantized KV pool does not have -- build the graph with a separate KVStore (blocks.LayerConfig.KVQuantized)", i)
		}
		return []plannedCmd{{
			kernel: backend.KERNEL_QKNORM_KVSTORE,
			grid:   [3]uint32{16, 1, 1}, tg: [3]uint32{32, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.OutOffset, qElems), actF(bufs, op.InAOffset, kElems),
				wByte(bufs, op.InBOffset, headDim*4), wByte(bufs, op.AuxOffset, headDim*4),
				vArg, kvF(bufs, op.IndexOffset, 0), bufs.State,
			},
			constOffsets: []int64{
				pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim), pool.add(op.ScalarParam1),
				pool.add(uint32(op.Flags & 0xFF)), pool.add(uint32(op.ScalarParam3)),
				pool.add(boolU32(op.Flags&program.QK_NORM_CIRCULAR_BIT != 0)),
			},
			barrierAfter: true,
		}}, 1, nil
	}
	if op.Flags&^uint32(0x1FF) != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_QK_NORM at index %d has unrecognized flag bits 0x%x", i, op.Flags&^uint32(0x1FF))
	}
	qkGroups := nHeads
	if qkGroups > 1024 {
		qkGroups = 1024
	}
	if qkGroups == 0 {
		qkGroups = 1
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_QKNORM,
		grid:   [3]uint32{qkGroups, 1, 1}, tg: [3]uint32{32, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.OutOffset, qElems), actF(bufs, op.InAOffset, kElems),
			wByte(bufs, op.InBOffset, headDim*4), wByte(bufs, op.AuxOffset, headDim*4),
			vArg,
		},
		constOffsets: []int64{pool.add(nHeads), pool.add(nKVHeads), pool.add(headDim), pool.add(op.ScalarParam1), pool.add(uint32(op.Flags & 0xFF))},
		barrierAfter: true,
	}}, 1, nil
}

// compileL2NormQK lowers the OP_L_2_NORM_QK micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileL2NormQK(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	seqLen := intconv.Wrap[uint32](op.DimM)
	numHeads := intconv.Wrap[uint32](op.DimN)
	headDim := intconv.Wrap[uint32](op.DimK)
	totalRows := seqLen * numHeads
	groups := minU32(totalRows, 1024)
	if groups == 0 {
		groups = 1
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_L2NORM_QK,
		grid:   [3]uint32{groups, 1, 1}, tg: [3]uint32{32, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.OutOffset, intconv.Wrap[int32](totalRows*headDim)),
		},
		constOffsets: []int64{
			pool.add(seqLen), pool.add(numHeads), pool.add(headDim), pool.add(op.ScalarParam1),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileAddResidual lowers the OP_ADD_RESIDUAL micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileAddResidual(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if i+1 < len(ops) {
		nx := ops[i+1]
		if program.VMOpCode(nx.OpCode) == program.OP_RMS_NORM &&
			nx.InAOffset == op.OutOffset &&
			nx.DimK > 0 && op.DimM == nx.DimM*nx.DimK &&
			nx.Flags&^(uint32(0xFF)|program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT) == 0 {
			normWeight := wByte(bufs, nx.InBOffset, intconv.Wrap[uint32](nx.DimM)*4)
			if nx.Flags&program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT != 0 {
				normWeight = actF(bufs, nx.InBOffset, nx.DimM)
			}
			return []plannedCmd{{
				kernel: backend.KERNEL_ADD_RMSNORM,
				grid:   [3]uint32{uint32(nx.DimK), 1, 1}, tg: [3]uint32{ADD_NORM_THREADS, 1, 1},
				bufArgs: []backend.DevicePtr{
					actF(bufs, op.InAOffset, op.DimM),
					actF(bufs, op.InBOffset, op.DimM),
					actF(bufs, op.OutOffset, op.DimM),
					normWeight,
					actF(bufs, nx.OutOffset, op.DimM),
				},
				constOffsets: []int64{
					pool.add(intconv.Wrap[uint32](nx.DimM)),
					pool.add(uint32(nx.Flags & 0xFF)),
					pool.add(nx.ScalarParam1),
					pool.add(op.ScalarParam1),
				},
				barrierAfter: true,
			}}, 2, nil
		}
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_ADD_SCALED,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 1023) / 1024), 1, 1}, tg: [3]uint32{1024, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.InBOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}
