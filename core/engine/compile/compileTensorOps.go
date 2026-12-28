package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileTensorOps.go: CompileProgram's generic tensor-shape opcodes --
// program.OP_SLICE, program.OP_TRANSPOSE_PERMUTE, program.OP_SOFTMAX_ROWS. See compile.go's own
// top-of-file comment for the full file map and compileNorm.go for the
// shared per-opcode function contract every compileXxx here follows.

// compileSlice lowers the OP_SLICE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileSlice(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	outerDim, innerDim, sliceStart := op.DimM, op.DimN, op.DimK
	sliceLen := intconv.Wrap[int32](op.Pad[0])
	return []plannedCmd{{
		kernel: backend.KERNEL_SLICE,
		grid:   [3]uint32{intconv.To[uint32]((int(outerDim*sliceLen) + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, outerDim*innerDim),
			actF(bufs, op.OutOffset, outerDim*sliceLen),
		},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](outerDim)), pool.add(intconv.Wrap[uint32](innerDim)),
			pool.add(intconv.Wrap[uint32](sliceStart)), pool.add(intconv.Wrap[uint32](sliceLen)),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileTransposePermute lowers the OP_TRANSPOSE_PERMUTE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileTransposePermute(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	sh := [4]int32{op.DimM, op.DimN, op.DimK, intconv.Wrap[int32](op.Pad[0])}
	var p4 [4]int32
	for k := 0; k < 4; k++ {
		p4[k] = int32((op.Flags >> (uint(k) * 2)) & 0x3)
	}
	total := sh[0] * sh[1] * sh[2] * sh[3]
	if total <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_TRANSPOSE_PERMUTE at index %d has empty shape %v", i, sh)
	}
	inS := [4]int32{0, 0, 0, 1}
	inS[2] = sh[3]
	inS[1] = inS[2] * sh[2]
	inS[0] = inS[1] * sh[1]
	outShape := [4]int32{sh[p4[0]], sh[p4[1]], sh[p4[2]], sh[p4[3]]}
	outS := [4]int32{0, 0, 0, 1}
	outS[2] = outShape[3]
	outS[1] = outS[2] * outShape[2]
	outS[0] = outS[1] * outShape[1]
	return []plannedCmd{{
		kernel: backend.KERNEL_TRANSPOSE_PERMUTE,
		grid:   [3]uint32{intconv.To[uint32]((int(total) + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, total), actF(bufs, op.OutOffset, total),
		},
		constOffsets: []int64{
			pool.add(uint32(4)), pool.add(uint32(total)),
			pool.add(intconv.Wrap[uint32](inS[0]), intconv.Wrap[uint32](inS[1]), intconv.Wrap[uint32](inS[2]), intconv.Wrap[uint32](inS[3])),
			pool.add(intconv.Wrap[uint32](outS[0]), intconv.Wrap[uint32](outS[1]), intconv.Wrap[uint32](outS[2]), intconv.Wrap[uint32](outS[3])),
			pool.add(intconv.Wrap[uint32](p4[0]), intconv.Wrap[uint32](p4[1]), intconv.Wrap[uint32](p4[2]), intconv.Wrap[uint32](p4[3])),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileSoftmaxRows lowers the OP_SOFTMAX_ROWS micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileSoftmaxRows(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	kernel := backend.KERNEL_SOFTMAX
	consts := []int64{
		pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(intconv.Wrap[uint32](op.DimN)), pool.add(op.ScalarParam1),
	}
	if op.Flags&program.SOFTMAX_CAUSAL_BIT != 0 {
		kernel = backend.KERNEL_SOFTMAX_CAUSAL
		consts = append(consts, pool.add(op.Pad[0]))
	}
	return []plannedCmd{{
		kernel: kernel,
		grid:   [3]uint32{intconv.Wrap[uint32](op.DimM), 1, 1}, tg: [3]uint32{32, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, op.DimM*op.DimN),
			actF(bufs, op.OutOffset, op.DimM*op.DimN),
		},
		constOffsets: consts,
		barrierAfter: true,
	}}, 1, nil
}
