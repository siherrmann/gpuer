package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileElementwise.go: CompileProgram's simple elementwise/activation
// opcodes -- program.OP_SWI_GLU/program.OP_GE_GLU, program.OP_GELU, program.OP_SI_LU, program.OpSigmoid, program.OP_ELEMENTWISE_MUL,
// program.OP_ADD_BIAS, program.OP_SCALE, program.OP_ELEMENTWISE_ADD, program.OP_CLAMP, program.OP_QUICK_GELU. See
// compile.go's own top-of-file comment for the full file map and
// compileNorm.go for the shared per-opcode function contract every
// compileXxx here follows.

// compileGLU lowers the OP_SWI_GLU and OP_GE_GLU micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileGLU(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	kernel := backend.KERNEL_SWIGLU
	if program.VMOpCode(op.OpCode) == program.OP_GE_GLU {
		kernel = backend.KERNEL_GEGLU
	}
	return []plannedCmd{{
		kernel: kernel,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 1023) / 1024), 1, 1}, tg: [3]uint32{1024, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.InBOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM))},
		barrierAfter: true,
	}}, 1, nil
}

// compileGELU lowers the OP_GELU micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileGELU(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_GELU,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 1023) / 1024), 1, 1}, tg: [3]uint32{1024, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM))},
		barrierAfter: true,
	}}, 1, nil
}

// compileSiLU lowers the OP_SI_LU micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileSiLU(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_SILU,
		grid:   [3]uint32{intconv.Wrap[uint32](((op.DimM+3)/4 + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM))},
		barrierAfter: true,
	}}, 1, nil
}

// compileSigmoid lowers the OP_SIGMOID micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileSigmoid(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_SIGMOID,
		grid:   [3]uint32{intconv.Wrap[uint32](((op.DimM+3)/4 + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM))},
		barrierAfter: true,
	}}, 1, nil
}

// compileElementwiseMul lowers the OP_ELEMENTWISE_MUL micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileElementwiseMul(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_MUL,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 1023) / 1024), 1, 1}, tg: [3]uint32{1024, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.InBOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM))},
		barrierAfter: true,
	}}, 1, nil
}

// compileAddBias lowers the OP_ADD_BIAS micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileAddBias(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows := op.DimM
	if rows < 1 {
		rows = 1
	}
	cols := op.DimN
	total := rows * cols
	return []plannedCmd{{
		kernel: backend.KERNEL_BIAS_ADD,
		grid:   [3]uint32{uint32(rows), intconv.Wrap[uint32]((cols + 255) / 256), 1}, tg: [3]uint32{1, 256, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, total),
			wByte(bufs, op.InBOffset, intconv.Wrap[uint32](cols)*4),
			actF(bufs, op.OutOffset, total),
		},
		constOffsets: []int64{pool.add(uint32(rows)), pool.add(intconv.Wrap[uint32](cols))},
		barrierAfter: true,
	}}, 1, nil
}

// compileScale lowers the OP_SCALE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileScale(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_SCALE,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 1023) / 1024), 1, 1}, tg: [3]uint32{1024, 1, 1},
		bufArgs:      []backend.DevicePtr{actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM)},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(op.ScalarParam1)},
		barrierAfter: true,
	}}, 1, nil
}

// compileElementwiseAdd lowers the OP_ELEMENTWISE_ADD micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileElementwiseAdd(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_ADD,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.InBOffset, op.DimM),
			actF(bufs, op.OutOffset, op.DimM),
		},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM))},
		barrierAfter: true,
	}}, 1, nil
}

// compileClamp lowers the OP_CLAMP micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileClamp(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_CLAMP,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM),
		},
		constOffsets: []int64{
			pool.add(op.ScalarParam1), pool.add(op.ScalarParam2), pool.add(intconv.Wrap[uint32](op.DimM)),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileQuickGELU lowers the OP_QUICK_GELU micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileQuickGELU(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if op.Flags&program.QUICK_GELU_PLAIN_BIT == 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_QUICK_GELU at index %d is the gated form, which has no kernel; use program.ProgramBuilder.QuickGELUPlain", i)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_QUICK_GELU,
		grid:   [3]uint32{intconv.To[uint32]((int(op.DimM+3)/4 + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, op.DimM), actF(bufs, op.OutOffset, op.DimM),
		},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM))},
		barrierAfter: true,
	}}, 1, nil
}
