package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileHadamard lowers the OP_HADAMARD micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileHadamard(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	rows, width, block := op.DimM, op.DimN, op.DimK
	if bufs.HadamardSigns == nil && op.Flags&(program.HADAMARD_SIGNS_BEFORE|program.HADAMARD_SIGNS_AFTER) != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_HADAMARD at index %d needs PlannedBuffers.HadamardSigns", i)
	}
	if rows <= 0 || block <= 0 || block > 1024 || block&(block-1) != 0 || width < block || width%block != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_HADAMARD at index %d has unsupported geometry (rows=%d width=%d block=%d)", i, rows, width, block)
	}
	perm := op.Pad[1]
	if perm != 0 && op.InAOffset == op.OutOffset {
		return nil, 0, fmt.Errorf("CompileProgram: OP_HADAMARD at index %d permutes and cannot run in place", i)
	}
	signs := bufs.HadamardSigns
	if signs != nil && op.Flags&(program.HADAMARD_SIGNS_BEFORE|program.HADAMARD_SIGNS_AFTER) != 0 {
		signs = signs.Offset(int64(op.Pad[0])*4, int64(width)*4)
	} else {
		signs = actF(bufs, op.InAOffset, 1) // bound but never read: the transform takes no signs
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_HADAMARD_TRANSFORM,
		grid:   [3]uint32{intconv.Wrap[uint32](width / block), uint32(rows), 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, rows*width), actF(bufs, op.OutOffset, rows*width), signs,
		},
		constOffsets: []int64{
			pool.add(uint32(rows)), pool.add(intconv.Wrap[uint32](width)), pool.add(uint32(block)), pool.add(op.Flags), pool.add(perm),
		},
		barrierAfter: true,
	}}, 1, nil
}
