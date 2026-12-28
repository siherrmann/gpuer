package compile

import (
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileFused.go: peephole fusions of consecutive M=1 Q4_1 projections (routed-expert models). A decode step of
// such a model is launch-bound, and its attention (Q, K, V) and SwiGLU MLP (gate, up, activation) each emit a run of
// ops that read the same vector; fusing a run is exact (every output row is still the same dot product) and saves
// two launches per run. Other quant types never reach here.

func isQ41Gemv(op program.VMMicroOp) bool {
	return program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMV && op.Flags == uint32(program.QUANT_Q_4_1) && op.DimM%32 == 0
}

// overlap reports whether the float ranges [a, a+na) and [b, b+nb) intersect.
func overlap(a uint64, na int32, b uint64, nb int32) bool {
	return a < b+intconv.To[uint64](nb) && b < a+intconv.To[uint64](na)
}

// compileQ41Fused tries to fuse the run of Q4_1 GEMV ops starting at ops[i]:
//   - gate GEMV, up GEMV (same input, same shape) + the SwiGLU consuming both -> gemv_gate_up_q4_1 (3 ops -> 1)
//   - three GEMVs over the same input (Q/K/V projections) -> gemv_x3_q4_1 (3 ops -> 1)
//
// ok is false when the run does not match (the caller then compiles ops[i] on its own).
func compileQ41Fused(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool) (cmds []plannedCmd, consumed int, ok bool) {
	a := ops[i]
	if !isQ41Gemv(a) || i+2 >= len(ops) {
		return nil, 0, false
	}
	b, c := ops[i+1], ops[i+2]
	rowBytes := intconv.Wrap[uint32](a.DimM) / 32 * 20

	// gate + up + SwiGLU
	if isQ41Gemv(b) && b.InAOffset == a.InAOffset && b.DimM == a.DimM && b.DimN == a.DimN &&
		program.VMOpCode(c.OpCode) == program.OP_SWI_GLU && c.InAOffset == a.OutOffset && c.InBOffset == b.OutOffset && c.DimM == a.DimN &&
		!overlap(a.InAOffset, a.DimM, c.OutOffset, c.DimM) && a.OutOffset != b.OutOffset {
		return []plannedCmd{{
			kernel: backend.KERNEL_GEMV_GATE_UP_Q4_1,
			grid:   [3]uint32{(intconv.Wrap[uint32](a.DimN) + 7) / 8, 1, 1}, tg: [3]uint32{64, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, a.InAOffset, a.DimM), wByte(bufs, a.InBOffset, intconv.Wrap[uint32](a.DimN)*rowBytes), wByte(bufs, b.InBOffset, intconv.Wrap[uint32](b.DimN)*rowBytes),
				actF(bufs, c.OutOffset, a.DimN),
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](a.DimM)), pool.add(intconv.Wrap[uint32](a.DimN))},
			barrierAfter: true,
		}}, 3, true
	}

	// three projections of one input
	if isQ41Gemv(b) && isQ41Gemv(c) && b.InAOffset == a.InAOffset && c.InAOffset == a.InAOffset && b.DimM == a.DimM && c.DimM == a.DimM &&
		a.DimN%4 == 0 && b.DimN%4 == 0 && c.DimN%4 == 0 {
		for _, o := range []program.VMMicroOp{a, b, c} {
			if overlap(a.InAOffset, a.DimM, o.OutOffset, o.DimN) {
				return nil, 0, false
			}
		}
		if overlap(a.OutOffset, a.DimN, b.OutOffset, b.DimN) || overlap(a.OutOffset, a.DimN, c.OutOffset, c.DimN) || overlap(b.OutOffset, b.DimN, c.OutOffset, c.DimN) {
			return nil, 0, false
		}
		total := intconv.Wrap[uint32](a.DimN + b.DimN + c.DimN)
		return []plannedCmd{{
			kernel: backend.KERNEL_GEMV_X3_Q4_1,
			grid:   [3]uint32{(total + 7) / 8, 1, 1}, tg: [3]uint32{64, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, a.InAOffset, a.DimM),
				wByte(bufs, a.InBOffset, intconv.Wrap[uint32](a.DimN)*rowBytes), wByte(bufs, b.InBOffset, intconv.Wrap[uint32](b.DimN)*rowBytes), wByte(bufs, c.InBOffset, intconv.Wrap[uint32](c.DimN)*rowBytes),
				actF(bufs, a.OutOffset, a.DimN), actF(bufs, b.OutOffset, b.DimN), actF(bufs, c.OutOffset, c.DimN),
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](a.DimM)), pool.add(intconv.Wrap[uint32](a.DimN)), pool.add(intconv.Wrap[uint32](b.DimN)), pool.add(intconv.Wrap[uint32](c.DimN))},
			barrierAfter: true,
		}}, 3, true
	}
	return nil, 0, false
}
