package compile

import (
	"fmt"
	"math"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileSampling.go: CompileProgram's per-layer-embedding opcode,
// program.OpPLEUpdate. See compile.go's own top-of-file comment for the full
// file map and compileNorm.go for the shared per-opcode function contract every
// compileXxx here follows.
//
// This file used to hold the GPU-resident decode loop's opcodes too
// (OpAdvancePos and OP_LM_HEAD_SAMPLE_BATCHED, with the LMHeadNumGroups helper
// sizing its two-phase reduce). They were removed along with the single-dispatch
// "folded" decode that was their only caller: the engine decodes with the
// compiled decode program (final norm, LM head, device sampler; sampler_round_kernel),
// not with host-side sampling.

// plePerLaneDims is how many dims of a per-layer embedding row each of the 32 lanes of ple_update_batched_kernel holds;
// a wider row would leave its tail unwritten and normalise over its head only.
const plePerLaneDims = 8

// compilePLEUpdate lowers the OP_PLE_UPDATE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compilePLEUpdate(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if bufs.PLETokenEmbd == nil && bufs.PLEModelProj == nil {
		return nil, 1, nil
	}
	if bufs.State == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_PLE_UPDATE at index %d needs bufs.State (activeBatchSize)", i)
	}
	pleDimM := op.DimM
	pleDimN := op.DimN
	pleDimK := op.DimK
	projScale := op.ScalarParam1
	if projScale == 0 {
		projScale = float32(1.0 / math.Sqrt(float64(pleDimK)))
	}
	if h, ok := driver.(interface{ PLEProjWMMA() bool }); ok && h.PLEProjWMMA() && bufs.PLEModelProj != nil && bufs.RowsPerSeq >= 16 {
		totalN := pleDimM * pleDimN
		return []plannedCmd{{
			kernel: backend.KERNEL_PLE_PROJ_WMMA,
			grid:   [3]uint32{intconv.Wrap[uint32]((totalN + 63) / 64), 8, 1}, tg: [3]uint32{256, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, pleDimK), bufs.PLEModelProj, actF(bufs, op.OutOffset, pleDimM*pleDimN), bufs.State,
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](pleDimM)), pool.add(intconv.Wrap[uint32](pleDimN)), pool.add(intconv.Wrap[uint32](pleDimK)), pool.add(projScale)},
			barrierAfter: true,
		}, {
			kernel: backend.KERNEL_PLE_FINISH,
			grid:   [3]uint32{intconv.Wrap[uint32](pleDimM), 16, 1}, tg: [3]uint32{256, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.IndexOffset, 1), bufs.PLETokenEmbd, bufs.PLEProjNorm, actF(bufs, op.OutOffset, pleDimM*pleDimN), bufs.State,
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](pleDimM)), pool.add(intconv.Wrap[uint32](pleDimN)), pool.add(op.Flags)},
			barrierAfter: true,
		}}, 1, nil
	}
	if h, ok := driver.(interface{ PLEProjGEMV() bool }); ok && h.PLEProjGEMV() && bufs.PLEModelProj != nil && bufs.RowsPerSeq < 16 {
		// Decode / speculative-verification rows: stream the fp32 projection once for all rows
		// (fp32 arithmetic like the scalar kernel) instead of once per row; the finish kernel is
		// shared with the prefill-tile form.
		totalN := pleDimM * pleDimN
		pleBlocks := intconv.Wrap[uint32]((totalN + 7) / 8)
		return []plannedCmd{{
			kernel: backend.KERNEL_PLE_PROJ_GEMV,
			grid:   [3]uint32{pleBlocks, 1, 1}, tg: [3]uint32{256, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, pleDimK), bufs.PLEModelProj, actF(bufs, op.OutOffset, pleDimM*pleDimN), bufs.State,
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](pleDimM)), pool.add(intconv.Wrap[uint32](pleDimN)), pool.add(intconv.Wrap[uint32](pleDimK)), pool.add(projScale)},
			barrierAfter: true,
		}, {
			kernel: backend.KERNEL_PLE_FINISH,
			grid:   [3]uint32{intconv.Wrap[uint32](pleDimM), 16, 1}, tg: [3]uint32{256, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.IndexOffset, 1), bufs.PLETokenEmbd, bufs.PLEProjNorm, actF(bufs, op.OutOffset, pleDimM*pleDimN), bufs.State,
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](pleDimM)), pool.add(intconv.Wrap[uint32](pleDimN)), pool.add(op.Flags)},
			barrierAfter: true,
		}}, 1, nil
	}
	if pleDimN > plePerLaneDims*32 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_PLE_UPDATE at index %d: ple_update_batched_kernel takes a per-layer width up to %d, got %d", i, plePerLaneDims*32, pleDimN)
	}
	pleGroups := intconv.To[uint32](driver.CoreCount())
	if pleGroups == 0 {
		pleGroups = 16
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_PLE_UPDATE_BATCHED,
		grid:   [3]uint32{pleGroups, 1, 1}, tg: [3]uint32{128, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.IndexOffset, 1), actF(bufs, op.InAOffset, pleDimK),
			bufs.PLETokenEmbd, bufs.PLEModelProj, bufs.PLEProjNorm,
			actF(bufs, op.OutOffset, pleDimM*pleDimN), bufs.State,
		},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](pleDimM)), pool.add(intconv.Wrap[uint32](pleDimN)), pool.add(intconv.Wrap[uint32](pleDimK)),
			pool.add(projScale), pool.add(op.Flags),
		},
		barrierAfter: true,
	}}, 1, nil
}
