package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileGEMV.go: CompileProgram's GEMV/GEMM opcodes -- program.OP_Q_4_KGEMV,
// program.OpQ6KGEMV/program.OpDenseGEMV, program.OP_Q_4_KGEMM/program.OpQ6KGEMM/program.OP_DENSE_GEMM. See compile.go's
// own top-of-file comment for the full file map and compileNorm.go for the
// shared per-opcode function contract every compileXxx here follows.

// q4kRowStride is the packed byte stride of one q4_K weight row of inDim
// elements (144 bytes per 256-element super-block).
func q4kRowStride(inDim int32) int64 {
	numSB := (int64(inDim) + 255) / 256
	return numSB * 144
}

// q6kRowStride is the packed byte stride of one q6_K weight row of inDim
// elements (210 bytes per 256-element super-block).
func q6kRowStride(inDim int32) int64 {
	numSB := (int64(inDim) + 255) / 256
	return numSB * 210
}

// gemvM1Dispatch picks the single-row GEMV kernel for an opcode and weight
// format and returns it with its grid, threadgroup size and whether the
// dispatch needs a barrier after it.
func gemvM1Dispatch(driver backend.GPUDriver, opCode program.VMOpCode, quant program.VMQuantType, outDim int32) (string, [3]uint32, [3]uint32, bool) {
	var kernel string
	rowsPerTG := uint32(4)
	switch opCode {
	case program.OP_Q_4_KGEMM:
		kernel = backend.KERNEL_GEMV_Q4_K
	case program.OP_Q_6_KGEMM:
		kernel = backend.KERNEL_GEMV_Q6_K
	default:
		switch quant {
		case program.QUANT_FP_32:
			kernel, rowsPerTG = backend.KERNEL_GEMV_F32, 0
		case program.QUANT_BF_16:
			return backend.KERNEL_GEMV_BF16, [3]uint32{intconv.Wrap[uint32](outDim), 1, 1}, [3]uint32{1024, 1, 1}, true
		case program.QUANT_FP_16:
			return backend.KERNEL_GEMV_F16, [3]uint32{intconv.Wrap[uint32](outDim), 1, 1}, [3]uint32{1024, 1, 1}, true
		case program.QUANT_Q_8_0:
			kernel, rowsPerTG = backend.KERNEL_GEMV_Q8_0, 8
		case program.QUANT_Q_4_0:
			kernel, rowsPerTG = backend.KERNEL_GEMV_Q4_0, 8
		case program.QUANT_Q_4_1:
			kernel, rowsPerTG = backend.KERNEL_GEMV_Q4_1, 8
		case program.QUANT_PQ_2_0:
			kernel, rowsPerTG = backend.KERNEL_GEMV_PQ2_0, 8
		case program.QUANT_Q_5_K:
			kernel = backend.KERNEL_GEMV_Q5_K
		case program.QUANT_Q_4_K:
			kernel = backend.KERNEL_GEMV_Q4_K
		case program.QUANT_Q_6_K:
			kernel = backend.KERNEL_GEMV_Q6_K
		default:
			return "", [3]uint32{}, [3]uint32{}, false
		}
	}
	if rowsPerTG == 0 {
		groups := intconv.To[uint32](driver.CoreCount())
		if groups == 0 {
			groups = 16
		}
		return kernel, [3]uint32{groups, 1, 1}, [3]uint32{256, 1, 1}, true
	}
	return kernel, [3]uint32{(intconv.Wrap[uint32](outDim) + rowsPerTG - 1) / rowsPerTG, 1, 1}, [3]uint32{64, 1, 1}, true
}

// compileQ4KGEMV lowers the OP_Q_4_KGEMV micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileQ4KGEMV(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	sharedIn := op.InAOffset
	var grp []program.VMMicroOp
	j := i
	for j < len(ops) && program.VMOpCode(ops[j].OpCode) == program.OP_Q_4_KGEMV && ops[j].InAOffset == sharedIn {
		grp = append(grp, ops[j])
		j++
	}
	consumed := j - i
	groupSafe := true
	{
		inLo, inHi := intconv.To[int64](sharedIn), intconv.To[int64](sharedIn)+int64(op.DimM)
		type rng struct{ lo, hi int64 }
		var outs []rng
		for _, g := range grp {
			lo, hi := intconv.To[int64](g.OutOffset), intconv.To[int64](g.OutOffset)+int64(g.DimN)
			if lo < inHi && inLo < hi {
				groupSafe = false
			}
			for _, o := range outs {
				if lo < o.hi && o.lo < hi {
					groupSafe = false
				}
			}
			outs = append(outs, rng{lo, hi})
		}
	}
	var planned []plannedCmd
	for gi, gop := range grp {
		rowBytes := q4kRowStride(gop.DimM)
		if gop.Flags == program.GEMV_PINNED_SPLIT_BIT {
			cmds, err := q4kPinnedSplit(gop, i+gi, intconv.To[uint32](rowBytes), bufs, pool, !groupSafe || gi == len(grp)-1)
			if err != nil {
				return nil, 0, err
			}
			planned = append(planned, cmds...)
			continue
		}
		if gop.Flags&program.GEMV_RESIDUAL_ADD_BIT != 0 {
			planned = append(planned, plannedCmd{
				kernel: backend.KERNEL_GEMV_RESIDUAL_Q4_K,
				grid:   [3]uint32{intconv.Wrap[uint32]((gop.DimN + 3) / 4), 1, 1}, tg: [3]uint32{64, 1, 1},
				bufArgs: []backend.DevicePtr{
					actF(bufs, gop.InAOffset, gop.DimM),
					wByte(bufs, gop.InBOffset, intconv.Wrap[uint32](gop.DimN)*intconv.To[uint32](rowBytes)),
					actF(bufs, gop.OutOffset, gop.DimN),
					actF(bufs, gop.IndexOffset, gop.DimN),
				},
				constOffsets: []int64{pool.add(intconv.Wrap[uint32](gop.DimM)), pool.add(intconv.Wrap[uint32](gop.DimN))},
				barrierAfter: !groupSafe || gi == len(grp)-1,
			})
			continue
		}
		if gop.Flags != 0 {
			return nil, 0, fmt.Errorf("CompileProgram: OP_Q4K_GEMV at index %d has unrecognized flag bits 0x%x", i+gi, gop.Flags)
		}
		planned = append(planned, plannedCmd{
			kernel: backend.KERNEL_GEMV_Q4_K,
			grid:   [3]uint32{intconv.Wrap[uint32]((gop.DimN + 3) / 4), 1, 1}, tg: [3]uint32{64, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, gop.InAOffset, gop.DimM),
				wByte(bufs, gop.InBOffset, intconv.Wrap[uint32](gop.DimN)*intconv.To[uint32](rowBytes)),
				actF(bufs, gop.OutOffset, gop.DimN),
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](gop.DimM)), pool.add(intconv.Wrap[uint32](gop.DimN))},
			barrierAfter: !groupSafe || gi == len(grp)-1,
		})
	}
	return planned, consumed, nil
}

// q4kPinnedSplit lowers the pinned-split Q4_K GEMV op at index i: rows [0, DimK)
// read their weights from the pinned-row buffer at AuxOffset, the rest from the
// weights buffer. The two commands write disjoint rows, so only the last one
// takes the group's barrier.
func q4kPinnedSplit(op program.VMMicroOp, i int, rowBytes uint32, bufs PlannedBuffers, pool *constPool, barrier bool) ([]plannedCmd, error) {
	if bufs.PinnedRows == nil {
		return nil, fmt.Errorf("CompileProgram: OP_Q4K_GEMV at index %d uses program.GEMV_PINNED_SPLIT_BIT but bufs.PinnedRows is nil (needs the pinned-row store bound into it)", i)
	}
	if op.DimN <= 0 {
		return nil, fmt.Errorf("CompileProgram: OP_Q4K_GEMV at index %d uses program.GEMV_PINNED_SPLIT_BIT with DimN=0", i)
	}
	pinnedRows := min(max(op.DimK, 0), op.DimN)
	cmd := func(w backend.DevicePtr, outOff uint64, rows int32) plannedCmd {
		return plannedCmd{
			kernel: backend.KERNEL_GEMV_Q4_K,
			grid:   [3]uint32{intconv.Wrap[uint32]((rows + 3) / 4), 1, 1}, tg: [3]uint32{64, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, op.DimM),
				w,
				actF(bufs, outOff, rows),
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(intconv.Wrap[uint32](rows))},
		}
	}
	var planned []plannedCmd
	if pinnedRows > 0 {
		planned = append(planned, cmd(pinnedByte(bufs, op.AuxOffset, uint32(pinnedRows)*rowBytes), op.OutOffset, pinnedRows))
	}
	if coldRows := op.DimN - pinnedRows; coldRows > 0 {
		planned = append(planned, cmd(wByte(bufs, op.InBOffset+uint64(pinnedRows)*uint64(rowBytes), uint32(coldRows)*rowBytes), op.OutOffset+uint64(pinnedRows), coldRows))
	}
	planned[len(planned)-1].barrierAfter = barrier
	return planned, nil
}

// compileQ6KDenseGEMV lowers the OP_Q_6_KGEMV and OP_DENSE_GEMV micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileQ6KDenseGEMV(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	if cmds, n, ok := compileQ41Fused(ops, i, bufs, pool); ok {
		return cmds, n, nil
	}
	pinnedSplit := op.Flags&program.GEMV_PINNED_SPLIT_BIT != 0
	if op.Flags&^(uint32(0xFF)|program.GEMV_PINNED_SPLIT_BIT) != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: opcode %d at index %d has unrecognized flag bits 0x%x", op.OpCode, i, op.Flags&^(uint32(0xFF)|program.GEMV_PINNED_SPLIT_BIT))
	}
	kernel := backend.KERNEL_GEMV_Q6_K
	var wSize uint32
	rowsPerTG := uint32(4)
	halfOneTGPerRow := false
	if program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMV {
		switch program.VMQuantType(op.Flags & 0xFF) {
		case program.QUANT_FP_32:
			kernel = backend.KERNEL_GEMV_F32
			rowsPerTG = 0
			wSize = intconv.Wrap[uint32](op.DimM) * intconv.Wrap[uint32](op.DimN) * 4
		case program.QUANT_BF_16:
			kernel = backend.KERNEL_GEMV_BF16
			rowsPerTG = 0
			halfOneTGPerRow = true
			wSize = intconv.Wrap[uint32](op.DimM) * intconv.Wrap[uint32](op.DimN) * 2
		case program.QUANT_FP_16:
			kernel = backend.KERNEL_GEMV_F16
			rowsPerTG = 0
			halfOneTGPerRow = true
			wSize = intconv.Wrap[uint32](op.DimM) * intconv.Wrap[uint32](op.DimN) * 2
		case program.QUANT_Q_8_0:
			kernel = backend.KERNEL_GEMV_Q8_0
			rowsPerTG = 8
			wSize = intconv.Wrap[uint32](op.DimN) * intconv.Wrap[uint32]((op.DimM+31)/32) * 34
		case program.QUANT_Q_4_0:
			kernel = backend.KERNEL_GEMV_Q4_0
			rowsPerTG = 8
			wSize = intconv.Wrap[uint32](op.DimN) * intconv.Wrap[uint32]((op.DimM+31)/32) * 18
		case program.QUANT_Q_4_1:
			kernel = backend.KERNEL_GEMV_Q4_1
			rowsPerTG = 8
			wSize = intconv.Wrap[uint32](op.DimN) * intconv.Wrap[uint32]((op.DimM+31)/32) * 20
		case program.QUANT_PQ_2_0:
			kernel = backend.KERNEL_GEMV_PQ2_0
			rowsPerTG = 8
			wSize = intconv.Wrap[uint32](op.DimN) * intconv.Wrap[uint32]((op.DimM+127)/128) * 34
		case program.QUANT_Q_5_K:
			kernel = backend.KERNEL_GEMV_Q5_K
			wSize = intconv.Wrap[uint32](op.DimN) * intconv.Wrap[uint32]((op.DimM+255)/256) * 176
		default:
			return nil, 0, fmt.Errorf("CompileProgram: OP_DENSE_GEMV at index %d: no ICB batched-decode GEMV kernel for weight quant %d (fp32/fp16/bf16/q8_0/q4_0/pq2_0/q5_K and Q4_K are wired)", i, op.Flags&0xFF)
		}
	} else {
		wSize = intconv.Wrap[uint32](op.DimN) * intconv.To[uint32](q6kRowStride(op.DimM))
	}
	gridFor := func(outDim uint32) ([3]uint32, [3]uint32) {
		if halfOneTGPerRow {
			return [3]uint32{outDim, 1, 1}, [3]uint32{1024, 1, 1}
		}
		if rowsPerTG == 0 {
			gemvGroups := intconv.To[uint32](driver.CoreCount())
			if gemvGroups == 0 {
				gemvGroups = 16
			}
			return [3]uint32{gemvGroups, 1, 1}, [3]uint32{256, 1, 1}
		}
		return [3]uint32{(outDim + rowsPerTG - 1) / rowsPerTG, 1, 1}, [3]uint32{64, 1, 1}
	}
	if !pinnedSplit {
		gvGrid, gvTG := gridFor(intconv.Wrap[uint32](op.DimN))
		return []plannedCmd{{
			kernel: kernel,
			grid:   gvGrid, tg: gvTG,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, op.DimM),
				wByte(bufs, op.InBOffset, wSize),
				actF(bufs, op.OutOffset, op.DimN),
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(intconv.Wrap[uint32](op.DimN))},
			barrierAfter: true,
		}}, 1, nil
	}

	if bufs.PinnedRows == nil {
		return nil, 0, fmt.Errorf("CompileProgram: opcode %d at index %d uses program.GEMV_PINNED_SPLIT_BIT but bufs.PinnedRows is nil (needs the pinned-row store bound into it)", op.OpCode, i)
	}
	rowBytes := wSize
	if op.DimN > 0 {
		rowBytes /= uint32(op.DimN)
	}
	pinnedRows := op.DimK
	if pinnedRows < 0 {
		pinnedRows = 0
	}
	if pinnedRows > op.DimN {
		pinnedRows = op.DimN
	}
	var planned []plannedCmd
	if pinnedRows > 0 {
		grid, tg := gridFor(uint32(pinnedRows))
		planned = append(planned, plannedCmd{
			kernel: kernel,
			grid:   grid, tg: tg,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, op.DimM),
				pinnedByte(bufs, op.AuxOffset, uint32(pinnedRows)*rowBytes),
				actF(bufs, op.OutOffset, pinnedRows),
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(uint32(pinnedRows))},
			barrierAfter: pinnedRows >= op.DimN,
		})
	}
	if coldRows := op.DimN - pinnedRows; coldRows > 0 {
		grid, tg := gridFor(uint32(coldRows))
		planned = append(planned, plannedCmd{
			kernel: kernel,
			grid:   grid, tg: tg,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, op.DimM),
				wByte(bufs, op.InBOffset+uint64(pinnedRows)*uint64(rowBytes), uint32(coldRows)*rowBytes),
				actF(bufs, op.OutOffset+uint64(pinnedRows), coldRows),
			},
			constOffsets: []int64{pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(uint32(coldRows))},
			barrierAfter: true,
		})
	}
	if len(planned) == 0 {
		return nil, 0, fmt.Errorf("CompileProgram: opcode %d at index %d uses program.GEMV_PINNED_SPLIT_BIT with DimN=0", op.OpCode, i)
	}
	return planned, 1, nil
}

// compileGEMM lowers the OP_Q_4_KGEMM, OP_Q_6_KGEMM and OP_DENSE_GEMM micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileGEMM(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	const gemvBatchMaxM = int32(16)
	batchM := op.DimK
	inDim := op.DimM
	outDim := op.DimN
	denseGEMMq8 := program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM && program.VMQuantType(op.Flags&0xFF) == program.QUANT_Q_8_0
	denseGEMMbf16 := program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM && program.VMQuantType(op.Flags&0xFF) == program.QUANT_BF_16
	denseGEMMfp16 := program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM && program.VMQuantType(op.Flags&0xFF) == program.QUANT_FP_16
	denseGEMMq40 := program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM && program.VMQuantType(op.Flags&0xFF) == program.QUANT_Q_4_0
	denseGEMMq5k := program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM && program.VMQuantType(op.Flags&0xFF) == program.QUANT_Q_5_K
	denseGEMMpq2 := program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM && program.VMQuantType(op.Flags&0xFF) == program.QUANT_PQ_2_0
	denseGEMMq41 := program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM && program.VMQuantType(op.Flags&0xFF) == program.QUANT_Q_4_1
	var quantType uint32
	var wSize uint32
	switch {
	case program.VMOpCode(op.OpCode) == program.OP_Q_4_KGEMM:
		quantType = 2
		wSize = intconv.Wrap[uint32](outDim) * intconv.To[uint32](q4kRowStride(inDim))
	case program.VMOpCode(op.OpCode) == program.OP_Q_6_KGEMM:
		quantType = 14
		wSize = intconv.Wrap[uint32](outDim) * intconv.To[uint32](q6kRowStride(inDim))
	case denseGEMMq8:
		quantType = 3
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32]((inDim+31)/32) * 34
	case denseGEMMbf16:
		quantType = 5
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32](inDim) * 2
	case denseGEMMfp16:
		quantType = 1
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32](inDim) * 2
	case denseGEMMq40:
		quantType = 7
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32]((inDim+31)/32) * 18
	case denseGEMMq41:
		quantType = 9
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32]((inDim+31)/32) * 20
	case denseGEMMq5k:
		quantType = 13
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32]((inDim+255)/256) * 176
	case denseGEMMpq2:
		quantType = 8
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32]((inDim+127)/128) * 34
	default:
		quantType = 0
		wSize = intconv.Wrap[uint32](outDim) * intconv.Wrap[uint32](inDim) * 4
	}

	bInActPool := op.Flags&program.GEMM_B_IN_ACT_POOL_BIT != 0
	bInLoRA := op.Flags&program.GEMM_B_IN_LORA_POOL_BIT != 0
	if bInLoRA {
		if program.VMQuantType(op.Flags&0xFF) != program.QUANT_FP_32 {
			return nil, 0, fmt.Errorf("CompileProgram: op %d at index %d sets program.GEMM_B_IN_LORA_POOL_BIT with quant %d; the adapter pool is fp32", op.OpCode, i, op.Flags&0xFF)
		}
		if bufs.LoRA == nil {
			return nil, 0, fmt.Errorf("CompileProgram: op %d at index %d reads the LoRA pool but PlannedBuffers.LoRA is nil (load the model with LoRA support)", op.OpCode, i)
		}
	}
	if bInActPool && program.VMQuantType(op.Flags&0xFF) != program.QUANT_FP_32 {
		return nil, 0, fmt.Errorf("CompileProgram: op %d at index %d sets program.GEMM_B_IN_ACT_POOL_BIT with quant %d; a computed tensor is never block-quantised, only fp32 is valid",
			op.OpCode, i, op.Flags&0xFF)
	}
	bOperand := func() backend.DevicePtr {
		if bInLoRA {
			return loraF(bufs, op.InBOffset, intconv.Wrap[int32](wSize/4))
		}
		if bInActPool {
			return actF(bufs, op.InBOffset, intconv.Wrap[int32](wSize/4))
		}
		return wByte(bufs, op.InBOffset, wSize)
	}

	if batchM == 1 {
		if k, gGrid, gTG, ok := gemvM1Dispatch(driver, program.VMOpCode(op.OpCode), program.VMQuantType(op.Flags&0xFF), outDim); ok {
			return []plannedCmd{{
				kernel: k, grid: gGrid, tg: gTG,
				bufArgs: []backend.DevicePtr{
					actF(bufs, op.InAOffset, inDim),
					bOperand(),
					actF(bufs, op.OutOffset, outDim),
				},
				constOffsets: []int64{pool.add(intconv.Wrap[uint32](inDim)), pool.add(intconv.Wrap[uint32](outDim))},
				barrierAfter: true,
			}}, 1, nil
		}
	}

	if batchM > 1 && batchM <= gemvBatchMaxM {
		gemvKernel := backend.KERNEL_GEMV_BATCHED_Q4_K
		gemvRows := uint32(4)
		switch {
		case program.VMOpCode(op.OpCode) == program.OP_Q_6_KGEMM:
			gemvKernel, gemvRows = backend.KERNEL_GEMV_BATCHED_Q6_K, 2
		case denseGEMMq8:
			gemvKernel = backend.KERNEL_GEMV_BATCHED_Q8_0
		case denseGEMMbf16:
			gemvKernel, gemvRows = backend.KERNEL_GEMV_BATCHED_BF16, 0
		case denseGEMMfp16:
			gemvKernel, gemvRows = backend.KERNEL_GEMV_BATCHED_F16, 0
		case denseGEMMq40:
			gemvKernel = backend.KERNEL_GEMV_BATCHED_Q4_0
		case denseGEMMq41:
			gemvKernel = backend.KERNEL_GEMV_BATCHED_Q4_1
		case denseGEMMq5k:
			gemvKernel = backend.KERNEL_GEMV_BATCHED_Q5_K
		case denseGEMMpq2:
			gemvKernel = backend.KERNEL_GEMV_BATCHED_PQ2_0
		case program.VMOpCode(op.OpCode) == program.OP_DENSE_GEMM:
			gemvKernel, gemvRows = backend.KERNEL_GEMV_BATCHED_F32, 0
		}
		var gemvGrid, gemvTG [3]uint32
		if gemvRows > 0 {
			gemvGrid = [3]uint32{(intconv.Wrap[uint32](outDim) + gemvRows - 1) / gemvRows, 1, 1}
			gemvTG = [3]uint32{64, 1, 1}
		} else if h, ok := driver.(interface{ DenseGEMVRowBlocks() bool }); ok && h.DenseGEMVRowBlocks() {
			// ROCm row-block shape (see DenseGEMVRowBlocks): enough blocks to cover every output row.
			rows := intconv.Wrap[uint32](outDim)
			if rows >= 2048 {
				rows = (rows + 7) / 8
			}
			gemvGrid, gemvTG = [3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1}
		} else {
			// One simdgroup (warp) per output row: the dense kernels stride the rows over every simdgroup of the grid,
			// and one threadgroup per core left a 1024-row projection to a few hundred of them, half the speed
			// (BenchmarkMathEngine_QuantizedMatMulMidBatch, the eager launch of the same kernels).
			gemvGrid, gemvTG = [3]uint32{(intconv.Wrap[uint32](outDim) + 7) / 8, 1, 1}, [3]uint32{256, 1, 1}
		}
		return []plannedCmd{{
			kernel: gemvKernel,
			grid:   gemvGrid, tg: gemvTG,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, inDim*batchM),
				bOperand(),
				actF(bufs, op.OutOffset, outDim*batchM),
			},
			constOffsets: []int64{pool.add(uint32(batchM)), pool.add(intconv.Wrap[uint32](inDim)), pool.add(intconv.Wrap[uint32](outDim))},
			barrierAfter: true,
		}}, 1, nil
	}

	gridN := (intconv.Wrap[uint32](outDim) + 63) / 64
	rowsPerBlock := uint32(64)
	if h, ok := driver.(interface{ GEMMRowsPerBlock() int }); ok && h.GEMMRowsPerBlock() > 0 {
		rowsPerBlock = intconv.To[uint32](h.GEMMRowsPerBlock())
	}
	gridM := (intconv.Wrap[uint32](batchM) + rowsPerBlock - 1) / rowsPerBlock
	if gridN == 0 {
		gridN = 1
	}
	if gridM == 0 {
		gridM = 1
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_GEMM_MMA,
		grid:   [3]uint32{gridN, gridM, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, inDim*batchM),
			bOperand(),
			actF(bufs, op.OutOffset, outDim*batchM),
		},
		constOffsets: []int64{pool.add(intconv.Wrap[uint32](batchM)), pool.add(intconv.Wrap[uint32](inDim)), pool.add(intconv.Wrap[uint32](outDim)), pool.add(quantType)},
		barrierAfter: true,
	}}, 1, nil
}
