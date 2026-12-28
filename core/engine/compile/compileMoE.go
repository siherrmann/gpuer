package compile

import (
	"fmt"
	"slices"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileMoE.go: CompileProgram's mixture-of-experts opcodes -- program.OP_MOE_ROUTE,
// program.OP_MOE_GATE_UP, program.OP_MOE_UP, program.OP_MOE_DOWN, program.OP_MOE_COMBINE. See core/engine/program/moe.go for the
// field contract and platform/rocm/shaders/moe.hip for the kernels.

func moeScratchPtrs(bufs PlannedBuffers, base uint64, nTok, topK int) (ids, wts, counts, pairs, active, nActive backend.DevicePtr) {
	l := program.MoEScratchLayout(nTok, topK)
	ids = actF(bufs, base+l.Ids, intconv.To[int32](nTok*topK))
	wts = actF(bufs, base+l.Wts, intconv.To[int32](nTok*topK))
	counts = actF(bufs, base+l.Counts, program.MoEMaxExperts)
	pairs = actF(bufs, base+l.Pairs, intconv.To[int32](program.MoEMaxExperts*nTok))
	active = actF(bufs, base+l.Active, program.MoEMaxExperts)
	nActive = actF(bufs, base+l.NActive, 1)
	return
}

// compileMoERoute lowers the OP_MOE_ROUTE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileMoERoute(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	nTok, nExperts, topK := int(op.DimM), int(op.DimN), int(op.DimK)
	layer := int(op.Pad[0])
	if nExperts > backend.MoECapsOf(driver).MaxExperts || topK < 1 || topK > 16 || topK > nExperts || nTok < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_MOE_ROUTE at index %d has unsupported geometry (tokens=%d experts=%d topK=%d)", i, nTok, nExperts, topK)
	}
	if bufs.MoEUsage == nil {
		return nil, 0, fmt.Errorf("CompileProgram: OP_MOE_ROUTE at index %d needs PlannedBuffers.MoEUsage", i)
	}
	ids, wts, counts, pairs, active, nActive := moeScratchPtrs(bufs, op.OutOffset, nTok, topK)
	usage := bufs.MoEUsage.Offset(int64(layer)*int64(nExperts)*4, int64(nExperts)*4)
	var pre []plannedCmd
	if op.Flags&program.MOE_ROUTE_FUSED_LOGITS != 0 {
		hidden := int(op.Pad[1])
		if hidden%4 != 0 || hidden < 4 {
			return nil, 0, fmt.Errorf("CompileProgram: OP_MOE_ROUTE at index %d: router width %d must be a multiple of 4", i, hidden)
		}
		pre = []plannedCmd{{
			kernel: backend.KERNEL_MOE_ROUTER_LOGITS,
			grid:   [3]uint32{intconv.To[uint32]((nExperts + 3) / 4), intconv.To[uint32]((nTok + 15) / 16), 1}, tg: [3]uint32{128, 1, 1},
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InBOffset, intconv.To[int32](nTok*hidden)), wByte(bufs, op.AuxOffset, intconv.To[uint32](nExperts*hidden*4)), actF(bufs, op.InAOffset, intconv.To[int32](nTok*nExperts)),
			},
			constOffsets: []int64{pool.add(intconv.To[uint32](nTok)), pool.add(intconv.To[uint32](hidden)), pool.add(intconv.To[uint32](nExperts))},
			barrierAfter: true,
		}}
	}
	plain, biased, threads := backend.KERNEL_MOE_ROUTE, backend.KERNEL_MOE_ROUTE_BIAS, uint32(256)
	if nExperts > 256 { // one router thread per expert the kernel has room for
		plain, biased, threads = backend.KERNEL_MOE_ROUTE_WIDE, backend.KERNEL_MOE_ROUTE_BIAS_WIDE, 512
	}
	route := plannedCmd{
		kernel: plain,
		grid:   [3]uint32{1, 1, 1}, tg: [3]uint32{threads, 1, 1},
		bufArgs: []backend.DevicePtr{actF(bufs, op.InAOffset, intconv.To[int32](nTok*nExperts)), ids, wts, counts, pairs, active, nActive, usage},
		constOffsets: []int64{
			pool.add(intconv.To[uint32](nTok)), pool.add(intconv.To[uint32](nExperts)), pool.add(uint32(topK)), pool.add(op.Flags & 3), pool.add(op.ScalarParam1),
		},
		barrierAfter: true,
	}
	if op.Flags&program.MOE_ROUTE_SEL_BIAS != 0 {
		if op.Flags&program.MOE_ROUTE_SIGMOID == 0 {
			return nil, 0, fmt.Errorf("CompileProgram: OP_MOE_ROUTE at index %d: the selection bias needs sigmoid scores", i)
		}
		route.kernel = biased
		route.bufArgs = append(route.bufArgs, wByte(bufs, program.Join64(op.Pad[2], op.Pad[3]), intconv.To[uint32](nExperts*4)))
	}
	return append(pre, route), 1, nil
}

// moeGroupedKernel picks the grouped-GEMM expert kernel for one projection, or reports false to leave the decode
// form in place.
//
// The decision is the pairs one expert is expected to get, nTok * topK / experts, because that is what a pass over
// an expert's weights has to amortise: the decode kernels re-read an output row's weights once per MG_MOE_CHUNK
// pairs and win when there are few, the grouped form reads them once per 32 (gate/up, which needs accumulators for
// two matrices) or 64 (down) and wins when there are many. backend/kernelNamesMoEGrouped.go carries the measured
// crossover each threshold comes from.
//
// The width conditions are not about correctness -- the grouped kernels are validated on ragged widths too -- but
// about shapes the thresholds cannot speak for, having been measured at one architecture's widths: an outDim under
// a single 64-row tile, or an inDim of only a step or two, leaves the tile mostly masked with nothing to amortise
// the staging against.
func moeGroupedKernel(projection backend.MoEProjection, nTok, topK, inDim, outDim, experts int) (backend.KernelName, bool) {
	if experts <= 0 || topK <= 0 || nTok <= 0 {
		return "", false
	}
	if inDim%32 != 0 || inDim < 256 || outDim < backend.MoEGroupedRowsPerBlock {
		return "", false
	}
	minPairs := backend.MOE_GROUPED_MIN_PAIRS_GATE_UP
	if projection == backend.MOE_DOWN {
		minPairs = backend.MOE_GROUPED_MIN_PAIRS_DOWN
	}
	if nTok*topK/experts < minPairs {
		return "", false
	}
	switch projection {
	case backend.MOE_GATE_UP_SITU:
		return backend.KERNEL_MOE_GATE_UP_SITU_GROUPED_Q4_1, true
	case backend.MOE_GATE_UP:
		return backend.KERNEL_MOE_GATE_UP_GROUPED_Q4_1, true
	default:
		return backend.KERNEL_MOE_DOWN_GROUPED_Q4_1, true
	}
}

// moeWMMARowsPerSeq is the granularity of the prefill tiles the wmma expert kernels are for; a decode tile keeps the
// exact fp32 GEMV.
const moeWMMARowsPerSeq = 16

// compileMoEExpert lowers the expert product at i, OP_MOE_GATE_UP, OP_MOE_UP or OP_MOE_DOWN, to its kernel commands
// and reports how many micro-ops it consumed.
func compileMoEExpert(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	code, quant := program.VMOpCode(op.OpCode), program.VMQuantType(op.Flags&0xFF)
	if quant == program.QUANT_MOE_TIER && code != program.OP_MOE_UP {
		return compileMoETier(op, i, bufs, pool, driver, code == program.OP_MOE_GATE_UP)
	}
	inDim, outDim, nTok := int(op.DimM), int(op.DimN), int(op.DimK)
	topK, matBytes, layer, perLayer := int(op.Pad[0]), op.Pad[1], int(op.Pad[2]), int(op.Pad[3])
	caps := backend.MoECapsOf(driver)
	qt, ok := program.MoEFormat(quant)
	if !ok || !slices.Contains(caps.Formats, qt) {
		return nil, 0, fmt.Errorf("CompileProgram: MoE expert op at index %d: weight quant %d has no expert kernel on this platform", i, quant)
	}
	if code == program.OP_MOE_UP && !caps.Gateless {
		return nil, 0, fmt.Errorf("CompileProgram: MoE expert op at index %d: this platform has no kernel for experts without a gate", i)
	}
	if bufs.MoETable == nil {
		return nil, 0, fmt.Errorf("CompileProgram: MoE expert op at index %d needs PlannedBuffers.MoETable", i)
	}
	if elems, _, _ := backend.MoEBlock(qt); inDim < 1 || inDim%elems != 0 || nTok < 1 || topK < 1 || perLayer < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: MoE expert op at index %d has unsupported geometry (in=%d tokens=%d topK=%d experts=%d)", i, inDim, nTok, topK, perLayer)
	}
	projection, xRows := backend.MOE_GATE_UP, nTok // gate and up read the rows of the tokens
	var activation []float32
	switch {
	case code == program.OP_MOE_DOWN:
		projection, xRows = backend.MOE_DOWN, nTok*topK // down reads the rows of the pairs
	case code == program.OP_MOE_UP:
		projection, activation = backend.MOE_UP, []float32{op.ScalarParam1}
	case op.Flags&program.MOE_ACT_SITU != 0:
		projection, activation = backend.MOE_GATE_UP_SITU, []float32{op.ScalarParam1, op.ScalarParam2}
	}
	_, _, counts, pairs, active, nActive := moeScratchPtrs(bufs, op.AuxOffset, nTok, topK)
	maxActive := min(perLayer, nTok*topK)
	const rowsPerBlock = 4 // 2 virtual simdgroups x NR=2 rows
	kernel := backend.MoEExpertKernel(projection, false, qt)
	grid, tgSize := [3]uint32{intconv.To[uint32]((outDim + rowsPerBlock - 1) / rowsPerBlock), intconv.To[uint32](maxActive), 1}, uint32(64)
	// Prefill forms, by what the backend has: the grouped GEMM (Metal) or the matrix-unit GEMM (ROCm, CUDA).
	if h, ok := driver.(interface{ MoEGroupedQ41() bool }); ok && h.MoEGroupedQ41() && qt == backend.QUANT_Q_4_1 {
		if gk, use := moeGroupedKernel(projection, nTok, topK, inDim, outDim, perLayer); use {
			kernel = gk
			grid = [3]uint32{intconv.To[uint32]((outDim + backend.MoEGroupedRowsPerBlock - 1) / backend.MoEGroupedRowsPerBlock), intconv.To[uint32](maxActive), 1}
			tgSize = backend.MoEGroupedThreads
		}
	}
	if h, ok := driver.(interface{ MoEWMMA() bool }); ok && h.MoEWMMA() && bufs.RowsPerSeq >= moeWMMARowsPerSeq && bufs.RowsPerSeq%moeWMMARowsPerSeq == 0 {
		// expert-major: a block is an expert, 64 output rows and up to 128 of its pairs
		kernel = backend.MoEExpertKernel(projection, true, qt)
		grid, tgSize = [3]uint32{intconv.To[uint32]((outDim + 63) / 64), intconv.To[uint32]((nTok + 127) / 128), intconv.To[uint32](maxActive)}, 256
	}
	return []plannedCmd{{
		kernel: kernel,
		grid:   grid, tg: [3]uint32{tgSize, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](xRows*inDim)), bufs.MoETable.Offset(int64(layer)*int64(perLayer)*8, int64(perLayer)*8),
			counts, pairs, active, nActive, actF(bufs, op.OutOffset, intconv.To[int32](nTok*topK*outDim)),
		},
		constOffsets: moeExpertConsts(pool, intconv.To[uint32](nTok), intconv.To[uint32](inDim), intconv.To[uint32](outDim), intconv.To[uint32](topK), matBytes, activation...),
		barrierAfter: true,
	}}, 1, nil
}

// moeTierGrouped reports whether a tiered gate/up or down projection of format qt takes the grouped-GEMM form: the
// pairs one expert is expected to get, nTok * topK / experts, against the crossover measured for that format
// (backend.MoETierGroupedMinPairs). The widths need no check here: a tiered projection is a whole number of
// 128-weight blocks on both sides (backend.MoETierMatBytes), which is a whole number of the 64-row, 32-k tile.
func moeTierGrouped(gateUp bool, qt backend.QuantType, nTok, topK, experts int) bool {
	return experts > 0 && nTok*topK/experts >= backend.MoETierGroupedMinPairs(gateUp, qt)
}

// compileMoETier lowers a gate/up or down op over tiered units (backend.MoETierUnit): one dispatch per tier format,
// each computing the experts whose unit holds that projection in its format, in the grouped-GEMM form where the
// driver has it and the expert's pairs amortise it (moeTierGrouped).
func compileMoETier(op program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver, gateUp bool) ([]plannedCmd, int, error) {
	inDim, outDim, nTok := int(op.DimM), int(op.DimN), int(op.DimK)
	topK, layer, perLayer := int(op.Pad[0]), int(op.Pad[2]), int(op.Pad[3])
	if op.Flags&program.MOE_ACT_SITU != 0 {
		return nil, 0, fmt.Errorf("CompileProgram: MoE expert op at index %d: tiered units have no SiTU kernel", i)
	}
	if bufs.MoETable == nil {
		return nil, 0, fmt.Errorf("CompileProgram: MoE expert op at index %d needs PlannedBuffers.MoETable", i)
	}
	if inDim%128 != 0 || nTok < 1 || topK < 1 || perLayer < 1 {
		return nil, 0, fmt.Errorf("CompileProgram: MoE expert op at index %d has unsupported geometry for tiered units (in=%d tokens=%d topK=%d experts=%d)", i, inDim, nTok, topK, perLayer)
	}
	_, _, counts, pairs, active, nActive := moeScratchPtrs(bufs, op.AuxOffset, nTok, topK)
	xElems := intconv.To[int32](nTok * topK * inDim)
	if gateUp {
		xElems = intconv.To[int32](nTok * inDim)
	}
	table := bufs.MoETable.Offset(int64(layer)*int64(perLayer)*8, int64(perLayer)*8)
	maxActive := min(perLayer, nTok*topK)
	h, ok := driver.(interface{ MoEGroupedTier() bool })
	hasGrouped := ok && h.MoEGroupedTier()
	var cmds []plannedCmd
	for _, qt := range backend.MoETierFormats {
		grouped := hasGrouped && moeTierGrouped(gateUp, qt, nTok, topK, perLayer)
		grid, tg := [3]uint32{intconv.To[uint32]((outDim + 3) / 4), intconv.To[uint32](maxActive), 1}, [3]uint32{64, 1, 1}
		if grouped {
			grid = [3]uint32{intconv.To[uint32]((outDim + backend.MoEGroupedRowsPerBlock - 1) / backend.MoEGroupedRowsPerBlock), intconv.To[uint32](maxActive), 1}
			tg = [3]uint32{backend.MoEGroupedThreads, 1, 1}
		}
		cmds = append(cmds, plannedCmd{
			kernel: backend.MoETierExpertKernel(gateUp, grouped, qt),
			grid:   grid, tg: tg,
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset, xElems), table, counts, pairs, active, nActive, actF(bufs, op.OutOffset, intconv.To[int32](nTok*topK*outDim)),
			},
			constOffsets: []int64{pool.add(intconv.To[uint32](nTok)), pool.add(intconv.To[uint32](inDim)), pool.add(intconv.To[uint32](outDim)), pool.add(intconv.To[uint32](topK))},
			barrierAfter: true,
		})
	}
	return cmds, 1, nil
}

// moeExpertConsts is the scalar list of the expert kernels over plain units: nTok, inDim, outDim, topK, matBytes, then what
// the activation of the projection takes (SiTU: beta and linBeta; up without a gate: its bound).
func moeExpertConsts(pool *constPool, nTok, inDim, outDim, topK, matBytes uint32, activation ...float32) []int64 {
	out := []int64{pool.add(nTok), pool.add(inDim), pool.add(outDim), pool.add(topK), pool.add(matBytes)}
	for _, v := range activation {
		out = append(out, pool.add(v))
	}
	return out
}

// compileMoECombine lowers the OP_MOE_COMBINE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileMoECombine(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	nTok, hidden, topK := int(op.DimM), int(op.DimN), int(op.DimK)
	_, wts, _, _, _, _ := moeScratchPtrs(bufs, op.AuxOffset, nTok, topK)
	hasShared := op.Flags&program.MOE_COMBINE_SHARED != 0
	sharedOff := op.InBOffset
	if !hasShared {
		sharedOff = op.IndexOffset // bound but unread
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_MOE_COMBINE,
		grid:   [3]uint32{intconv.To[uint32]((hidden + 255) / 256), intconv.To[uint32](nTok), 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](nTok*topK*hidden)), wts, actF(bufs, sharedOff, intconv.To[int32](nTok*hidden)),
			actF(bufs, op.IndexOffset, intconv.To[int32](nTok*hidden)), actF(bufs, op.OutOffset, intconv.To[int32](nTok*hidden)),
		},
		constOffsets: []int64{pool.add(intconv.To[uint32](nTok)), pool.add(intconv.To[uint32](hidden)), pool.add(intconv.To[uint32](topK)), pool.add(boolU32(hasShared))},
		barrierAfter: true,
	}}, 1, nil
}
