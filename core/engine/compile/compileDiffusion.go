package compile

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/intconv"
)

// compileDiffusion.go: CompileProgram's diffusion/vision (NCHW conv-net and
// sampler) opcodes -- program.OP_GROUP_NORM, program.OP_UPSAMPLE_2_D, program.OP_CONV_2_D, program.OpSpatialCrossAttn,
// program.OpComputeEulerSchedule, program.OpConvTranspose2D, program.OpPool2D, program.OP_CFG_GUIDANCE,
// program.OP_CFG_RESCALE, program.OP_CONCAT_DUAL_EMB, program.OP_BIAS_ADD_NCHW. See compile.go's own
// top-of-file comment for the full file map and compileNorm.go for the
// shared per-opcode function contract every compileXxx here follows.

// CONV_2_D_COMMAND_FLOPS bounds the arithmetic (2 * multiply-adds) of one
// conv2d command. macOS ends the GPU work of a background process that holds the
// GPU too long in one piece (kIOGPUCommandBufferCallbackErrorImpactingInteractivity),
// and a single dispatch is such a piece however its command buffer is cut: a
// 191 ms conv2d_kernel dispatch of the SDXL UNet faulted alone in its command
// buffer. 2^35 flops is ~25 ms at the ~1.4 TFLOPS conv2d_kernel reaches on an M2
// Pro, so a VAE decoder conv at 1024 x 1024 (300 to 600 GFLOP) becomes 9 to 18
// commands instead of one dispatch of seconds.
const CONV_2_D_COMMAND_FLOPS = int64(1) << 35

// compileGroupNorm lowers the OP_GROUP_NORM micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileGroupNorm(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	batch := intconv.Wrap[int32](op.Pad[0])
	if batch <= 0 {
		batch = 1
	}
	channels, height, width := op.DimM, op.DimN, op.DimK
	numGroups := int32(op.Flags >> program.GROUP_NORM_NUM_GROUPS_SHIFT)
	if numGroups <= 0 {
		numGroups = 1
	}
	n := int(batch) * int(channels) * int(height) * int(width)
	inV := actF(bufs, op.InAOffset, intconv.To[int32](n))
	normW := func(off uint64) backend.DevicePtr {
		if op.Flags&program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT != 0 {
			return actF(bufs, off, channels)
		}
		return wByte(bufs, off, intconv.Wrap[uint32](channels)*4)
	}
	gammaV, betaV := inV, inV
	hasGamma, hasBeta := uint32(0), uint32(0)
	if op.Flags&program.GROUP_NORM_HAS_GAMMA_BIT != 0 {
		gammaV, hasGamma = normW(op.InBOffset), 1
	}
	if op.Flags&program.GROUP_NORM_HAS_BETA_BIT != 0 {
		betaV, hasBeta = normW(op.AuxOffset), 1
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_GROUPNORM,
		grid:   [3]uint32{uint32(numGroups), uint32(batch), 1},
		tg:     [3]uint32{backend.GroupNormThreads, 1, 1},
		bufArgs: []backend.DevicePtr{
			inV, gammaV, betaV, actF(bufs, op.OutOffset, intconv.To[int32](n)),
		},
		constOffsets: []int64{
			pool.add(uint32(batch)), pool.add(intconv.Wrap[uint32](channels)),
			pool.add(intconv.Wrap[uint32](height)), pool.add(intconv.Wrap[uint32](width)),
			pool.add(uint32(numGroups)), pool.add(op.ScalarParam1),
			pool.add(hasGamma), pool.add(hasBeta),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileUpsample2D lowers the OP_UPSAMPLE_2_D micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileUpsample2D(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	batch := intconv.Wrap[int32](op.Pad[0])
	if batch <= 0 {
		batch = 1
	}
	channels, inH, inW := op.DimM, op.DimN, op.DimK
	scale := intconv.Wrap[int32](op.Flags)
	if scale <= 0 {
		scale = 1
	}
	inN := int(batch) * int(channels) * int(inH) * int(inW)
	outN := inN * int(scale) * int(scale)
	return []plannedCmd{{
		kernel: backend.KERNEL_NEAREST_UPSAMPLE2D,
		grid:   [3]uint32{intconv.To[uint32]((outN + 255) / 256), 1, 1},
		tg:     [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](inN)),
			actF(bufs, op.OutOffset, intconv.To[int32](outN)),
		},
		constOffsets: []int64{
			pool.add(uint32(batch)), pool.add(intconv.Wrap[uint32](channels)),
			pool.add(intconv.Wrap[uint32](inH)), pool.add(intconv.Wrap[uint32](inW)),
			pool.add(uint32(scale)),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileConv2D lowers the OP_CONV_2_D micro-op at i to its kernel commands
// and reports how many micro-ops it consumed. A convolution over
// CONV_2_D_COMMAND_FLOPS becomes several commands over ranges of its output
// channels (conv2DParts), each a convolution of its own on offset views of the
// weights, bias and output, so no single dispatch holds the GPU for long.
func compileConv2D(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	batch := intconv.Wrap[int32](op.Pad[0])
	if batch <= 0 {
		batch = 1
	}
	inChan, inH, inW := op.DimM, op.DimN, op.DimK
	outChan := int32(op.ScalarParam2)
	kH, kW, sH, sW, pH, pW := program.Conv2DUnpack(op.Flags)
	if sH <= 0 || sW <= 0 || kH <= 0 || kW <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_CONV2D at index %d has degenerate geometry (k=%dx%d s=%dx%d)", i, kH, kW, sH, sW)
	}
	outH := (inH+2*pH-kH)/sH + 1
	outW := (inW+2*pW-kW)/sW + 1
	if outH <= 0 || outW <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_CONV2D at index %d produces empty output (%dx%d)", i, outH, outW)
	}
	inHW, outHW, kHW := inH*inW, outH*outW, kH*kW
	// convW views n floats from element first of the weight or bias at off, which
	// is a float offset in the activation pool or a byte offset in the weights.
	convW := func(off uint64, first, n int32) backend.DevicePtr {
		if op.Flags&program.CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT != 0 {
			return actF(bufs, off+intconv.To[uint64](first), n)
		}
		return wByte(bufs, off+intconv.To[uint64](first)*4, intconv.Wrap[uint32](n)*4)
	}
	wmma := false
	if h, ok := driver.(interface{ Conv2DWMMA() bool }); ok && !bufs.FullPrecisionConv && h.Conv2DWMMA() {
		wmma = true
	}
	parts := conv2DParts(batch, outChan, 2*int64(inChan)*int64(kHW)*int64(outHW), CONV_2_D_COMMAND_FLOPS)
	cmds := make([]plannedCmd, 0, len(parts))
	for _, part := range parts {
		b, n, oc0, ocN := part[0], part[1], part[2], part[3]
		cmd := plannedCmd{
			bufArgs: []backend.DevicePtr{
				actF(bufs, op.InAOffset+intconv.To[uint64](b*inChan*inHW), n*inChan*inHW),
				convW(op.InBOffset, oc0*inChan*kHW, ocN*inChan*kHW),
				convW(op.AuxOffset, oc0, ocN),
				actF(bufs, op.OutOffset+intconv.To[uint64]((b*outChan+oc0)*outHW), n*ocN*outHW),
			},
			constOffsets: []int64{
				pool.add(intconv.Wrap[uint32](n)), pool.add(intconv.Wrap[uint32](inChan)), pool.add(intconv.Wrap[uint32](ocN)),
				pool.add(intconv.Wrap[uint32](inH)), pool.add(intconv.Wrap[uint32](inW)),
				pool.add(uint32(kH)), pool.add(uint32(kW)),
				pool.add(uint32(sH)), pool.add(uint32(sW)),
				pool.add(intconv.Wrap[uint32](pH)), pool.add(intconv.Wrap[uint32](pW)),
			},
			barrierAfter: true,
		}
		if wmma && ocN >= 32 && inChan*kHW >= 32 {
			cmd.kernel = backend.KERNEL_CONV2D_WMMA
			cmd.grid = [3]uint32{intconv.Wrap[uint32]((outHW + 63) / 64), uint32((ocN + 255) / 256), intconv.Wrap[uint32](n)}
			cmd.tg = [3]uint32{256, 1, 1}
		} else {
			// An 8 x 8 output tile by 4 tiles of 8 output channels per threadgroup.
			const ocTile = 8
			ocTiles := (ocN + ocTile - 1) / ocTile
			cmd.kernel = backend.KERNEL_CONV2D
			cmd.grid = [3]uint32{uint32((outW + 7) / 8), uint32((outH + 7) / 8), intconv.Wrap[uint32]((n*ocTiles + 3) / 4)}
			cmd.tg = [3]uint32{8, 8, 4}
		}
		cmds = append(cmds, cmd)
	}
	return cmds, 1, nil
}

// conv2DParts splits a convolution of batch items by outChan channels, each
// output channel costing flopsPerChannel, into commands of at most limit flops:
// {first batch item, batch items, first channel, channels} per command. Within
// the limit it is the one whole convolution. Otherwise every batch item is split
// into balanced channel ranges, a multiple of 32 channels (the conv2d_kernel
// threadgroup's) or of 8 where fewer fit; one channel of one item is the floor,
// so that is as far as a single command is bounded.
func conv2DParts(batch, outChan int32, flopsPerChannel, limit int64) [][4]int32 {
	if int64(batch)*int64(outChan)*flopsPerChannel <= limit {
		return [][4]int32{{0, batch, 0, outChan}}
	}
	per := intconv.To[int32](min(int64(outChan), max(1, limit/flopsPerChannel)))
	if per < outChan {
		unit := int32(1)
		switch {
		case per >= 32:
			unit = 32
		case per >= 8:
			unit = 8
		}
		per -= per % unit
		n := (outChan + per - 1) / per
		per = ((outChan+n-1)/n + unit - 1) / unit * unit
	}
	n := (outChan + per - 1) / per
	parts := make([][4]int32, 0, int(batch)*int(n))
	for b := int32(0); b < batch; b++ {
		for oc0 := int32(0); oc0 < outChan; oc0 += per {
			parts = append(parts, [4]int32{b, 1, oc0, min(per, outChan-oc0)})
		}
	}
	return parts
}

// compileComputeEulerSchedule lowers the OP_COMPUTE_EULER_SCHEDULE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileComputeEulerSchedule(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	steps := op.DimN
	if steps <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_COMPUTE_EULER_SCHEDULE at index %d has numInferenceSteps=%d", i, steps)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_EULER_SCHEDULE,
		grid:   [3]uint32{1, 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, steps),
			actF(bufs, op.InBOffset, steps),
			actF(bufs, op.AuxOffset, steps),
			actF(bufs, op.IndexOffset, steps),
			actF(bufs, op.OutOffset, steps),
		},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(uint32(steps)),
			pool.add(op.ScalarParam1), pool.add(op.ScalarParam2),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileConvTranspose2D lowers the OP_CONV_TRANSPOSE_2_D micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileConvTranspose2D(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	batch := intconv.Wrap[int32](op.Pad[0])
	if batch <= 0 {
		batch = 1
	}
	inChan, inH, inW := op.DimM, op.DimN, op.DimK
	outChan := int32(op.ScalarParam2)
	kH, kW, sH, sW, pH, pW := program.Conv2DUnpack(op.Flags)
	if sH <= 0 || sW <= 0 || kH <= 0 || kW <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_CONV_TRANSPOSE2D at index %d has degenerate geometry", i)
	}
	outH := (inH-1)*sH - 2*pH + kH
	outW := (inW-1)*sW - 2*pW + kW
	if outH <= 0 || outW <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_CONV_TRANSPOSE2D at index %d produces empty output (%dx%d)", i, outH, outW)
	}
	inN := batch * inChan * inH * inW
	outN := batch * outChan * outH * outW
	wN := inChan * outChan * kH * kW
	ctW := func(off uint64, n int32) backend.DevicePtr {
		if op.Flags&program.CONV_2_D_WEIGHTS_IN_ACT_POOL_BIT != 0 {
			return actF(bufs, off, n)
		}
		return wByte(bufs, off, intconv.Wrap[uint32](n)*4)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_CONV_TRANSPOSE2D,
		grid: [3]uint32{intconv.To[uint32]((int(outW) + 7) / 8), intconv.To[uint32]((int(outH) + 7) / 8),
			intconv.To[uint32]((int(outChan*batch) + 3) / 4)},
		tg: [3]uint32{8, 8, 4},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, inN), ctW(op.InBOffset, wN),
			ctW(op.AuxOffset, outChan), actF(bufs, op.OutOffset, outN),
		},
		constOffsets: []int64{
			pool.add(uint32(batch)), pool.add(intconv.Wrap[uint32](inChan)), pool.add(intconv.Wrap[uint32](outChan)),
			pool.add(intconv.Wrap[uint32](inH)), pool.add(intconv.Wrap[uint32](inW)),
			pool.add(uint32(kH)), pool.add(uint32(kW)),
			pool.add(uint32(sH)), pool.add(uint32(sW)),
			pool.add(intconv.Wrap[uint32](pH)), pool.add(intconv.Wrap[uint32](pW)),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compilePool2D lowers the OP_POOL_2_D micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compilePool2D(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	batch := intconv.Wrap[int32](op.Pad[0])
	if batch <= 0 {
		batch = 1
	}
	channels, inH, inW := op.DimM, op.DimN, op.DimK
	kH, kW, sH, sW, pH, pW := program.Conv2DUnpack(op.Flags)
	if sH <= 0 || sW <= 0 || kH <= 0 || kW <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_POOL2D at index %d has degenerate geometry", i)
	}
	outH := (inH-kH+2*pH)/sH + 1
	outW := (inW-kW+2*pW)/sW + 1
	if outH <= 0 || outW <= 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_POOL2D at index %d produces empty output (%dx%d)", i, outH, outW)
	}
	isMax := uint32(0)
	if op.Flags&program.POOL_2_D_IS_MAX_BIT != 0 {
		isMax = 1
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_POOL2D,
		grid: [3]uint32{intconv.To[uint32]((int(outW) + 7) / 8), intconv.To[uint32]((int(outH) + 7) / 8),
			intconv.To[uint32]((int(channels*batch) + 3) / 4)},
		tg: [3]uint32{8, 8, 4},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, batch*channels*inH*inW),
			actF(bufs, op.OutOffset, batch*channels*outH*outW),
		},
		constOffsets: []int64{
			pool.add(uint32(batch)), pool.add(intconv.Wrap[uint32](channels)),
			pool.add(intconv.Wrap[uint32](inH)), pool.add(intconv.Wrap[uint32](inW)),
			pool.add(uint32(kH)), pool.add(uint32(kW)),
			pool.add(uint32(sH)), pool.add(uint32(sW)),
			pool.add(intconv.Wrap[uint32](pH)), pool.add(intconv.Wrap[uint32](pW)),
			pool.add(isMax),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileCFGGuidance lowers the OP_CFG_GUIDANCE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileCFGGuidance(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_CFG_GUIDANCE,
		grid:   [3]uint32{intconv.Wrap[uint32]((op.DimM + 255) / 256), 1, 1},
		tg:     [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, op.DimM),
			actF(bufs, op.InBOffset, op.DimM),
			actF(bufs, op.OutOffset, op.DimM),
		},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(op.ScalarParam1),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileCFGRescale lowers the OP_CFG_RESCALE micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileCFGRescale(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	return []plannedCmd{{
		kernel: backend.KERNEL_CFG_RESCALE,
		grid:   [3]uint32{1, 1, 1},
		tg:     [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, op.DimM),
			actF(bufs, op.OutOffset, op.DimM),
		},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](op.DimM)), pool.add(op.ScalarParam1),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileConcatDualEmb lowers the OP_CONCAT_DUAL_EMB micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileConcatDualEmb(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	ctxLen, d1, d2 := int(op.DimM), int(op.DimN), int(op.DimK)
	if ctxLen <= 0 || d1 < 0 || d2 < 0 || d1+d2 == 0 {
		return nil, 0, fmt.Errorf("CompileProgram: OP_CONCAT_DUAL_EMB at index %d has degenerate shape (%dx%d+%d)", i, ctxLen, d1, d2)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_CONCAT_DUAL_EMB,
		grid:   [3]uint32{intconv.To[uint32]((ctxLen + 15) / 16), intconv.To[uint32]((d1 + d2 + 15) / 16), 1},
		tg:     [3]uint32{16, 16, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, intconv.To[int32](ctxLen*d1)),
			actF(bufs, op.InBOffset, intconv.To[int32](ctxLen*d2)),
			actF(bufs, op.OutOffset, intconv.To[int32](ctxLen*(d1+d2))),
		},
		constOffsets: []int64{
			pool.add(intconv.To[uint32](ctxLen)), pool.add(intconv.To[uint32](d1)), pool.add(intconv.To[uint32](d2)),
		},
		barrierAfter: true,
	}}, 1, nil
}

// compileBiasAddNCHW lowers the OP_BIAS_ADD_NCHW micro-op at i to its kernel commands
// and reports how many micro-ops it consumed.
func compileBiasAddNCHW(ops []program.VMMicroOp, i int, bufs PlannedBuffers, pool *constPool, driver backend.GPUDriver) ([]plannedCmd, int, error) {
	op := ops[i]
	batch, channels, spatial := op.DimM, op.DimN, op.DimK
	n := batch * channels * spatial
	biasV := wByte(bufs, op.InBOffset, intconv.Wrap[uint32](channels)*4)
	if op.Flags&program.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT != 0 {
		biasV = actF(bufs, op.InBOffset, channels)
	}
	return []plannedCmd{{
		kernel: backend.KERNEL_BIAS_ADD_NCHW,
		grid:   [3]uint32{intconv.Wrap[uint32]((n + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
		bufArgs: []backend.DevicePtr{
			actF(bufs, op.InAOffset, n), biasV, actF(bufs, op.OutOffset, n),
		},
		constOffsets: []int64{
			pool.add(intconv.Wrap[uint32](batch)), pool.add(intconv.Wrap[uint32](channels)), pool.add(intconv.Wrap[uint32](spatial)),
		},
		barrierAfter: true,
	}}, 1, nil
}
