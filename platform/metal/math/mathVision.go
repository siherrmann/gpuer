//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathVision.go: the Metal implementations of backend.Vision.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) RoPE2D3D(ctx backend.DriverContext, q, k backend.DevicePtr, batchSize, seqLen, numHeads, headDim, dims int, theta float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_ROPE2D3D)

	var kPtr backend.DevicePtr
	if k != nil {
		kPtr = k
	}

	buffers := []backend.DevicePtr{q, kPtr}
	args := []any{int32(batchSize), int32(seqLen), int32(numHeads), int32(headDim), int32(dims), theta}
	return e.dispatch1D(ctx, ps, batchSize*seqLen*numHeads, buffers, args)
}

func (e *MathEngine) VisionRoPE2D(ctx backend.DriverContext, q, k, hPos, wPos backend.DevicePtr, seqLen, numHeads, headDim int, theta float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_VISION_ROPE2D)

	var kPtr backend.DevicePtr
	if k != nil {
		kPtr = k
	}

	buffers := []backend.DevicePtr{q, kPtr, hPos, wPos}
	args := []any{int32(seqLen), int32(numHeads), int32(headDim), theta}
	total := seqLen * numHeads * (headDim / 2)
	return e.dispatch1D(ctx, ps, total, buffers, args)
}

func (e *MathEngine) Gemma4VisionRoPE(ctx backend.DriverContext, q, k, xPos, yPos backend.DevicePtr, seqLen, numHeads, headDim int, theta float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_GEMMA4_VISION_ROPE)

	var kPtr backend.DevicePtr
	if k != nil {
		kPtr = k
	}

	buffers := []backend.DevicePtr{q, kPtr, xPos, yPos}
	args := []any{int32(seqLen), int32(numHeads), int32(headDim), theta}
	total := seqLen * numHeads * (headDim / 4)
	return e.dispatch1D(ctx, ps, total, buffers, args)
}

// Conv2D runs conv2d_kernel, the implicit-GEMM convolution of nn.metal, as one dispatch: a threadgroup per 8 x 8
// output tile and 4 slots of mgConvOCTile output channels. A nil bias adds zeros.
func (e *MathEngine) Conv2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_CONV2D)

	outH := (inH-kH+2*pH)/sH + 1
	outW := (inW-kW+2*pW)/sW + 1

	biasPtr := bias
	if biasPtr == nil {
		biasPtr = e.getZeroBias(outChan)
	}

	buffers := []backend.DevicePtr{in, weight, biasPtr, out}
	args := []any{
		int32(batch), int32(inChan), int32(outChan),
		int32(inH), int32(inW), int32(kH), int32(kW),
		int32(sH), int32(sW), int32(pH), int32(pW),
	}
	ocTiles := (outChan + mgConvOCTile - 1) / mgConvOCTile
	threadgroup := [3]uint32{8, 8, 4}
	grid := [3]uint32{
		uint32((outW + 7) / 8),
		uint32((outH + 7) / 8),
		uint32((batch*ocTiles + 3) / 4),
	}
	if grid[0] == 0 {
		grid[0] = 1
	}
	if grid[1] == 0 {
		grid[1] = 1
	}
	if grid[2] == 0 {
		grid[2] = 1
	}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) DepthwiseConv2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_DEPTHWISE_CONV2D)

	biasPtr := bias
	if biasPtr == nil {
		biasPtr = e.getZeroBias(channels)
	}

	buffers := []backend.DevicePtr{in, weight, biasPtr, out}
	args := []any{
		int32(channels),
		int32(inH), int32(inW), int32(kH), int32(kW),
		int32(sH), int32(sW), int32(padTop), int32(padLeft),
		int32(outH), int32(outW),
	}
	threadgroup := [3]uint32{8, 8, 4}
	grid := [3]uint32{
		uint32((outW + 7) / 8),
		uint32((outH + 7) / 8),
		uint32((channels + 3) / 4),
	}
	if grid[0] == 0 {
		grid[0] = 1
	}
	if grid[1] == 0 {
		grid[1] = 1
	}
	if grid[2] == 0 {
		grid[2] = 1
	}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) ConvTranspose2D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_CONV_TRANSPOSE2D); ps != 0 {
			outH := (inH-1)*sH - 2*pH + kH
			outW := (inW-1)*sW - 2*pW + kW
			var bPtr backend.DevicePtr
			if bias != nil {
				bPtr = bias
			}
			buffers := []backend.DevicePtr{in, weight, bPtr, out}
			args := []any{
				int32(batch), int32(inChan), int32(outChan),
				int32(inH), int32(inW), int32(kH), int32(kW),
				int32(sH), int32(sW), int32(pH), int32(pW),
			}
			return e.dispatch3D(ctx, ps, outW, outH, outChan*batch, buffers, args)
		}
	}
	return fmt.Errorf("conv_transpose2d_kernel missing")
}

func (e *MathEngine) Idefics3Merge(ctx backend.DriverContext, in, out backend.DevicePtr, gridH, gridW, scaleFactor, channels int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_IDEFICS3_MERGE)
	groupH := gridH / scaleFactor
	groupW := gridW / scaleFactor
	numTokens := groupH * groupW
	mergedDim := scaleFactor * scaleFactor * channels
	totalElements := numTokens * mergedDim

	buffers := []backend.DevicePtr{in, out}
	args := []any{
		int32(gridH),
		int32(gridW),
		int32(scaleFactor),
		int32(channels),
	}
	return e.dispatch1D(ctx, ps, totalElements, buffers, args)
}

// Conv1D runs a grouped, dilated 1D convolution of in by weight (plus bias, or a zero bias if nil) into out, after validating groups and outT against the input/kernel geometry.
func (e *MathEngine) Conv1D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, inChan, outChan, inT, kernel, stride, dilation, groups, outT int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if groups <= 0 || inChan%groups != 0 || outChan%groups != 0 {
		return fmt.Errorf("Conv1D: groups=%d does not divide inChan=%d / outChan=%d", groups, inChan, outChan)
	}
	if outT <= 0 {
		return fmt.Errorf("Conv1D: outT=%d (inT=%d kernel=%d stride=%d dilation=%d): input is shorter than one full window", outT, inT, kernel, stride, dilation)
	}
	ps := e.getKernelPS(backend.KERNEL_CONV1D)

	biasPtr := bias
	if biasPtr == nil {
		biasPtr = e.getZeroBias(outChan)
	}

	buffers := []backend.DevicePtr{in, weight, biasPtr, out}
	args := []any{
		int32(inChan), int32(outChan), int32(inT),
		int32(kernel), int32(stride), int32(dilation), int32(groups), int32(outT),
	}
	threadgroup := [3]uint32{32, 8, 1}
	grid := [3]uint32{uint32((outT + 31) / 32), uint32((outChan + 7) / 8), 1}
	if grid[0] == 0 {
		grid[0] = 1
	}
	if grid[1] == 0 {
		grid[1] = 1
	}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

// ConvTranspose1D runs a grouped 1D transposed convolution of in by weight (plus bias, or a zero bias if nil) into out, after validating groups and outT against the expected transposed-conv output length.
func (e *MathEngine) ConvTranspose1D(ctx backend.DriverContext, in, weight, bias, out backend.DevicePtr, inChan, outChan, inT, kernel, stride, groups, outT int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if groups <= 0 || inChan%groups != 0 || outChan%groups != 0 {
		return fmt.Errorf("ConvTranspose1D: groups=%d does not divide inChan=%d / outChan=%d", groups, inChan, outChan)
	}
	if want := (inT-1)*stride + kernel; inT > 0 && outT != want {
		return fmt.Errorf("ConvTranspose1D: outT=%d but (inT-1)*stride+kernel=%d (inT=%d stride=%d kernel=%d)", outT, want, inT, stride, kernel)
	}
	ps := e.getKernelPS(backend.KERNEL_CONV_TRANSPOSE1D)

	biasPtr := bias
	if biasPtr == nil {
		biasPtr = e.getZeroBias(outChan)
	}

	buffers := []backend.DevicePtr{in, weight, biasPtr, out}
	args := []any{
		int32(inChan), int32(outChan), int32(inT),
		int32(kernel), int32(stride), int32(groups), int32(outT),
	}
	threadgroup := [3]uint32{32, 8, 1}
	grid := [3]uint32{uint32((outT + 31) / 32), uint32((outChan + 7) / 8), 1}
	if grid[0] == 0 {
		grid[0] = 1
	}
	if grid[1] == 0 {
		grid[1] = 1
	}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

// RoPEInterleaved applies interleaved-pair rotary position embedding at position pos to q and k in place, across numHeads/numKVHeads of headDim each.
func (e *MathEngine) RoPEInterleaved(ctx backend.DriverContext, q, k backend.DevicePtr, numHeads, numKVHeads, headDim, pos int, theta float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if headDim%2 != 0 {
		return fmt.Errorf("RoPEInterleaved: headDim=%d is odd; rotary pairs need an even head dim", headDim)
	}
	ps := e.getKernelPS(backend.KERNEL_ROPE_INTERLEAVED)
	buffers := []backend.DevicePtr{q, k}
	args := []any{
		uint32(numHeads), uint32(numKVHeads), uint32(headDim),
		int32(pos), theta,
	}
	return e.dispatch1D(ctx, ps, numHeads*(headDim/2), buffers, args)
}

// RoPEInterleavedBatched applies interleaved-pair rotary position embedding in place to q and k across numRows rows, each row's position offset from startPos by its row index.
func (e *MathEngine) RoPEInterleavedBatched(ctx backend.DriverContext, q, k backend.DevicePtr, numRows, numHeads, numKVHeads, headDim, startPos int, theta float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	if headDim%2 != 0 {
		return fmt.Errorf("RoPEInterleavedBatched: headDim=%d is odd", headDim)
	}
	if numRows <= 0 {
		return nil
	}
	ps := e.getKernelPS(backend.KERNEL_ROPE_INTERLEAVED_BATCHED)
	buffers := []backend.DevicePtr{q, k}
	args := []any{
		uint32(numRows), uint32(numHeads), uint32(numKVHeads), uint32(headDim),
		int32(startPos), theta,
	}
	perRow := numHeads * (headDim / 2)
	tg := [3]uint32{64, 1, 1}
	if perRow < 64 {
		tg[0] = uint32(perRow)
	}
	grid := [3]uint32{(uint32(perRow) + tg[0] - 1) / tg[0], uint32(numRows), 1}
	return e.loader.DispatchCompute(ps, grid, tg, buffers, args, e.getQueue(ctx))
}
