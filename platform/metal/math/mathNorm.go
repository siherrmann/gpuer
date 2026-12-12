//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathNorm.go: the Metal implementations of backend.Norm.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) RMSNorm(ctx backend.DriverContext, in, gamma, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32, normType ...backend.NormType) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	nT := backend.NORM_TYPE_STANDARD
	if len(normType) > 0 {
		nT = normType[0]
	}
	ps := e.getKernelPS(backend.KERNEL_RMSNORM)
	grid := [3]uint32{uint32(batchSeq), 1, 1}
	threadgroup := [3]uint32{256, 1, 1}
	buffers := []backend.DevicePtr{in, gamma, out}
	args := []any{uint32(hiddenDim), uint32(nT), float32(eps)}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) LayerNorm(ctx backend.DriverContext, in, gamma, beta, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_LAYERNORM)

	var gammaPtr, betaPtr backend.DevicePtr
	if gamma != nil {
		gammaPtr = gamma
	}
	if beta != nil {
		betaPtr = beta
	}

	buffers := []backend.DevicePtr{in, gammaPtr, betaPtr, out}
	args := []any{int32(hiddenDim), eps}
	grid := [3]uint32{uint32(batchSeq), 1, 1}
	threadgroup := [3]uint32{32, 1, 1}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

func (e *MathEngine) GroupNorm(ctx backend.DriverContext, in, gamma, beta, out backend.DevicePtr, batch, channels, height, width, numGroups int, eps float32) error {
	if err := e.initLoader(); err == nil {
		if ps, ok := e.kernels[backend.KERNEL_GROUPNORM]; ok && ps != 0 {
			var gPtr, bPtr backend.DevicePtr
			hasGamma := int32(0)
			hasBeta := int32(0)
			if gamma != nil {
				gPtr = gamma
				hasGamma = 1
			} else {
				gPtr = in
			}
			if beta != nil {
				bPtr = beta
				hasBeta = 1
			} else {
				bPtr = in
			}
			buffers := []backend.DevicePtr{in, gPtr, bPtr, out}
			args := []any{
				int32(batch), int32(channels), int32(height), int32(width),
				int32(numGroups), float32(eps),
				hasGamma, hasBeta,
			}
			grid := [3]uint32{uint32(numGroups), uint32(batch), 1}
			if grid[0] == 0 {
				grid[0] = 1
			}
			if grid[1] == 0 {
				grid[1] = 1
			}
			threadgroup := [3]uint32{backend.GroupNormThreads, 1, 1}
			return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
		}
	}
	return fmt.Errorf("groupnorm_kernel missing")
}

func (e *MathEngine) BatchNorm1D(ctx backend.DriverContext, in, gamma, beta, mean, variance, out backend.DevicePtr, channels, length int, eps float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_BATCHNORM1D)
	if ps == 0 {
		return fmt.Errorf("batchnorm1d_kernel missing")
	}
	buffers := []backend.DevicePtr{in, gamma, beta, mean, variance, out}
	args := []any{int32(channels), int32(length), float32(eps)}
	return e.dispatch1D(ctx, ps, channels*length, buffers, args)
}

// VarianceNorm normalizes each of batchSeq rows of in (hiddenDim wide) by its variance (no mean subtraction), optionally scaling by alpha, writing to out.
func (e *MathEngine) VarianceNorm(ctx backend.DriverContext, in, alpha, out backend.DevicePtr, batchSeq, hiddenDim int, eps float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_VARIANCENORM)

	var alphaPtr backend.DevicePtr
	if alpha != nil {
		alphaPtr = alpha
	}

	buffers := []backend.DevicePtr{in, alphaPtr, out}
	args := []any{int32(hiddenDim), eps}
	grid := [3]uint32{uint32(batchSeq), 1, 1}
	threadgroup := [3]uint32{32, 1, 1}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}
