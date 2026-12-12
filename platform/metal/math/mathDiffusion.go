//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathDiffusion.go: the Metal implementations of backend.Diffusion.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) CFGGuidance(ctx backend.DriverContext, cond, uncond, out backend.DevicePtr, numElements int, scale float32) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_CFG_GUIDANCE); ps != 0 {
			buffers := []backend.DevicePtr{cond, uncond, out}
			args := []any{int32(numElements), float32(scale)}
			return e.dispatch1D(ctx, ps, numElements, buffers, args)
		}
	}
	return fmt.Errorf("cfg_guidance_kernel missing")
}

func (e *MathEngine) EulerStep(ctx backend.DriverContext, sample, modelOutput, prevSample backend.DevicePtr, numElements int, sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff float32) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_EULER_STEP); ps != 0 {
			buffers := []backend.DevicePtr{sample, modelOutput, prevSample}
			args := []any{
				int32(numElements),
				float32(sqrtOneMinusAlpha),
				float32(sqrtAlpha),
				float32(sigmaT),
				float32(dtCoeff),
			}
			return e.dispatch1D(ctx, ps, numElements, buffers, args)
		}
	}
	return fmt.Errorf("euler_step_kernel missing")
}

func (e *MathEngine) ComputeEulerSchedule(ctx backend.DriverContext, outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha backend.DevicePtr, numTrainTimesteps, numInferenceSteps int, betaStart, betaEnd float32) error {
	if err := e.initLoader(); err == nil {
		if ps := e.getKernelPS(backend.KERNEL_EULER_SCHEDULE); ps != 0 {
			buffers := []backend.DevicePtr{outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha}
			args := []any{
				int32(numTrainTimesteps),
				int32(numInferenceSteps),
				float32(betaStart),
				float32(betaEnd),
			}
			grid := [3]uint32{1, 1, 1}
			tg := [3]uint32{256, 1, 1}
			return e.loader.DispatchCompute(ps, grid, tg, buffers, args, e.getQueue(ctx))
		}
	}
	return fmt.Errorf("euler_schedule_kernel missing")
}
