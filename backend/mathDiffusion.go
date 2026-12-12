package backend

// diffusionOps covers classifier-free guidance and the discrete noise
// schedule update steps (Euler, Euler Ancestral, DDIM) used by diffusion
// image/video pipelines.
type diffusionOps interface {
	// CFGGuidance performs Classifier-Free Guidance extrapolation on GPU VRAM.
	CFGGuidance(ctx DriverContext, cond, uncond, out DevicePtr, numElements int, scale float32) error

	// EulerStep computes one discrete Euler noise schedule update step.
	EulerStep(ctx DriverContext, sample, modelOutput, prevSample DevicePtr, numElements int, sqrtOneMinusAlpha, sqrtAlpha, sigmaT, dtCoeff float32) error

	// ComputeEulerSchedule generates discrete timesteps, sigmas, dt coefficients, and alpha factors entirely on the GPU.
	ComputeEulerSchedule(ctx DriverContext, outTimesteps, outSigmas, outDtCoeffs, outSqrtOneMinusAlpha, outSqrtAlpha DevicePtr, numTrainTimesteps, numInferenceSteps int, betaStart, betaEnd float32) error
}
