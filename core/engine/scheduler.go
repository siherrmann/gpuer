package engine

// Diffusion noise schedulers (DDIM / Euler / DPM-Solver) + the on-GPU Euler
// sigma/timestep schedule. Orchestrates MathEngine dispatches; no dependency on
// gpuer's VM. Consumed by modelrunner/modalities/diffusion.

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"
)

const (
	SCHEDULER_DDIM            SchedulerType = iota // denoising diffusion implicit model
	SCHEDULER_EULER                                // Euler discrete
	SCHEDULER_EULER_ANCESTRAL                      // Euler with ancestral noise
	SCHEDULER_DPM_SOLVER                           // DPM-Solver++ multistep
	SCHEDULER_FLOW_MATCHING                        // rectified flow matching
)

// ==============================================================================
// DIFFUSION SCHEDULER INTERFACES & EULER SIGMAS
// ==============================================================================

type SchedulerType int

type Scheduler interface {
	SetTimesteps(numInferenceSteps int) []int
	StepGPU(eng backend.MathEngine, ctx backend.DriverContext, modelOutput, sample, prevSample backend.DevicePtr, numElements, timestep, prevTimestep int, eta float32) error
	StepAncestralGPU(eng backend.MathEngine, ctx backend.DriverContext, modelOutput, sample, prevSample, noiseScratch backend.DevicePtr, numElements, stepIdx int) error
	ScaleModelInputDev(eng backend.MathEngine, ctx backend.DriverContext, sample, outScratch backend.DevicePtr, numElements, timestep int) (backend.DevicePtr, error)
	InitNoiseSigma() float32
	GetTimestepsFloat() []float64
}

type NoiseScheduler struct {
	Type              SchedulerType
	NumTrainTimesteps int
	BetaStart         float32
	BetaEnd           float32
	Timesteps         []int
	Sigmas            []float32
	AlphasCumprod     []float32
	schedule          EulerScheduleParams
}

func NewNoiseScheduler(schedType SchedulerType, numTrainTimesteps int, betaStart, betaEnd float32) *NoiseScheduler {
	return &NoiseScheduler{
		Type:              schedType,
		NumTrainTimesteps: numTrainTimesteps,
		BetaStart:         betaStart,
		BetaEnd:           betaEnd,
		schedule:          ComputeEulerSigmas(numTrainTimesteps, betaStart, betaEnd, 20),
	}
}

func NewDDIMScheduler(numTrainTimesteps int, betaStart, betaEnd float32) *NoiseScheduler {
	return NewNoiseScheduler(SCHEDULER_DDIM, numTrainTimesteps, betaStart, betaEnd)
}

func NewEulerDiscreteScheduler(numTrainTimesteps int, betaStart, betaEnd float32) *NoiseScheduler {
	return NewNoiseScheduler(SCHEDULER_EULER, numTrainTimesteps, betaStart, betaEnd)
}

func NewDPMSolverMultistepScheduler(numTrainTimesteps int, betaStart, betaEnd float32) *NoiseScheduler {
	return NewNoiseScheduler(SCHEDULER_DPM_SOLVER, numTrainTimesteps, betaStart, betaEnd)
}

func (s *NoiseScheduler) SetTimesteps(numInferenceSteps int) []int {
	s.schedule = ComputeEulerSigmas(s.NumTrainTimesteps, s.BetaStart, s.BetaEnd, numInferenceSteps)
	s.Timesteps = s.schedule.Timesteps
	s.Sigmas = s.schedule.Sigmas
	return s.Timesteps
}

func (s *NoiseScheduler) InitNoiseSigma() float32 {
	if len(s.schedule.Sigmas) > 0 {
		return s.schedule.Sigmas[0]
	}
	return 1.0
}

func (s *NoiseScheduler) GetTimestepsFloat() []float64 {
	res := make([]float64, len(s.schedule.Timesteps))
	for i, t := range s.schedule.Timesteps {
		res[i] = float64(t)
	}
	return res
}

func (s *NoiseScheduler) StepGPU(eng backend.MathEngine, ctx backend.DriverContext, modelOutput, sample, prevSample backend.DevicePtr, numElements, timestep, prevTimestep int, eta float32) error {
	stepIdx := 0
	for i, t := range s.schedule.Timesteps {
		if t == timestep {
			stepIdx = i
			break
		}
	}
	if stepIdx >= len(s.schedule.DtCoeffs) {
		stepIdx = 0
	}
	return eng.EulerStep(ctx, sample, modelOutput, prevSample, numElements, s.schedule.SqrtOneMinusAlpha[stepIdx], s.schedule.SqrtAlpha[stepIdx], s.schedule.Sigmas[stepIdx], s.schedule.DtCoeffs[stepIdx])
}

func (s *NoiseScheduler) StepAncestralGPU(eng backend.MathEngine, ctx backend.DriverContext, modelOutput, sample, prevSample, noiseScratch backend.DevicePtr, numElements, stepIdx int) error {
	if stepIdx < 0 || stepIdx >= len(s.schedule.DtCoeffs) {
		stepIdx = 0
	}
	return eng.EulerStep(ctx, sample, modelOutput, prevSample, numElements, s.schedule.SqrtOneMinusAlpha[stepIdx], s.schedule.SqrtAlpha[stepIdx], s.schedule.Sigmas[stepIdx], s.schedule.DtCoeffs[stepIdx])
}

func (s *NoiseScheduler) ScaleModelInputDev(eng backend.MathEngine, ctx backend.DriverContext, sample, outScratch backend.DevicePtr, numElements, timestep int) (backend.DevicePtr, error) {
	if eng == nil || sample == nil {
		return sample, nil
	}
	scale := float32(1.0)
	stepIdx := 0
	for i, t := range s.schedule.Timesteps {
		if t == timestep {
			stepIdx = i
			break
		}
	}
	if stepIdx < len(s.schedule.Sigmas) {

		sigma := s.schedule.Sigmas[stepIdx]
		scale = float32(1.0 / math.Sqrt(float64(sigma*sigma+1.0)))
	}
	if outScratch == nil || outScratch == sample {
		return sample, nil
	}
	if err := eng.Scale(ctx, sample, outScratch, numElements, scale); err != nil {
		return nil, err
	}
	return outScratch, nil
}

type EulerScheduleParams struct {
	Timesteps         []int
	Sigmas            []float32
	DtCoeffs          []float32
	SqrtOneMinusAlpha []float32
	SqrtAlpha         []float32
}

// GPUEulerSchedule holds GPU device memory allocations for all diffusion noise schedule tensors.
type GPUEulerSchedule struct {
	Timesteps         backend.DevicePtr // []int32 (numInferenceSteps)
	Sigmas            backend.DevicePtr // []float32 (numInferenceSteps + 1)
	DtCoeffs          backend.DevicePtr // []float32 (numInferenceSteps)
	SqrtOneMinusAlpha backend.DevicePtr // []float32 (numInferenceSteps)
	SqrtAlpha         backend.DevicePtr // []float32 (numInferenceSteps)
	NumInferenceSteps int
	NumTrainTimesteps int
	IsOffsetSubslice  bool
}

// Free releases the schedule buffers, unless they are views into a pool the
// caller owns.
func (s *GPUEulerSchedule) Free(driver backend.GPUDriver) {
	if driver == nil || s.IsOffsetSubslice {
		return
	}
	if s.Timesteps != nil {
		_ = driver.Free(s.Timesteps)
	}
	if s.Sigmas != nil {
		_ = driver.Free(s.Sigmas)
	}
	if s.DtCoeffs != nil {
		_ = driver.Free(s.DtCoeffs)
	}
	if s.SqrtOneMinusAlpha != nil {
		_ = driver.Free(s.SqrtOneMinusAlpha)
	}
	if s.SqrtAlpha != nil {
		_ = driver.Free(s.SqrtAlpha)
	}
}

// ComputeGPUEulerSchedule builds the Euler timesteps, sigmas and step
// coefficients on the device and returns the buffers holding them.
func ComputeGPUEulerSchedule(
	ctx backend.DriverContext,
	mathEng backend.MathEngine,
	driver backend.GPUDriver,
	numTrainTimesteps int,
	betaStart, betaEnd float32,
	numInferenceSteps int,
) (*GPUEulerSchedule, error) {
	if numInferenceSteps <= 0 {
		numInferenceSteps = 20
	}
	if numTrainTimesteps <= 0 {
		numTrainTimesteps = 1000
	}

	dTimesteps, err := driver.Alloc(int64(numInferenceSteps * 4))
	if err != nil {
		return nil, fmt.Errorf("failed to allocate timesteps buffer: %w", err)
	}
	dSigmas, err := driver.Alloc(int64((numInferenceSteps + 1) * 4))
	if err != nil {
		_ = driver.Free(dTimesteps)
		return nil, fmt.Errorf("failed to allocate sigmas buffer: %w", err)
	}
	dDtCoeffs, err := driver.Alloc(int64(numInferenceSteps * 4))
	if err != nil {
		_ = driver.Free(dTimesteps)
		_ = driver.Free(dSigmas)
		return nil, fmt.Errorf("failed to allocate dtCoeffs buffer: %w", err)
	}
	dSq1m, err := driver.Alloc(int64(numInferenceSteps * 4))
	if err != nil {
		_ = driver.Free(dTimesteps)
		_ = driver.Free(dSigmas)
		_ = driver.Free(dDtCoeffs)
		return nil, fmt.Errorf("failed to allocate sqrtOneMinusAlpha buffer: %w", err)
	}
	dSqa, err := driver.Alloc(int64(numInferenceSteps * 4))
	if err != nil {
		_ = driver.Free(dTimesteps)
		_ = driver.Free(dSigmas)
		_ = driver.Free(dDtCoeffs)
		_ = driver.Free(dSq1m)
		return nil, fmt.Errorf("failed to allocate sqrtAlpha buffer: %w", err)
	}

	if err := mathEng.ComputeEulerSchedule(ctx, dTimesteps, dSigmas, dDtCoeffs, dSq1m, dSqa, numTrainTimesteps, numInferenceSteps, betaStart, betaEnd); err != nil {
		_ = driver.Free(dTimesteps)
		_ = driver.Free(dSigmas)
		_ = driver.Free(dDtCoeffs)
		_ = driver.Free(dSq1m)
		_ = driver.Free(dSqa)
		return nil, fmt.Errorf("failed to compute GPU Euler schedule: %w", err)
	}

	return &GPUEulerSchedule{
		Timesteps:         dTimesteps,
		Sigmas:            dSigmas,
		DtCoeffs:          dDtCoeffs,
		SqrtOneMinusAlpha: dSq1m,
		SqrtAlpha:         dSqa,
		NumInferenceSteps: numInferenceSteps,
		NumTrainTimesteps: numTrainTimesteps,
	}, nil
}

// DownloadHostSchedule reads the schedule back into host slices, for a caller
// that steps on the host.
func (s *GPUEulerSchedule) DownloadHostSchedule(driver backend.GPUDriver) (EulerScheduleParams, error) {
	tBytes := make([]byte, s.NumInferenceSteps*4)
	sBytes := make([]byte, (s.NumInferenceSteps+1)*4)
	dtBytes := make([]byte, s.NumInferenceSteps*4)
	sq1mBytes := make([]byte, s.NumInferenceSteps*4)
	sqaBytes := make([]byte, s.NumInferenceSteps*4)

	if err := driver.MemcpyD2H(tBytes, s.Timesteps); err != nil {
		return EulerScheduleParams{}, err
	}
	if err := driver.MemcpyD2H(sBytes, s.Sigmas); err != nil {
		return EulerScheduleParams{}, err
	}
	if err := driver.MemcpyD2H(dtBytes, s.DtCoeffs); err != nil {
		return EulerScheduleParams{}, err
	}
	if err := driver.MemcpyD2H(sq1mBytes, s.SqrtOneMinusAlpha); err != nil {
		return EulerScheduleParams{}, err
	}
	if err := driver.MemcpyD2H(sqaBytes, s.SqrtAlpha); err != nil {
		return EulerScheduleParams{}, err
	}

	tInt32 := unsafe.Slice((*int32)(unsafe.Pointer(&tBytes[0])), s.NumInferenceSteps)
	timesteps := make([]int, s.NumInferenceSteps)
	for i, v := range tInt32 {
		timesteps[i] = int(v)
	}

	return EulerScheduleParams{
		Timesteps:         timesteps,
		Sigmas:            unsafe.Slice((*float32)(unsafe.Pointer(&sBytes[0])), s.NumInferenceSteps+1),
		DtCoeffs:          unsafe.Slice((*float32)(unsafe.Pointer(&dtBytes[0])), s.NumInferenceSteps),
		SqrtOneMinusAlpha: unsafe.Slice((*float32)(unsafe.Pointer(&sq1mBytes[0])), s.NumInferenceSteps),
		SqrtAlpha:         unsafe.Slice((*float32)(unsafe.Pointer(&sqaBytes[0])), s.NumInferenceSteps),
	}, nil
}

// ComputeEulerSigmas is the host form of the schedule: numInferenceSteps
// timesteps and one sigma more, from the beta range of the training schedule.
func ComputeEulerSigmas(numTrainTimesteps int, betaStart, betaEnd float32, numInferenceSteps int) EulerScheduleParams {
	d := cpu.NewDriver()
	_ = d.Init()
	defer d.Close()

	mathEng := cpumath.NewMathEngine(d)
	ctx := backend.DriverContext{Driver: d}

	sched, err := ComputeGPUEulerSchedule(ctx, mathEng, d, numTrainTimesteps, betaStart, betaEnd, numInferenceSteps)
	if err != nil {
		return EulerScheduleParams{}
	}
	defer sched.Free(d)

	hostSched, _ := sched.DownloadHostSchedule(d)
	return hostSched
}

// AppendEulerDenoisingStep appends a complete Denoising Step (UNet output -> Euler update).
