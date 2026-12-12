//go:build metal || darwin

package math

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

// Oracles are hand-written from the nn.metal kernels, not derived from the Go call site.
func cfgGuidanceFloat64Oracle(cond, uncond []float32, scale float32) []float32 {
	out := make([]float32, len(cond))
	for i := range cond {
		cn := float64(cond[i])
		un := float64(uncond[i])
		out[i] = float32(un + float64(scale)*(cn-un))
	}
	return out
}

func cfgGuidanceRescaledFloat64Oracle(cond, uncond []float32, scale, rescaleFactor float32) []float32 {
	out := cfgGuidanceFloat64Oracle(cond, uncond, scale)
	if rescaleFactor <= 0 {
		return out
	}
	n := len(out)
	var sumC, sumO float64
	for i := 0; i < n; i++ {
		sumC += float64(cond[i])
		sumO += float64(out[i])
	}
	meanC := sumC / float64(n)
	meanO := sumO / float64(n)

	var sqC, sqO float64
	for i := 0; i < n; i++ {
		dc := float64(cond[i]) - meanC
		do := float64(out[i]) - meanO
		sqC += dc * dc
		sqO += do * do
	}
	stdC := math.Sqrt(sqC / float64(n))
	stdO := math.Sqrt(sqO / float64(n))

	ratio := 1.0
	if stdO > 1e-8 {
		ratio = stdC / stdO
	}
	factor := float64(rescaleFactor)*ratio + (1 - float64(rescaleFactor))
	for i := 0; i < n; i++ {
		out[i] = float32(float64(out[i]) * factor)
	}
	return out
}

func eulerStepFloat64Oracle(sample, modelOutput []float32, dtCoeff float32) []float32 {
	out := make([]float32, len(sample))
	for i := range sample {
		out[i] = float32(float64(sample[i]) + float64(modelOutput[i])*float64(dtCoeff))
	}
	return out
}

func eulerAncestralStepFloat64Oracle(sample, modelOutput, noise []float32, dtCoeff, sigmaUp float32) []float32 {
	out := make([]float32, len(sample))
	for i := range sample {
		out[i] = float32(float64(sample[i]) + float64(modelOutput[i])*float64(dtCoeff) + float64(noise[i])*float64(sigmaUp))
	}
	return out
}

func ddimStepFloat64Oracle(sample, modelOutput []float32, alphaT, alphaPrev, eta float32) []float32 {
	out := make([]float32, len(sample))
	aT := float64(alphaT)
	aPrev := float64(alphaPrev)
	etaF := float64(eta)

	sqrtAlphaT := math.Sqrt(math.Max(0, aT))
	sqrtOneMinusAlphaT := math.Sqrt(math.Max(0, 1-aT))
	denomAlpha := sqrtAlphaT
	if denomAlpha <= 1e-7 {
		denomAlpha = 1e-7
	}
	sqrtAlphaPrev := math.Sqrt(math.Max(0, aPrev))

	sigmaT := 0.0
	if etaF > 0 && aT > 0 && aPrev > 0 {
		varRatio := ((1 - aPrev) / (1 - aT)) * (1 - aT/aPrev)
		sigmaT = etaF * math.Sqrt(math.Max(0, varRatio))
	}

	for i := range sample {
		s := float64(sample[i])
		m := float64(modelOutput[i])
		predOriginal := (s - sqrtOneMinusAlphaT*m) / denomAlpha
		dirXt := math.Sqrt(math.Max(0, 1-aPrev-sigmaT*sigmaT)) * m
		out[i] = float32(sqrtAlphaPrev*predOriginal + dirXt)
	}
	return out
}

func computeEulerScheduleFloat64Oracle(numTrainTimesteps, numInferenceSteps int, betaStart, betaEnd float32) (timesteps []int32, sigmas, dtCoeffs, sqrtOneMinusAlpha, sqrtAlpha []float32) {
	if numTrainTimesteps > 1024 {
		numTrainTimesteps = 1024
	}
	if numInferenceSteps > 255 {
		numInferenceSteps = 255
	}

	sqrtBetaStart := math.Sqrt(float64(betaStart))
	sqrtBetaEnd := math.Sqrt(float64(betaEnd))
	invTrain := 0.0
	if numTrainTimesteps > 1 {
		invTrain = 1.0 / float64(numTrainTimesteps-1)
	}

	alphasCumprod := make([]float64, numTrainTimesteps)
	allSigmas := make([]float64, numTrainTimesteps)
	prod := 1.0
	for k := 0; k < numTrainTimesteps; k++ {
		sqrtBeta := sqrtBetaStart + float64(k)*invTrain*(sqrtBetaEnd-sqrtBetaStart)
		beta := sqrtBeta * sqrtBeta
		alpha := 1.0 - beta
		prod *= alpha
		alphasCumprod[k] = prod
		allSigmas[k] = math.Sqrt((1.0 - prod) / prod)
	}

	timesteps = make([]int32, numInferenceSteps)
	sigmas = make([]float32, numInferenceSteps+1)
	dtCoeffs = make([]float32, numInferenceSteps)
	sqrtOneMinusAlpha = make([]float32, numInferenceSteps)
	sqrtAlpha = make([]float32, numInferenceSteps)

	invInf := 0.0
	if numInferenceSteps > 1 {
		invInf = 1.0 / float64(numInferenceSteps-1)
	}

	stepSigmas := make([]float64, numInferenceSteps+1)
	for i := 0; i < numInferenceSteps; i++ {
		tF := float64(numTrainTimesteps - 1)
		if numInferenceSteps > 1 {
			tF -= float64(i) * float64(numTrainTimesteps-1) * invInf
		}
		tInt := int(math.Round(tF))
		if tInt < 0 {
			tInt = 0
		}
		if tInt >= numTrainTimesteps {
			tInt = numTrainTimesteps - 1
		}
		timesteps[i] = int32(tInt)

		lowIdx := int(math.Floor(tF))
		highIdx := int(math.Ceil(tF))
		if lowIdx < 0 {
			lowIdx = 0
		}
		if highIdx >= numTrainTimesteps {
			highIdx = numTrainTimesteps - 1
		}
		weight := tF - float64(lowIdx)
		s := allSigmas[lowIdx]*(1-weight) + allSigmas[highIdx]*weight
		stepSigmas[i] = s
		sigmas[i] = float32(s)

		ac := alphasCumprod[tInt]
		sqrtOneMinusAlpha[i] = float32(math.Sqrt(1 - ac))
		sqrtAlpha[i] = float32(math.Sqrt(ac))
	}
	stepSigmas[numInferenceSteps] = 0.0
	sigmas[numInferenceSteps] = 0.0

	for i := 0; i < numInferenceSteps; i++ {
		dtCoeffs[i] = float32(stepSigmas[i+1] - stepSigmas[i])
	}
	return timesteps, sigmas, dtCoeffs, sqrtOneMinusAlpha, sqrtAlpha
}

func assertRelClose(t *testing.T, label string, want, got []float32, relEps float64) {
	t.Helper()
	if len(want) != len(got) {
		require.Failf(t, "failed", "%s: length mismatch: want=%d got=%d", label, len(want), len(got))
	}
	var maxRel float64
	var worst int
	for i := range want {
		den := math.Abs(float64(want[i]))
		if den < 1e-4 {
			den = 1e-4
		}
		rel := math.Abs(float64(got[i]-want[i])) / den
		if rel > maxRel {
			maxRel = rel
			worst = i
		}
	}
	if maxRel > relEps {
		require.Failf(t, "failed", "%s: maxRel %.3e at index %d (want=%v got=%v) exceeds %.3e", label, maxRel, worst, want[worst], got[worst], relEps)
	}
}

func TestMathEngine_CFGGuidance(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 64
		dA, dB, dC := devZeros(t, d, n), devZeros(t, d, n), devZeros(t, d, n)
		assert.NoError(t, eng.CFGGuidance(ctx, dA, dB, dC, n, 7.5))

	})
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		cases := []struct {
			name  string
			n     int
			scale float32
		}{
			{"typical_scale_7.5", 257, 7.5},
			{"scale_1_reproduces_cond", 64, 1.0},
			{"scale_0_reproduces_uncond", 64, 0.0},
			{"negative_scale", 100, -2.0},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				r := rand.New(rand.NewSource(1))
				hCond := make([]float32, c.n)
				hUncond := make([]float32, c.n)
				for i := range hCond {
					hCond[i] = r.Float32()*4 - 2
					hUncond[i] = r.Float32()*4 - 2
				}

				dCond, _ := d.Alloc(int64(c.n * 4))
				dUncond, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dCond)
				defer d.Free(dUncond)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dCond, testFloat32ToBytes(hCond))
				_ = d.MemcpyH2D(dUncond, testFloat32ToBytes(hUncond))

				if err := mathEng.CFGGuidance(ctx, dCond, dUncond, dOut, c.n, c.scale); err != nil {
					require.Failf(t, "failed", "CFGGuidance: %v", err)
				}
				_ = d.SynchronizeDevice()

				want := cfgGuidanceFloat64Oracle(hCond, hUncond, c.scale)
				got := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
				if err := testAssertDrift(want, got, 1e-4); err != nil {
					require.Failf(t, "failed", "CFGGuidance diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_EulerStep(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 64
		dA, dB, dC := devZeros(t, d, n), devZeros(t, d, n), devZeros(t, d, n)
		assert.NoError(t, eng.EulerStep(ctx, dA, dB, dC, n, 0.5, 0.5, 0.1, 0.05))

	})
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		cases := []struct {
			name    string
			n       int
			dtCoeff float32
		}{
			{"small_positive_dt", 128, 0.05},
			{"negative_dt", 300, -0.12},
			{"zero_dt_is_identity", 64, 0.0},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				r := rand.New(rand.NewSource(3))
				hSample := make([]float32, c.n)
				hModel := make([]float32, c.n)
				for i := range hSample {
					hSample[i] = r.Float32()*2 - 1
					hModel[i] = r.Float32()*2 - 1
				}

				dSample, _ := d.Alloc(int64(c.n * 4))
				dModel, _ := d.Alloc(int64(c.n * 4))
				dPrev, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dSample)
				defer d.Free(dModel)
				defer d.Free(dPrev)
				_ = d.MemcpyH2D(dSample, testFloat32ToBytes(hSample))
				_ = d.MemcpyH2D(dModel, testFloat32ToBytes(hModel))

				if err := mathEng.EulerStep(ctx, dSample, dModel, dPrev, c.n, 0.9, 0.1, 123.456, c.dtCoeff); err != nil {
					require.Failf(t, "failed", "EulerStep: %v", err)
				}
				_ = d.SynchronizeDevice()

				want := eulerStepFloat64Oracle(hSample, hModel, c.dtCoeff)
				got := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(got), dPrev)
				if err := testAssertDrift(want, got, 1e-4); err != nil {
					require.Failf(t, "failed", "EulerStep diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_ComputeEulerSchedule(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dTimesteps, dSigmas, dDtCoeffs := devZeros(t, d, 20), devZeros(t, d, 20), devZeros(t, d, 20)
		dSqrtOneMinusAlpha, dSqrtAlpha := devZeros(t, d, 20), devZeros(t, d, 20)
		err := eng.ComputeEulerSchedule(ctx, dTimesteps, dSigmas, dDtCoeffs, dSqrtOneMinusAlpha, dSqrtAlpha, 1000, 20, 0.00085, 0.012)
		require.NoError(t, err)

	})
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		cases := []struct {
			name               string
			numTrainTimesteps  int
			numInferenceSteps  int
			betaStart, betaEnd float32
		}{
			{"sd1x_schedule_1000train_20steps", 1000, 20, 0.00085, 0.012},
			{"sd1x_schedule_1000train_4steps", 1000, 4, 0.00085, 0.012},
			{"small_train_set", 50, 10, 0.0001, 0.02},
			{"single_inference_step", 100, 1, 0.0001, 0.02},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				wantTimesteps, wantSigmas, wantDt, wantSqrt1MA, wantSqrtA :=
					computeEulerScheduleFloat64Oracle(c.numTrainTimesteps, c.numInferenceSteps, c.betaStart, c.betaEnd)

				dTimesteps, _ := d.Alloc(int64(c.numInferenceSteps * 4))
				dSigmas, _ := d.Alloc(int64((c.numInferenceSteps + 1) * 4))
				dDt, _ := d.Alloc(int64(c.numInferenceSteps * 4))
				dSqrt1MA, _ := d.Alloc(int64(c.numInferenceSteps * 4))
				dSqrtA, _ := d.Alloc(int64(c.numInferenceSteps * 4))
				defer d.Free(dTimesteps)
				defer d.Free(dSigmas)
				defer d.Free(dDt)
				defer d.Free(dSqrt1MA)
				defer d.Free(dSqrtA)

				if err := mathEng.ComputeEulerSchedule(ctx, dTimesteps, dSigmas, dDt, dSqrt1MA, dSqrtA,
					c.numTrainTimesteps, c.numInferenceSteps, c.betaStart, c.betaEnd); err != nil {
					require.Failf(t, "failed", "ComputeEulerSchedule: %v", err)
				}
				_ = d.SynchronizeDevice()

				gotTimesteps := make([]int32, c.numInferenceSteps)
				_ = d.MemcpyD2H(testInt32ToBytes(gotTimesteps), dTimesteps)
				for i := range wantTimesteps {
					if gotTimesteps[i] != wantTimesteps[i] {
						require.Failf(t, "failed", "timesteps[%d] = %d, want %d", i, gotTimesteps[i], wantTimesteps[i])
					}
				}

				gotSigmas := make([]float32, c.numInferenceSteps+1)
				_ = d.MemcpyD2H(testFloat32ToBytes(gotSigmas), dSigmas)
				gotDt := make([]float32, c.numInferenceSteps)
				_ = d.MemcpyD2H(testFloat32ToBytes(gotDt), dDt)
				gotSqrt1MA := make([]float32, c.numInferenceSteps)
				_ = d.MemcpyD2H(testFloat32ToBytes(gotSqrt1MA), dSqrt1MA)
				gotSqrtA := make([]float32, c.numInferenceSteps)
				_ = d.MemcpyD2H(testFloat32ToBytes(gotSqrtA), dSqrtA)

				assertRelClose(t, "sigmas", wantSigmas, gotSigmas, 5e-3)
				assertRelClose(t, "dtCoeffs", wantDt, gotDt, 5e-3)
				assertRelClose(t, "sqrtOneMinusAlpha", wantSqrt1MA, gotSqrt1MA, 5e-3)
				assertRelClose(t, "sqrtAlpha", wantSqrtA, gotSqrtA, 5e-3)
			})
		}

	})
}
