package engine

import (
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
)

func TestNoiseScheduler_InitNoiseSigma(t *testing.T) {
	t.Run("empty schedule defaults to 1.0", func(t *testing.T) {
		assert.Equal(t, float32(1.0), (&NoiseScheduler{}).InitNoiseSigma())
	})
	t.Run("returns the first sigma", func(t *testing.T) {
		s := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
		s.SetTimesteps(20)
		assert.Equal(t, s.Sigmas[0], s.InitNoiseSigma())
	})
}

func TestNoiseScheduler_StepGPU(t *testing.T) {
	ctx, eng, alloc := newEagerTestCtx(t)
	buf := alloc()
	s := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
	s.SetTimesteps(20)

	t.Run("known timestep", func(t *testing.T) {
		err := s.StepGPU(eng, ctx, buf, buf, buf, 64, s.Timesteps[2], s.Timesteps[3], 0)
		assert.NoError(t, err)
	})
	t.Run("unknown timestep falls back to step 0", func(t *testing.T) {
		err := s.StepGPU(eng, ctx, buf, buf, buf, 64, -999, -998, 0)
		assert.NoError(t, err)
	})
}

func TestNoiseScheduler_StepAncestralGPU(t *testing.T) {
	ctx, eng, alloc := newEagerTestCtx(t)
	buf := alloc()
	s := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
	s.SetTimesteps(20)

	t.Run("valid step index", func(t *testing.T) {
		assert.NoError(t, s.StepAncestralGPU(eng, ctx, buf, buf, buf, buf, 64, 2))
	})
	t.Run("out of range step index resets to 0", func(t *testing.T) {
		assert.NoError(t, s.StepAncestralGPU(eng, ctx, buf, buf, buf, buf, 64, -1))
		assert.NoError(t, s.StepAncestralGPU(eng, ctx, buf, buf, buf, buf, 64, 9999))
	})
}

func TestNoiseScheduler_ScaleModelInputDev(t *testing.T) {
	ctx, eng, alloc := newEagerTestCtx(t)
	buf, out := alloc(), alloc()
	s := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
	s.SetTimesteps(20)

	t.Run("nil engine returns the sample unchanged", func(t *testing.T) {
		got, err := s.ScaleModelInputDev(nil, ctx, buf, out, 64, s.Timesteps[0])
		require.NoError(t, err)
		assert.Equal(t, buf, got)
	})
	t.Run("nil outScratch returns the sample unchanged", func(t *testing.T) {
		got, err := s.ScaleModelInputDev(eng, ctx, buf, nil, 64, s.Timesteps[0])
		require.NoError(t, err)
		assert.Equal(t, buf, got)
	})
	t.Run("outScratch aliasing the sample returns it unchanged", func(t *testing.T) {
		got, err := s.ScaleModelInputDev(eng, ctx, buf, buf, 64, s.Timesteps[0])
		require.NoError(t, err)
		assert.Equal(t, buf, got)
	})
	t.Run("forwards to Scale", func(t *testing.T) {
		got, err := s.ScaleModelInputDev(eng, ctx, buf, out, 64, s.Timesteps[0])
		require.NoError(t, err)
		assert.Equal(t, out, got)
	})
}

func TestComputeGPUEulerSchedule(t *testing.T) {
	ctx, eng, _ := newEagerTestCtx(t)

	t.Run("matches the CPU reference schedule", func(t *testing.T) {
		sched, err := ComputeGPUEulerSchedule(ctx, eng, ctx.Driver, 1000, 0.00085, 0.012, 20)
		require.NoError(t, err)
		require.NotNil(t, sched)
		defer sched.Free(ctx.Driver)

		hostSched, err := sched.DownloadHostSchedule(ctx.Driver)
		require.NoError(t, err)
		assert.Len(t, hostSched.Timesteps, 20)
		assert.Len(t, hostSched.Sigmas, 21)
		assert.Len(t, hostSched.DtCoeffs, 20)
		assert.Len(t, hostSched.SqrtOneMinusAlpha, 20)
		assert.Len(t, hostSched.SqrtAlpha, 20)

		refSched := ComputeEulerSigmas(1000, 0.00085, 0.012, 20)
		for i := 0; i < 20; i++ {
			assert.Equal(t, refSched.Timesteps[i], hostSched.Timesteps[i])
			assert.InDelta(t, refSched.Sigmas[i], hostSched.Sigmas[i], 1e-4)
			assert.InDelta(t, refSched.DtCoeffs[i], hostSched.DtCoeffs[i], 1e-4)
		}
		assert.False(t, sched.IsOffsetSubslice)
	})

	t.Run("non-positive params default to 1000/20", func(t *testing.T) {
		sched, err := ComputeGPUEulerSchedule(ctx, eng, ctx.Driver, 0, 0.00085, 0.012, 0)
		require.NoError(t, err)
		defer sched.Free(ctx.Driver)
		assert.Equal(t, 1000, sched.NumTrainTimesteps)
		assert.Equal(t, 20, sched.NumInferenceSteps)
	})

	for stage := 1; stage <= 5; stage++ {
		t.Run(fmt.Sprintf("allocation %d fails", stage), func(t *testing.T) {
			calls, frees := 0, 0
			drv := mocks.NewMockGPUDriver(t)
			drv.EXPECT().Alloc(mock.Anything).RunAndReturn(func(size int64) (backend.DevicePtr, error) {
				calls++
				if calls == stage {
					return nil, errors.New("alloc failed")
				}
				return ctx.Driver.Alloc(size)
			})
			drv.EXPECT().Free(mock.Anything).RunAndReturn(func(p backend.DevicePtr) error {
				frees++
				return ctx.Driver.Free(p)
			}).Maybe()
			sched, err := ComputeGPUEulerSchedule(ctx, eng, drv, 1000, 0.00085, 0.012, 20)
			assert.ErrorContains(t, err, "alloc failed")
			assert.Nil(t, sched)
			assert.Equal(t, stage, calls, "stops at the failing allocation")
			assert.Equal(t, stage-1, frees, "frees every earlier allocation")
		})
	}

	t.Run("engine compute failure frees every allocated buffer", func(t *testing.T) {
		frees := 0
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Alloc(mock.Anything).RunAndReturn(ctx.Driver.Alloc).Times(5)
		drv.EXPECT().Free(mock.Anything).RunAndReturn(func(p backend.DevicePtr) error {
			frees++
			return ctx.Driver.Free(p)
		}).Times(5)
		failEng := mocks.NewMockMathEngine(t)
		failEng.EXPECT().ComputeEulerSchedule(mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, 1000, 20, float32(0.00085), float32(0.012)).
			Return(errors.New("compute failed")).Once()
		sched, err := ComputeGPUEulerSchedule(ctx, failEng, drv, 1000, 0.00085, 0.012, 20)
		assert.ErrorContains(t, err, "compute failed")
		assert.Nil(t, sched)
		assert.Equal(t, 5, frees)
	})
}

func TestGPUEulerSchedule_DownloadHostSchedule(t *testing.T) {
	ctx, eng, _ := newEagerTestCtx(t)
	sched, err := ComputeGPUEulerSchedule(ctx, eng, ctx.Driver, 1000, 0.00085, 0.012, 20)
	require.NoError(t, err)

	t.Run("downloads every field", func(t *testing.T) {
		got, err := sched.DownloadHostSchedule(ctx.Driver)
		require.NoError(t, err)
		assert.Len(t, got.Timesteps, 20)
		assert.Len(t, got.Sigmas, 21)
	})

	for stage := 1; stage <= 5; stage++ {
		t.Run(fmt.Sprintf("read %d fails", stage), func(t *testing.T) {
			calls := 0
			drv := mocks.NewMockGPUDriver(t)
			drv.EXPECT().MemcpyD2H(mock.Anything, mock.Anything).RunAndReturn(func(dst []byte, src backend.DevicePtr) error {
				calls++
				if calls == stage {
					return errors.New("memcpy failed")
				}
				return ctx.Driver.MemcpyD2H(dst, src)
			})
			_, err := sched.DownloadHostSchedule(drv)
			assert.ErrorContains(t, err, "memcpy failed")
			assert.Equal(t, stage, calls, "stops at the failing read")
		})
	}
}

func TestComputeEulerSigmas(t *testing.T) {
	t.Run("gives one timestep per step and one sigma more", func(t *testing.T) {
		got := ComputeEulerSigmas(1000, 0.00085, 0.012, 20)
		assert.Len(t, got.Timesteps, 20)
		assert.Len(t, got.Sigmas, 21)
	})
}

func TestNewNoiseScheduler(t *testing.T) {
	t.Run("stores the configuration and precomputes a 20-step schedule", func(t *testing.T) {
		s := NewNoiseScheduler(SCHEDULER_EULER_ANCESTRAL, 1000, 0.00085, 0.012)
		require.NotNil(t, s)
		assert.Equal(t, SCHEDULER_EULER_ANCESTRAL, s.Type)
		assert.Equal(t, 1000, s.NumTrainTimesteps)
		assert.Equal(t, float32(0.00085), s.BetaStart)
		assert.Equal(t, float32(0.012), s.BetaEnd)
		assert.Len(t, s.GetTimestepsFloat(), 20)
		assert.Greater(t, s.InitNoiseSigma(), float32(1.0))
	})
}

func TestNewDDIMScheduler(t *testing.T) {
	t.Run("sets type and train steps", func(t *testing.T) {
		s := NewDDIMScheduler(1000, 0.00085, 0.012)
		require.NotNil(t, s)
		assert.Equal(t, SCHEDULER_DDIM, s.Type)
		assert.Equal(t, 1000, s.NumTrainTimesteps)
	})

	t.Run("noise schedulers step and scale on the CPU engine", func(t *testing.T) {
		ctx, me, alloc := newEagerTestCtx(t)
		buf := alloc()

		ddim := NewDDIMScheduler(1000, 0.00085, 0.012)
		euler := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
		dpm := NewDPMSolverMultistepScheduler(1000, 0.00085, 0.012)
		require.NotNil(t, dpm)

		euler.SetTimesteps(20)
		sigmas := ComputeEulerSigmas(1000, 0.00085, 0.012, 20)
		assert.Greater(t, len(sigmas.Sigmas), 0)
		assert.Greater(t, euler.InitNoiseSigma(), float32(0))
		assert.Equal(t, 20, len(euler.GetTimestepsFloat()))

		assert.NoError(t, euler.StepGPU(me, ctx, buf, buf, buf, 1024, 0, 1, 0.0))
		assert.NoError(t, euler.StepAncestralGPU(me, ctx, buf, buf, buf, buf, 1024, 0))
		_, err := euler.ScaleModelInputDev(me, ctx, buf, buf, 1024, 0)
		assert.NoError(t, err)
		assert.NoError(t, ddim.StepGPU(me, ctx, buf, buf, buf, 1024, 0, 1, 0.0))
	})
}

func TestNewEulerDiscreteScheduler(t *testing.T) {
	t.Run("keeps the type and the beta schedule it was built with", func(t *testing.T) {
		s := NewEulerDiscreteScheduler(500, 0.001, 0.02)
		require.NotNil(t, s)
		assert.Equal(t, SCHEDULER_EULER, s.Type)
		assert.Equal(t, 500, s.NumTrainTimesteps)
		assert.Equal(t, float32(0.02), s.BetaEnd)
	})
}

func TestNewDPMSolverMultistepScheduler(t *testing.T) {
	t.Run("keeps the type and the beta schedule it was built with", func(t *testing.T) {
		s := NewDPMSolverMultistepScheduler(1000, 0.00085, 0.012)
		require.NotNil(t, s)
		assert.Equal(t, SCHEDULER_DPM_SOLVER, s.Type)
		assert.Equal(t, float32(0.00085), s.BetaStart)
	})
}

func TestNoiseScheduler_SetTimesteps(t *testing.T) {
	t.Run("sets descending timesteps and n+1 sigmas", func(t *testing.T) {
		s := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
		ts := s.SetTimesteps(10)
		require.Len(t, ts, 10)
		assert.Equal(t, ts, s.Timesteps)
		assert.Len(t, s.Sigmas, 11)
		for i := 1; i < len(ts); i++ {
			assert.Less(t, ts[i], ts[i-1], "timesteps must descend")
		}
	})
	t.Run("recomputing replaces the previous schedule", func(t *testing.T) {
		s := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
		s.SetTimesteps(10)
		s.SetTimesteps(5)
		assert.Len(t, s.Timesteps, 5)
		assert.Len(t, s.GetTimestepsFloat(), 5)
	})
}

func TestNoiseScheduler_GetTimestepsFloat(t *testing.T) {
	t.Run("empty scheduler yields an empty slice", func(t *testing.T) {
		assert.Empty(t, (&NoiseScheduler{}).GetTimestepsFloat())
	})
	t.Run("mirrors the integer timesteps", func(t *testing.T) {
		s := NewEulerDiscreteScheduler(1000, 0.00085, 0.012)
		ts := s.SetTimesteps(8)
		got := s.GetTimestepsFloat()
		require.Len(t, got, len(ts))
		for i := range ts {
			assert.Equal(t, float64(ts[i]), got[i])
		}
	})
}

func TestGPUEulerSchedule_Free(t *testing.T) {
	_, _, alloc := newEagerTestCtx(t)

	full := func() *GPUEulerSchedule {
		return &GPUEulerSchedule{Timesteps: alloc(), Sigmas: alloc(), DtCoeffs: alloc(), SqrtOneMinusAlpha: alloc(), SqrtAlpha: alloc()}
	}

	t.Run("nil driver is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { full().Free(nil) })
	})
	t.Run("offset subslices are never freed", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		s := full()
		s.IsOffsetSubslice = true
		s.Free(drv)
	})
	t.Run("frees all five buffers", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Free(mock.Anything).Return(nil).Times(5)
		full().Free(drv)
	})
	t.Run("skips nil buffers and ignores free errors", func(t *testing.T) {
		drv := mocks.NewMockGPUDriver(t)
		drv.EXPECT().Free(mock.Anything).Return(errors.New("boom")).Times(2)
		s := &GPUEulerSchedule{Timesteps: alloc(), SqrtAlpha: alloc()}
		s.Free(drv)
	})
}
