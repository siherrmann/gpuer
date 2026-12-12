//go:build metal || darwin

package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

func stftFloat64Oracle(in []float32, batch, signalLen, fftSize, hopSize, windowSize int) []float32 {
	numFrames := (signalLen-windowSize)/hopSize + 1
	fftBins := fftSize/2 + 1
	if numFrames <= 0 || fftBins <= 0 || batch <= 0 {
		return nil
	}

	out := make([]float32, batch*numFrames*fftBins*2)
	for b := 0; b < batch; b++ {
		for frame := 0; frame < numFrames; frame++ {
			startSample := frame * hopSize
			for bin := 0; bin < fftBins; bin++ {
				var realPart, imagPart float64
				for n := 0; n < windowSize; n++ {
					sampleIdx := startSample + n
					var x float64
					if sampleIdx < signalLen {
						x = float64(in[b*signalLen+sampleIdx])
					}
					w := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(windowSize)))
					angle := -2.0 * math.Pi * float64(bin*n) / float64(fftSize)
					realPart += x * w * math.Cos(angle)
					imagPart += x * w * math.Sin(angle)
				}
				outIdx := ((b*numFrames+frame)*fftBins + bin) * 2
				out[outIdx] = float32(realPart)
				out[outIdx+1] = float32(imagPart)
			}
		}
	}
	return out
}

func TestMathEngine_STFT(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 8), devZeros(t, d, 24)
		assert.NotPanics(t, func() { _ = eng.STFT(ctx, dIn, dOut, 1, 8, 4, 2, 4) })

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
			name                                           string
			batch, signalLen, fftSize, hopSize, windowSize int
		}{
			{"batch1_16signal_8fft_4hop_8win", 1, 16, 8, 4, 8},
			{"batch2_32signal_16fft_8hop_16win", 2, 32, 16, 8, 16},
			{"batch1_20signal_8fft_4hop_8win_partialLastFrame", 1, 20, 8, 4, 8},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.batch*c.signalLen)
				for i := range hIn {
					hIn[i] = float32((i%9)-4) * 0.31
				}

				numFrames := (c.signalLen-c.windowSize)/c.hopSize + 1
				fftBins := c.fftSize/2 + 1
				outN := c.batch * numFrames * fftBins * 2

				dIn, _ := d.Alloc(int64(len(hIn) * 4))
				dOut, _ := d.Alloc(int64(outN * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.STFT(ctx, dIn, dOut, c.batch, c.signalLen, c.fftSize, c.hopSize, c.windowSize); err != nil {
					require.Failf(t, "failed", "STFT: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, outN)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := stftFloat64Oracle(hIn, c.batch, c.signalLen, c.fftSize, c.hopSize, c.windowSize)
				if err := testAssertDrift(hOracle, hOut, 1e-3); err != nil {
					require.Failf(t, "failed", "STFT diverges from float64 oracle: %v", err)
				}
			})
		}

		t.Run("degenerateShapes_returnNilWithoutDispatch", func(t *testing.T) {
			dIn, _ := d.Alloc(4)
			dOut, _ := d.Alloc(4)
			defer d.Free(dIn)
			defer d.Free(dOut)

			if err := mathEng.STFT(ctx, dIn, dOut, 1, 4, 8, 4, 8); err != nil {
				require.Failf(t, "failed", "STFT with signalLen < windowSize should return nil, got: %v", err)
			}
		})

	})
}

func TestMathEngine_STFTWithWindow(t *testing.T) {
	t.Run("an explicit Hann window matches the built-in STFT oracle", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const batch, signalLen, fftSize, hopSize, windowSize = 2, 40, 16, 6, 12
		in := ramp(batch*signalLen, 0.07)
		win := make([]float32, windowSize)
		for n := range win {
			win[n] = float32(0.5 * (1 - math.Cos(2*math.Pi*float64(n)/windowSize)))
		}
		numFrames := (signalLen-windowSize)/hopSize + 1
		outN := batch * numFrames * (fftSize/2 + 1) * 2
		dOut := devZeros(t, d, outN)
		require.NoError(t, eng.STFTWithWindow(ctx, devF32(t, d, in), devF32(t, d, win), dOut, batch, signalLen, fftSize, hopSize, windowSize))
		require.NoError(t, d.SynchronizeDevice())
		assertClose(t, stftFloat64Oracle(in, batch, signalLen, fftSize, hopSize, windowSize), readF32(t, d, dOut, outN), 1e-3)
	})

	t.Run("a signal shorter than the window dispatches nothing", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		dOut := devF32(t, d, []float32{-7})
		require.NoError(t, eng.STFTWithWindow(ctx, devZeros(t, d, 4), devZeros(t, d, 8), dOut, 1, 4, 8, 4, 8))
		require.NoError(t, d.SynchronizeDevice())
		assert.Equal(t, []float32{-7}, readF32(t, d, dOut, 1))
	})
}
