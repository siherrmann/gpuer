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

// LayerNorm and GroupNorm oracles are hand-written from rmsnorm.metal mg_layernorm_op and nn.metal mg_group_norm.
func layerNormFloat64Oracle(in, gamma, beta []float32, batchSeq, hiddenDim int, eps float32) []float32 {
	out := make([]float32, batchSeq*hiddenDim)
	for row := 0; row < batchSeq; row++ {
		offset := row * hiddenDim
		var sum float64
		for i := 0; i < hiddenDim; i++ {
			sum += float64(in[offset+i])
		}
		mean := sum / float64(hiddenDim)

		var varSum float64
		for i := 0; i < hiddenDim; i++ {
			diff := float64(in[offset+i]) - mean
			varSum += diff * diff
		}
		variance := varSum / float64(hiddenDim)
		invStd := 1.0 / math.Sqrt(math.Max(0, variance)+float64(eps))

		for i := 0; i < hiddenDim; i++ {
			val := (float64(in[offset+i]) - mean) * invStd
			if gamma != nil {
				val *= float64(gamma[i])
			}
			if beta != nil {
				val += float64(beta[i])
			}
			out[offset+i] = float32(val)
		}
	}
	return out
}

func groupNormFloat64Oracle(in, gamma, beta []float32, batch, channels, height, width, numGroups int, eps float32) []float32 {
	spatial := height * width
	channelsPerGroup := channels / numGroups
	if channelsPerGroup < 1 {
		channelsPerGroup = 1
	}
	groupSize := channelsPerGroup * spatial
	out := make([]float32, batch*channels*spatial)

	for b := 0; b < batch; b++ {
		for g := 0; g < numGroups; g++ {
			groupOffset := (b*channels + g*channelsPerGroup) * spatial

			var sum float64
			for i := 0; i < groupSize; i++ {
				sum += float64(in[groupOffset+i])
			}
			mean := sum / float64(groupSize)

			var varSum float64
			for i := 0; i < groupSize; i++ {
				diff := float64(in[groupOffset+i]) - mean
				varSum += diff * diff
			}
			variance := varSum / float64(groupSize)
			invStd := 1.0 / math.Sqrt(math.Max(0, variance)+float64(eps))

			for cInG := 0; cInG < channelsPerGroup; cInG++ {
				c := g*channelsPerGroup + cInG
				gVal := 1.0
				if gamma != nil {
					gVal = float64(gamma[c])
				}
				bVal := 0.0
				if beta != nil {
					bVal = float64(beta[c])
				}
				chanOffset := (b*channels + c) * spatial
				for i := 0; i < spatial; i++ {
					out[chanOffset+i] = float32((float64(in[chanOffset+i])-mean)*invStd*gVal + bVal)
				}
			}
		}
	}
	return out
}

func TestMathEngine_RMSNorm(t *testing.T) {
	t.Run("Standard", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyRMSNorm(d, eng, false))

	})
	t.Run("Gemma", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyRMSNorm(d, eng, true))

	})
	t.Run("Default", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		t.Run("standard", func(t *testing.T) {
			if err := testVerifyRMSNorm(d, mathEng, false); err != nil {
				assert.Failf(t, "failed", "RMSNorm (standard) failed: %v", err)
			}
		})
		t.Run("gemma_normType", func(t *testing.T) {
			if err := testVerifyRMSNorm(d, mathEng, true); err != nil {
				assert.Failf(t, "failed", "RMSNorm (Gemma normType, 1+gamma scale) failed: %v", err)
			}
		})

	})
}

func TestMathEngine_LayerNorm(t *testing.T) {
	t.Run("NilAffineSmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NotPanics(t, func() { _ = eng.LayerNorm(ctx, dIn, nil, nil, dOut, 1, 4, 1e-5) })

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
			name                string
			batchSeq, hidden    int
			withGamma, withBeta bool
		}{
			{"gamma_and_beta_hiddenNot32Multiple", 3, 70, true, true},
			{"gamma_and_beta_hiddenExactly32", 4, 32, true, true},
			{"no_gamma_no_beta_pure_normalize", 2, 48, false, false},
			{"gamma_only", 2, 50, true, false},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				size := c.batchSeq * c.hidden
				eps := float32(1e-5)

				r := rand.New(rand.NewSource(11))
				hIn := make([]float32, size)
				for i := range hIn {
					hIn[i] = r.Float32()*2 - 1
				}
				var hGamma, hBeta []float32
				if c.withGamma {
					hGamma = make([]float32, c.hidden)
					for i := range hGamma {
						hGamma[i] = r.Float32()*2 - 1
					}
				}
				if c.withBeta {
					hBeta = make([]float32, c.hidden)
					for i := range hBeta {
						hBeta[i] = r.Float32()*2 - 1
					}
				}

				dIn, _ := d.Alloc(int64(size * 4))
				dOut, _ := d.Alloc(int64(size * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				var dGamma, dBeta backend.DevicePtr
				if hGamma != nil {
					dGamma, _ = d.Alloc(int64(c.hidden * 4))
					defer d.Free(dGamma)
					_ = d.MemcpyH2D(dGamma, testFloat32ToBytes(hGamma))
				}
				if hBeta != nil {
					dBeta, _ = d.Alloc(int64(c.hidden * 4))
					defer d.Free(dBeta)
					_ = d.MemcpyH2D(dBeta, testFloat32ToBytes(hBeta))
				}

				if err := mathEng.LayerNorm(ctx, dIn, dGamma, dBeta, dOut, c.batchSeq, c.hidden, eps); err != nil {
					require.Failf(t, "failed", "LayerNorm: %v", err)
				}
				_ = d.SynchronizeDevice()

				want := layerNormFloat64Oracle(hIn, hGamma, hBeta, c.batchSeq, c.hidden, eps)
				got := make([]float32, size)
				_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
				if err := testAssertDrift(want, got, 1e-4); err != nil {
					require.Failf(t, "failed", "LayerNorm diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_GroupNorm(t *testing.T) {
	t.Run("SmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut, dAffine := devZeros(t, d, 4), devZeros(t, d, 4), devZeros(t, d, 2)
		assert.NotPanics(t, func() {
			_ = eng.GroupNorm(ctx, dIn, dAffine, dAffine, dOut, 1, 2, 2, 1, 1, 1e-5)
			_ = eng.GroupNorm(ctx, dIn, nil, nil, dOut, 1, 2, 2, 1, 1, 1e-5)
		})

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
			name                                      string
			batch, channels, height, width, numGroups int
			withGamma, withBeta                       bool
		}{
			{"typical_diffusion_shape", 1, 8, 3, 4, 4, true, true},
			{"batch2_multiple_groups", 2, 12, 2, 2, 3, true, true},
			{"no_gamma_no_beta", 1, 8, 4, 4, 2, false, false},
			{"one_channel_per_group", 1, 6, 2, 2, 6, true, false},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				eps := float32(1e-5)
				spatial := c.height * c.width
				size := c.batch * c.channels * spatial

				r := rand.New(rand.NewSource(13))
				hIn := make([]float32, size)
				for i := range hIn {
					hIn[i] = r.Float32()*2 - 1
				}
				var hGamma, hBeta []float32
				if c.withGamma {
					hGamma = make([]float32, c.channels)
					for i := range hGamma {
						hGamma[i] = r.Float32()*2 - 1
					}
				}
				if c.withBeta {
					hBeta = make([]float32, c.channels)
					for i := range hBeta {
						hBeta[i] = r.Float32()*2 - 1
					}
				}

				dIn, _ := d.Alloc(int64(size * 4))
				dOut, _ := d.Alloc(int64(size * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				var dGamma, dBeta backend.DevicePtr
				if hGamma != nil {
					dGamma, _ = d.Alloc(int64(c.channels * 4))
					defer d.Free(dGamma)
					_ = d.MemcpyH2D(dGamma, testFloat32ToBytes(hGamma))
				}
				if hBeta != nil {
					dBeta, _ = d.Alloc(int64(c.channels * 4))
					defer d.Free(dBeta)
					_ = d.MemcpyH2D(dBeta, testFloat32ToBytes(hBeta))
				}

				if err := mathEng.GroupNorm(ctx, dIn, dGamma, dBeta, dOut, c.batch, c.channels, c.height, c.width, c.numGroups, eps); err != nil {
					require.Failf(t, "failed", "GroupNorm: %v", err)
				}
				_ = d.SynchronizeDevice()

				want := groupNormFloat64Oracle(hIn, hGamma, hBeta, c.batch, c.channels, c.height, c.width, c.numGroups, eps)
				got := make([]float32, size)
				_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
				if err := testAssertDrift(want, got, 1e-4); err != nil {
					require.Failf(t, "failed", "GroupNorm diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_BatchNorm1D(t *testing.T) {
	t.Run("VerifyHelper", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyBatchNorm1D(d, eng))

	})
	t.Run("Default", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		if err := testVerifyBatchNorm1D(d, mathEng); err != nil {
			assert.Failf(t, "failed", "BatchNorm1D failed: %v", err)
		}

	})
}

func TestMathEngine_VarianceNorm(t *testing.T) {
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const rows, hidden = 2, 40
		const eps = float32(1e-5)
		in := ramp(rows*hidden, 0.37)
		alpha := make([]float32, hidden)
		for i := range alpha {
			alpha[i] = 0.5 + float32(i%5)*0.25
		}
		want := make([]float32, rows*hidden)
		for r := 0; r < rows; r++ {
			row := in[r*hidden : (r+1)*hidden]
			var mean float64
			for _, x := range row {
				mean += float64(x)
			}
			mean /= hidden
			var varSum float64
			for _, x := range row {
				varSum += (float64(x) - mean) * (float64(x) - mean)
			}
			invStd := 1 / math.Sqrt(float64(eps)+varSum/(hidden-1))
			for i, x := range row {
				want[r*hidden+i] = float32(float64(x) * float64(alpha[i]) * invStd)
			}
		}
		dIn, dAlpha, dOut := devF32(t, d, in), devF32(t, d, alpha), devZeros(t, d, rows*hidden)
		require.NoError(t, eng.VarianceNorm(ctx, dIn, dAlpha, dOut, rows, hidden, eps))
		assertClose(t, want, readF32(t, d, dOut, rows*hidden), 1e-4)

	})
}
