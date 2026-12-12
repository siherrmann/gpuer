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

func softCapFloat64Oracle(in []float32, capVal float32) []float32 {
	out := make([]float32, len(in))
	for i, x := range in {
		out[i] = float32(float64(capVal) * math.Tanh(float64(x)/float64(capVal)))
	}
	return out
}

func swiGLUFloat64Oracle(gate, up []float32) []float32 {
	out := make([]float32, len(gate))
	for i := range gate {
		g := float64(gate[i])
		silu := g / (1.0 + math.Exp(-g))
		out[i] = float32(silu * float64(up[i]))
	}
	return out
}

func geGLUTanhVal(x float64) float64 {
	if x > 10.0 {
		return x
	}
	if x < -10.0 {
		return 0.0
	}
	y := 0.7978845608 * (x + 0.044715*x*x*x)
	if y > 10.0 {
		y = 10.0
	} else if y < -10.0 {
		y = -10.0
	}
	return 0.5 * x * (1.0 + math.Tanh(y))
}

func geGLUFloat64Oracle(gate, up []float32) []float32 {
	out := make([]float32, len(gate))
	for i := range gate {
		out[i] = float32(geGLUTanhVal(float64(gate[i])) * float64(up[i]))
	}
	return out
}

func geluErfFloat64Oracle(in []float32) []float32 {
	out := make([]float32, len(in))
	for i, x := range in {
		xf := float64(x)
		out[i] = float32(0.5 * xf * (1.0 + math.Erf(xf*0.70710678118)))
	}
	return out
}

func geluTanhFloat64Oracle(in []float32) []float32 {
	out := make([]float32, len(in))
	for i, x := range in {
		out[i] = float32(geGLUTanhVal(float64(x)))
	}
	return out
}

func quickGELUFloat64Oracle(in []float32) []float32 {
	out := make([]float32, len(in))
	for i, x := range in {
		xf := float64(x)
		out[i] = float32(xf / (1.0 + math.Exp(-1.702*xf)))
	}
	return out
}

func reluFloat64Oracle(in []float32) []float32 {
	out := make([]float32, len(in))
	for i, x := range in {
		if x < 0 {
			out[i] = 0
		} else {
			out[i] = x
		}
	}
	return out
}

func siluFloat64Oracle(in []float32) []float32 {
	out := make([]float32, len(in))
	for i, x := range in {
		xf := float64(x)
		out[i] = float32(xf / (1.0 + math.Exp(-xf)))
	}
	return out
}

func sigmoidFloat64Oracle(in []float32) []float32 {
	out := make([]float32, len(in))
	for i, x := range in {
		out[i] = float32(1.0 / (1.0 + math.Exp(-float64(x))))
	}
	return out
}

func TestMathEngine_SoftCap(t *testing.T) {
	t.Run("SmokeLargeCap", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const dim = 64
		in := make([]float32, dim)
		for i := range in {
			in[i] = float32(i) - 32.0
		}
		dIn, dOut := devF32(t, d, in), devZeros(t, d, dim)
		require.NoError(t, eng.SoftCap(ctx, dIn, dOut, 30.0, dim))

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
			name   string
			n      int
			capVal float32
		}{
			{"n=1_cap30", 1, 30.0},
			{"n=17_cap50_notMultipleOf4", 17, 50.0},
			{"n=256_cap20", 256, 20.0},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.n)
				for i := range hIn {
					hIn[i] = float32(i-c.n/2) * 1.7
				}

				dIn, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.SoftCap(ctx, dIn, dOut, c.capVal, c.n); err != nil {
					require.Failf(t, "failed", "SoftCap: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := softCapFloat64Oracle(hIn, c.capVal)
				if err := testAssertDrift(hOracle, hOut, 1e-4); err != nil {
					require.Failf(t, "failed", "SoftCap diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_SwiGLU(t *testing.T) {
	t.Run("VerifyHelper", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifySwiGLU(d, eng))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=11_notMultipleOf4", 11},
			{"n=512", 512},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hGate := make([]float32, c.n)
				hUp := make([]float32, c.n)
				for i := range hGate {
					hGate[i] = float32((i%23)-11) * 0.13
					hUp[i] = float32((i%17)-8) * 0.09
				}

				dGate, _ := d.Alloc(int64(c.n * 4))
				dUp, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dGate)
				defer d.Free(dUp)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dGate, testFloat32ToBytes(hGate))
				_ = d.MemcpyH2D(dUp, testFloat32ToBytes(hUp))

				if err := mathEng.SwiGLU(ctx, dGate, dUp, dOut, c.n); err != nil {
					require.Failf(t, "failed", "SwiGLU: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := swiGLUFloat64Oracle(hGate, hUp)
				if err := testAssertDrift(hOracle, hOut, 1e-4); err != nil {
					require.Failf(t, "failed", "SwiGLU diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_GeGLU(t *testing.T) {
	t.Run("SmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NoError(t, eng.GeGLU(ctx, dIn, dIn, dOut, 4))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=9_notMultipleOf4", 9},
			{"n=256_withSaturatedTails", 256},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hGate := make([]float32, c.n)
				hUp := make([]float32, c.n)
				for i := range hGate {
					hGate[i] = float32(i-c.n/2) * 0.2
					hUp[i] = float32((i%13)-6) * 0.11
				}

				dGate, _ := d.Alloc(int64(c.n * 4))
				dUp, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dGate)
				defer d.Free(dUp)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dGate, testFloat32ToBytes(hGate))
				_ = d.MemcpyH2D(dUp, testFloat32ToBytes(hUp))

				if err := mathEng.GeGLU(ctx, dGate, dUp, dOut, c.n); err != nil {
					require.Failf(t, "failed", "GeGLU: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := geGLUFloat64Oracle(hGate, hUp)
				if err := testAssertDrift(hOracle, hOut, 1e-3); err != nil {
					require.Failf(t, "failed", "GeGLU diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_GELU(t *testing.T) {
	t.Run("VerifyHelper", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyGELU(d, eng, false))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=13_notMultipleOf4", 13},
			{"n=300", 300},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.n)
				for i := range hIn {
					hIn[i] = float32(i-c.n/2) * 0.05
				}

				dIn, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.GELU(ctx, dIn, dOut, c.n); err != nil {
					require.Failf(t, "failed", "GELU: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := geluErfFloat64Oracle(hIn)
				if err := testAssertDrift(hOracle, hOut, 5e-4); err != nil {
					require.Failf(t, "failed", "GELU diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_GELUTanh(t *testing.T) {
	t.Run("SmokeZeroInput", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const dim = 64
		dIn, dOut := devZeros(t, d, dim), devZeros(t, d, dim)
		require.NoError(t, eng.GELUTanh(ctx, dIn, dOut, dim))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=15_notMultipleOf4", 15},
			{"n=200_withSaturatedTails", 200},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.n)
				for i := range hIn {
					hIn[i] = float32(i-c.n/2) * 0.15
				}

				dIn, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.GELUTanh(ctx, dIn, dOut, c.n); err != nil {
					require.Failf(t, "failed", "GELUTanh: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := geluTanhFloat64Oracle(hIn)
				if err := testAssertDrift(hOracle, hOut, 1e-4); err != nil {
					require.Failf(t, "failed", "GELUTanh diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_QuickGELU(t *testing.T) {
	t.Run("VerifyHelper", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyGELU(d, eng, true))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=7_notMultipleOf4", 7},
			{"n=400", 400},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.n)
				for i := range hIn {
					hIn[i] = float32(i-c.n/2) * 0.04
				}

				dIn, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.QuickGELU(ctx, dIn, dOut, c.n); err != nil {
					require.Failf(t, "failed", "QuickGELU: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := quickGELUFloat64Oracle(hIn)
				if err := testAssertDrift(hOracle, hOut, 1e-4); err != nil {
					require.Failf(t, "failed", "QuickGELU diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_ReLU(t *testing.T) {
	t.Run("SmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NoError(t, eng.ReLU(ctx, dIn, dOut, 4))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=6_notMultipleOf4", 6},
			{"n=128", 128},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.n)
				for i := range hIn {
					hIn[i] = float32(i-c.n/2) * 0.37
				}

				dIn, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.ReLU(ctx, dIn, dOut, c.n); err != nil {
					require.Failf(t, "failed", "ReLU: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := reluFloat64Oracle(hIn)
				if err := testAssertDrift(hOracle, hOut, 1e-6); err != nil {
					require.Failf(t, "failed", "ReLU diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_SiLU(t *testing.T) {
	t.Run("SmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NoError(t, eng.SiLU(ctx, dIn, dOut, 4))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=19", 19},
			{"n=333", 333},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.n)
				for i := range hIn {
					hIn[i] = float32(i-c.n/2) * 0.06
				}

				dIn, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.SiLU(ctx, dIn, dOut, c.n); err != nil {
					require.Failf(t, "failed", "SiLU: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := siluFloat64Oracle(hIn)
				if err := testAssertDrift(hOracle, hOut, 1e-4); err != nil {
					require.Failf(t, "failed", "SiLU diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_Sigmoid(t *testing.T) {
	t.Run("SmallBuffers", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NoError(t, eng.Sigmoid(ctx, dIn, dOut, 4))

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
			name string
			n    int
		}{
			{"n=1", 1},
			{"n=5_belowStrideHazard", 5},
			{"n=64", 64},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				hIn := make([]float32, c.n)
				for i := range hIn {
					hIn[i] = float32(i-c.n/2) * 0.21
				}

				dIn, _ := d.Alloc(int64(c.n * 4))
				dOut, _ := d.Alloc(int64(c.n * 4))
				defer d.Free(dIn)
				defer d.Free(dOut)
				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

				if err := mathEng.Sigmoid(ctx, dIn, dOut, c.n); err != nil {
					require.Failf(t, "failed", "Sigmoid: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, c.n)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

				hOracle := sigmoidFloat64Oracle(hIn)
				if err := testAssertDrift(hOracle, hOut, 1e-4); err != nil {
					require.Failf(t, "failed", "Sigmoid diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_ELU(t *testing.T) {
	t.Run("MatchesFormula", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		in := []float32{-2, -0.5, 0, 0.5, 3, -7}
		const alpha = float32(1.5)
		want := make([]float32, len(in))
		for i, x := range in {
			if x > 0 {
				want[i] = x
			} else {
				want[i] = alpha * float32(math.Exp(float64(x))-1)
			}
		}
		dIn, dOut := devF32(t, d, in), devZeros(t, d, len(in))
		require.NoError(t, eng.ELU(ctx, dIn, dOut, len(in), alpha))
		assertClose(t, want, readF32(t, d, dOut, len(in)), 1e-5)

	})
}
