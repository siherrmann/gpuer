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

func TestMathEngine_ResidualAdd(t *testing.T) {
	t.Run("VerifyHelper", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyResidualAdd(d, eng))

	})
}

func TestMathEngine_TransposePermute(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NotPanics(t, func() { _ = eng.TransposePermute(ctx, dIn, dOut, []int{2, 2}, []int{1, 0}) })

	})
	t.Run("4D", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}

		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "failed to create metal math engine: %v", err)
		}
		defer mathEng.Close()

		shapeIn := []int{1, 4, 2, 3}
		perm := []int{0, 2, 1, 3}
		shapeOut := []int{1, 2, 4, 3}

		totalSize := 1 * 4 * 2 * 3
		hIn := make([]float32, totalSize)
		for i := 0; i < totalSize; i++ {
			hIn[i] = float32(i)
		}

		hRef := make([]float32, totalSize)
		for o1 := 0; o1 < shapeOut[1]; o1++ {
			for o2 := 0; o2 < shapeOut[2]; o2++ {
				for o3 := 0; o3 < shapeOut[3]; o3++ {
					inIdx := o2*(shapeIn[2]*shapeIn[3]) + o1*shapeIn[3] + o3
					outIdx := o1*(shapeOut[2]*shapeOut[3]) + o2*shapeOut[3] + o3
					hRef[outIdx] = hIn[inIdx]
				}
			}
		}

		dIn, errAllocIn := d.Alloc(int64(totalSize * 4))
		if errAllocIn != nil {
			require.Failf(t, "failed", "alloc dIn failed: %v", errAllocIn)
		}
		defer d.Free(dIn)

		dOut, errAllocOut := d.Alloc(int64(totalSize * 4))
		if errAllocOut != nil {
			require.Failf(t, "failed", "alloc dOut failed: %v", errAllocOut)
		}
		defer d.Free(dOut)

		_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

		stream, errStream := d.CreateStream()
		if errStream != nil {
			require.Failf(t, "failed", "create stream failed: %v", errStream)
		}
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		if err := mathEng.TransposePermute(ctx, dIn, dOut, shapeIn, perm); err != nil {
			require.Failf(t, "failed", "TransposePermute failed: %v", err)
		}
		_ = d.SynchronizeDevice()

		hOut := make([]float32, totalSize)
		_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

		for i := 0; i < totalSize; i++ {
			if hOut[i] != hRef[i] {
				require.Failf(t, "failed", "TestTransposePermute4D failed at index %d: expected %f, got %f\nExpected array: %v\nGot array: %v", i, hRef[i], hOut[i], hRef, hOut)
			}
		}
		t.Logf("✅ TestTransposePermute4D passed with zero tolerance!")

	})
}

func TestMathEngine_ElementwiseMul(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 300
		a, b := ramp(n, 0.5), ramp(n, 0.25)
		want := make([]float32, n)
		for i := range want {
			want[i] = a[i] * b[i]
		}
		dA, dB, dC := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, n)
		require.NoError(t, eng.ElementwiseMul(ctx, dA, dB, dC, n))
		assertClose(t, want, readF32(t, d, dC, n), 1e-5)

	})
	t.Run("SameBufferTwice", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		in := []float32{1, -2, 3, -4}
		dIn, dOut := devF32(t, d, in), devZeros(t, d, 4)
		require.NoError(t, eng.ElementwiseMul(ctx, dIn, dIn, dOut, 4))
		assertClose(t, []float32{1, 4, 9, 16}, readF32(t, d, dOut, 4), 1e-5)

	})
}

func TestMathEngine_ElementwiseAdd(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 300
		a, b := ramp(n, 0.5), ramp(n, 0.25)
		want := make([]float32, n)
		for i := range want {
			want[i] = a[i] + b[i]
		}
		dA, dB, dC := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, n)
		require.NoError(t, eng.ElementwiseAdd(ctx, dA, dB, dC, n))
		assertClose(t, want, readF32(t, d, dC, n), 1e-5)

	})
	t.Run("SameBufferTwice", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		in := []float32{1, -2, 3, -4}
		dIn, dOut := devF32(t, d, in), devZeros(t, d, 4)
		require.NoError(t, eng.ElementwiseAdd(ctx, dIn, dIn, dOut, 4))
		assertClose(t, []float32{2, -4, 6, -8}, readF32(t, d, dOut, 4), 1e-5)

	})
}

func TestMathEngine_Scale(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		checkUnary(t, func(e *MathEngine, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
			return e.Scale(ctx, in, out, n, 2.5)
		}, []float32{1, -2, 0, 4, 0.5}, []float32{2.5, -5, 0, 10, 1.25}, 1e-5)

	})
}

func TestMathEngine_BiasAdd(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const rows, cols = 3, 4
		in := ramp(rows*cols, 0.5)
		bias := []float32{10, 20, 30, 40}
		want := make([]float32, rows*cols)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				want[r*cols+c] = in[r*cols+c] + bias[c]
			}
		}
		dIn, dBias, dOut := devF32(t, d, in), devF32(t, d, bias), devZeros(t, d, rows*cols)
		require.NoError(t, eng.BiasAdd(ctx, dIn, dBias, dOut, rows, cols))
		assertClose(t, want, readF32(t, d, dOut, rows*cols), 1e-5)

	})
}

func TestMathEngine_Concat(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		a := []float32{1, 2, 3, 4}
		b := []float32{10, 20, 30, 40, 50, 60}
		dA, dB, dOut := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, 10)
		require.NoError(t, eng.Concat(ctx, dA, dB, dOut, 2, 2, 3))
		assertClose(t, []float32{1, 2, 10, 20, 30, 3, 4, 40, 50, 60}, readF32(t, d, dOut, 10), 0)

	})
}

func TestMathEngine_TensorConcat(t *testing.T) {
	t.Run("TwoInputs", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		a := []float32{1, 2, 3, 4}
		b := []float32{10, 20, 30, 40, 50, 60}
		dA, dB, dOut := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, 10)
		require.NoError(t, eng.TensorConcat(ctx, []backend.DevicePtr{dA, dB}, dOut, 1, [][]int{{2, 2}, {2, 3}}))
		assertClose(t, []float32{1, 2, 10, 20, 30, 3, 4, 40, 50, 60}, readF32(t, d, dOut, 10), 0)

	})
	t.Run("ThreeInputs", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		a := []float32{1, 2}
		b := []float32{10, 20, 30, 40}
		c := []float32{100, 200}
		dA, dB, dC, dOut := devF32(t, d, a), devF32(t, d, b), devF32(t, d, c), devZeros(t, d, 8)
		require.NoError(t, eng.TensorConcat(ctx, []backend.DevicePtr{dA, dB, dC}, dOut, 1, [][]int{{2, 1}, {2, 2}, {2, 1}}))
		assertClose(t, []float32{1, 10, 20, 100, 2, 30, 40, 200}, readF32(t, d, dOut, 8), 0)

	})
	t.Run("Branches", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		d1, d2, d3 := devZeros(t, d, 16), devZeros(t, d, 16), devZeros(t, d, 16)
		dOut := devZeros(t, d, 64)
		_ = eng.TensorConcat(ctx, nil, dOut, 0, nil)
		_ = eng.TensorConcat(ctx, []backend.DevicePtr{d1}, dOut, 0, [][]int{{16}})
		_ = eng.TensorConcat(ctx, []backend.DevicePtr{d1, d2}, dOut, 0, [][]int{{8, 2}, {8, 2}})
		_ = eng.TensorConcat(ctx, []backend.DevicePtr{d1, d2, d3}, dOut, 0, [][]int{{4, 4}, {4, 4}, {4, 4}})

	})
}

func TestMathEngine_Slice(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		in := []float32{0, 1, 2, 3, 4, 5, 6, 7}
		dIn, dOut := devF32(t, d, in), devZeros(t, d, 4)
		require.NoError(t, eng.Slice(ctx, dIn, dOut, 2, 4, 1, 2))
		assertClose(t, []float32{1, 2, 5, 6}, readF32(t, d, dOut, 4), 0)

	})
}

func TestMathEngine_Sqrt(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		checkUnary(t, (*MathEngine).Sqrt, []float32{0, 1, 4, 9, 16, 2.25}, []float32{0, 1, 2, 3, 4, 1.5}, 1e-5)

	})
}

func TestMathEngine_Exp(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		in := []float32{0, 1, -1, 2.5, -3}
		want := make([]float32, len(in))
		for i, x := range in {
			want[i] = float32(math.Exp(float64(x)))
		}
		checkUnary(t, (*MathEngine).Exp, in, want, 1e-3)

	})
}

func TestMathEngine_LogEpsilon(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		in := []float32{0, 1e-4, 0.5, 1, 10, 1234.5}
		want := make([]float32, len(in))
		for i, x := range in {
			want[i] = float32(math.Log(float64(x) + 1e-3))
		}
		checkUnary(t, func(e *MathEngine, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
			return e.LogEpsilon(ctx, in, out, n, 1e-3)
		}, in, want, 1e-4)

	})
}

func TestMathEngine_Clamp(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		checkUnary(t, func(e *MathEngine, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error {
			return e.Clamp(ctx, in, out, n, -1, 2)
		}, []float32{-5, -1, -0.5, 0, 1.5, 2, 9}, []float32{-1, -1, -0.5, 0, 1.5, 2, 2}, 1e-6)

	})
}

func TestMathEngine_NearestUpsample2D(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		in := []float32{1, 2, 3, 4}
		dIn, dOut := devF32(t, d, in), devZeros(t, d, 16)
		require.NoError(t, eng.NearestUpsample2D(ctx, dIn, dOut, 1, 1, 2, 2, 2))
		want := []float32{
			1, 1, 2, 2,
			1, 1, 2, 2,
			3, 3, 4, 4,
			3, 3, 4, 4,
		}
		assertClose(t, want, readF32(t, d, dOut, 16), 0)

	})
}

func TestMathEngine_ConcatDualEmb(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		emb1 := []float32{1, 2, 3, 4}
		emb2 := []float32{10, 20, 30, 40, 50, 60}
		dE1, dE2, dOut := devF32(t, d, emb1), devF32(t, d, emb2), devZeros(t, d, 10)
		require.NoError(t, eng.ConcatDualEmb(ctx, dE1, dE2, dOut, 2, 2, 3))
		assertClose(t, []float32{1, 2, 10, 20, 30, 3, 4, 40, 50, 60}, readF32(t, d, dOut, 10), 0)

	})
}

func TestMathEngine_BiasAddNCHW(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const batch, channels, spatial = 2, 3, 4
		in := ramp(batch*channels*spatial, 0.5)
		bias := []float32{100, 200, 300}
		want := make([]float32, len(in))
		for i := range in {
			want[i] = in[i] + bias[(i/spatial)%channels]
		}
		dIn, dBias, dOut := devF32(t, d, in), devF32(t, d, bias), devZeros(t, d, len(in))
		require.NoError(t, eng.BiasAddNCHW(ctx, dIn, dBias, dOut, batch, channels, spatial))
		assertClose(t, want, readF32(t, d, dOut, len(in)), 1e-4)

	})
}

func TestMathEngine_AddAndScale(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		a := []float32{1, 2, 3, 4}
		b := []float32{10, 20, 30, 40}
		dA, dB, dOut := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, 4)
		require.NoError(t, eng.AddAndScale(ctx, dA, dB, dOut, 0.5, 4))
		assertClose(t, []float32{5.5, 11, 16.5, 22}, readF32(t, d, dOut, 4), 1e-5)

	})
}

func TestMathEngine_TransposePLE(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const seqLen, numLayers, pleDim = 3, 2, 2
		in := make([]float32, seqLen*numLayers*pleDim)
		for i := range in {
			in[i] = float32(i)
		}
		want := make([]float32, len(in))
		for s := 0; s < seqLen; s++ {
			for l := 0; l < numLayers; l++ {
				for k := 0; k < pleDim; k++ {
					want[(l*seqLen+s)*pleDim+k] = in[(s*numLayers+l)*pleDim+k]
				}
			}
		}
		dIn, dOut := devF32(t, d, in), devZeros(t, d, len(in))
		require.NoError(t, eng.TransposePLE(ctx, dIn, dOut, seqLen, numLayers, pleDim))
		assertClose(t, want, readF32(t, d, dOut, len(in)), 0)

	})
}

func TestMathEngine_RowScale(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		in := []float32{1, 2, 3, 4, 5, 6}
		scale := []float32{10, 0.5}
		dIn, dScale, dOut := devF32(t, d, in), devF32(t, d, scale), devZeros(t, d, 6)
		require.NoError(t, eng.RowScale(ctx, dIn, dScale, dOut, 2, 3))
		assertClose(t, []float32{10, 20, 30, 2, 2.5, 3}, readF32(t, d, dOut, 6), 1e-5)

	})
}
