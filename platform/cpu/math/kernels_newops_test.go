package math

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMathEngine_ELU(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("positive inputs pass through", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.ELU(ctx, devF([]float32{0.5, 3}), devF(out), 2, 1))
		assert.Equal(t, []float32{0.5, 3}, out)
	})
	t.Run("negative inputs follow alpha times expm1", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.ELU(ctx, devF([]float32{-1, -0.5, 0}), devF(out), 3, 2))
		assert.InDelta(t, 2*(math.Exp(-1)-1), float64(out[0]), 1e-5)
		assert.InDelta(t, 2*(math.Exp(-0.5)-1), float64(out[1]), 1e-5)
		assert.InDelta(t, 0.0, float64(out[2]), 1e-6)
	})
	t.Run("very negative inputs saturate at minus alpha", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.ELU(ctx, devF([]float32{-50}), devF(out), 1, 1.5))
		assert.InDelta(t, -1.5, float64(out[0]), 1e-6)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.ErrorContains(t, e.ELU(ctx, devF(make([]float32, 1)), devF(make([]float32, 4)), 4, 1), "ELU")
	})

}

func TestMathEngine_RowScale(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("scales each row by its factor", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, e.RowScale(ctx, devF([]float32{1, 2, 3, 4, 5, 6}), devF([]float32{2, -1}), devF(out), 2, 3))
		assert.Equal(t, []float32{2, 4, 6, -4, -5, -6}, out)
	})
	t.Run("in place", func(t *testing.T) {
		buf := []float32{1, 2, 3, 4}
		require.NoError(t, e.RowScale(ctx, devF(buf), devF([]float32{10, 0}), devF(buf), 2, 2))
		assert.Equal(t, []float32{10, 20, 0, 0}, buf)
	})
	t.Run("short input errors", func(t *testing.T) {
		assert.ErrorContains(t, e.RowScale(ctx, devF(make([]float32, 2)), devF(make([]float32, 2)), devF(make([]float32, 4)), 2, 2), "RowScale")
	})
	t.Run("short scale errors", func(t *testing.T) {
		err := e.RowScale(ctx, devF(make([]float32, 4)), devF(make([]float32, 1)), devF(make([]float32, 4)), 2, 2)
		assert.ErrorContains(t, err, "scale")
	})

}

func TestMathEngine_VarianceNorm(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("divides by the unbiased standard deviation without centering", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.VarianceNorm(ctx, devF([]float32{1, 3}), nil, devF(out), 1, 2, 0))
		inv := 1 / math.Sqrt(2)
		assert.InDelta(t, inv, float64(out[0]), 1e-6)
		assert.InDelta(t, 3*inv, float64(out[1]), 1e-6)
	})
	t.Run("alpha scales each column", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.VarianceNorm(ctx, devF([]float32{1, 3}), devF([]float32{2, 0.5}), devF(out), 1, 2, 0))
		inv := 1 / math.Sqrt(2)
		assert.InDelta(t, 2*inv, float64(out[0]), 1e-6)
		assert.InDelta(t, 1.5*inv, float64(out[1]), 1e-6)
	})
	t.Run("eps is added to the variance", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.VarianceNorm(ctx, devF([]float32{1, 1}), nil, devF(out), 1, 2, 1))
		assert.InDelta(t, 1.0, float64(out[0]), 1e-6)
	})
	t.Run("rows are independent", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.VarianceNorm(ctx, devF([]float32{1, 3, 10, 30}), nil, devF(out), 2, 2, 0))
		assert.InDelta(t, float64(out[0]), float64(out[2]), 1e-6, "scale invariant")
		assert.InDelta(t, float64(out[1]), float64(out[3]), 1e-5)
	})
	t.Run("hidden dimension below two errors", func(t *testing.T) {
		err := e.VarianceNorm(ctx, devF(make([]float32, 2)), nil, devF(make([]float32, 2)), 2, 1, 0)
		assert.ErrorContains(t, err, "at least 2")
	})
	t.Run("short buffers error", func(t *testing.T) {
		assert.Error(t, e.VarianceNorm(ctx, devF(make([]float32, 1)), nil, devF(make([]float32, 4)), 2, 2, 0))
		assert.ErrorContains(t, e.VarianceNorm(ctx, devF(make([]float32, 4)), devF(make([]float32, 1)), devF(make([]float32, 4)), 2, 2, 0), "alpha")
	})

}

func TestMathEngine_RoPEInterleaved(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("position zero is the identity", func(t *testing.T) {
		q := []float32{1, 2, 3, 4}
		require.NoError(t, e.RoPEInterleaved(ctx, devF(q), nil, 1, 1, 4, 0, 10000))
		assert.Equal(t, []float32{1, 2, 3, 4}, q)
	})
	t.Run("rotates adjacent pairs by the position angle", func(t *testing.T) {
		q := []float32{1, 0}
		require.NoError(t, e.RoPEInterleaved(ctx, devF(q), nil, 1, 1, 2, 1, 10000))
		assert.InDelta(t, math.Cos(1), float64(q[0]), 1e-6)
		assert.InDelta(t, math.Sin(1), float64(q[1]), 1e-6)
	})
	t.Run("second pair uses a lower frequency", func(t *testing.T) {
		q := []float32{0, 0, 1, 0}
		require.NoError(t, e.RoPEInterleaved(ctx, devF(q), nil, 1, 1, 4, 1, 10000))
		freq := 1 / math.Pow(10000, 2.0/4.0)
		assert.InDelta(t, math.Cos(freq), float64(q[2]), 1e-6)
		assert.InDelta(t, math.Sin(freq), float64(q[3]), 1e-6)
	})
	t.Run("k heads are rotated too", func(t *testing.T) {
		q := []float32{1, 0}
		k := []float32{0, 1}
		require.NoError(t, e.RoPEInterleaved(ctx, devF(q), devF(k), 1, 1, 2, 1, 10000))
		assert.InDelta(t, -math.Sin(1), float64(k[0]), 1e-6)
		assert.InDelta(t, math.Cos(1), float64(k[1]), 1e-6)
	})
	t.Run("query and key head counts are independent", func(t *testing.T) {
		q := []float32{1, 0, 1, 0}
		k := []float32{1, 0}
		require.NoError(t, e.RoPEInterleaved(ctx, devF(q), devF(k), 2, 1, 2, 1, 10000))
		assert.Equal(t, q[:2], q[2:])
		assert.Equal(t, q[:2], k)
	})

}

func TestMathEngine_RoPEInterleavedBatched(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("each row advances the position", func(t *testing.T) {
		q := []float32{1, 0, 1, 0, 1, 0}
		require.NoError(t, e.RoPEInterleavedBatched(ctx, devF(q), nil, 3, 1, 1, 2, 0, 10000))
		for r := 0; r < 3; r++ {
			assert.InDelta(t, math.Cos(float64(r)), float64(q[2*r]), 1e-6, "row %d", r)
			assert.InDelta(t, math.Sin(float64(r)), float64(q[2*r+1]), 1e-6, "row %d", r)
		}
	})
	t.Run("start position offsets all rows", func(t *testing.T) {
		q := []float32{1, 0}
		require.NoError(t, e.RoPEInterleavedBatched(ctx, devF(q), nil, 1, 1, 1, 2, 5, 10000))
		assert.InDelta(t, math.Cos(5), float64(q[0]), 1e-5)
		assert.InDelta(t, math.Sin(5), float64(q[1]), 1e-5)
	})
	t.Run("batched rows match repeated single calls", func(t *testing.T) {
		r := rand.New(rand.NewSource(120))
		q := randFloats(r, 4*2*8, 1)
		k := randFloats(r, 4*1*8, 1)
		qb, kb := clone(q), clone(k)
		require.NoError(t, e.RoPEInterleavedBatched(ctx, devF(qb), devF(kb), 4, 2, 1, 8, 10, 10000))
		for row := 0; row < 4; row++ {
			qs, ks := clone(q[row*16:(row+1)*16]), clone(k[row*8:(row+1)*8])
			require.NoError(t, e.RoPEInterleaved(ctx, devF(qs), devF(ks), 2, 1, 8, 10+row, 10000))
			assertClose(t, "q", qb[row*16:(row+1)*16], qs, 1e-6, 1e-6)
			assertClose(t, "k", kb[row*8:(row+1)*8], ks, 1e-6, 1e-6)
		}
	})

}

func TestDevOrNil(t *testing.T) {
	t.Run("nil interface yields nil", func(t *testing.T) {
		assert.Nil(t, devOrNil(nil))
	})
	t.Run("non-cpu pointer yields nil", func(t *testing.T) {
		assert.Nil(t, devOrNil(mocks.NewMockDevicePtr(t)))
	})
	t.Run("cpu pointer yields a float view", func(t *testing.T) {
		assert.Equal(t, []float32{1, 2}, devOrNil(devF([]float32{1, 2})))
	})

}

func TestRopeInterleavedRows(t *testing.T) {
	t.Run("zero rows leave the data untouched", func(t *testing.T) {
		q := []float32{1, 2}
		require.NoError(t, ropeInterleavedRows(q, nil, 1, 1, 2, 3, 0, 10000))
		assert.Equal(t, []float32{1, 2}, q)
	})
	t.Run("rotation preserves the pair norm", func(t *testing.T) {
		q := []float32{3, 4, 5, 12}
		require.NoError(t, ropeInterleavedRows(q, nil, 1, 1, 4, 7, 1, 10000))
		assert.InDelta(t, 25.0, float64(q[0]*q[0]+q[1]*q[1]), 1e-4)
		assert.InDelta(t, 169.0, float64(q[2]*q[2]+q[3]*q[3]), 1e-3)
	})
	t.Run("nil k only rotates q", func(t *testing.T) {
		q := []float32{1, 0}
		require.NoError(t, ropeInterleavedRows(q, nil, 1, 1, 2, 1, 1, 10000))
		assert.NotEqual(t, float32(1), q[0])
	})
	t.Run("larger theta rotates slower in later pairs", func(t *testing.T) {
		a := []float32{0, 0, 1, 0}
		b := []float32{0, 0, 1, 0}
		require.NoError(t, ropeInterleavedRows(a, nil, 1, 1, 4, 1, 1, 100))
		require.NoError(t, ropeInterleavedRows(b, nil, 1, 1, 4, 1, 1, 1000000))
		assert.Less(t, a[2], b[2])
	})

}

func TestMathEngine_Gemma4VisionRoPE(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("x position rotates the first half and y the second", func(t *testing.T) {
		// headDim 4: half 2, quarter 1 -> pairs (0,1) use x, (2,3) use y
		q := []float32{1, 0, 1, 0}
		require.NoError(t, e.Gemma4VisionRoPE(ctx, devF(q), nil, devI([]int32{1}), devI([]int32{2}), 1, 1, 4, 10000))
		assert.InDelta(t, math.Cos(1), float64(q[0]), 1e-6)
		assert.InDelta(t, math.Sin(1), float64(q[1]), 1e-6)
		assert.InDelta(t, math.Cos(2), float64(q[2]), 1e-6)
		assert.InDelta(t, math.Sin(2), float64(q[3]), 1e-6)
	})
	t.Run("zero positions are the identity", func(t *testing.T) {
		q := []float32{1, 2, 3, 4}
		require.NoError(t, e.Gemma4VisionRoPE(ctx, devF(q), nil, devI([]int32{0}), devI([]int32{0}), 1, 1, 4, 10000))
		assert.Equal(t, []float32{1, 2, 3, 4}, q)
	})
	t.Run("k is rotated identically", func(t *testing.T) {
		q := []float32{1, 0, 1, 0}
		k := []float32{1, 0, 1, 0}
		require.NoError(t, e.Gemma4VisionRoPE(ctx, devF(q), devF(k), devI([]int32{3}), devI([]int32{4}), 1, 1, 4, 10000))
		assert.Equal(t, q, k)
	})
	t.Run("each token and head uses its own position", func(t *testing.T) {
		q := []float32{1, 0, 1, 0, 1, 0, 1, 0}
		require.NoError(t, e.Gemma4VisionRoPE(ctx, devF(q), nil, devI([]int32{0, 1}), devI([]int32{0, 0}), 2, 1, 4, 10000))
		assert.Equal(t, []float32{1, 0, 1, 0}, q[:4])
		assert.InDelta(t, math.Cos(1), float64(q[4]), 1e-6)
	})
	t.Run("wider heads use the frequency ladder", func(t *testing.T) {
		// headDim 8: half 4, quarter 2 -> pair (1,3) is m=1 with freq pos/theta^(2/4)
		q := []float32{0, 1, 0, 0, 0, 0, 0, 0}
		require.NoError(t, e.Gemma4VisionRoPE(ctx, devF(q), nil, devI([]int32{1}), devI([]int32{0}), 1, 1, 8, 10000))
		freq := 1 / math.Pow(10000, 2.0/4.0)
		assert.InDelta(t, math.Cos(freq), float64(q[1]), 1e-6)
		assert.InDelta(t, math.Sin(freq), float64(q[3]), 1e-6)
	})

}

func TestMathEngine_DepthwiseConv2D(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	in3 := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	t.Run("ones kernel sums each window", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.DepthwiseConv2D(ctx, devF(in3), devF([]float32{1, 1, 1, 1}), nil, devF(out), 1, 3, 3, 2, 2, 1, 1, 0, 0, 2, 2))
		assert.Equal(t, []float32{12, 16, 24, 28}, out)
	})
	t.Run("channels use their own kernel and bias", func(t *testing.T) {
		in := append(clone(in3), in3...)
		w := []float32{1, 0, 0, 0, 0, 0, 0, 1}
		out := make([]float32, 8)
		require.NoError(t, e.DepthwiseConv2D(ctx, devF(in), devF(w), devF([]float32{0, 100}), devF(out), 2, 3, 3, 2, 2, 1, 1, 0, 0, 2, 2))
		assert.Equal(t, []float32{1, 2, 4, 5}, out[:4])
		assert.Equal(t, []float32{105, 106, 108, 109}, out[4:])
	})
	t.Run("padding treats the border as zeros", func(t *testing.T) {
		out := make([]float32, 4)
		w := []float32{1, 1, 1, 1, 1, 1, 1, 1, 1}
		require.NoError(t, e.DepthwiseConv2D(ctx, devF([]float32{1, 2, 3, 4}), devF(w), nil, devF(out), 1, 2, 2, 3, 3, 1, 1, 1, 1, 2, 2))
		assert.Equal(t, []float32{10, 10, 10, 10}, out)
	})
	t.Run("stride two subsamples", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.DepthwiseConv2D(ctx, devF(in3), devF([]float32{1, 0, 0, 0}), nil, devF(out), 1, 3, 3, 2, 2, 2, 2, 0, 0, 1, 1))
		assert.Equal(t, []float32{1}, out)
	})

}

func TestMathEngine_Conv1D(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	in := []float32{1, 2, 3, 4, 5}
	t.Run("valid convolution with a ones kernel", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Conv1D(ctx, devF(in), devF([]float32{1, 1, 1}), nil, devF(out), 1, 1, 5, 3, 1, 1, 1, 3))
		assert.Equal(t, []float32{6, 9, 12}, out)
	})
	t.Run("bias is added per output channel", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Conv1D(ctx, devF(in), devF([]float32{1, 1, 1}), devF([]float32{10}), devF(out), 1, 1, 5, 3, 1, 1, 1, 3))
		assert.Equal(t, []float32{16, 19, 22}, out)
	})
	t.Run("dilation skips input samples", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Conv1D(ctx, devF(in), devF([]float32{1, 10}), nil, devF(out), 1, 1, 5, 2, 1, 2, 1, 3))
		assert.Equal(t, []float32{1 + 30, 2 + 40, 3 + 50}, out)
	})
	t.Run("stride skips output positions", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.Conv1D(ctx, devF(in), devF([]float32{1, 1, 1}), nil, devF(out), 1, 1, 5, 3, 2, 1, 1, 2))
		assert.Equal(t, []float32{6, 12}, out)
	})
	t.Run("taps beyond the input are zero padded", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.Conv1D(ctx, devF([]float32{1, 2}), devF([]float32{1, 1, 1}), nil, devF(out), 1, 1, 2, 3, 1, 1, 1, 2))
		assert.Equal(t, []float32{3, 2}, out)
	})
	t.Run("groups convolve channel slices independently", func(t *testing.T) {
		x := []float32{1, 1, 1, 10, 10, 10}
		w := []float32{1, 2}
		out := make([]float32, 6)
		require.NoError(t, e.Conv1D(ctx, devF(x), devF(w), nil, devF(out), 2, 2, 3, 1, 1, 1, 2, 3))
		assert.Equal(t, []float32{1, 1, 1, 20, 20, 20}, out)
	})
	t.Run("non-positive groups behave as one", func(t *testing.T) {
		a, b := make([]float32, 3), make([]float32, 3)
		require.NoError(t, e.Conv1D(ctx, devF(in), devF([]float32{1, 1, 1}), nil, devF(a), 1, 1, 5, 3, 1, 1, 0, 3))
		require.NoError(t, e.Conv1D(ctx, devF(in), devF([]float32{1, 1, 1}), nil, devF(b), 1, 1, 5, 3, 1, 1, 1, 3))
		assert.Equal(t, b, a)
	})

}

func TestMathEngine_ConvTranspose1D(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("stride two overlaps the kernel taps", func(t *testing.T) {
		out := make([]float32, 5)
		require.NoError(t, e.ConvTranspose1D(ctx, devF([]float32{1, 2}), devF([]float32{1, 1, 1}), nil, devF(out), 1, 1, 2, 3, 2, 1, 5))
		assert.Equal(t, []float32{1, 1, 3, 2, 2}, out)
	})
	t.Run("existing output is overwritten when there is no bias", func(t *testing.T) {
		out := []float32{9, 9, 9, 9, 9}
		require.NoError(t, e.ConvTranspose1D(ctx, devF([]float32{1, 2}), devF([]float32{1, 1, 1}), nil, devF(out), 1, 1, 2, 3, 2, 1, 5))
		assert.Equal(t, []float32{1, 1, 3, 2, 2}, out)
	})
	t.Run("bias initialises each output channel", func(t *testing.T) {
		out := make([]float32, 5)
		require.NoError(t, e.ConvTranspose1D(ctx, devF([]float32{0, 0}), devF([]float32{1, 1, 1}), devF([]float32{7}), devF(out), 1, 1, 2, 3, 2, 1, 5))
		assert.Equal(t, []float32{7, 7, 7, 7, 7}, out)
	})
	t.Run("output shorter than the full length truncates", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.ConvTranspose1D(ctx, devF([]float32{1, 2}), devF([]float32{1, 1, 1}), nil, devF(out), 1, 1, 2, 3, 2, 1, 3))
		assert.Equal(t, []float32{1, 1, 3}, out)
	})
	t.Run("groups map input channels to their own output channels", func(t *testing.T) {
		in := []float32{1, 2} // 2 channels, inT=1
		w := []float32{1, 10} // per input channel: outPerGroup(1)*kernel(1)
		out := make([]float32, 2)
		require.NoError(t, e.ConvTranspose1D(ctx, devF(in), devF(w), nil, devF(out), 2, 2, 1, 1, 1, 2, 1))
		assert.Equal(t, []float32{1, 20}, out)
	})
	t.Run("non-positive groups behave as one", func(t *testing.T) {
		a, b := make([]float32, 5), make([]float32, 5)
		require.NoError(t, e.ConvTranspose1D(ctx, devF([]float32{1, 2}), devF([]float32{1, 1, 1}), nil, devF(a), 1, 1, 2, 3, 2, 0, 5))
		require.NoError(t, e.ConvTranspose1D(ctx, devF([]float32{1, 2}), devF([]float32{1, 1, 1}), nil, devF(b), 1, 1, 2, 3, 2, 1, 5))
		assert.Equal(t, b, a)
	})

}

func TestMathEngine_CachedSelfAttention(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	kc := []float32{0, 0, 0, 0}
	vc := []float32{2, 2, 4, 4}
	t.Run("equal scores average the values", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CachedSelfAttention(ctx, devF([]float32{1, 1}), devF(kc), devF(vc), devF(out), 1, 2, 2, 2, 0, 1))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 3.0, float64(out[1]), 1e-5)
	})
	t.Run("window start excludes older positions", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CachedSelfAttention(ctx, devF([]float32{1, 1}), devF(kc), devF(vc), devF(out), 1, 2, 2, 2, 1, 1))
		assert.InDelta(t, 4.0, float64(out[0]), 1e-5)
	})
	t.Run("negative window start is clamped to zero", func(t *testing.T) {
		a, b := make([]float32, 2), make([]float32, 2)
		require.NoError(t, e.CachedSelfAttention(ctx, devF([]float32{1, 1}), devF(kc), devF(vc), devF(a), 1, 2, 2, 2, -5, 1))
		require.NoError(t, e.CachedSelfAttention(ctx, devF([]float32{1, 1}), devF(kc), devF(vc), devF(b), 1, 2, 2, 2, 0, 1))
		assert.Equal(t, b, a)
	})
	t.Run("window start past the valid length produces zeros", func(t *testing.T) {
		// regression: validLen-windowStart < 0 used to panic in makeslice (several heads, several workers)
		k := make([]float32, 3*2*2)
		v := make([]float32, 3*2*2)
		for i := range v {
			v[i] = float32(i + 1)
		}
		out := []float32{7, 7, 7, 7, 7, 7}
		require.NoError(t, e.CachedSelfAttention(ctx, devF(make([]float32, 6)), devF(k), devF(v), devF(out), 3, 2, 2, 2, 5, 1))
		assert.Equal(t, make([]float32, 6), out)
	})
	t.Run("a large score focuses on the matching key", func(t *testing.T) {
		out := make([]float32, 2)
		k := []float32{10, 10, 0, 0}
		require.NoError(t, e.CachedSelfAttention(ctx, devF([]float32{1, 1}), devF(k), devF(vc), devF(out), 1, 2, 2, 2, 0, 1))
		assert.InDelta(t, 2.0, float64(out[0]), 1e-3)
	})
	t.Run("empty window produces zeros", func(t *testing.T) {
		out := []float32{7, 7}
		require.NoError(t, e.CachedSelfAttention(ctx, devF([]float32{1, 1}), devF(kc), devF(vc), devF(out), 1, 2, 2, 2, 2, 1))
		assert.Equal(t, []float32{0, 0}, out)
	})
	t.Run("heads attend their own cache slice", func(t *testing.T) {
		// 2 heads, headDim 1, 2 positions; layout (pos*nHeads+h)*headDim
		k2 := []float32{0, 0, 0, 0}
		v2 := []float32{1, 10, 3, 30}
		out := make([]float32, 2)
		require.NoError(t, e.CachedSelfAttention(ctx, devF([]float32{1, 1}), devF(k2), devF(v2), devF(out), 2, 1, 2, 2, 0, 1))
		assert.InDelta(t, 2.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 20.0, float64(out[1]), 1e-5)
	})

}

func TestMathEngine_CachedSelfAttentionBatched(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	kc := []float32{0, 0, 0, 0}
	vc := []float32{2, 2, 4, 4}
	q := []float32{1, 1, 1, 1}
	t.Run("causal rows see only positions up to their own", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.CachedSelfAttentionBatched(ctx, devF(q), devF(kc), devF(vc), devF(out), 1, 2, 2, 0, 2, 0, 1))
		assert.InDelta(t, 2.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 3.0, float64(out[2]), 1e-5)
	})
	t.Run("context limits the attention window", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.CachedSelfAttentionBatched(ctx, devF(q), devF(kc), devF(vc), devF(out), 1, 2, 2, 0, 2, 1, 1))
		assert.InDelta(t, 2.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 4.0, float64(out[2]), 1e-5)
	})
	t.Run("query start shifts the absolute position", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CachedSelfAttentionBatched(ctx, devF([]float32{1, 1}), devF(kc), devF(vc), devF(out), 1, 2, 2, 1, 1, 0, 1))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
	})
	t.Run("agrees with the single query kernel on the last position", func(t *testing.T) {
		r := rand.New(rand.NewSource(121))
		const heads, hd, n = 2, 4, 5
		k, v := randFloats(r, n*heads*hd, 1), randFloats(r, n*heads*hd, 1)
		qq := randFloats(r, heads*hd, 1)
		a, b := make([]float32, heads*hd), make([]float32, heads*hd)
		require.NoError(t, e.CachedSelfAttentionBatched(ctx, devF(qq), devF(k), devF(v), devF(a), heads, hd, n, n-1, 1, 0, 0.5))
		require.NoError(t, e.CachedSelfAttention(ctx, devF(qq), devF(k), devF(v), devF(b), heads, hd, n, n, 0, 0.5))
		assertClose(t, "attention", a, b, 1e-5, 1e-6)
	})

}
