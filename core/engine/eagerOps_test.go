package engine

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
)

func TestEagerMatMul(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	a, b, out := alloc(), alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerMatMul(ctx, nil, a, b, out, 2, 3, 4, false, false))
	})
	t.Run("nil dB is a no-op and never reaches the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		assert.NoError(t, EagerMatMul(ctx, eng, a, nil, out, 2, 3, 4, false, false))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().MatMulCustom(mock.Anything, isPtr(a), isPtr(b), isPtr(out), 2, 3, 4, true, false).Return(nil).Once()
		assert.NoError(t, EagerMatMul(ctx, eng, a, b, out, 2, 3, 4, true, false))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 2, 3, 4, false, true).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerMatMul(ctx, eng, a, b, out, 2, 3, 4, false, true), assert.AnError)
	})
}

func TestEagerLayerNorm(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	w, bias, in, out := alloc(), alloc(), alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerLayerNorm(ctx, nil, w, bias, in, out, 4, 16, 1e-5))
	})
	t.Run("nil weight is a no-op and never reaches the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		assert.NoError(t, EagerLayerNorm(ctx, eng, nil, bias, in, out, 4, 16, 1e-5))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().LayerNorm(mock.Anything, isPtr(in), isPtr(w), isPtr(bias), isPtr(out), 4, 16, float32(1e-5)).Return(nil).Once()
		assert.NoError(t, EagerLayerNorm(ctx, eng, w, bias, in, out, 4, 16, 1e-5))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().LayerNorm(mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, 4, 16, float32(1e-5)).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerLayerNorm(ctx, eng, w, bias, in, out, 4, 16, 1e-5), assert.AnError)
	})
}

func TestZeroDeviceRange(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	buf := alloc()

	t.Run("host-memset fallback when the driver has no ZeroBuffer", func(t *testing.T) {
		assert.NoError(t, ZeroDeviceRange(ctx, buf, 64))
	})
	t.Run("uses the driver's ZeroBuffer when available", func(t *testing.T) {
		zeroed := false
		zd := zeroingDriver{ctx.Driver, func() { zeroed = true }}
		assert.NoError(t, ZeroDeviceRange(backend.DriverContext{Driver: zd}, buf, 64))
		assert.True(t, zeroed)
	})
}

// zeroingDriver adds the optional ZeroBuffer capability ZeroDeviceRange
// probes for via a type assertion -- the mock driver itself has none.
type zeroingDriver struct {
	backend.GPUDriver
	onZero func()
}

func (z zeroingDriver) ZeroBuffer(ptr backend.DevicePtr, n int64) error {
	z.onZero()
	return z.GPUDriver.MemcpyH2D(ptr, make([]byte, n))
}

func TestEagerCrossAttentionWithScores(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	q, k, v, out := alloc(), alloc(), alloc(), alloc()
	scratch := func(n int64) (backend.DevicePtr, error) { return ctx.Driver.Alloc(n) }
	free := func(p backend.DevicePtr) { _ = ctx.Driver.Free(p) }

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerCrossAttentionWithScores(ctx, nil, scratch, free, q, k, v, out, 1, 4, 3, 2, 8, 0.125))
	})
	t.Run("dispatches scores, softmax and value matmul once per head", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 4, 3, 8, false, false).Return(nil).Times(2)
		eng.EXPECT().Softmax(mock.Anything, mock.Anything, mock.Anything, 4, 3, float32(0.125)).Return(nil).Times(2)
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 4, 8, 3, false, false).Return(nil).Times(2)
		assert.NoError(t, EagerCrossAttentionWithScores(ctx, eng, scratch, free, q, k, v, out, 1, 4, 3, 2, 8, 0.125))
	})
	t.Run("frees every scratch buffer it allocated", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, mock.Anything, false, false).Return(nil).Times(4)
		eng.EXPECT().Softmax(mock.Anything, mock.Anything, mock.Anything, 4, 3, float32(0.5)).Return(nil).Times(2)
		allocs, frees := 0, 0
		cs := func(n int64) (backend.DevicePtr, error) { allocs++; return ctx.Driver.Alloc(n) }
		cf := func(p backend.DevicePtr) { frees++; _ = ctx.Driver.Free(p) }
		require.NoError(t, EagerCrossAttentionWithScores(ctx, eng, cs, cf, q, k, v, out, 1, 4, 3, 2, 8, 0.5))
		assert.Equal(t, 2, allocs)
		assert.Equal(t, allocs, frees)
	})
	t.Run("propagates a scratch allocation error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		bad := func(int64) (backend.DevicePtr, error) { return nil, assert.AnError }
		assert.ErrorIs(t, EagerCrossAttentionWithScores(ctx, eng, bad, free, q, k, v, out, 1, 4, 3, 2, 8, 0.125), assert.AnError)
	})
	t.Run("propagates the engine error and frees the scratch buffer", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 4, 3, 8, false, false).Return(assert.AnError).Once()
		frees := 0
		cf := func(p backend.DevicePtr) { frees++; _ = ctx.Driver.Free(p) }
		assert.ErrorIs(t, EagerCrossAttentionWithScores(ctx, eng, scratch, cf, q, k, v, out, 1, 4, 3, 2, 8, 0.125), assert.AnError)
		assert.Equal(t, 1, frees)
	})
	t.Run("propagates a softmax error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 4, 3, 8, false, false).Return(nil).Once()
		eng.EXPECT().Softmax(mock.Anything, mock.Anything, mock.Anything, 4, 3, float32(0.125)).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerCrossAttentionWithScores(ctx, eng, scratch, free, q, k, v, out, 1, 4, 3, 2, 8, 0.125), assert.AnError)
	})
	t.Run("propagates the value matmul error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 4, 3, 8, false, false).Return(nil).Once()
		eng.EXPECT().Softmax(mock.Anything, mock.Anything, mock.Anything, 4, 3, float32(0.125)).Return(nil).Once()
		eng.EXPECT().MatMulCustom(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 4, 8, 3, false, false).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerCrossAttentionWithScores(ctx, eng, scratch, free, q, k, v, out, 1, 4, 3, 2, 8, 0.125), assert.AnError)
	})
	t.Run("K layout contract matches a natural-layout reference", func(t *testing.T) {
		ctx, eng, _ := newEagerTestCtx(t)

		const seqLenQ, seqLenKV, headDim = 2, 3, 3
		const scale = float32(1.0)

		qData := []float32{
			1, 0, 0,
			0, 1, 0,
		}
		kData := []float32{
			1, 4, 7,
			2, 5, 8,
			3, 6, 9,
		}
		vData := []float32{
			1, 0, 0,
			0, 1, 0,
			0, 0, 1,
		}
		kNatural := [][]float32{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}
		qRows := [][]float32{{1, 0, 0}, {0, 1, 0}}

		q, errQ := backend.AllocSlice(ctx.Driver, qData)
		require.NoError(t, errQ)
		k, errK := backend.AllocSlice(ctx.Driver, kData)
		require.NoError(t, errK)
		v, errV := backend.AllocSlice(ctx.Driver, vData)
		require.NoError(t, errV)
		out, errOut := ctx.Driver.Alloc(int64(seqLenQ*headDim) * 4)
		require.NoError(t, errOut)
		defer ctx.Driver.Free(q)
		defer ctx.Driver.Free(k)
		defer ctx.Driver.Free(v)
		defer ctx.Driver.Free(out)

		scratch := func(n int64) (backend.DevicePtr, error) { return ctx.Driver.Alloc(n) }
		free := func(p backend.DevicePtr) { _ = ctx.Driver.Free(p) }

		require.NoError(t, EagerCrossAttentionWithScores(ctx, eng, scratch, free, q, k, v, out, 1, seqLenQ, seqLenKV, 1, headDim, scale))

		got := make([]float32, seqLenQ*headDim)
		require.NoError(t, backend.ReadSlice(ctx.Driver, out, got))

		want := make([]float32, 0, seqLenQ*headDim)
		for _, qRow := range qRows {
			scores := make([]float64, seqLenKV)
			maxScore := math.Inf(-1)
			for j, kRow := range kNatural {
				var dot float64
				for p := 0; p < headDim; p++ {
					dot += float64(qRow[p]) * float64(kRow[p])
				}
				scores[j] = dot * float64(scale)
				if scores[j] > maxScore {
					maxScore = scores[j]
				}
			}
			var sumExp float64
			exps := make([]float64, seqLenKV)
			for j, s := range scores {
				exps[j] = math.Exp(s - maxScore)
				sumExp += exps[j]
			}
			for j := range exps {
				want = append(want, float32(exps[j]/sumExp))
			}
		}

		require.Len(t, got, len(want))
		for i := range want {
			assert.InDelta(t, want[i], got[i], 1e-5, "index %d", i)
		}
	})
}

func TestEagerElementwiseAdd(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	a, b, c := alloc(), alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerElementwiseAdd(ctx, nil, a, b, c, 64))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().ElementwiseAdd(mock.Anything, isPtr(a), isPtr(b), isPtr(c), 64).Return(nil).Once()
		assert.NoError(t, EagerElementwiseAdd(ctx, eng, a, b, c, 64))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().ElementwiseAdd(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 64).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerElementwiseAdd(ctx, eng, a, b, c, 64), assert.AnError)
	})
	t.Run("computes the sum on the CPU engine", func(t *testing.T) {
		ctx, eng, _ := newEagerTestCtx(t)
		da := allocVec(t, ctx, []float32{1, 2, 3, 4})
		db := allocVec(t, ctx, []float32{5, 6, 7, 8})
		dc := allocVec(t, ctx, make([]float32, 4))
		require.NoError(t, EagerElementwiseAdd(ctx, eng, da, db, dc, 4))
		assert.Equal(t, []float32{6, 8, 10, 12}, readVec(t, ctx, dc, 4))
	})
}

func TestEagerResidualAdd(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	accum, residual := alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerResidualAdd(ctx, nil, accum, residual, 64))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().ResidualAdd(mock.Anything, isPtr(accum), isPtr(residual), 64).Return(nil).Once()
		assert.NoError(t, EagerResidualAdd(ctx, eng, accum, residual, 64))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().ResidualAdd(mock.Anything, mock.Anything, mock.Anything, 64).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerResidualAdd(ctx, eng, accum, residual, 64), assert.AnError)
	})
	t.Run("accumulates the residual in place on the CPU engine", func(t *testing.T) {
		ctx, eng, _ := newEagerTestCtx(t)
		dacc := allocVec(t, ctx, []float32{1, 2, 3, 4})
		dres := allocVec(t, ctx, []float32{10, 20, 30, 40})
		require.NoError(t, EagerResidualAdd(ctx, eng, dacc, dres, 4))
		assert.Equal(t, []float32{11, 22, 33, 44}, readVec(t, ctx, dacc, 4))
		assert.Equal(t, []float32{10, 20, 30, 40}, readVec(t, ctx, dres, 4))
	})
}

func TestEagerTransposePermute(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	in, out := alloc(), alloc()
	shape, perm := []int{2, 3, 4}, []int{2, 0, 1}

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerTransposePermute(ctx, nil, in, out, shape, perm))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().TransposePermute(mock.Anything, isPtr(in), isPtr(out), shape, perm).Return(nil).Once()
		assert.NoError(t, EagerTransposePermute(ctx, eng, in, out, shape, perm))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().TransposePermute(mock.Anything, mock.Anything, mock.Anything, shape, perm).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerTransposePermute(ctx, eng, in, out, shape, perm), assert.AnError)
	})
}

func TestEagerEmbeddingLookup(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	table, out := alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerEmbeddingLookup(ctx, nil, table, out, 3, 16, backend.QUANT_Q_8_0, 1.5))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().EmbeddingLookup(mock.Anything, isPtr(table), isPtr(out), 3, 16, backend.QUANT_Q_8_0, float32(1.5)).Return(nil).Once()
		assert.NoError(t, EagerEmbeddingLookup(ctx, eng, table, out, 3, 16, backend.QUANT_Q_8_0, 1.5))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().EmbeddingLookup(mock.Anything, mock.Anything, mock.Anything, 3, 16, backend.QUANT_Q_8_0, float32(1.5)).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerEmbeddingLookup(ctx, eng, table, out, 3, 16, backend.QUANT_Q_8_0, 1.5), assert.AnError)
	})
}

func TestEagerGELUTanh(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	in, out := alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerGELUTanh(ctx, nil, in, out, 64))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().GELUTanh(mock.Anything, isPtr(in), isPtr(out), 64).Return(nil).Once()
		assert.NoError(t, EagerGELUTanh(ctx, eng, in, out, 64))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().GELUTanh(mock.Anything, mock.Anything, mock.Anything, 64).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerGELUTanh(ctx, eng, in, out, 64), assert.AnError)
	})
}

func TestEagerElementwiseMul(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	a, b, c := alloc(), alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerElementwiseMul(ctx, nil, a, b, c, 8))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().ElementwiseMul(mock.Anything, isPtr(a), isPtr(b), isPtr(c), 8).Return(nil).Once()
		assert.NoError(t, EagerElementwiseMul(ctx, eng, a, b, c, 8))
	})
	t.Run("computes the product on the CPU engine", func(t *testing.T) {
		ctx, eng, _ := newEagerTestCtx(t)
		da, err := backend.AllocSlice(ctx.Driver, []float32{1, 2, 3, 4})
		require.NoError(t, err)
		db, err := backend.AllocSlice(ctx.Driver, []float32{5, 6, 7, 8})
		require.NoError(t, err)
		dc, err := backend.AllocSlice(ctx.Driver, make([]float32, 4))
		require.NoError(t, err)
		require.NoError(t, EagerElementwiseMul(ctx, eng, da, db, dc, 4))
		got := make([]float32, 4)
		require.NoError(t, backend.ReadSlice(ctx.Driver, dc, got))
		assert.Equal(t, []float32{5, 12, 21, 32}, got)
	})
}

func TestEagerRoPEInterleavedBatched(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	q, k := alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerRoPEInterleavedBatched(ctx, nil, q, k, 3, 8, 2, 64, 7, 10000))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().RoPEInterleavedBatched(mock.Anything, isPtr(q), isPtr(k), 3, 8, 2, 64, 7, float32(10000)).Return(nil).Once()
		assert.NoError(t, EagerRoPEInterleavedBatched(ctx, eng, q, k, 3, 8, 2, 64, 7, 10000))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().RoPEInterleavedBatched(mock.Anything, mock.Anything, mock.Anything, 3, 8, 2, 64, 7, float32(10000)).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerRoPEInterleavedBatched(ctx, eng, q, k, 3, 8, 2, 64, 7, 10000), assert.AnError)
	})
}

func TestEagerQuantizedMatMul(t *testing.T) {
	ctx, _, alloc := newEagerTestCtx(t)
	a, b, c := alloc(), alloc(), alloc()

	t.Run("nil engine is a no-op", func(t *testing.T) {
		assert.NoError(t, EagerQuantizedMatMul(ctx, nil, a, b, c, 2, 3, 4, false, false, backend.QUANT_Q_8_0))
	})
	t.Run("a nil weight is a no-op", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		assert.NoError(t, EagerQuantizedMatMul(ctx, eng, a, nil, c, 2, 3, 4, false, false, backend.QUANT_Q_8_0))
	})
	t.Run("forwards to the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().QuantizedMatMul(mock.Anything, isPtr(a), isPtr(b), isPtr(c), 2, 3, 4, false, true, backend.QUANT_Q_8_0).Return(nil).Once()
		assert.NoError(t, EagerQuantizedMatMul(ctx, eng, a, b, c, 2, 3, 4, false, true, backend.QUANT_Q_8_0))
	})
	t.Run("propagates the engine error", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		eng.EXPECT().QuantizedMatMul(mock.Anything, mock.Anything, mock.Anything, mock.Anything, 2, 3, 4, false, false, backend.QUANT_Q_8_0).Return(assert.AnError).Once()
		assert.ErrorIs(t, EagerQuantizedMatMul(ctx, eng, a, b, c, 2, 3, 4, false, false, backend.QUANT_Q_8_0), assert.AnError)
	})
}
