package math

import (
	stdmath "math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestStatePos(t *testing.T) {
	t.Run("reads the token position word", func(t *testing.T) {
		assert.Equal(t, 7, statePos(devI([]int32{7, 1, 2})))
	})
	t.Run("zero position", func(t *testing.T) {
		assert.Equal(t, 0, statePos(devI([]int32{0, 9})))
	})
}

func TestMathEngine_CachedSelfAttentionDev(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	kc, vc, q := []float32{0, 0, 0, 0}, []float32{2, 2, 4, 4}, []float32{1, 1}
	run := func(pos int32, window int) []float32 {
		out := make([]float32, 2)
		require.NoError(t, e.CachedSelfAttentionDev(ctx, devF(q), devF(kc), devF(vc), devF(out), devI([]int32{pos}), 1, 2, 2, window, 1))
		return out
	}
	t.Run("valid length follows the state position", func(t *testing.T) {
		assert.InDelta(t, 2.0, float64(run(0, 0)[0]), 1e-5)
		assert.InDelta(t, 3.0, float64(run(1, 0)[0]), 1e-5)
	})
	t.Run("window keeps the newest positions", func(t *testing.T) {
		assert.InDelta(t, 4.0, float64(run(1, 1)[0]), 1e-5)
	})
	t.Run("window larger than the history keeps everything", func(t *testing.T) {
		assert.InDelta(t, 3.0, float64(run(1, 8)[0]), 1e-5)
	})
	t.Run("a head past the bound is refused", func(t *testing.T) {
		out := make([]float32, 2)
		err := e.CachedSelfAttentionDev(ctx, devF(q), devF(kc), devF(vc), devF(out), devI([]int32{0}),
			1, backend.StateAttnMaxHeadDim+1, 2, 0, 1)
		assert.ErrorContains(t, err, "headDim")
	})
}

func TestMathEngine_CachedSelfAttentionBatchedDev(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	kc, vc := []float32{0, 0, 0, 0}, []float32{2, 2, 4, 4}
	t.Run("query start follows the state position", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.CachedSelfAttentionBatchedDev(ctx, devF([]float32{1, 1, 1, 1}), devF(kc), devF(vc), devF(out), devI([]int32{0}), 1, 2, 2, 2, 0, 1))
		assert.InDelta(t, 2.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 3.0, float64(out[2]), 1e-5)
	})
	t.Run("later start position", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CachedSelfAttentionBatchedDev(ctx, devF([]float32{1, 1}), devF(kc), devF(vc), devF(out), devI([]int32{1}), 1, 2, 2, 1, 0, 1))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
	})
}

func TestMathEngine_RoPEInterleavedDev(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("rotation angle is the state position", func(t *testing.T) {
		for _, pos := range []int32{0, 1, 3} {
			q := []float32{1, 0}
			require.NoError(t, e.RoPEInterleavedDev(ctx, devF(q), nil, devI([]int32{pos}), 1, 1, 2, 10000))
			assert.InDelta(t, stdmath.Cos(float64(pos)), float64(q[0]), 1e-5)
			assert.InDelta(t, stdmath.Sin(float64(pos)), float64(q[1]), 1e-5)
		}
	})
	t.Run("k is rotated as well", func(t *testing.T) {
		q, k := []float32{1, 0}, []float32{0, 1}
		require.NoError(t, e.RoPEInterleavedDev(ctx, devF(q), devF(k), devI([]int32{1}), 1, 1, 2, 10000))
		assert.InDelta(t, -stdmath.Sin(1), float64(k[0]), 1e-5)
		assert.InDelta(t, stdmath.Cos(1), float64(k[1]), 1e-5)
	})
}

func TestMathEngine_RoPEInterleavedBatchedDev(t *testing.T) {
	e := testEngine()
	t.Run("row r rotates by state position plus r", func(t *testing.T) {
		q := []float32{1, 0, 1, 0}
		require.NoError(t, e.RoPEInterleavedBatchedDev(backend.DriverContext{}, devF(q), nil, devI([]int32{1}), 2, 1, 1, 2, 10000))
		assert.InDelta(t, stdmath.Cos(1), float64(q[0]), 1e-5)
		assert.InDelta(t, stdmath.Sin(1), float64(q[1]), 1e-5)
		assert.InDelta(t, stdmath.Cos(2), float64(q[2]), 1e-5)
		assert.InDelta(t, stdmath.Sin(2), float64(q[3]), 1e-5)
	})
}

func TestMathEngine_WriteRowsDev(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("rows land at the state position", func(t *testing.T) {
		dst := make([]float32, 8)
		require.NoError(t, e.WriteRowsDev(ctx, devF([]float32{5, 6, 7, 8}), devF(dst), devI([]int32{1}), 2, 2))
		assert.Equal(t, []float32{0, 0, 5, 6, 7, 8, 0, 0}, dst)
	})
	t.Run("position zero writes at the start", func(t *testing.T) {
		dst := make([]float32, 4)
		require.NoError(t, e.WriteRowsDev(ctx, devF([]float32{1, 2}), devF(dst), devI([]int32{0}), 1, 2))
		assert.Equal(t, []float32{1, 2, 0, 0}, dst)
	})
	t.Run("no rows is a no-op", func(t *testing.T) {
		dst := []float32{9, 9}
		require.NoError(t, e.WriteRowsDev(ctx, nil, devF(dst), devI([]int32{0}), 0, 2))
		assert.Equal(t, []float32{9, 9}, dst)
	})
}
