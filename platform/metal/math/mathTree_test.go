//go:build metal || darwin

package math

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_KVTreeCompact(t *testing.T) {
	t.Run("moves accepted slots down in an fp32 pool", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const headDim, slots, maxMoves = 2, 4, 2
		kv := make([]float32, slots*headDim)
		for i := range kv {
			kv[i] = float32(i)
		}
		dKV := devF32(t, d, kv)
		table := devI64(t, d, []int64{0, 1, headDim, slots, 0})
		moves := devI32(t, d, []int32{2, 2, 0, 3, 1})
		require.NoError(t, eng.KVTreeCompact(ctx, dKV, table, moves, 1, 1, maxMoves, uint64(len(kv)), 0))
		assertClose(t, []float32{4, 5, 6, 7, 4, 5, 6, 7}, readF32(t, d, dKV, len(kv)), 0)
	})

	t.Run("no regions or rows is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 8)
		assert.NoError(t, eng.KVTreeCompact(ctx, p, p, p, 0, 1, 1, 8, 0))
		assert.NoError(t, eng.KVTreeCompact(ctx, p, p, p, 1, 0, 1, 8, 0))
	})
}

func TestMathEngine_KShift(t *testing.T) {
	const heads, headDim, delta = 2, 8, 3
	const theta = float32(10000)

	t.Run("matches the interleaved rope at the shift distance", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		k := ramp(heads*headDim, 0.1)
		dRope, dPlane := devF32(t, d, k), devF32(t, d, k)
		require.NoError(t, eng.RoPEInterleaved(ctx, devZeros(t, d, heads*headDim), dRope, heads, heads, headDim, delta, theta))
		require.NoError(t, eng.KShift(ctx, backend.KShiftParams{Plane: dPlane, N: 1, Heads: heads, HeadStrideVecs: 1, HeadDim: headDim, Theta: theta, Delta: delta}))
		assertClose(t, readF32(t, d, dRope, len(k)), readF32(t, d, dPlane, len(k)), 1e-5)
	})

	t.Run("zero delta leaves the plane unchanged", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		k := ramp(heads*headDim, 0.1)
		dPlane := devF32(t, d, k)
		require.NoError(t, eng.KShift(ctx, backend.KShiftParams{Plane: dPlane, N: 1, Heads: heads, HeadStrideVecs: 1, HeadDim: headDim, Theta: theta}))
		assertClose(t, k, readF32(t, d, dPlane, len(k)), 0)
	})

	t.Run("invalid parameters are rejected", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := backend.KShiftParams{Plane: devZeros(t, d, 16), N: 1, Heads: 1, HeadStrideVecs: 1, HeadDim: 8, Theta: theta, Delta: 1, Quant: "bogus"}
		assert.Error(t, eng.KShift(ctx, p))
	})
}
