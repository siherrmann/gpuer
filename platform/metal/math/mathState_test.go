//go:build metal || darwin

package math

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func stateBlock(pos int32) []int32 {
	s := make([]int32, 16)
	s[0] = pos
	return s
}

func TestMathEngine_stateDispatch(t *testing.T) {
	t.Run("unknown kernel names itself", func(t *testing.T) {
		_, eng, ctx := newTestEngine(t)
		err := eng.stateDispatch(ctx, "no_such_state_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil)
		assert.ErrorContains(t, err, "no_such_state_kernel not found")
	})
}

func TestMathEngine_CachedSelfAttentionDev(t *testing.T) {
	const nHeads, headDim, capacity = 2, 8, 8
	const scale = float32(0.35355339)
	for _, c := range []struct {
		name        string
		pos, window int
	}{
		{"full prefix", 3, 0},
		{"sliding window", 5, 3},
	} {
		t.Run(c.name, func(t *testing.T) {
			d, eng, ctx := newTestEngine(t)
			q := ramp(nHeads*headDim, 0.1)
			k := ramp(capacity*nHeads*headDim, 0.07)
			v := ramp(capacity*nHeads*headDim, 0.05)
			dQ, dK, dV := devF32(t, d, q), devF32(t, d, k), devF32(t, d, v)
			dOut := devZeros(t, d, nHeads*headDim)
			require.NoError(t, eng.CachedSelfAttentionDev(ctx, dQ, dK, dV, dOut, devI32(t, d, stateBlock(int32(c.pos))), nHeads, headDim, capacity, c.window, scale))
			validLen := c.pos + 1
			windowStart := 0
			if c.window > 0 && validLen > c.window {
				windowStart = validLen - c.window
			}
			want := cachedAttentionOracle(q, k, v, nHeads, headDim, windowStart, validLen, scale)
			assertClose(t, want, readF32(t, d, dOut, nHeads*headDim), 1e-4)
		})
	}

	t.Run("a head past the bound is refused", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		dQ := devZeros(t, d, nHeads*headDim)
		err := eng.CachedSelfAttentionDev(ctx, dQ, dQ, dQ, dQ, devI32(t, d, stateBlock(0)),
			nHeads, backend.StateAttnMaxHeadDim+1, capacity, 0, scale)
		assert.ErrorContains(t, err, "headDim")
	})
}

func TestMathEngine_CachedSelfAttentionBatchedDev(t *testing.T) {
	t.Run("matches the scalar batched attention at the state position", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const nHeads, headDim, capacity, queryStart, numQueries = 2, 8, 8, 2, 3
		const scale = float32(0.35355339)
		q := ramp(numQueries*nHeads*headDim, 0.1)
		k := ramp(capacity*nHeads*headDim, 0.07)
		v := ramp(capacity*nHeads*headDim, 0.05)
		dQ, dK, dV := devF32(t, d, q), devF32(t, d, k), devF32(t, d, v)
		want, got := devZeros(t, d, numQueries*nHeads*headDim), devZeros(t, d, numQueries*nHeads*headDim)
		require.NoError(t, eng.CachedSelfAttentionBatched(ctx, dQ, dK, dV, want, nHeads, headDim, capacity, queryStart, numQueries, 0, scale))
		require.NoError(t, eng.CachedSelfAttentionBatchedDev(ctx, dQ, dK, dV, got, devI32(t, d, stateBlock(queryStart)), nHeads, headDim, capacity, numQueries, 0, scale))
		n := numQueries * nHeads * headDim
		assertClose(t, readF32(t, d, want, n), readF32(t, d, got, n), 1e-6)
	})

	t.Run("zero queries is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 1)
		assert.NoError(t, eng.CachedSelfAttentionBatchedDev(ctx, p, p, p, p, p, 2, 8, 8, 0, 0, 1))
	})
}

func TestMathEngine_RoPEInterleavedDev(t *testing.T) {
	const numHeads, numKVHeads, headDim, pos = 4, 2, 8, 5
	const theta = float32(10000)

	t.Run("matches the scalar rope at the state position", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		q, k := ramp(numHeads*headDim, 0.1), ramp(numKVHeads*headDim, 0.2)
		wantQ, wantK := devF32(t, d, q), devF32(t, d, k)
		gotQ, gotK := devF32(t, d, q), devF32(t, d, k)
		require.NoError(t, eng.RoPEInterleaved(ctx, wantQ, wantK, numHeads, numKVHeads, headDim, pos, theta))
		require.NoError(t, eng.RoPEInterleavedDev(ctx, gotQ, gotK, devI32(t, d, stateBlock(pos)), numHeads, numKVHeads, headDim, theta))
		assertClose(t, readF32(t, d, wantQ, len(q)), readF32(t, d, gotQ, len(q)), 1e-6)
		assertClose(t, readF32(t, d, wantK, len(k)), readF32(t, d, gotK, len(k)), 1e-6)
	})

	t.Run("odd head dim errors", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 16)
		assert.ErrorContains(t, eng.RoPEInterleavedDev(ctx, p, p, p, 2, 2, 7, theta), "odd")
	})

	t.Run("zero heads is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 16)
		assert.NoError(t, eng.RoPEInterleavedDev(ctx, p, p, p, 0, 0, 8, theta))
	})
}

func TestMathEngine_RoPEInterleavedBatchedDev(t *testing.T) {
	const numRows, numHeads, numKVHeads, headDim, startPos = 3, 4, 2, 8, 2
	const theta = float32(10000)

	t.Run("matches the scalar batched rope at the state position", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		q, k := ramp(numRows*numHeads*headDim, 0.1), ramp(numRows*numKVHeads*headDim, 0.2)
		wantQ, wantK := devF32(t, d, q), devF32(t, d, k)
		gotQ, gotK := devF32(t, d, q), devF32(t, d, k)
		require.NoError(t, eng.RoPEInterleavedBatched(ctx, wantQ, wantK, numRows, numHeads, numKVHeads, headDim, startPos, theta))
		require.NoError(t, eng.RoPEInterleavedBatchedDev(ctx, gotQ, gotK, devI32(t, d, stateBlock(startPos)), numRows, numHeads, numKVHeads, headDim, theta))
		assertClose(t, readF32(t, d, wantQ, len(q)), readF32(t, d, gotQ, len(q)), 1e-6)
		assertClose(t, readF32(t, d, wantK, len(k)), readF32(t, d, gotK, len(k)), 1e-6)
	})

	t.Run("odd head dim errors", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 16)
		assert.ErrorContains(t, eng.RoPEInterleavedBatchedDev(ctx, p, p, p, 2, 2, 2, 7, theta), "odd")
	})

	t.Run("zero rows is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 16)
		assert.NoError(t, eng.RoPEInterleavedBatchedDev(ctx, p, p, p, 0, 2, 2, 8, theta))
	})
}

func TestMathEngine_WriteRowsDev(t *testing.T) {
	t.Run("appends rows at the state position", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const rows, rowElems, pos, capacity = 2, 4, 3, 8
		src := ramp(rows*rowElems, 1)
		dst := devZeros(t, d, capacity*rowElems)
		require.NoError(t, eng.WriteRowsDev(ctx, devF32(t, d, src), dst, devI32(t, d, stateBlock(pos)), rows, rowElems))
		want := make([]float32, capacity*rowElems)
		copy(want[pos*rowElems:], src)
		assertClose(t, want, readF32(t, d, dst, capacity*rowElems), 0)
	})

	t.Run("zero rows is a no-op", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		p := devZeros(t, d, 4)
		assert.NoError(t, eng.WriteRowsDev(ctx, p, p, p, 0, 4))
	})
}
