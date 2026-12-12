//go:build metal || darwin

package math

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_SamplerRoundSupported(t *testing.T) {
	t.Run("reports the compiled kernel", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		assert.True(t, eng.SamplerRoundSupported())
		assert.Equal(t, eng.HasKernel(samplerRoundKernel), eng.SamplerRoundSupported())
	})
}

func TestMathEngine_SampleRound(t *testing.T) {
	t.Run("zero rows is a no-op", func(t *testing.T) {
		_, eng, ctx := newTestEngine(t)
		assert.NoError(t, eng.SampleRound(ctx, backend.SampleRoundArgs{Rows: 0, K: 1, Tile: 1}))
	})

	t.Run("out of range candidates or tile are rejected", func(t *testing.T) {
		_, eng, ctx := newTestEngine(t)
		for _, a := range []backend.SampleRoundArgs{
			{Rows: 1, K: 0, Tile: 1},
			{Rows: 1, K: backend.SamplerMaxCandidates + 1, Tile: 1},
			{Rows: 1, K: 1, Tile: 0},
			{Rows: 1, K: 1, Tile: backend.SamplerMaxTile + 1},
		} {
			assert.ErrorContains(t, eng.SampleRound(ctx, a), "sampler_round", "K=%d tile=%d", a.K, a.Tile)
		}
	})
}
