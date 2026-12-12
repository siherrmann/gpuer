package gpubase

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngineBase_SampleRound(t *testing.T) {
	args := func(p []backend.DevicePtr) backend.SampleRoundArgs {
		return backend.SampleRoundArgs{
			Rows: 3, Tile: 4, K: 8, HistCap: 16, GramWidth: 2,
			TopV: p[0], TopI: p[1], Meta: p[2], Tree: p[3], Hist: p[4], GramScores: p[5], GramIdx: p[6], Out: p[7],
			Seed: 0x1122334455667788,
		}
	}

	t.Run("launches one block per sequence and splits the seed", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d, "sampler_round_kernel")
		p := allocBufs(t, d, 8)
		require.NoError(t, e.SampleRound(backend.DriverContext{Driver: d}, args(p)))
		ls := d.recorded()
		require.Len(t, ls, 1)
		assert.Equal(t, [3]int{3, 1, 1}, ls[0].grid)
		assert.Equal(t, [3]int{256, 1, 1}, ls[0].block)
		require.Len(t, ls[0].args, 14)
		assert.Equal(t, int32(4), ls[0].args[8])
		assert.Equal(t, int32(8), ls[0].args[9])
		assert.Equal(t, uint32(0x55667788), ls[0].args[12])
		assert.Equal(t, uint32(0x11223344), ls[0].args[13])
	})

	t.Run("no rows is a no-op", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		a := args(allocBufs(t, d, 8))
		a.Rows = 0
		assert.NoError(t, e.SampleRound(backend.DriverContext{Driver: d}, a))
		assert.Empty(t, d.recorded())
	})

	t.Run("K and tile limits are enforced", func(t *testing.T) {
		cases := []struct {
			name string
			mut  func(a *backend.SampleRoundArgs)
		}{
			{"K zero", func(a *backend.SampleRoundArgs) { a.K = 0 }},
			{"K too large", func(a *backend.SampleRoundArgs) { a.K = backend.SamplerMaxCandidates + 1 }},
			{"tile zero", func(a *backend.SampleRoundArgs) { a.Tile = 0 }},
			{"tile too large", func(a *backend.SampleRoundArgs) { a.Tile = backend.SamplerMaxTile + 1 }},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				d := newRecDriver(t)
				e := engineWith(t, d, "sampler_round_kernel")
				a := args(allocBufs(t, d, 8))
				c.mut(&a)
				assert.ErrorContains(t, e.SampleRound(backend.DriverContext{Driver: d}, a), "sampler_round")
				assert.Empty(t, d.recorded())
			})
		}
	})

	t.Run("missing kernel", func(t *testing.T) {
		d := newRecDriver(t)
		e := engineWith(t, d)
		assert.ErrorContains(t, e.SampleRound(backend.DriverContext{Driver: d}, args(allocBufs(t, d, 8))), "not loaded")
	})

	t.Run("launch error propagates", func(t *testing.T) {
		d := newRecDriver(t)
		d.launchErr = assert.AnError
		e := engineWith(t, d, "sampler_round_kernel")
		assert.ErrorIs(t, e.SampleRound(backend.DriverContext{Driver: d}, args(allocBufs(t, d, 8))), assert.AnError)
	})
}
