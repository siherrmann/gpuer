package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSamplerOutStride(t *testing.T) {
	t.Run("is the two counters plus three values per slot", func(t *testing.T) {
		assert.Equal(t, 5, SamplerOutStride(1))
		assert.Equal(t, 2+3*8, SamplerOutStride(8))
	})

	t.Run("grows by three per slot", func(t *testing.T) {
		for tile := 1; tile < SamplerMaxTile; tile++ {
			require.Equalf(t, 3, SamplerOutStride(tile+1)-SamplerOutStride(tile), "tile %d", tile)
		}
	})

	t.Run("a tile of nothing is the counters alone", func(t *testing.T) {
		assert.Equal(t, 2, SamplerOutStride(0))
	})

	t.Run("the meta record holds every field the kernel reads", func(t *testing.T) {
		for _, i := range []int{
			SamplerMetaFlags, SamplerMetaTopK, SamplerMetaHistLen, SamplerMetaNodes,
			SamplerMetaPos, SamplerMetaKey, SamplerMetaTemp, SamplerMetaTopP,
			SamplerMetaMinP, SamplerMetaRep, SamplerMetaFreq, SamplerMetaPres,
		} {
			require.Lessf(t, i, SamplerMetaInts, "field at %d", i)
		}
	})
}
