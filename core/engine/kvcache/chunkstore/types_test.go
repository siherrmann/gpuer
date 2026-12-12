package chunkstore

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTier_String(t *testing.T) {
	t.Run("names every tier", func(t *testing.T) {
		assert.Equal(t, "none", TierNone.String())
		assert.Equal(t, "gpu", TierGPU.String())
		assert.Equal(t, "host", TierHost.String())
		assert.Equal(t, "disk", TierDisk.String())
	})

	t.Run("the tiers are ordered from nowhere to the slowest", func(t *testing.T) {
		assert.Less(t, TierNone, TierGPU)
		assert.Less(t, TierGPU, TierHost)
		assert.Less(t, TierHost, TierDisk)
	})

	// The other enums of the file carry no method of their own, so their
	// invariants are checked here.
	t.Run("the two reuse kinds are separate bits, and both is both", func(t *testing.T) {
		assert.Zero(t, ModeExact&ModeFree)
		assert.Equal(t, ModeExact|ModeFree, ModeBoth)
		assert.NotZero(t, ModeBoth&ModeExact)
		assert.NotZero(t, ModeBoth&ModeFree)
	})

	t.Run("the rotary pairing conventions are distinct", func(t *testing.T) {
		seen := map[RopeStyle]bool{}
		for _, s := range []RopeStyle{RopeNeoX, RopeInterleaved, RopeNone} {
			require.Falsef(t, seen[s], "duplicate style %d", s)
			seen[s] = true
		}
	})
}
