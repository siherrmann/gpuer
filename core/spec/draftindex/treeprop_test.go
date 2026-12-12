package draftindex

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIndex_ProposeWithMatch(t *testing.T) {
	t.Run("returns the tree and how much context it matched", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		tr, m, err := ix.ProposeWithMatch(testCtx(), s, repeated, 64)
		require.NoError(t, err)
		assert.Positive(t, tr.Len())
		assert.Equal(t, 3, m)
	})

	t.Run("is nothing without a match", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{1, 2, 3, 4, 5})
		tr, m, err := ix.ProposeWithMatch(testCtx(), s, []int32{1, 2, 3, 4, 5}, 64)
		require.NoError(t, err)
		assert.Nil(t, tr)
		assert.Zero(t, m)
	})

	t.Run("prunes to the budget it is given", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		tr, _, err := ix.ProposeWithMatch(testCtx(), s, repeated, 2)
		require.NoError(t, err)
		assert.LessOrEqual(t, tr.Len(), 2)
	})
}

func TestReliability(t *testing.T) {
	t.Run("rises with the matched context", func(t *testing.T) {
		last := 0.0
		for _, m := range []int{0, 1, 2, 3, 4, 6, 8, 16, 64} {
			p := Reliability(m)
			require.GreaterOrEqualf(t, p, last, "match length %d", m)
			require.LessOrEqualf(t, p, 1.0, "match length %d", m)
			last = p
		}
	})

	t.Run("a two-token match is a weak hint", func(t *testing.T) {
		assert.Equal(t, 0.35, Reliability(2))
	})

	t.Run("a sixteen-token match is nearly the same text again", func(t *testing.T) {
		assert.Equal(t, 0.95, Reliability(16))
		assert.Equal(t, 0.95, Reliability(1000))
	})
}

func TestIndex_MinChainProb(t *testing.T) {
	t.Run("is the configured floor", func(t *testing.T) {
		assert.Equal(t, 0.55, openMem(t, nil).MinChainProb())
		assert.Equal(t, 0.8, openMem(t, func(o *Options) { o.MinChainProb = 0.8 }).MinChainProb())
	})
}
