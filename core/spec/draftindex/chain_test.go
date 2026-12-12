package draftindex

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIndex_ProposeChain(t *testing.T) {
	t.Run("drafts the heaviest path of the tree", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeatedLong)
		got, err := ix.ProposeChain(testCtx(), s, repeatedLong, 8)
		require.NoError(t, err)
		require.GreaterOrEqual(t, len(got), 4)
		assert.Equal(t, []int32{7, 8, 9, 10}, got[:4])
	})

	t.Run("drafts nothing without a proposal", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{1, 2, 3, 4, 5})
		got, err := ix.ProposeChain(testCtx(), s, []int32{1, 2, 3, 4, 5}, 8)
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("a length of zero or less drafts nothing", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeatedLong)
		got, err := ix.ProposeChain(testCtx(), s, repeatedLong, 0)
		require.NoError(t, err)
		assert.Empty(t, got)
	})

	t.Run("never drafts more than it was asked for", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeatedLong)
		got, err := ix.ProposeChain(testCtx(), s, repeatedLong, 3)
		require.NoError(t, err)
		assert.LessOrEqual(t, len(got), 3)
	})

	t.Run("a higher probability floor cuts the chain earlier", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeatedLong)
		long, err := ix.ProposeChain(testCtx(), s, repeatedLong, 16)
		require.NoError(t, err)
		require.NotEmpty(t, long)
		// The estimate decays by 3% per token, so a floor just under the first
		// token's chance cuts the chain after a token or two.
		ix.opts.MinChainProb = 0.76
		short, err := ix.ProposeChain(testCtx(), s, repeatedLong, 16)
		require.NoError(t, err)
		assert.Less(t, len(short), len(long))
	})

	t.Run("a cancelled context is reported", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeatedLong)
		ctx, cancel := cancelled()
		defer cancel()
		_, err := ix.ProposeChain(ctx, s, repeatedLong, 8)
		assert.Error(t, err)
	})
}
