package draftindex

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestOptions_fill(t *testing.T) {
	t.Run("the zero value becomes a RAM-only hot-tier index", func(t *testing.T) {
		var o Options
		o.fill()
		assert.Empty(t, o.Dir)
		assert.False(t, o.MemoryCold)
		assert.Equal(t, int64(1<<30), o.SegmentBytes)
		assert.Equal(t, 16384, o.PageCachePages)
		assert.Equal(t, 8<<20, o.RAMSegmentTokens)
		assert.Equal(t, 4, o.Fanout)
		assert.Equal(t, 1<<20, o.HotCap)
		assert.Equal(t, 1<<18, o.SessionCap)
		assert.Equal(t, 2, o.MinMatch)
		assert.Equal(t, 64, o.MaxOccurrences)
		assert.Equal(t, 16, o.ContLen)
		assert.Equal(t, 64, o.DefaultBudget)
		assert.Equal(t, 512, o.ScanLimit)
		assert.Equal(t, 0.55, o.MinChainProb)
		assert.Equal(t, float32(2), o.SessionBoost)
	})

	t.Run("keeps what the caller set", func(t *testing.T) {
		o := Options{SegmentBytes: 1024, Fanout: 7, HotCap: 99, MinMatch: 5, MinChainProb: 0.9, SessionBoost: 3}
		o.fill()
		assert.Equal(t, int64(1024), o.SegmentBytes)
		assert.Equal(t, 7, o.Fanout)
		assert.Equal(t, 99, o.HotCap)
		assert.Equal(t, 5, o.MinMatch)
		assert.Equal(t, 0.9, o.MinChainProb)
		assert.Equal(t, float32(3), o.SessionBoost)
	})

	t.Run("a negative RAM limit forces every segment to disk", func(t *testing.T) {
		o := Options{RAMSegmentTokens: -1}
		o.fill()
		assert.Equal(t, -1, o.RAMSegmentTokens, "only zero means the default")
	})

	t.Run("a fanout below two would never merge, so it is the default", func(t *testing.T) {
		o := Options{Fanout: 1}
		o.fill()
		assert.Equal(t, 4, o.Fanout)
	})

	t.Run("a match of under two tokens is meaningless, so it is raised", func(t *testing.T) {
		o := Options{MinMatch: 1}
		o.fill()
		assert.Equal(t, 2, o.MinMatch)
	})
}
