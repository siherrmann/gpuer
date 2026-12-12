package draftindex

import (
	"math/rand"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStore_persist(t *testing.T) {
	t.Run("a RAM-only store keeps the segment where it is", func(t *testing.T) {
		st := newMemStore(t, nil)
		seg := BuildSegment(randText(rand.New(rand.NewSource(1)), 400, 20, false))
		require.NoError(t, st.persist(seg))
		assert.NotNil(t, seg.tok, "nothing was written, so nothing is dropped")
		assert.Nil(t, seg.log)
	})

	t.Run("writes the three records and points the segment at the log", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = 1 << 20 })
		seg := BuildSegment(randText(rand.New(rand.NewSource(1)), 400, 20, false))
		require.NoError(t, st.persist(seg))
		assert.Equal(t, uint32(seg.N*4), seg.loc.Tok.Len)
		assert.Equal(t, uint32(seg.N*4), seg.loc.SA.Len)
		assert.NotZero(t, seg.loc.Samp.Len)
		assert.Same(t, st.data, seg.log)
		assert.NotNil(t, seg.tok, "a small segment stays resident")
	})

	t.Run("drops the resident copies of a segment past the RAM limit", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		seg := BuildSegment(randText(rand.New(rand.NewSource(1)), 400, 20, false))
		require.NoError(t, st.persist(seg))
		assert.Nil(t, seg.tok)
		assert.Nil(t, seg.sa)
	})
}

func TestStore_add(t *testing.T) {
	t.Run("builds, publishes and numbers the segment", func(t *testing.T) {
		st := newMemStore(t, nil)
		seg := mustAdd(t, st, "a", []uint32{1, 2, 3, 1, 2})
		assert.Equal(t, uint64(1), seg.ID)
		assert.Equal(t, "a", seg.Tenant)
		assert.Zero(t, seg.Level)
		assert.Equal(t, []*Segment{seg}, st.snapshot("a"))
		assert.Equal(t, int64(1), st.flushes.Load())
	})

	t.Run("closes the stream with a separator", func(t *testing.T) {
		st := newMemStore(t, nil)
		seg := mustAdd(t, st, "a", []uint32{1, 2, 3})
		assert.Equal(t, []uint32{1, 2, 3, Sep}, seg.tok)
	})

	t.Run("keeps a stream that already ends on one", func(t *testing.T) {
		st := newMemStore(t, nil)
		seg := mustAdd(t, st, "a", []uint32{1, 2, Sep})
		assert.Equal(t, []uint32{1, 2, Sep}, seg.tok)
	})

	t.Run("an empty stream is no segment", func(t *testing.T) {
		st := newMemStore(t, nil)
		seg, err := st.add("a", nil, 0)
		require.NoError(t, err)
		assert.Nil(t, seg)
		assert.Empty(t, st.snapshot("a"))
	})

	t.Run("counts the tokens it built over", func(t *testing.T) {
		st := newMemStore(t, nil)
		mustAdd(t, st, "a", []uint32{1, 2, 3})
		assert.Equal(t, int64(4), st.builtTokens.Load())
	})

	t.Run("does not copy the caller's slice into the separator", func(t *testing.T) {
		st := newMemStore(t, nil)
		stream := make([]uint32, 3, 8)
		stream[0], stream[1], stream[2] = 1, 2, 3
		mustAdd(t, st, "a", stream)
		assert.Len(t, stream, 3, "the caller's length is unchanged")
	})
}

func TestStore_snapshot(t *testing.T) {
	t.Run("is the segments of that tenant", func(t *testing.T) {
		st := newMemStore(t, nil)
		a := mustAdd(t, st, "a", []uint32{1, 2, 3})
		mustAdd(t, st, "b", []uint32{4, 5, 6})
		assert.Equal(t, []*Segment{a}, st.snapshot("a"))
	})

	t.Run("a tenant without segments has none", func(t *testing.T) {
		assert.Empty(t, newMemStore(t, nil).snapshot("nope"))
	})
}

func TestStore_stream(t *testing.T) {
	t.Run("is the resident stream when there is one", func(t *testing.T) {
		st := newMemStore(t, nil)
		seg := mustAdd(t, st, "a", []uint32{1, 2, 3})
		got, err := st.stream(seg)
		require.NoError(t, err)
		assert.Equal(t, []uint32{1, 2, 3, Sep}, got)
	})

	t.Run("reads it from the log for a disk segment", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.RAMSegmentTokens = -1 })
		stream := randText(rand.New(rand.NewSource(1)), 400, 20, false)
		seg := mustAdd(t, st, "a", stream)
		require.Nil(t, seg.tok)
		got, err := st.stream(seg)
		require.NoError(t, err)
		assert.Equal(t, append(stream, Sep), got)
	})
}

func TestStore_mergeOnce(t *testing.T) {
	t.Run("merges a full level into one segment of the next", func(t *testing.T) {
		st := newMemStore(t, func(o *Options) { o.Fanout = 2 })
		r := rand.New(rand.NewSource(4))
		a := mustAdd(t, st, "t", randText(r, 300, 20, false))
		b := mustAdd(t, st, "t", randText(r, 300, 20, false))
		ok, err := st.mergeOnce("t")
		require.NoError(t, err)
		require.True(t, ok)
		segs := st.snapshot("t")
		require.Len(t, segs, 1)
		assert.Equal(t, 1, segs[0].Level)
		assert.Equal(t, a.N+b.N, segs[0].N)
		assert.Equal(t, int64(1), st.merges.Load())
	})

	t.Run("does nothing while no level is full", func(t *testing.T) {
		st := newMemStore(t, func(o *Options) { o.Fanout = 4 })
		mustAdd(t, st, "t", []uint32{1, 2, 3})
		ok, err := st.mergeOnce("t")
		require.NoError(t, err)
		assert.False(t, ok)
	})

	t.Run("merges the lowest full level first", func(t *testing.T) {
		st := newMemStore(t, func(o *Options) { o.Fanout = 2 })
		r := rand.New(rand.NewSource(4))
		for i := 0; i < 2; i++ {
			_, err := st.add("t", randText(r, 100, 20, false), 1)
			require.NoError(t, err)
		}
		for i := 0; i < 2; i++ {
			mustAdd(t, st, "t", randText(r, 100, 20, false))
		}
		ok, err := st.mergeOnce("t")
		require.NoError(t, err)
		require.True(t, ok)
		levels := map[int]int{}
		for _, s := range st.snapshot("t") {
			levels[s.Level]++
		}
		assert.Zero(t, levels[0], "level 0 was the one merged")
	})

	t.Run("the merged segment takes the place of the group", func(t *testing.T) {
		st := newMemStore(t, func(o *Options) { o.Fanout = 2 })
		r := rand.New(rand.NewSource(4))
		mustAdd(t, st, "t", randText(r, 100, 20, false))
		mustAdd(t, st, "t", randText(r, 100, 20, false))
		keep, err := st.add("t", randText(r, 100, 20, false), 5)
		require.NoError(t, err)
		ok, err := st.mergeOnce("t")
		require.NoError(t, err)
		require.True(t, ok)
		segs := st.snapshot("t")
		require.Len(t, segs, 2)
		assert.Equal(t, 1, segs[0].Level, "the merged one comes where the group was")
		assert.Same(t, keep, segs[1])
	})

	t.Run("frees the records of the merged segments", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) { o.Fanout = 2; o.RAMSegmentTokens = -1 })
		r := rand.New(rand.NewSource(4))
		mustAdd(t, st, "t", randText(r, 300, 20, false))
		mustAdd(t, st, "t", randText(r, 300, 20, false))
		live := st.data.Stats().LiveBytes
		ok, err := st.mergeOnce("t")
		require.NoError(t, err)
		require.True(t, ok)
		assert.Less(t, st.data.Stats().LiveBytes, live+int64(st.snapshot("t")[0].N)*8,
			"the group's records are no longer live")
	})

	t.Run("the merged segment answers for the whole group", func(t *testing.T) {
		st := newMemStore(t, func(o *Options) { o.Fanout = 2 })
		a := []uint32{1, 2, 3, 4, 5, Sep}
		b := []uint32{7, 8, 9, 1, 2, 3, Sep}
		mustAdd(t, st, "t", a)
		mustAdd(t, st, "t", b)
		_, err := st.mergeOnce("t")
		require.NoError(t, err)
		res, err := st.snapshot("t")[0].Lookup([]uint32{1, 2, 3}, 2, 8, 2)
		require.NoError(t, err)
		assert.Equal(t, 3, res.MatchLen)
		assert.Equal(t, 2, res.Count)
	})
}

func TestStore_compact(t *testing.T) {
	t.Run("a RAM-only store has nothing to compact", func(t *testing.T) {
		n, err := newMemStore(t, nil).compact()
		require.NoError(t, err)
		assert.Zero(t, n)
	})

	t.Run("reclaims the records a merge left dead", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) {
			o.Fanout = 2
			o.RAMSegmentTokens = -1
			o.SegmentBytes = 1 << 20
		})
		r := rand.New(rand.NewSource(6))
		for i := 0; i < 8; i++ {
			mustAdd(t, st, "t", randText(r, 30000, 100, false))
			for {
				ok, err := st.mergeOnce("t")
				require.NoError(t, err)
				if !ok {
					break
				}
			}
		}
		n, err := st.compact()
		require.NoError(t, err)
		require.Positive(t, n, "the merges must have left dead segments behind")
		assert.Equal(t, int64(n), st.compactions.Load())
	})

	t.Run("the segments still answer after a compaction", func(t *testing.T) {
		st := newDiskStore(t, func(o *Options) {
			o.Fanout = 2
			o.RAMSegmentTokens = -1
			o.SegmentBytes = 1 << 20
		})
		r := rand.New(rand.NewSource(6))
		var streams [][]uint32
		for i := 0; i < 8; i++ {
			s := randText(r, 30000, 100, false)
			streams = append(streams, s)
			mustAdd(t, st, "t", s)
			for {
				ok, err := st.mergeOnce("t")
				require.NoError(t, err)
				if !ok {
					break
				}
			}
		}
		_, err := st.compact()
		require.NoError(t, err)
		for _, s := range streams {
			ctx := s[100:112]
			found := false
			for _, seg := range st.snapshot("t") {
				res, err := seg.Lookup(ctx, 2, 4, 4)
				require.NoError(t, err)
				if res.MatchLen >= 12 {
					found = true
				}
			}
			require.True(t, found, "a stream is no longer findable after the compaction")
		}
	})
}

func TestStore_diskBytes(t *testing.T) {
	t.Run("is the size of the data log", func(t *testing.T) {
		st := newDiskStore(t, nil)
		assert.Zero(t, st.diskBytes())
		mustAdd(t, st, "t", randText(rand.New(rand.NewSource(1)), 400, 20, false))
		assert.Positive(t, st.diskBytes())
	})

	t.Run("a RAM-only store uses no disk", func(t *testing.T) {
		assert.Zero(t, newMemStore(t, nil).diskBytes())
	})
}

func TestStore_close(t *testing.T) {
	t.Run("closes both logs", func(t *testing.T) {
		o := Options{Dir: t.TempDir()}
		o.fill()
		st, err := openStore(o)
		require.NoError(t, err)
		require.NoError(t, st.close())
		_, err = st.data.Append(kindTok, nil)
		assert.ErrorIs(t, err, os.ErrClosed)
	})

	t.Run("a RAM-only store has nothing to close", func(t *testing.T) {
		o := Options{MemoryCold: true}
		o.fill()
		st, err := openStore(o)
		require.NoError(t, err)
		assert.NoError(t, st.close())
	})
}
