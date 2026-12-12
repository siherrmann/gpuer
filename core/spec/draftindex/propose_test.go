package draftindex

import (
	"context"
	"math/rand"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMetrics_record(t *testing.T) {
	t.Run("keeps the latencies for the percentiles", func(t *testing.T) {
		var m metrics
		m.record(5 * time.Millisecond)
		m.record(time.Millisecond)
		assert.Equal(t, 2, m.latN)
	})

	t.Run("wraps around its ring", func(t *testing.T) {
		var m metrics
		for i := 0; i < len(m.lat)+3; i++ {
			m.record(time.Duration(i))
		}
		assert.Equal(t, len(m.lat)+3, m.latN)
		assert.Equal(t, int64(len(m.lat)), m.lat[0], "the oldest slot was overwritten")
	})
}

func TestIndex_Feedback(t *testing.T) {
	t.Run("counts what was proposed and accepted", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Feedback(SessionID{"t", "s"}, 8, 5)
		st := ix.Stats()
		assert.Equal(t, int64(8), st.Proposed)
		assert.Equal(t, int64(5), st.Accepted)
		assert.InDelta(t, 5.0/8, st.AcceptRate, 1e-9)
	})

	t.Run("a round without a draft is ignored", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Feedback(SessionID{"t", "s"}, 0, 0)
		assert.Zero(t, ix.Stats().Proposed)
	})

	t.Run("drives the session's budget", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.DefaultBudget = 64 })
		s := SessionID{"t", "s"}
		ix.Feedback(s, 10, 1)
		assert.Equal(t, 32, ix.Budget(s))
	})
}

func TestIndex_Window(t *testing.T) {
	t.Run("is the draft length the acceptance history justifies", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		before := ix.Window(s, 64)
		for i := 0; i < 20; i++ {
			ix.Feedback(s, 10, 10)
		}
		assert.Greater(t, ix.Window(s, 64), before)
	})

	t.Run("never passes the limit", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		for i := 0; i < 20; i++ {
			ix.Feedback(s, 64, 64)
		}
		assert.Equal(t, 3, ix.Window(s, 3))
	})
}

func TestIndex_Budget(t *testing.T) {
	t.Run("starts at the default budget", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.DefaultBudget = 32 })
		assert.Equal(t, 32, ix.Budget(SessionID{"t", "s"}))
	})

	t.Run("drops to zero after repeated misses and recovers after a probe", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.DefaultBudget = 64 })
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3})
		tr, err := ix.Propose(testCtx(), s, []int32{1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3}, 64)
		require.NoError(t, err)
		require.Positive(t, tr.Len(), "the history repeats, so there is a proposal")

		for i := 0; i < 2; i++ {
			ix.Feedback(s, 5, 0)
		}
		require.Zero(t, ix.Budget(s))

		probes := 0
		for i := 0; i < 8; i++ { // cool-down: no lookups, then one probe
			tr, err := ix.Propose(testCtx(), s, []int32{1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3}, 64)
			require.NoError(t, err)
			if tr != nil {
				probes++
			}
		}
		assert.Equal(t, 1, probes)

		ix.Feedback(s, 4, 4)
		require.Positive(t, ix.Budget(s), "an accepted probe puts it back")
		before := ix.Budget(s)
		ix.Feedback(s, 8, 8)
		assert.Greater(t, ix.Budget(s), before)
	})
}

func TestIndex_Propose(t *testing.T) {
	t.Run("drafts the continuation of a repeated history", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		tr, err := ix.Propose(testCtx(), s, repeated, 64)
		require.NoError(t, err)
		got := tr.Linear(16)
		require.GreaterOrEqual(t, len(got), 5)
		want := []int32{4, 5, 6, 7, 8, 100, 101, 1, 2, 3}
		assert.Equal(t, want[:len(got)], got)
	})

	t.Run("drafts nothing for a history that does not repeat", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{1, 2, 3, 4, 5})
		tr, err := ix.Propose(testCtx(), s, []int32{1, 2, 3, 4, 5}, 64)
		require.NoError(t, err)
		assert.Nil(t, tr)
	})

	t.Run("counts the lookup and the hit", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		_, err := ix.Propose(testCtx(), s, repeated, 64)
		require.NoError(t, err)
		st := ix.Stats()
		assert.Equal(t, int64(1), st.Lookups)
		assert.Equal(t, int64(1), st.Hits)
	})
}

func TestIndex_propose(t *testing.T) {
	t.Run("reports how many context tokens the match covered", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		_, m, err := ix.propose(testCtx(), s, repeated, 64)
		require.NoError(t, err)
		assert.Equal(t, 3, m, "the last three tokens occurred before")
	})

	t.Run("a context shorter than MinMatch is not looked up", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		tr, m, err := ix.propose(testCtx(), s, []int32{3}, 64)
		require.NoError(t, err)
		assert.Nil(t, tr)
		assert.Zero(t, m)
		assert.Zero(t, ix.Stats().Lookups)
	})

	t.Run("a budget of zero or less means the default", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.DefaultBudget = 4 })
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		tr, _, err := ix.propose(testCtx(), s, repeated, 0)
		require.NoError(t, err)
		assert.LessOrEqual(t, tr.Len(), 4)
	})

	t.Run("a cancelled context is reported", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, _, err := ix.propose(ctx, s, repeated, 64)
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("only the longest matches contribute to the tree", func(t *testing.T) {
		// The tenant tier holds a two-token match, the session a three-token
		// one: the short one must not dilute the draft.
		ix := openMem(t, nil)
		ix.Ingest("t", []int32{1, 2, 99, 99, 99})
		s := SessionID{"t", "s"}
		ix.Observe(s, []int32{7, 1, 2, 3, 4, 7, 1, 2})
		tr, m, err := ix.propose(testCtx(), s, []int32{7, 1, 2}, 64)
		require.NoError(t, err)
		assert.Equal(t, 3, m)
		assert.Equal(t, []int32{3, 4}, tr.Linear(2))
	})

	t.Run("a context longer than maxCompare is cut to its tail", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		long := make([]int32, 0, 200)
		for i := 0; i < 100; i++ {
			long = append(long, int32(i))
		}
		long = append(long, 0, 1, 2) // the opening tokens again
		ix.Observe(s, long)
		tr, _, err := ix.propose(testCtx(), s, long, 64)
		require.NoError(t, err)
		assert.Equal(t, []int32{3, 4}, tr.Linear(2))
	})
}

func BenchmarkIndex_Propose(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	stream := codeLike(r, 1<<20)
	ix, err := Open(Options{Synchronous: true})
	if err != nil {
		b.Fatal(err)
	}
	defer ix.Close()
	s := SessionID{"t", "s"}
	ix.Observe(s, i32(stream))
	qs := queries(r, stream, 4096)
	lat := make([]time.Duration, 0, b.N)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		t0 := now()
		if _, err := ix.Propose(context.Background(), s, i32(qs[i%len(qs)]), 64); err != nil {
			b.Fatal(err)
		}
		lat = append(lat, since(t0))
		ix.Feedback(s, 4, 4)
	}
	b.StopTimer()
	reportLatency(b, lat)
}

func TestIndex_lookup(t *testing.T) {
	t.Run("the session tier is always the first result", func(t *testing.T) {
		ix := openMem(t, nil)
		ss := ix.session(SessionID{"t", "s"})
		ss.hot.Append(1, 2, 3, 4, 1, 2)
		res := ix.lookup(ss, "t", []uint32{1, 2})
		require.NotEmpty(t, res)
		assert.Equal(t, 2, res[0].MatchLen)
	})

	t.Run("nothing anywhere is no result at all", func(t *testing.T) {
		ix := openMem(t, nil)
		assert.Nil(t, ix.lookup(ix.session(SessionID{"t", "s"}), "t", []uint32{9, 9}))
	})

	t.Run("asks the tenant tier as well", func(t *testing.T) {
		ix := openMem(t, nil)
		ix.Ingest("t", []int32{1, 2, 3, 4, 1, 2, 5})
		res := ix.lookup(ix.session(SessionID{"t", "s"}), "t", []uint32{1, 2})
		require.Len(t, res, 2)
		assert.Zero(t, res[0].MatchLen, "the session tier is empty")
		assert.Equal(t, 2, res[1].MatchLen)
	})

	t.Run("asks every cold segment", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true })
		ix.spill("t", []uint32{1, 2, 3, 4, 1, 2, 5})
		ix.Wait()
		res := ix.lookup(ix.session(SessionID{"t", "s"}), "t", []uint32{1, 2})
		require.Len(t, res, 2)
		assert.Equal(t, 2, res[1].MatchLen)
	})

	t.Run("skips the session tier when the context is its own unrepeated tail", func(t *testing.T) {
		ix := openMem(t, nil)
		ss := ix.session(SessionID{"t", "s"})
		ss.hot.Append(1, 2, 3, 4, 5)
		assert.Nil(t, ix.lookup(ss, "t", []uint32{4, 5}))
	})
}
