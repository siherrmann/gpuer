package draftindex

import (
	"math/rand"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIndex_ProposeAsync(t *testing.T) {
	t.Run("delivers the same draft the synchronous call would", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		want, err := ix.Propose(testCtx(), s, repeated, 64)
		require.NoError(t, err)
		got, ok := ix.ProposeAsync(s, repeated, 64).Wait(5 * time.Second)
		require.True(t, ok)
		assert.Equal(t, want.Linear(8), got.Linear(8))
	})

	t.Run("copies the context, so the caller may reuse it", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		ctxToks := append([]int32(nil), repeated...)
		p := ix.ProposeAsync(s, ctxToks, 64)
		for i := range ctxToks {
			ctxToks[i] = 999
		}
		got, ok := p.Wait(5 * time.Second)
		require.True(t, ok)
		assert.Equal(t, []int32{4, 5}, got.Linear(2))
	})
}

func TestPending_Ready(t *testing.T) {
	t.Run("is true once the lookup finished", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		p := ix.ProposeAsync(s, repeated, 64)
		_, ok := p.Wait(5 * time.Second)
		require.True(t, ok)
		assert.True(t, p.Ready())
	})

	t.Run("is false while it is still running", func(t *testing.T) {
		p := &Pending{done: make(chan struct{})}
		assert.False(t, p.Ready())
	})
}

func TestPending_Wait(t *testing.T) {
	t.Run("returns the draft it was given", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		tr, ok := ix.ProposeAsync(s, repeated, 64).Wait(5 * time.Second)
		require.True(t, ok)
		assert.Positive(t, tr.Len())
	})

	t.Run("without a wait it reports whether the result is there", func(t *testing.T) {
		p := &Pending{done: make(chan struct{})}
		_, ok := p.Wait(0)
		assert.False(t, ok)
		close(p.done)
		_, ok = p.Wait(0)
		assert.True(t, ok)
	})

	t.Run("gives up when the deadline passes", func(t *testing.T) {
		p := &Pending{done: make(chan struct{})}
		tr, ok := p.Wait(time.Millisecond)
		assert.False(t, ok)
		assert.Nil(t, tr)
	})

	t.Run("an error means the step decodes without a draft", func(t *testing.T) {
		p := &Pending{done: make(chan struct{}), err: assert.AnError}
		close(p.done)
		_, ok := p.Wait(0)
		assert.False(t, ok)
	})
}

func TestIndex_Stats(t *testing.T) {
	t.Run("a fresh index counts nothing", func(t *testing.T) {
		assert.Equal(t, Stats{}, openMem(t, nil).Stats())
	})

	t.Run("reports the tokens of every tier", func(t *testing.T) {
		ix := openMem(t, func(o *Options) { o.MemoryCold = true })
		ix.Observe(SessionID{"t", "s"}, []int32{1, 2, 3})
		ix.Ingest("t", []int32{4, 5, 6, 7})
		ix.spill("t", randText(rand.New(rand.NewSource(1)), 300, 20, false))
		ix.Wait()
		st := ix.Stats()
		assert.Equal(t, 3, st.SessionTokens)
		assert.Equal(t, 5, st.HotTokens, "the document plus its separator")
		assert.Positive(t, st.ColdTokens)
		assert.Equal(t, 1, st.Segments)
	})

	t.Run("reports the acceptance rate and the cold bytes per accepted token", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Feedback(s, 10, 4)
		ix.m.coldBytes.Add(400)
		st := ix.Stats()
		assert.InDelta(t, 0.4, st.AcceptRate, 1e-9)
		assert.InDelta(t, 100.0, st.BytesPerAccepted, 1e-9)
	})

	t.Run("reports the lookup latency percentiles", func(t *testing.T) {
		ix := openMem(t, nil)
		s := SessionID{"t", "s"}
		ix.Observe(s, repeated)
		for i := 0; i < 20; i++ {
			_, err := ix.Propose(testCtx(), s, repeated, 64)
			require.NoError(t, err)
		}
		assert.Equal(t, 20, ix.m.latN, "every lookup was timed")
		st := ix.Stats()
		assert.GreaterOrEqual(t, st.LatencyP99, st.LatencyP50)
		assert.GreaterOrEqual(t, st.LatencyP50, time.Duration(0))
	})
}
