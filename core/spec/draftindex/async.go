package draftindex

import (
	"context"
	"sort"
	"time"
)

// Pending is a lookup running in the background.
type Pending struct {
	done chan struct{}
	tree *DraftTree
	err  error
}

// ProposeAsync starts a lookup for the step after ctxToks (call it as soon as a
// token is sampled). ctxToks is copied.
func (ix *Index) ProposeAsync(s SessionID, ctxToks []int32, budget int) *Pending {
	p := &Pending{done: make(chan struct{})}
	cp := append([]int32(nil), ctxToks...)
	go func() {
		p.tree, p.err = ix.Propose(context.Background(), s, cp, budget)
		close(p.done)
	}()
	return p
}

// Ready reports whether the lookup finished.
func (p *Pending) Ready() bool {
	select {
	case <-p.done:
		return true
	default:
		return false
	}
}

// Wait returns the result if it is ready within max (0: do not wait); ok is
// false when the step should decode without a draft.
func (p *Pending) Wait(max time.Duration) (t *DraftTree, ok bool) {
	if max <= 0 {
		if !p.Ready() {
			return nil, false
		}
	} else {
		tm := time.NewTimer(max)
		defer tm.Stop()
		select {
		case <-p.done:
		case <-tm.C:
			return nil, false
		}
	}
	return p.tree, p.err == nil
}

// Stats is a snapshot of the index counters.
type Stats struct {
	HotTokens, SessionTokens int
	ColdTokens, Segments     int
	DiskBytes                int64
	Lookups, Hits            int64
	Proposed, Accepted       int64
	AcceptRate               float64
	ObservedTokens           int64
	IngestedTokens           int64
	ColdReads, ColdBytes     int64
	BytesPerAccepted         float64 // cold bytes read per accepted token
	LatencyP50, LatencyP99   time.Duration
	Flushes, Merges          int64
	Compactions              int64
	CorruptSegments          int64
	BuiltTokens              int64
	Errors                   int64
}

// Stats returns the counters. Index growth per day is DiskBytes/ColdTokens
// sampled over time by the caller.
func (ix *Index) Stats() Stats {
	st := Stats{
		Lookups: ix.m.lookups.Load(), Hits: ix.m.hits.Load(), Proposed: ix.m.proposed.Load(), Accepted: ix.m.accepted.Load(),
		ObservedTokens: ix.m.observed.Load(), IngestedTokens: ix.m.ingested.Load(),
		ColdReads: ix.m.coldReads.Load(), ColdBytes: ix.m.coldBytes.Load(),
		Flushes: ix.st.flushes.Load(), Merges: ix.st.merges.Load(), Compactions: ix.st.compactions.Load(),
		CorruptSegments: ix.st.corrupt.Load(), BuiltTokens: ix.st.builtTokens.Load(), Errors: ix.m.errs.Load(),
		DiskBytes: ix.st.diskBytes(),
	}
	if st.Proposed > 0 {
		st.AcceptRate = float64(st.Accepted) / float64(st.Proposed)
	}
	if st.Accepted > 0 {
		st.BytesPerAccepted = float64(st.ColdBytes) / float64(st.Accepted)
	}
	ix.mu.Lock()
	for _, t := range ix.tenants {
		t.mu.RLock()
		st.HotTokens += t.hot.Len()
		t.mu.RUnlock()
	}
	for _, ss := range ix.sessions {
		ss.mu.Lock()
		st.SessionTokens += ss.hot.Len()
		ss.mu.Unlock()
	}
	ix.mu.Unlock()
	ix.st.mu.RLock()
	for _, g := range ix.st.segs {
		for _, s := range g {
			st.ColdTokens += s.N
			st.Segments++
		}
	}
	ix.st.mu.RUnlock()
	ix.m.latMu.Lock()
	n := min(ix.m.latN, len(ix.m.lat))
	ls := append([]int64(nil), ix.m.lat[:n]...)
	ix.m.latMu.Unlock()
	if n > 0 {
		sort.Slice(ls, func(i, j int) bool { return ls[i] < ls[j] })
		st.LatencyP50 = time.Duration(ls[n/2])
		st.LatencyP99 = time.Duration(ls[min(n-1, n*99/100)])
	}
	return st
}
