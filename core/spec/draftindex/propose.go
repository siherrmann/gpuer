package draftindex

import (
	"context"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/core/spec/tree"
)

type metrics struct {
	lookups, hits, observed, ingested atomic.Int64
	proposed, accepted                atomic.Int64
	coldReads, coldBytes              atomic.Int64
	errs                              atomic.Int64
	latMu                             sync.Mutex
	lat                               [4096]int64
	latN                              int
}

func (m *metrics) record(d time.Duration) {
	m.latMu.Lock()
	m.lat[m.latN%len(m.lat)] = int64(d)
	m.latN++
	m.latMu.Unlock()
}

// Feedback implements DraftIndex.
func (ix *Index) Feedback(s SessionID, proposed, accepted int) {
	if proposed <= 0 {
		return
	}
	ss := ix.session(s)
	ss.mu.Lock()
	ss.ad.feedback(proposed, accepted)
	ss.mu.Unlock()
	ix.m.proposed.Add(int64(proposed))
	ix.m.accepted.Add(int64(accepted))
}

// Window returns the draft length the session's acceptance history justifies.
func (ix *Index) Window(s SessionID, limit int) int {
	ss := ix.session(s)
	ss.mu.Lock()
	defer ss.mu.Unlock()
	return ss.ad.window(limit)
}

// Budget returns the session's current adaptive budget.
func (ix *Index) Budget(s SessionID) int {
	ss := ix.session(s)
	ss.mu.Lock()
	defer ss.mu.Unlock()
	return ss.ad.budget
}

// Propose implements DraftIndex: it returns the count-weighted draft tree for
// what follows context, pruned to the smaller of budget (0: the default) and the
// session's adaptive budget, or nil.
func (ix *Index) Propose(ctx context.Context, s SessionID, ctxToks []int32, budget int) (*DraftTree, error) {
	t, _, err := ix.propose(ctx, s, ctxToks, budget)
	return t, err
}

func (ix *Index) propose(ctx context.Context, s SessionID, ctxToks []int32, budget int) (*DraftTree, int, error) {
	if budget <= 0 {
		budget = ix.opts.DefaultBudget
	}
	ss := ix.session(s)
	ss.mu.Lock()
	eff := ss.ad.effective(budget)
	ss.mu.Unlock()
	if eff <= 0 || len(ctxToks) < ix.opts.MinMatch {
		return nil, 0, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	t0 := now()
	var buf [maxCompare]uint32
	tail := ctxToks
	if len(tail) > maxCompare {
		tail = tail[len(tail)-maxCompare:]
	}
	q := buf[:len(tail)]
	for i, v := range tail {
		q[i] = intconv.Wrap[uint32](v)
	}
	res := ix.lookup(ss, s.Tenant, q)
	ix.m.lookups.Add(1)
	ix.m.record(since(t0))
	if len(res) == 0 {
		return nil, 0, nil
	}
	best := 0
	for _, r := range res {
		best = max(best, min(r.MatchLen, sampleKey))
	}
	b := tree.NewBuilder()
	added := false
	for i, r := range res {
		if min(r.MatchLen, sampleKey) != best {
			continue
		}
		w := r.Weight
		if i == 0 { // session hot tier: the conversation itself
			w *= ix.opts.SessionBoost
		}
		path := make([]int32, 0, ix.opts.ContLen)
		for _, c := range r.Conts {
			path = path[:0]
			for _, v := range c {
				path = append(path, intconv.Wrap[int32](v))
			}
			b.Add(path, w)
			added = true
		}
	}
	if !added {
		return nil, 0, nil
	}
	ix.m.hits.Add(1)
	return b.Build(eff), best, nil
}

// lookup asks the session tier, the tenant tier and every cold segment. res[0]
// is always the session tier (possibly empty), so the caller can weight it.
func (ix *Index) lookup(ss *session, tenantName string, q []uint32) []Result {
	o := ix.opts
	out := make([]Result, 1, 4)
	ss.mu.Lock()
	h := ss.hot
	skip := false
	if n := h.Len(); n >= 2 && len(q) >= 2 && h.text[n-1] == q[len(q)-1] && h.text[n-2] == q[len(q)-2] && h.SelfMatch() < o.MinMatch {
		skip = true // the context is the tail of the tier and nothing in it repeats
	}
	if !skip {
		out[0] = h.Lookup(q, o.MinMatch, o.MaxOccurrences, o.ContLen, o.ScanLimit)
	}
	ss.mu.Unlock()
	t := ix.tenant(tenantName)
	t.mu.RLock()
	if r := t.hot.Lookup(q, o.MinMatch, o.MaxOccurrences, o.ContLen, o.ScanLimit); r.MatchLen > 0 {
		out = append(out, r)
	}
	t.mu.RUnlock()
	for _, seg := range ix.st.snapshot(tenantName) {
		r, err := seg.Lookup(q, o.MinMatch, o.MaxOccurrences, o.ContLen)
		if err != nil {
			ix.m.errs.Add(1)
			continue
		}
		ix.m.coldReads.Add(int64(r.Reads))
		ix.m.coldBytes.Add(int64(r.Bytes))
		if r.MatchLen > 0 {
			out = append(out, r)
		}
	}
	if len(out) == 1 && out[0].MatchLen == 0 {
		return nil
	}
	return out
}
