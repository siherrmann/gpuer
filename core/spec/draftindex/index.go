package draftindex

import (
	"fmt"
	"os"
	"sort"
	"sync"

	"github.com/siherrmann/gpuer/core/intconv"
)

type tenant struct {
	name  string
	mu    sync.RWMutex
	hot   *Hot
	noLog bool
}

type session struct {
	mu  sync.Mutex
	hot *Hot
	ad  adaptive
}

// Index is the draft index: per-session and per-tenant hot tiers over a cold
// tier of suffix-array segments.
type Index struct {
	opts Options
	st   *store

	mu       sync.Mutex
	tenants  map[string]*tenant
	sessions map[SessionID]*session
	closed   bool

	bgMu    sync.Mutex
	bgCond  *sync.Cond
	bgQueue []func()
	bgBusy  int
	bgStop  bool
	bgDone  chan struct{}

	m metrics
}

var _ DraftIndex = (*Index)(nil)

// Open creates an index; opts.Dir, when set, is created and reopened if it
// already holds an index.
func Open(opts Options) (*Index, error) {
	opts.fill()
	st, err := openStore(opts)
	if err != nil {
		return nil, err
	}
	ix := &Index{opts: opts, st: st, tenants: map[string]*tenant{}, sessions: map[SessionID]*session{}, bgDone: make(chan struct{})}
	ix.bgCond = sync.NewCond(&ix.bgMu)
	if !opts.Synchronous {
		go ix.bgLoop()
	} else {
		close(ix.bgDone)
	}
	return ix, nil
}

func (ix *Index) hasCold() bool { return ix.opts.Dir != "" || ix.opts.MemoryCold }

func (ix *Index) bgLoop() {
	defer close(ix.bgDone)
	for {
		ix.bgMu.Lock()
		for len(ix.bgQueue) == 0 && !ix.bgStop {
			ix.bgCond.Wait()
		}
		if len(ix.bgQueue) == 0 {
			ix.bgMu.Unlock()
			return
		}
		job := ix.bgQueue[0]
		ix.bgQueue = ix.bgQueue[1:]
		ix.bgBusy++
		ix.bgMu.Unlock()
		job()
		ix.bgMu.Lock()
		ix.bgBusy--
		ix.bgCond.Broadcast()
		ix.bgMu.Unlock()
	}
}

func (ix *Index) submit(job func()) {
	if ix.opts.Synchronous {
		job()
		return
	}
	ix.bgMu.Lock()
	ix.bgQueue = append(ix.bgQueue, job)
	ix.bgCond.Broadcast()
	ix.bgMu.Unlock()
}

// Wait blocks until all background flushes and merges are done.
func (ix *Index) Wait() {
	if ix.opts.Synchronous {
		return
	}
	ix.bgMu.Lock()
	for len(ix.bgQueue) > 0 || ix.bgBusy > 0 {
		ix.bgCond.Wait()
	}
	ix.bgMu.Unlock()
}

func (ix *Index) tenant(name string) *tenant {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	return ix.tenantLocked(name)
}

func (ix *Index) tenantLocked(name string) *tenant {
	t := ix.tenants[name]
	if t == nil {
		t = &tenant{name: name, hot: NewHot(ix.opts.HotCap)}
		if ix.hasCold() {
			t.hot.onEvict = func(dropped []uint32) { ix.spill(name, dropped) }
		}
		ix.tenants[name] = t
	}
	return t
}

// spill turns tokens evicted from a tenant hot tier into a cold segment.
func (ix *Index) spill(name string, toks []uint32) {
	ix.submit(func() {
		if _, err := ix.st.add(name, toks, 0); err != nil {
			ix.m.errs.Add(1)
			return
		}
		for {
			ok, err := ix.st.mergeOnce(name)
			if err != nil {
				ix.m.errs.Add(1)
				return
			}
			if !ok {
				break
			}
		}
	})
}

func (ix *Index) session(s SessionID) *session {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	ss := ix.sessions[s]
	if ss == nil {
		ss = &session{hot: NewHot(ix.opts.SessionCap)}
		ss.ad.init(ix.opts.DefaultBudget)
		ix.sessions[s] = ss
		ix.tenantLocked(s.Tenant)
	}
	return ss
}

// SetLogging switches traffic logging for a tenant (default on). With logging
// off, finished sessions are not added to the tenant's tiers; static corpora
// ingested explicitly still are.
func (ix *Index) SetLogging(tenantName string, on bool) {
	t := ix.tenant(tenantName)
	t.mu.Lock()
	t.noLog = !on
	t.mu.Unlock()
}

func toU32(in []int32) []uint32 {
	out := make([]uint32, len(in))
	for i, v := range in {
		out[i] = intconv.Wrap[uint32](v)
	}
	return out
}

// Observe appends tokens to the session's hot tier.
func (ix *Index) Observe(s SessionID, toks []int32) {
	if len(toks) == 0 {
		return
	}
	ss := ix.session(s)
	u := toU32(toks)
	ss.mu.Lock()
	ss.hot.Append(u...)
	ss.mu.Unlock()
	ix.m.observed.Add(int64(len(u)))
}

// EndSession folds the session into its tenant (unless logging is off) and
// forgets it.
func (ix *Index) EndSession(s SessionID) {
	ix.mu.Lock()
	ss := ix.sessions[s]
	delete(ix.sessions, s)
	ix.mu.Unlock()
	if ss == nil {
		return
	}
	t := ix.tenant(s.Tenant)
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.noLog {
		return
	}
	ss.mu.Lock()
	text := ss.hot.Text()
	if len(text) > 0 {
		t.hot.Append(text...)
		t.hot.Append(Sep)
	}
	ss.mu.Unlock()
}

// Ingest adds one document of a static corpus to a tenant.
func (ix *Index) Ingest(tenantName string, doc []int32) {
	if len(doc) == 0 {
		return
	}
	t := ix.tenant(tenantName)
	u := toU32(doc)
	t.mu.Lock()
	t.hot.Append(u...)
	t.hot.Append(Sep)
	t.mu.Unlock()
	ix.m.ingested.Add(int64(len(u)))
}

// IngestFiles tokenizes each file with tokenize (the served model's tokenizer)
// and ingests it as one document of tenant. It returns the tokens ingested.
func (ix *Index) IngestFiles(tenantName string, paths []string, tokenize func(string) ([]int32, error)) (int, error) {
	total := 0
	for _, p := range paths {
		b, err := os.ReadFile(p) // #nosec G304 -- the caller names the file
		if err != nil {
			return total, err
		}
		toks, err := tokenize(string(b))
		if err != nil {
			return total, fmt.Errorf("draftindex: tokenize %s: %w", p, err)
		}
		ix.Ingest(tenantName, toks)
		total += len(toks)
	}
	return total, nil
}

// Flush moves every tenant hot tier into the cold tier (when there is one),
// waits for background merges and returns.
func (ix *Index) Flush() error {
	if ix.hasCold() {
		ix.mu.Lock()
		ts := make([]*tenant, 0, len(ix.tenants))
		for _, t := range ix.tenants {
			ts = append(ts, t)
		}
		ix.mu.Unlock()
		for _, t := range ts {
			t.mu.Lock()
			if t.hot.Len() > 0 {
				text := append([]uint32(nil), t.hot.Text()...)
				t.hot.reset()
				ix.spill(t.name, text)
			}
			t.mu.Unlock()
		}
	}
	ix.Wait()
	if n := ix.m.errs.Load(); n > 0 {
		return fmt.Errorf("draftindex: %d background errors", n)
	}
	return nil
}

// Compact reclaims dead space of the data log.
func (ix *Index) Compact() (int, error) {
	ix.Wait()
	return ix.st.compact()
}

// Close flushes, stops the background worker and closes the logs.
func (ix *Index) Close() error {
	ix.mu.Lock()
	if ix.closed {
		ix.mu.Unlock()
		return nil
	}
	ix.closed = true
	ix.mu.Unlock()
	err := ix.Flush()
	ix.bgMu.Lock()
	ix.bgStop = true
	ix.bgCond.Broadcast()
	ix.bgMu.Unlock()
	<-ix.bgDone
	if cerr := ix.st.close(); err == nil {
		err = cerr
	}
	return err
}

// Tenants lists known tenants.
func (ix *Index) Tenants() []string {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	var out []string
	for n := range ix.tenants {
		out = append(out, n)
	}
	ix.st.mu.RLock()
	for n := range ix.st.segs {
		if _, ok := ix.tenants[n]; !ok {
			out = append(out, n)
		}
	}
	ix.st.mu.RUnlock()
	sort.Strings(out)
	return out
}
