package math

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// The CPU backend emulates a GPU's "many lanes work on one op" model with a
// fixed set of persistent worker goroutines. One goroutine per output element
// (or one channel message per element) is far too fine a grain -- a channel
// hand-off costs a few hundred ns, comparable to the ~1 us a whole 4096-wide
// dot product takes -- so work is handed out in contiguous chunks, claimed
// with a single atomic add, and the calling goroutine works alongside the
// helpers instead of idling.
//
// Workers spin for a short while after finishing a job before parking. A
// decode step issues hundreds of ops back to back, so the helpers are almost
// always still hot when the next op is published and the ~20-50 us cost of
// waking a parked goroutine is only paid after a genuine pause.

type poolJob struct {
	fn      func(lo, hi int)
	total   int
	chunk   int
	nChunks int64
	limit   int64 // max participating goroutines, caller included
	joined  atomic.Int64
	next    atomic.Int64
	done    atomic.Int64
}

// run claims and executes chunks of j until none remain, joining the
// job's helper count first if called as a helper (returning immediately if
// the job's helper limit is already full).
func (j *poolJob) run(helper bool) {
	if helper && j.joined.Add(1) > j.limit {
		return
	}
	for {
		c := j.next.Add(1) - 1
		if c >= j.nChunks {
			return
		}
		lo := int(c) * j.chunk
		hi := lo + j.chunk
		if hi > j.total {
			hi = j.total
		}
		j.fn(lo, hi)
		j.done.Add(1)
	}
}

type workerPool struct {
	mu      sync.Mutex // one parallel op at a time; ops never nest
	helpers int
	gen     atomic.Uint64
	cur     atomic.Pointer[poolJob]
	wake    []chan struct{}
	parked  []atomic.Bool
}

var (
	poolOnce sync.Once
	pool     *workerPool
)

// threadCount returns the number of CPU threads to use: GOMAXPROCS, which is
// what the Go scheduler itself will run in parallel.
func threadCount() int {
	return runtime.GOMAXPROCS(0)
}

func getPool() *workerPool {
	poolOnce.Do(func() {
		n := threadCount() - 1
		if n < 0 {
			n = 0
		}
		p := &workerPool{
			helpers: n,
			wake:    make([]chan struct{}, n),
			parked:  make([]atomic.Bool, n),
		}
		for i := 0; i < n; i++ {
			p.wake[i] = make(chan struct{}, 1)
			go p.worker(i)
		}
		pool = p
	})
	return pool
}

func (p *workerPool) worker(id int) {
	const spinIters = 40000
	var seen uint64
	for {
		found := false
		for i := 0; i < spinIters; i++ {
			if p.gen.Load() != seen {
				found = true
				break
			}
		}
		if !found {
			p.parked[id].Store(true)
			if p.gen.Load() != seen {
				if !p.parked[id].CompareAndSwap(true, false) {
					<-p.wake[id]
				}
			} else {
				<-p.wake[id]
			}
		}
		seen = p.gen.Load()
		if j := p.cur.Load(); j != nil {
			j.run(true)
		}
	}
}

// parallelFor runs fn over [0, total) in parallel across the worker pool,
// in chunks of at least grain elements.
func parallelFor(total, grain int, fn func(lo, hi int)) {
	parallelForT(total, grain, 0, fn)
}

// parallelForT is parallelFor capped to at most maxThreads participating
// goroutines (0 = no cap); it runs fn inline if the job is too small to
// split, waking enough parked helpers for the rest otherwise.
func parallelForT(total, grain, maxThreads int, fn func(lo, hi int)) {
	if total <= 0 {
		return
	}
	if grain < 1 {
		grain = 1
	}
	p := getPool()
	threads := p.helpers + 1
	if maxThreads > 0 && maxThreads < threads {
		threads = maxThreads
	}
	if threads <= 1 || total <= grain {
		fn(0, total)
		return
	}
	chunk := (total + threads*4 - 1) / (threads * 4)
	if chunk < grain {
		chunk = grain
	}
	nChunks := (total + chunk - 1) / chunk
	if nChunks <= 1 {
		fn(0, total)
		return
	}

	j := &poolJob{fn: fn, total: total, chunk: chunk, nChunks: int64(nChunks), limit: int64(threads - 1)}
	p.mu.Lock()
	p.cur.Store(j)
	p.gen.Add(1)
	want := nChunks - 1
	if want > threads-1 {
		want = threads - 1
	}
	for i := 0; i < want; i++ {
		if p.parked[i].CompareAndSwap(true, false) {
			p.wake[i] <- struct{}{}
		}
	}
	j.run(false)
	for j.done.Load() < j.nChunks {
		runtime.Gosched()
	}
	p.mu.Unlock()
}

// parallelMACs is parallelFor with the chunk grain derived from the
// multiply-accumulate cost per item, so compute-bound and memory-bound ops
// get differently sized chunks for the same total.
func parallelMACs(total, macsPerItem int, fn func(lo, hi int)) {
	parallelMACsT(total, macsPerItem, 0, fn)
}

func parallelMACsT(total, macsPerItem, maxThreads int, fn func(lo, hi int)) {
	const minChunkMACs = 48 * 1024
	if macsPerItem < 1 {
		macsPerItem = 1
	}
	grain := (minChunkMACs + macsPerItem - 1) / macsPerItem
	parallelForT(total, grain, maxThreads, fn)
}

// memThreads returns the cached number of threads to use for memory
// (rather than compute) bound work, scaled down from threadCount by SMT
// width.
func memThreads() int { return memThreadsCached }

var memThreadsCached = func() int {
	n := threadCount() / smtWidth()
	if n < 1 {
		n = 1
	}
	return n
}()
