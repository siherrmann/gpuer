package seglog

import (
	"errors"
	"sync"
)

// Result is the outcome of one asynchronous read.
type Result struct {
	Loc     Loc
	Kind    uint8
	Payload []byte
	Err     error
}

// Priority classes, highest first. The storage-as-compute design rate-limits
// background traffic because it can halve foreground throughput.
const (
	PrioForeground  = iota // loads for running requests
	PrioStateGraph         // background page reads of derived state (historic name: the state graph is gone)
	PrioDraft              // draft-index reads
	PrioWriteBehind        // write-behind verification / reads
	PrioCompaction         // compaction reads
	numPrio
)

var errReaderClosed = errors.New("seglog: reader closed")

// Reader is a pool of goroutine workers serving positioned reads in priority
// order. It stands in for an io_uring submission queue on platforms without one:
// many reads in flight, foreground work first, background classes capped.
type Reader struct {
	log     *Log
	mu      sync.Mutex
	cond    *sync.Cond
	queues  [numPrio][]*job
	running [numPrio]int
	caps    [numPrio]int // max concurrent workers per class (0 = unlimited)
	closed  bool
	wg      sync.WaitGroup
}

type job struct {
	loc    Loc
	off, n int
	ranged bool
	prio   int
	done   chan Result
}

// NewReader starts workers goroutines reading from log. bgCap bounds how many
// of them may serve the write-behind and compaction classes at once.
func NewReader(l *Log, workers, bgCap int) *Reader {
	if workers < 1 {
		workers = 4
	}
	if bgCap < 1 {
		bgCap = 1
	}
	r := &Reader{log: l}
	r.cond = sync.NewCond(&r.mu)
	r.caps[PrioWriteBehind], r.caps[PrioCompaction] = bgCap, bgCap
	for i := 0; i < workers; i++ {
		r.wg.Add(1)
		go r.worker()
	}
	return r
}

// Read queues a read of the whole record at loc.
func (r *Reader) Read(loc Loc, prio int) <-chan Result {
	return r.enqueue(&job{loc: loc, prio: clampPrio(prio)})
}

// ReadRange queues a read of n payload bytes at payload offset off.
func (r *Reader) ReadRange(loc Loc, off, n, prio int) <-chan Result {
	return r.enqueue(&job{loc: loc, off: off, n: n, ranged: true, prio: clampPrio(prio)})
}

func clampPrio(p int) int {
	if p < 0 {
		return 0
	}
	if p >= numPrio {
		return numPrio - 1
	}
	return p
}

func (r *Reader) enqueue(j *job) <-chan Result {
	j.done = make(chan Result, 1)
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		j.done <- Result{Loc: j.loc, Err: errReaderClosed}
		return j.done
	}
	r.queues[j.prio] = append(r.queues[j.prio], j)
	r.mu.Unlock()
	r.cond.Signal()
	return j.done
}

func (r *Reader) next() *job {
	for p := 0; p < numPrio; p++ {
		if len(r.queues[p]) == 0 {
			continue
		}
		if c := r.caps[p]; c > 0 && r.running[p] >= c {
			continue
		}
		j := r.queues[p][0]
		r.queues[p] = r.queues[p][1:]
		r.running[p]++
		return j
	}
	return nil
}

func (r *Reader) worker() {
	defer r.wg.Done()
	for {
		r.mu.Lock()
		var j *job
		for {
			if j = r.next(); j != nil {
				break
			}
			if r.closed {
				r.mu.Unlock()
				return
			}
			r.cond.Wait()
		}
		r.mu.Unlock()
		res := Result{Loc: j.loc}
		if j.ranged {
			res.Payload, res.Err = r.log.ReadRange(j.loc, j.off, j.n)
		} else {
			res.Payload, res.Kind, res.Err = r.log.Read(j.loc)
		}
		j.done <- res
		r.mu.Lock()
		r.running[j.prio]--
		r.mu.Unlock()
		r.cond.Broadcast()
	}
}

// Close stops the workers once the queued reads have finished.
func (r *Reader) Close() {
	r.mu.Lock()
	r.closed = true
	r.mu.Unlock()
	r.cond.Broadcast()
	r.wg.Wait()
}
