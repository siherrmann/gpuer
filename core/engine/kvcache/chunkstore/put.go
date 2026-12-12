package chunkstore

import (
	"fmt"
)

// PutOpts tune Put.
type PutOpts struct {
	// Written is how many positions the sequence had written when the KV was
	// captured (0 = span.End). A sliding-window ring layer holds only the last
	// Stride of them, so chunks older than that are stored without ring layers
	// (the load side checks the window it needs is present).
	Written int
	// State is the recurrent-state checkpoint at span.End of a hybrid model
	// (DeltaNet state + conv history); it makes the last chunk a resume point.
	State []byte
	// Sync waits until the chunks are on disk and indexed.
	Sync bool
}

type putJob struct {
	m       ModelID
	kind    ChunkKind
	keys    []ChunkKey // chunk keys, all chunks of the prefix (exact) or one (free)
	chunks  []putChunk
	stage   [][2][][]byte // [layer][plane][head] position-major staging
	stage0  []int         // first staged position per layer
	toks    []int32
	state   []byte
	rf      int
	tokBase int // position of toks[0] (free chunks: where the chunk was computed)
	done    chan error
}

type putChunk struct {
	idx   int // index into keys
	start int
	n     int
}

// Put captures the KV of a token span and stores it as chunks, asynchronously
// (write-behind): the device reads happen here, in the calling goroutine, so
// the pool may be reused as soon as Put returns, while checksumming, the log
// append and the index update run off the critical path.
//
// For KindPrefix, toks is the whole sequence prefix up to span.End and the span
// must be aligned to ChunkTokens; chunks already stored are skipped. For
// KindFree, toks is the chunk own tokens, computed standalone, and span is the
// positions they occupied when computed ({0, len(toks)} or, behind a lead such as a
// BOS token whose KV is not stored, {lead, lead+len(toks)}): a load at position s
// rotates K by s - span.Start.
func (s *Store) Put(m ModelID, toks []int32, kv KVReader, span Span, kind ChunkKind, opts PutOpts) error {
	if s.closed.Load() {
		return fmt.Errorf("chunkstore: closed")
	}
	if err := m.Geom.Validate(); err != nil {
		return err
	}
	g := m.Geom
	job := &putJob{m: m, kind: kind, state: opts.State}
	written := opts.Written
	if written <= 0 {
		written = span.End
	}
	rf := 0
	if r := g.MinRing(); r > 0 && written > r {
		rf = written - r
	}
	job.rf = rf
	switch kind {
	case KindPrefix:
		if span.Start%ChunkTokens != 0 || span.End%ChunkTokens != 0 || span.End <= span.Start || span.End > len(toks) {
			return fmt.Errorf("chunkstore: prefix span [%d,%d) must be chunk aligned and inside %d tokens", span.Start, span.End, len(toks))
		}
		job.keys = PrefixKeys(m.FP, toks[:span.End])
		for i := span.Start / ChunkTokens; i < span.End/ChunkTokens; i++ {
			start := i * ChunkTokens
			e := s.ix.get(job.keys[i])
			needState := len(opts.State) > 0 && i == span.End/ChunkTokens-1
			if e != nil && int(e.RingFrom) <= rfFor(g, rf) && (!needState || e.Flags&flagState != 0) {
				s.st.putDup.Add(1)
				continue
			}
			job.chunks = append(job.chunks, putChunk{idx: i, start: start, n: ChunkTokens})
		}
		job.toks = toks[:span.End]
	case KindFree:
		if span.Start < 0 || span.End-span.Start != len(toks) || len(toks) == 0 {
			return fmt.Errorf("chunkstore: free chunk span [%d,%d) must cover its %d tokens", span.Start, span.End, len(toks))
		}
		k := FreeKey(m.FP, toks)
		if e := s.ix.get(k); e != nil && int(e.RingFrom) <= rfFor(g, rf) {
			s.st.putDup.Add(1)
			return nil
		}
		job.keys = []ChunkKey{k}
		job.chunks = []putChunk{{idx: 0, start: span.Start, n: len(toks)}}
		job.toks, job.tokBase = toks, span.Start
	default:
		return fmt.Errorf("chunkstore: bad chunk kind %d", kind)
	}
	if len(job.chunks) == 0 {
		return nil
	}
	lo, hi := job.chunks[0].start, span.End
	if err := s.stageKV(job, kv, lo, hi); err != nil {
		return err
	}
	if opts.Sync {
		job.done = make(chan error, 1)
	}
	s.enqueue(job)
	if opts.Sync {
		return <-job.done
	}
	return nil
}

// rfFor is the RingFrom a chunk is stored with: 0 without ring layers.
func rfFor(g *Geometry, rf int) int {
	if !g.HasRing() {
		return 0
	}
	return rf
}
