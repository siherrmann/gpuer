package chunkstore

import (
	"sort"
	"time"

	"github.com/siherrmann/gpuer/storage/seglog"
)

// maintain enforces the disk budget by evicting the lowest-scoring leaf chunks,
// then compacts sealed segments whose live fraction fell below 50%. It runs on
// the write-behind goroutine after each job, so it never delays a load.
func (s *Store) maintain() {
	s.maintMu.Lock()
	defer s.maintMu.Unlock()
	if s.cfg.MaxDiskBytes > 0 {
		s.evictToBudget()
	}
	s.compact(0.5)
}

// Evict removes chunk k (and its state record) from the store.
func (s *Store) evict(e *Entry) {
	if s.ix.del(e.Key) == nil {
		return
	}
	s.log.Free(e.Loc)
	if e.Flags&flagState != 0 {
		s.log.Free(e.StateLoc)
	}
	s.host.forget(e.Key)
	s.st.evicted.Add(1)
}

// evictToBudget evicts until the live bytes are at most 95% of MaxDiskBytes.
// Candidates are leaves of the chunk chains (a chunk whose descendants are still
// stored must stay: a prefix lookup walks the chain from the start, so removing
// a middle chunk would orphan everything after it) that are not pinned, lowest
// score first: hits x prefill FLOPs saved per byte, decayed by age.
func (s *Store) evictToBudget() {
	target := s.cfg.MaxDiskBytes / 100 * 95
	for pass := 0; pass < 64; pass++ {
		live := s.log.Stats().LiveBytes
		if live <= s.cfg.MaxDiskBytes {
			return
		}
		now := time.Now().UnixMilli()
		type cand struct {
			e     *Entry
			score float64
		}
		var cands []cand
		s.ix.mu.RLock()
		for _, e := range s.ix.m {
			if e.children == 0 && e.Flags&flagPinned == 0 {
				cands = append(cands, cand{e, evictScore(e, now, s.cfg.EvictHalfLife)})
			}
		}
		s.ix.mu.RUnlock()
		if len(cands) == 0 {
			return
		}
		sort.Slice(cands, func(i, j int) bool { return cands[i].score < cands[j].score })
		for _, c := range cands {
			s.evict(c.e)
			live -= int64(c.e.Span)
			if live <= target {
				return
			}
		}
	}
}

// Compact rewrites sealed segments with less than threshold live data.
func (s *Store) Compact(threshold float64) (int, error) {
	s.maintMu.Lock()
	defer s.maintMu.Unlock()
	return s.compactErr(threshold)
}

func (s *Store) compact(threshold float64) {
	_, _ = s.compactErr(threshold)
}

func (s *Store) compactErr(threshold float64) (int, error) {
	owner := map[seglog.Loc]ChunkKey{}
	isLive := func(r seglog.Record) bool {
		h, _, err := DecodeHeader(r.Payload)
		if err != nil {
			return false
		}
		if h.Kind == KindState {
			e := s.ix.get(h.Parent)
			if e != nil && e.Flags&flagState != 0 && e.StateLoc == r.Loc {
				owner[r.Loc] = h.Parent
				return true
			}
			return false
		}
		e := s.ix.get(h.Key)
		if e != nil && e.Loc == r.Loc {
			owner[r.Loc] = h.Key
			return true
		}
		return false
	}
	relocate := func(old, nl seglog.Loc) error {
		k, ok := owner[old]
		if !ok {
			return nil
		}
		e := s.ix.get(k)
		if e == nil {
			return nil
		}
		ne := *e
		if e.Loc == old {
			ne.Loc = nl
		} else if e.Flags&flagState != 0 && e.StateLoc == old {
			ne.StateLoc = nl
		}
		s.ix.put(&ne)
		return nil
	}
	n, err := s.log.Compact(threshold, isLive, relocate)
	if n > 0 {
		s.st.compacted.Add(int64(n))
	}
	return n, err
}
