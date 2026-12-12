package chunkstore

// PrefixMatch is the result of an exact-prefix lookup.
type PrefixMatch struct {
	// Tokens is how many leading tokens of the query the stored chunks can supply
	// (a multiple of ChunkTokens, resumable: see LookupPrefix).
	Tokens int
	Hits   []ChunkHit
	// Chained is how many chunks of the query were found chained from the start,
	// before the resumability and admission checks cut the match.
	Chained int
	// Rejected is true when the admission rule (recompute beats load) cut the match.
	Rejected bool
}

// LookupPrefix finds the longest stored exact prefix of toks that can be reused.
// At most maxTokens tokens are considered (callers pass len(toks)-1: the last
// prompt token is decoded, not prefilled). The match is the longest run of chunks
// chained from position 0 such that
//
//   - every chunk passes the admission rule (loading is cheaper than recomputing),
//   - the sliding-window ring layers hold the window the resume position attends
//     to (a chunk stored long after its prefill lost its ring data), and
//   - for a hybrid model, the last chunk carries a recurrent-state checkpoint
//     (the recurrent state cannot be cut back to an arbitrary position).
func (s *Store) LookupPrefix(m ModelID, toks []int32, maxTokens int) PrefixMatch {
	s.st.lookups.Add(1)
	limit := len(toks)
	if maxTokens >= 0 && maxTokens < limit {
		limit = maxTokens
	}
	s.st.lookupTokens.Add(int64(limit))
	nc := limit / ChunkTokens
	var pm PrefixMatch
	if nc == 0 || m.Geom == nil {
		return pm
	}
	keys := PrefixKeys(m.FP, toks[:nc*ChunkTokens])
	var chain []*Entry
	for i, k := range keys {
		e := s.ix.get(k)
		if e == nil || e.Kind != KindPrefix || int(e.StartPos) != i*ChunkTokens || int(e.NTok) != ChunkTokens {
			break
		}
		chain = append(chain, e)
	}
	pm.Chained = len(chain)
	// Admission: truncate at the first chunk that is cheaper to recompute.
	hits := make([]ChunkHit, 0, len(chain))
	for i, e := range chain {
		h := s.hitOf(m, e, i*ChunkTokens, i*ChunkTokens)
		if !h.Admit {
			pm.Rejected = true
			s.st.rejected.Add(1)
			break
		}
		hits = append(hits, h)
	}
	chain = chain[:len(hits)]
	// Resumability: the longest n <= len(chain) chunks whose ring windows and
	// state checkpoint are present.
	for n := len(chain); n > 0; n-- {
		if s.resumable(m, chain, n) {
			pm.Tokens = n * ChunkTokens
			pm.Hits = hits[:n]
			return pm
		}
	}
	return pm
}

// resumable reports whether the first n chunks of chain can be resumed from.
func (s *Store) resumable(m ModelID, chain []*Entry, n int) bool {
	if m.Hybrid && chain[n-1].Flags&flagState == 0 {
		return false
	}
	w := m.Geom.MaxWindow()
	if w == 0 {
		return true
	}
	pos := n * ChunkTokens
	for i := 0; i < n; i++ {
		start := i * ChunkTokens
		end := start + ChunkTokens
		if end <= pos-w {
			continue // this chunk lies wholly outside every ring window
		}
		need := max(start, pos-w)
		if int(chain[i].RingFrom) > need {
			return false
		}
	}
	return true
}

func (s *Store) hitOf(m ModelID, e *Entry, queryStart, destPos int) ChunkHit {
	tier := TierDisk
	if res := s.host.resident(e.Key); res > 0 && res >= m.Geom.NumKVLayers()/2 {
		tier = TierHost
	}
	flops := m.Cost.PrefillFlops(destPos, int(e.NTok))
	return ChunkHit{
		Key: e.Key, Kind: e.Kind, Start: queryStart, Tokens: int(e.NTok), StoredStart: int(e.StartPos),
		Tier: tier, Bytes: int64(e.Span), HasState: e.Flags&flagState != 0,
		Admit: s.perf.Admit(tier, int64(e.Span), flops), entry: e,
	}
}

// LookupFree finds stored free chunks for the given spans of toks (spans nil:
// content-defined chunking with the default parameters). A hit means the span's
// tokens were stored as a standalone chunk and can be loaded at the span start
// with a RoPE shift and seam repair.
func (s *Store) LookupFree(m ModelID, toks []int32, spans [][2]int) []ChunkHit {
	if spans == nil {
		spans = Split(toks, DefaultCDC, nil)
	}
	var out []ChunkHit
	for _, sp := range spans {
		if sp[1] <= sp[0] || sp[1] > len(toks) {
			continue
		}
		k := FreeKey(m.FP, toks[sp[0]:sp[1]])
		e := s.ix.get(k)
		if e == nil || e.Kind != KindFree || int(e.NTok) != sp[1]-sp[0] {
			continue
		}
		out = append(out, s.hitOf(m, e, sp[0], sp[0]))
	}
	return out
}

// Lookup is the spec entry point: the longest exact prefix plus, for ModeFree,
// free-chunk matches inside the remaining prompt.
func (s *Store) Lookup(m ModelID, toks []int32, mode ReuseMode) []ChunkHit {
	var hits []ChunkHit
	covered := 0
	if mode&ModeExact != 0 {
		pm := s.LookupPrefix(m, toks, len(toks)-1)
		hits, covered = pm.Hits, pm.Tokens
	}
	if mode&ModeFree != 0 && m.RopeFor != nil {
		for _, h := range s.LookupFree(m, toks, nil) {
			if h.Start >= covered {
				hits = append(hits, h)
			}
		}
	}
	return hits
}
