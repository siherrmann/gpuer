package draftindex

import (
	"github.com/siherrmann/gpuer/storage/seglog"
)

// persist writes seg to the data log and, when it is larger than the RAM limit,
// drops its in-memory stream and array.
func (st *store) persist(seg *Segment) error {
	if st.data == nil {
		return nil
	}
	var err error
	if seg.loc.Tok, err = st.data.Append(kindTok, u32Bytes(seg.tok)); err != nil {
		return err
	}
	if seg.loc.SA, err = st.data.Append(kindSA, u32Bytes(seg.sa)); err != nil {
		return err
	}
	if seg.loc.Samp, err = st.data.Append(kindSamp, seg.encodeSamples()); err != nil {
		return err
	}
	if err = st.data.Sync(); err != nil {
		return err
	}
	seg.log, seg.pc = st.data, st.pc
	if seg.N > st.opts.RAMSegmentTokens {
		seg.tok, seg.sa = nil, nil
	}
	return nil
}

// add builds, persists and publishes a segment over stream for tenant.
func (st *store) add(tenant string, stream []uint32, level int) (*Segment, error) {
	if len(stream) == 0 {
		return nil, nil
	}
	if stream[len(stream)-1] != Sep {
		stream = append(stream[:len(stream):len(stream)], Sep)
	}
	seg := BuildSegment(stream)
	st.builtTokens.Add(int64(len(stream)))
	seg.Tenant, seg.Level = tenant, level
	st.mu.Lock()
	defer st.mu.Unlock()
	seg.ID = st.nextID
	st.nextID++
	if err := st.persist(seg); err != nil {
		return nil, err
	}
	st.segs[tenant] = append(st.segs[tenant], seg)
	if err := st.writeManifestLocked(); err != nil {
		return nil, err
	}
	st.flushes.Add(1)
	return seg, nil
}

func (st *store) snapshot(tenant string) []*Segment {
	st.mu.RLock()
	defer st.mu.RUnlock()
	return st.segs[tenant]
}

// stream returns the whole token stream of seg.
func (st *store) stream(seg *Segment) ([]uint32, error) {
	if seg.tok != nil {
		return seg.tok, nil
	}
	seg.mu.RLock()
	loc := seg.loc.Tok
	seg.mu.RUnlock()
	b, _, err := st.data.Read(loc)
	if err != nil {
		return nil, err
	}
	return append([]uint32(nil), bytesU32(b)...), nil
}

// mergeOnce merges the oldest Fanout segments of one level of tenant into one
// segment of the next level. It reports whether a merge happened.
func (st *store) mergeOnce(tenant string) (bool, error) {
	segs := st.snapshot(tenant)
	byLevel := map[int][]*Segment{}
	for _, s := range segs {
		byLevel[s.Level] = append(byLevel[s.Level], s)
	}
	lv := -1
	for l, g := range byLevel {
		if len(g) >= st.opts.Fanout && (lv < 0 || l < lv) {
			lv = l
		}
	}
	if lv < 0 {
		return false, nil
	}
	group := byLevel[lv][:st.opts.Fanout]
	total := 0
	for _, s := range group {
		total += s.N
	}
	merged := make([]uint32, 0, total)
	for _, s := range group {
		tk, err := st.stream(s)
		if err != nil {
			return false, err
		}
		merged = append(merged, tk...)
	}
	seg := BuildSegment(merged)
	st.builtTokens.Add(int64(len(merged)))
	seg.Tenant, seg.Level = tenant, lv+1
	st.mu.Lock()
	defer st.mu.Unlock()
	seg.ID = st.nextID
	st.nextID++
	if err := st.persist(seg); err != nil {
		return false, err
	}
	gone := map[uint64]bool{}
	for _, s := range group {
		gone[s.ID] = true
	}
	var out []*Segment
	inserted := false
	for _, s := range st.segs[tenant] {
		if gone[s.ID] {
			if !inserted {
				out = append(out, seg)
				inserted = true
			}
			continue
		}
		out = append(out, s)
	}
	st.segs[tenant] = out
	if err := st.writeManifestLocked(); err != nil {
		return false, err
	}
	if st.data != nil {
		for _, s := range group {
			s.mu.RLock()
			for _, l := range []seglog.Loc{s.loc.Tok, s.loc.SA, s.loc.Samp} {
				st.data.Free(l)
			}
			s.mu.RUnlock()
			st.pc.dropSegment(s)
		}
	}
	st.merges.Add(1)
	return true, nil
}

// compact rewrites data-log segments that are mostly dead.
func (st *store) compact() (int, error) {
	if st.data == nil {
		return 0, nil
	}
	st.mu.Lock()
	defer st.mu.Unlock()
	liveLoc := map[seglog.Loc]*Segment{}
	for _, g := range st.segs {
		for _, s := range g {
			for _, l := range []seglog.Loc{s.loc.Tok, s.loc.SA, s.loc.Samp} {
				liveLoc[l] = s
			}
		}
	}
	n, err := st.data.Compact(0.5, func(r seglog.Record) bool { _, ok := liveLoc[r.Loc]; return ok },
		func(old, nw seglog.Loc) error {
			s := liveLoc[old]
			s.mu.Lock()
			switch old {
			case s.loc.Tok:
				s.loc.Tok = nw
			case s.loc.SA:
				s.loc.SA = nw
			case s.loc.Samp:
				s.loc.Samp = nw
			}
			s.mu.Unlock()
			return nil
		})
	if n > 0 && err == nil {
		err = st.writeManifestLocked()
		st.compactions.Add(int64(n))
	}
	return n, err
}

func (st *store) close() error {
	var first error
	if st.data != nil {
		if err := st.data.Close(); err != nil {
			first = err
		}
	}
	if st.meta != nil {
		if err := st.meta.Close(); err != nil && first == nil {
			first = err
		}
	}
	return first
}

func (st *store) diskBytes() (n int64) {
	if st.data != nil {
		n += st.data.Stats().DiskBytes
	}
	return
}
