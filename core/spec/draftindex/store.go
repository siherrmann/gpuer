package draftindex

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"path/filepath"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/seglog"
)

const kindManifest uint8 = 10

type mseg struct {
	ID     uint64
	Tenant string
	Level  int
	N      int
	Tok    seglog.Loc
	SA     seglog.Loc
	Samp   seglog.Loc
}

type manifest struct {
	Version  int
	NextID   uint64
	Segments []mseg
}

// store is the cold tier: LSM-organised immutable suffix-array segments, per
// tenant, persisted through seglog (data log for streams and arrays, meta log
// for the manifest). With no directory the segments live in RAM only.
type store struct {
	opts Options
	data *seglog.Log
	meta *seglog.Log
	pc   *pageCache

	mu     sync.RWMutex // guards segs, nextID and manifest writes
	segs   map[string][]*Segment
	nextID uint64

	flushes, merges, compactions atomic.Int64
	corrupt                      atomic.Int64
	builtTokens                  atomic.Int64
}

func openStore(opts Options) (*store, error) {
	st := &store{opts: opts, segs: map[string][]*Segment{}, nextID: 1}
	if opts.Dir == "" {
		return st, nil
	}
	var err error
	lo := seglog.Options{SegmentBytes: opts.SegmentBytes, Direct: opts.Direct}
	if st.data, err = seglog.Open(filepath.Join(opts.Dir, "data"), lo); err != nil {
		return nil, err
	}
	if st.meta, err = seglog.Open(filepath.Join(opts.Dir, "meta"), seglog.Options{SegmentBytes: 64 << 20, Align: 512}); err != nil {
		_ = st.data.Close()
		return nil, err
	}
	st.pc = newPageCache(opts.PageCachePages)
	var last *manifest
	_ = st.meta.Scan(func(r seglog.Record) bool {
		if r.Kind != kindManifest {
			return true
		}
		var m manifest
		if json.Unmarshal(r.Payload, &m) == nil && m.Version == 1 {
			last = &m
		}
		return true
	})
	if last == nil {
		return st, nil
	}
	st.nextID = last.NextID
	dropped := false
	live := map[uint32]int64{}
	for _, ms := range last.Segments {
		seg, err := st.loadSegment(ms)
		if err != nil {
			st.corrupt.Add(1)
			dropped = true
			continue
		}
		st.segs[ms.Tenant] = append(st.segs[ms.Tenant], seg)
		for _, l := range []seglog.Loc{ms.Tok, ms.SA, ms.Samp} {
			live[l.Seg] += l.Span(seglog.PageSize)
		}
	}
	st.data.ResetLive(live)
	if dropped {
		st.mu.Lock()
		err = st.writeManifestLocked()
		st.mu.Unlock()
		if err != nil {
			return nil, err
		}
	}
	return st, nil
}

func (st *store) loadSegment(ms mseg) (*Segment, error) {
	seg := &Segment{ID: ms.ID, Tenant: ms.Tenant, Level: ms.Level, N: ms.N, log: st.data, pc: st.pc,
		loc: segLocs{Tok: ms.Tok, SA: ms.SA, Samp: ms.Samp}}
	if int(ms.Tok.Len) != ms.N*4 || int(ms.SA.Len) != ms.N*4 {
		return nil, fmt.Errorf("segment %d: record sizes disagree with N", ms.ID)
	}
	sb, _, err := st.data.Read(ms.Samp)
	if err != nil {
		return nil, err
	}
	if err := seg.decodeSamples(sb); err != nil {
		return nil, err
	}
	if ms.N <= st.opts.RAMSegmentTokens {
		tb, _, err := st.data.Read(ms.Tok)
		if err != nil {
			return nil, err
		}
		ab, _, err := st.data.Read(ms.SA)
		if err != nil {
			return nil, err
		}
		seg.tok = append([]uint32(nil), bytesU32(tb)...)
		seg.sa = append([]uint32(nil), bytesU32(ab)...)
	} else {
		// Check the first bytes of each record so a destroyed record is noticed now.
		if _, err := st.data.ReadRange(ms.Tok, 0, min(8, int(ms.Tok.Len))); err != nil {
			return nil, err
		}
		if _, err := st.data.ReadRange(ms.SA, 0, min(8, int(ms.SA.Len))); err != nil {
			return nil, err
		}
	}
	return seg, nil
}

func (s *Segment) encodeSamples() []byte {
	ns := len(s.samLen)
	pad := (4 - ns%4) % 4
	b := make([]byte, 8+ns+pad+len(s.samples)*4)
	binary.LittleEndian.PutUint32(b[0:], intconv.To[uint32](ns))
	binary.LittleEndian.PutUint32(b[4:], intconv.To[uint32](s.N))
	copy(b[8:], s.samLen)
	copy(b[8+ns+pad:], u32Bytes(s.samples))
	return b
}

func (s *Segment) decodeSamples(b []byte) error {
	if len(b) < 8 {
		return fmt.Errorf("short sample record")
	}
	ns := int(binary.LittleEndian.Uint32(b[0:]))
	if int(binary.LittleEndian.Uint32(b[4:])) != s.N || ns != (s.N+sampleEvery-1)/sampleEvery {
		return fmt.Errorf("sample record does not match segment")
	}
	pad := (4 - ns%4) % 4
	if len(b) != 8+ns+pad+ns*sampleKey*4 {
		return fmt.Errorf("sample record has wrong size")
	}
	s.samLen = append([]uint8(nil), b[8:8+ns]...)
	s.samples = append([]uint32(nil), bytesU32(append([]byte(nil), b[8+ns+pad:]...))...)
	return nil
}

func (st *store) writeManifestLocked() error {
	if st.meta == nil {
		return nil
	}
	m := manifest{Version: 1, NextID: st.nextID}
	tenants := make([]string, 0, len(st.segs))
	for t := range st.segs {
		tenants = append(tenants, t)
	}
	sort.Strings(tenants)
	for _, t := range tenants {
		for _, s := range st.segs[t] {
			s.mu.RLock()
			m.Segments = append(m.Segments, mseg{ID: s.ID, Tenant: s.Tenant, Level: s.Level, N: s.N,
				Tok: s.loc.Tok, SA: s.loc.SA, Samp: s.loc.Samp})
			s.mu.RUnlock()
		}
	}
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	if _, err := st.meta.Append(kindManifest, b); err != nil {
		return err
	}
	return st.meta.Sync()
}
