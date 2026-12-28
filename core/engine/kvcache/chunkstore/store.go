package chunkstore

import (
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/seglog"
)

// Config configures a Store.
type Config struct {
	Dir string
	// SegmentBytes is the log segment size (default 1 GiB).
	SegmentBytes int64
	// MaxDiskBytes bounds the live bytes on disk; beyond it the lowest-scoring
	// leaf chunks are evicted (0 = unbounded).
	MaxDiskBytes int64
	// HostBudgetBytes is the host RAM tier (0 disables it).
	HostBudgetBytes int64
	// Direct reads segments unbuffered (O_DIRECT / FILE_FLAG_NO_BUFFERING) so a
	// read is served by the device, not the OS page cache.
	Direct bool
	// Workers is the number of concurrent read workers (default 8).
	Workers int
	// WriteBytesPerSec rate-limits write-behind (0 = unlimited).
	WriteBytesPerSec int64
	// EvictHalfLife is the age half-life of the eviction score (default 24h).
	EvictHalfLife time.Duration
	// Defaults of the admission rule until measured: C_GPU in FLOP/s and B_tier in
	// bytes/s. Zero leaves a number unknown (the rule then admits).
	GPUFlops float64
	DiskBps  float64
	HostBps  float64
	// QueueDepth bounds pending write-behind jobs (default 16); beyond it Put
	// drops the oldest job rather than stall the caller.
	QueueDepth int
	// PinHost, when set, registers host buffers for DMA (backend.AsyncCopier).
	PinHost func(b []byte) error
	// Verify re-reads and checksums every block after write-behind (slow).
	Verify bool
}

// Store is the content-addressed chunk store.
type Store struct {
	cfg  Config
	log  *seglog.Log
	rd   *seglog.Reader
	ix   *index
	perf perf
	host *hostCache
	bufs *bufPool

	// write-behind
	wq      chan *putJob
	wwg     sync.WaitGroup
	pending atomic.Int64
	closed  atomic.Bool
	// foreground loads in flight: write-behind and compaction yield to them
	loadsActive atomic.Int32
	maintMu     sync.Mutex

	st counters
}

type counters struct {
	lookups, lookupTokens          atomic.Int64
	hitTokensDisk, hitTokensHost   atomic.Int64
	hitTokensGPU                   atomic.Int64
	loads, loadErrs                atomic.Int64
	bytesRead, bytesHost, bytesIns atomic.Int64
	loadNanos                      atomic.Int64
	puts, putDup, putDropped       atomic.Int64
	putBytes, writeNanos           atomic.Int64
	evicted, compacted             atomic.Int64
	rejected                       atomic.Int64 // admission said recompute
	corrupt                        atomic.Int64
	recovered                      atomic.Int64
}

// Open opens (creating if needed) the store in cfg.Dir and recovers its index.
func Open(cfg Config) (*Store, error) {
	if cfg.Dir == "" {
		return nil, fmt.Errorf("chunkstore: no directory")
	}
	if cfg.Workers <= 0 {
		cfg.Workers = 8
	}
	if cfg.EvictHalfLife <= 0 {
		cfg.EvictHalfLife = 24 * time.Hour
	}
	if cfg.QueueDepth <= 0 {
		cfg.QueueDepth = 16
	}
	lg, err := seglog.Open(cfg.Dir, seglog.Options{SegmentBytes: cfg.SegmentBytes, Direct: cfg.Direct})
	if err != nil {
		return nil, err
	}
	ix, err := openIndex(cfg.Dir)
	if err != nil {
		_ = lg.Close()
		return nil, err
	}
	s := &Store{cfg: cfg, log: lg, ix: ix}
	s.perf.gpuFlops, s.perf.diskBps, s.perf.hostBps = cfg.GPUFlops, cfg.DiskBps, cfg.HostBps
	s.rd = seglog.NewReader(lg, cfg.Workers, 1)
	s.host = newHostCache(cfg.HostBudgetBytes)
	s.bufs = newBufPool(cfg.PinHost)
	if err := s.recover(); err != nil {
		_ = s.Close()
		return nil, err
	}
	s.wq = make(chan *putJob, cfg.QueueDepth)
	s.wwg.Add(1)
	go s.writer()
	return s, nil
}

// recover reconciles the index with the log: entries whose segment is gone are
// dropped, and records the index does not know (a crash between log append and
// index write, or a lost index) are re-indexed from the log by scanning every
// segment that can contain them. Live-byte accounting is rebuilt from the index.
func (s *Store) recover() error {
	segs := map[uint32]bool{}
	for _, si := range s.log.Segments() {
		segs[si.Seg] = true
	}
	for _, e := range s.ix.all() {
		if !segs[e.Loc.Seg] || (e.Flags&flagState != 0 && !segs[e.StateLoc.Seg]) {
			s.ix.del(e.Key)
		}
	}
	from := uint32(0)
	need := !s.ix.clean
	if len(s.ix.m) == 0 && len(segs) > 0 {
		need = true // no index at all: rebuild from the whole log
	} else if mx, ok := s.ix.maxSegment(); ok {
		from = mx
	}
	if need {
		if err := s.rescan(from); err != nil {
			return err
		}
	}
	s.rebuildLive()
	return nil
}

// rescan walks the log from segment `from` and indexes every record it holds
// that the index does not point at.
func (s *Store) rescan(from uint32) error {
	type stateRec struct {
		key ChunkKey
		loc seglog.Loc
	}
	var states []stateRec
	err := s.log.Scan(func(r seglog.Record) bool {
		if r.Loc.Seg < from {
			return true
		}
		h, _, err := DecodeHeader(r.Payload)
		if err != nil {
			return true
		}
		if h.Kind == KindState {
			states = append(states, stateRec{h.Parent, r.Loc})
			return true
		}
		if old := s.ix.get(h.Key); old != nil && old.Loc == r.Loc {
			return true
		}
		now := time.Now().UnixMilli()
		e := &Entry{Key: h.Key, Parent: h.Parent, Kind: h.Kind, StartPos: intconv.To[uint32](h.StartPos), NTok: intconv.To[uint32](h.NTok),
			RingFrom: intconv.To[int32](h.RingFrom), Loc: r.Loc, Span: intconv.To[uint32](r.Loc.Span(seglog.PageSize)), LastAccess: now, Created: now}
		s.ix.put(e)
		s.st.recovered.Add(1)
		return true
	})
	if err != nil {
		return err
	}
	for _, st := range states {
		if e := s.ix.get(st.key); e != nil && e.Flags&flagState == 0 {
			ne := *e
			ne.Flags |= flagState
			ne.StateLoc = st.loc
			s.ix.put(&ne)
		}
	}
	return nil
}

func (s *Store) rebuildLive() {
	live := map[uint32]int64{}
	for _, e := range s.ix.all() {
		live[e.Loc.Seg] += e.Loc.Span(seglog.PageSize)
		if e.Flags&flagState != 0 {
			live[e.StateLoc.Seg] += e.StateLoc.Span(seglog.PageSize)
		}
	}
	s.log.ResetLive(live)
}

// Flush waits for the write-behind queue to drain and syncs the log and index.
func (s *Store) Flush() error {
	for s.pending.Load() > 0 {
		time.Sleep(time.Millisecond)
	}
	return errors.Join(s.ix.flush(), s.log.Sync())
}

// Close drains write-behind, checkpoints the index and closes the log.
func (s *Store) Close() error {
	if s == nil || !s.closed.CompareAndSwap(false, true) {
		return nil
	}
	if s.wq != nil {
		close(s.wq)
		s.wwg.Wait()
	}
	if s.rd != nil {
		s.rd.Close()
	}
	err := s.log.Sync()
	if e := s.ix.closeClean(); err == nil {
		err = e
	}
	if e := s.log.Close(); err == nil {
		err = e
	}
	return err
}

// ObservePrefill tells the store how long the runner took to prefill n tokens
// starting at startPos, which calibrates C_GPU for the admission rule.
func (s *Store) ObservePrefill(m ModelID, startPos, n int, d time.Duration) {
	s.perf.observePrefill(m.Cost.PrefillFlops(startPos, n), d)
}

// Pin keeps chunk k from being evicted. At TierHost it also keeps its blocks in
// the host tier once loaded; at TierDisk it only exempts it from eviction;
// TierNone unpins.
func (s *Store) Pin(k ChunkKey, t Tier) error {
	e := s.ix.get(k)
	if e == nil {
		return fmt.Errorf("chunkstore: no chunk %s", k)
	}
	ne := *e
	if t == TierNone {
		ne.Flags &^= flagPinned
	} else {
		ne.Flags |= flagPinned
	}
	s.ix.put(&ne)
	s.host.setPinned(k, t == TierHost)
	return nil
}

// ChunkStats is a snapshot of the store counters.
type ChunkStats struct {
	Chunks                       int
	DiskBytes, LiveBytes         int64
	HostBytes                    int64
	Lookups                      int64
	LookupTokens                 int64
	HitTokensDisk, HitTokensHost int64
	HitTokensGPU                 int64
	Loads, LoadErrors            int64
	BytesRead, BytesHost         int64
	BytesInstalled               int64
	LoadSeconds                  float64
	Puts, PutDup, PutDropped     int64
	PutBytes                     int64
	Evicted, Compacted           int64
	AdmissionRejected            int64
	Corrupt, Recovered           int64
	GPUFlops, DiskBps, HostBps   float64
	PendingWrites                int64
}

// Stats returns the counters.
func (s *Store) Stats() ChunkStats {
	ls := s.log.Stats()
	g, d, h := s.perf.snapshot()
	s.ix.mu.RLock()
	n := len(s.ix.m)
	s.ix.mu.RUnlock()
	return ChunkStats{
		Chunks: n, DiskBytes: ls.DiskBytes, LiveBytes: ls.LiveBytes, HostBytes: s.host.bytes(),
		Lookups: s.st.lookups.Load(), LookupTokens: s.st.lookupTokens.Load(),
		HitTokensDisk: s.st.hitTokensDisk.Load(), HitTokensHost: s.st.hitTokensHost.Load(), HitTokensGPU: s.st.hitTokensGPU.Load(),
		Loads: s.st.loads.Load(), LoadErrors: s.st.loadErrs.Load(),
		BytesRead: s.st.bytesRead.Load(), BytesHost: s.st.bytesHost.Load(), BytesInstalled: s.st.bytesIns.Load(),
		LoadSeconds: float64(s.st.loadNanos.Load()) / 1e9,
		Puts:        s.st.puts.Load(), PutDup: s.st.putDup.Load(), PutDropped: s.st.putDropped.Load(), PutBytes: s.st.putBytes.Load(),
		Evicted: s.st.evicted.Load(), Compacted: s.st.compacted.Load(), AdmissionRejected: s.st.rejected.Load(),
		Corrupt: s.st.corrupt.Load(), Recovered: s.st.recovered.Load(),
		GPUFlops: g, DiskBps: d, HostBps: h, PendingWrites: s.pending.Load(),
	}
}

// NoteGPUHit records tokens the runner served from the device tier (its own
// in-memory prefix cache), so the per-tier share reported by Stats is complete.
func (s *Store) NoteGPUHit(tokens int) { s.st.hitTokensGPU.Add(int64(tokens)) }
