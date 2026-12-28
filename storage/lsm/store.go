// Package lsm is the run/manifest layer of the memory store: immutable runs (directories of files, plus a generic sorted
// run file format with k-way merge), a crash-safe manifest with atomic generation switch, a conditional edit
// (replace runs R by R' only if all of R are still current), reference-counted read snapshots with a lease timeout, and
// garbage collection of obsolete and orphaned runs.
//
// Directory layout (only these names are owned by the package; everything else in Dir is left alone):
//
//	CURRENT                   one line: the name of the current manifest file
//	manifest-<gen>.json       "gpuer-lsm manifest 1 crc=.. len=..\n" + JSON (self-validating)
//	runs/<id>/                one immutable run, written by the caller into tmp/<id>/ and moved here atomically
//	tmp/<id>/                 runs under construction
//
// Commit protocol of a manifest edit (each step is a fault-injection point; the crash tests stop the process before every
// one of them):
//
//  1. write manifest-<gen+1>.json (create, write, fsync file)           - invisible: CURRENT still names gen
//  2. write CURRENT.tmp (create, write, fsync file)
//  3. rename CURRENT.tmp -> CURRENT, retrying transient failures        - the atomic switch
//  4. fsync the directory                                               - the switch is durable
//  5. delete runs that left the manifest (once no snapshot pins them), old manifests
//
// A crash before 3 leaves the old generation; after 4 the new one; in between either, never a mixture. Whatever the crash
// leaves behind (tmp/, runs not in the manifest, newer or older manifest files, CURRENT.tmp) is deleted by Open.
//
// The package imports only the standard library and gpuer/agg.
package lsm

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Errors.
var (
	// ErrConflict: a conditional edit found that a run it wanted to replace is no longer in the current manifest (another
	// writer, e.g. the filler or another worker, changed the run set first). The edit was not applied.
	ErrConflict = errors.New("lsm: a replaced run is no longer in the current manifest")
	// ErrLeaseExpired: the snapshot was held longer than its lease; the runs it pinned may be gone.
	ErrLeaseExpired = errors.New("lsm: snapshot lease expired")
	// ErrNoManifest: the directory holds runs but no readable manifest (refusing to garbage-collect them).
	ErrNoManifest = errors.New("lsm: runs present but no valid manifest")
	// ErrClosed after Close.
	ErrClosed = errors.New("lsm: store closed")
	// ErrDurability: the new generation is installed (CURRENT switched) but the final directory fsync failed, so it may not
	// survive a power loss. The in-memory state is the NEW generation.
	ErrDurability = errors.New("lsm: new generation not known to be durable")
)

// Options configure a Store.
type Options struct {
	FS  FS     // default OSFS
	Dir string // store directory (created)
	// LeaseTimeout bounds how long a Snapshot may pin runs (default 10 minutes; negative: never expires).
	LeaseTimeout time.Duration
	Retry        RetryPolicy
	// KeepManifests is the number of manifest files kept besides the current (default 1: the previous generation).
	KeepManifests int
	Now           func() time.Time    // clock (tests)
	Sleep         func(time.Duration) // backoff sleep (tests)
}

func (o *Options) fill() {
	if o.FS == nil {
		o.FS = OSFS{}
	}
	if o.LeaseTimeout == 0 {
		o.LeaseTimeout = 10 * time.Minute
	}
	if o.KeepManifests <= 0 {
		o.KeepManifests = 1
	}
	if o.Now == nil {
		o.Now = time.Now
	}
	if o.Sleep == nil {
		o.Sleep = time.Sleep
	}
}

// Store is the manifest owner. All methods are safe for concurrent use; manifest edits are serialised by one mutex (the
// "manifest mutex" of the concurrency model: short read-modify-write steps).
type Store struct {
	o  Options
	fs FS

	mu       sync.Mutex
	cur      *Manifest
	nextID   uint64
	prepared map[uint64]bool // runs built and moved to runs/ but not yet in a manifest
	pins     map[uint64]int  // run -> number of live snapshots holding it
	snaps    map[*Snapshot]struct{}
	obsolete map[uint64]bool // runs that left the manifest and await unpinning
	closed   bool

	commits   int
	conflicts int
	retries   atomic.Int64
}

// Stats are counters (backpressure signals, tests).
type Stats struct{ Commits, Conflicts, Retries int }

// Stats returns the counters.
func (s *Store) Stats() Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Stats{s.commits, s.conflicts, int(s.retries.Load())}
}

func (s *Store) path(elem ...string) string { return join(append([]string{s.o.Dir}, elem...)...) }

// RunDir is the directory of run id.
func (s *Store) RunDir(id uint64) string { return s.path("runs", runDirName(id)) }

func runDirName(id uint64) string { return fmt.Sprintf("%08d", id) }

func parseRunDir(n string) (uint64, bool) {
	id, err := strconv.ParseUint(n, 10, 64)
	return id, err == nil && runDirName(id) == n
}

// Open opens (creating if empty) the store in o.Dir, recovers from whatever a crash left and deletes orphans.
func Open(o Options) (*Store, error) {
	o.fill()
	if o.Dir == "" {
		return nil, errors.New("lsm: Options.Dir is empty")
	}
	s := &Store{o: o, fs: o.FS, prepared: map[uint64]bool{}, pins: map[uint64]int{}, snaps: map[*Snapshot]struct{}{}, obsolete: map[uint64]bool{}}
	for _, d := range []string{o.Dir, s.path("runs"), s.path("tmp")} {
		if err := s.fs.MkdirAll(d); err != nil {
			return nil, err
		}
	}
	// directory entries of the store directory itself must be durable before anything refers to them
	for _, d := range []string{filepath.Dir(filepath.Clean(o.Dir)), o.Dir} {
		if err := s.fs.SyncDir(d); err != nil {
			return nil, err
		}
	}
	if err := s.recover(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Store) recover() error {
	ents, err := s.fs.ReadDir(s.o.Dir)
	if err != nil {
		return err
	}
	var gens []uint64
	for _, e := range ents {
		if g, ok := parseManifestName(e.Name); ok && !e.IsDir {
			gens = append(gens, g)
		}
	}
	load := func(name string) *Manifest {
		b, err := ReadFile(s.fs, s.path(name))
		if err != nil {
			return nil
		}
		m, err := decodeManifest(b)
		if err != nil {
			return nil
		}
		return m
	}
	var cur *Manifest
	if b, err := ReadFile(s.fs, s.path("CURRENT")); err == nil {
		name := strings.TrimSpace(string(b))
		if g, ok := parseManifestName(name); ok {
			if m := load(name); m != nil && m.Gen == g {
				cur = m
			}
		}
	}
	if cur == nil { // CURRENT missing or unusable: the newest valid manifest
		for i := len(gens) - 1; i >= 0; i-- { // gens are ascending (ReadDir sorts, zero padded names)
			if m := load(manifestName(gens[i])); m != nil && m.Gen == gens[i] {
				cur = m
				break
			}
		}
	}
	runs, err := s.fs.ReadDir(s.path("runs"))
	if err != nil {
		return err
	}
	if cur == nil {
		if len(runs) > 0 {
			return fmt.Errorf("%w in %s", ErrNoManifest, s.o.Dir)
		}
		cur = &Manifest{Gen: 0, NextID: 1}
		s.nextID = 1
		if len(gens) > 0 {
			cur.Gen = gens[len(gens)-1] // never reuse a gen number a damaged file occupies
		}
		// write the initial generation so that a later crash always finds a manifest
		if err := s.commitLocked(cur.Clone()); err != nil {
			return err
		}
		return nil
	}
	s.cur = cur
	s.nextID = cur.NextID
	// orphan GC: runs not in the manifest, everything in tmp/, stale manifests, CURRENT.tmp
	for _, e := range runs {
		id, ok := parseRunDir(e.Name)
		if ok && id >= s.nextID {
			s.nextID = id + 1
		}
		if ok && e.IsDir && cur.has(id) {
			continue
		}
		_ = s.fs.RemoveAll(s.path("runs", e.Name))
	}
	tmp, _ := s.fs.ReadDir(s.path("tmp"))
	for _, e := range tmp {
		if id, ok := parseRunDir(e.Name); ok && id >= s.nextID {
			s.nextID = id + 1
		}
		_ = s.fs.RemoveAll(s.path("tmp", e.Name))
	}
	_ = s.fs.RemoveAll(s.path("CURRENT.tmp"))
	s.gcManifests()
	for _, d := range []string{s.path("runs"), s.path("tmp"), s.o.Dir} {
		_ = s.fs.SyncDir(d)
	}
	return nil
}

// gcManifests deletes manifest files other than the current one and the KeepManifests newest older ones.
func (s *Store) gcManifests() {
	ents, err := s.fs.ReadDir(s.o.Dir)
	if err != nil {
		return
	}
	kept := 0
	for i := len(ents) - 1; i >= 0; i-- { // newest name first
		g, ok := parseManifestName(ents[i].Name)
		if !ok {
			continue
		}
		switch {
		case g == s.cur.Gen:
		case g < s.cur.Gen && kept < s.o.KeepManifests:
			kept++
		default:
			_ = s.fs.Remove(s.path(ents[i].Name))
		}
	}
}

// Close marks the store closed. Pinned runs stay on disk.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.closed = true
	return nil
}

// Current returns a copy of the current manifest.
func (s *Store) Current() *Manifest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.cur.Clone()
}

// ---------------- run construction ----------------

// Builder is a run under construction in tmp/<id>/. The caller writes the run's files into Dir() with any means (this
// package's RunWriter, page.Writer, plain files), then calls Seal.
type Builder struct {
	s    *Store
	id   uint64
	done bool
}

// NewRun allocates a run id and creates its tmp directory.
func (s *Store) NewRun() (*Builder, error) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return nil, ErrClosed
	}
	id := s.nextID
	s.nextID++
	s.mu.Unlock()
	if err := s.fs.MkdirAll(s.path("tmp", runDirName(id))); err != nil {
		return nil, err
	}
	return &Builder{s: s, id: id}, nil
}

// ID is the run id.
func (b *Builder) ID() uint64 { return b.id }

// Dir is the directory to write the run's files into.
func (b *Builder) Dir() string { return b.s.path("tmp", runDirName(b.id)) }

// Create creates a file of the run.
func (b *Builder) Create(name string) (File, error) { return b.s.fs.Create(join(b.Dir(), name)) }

// Abandon discards the unfinished run.
func (b *Builder) Abandon() {
	if !b.done {
		b.done = true
		_ = b.s.fs.RemoveAll(b.Dir())
	}
}

// Seal makes the run durable and moves it to runs/<id>/: every file in the directory is fsynced, the directory entries are
// synced, the directory is renamed (retrying transient failures) and the parents are synced. r supplies the manifest
// fields (Level, Lo, Hi, Count, Meta); ID, Files and Bytes are filled in. The run is NOT part of any manifest until an
// Edit/Replace adds it; until then it is "prepared" and protected from GC.
func (b *Builder) Seal(r Run) (Run, error) {
	s := b.s
	if b.done {
		return Run{}, errors.New("lsm: builder already sealed or abandoned")
	}
	ents, err := s.fs.ReadDir(b.Dir())
	if err != nil {
		return Run{}, err
	}
	r.ID, r.Files, r.Bytes = b.id, nil, 0
	for _, e := range ents {
		if e.IsDir {
			return Run{}, fmt.Errorf("lsm: run %d: subdirectory %q not supported", b.id, e.Name)
		}
		p := join(b.Dir(), e.Name)
		if err := s.fs.SyncFile(p); err != nil {
			return Run{}, err
		}
		f, err := s.fs.Open(p)
		if err != nil {
			return Run{}, err
		}
		n, err := f.Size()
		_ = f.Close()
		if err != nil {
			return Run{}, err
		}
		r.Files = append(r.Files, e.Name)
		r.Bytes += n
	}
	if err := s.fs.SyncDir(b.Dir()); err != nil {
		return Run{}, err
	}
	s.mu.Lock()
	s.prepared[b.id] = true
	s.mu.Unlock()
	if err := s.rename(b.Dir(), s.RunDir(b.id)); err != nil {
		return Run{}, err
	}
	if err := s.fs.SyncDir(s.path("runs")); err != nil {
		return Run{}, err
	}
	_ = s.fs.SyncDir(s.path("tmp"))
	b.done = true
	return r, nil
}

// Discard deletes prepared runs that were never added to a manifest.
func (s *Store) Discard(ids ...uint64) {
	for _, id := range ids {
		s.mu.Lock()
		inManifest := s.cur.has(id)
		if !inManifest {
			delete(s.prepared, id)
		}
		s.mu.Unlock()
		if !inManifest {
			_ = s.fs.RemoveAll(s.RunDir(id))
		}
	}
}

func (s *Store) rename(oldp, newp string) error {
	return retry(s.o.Retry, func(d time.Duration) { s.retries.Add(1); s.o.Sleep(d) }, func() error { return s.fs.Rename(oldp, newp) })
}

// ---------------- manifest edits ----------------

// Edit applies fn to a copy of the current manifest under the manifest mutex and commits the result as the next
// generation. If fn returns an error, nothing is written and the error is returned. If fn changed neither runs, epoch nor
// extra, nothing is written. Runs that fn added must have been sealed (Builder.Seal); runs it removed become obsolete.
func (s *Store) Edit(fn func(m *Manifest) error) (*Manifest, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, ErrClosed
	}
	m := s.cur.Clone()
	if err := fn(m); err != nil {
		return nil, err
	}
	m.normalize()
	seen := map[uint64]bool{}
	for _, r := range m.Runs {
		if seen[r.ID] {
			return nil, fmt.Errorf("lsm: run %d twice in the new manifest", r.ID)
		}
		seen[r.ID] = true
		if !s.cur.has(r.ID) && !s.prepared[r.ID] {
			return nil, fmt.Errorf("lsm: run %d was not sealed with Builder.Seal", r.ID)
		}
		if r.ID >= m.NextID {
			m.NextID = r.ID + 1
		}
	}
	if m.equalState(s.cur) {
		return s.cur.Clone(), nil
	}
	if err := s.commitLocked(m); err != nil && !errors.Is(err, ErrDurability) {
		return nil, err
	} else if err != nil {
		return s.cur.Clone(), err
	}
	return s.cur.Clone(), nil
}

// Replace is the worker's edit: remove the runs old and add the sealed runs add in one generation, but only if ALL of
// old are still in the current manifest; otherwise it returns ErrConflict, applies nothing and discards add (the worker
// result is dropped and the work re-planned). mut, if non-nil, may additionally change Epoch/Extra under the same
// condition.
func (s *Store) Replace(old []uint64, add []Run, mut func(m *Manifest)) (*Manifest, error) {
	m, err := s.Edit(func(m *Manifest) error {
		for _, id := range old {
			if !m.has(id) {
				return fmt.Errorf("%w: run %d", ErrConflict, id)
			}
		}
		drop := map[uint64]bool{}
		for _, id := range old {
			drop[id] = true
		}
		runs := m.Runs[:0]
		for _, r := range m.Runs {
			if !drop[r.ID] {
				runs = append(runs, r)
			}
		}
		m.Runs = append(runs, add...)
		if mut != nil {
			mut(m)
		}
		return nil
	})
	if errors.Is(err, ErrConflict) {
		s.mu.Lock()
		s.conflicts++
		s.mu.Unlock()
		ids := make([]uint64, len(add))
		for i, r := range add {
			ids[i] = r.ID
		}
		s.Discard(ids...)
	}
	return m, err
}

// commitLocked writes gen+1 and switches CURRENT. s.mu held (or Open, single-threaded).
func (s *Store) commitLocked(m *Manifest) error {
	m.Gen++
	if m.NextID < s.nextID {
		m.NextID = s.nextID
	}
	body, err := encodeManifest(m)
	if err != nil {
		return err
	}
	mname := manifestName(m.Gen)
	// 1. the manifest file (create truncates a leftover of an earlier failed attempt)
	if err := WriteFileSync(s.fs, s.path(mname), body); err != nil {
		return err
	}
	// 2. CURRENT.tmp
	if err := WriteFileSync(s.fs, s.path("CURRENT.tmp"), []byte(mname+"\n")); err != nil {
		return err
	}
	// make the manifest's directory entry durable BEFORE the switch (otherwise CURRENT could name a vanished file)
	if err := s.fs.SyncDir(s.o.Dir); err != nil {
		return err
	}
	// 3. the atomic switch
	if err := s.rename(s.path("CURRENT.tmp"), s.path("CURRENT")); err != nil {
		return err
	}
	// installed: from here on the new generation is the truth in memory, whatever happens to the sync
	old := s.cur
	s.cur = m.Clone()
	s.commits++
	for _, r := range m.Runs {
		delete(s.prepared, r.ID)
	}
	if old != nil {
		for _, r := range old.Runs {
			if !m.has(r.ID) {
				s.obsolete[r.ID] = true
			}
		}
	}
	// 4. durability of the switch
	derr := s.fs.SyncDir(s.o.Dir)
	// 5. cleanup (best effort; Open repeats it after a crash)
	s.gcLocked()
	s.gcManifests()
	if derr != nil {
		return fmt.Errorf("%w: %v", ErrDurability, derr)
	}
	return nil
}

// ---------------- snapshots, leases, GC ----------------

// Snapshot is a consistent, reference-counted view: the manifest of one generation, with its runs pinned so that GC cannot
// delete them. Release it as soon as the request is served; a snapshot held beyond the lease timeout is expired by GC (its
// pins are dropped; reads on it may fail) so that a stuck reader cannot pin disk space forever.
type Snapshot struct {
	s        *Store
	M        *Manifest // read-only
	deadline time.Time
	done     bool
	expired  bool
}

// Acquire pins the current generation.
func (s *Store) Acquire() (*Snapshot, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, ErrClosed
	}
	sn := &Snapshot{s: s, M: s.cur.Clone()}
	if s.o.LeaseTimeout > 0 {
		sn.deadline = s.o.Now().Add(s.o.LeaseTimeout)
	}
	for _, r := range sn.M.Runs {
		s.pins[r.ID]++
	}
	s.snaps[sn] = struct{}{}
	return sn, nil
}

// RunDir is the directory of run id.
func (sn *Snapshot) RunDir(id uint64) string { return sn.s.RunDir(id) }

// Err is nil while the snapshot is valid and ErrLeaseExpired once its lease ran out (check after reading: a read that
// raced with expiry must be discarded).
func (sn *Snapshot) Err() error {
	sn.s.mu.Lock()
	defer sn.s.mu.Unlock()
	sn.s.expireLocked(sn)
	if sn.expired {
		return ErrLeaseExpired
	}
	return nil
}

// Renew extends the lease by the lease timeout (fails if already expired).
func (sn *Snapshot) Renew() error {
	sn.s.mu.Lock()
	defer sn.s.mu.Unlock()
	sn.s.expireLocked(sn)
	if sn.expired {
		return ErrLeaseExpired
	}
	if sn.s.o.LeaseTimeout > 0 {
		sn.deadline = sn.s.o.Now().Add(sn.s.o.LeaseTimeout)
	}
	return nil
}

// Release drops the pins and lets GC delete obsolete runs. Idempotent.
func (sn *Snapshot) Release() {
	s := sn.s
	s.mu.Lock()
	defer s.mu.Unlock()
	if sn.done {
		return
	}
	s.unpinLocked(sn)
	s.gcLocked()
}

func (s *Store) unpinLocked(sn *Snapshot) {
	if sn.done {
		return
	}
	sn.done = true
	delete(s.snaps, sn)
	for _, r := range sn.M.Runs {
		if s.pins[r.ID]--; s.pins[r.ID] <= 0 {
			delete(s.pins, r.ID)
		}
	}
}

func (s *Store) expireLocked(sn *Snapshot) {
	if !sn.done && !sn.deadline.IsZero() && s.o.Now().After(sn.deadline) {
		sn.expired = true
		s.unpinLocked(sn)
	}
}

// Pinned is the number of live snapshots.
func (s *Store) Pinned() int { s.mu.Lock(); defer s.mu.Unlock(); return len(s.snaps) }

// Obsolete is the number of runs waiting for GC.
func (s *Store) Obsolete() int { s.mu.Lock(); defer s.mu.Unlock(); return len(s.obsolete) }

// GC deletes obsolete runs that no live snapshot pins (expiring snapshots past their lease first). It returns the number
// of runs deleted.
func (s *Store) GC() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.gcLocked()
}

func (s *Store) gcLocked() int {
	for sn := range s.snaps {
		s.expireLocked(sn)
	}
	n := 0
	for id := range s.obsolete {
		if s.pins[id] > 0 || s.cur.has(id) {
			continue
		}
		if err := s.fs.RemoveAll(s.RunDir(id)); err != nil {
			continue // retried by the next GC (e.g. Windows: a file is still open)
		}
		delete(s.obsolete, id)
		n++
	}
	return n
}

// Extra helpers for callers that keep typed state in Manifest.Extra.

// SetExtra marshals v into m.Extra.
func (m *Manifest) SetExtra(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	m.Extra = b
	return nil
}

// GetExtra unmarshals m.Extra into v (no-op when empty).
func (m *Manifest) GetExtra(v any) error {
	if len(m.Extra) == 0 {
		return nil
	}
	return json.Unmarshal(m.Extra, v)
}

var _ = fs.ErrNotExist
