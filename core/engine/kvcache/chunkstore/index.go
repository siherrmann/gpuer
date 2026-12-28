package chunkstore

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/siherrmann/gpuer/core/intconv"
	"github.com/siherrmann/gpuer/storage/seglog"
)

// Entry is what the in-RAM index keeps about one chunk: where it is, how big,
// how often it was used. Everything but Hits/LastAccess is immutable.
type Entry struct {
	Key, Parent ChunkKey
	Kind        uint8
	Flags       uint8 // flagPinned, flagState
	StartPos    uint32
	NTok        uint32
	RingFrom    int32 // absolute first position ring layers hold
	Loc         seglog.Loc
	StateLoc    seglog.Loc // recurrent-state checkpoint record (hybrid), valid when flagState
	Span        uint32     // on-disk bytes of the record
	Hits        uint32
	LastAccess  int64   // unix milliseconds
	Created     int64   // unix milliseconds
	Flops       float32 // prefill FLOPs this chunk saves when hit (eviction score input)
	children    int     // runtime: indexed entries whose Parent is this key
}

const (
	flagPinned uint8 = 1 << iota
	flagState
)

const entrySize = 138

func putLoc(b []byte, l seglog.Loc) {
	binary.LittleEndian.PutUint32(b[0:], l.Seg)
	binary.LittleEndian.PutUint64(b[4:], l.Off)
	binary.LittleEndian.PutUint32(b[12:], l.Len)
}

func getLoc(b []byte) seglog.Loc {
	return seglog.Loc{Seg: binary.LittleEndian.Uint32(b[0:]), Off: binary.LittleEndian.Uint64(b[4:]), Len: binary.LittleEndian.Uint32(b[12:])}
}

func (e *Entry) marshal() []byte {
	b := make([]byte, entrySize)
	le := binary.LittleEndian
	copy(b[0:], e.Key[:])
	copy(b[32:], e.Parent[:])
	b[64], b[65] = e.Kind, e.Flags
	le.PutUint32(b[66:], e.StartPos)
	le.PutUint32(b[70:], e.NTok)
	le.PutUint32(b[74:], uint32(e.RingFrom))
	putLoc(b[78:], e.Loc)
	putLoc(b[94:], e.StateLoc)
	le.PutUint32(b[110:], e.Span)
	le.PutUint32(b[114:], e.Hits)
	le.PutUint64(b[118:], uint64(e.LastAccess))
	le.PutUint64(b[126:], uint64(e.Created))
	le.PutUint32(b[134:], mathFloat32bits(e.Flops))
	return b
}

func unmarshalEntry(b []byte) (*Entry, error) {
	if len(b) < entrySize {
		return nil, fmt.Errorf("chunkstore: short index entry")
	}
	le := binary.LittleEndian
	e := &Entry{}
	copy(e.Key[:], b[0:32])
	copy(e.Parent[:], b[32:64])
	e.Kind, e.Flags = b[64], b[65]
	e.StartPos = le.Uint32(b[66:])
	e.NTok = le.Uint32(b[70:])
	e.RingFrom = int32(le.Uint32(b[74:]))
	e.Loc = getLoc(b[78:])
	e.StateLoc = getLoc(b[94:])
	e.Span = le.Uint32(b[110:])
	e.Hits = le.Uint32(b[114:])
	e.LastAccess = int64(le.Uint64(b[118:]))
	e.Created = int64(le.Uint64(b[126:]))
	e.Flops = mathFloat32frombits(le.Uint32(b[134:]))
	return e, nil
}

// WAL operations.
const (
	opPut   byte = 1
	opDel   byte = 2
	opTouch byte = 3 // key + hits + lastAccess
	opClean byte = 4 // clean shutdown marker
	opOpen  byte = 5 // process opened the index (clears the clean marker)
)

const (
	snapMagic     = 0x31585843 // "CXX1"
	snapName      = "index.snap"
	walName       = "index.wal"
	walCheckpoint = 50000 // WAL records before the index is folded into a new snapshot
)

// index is the key -> Entry map, in RAM, persisted as an ordered snapshot file
// plus a write-ahead log of changes (a one-level LSM: the memtable is the map,
// the run is the sorted snapshot, the WAL covers what is newer). Recovery loads
// the snapshot, replays the WAL and, after an unclean shutdown, rescans the log
// tail for records that were appended but never indexed.
type index struct {
	mu     sync.RWMutex
	m      map[ChunkKey]*Entry
	dir    string
	wal    *os.File
	walBuf *bufio.Writer
	walN   int
	clean  bool // the previous process shut down cleanly
}

func openIndex(dir string) (*index, error) {
	ix := &index{m: map[ChunkKey]*Entry{}, dir: dir}
	if err := ix.loadSnapshot(); err != nil {
		// A broken snapshot is not fatal: the log can rebuild everything.
		ix.m = map[ChunkKey]*Entry{}
		ix.clean = false
		_ = os.Remove(filepath.Join(dir, walName))
		return ix, ix.openWAL()
	}
	ix.clean = ix.replayWAL()
	ix.recount()
	return ix, ix.openWAL()
}

func (ix *index) recount() {
	for _, e := range ix.m {
		e.children = 0
	}
	for _, e := range ix.m {
		if p, ok := ix.m[e.Parent]; ok && !e.Parent.IsZero() {
			p.children++
		}
	}
}

func (ix *index) openWAL() error {
	f, err := os.OpenFile(filepath.Join(ix.dir, walName), os.O_CREATE|os.O_RDWR|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	ix.wal, ix.walBuf = f, bufio.NewWriterSize(f, 1<<16)
	ix.appendWAL(opOpen, nil)
	return ix.walBuf.Flush()
}

func (ix *index) appendWAL(op byte, body []byte) {
	if ix.walBuf == nil {
		return
	}
	var h [9]byte
	binary.LittleEndian.PutUint32(h[0:], intconv.To[uint32](len(body)+1))
	crc := crc32.Update(crc32.Update(0, castagnoli, []byte{op}), castagnoli, body)
	binary.LittleEndian.PutUint32(h[4:], crc)
	h[8] = op
	_, _ = ix.walBuf.Write(h[:]) // the buffer keeps the error for Flush
	_, _ = ix.walBuf.Write(body)
	ix.walN++
}

// replayWAL applies the WAL to the map and reports whether the previous process
// shut down cleanly: its last operation was a clean marker, or there is no WAL
// (the snapshot alone is then the whole truth).
func (ix *index) replayWAL() bool {
	data, err := os.ReadFile(filepath.Join(ix.dir, walName))
	if err != nil || len(data) == 0 {
		return true
	}
	clean := false
	for len(data) >= 9 {
		n := int(binary.LittleEndian.Uint32(data[0:]))
		if n < 1 || 8+n > len(data) {
			clean = false
			break
		}
		rec := data[8 : 8+n]
		if crc32.Checksum(rec, castagnoli) != binary.LittleEndian.Uint32(data[4:]) {
			clean = false
			break
		}
		op, body := rec[0], rec[1:]
		switch op {
		case opPut:
			if e, err := unmarshalEntry(body); err == nil {
				ix.m[e.Key] = e
			}
		case opDel:
			if len(body) >= 32 {
				var k ChunkKey
				copy(k[:], body)
				delete(ix.m, k)
			}
		case opTouch:
			if len(body) >= 44 {
				var k ChunkKey
				copy(k[:], body)
				if e := ix.m[k]; e != nil {
					e.Hits = binary.LittleEndian.Uint32(body[32:])
					e.LastAccess = int64(binary.LittleEndian.Uint64(body[36:]))
				}
			}
		}
		clean = op == opClean
		data = data[8+n:]
	}
	return clean
}

func (ix *index) loadSnapshot() error {
	data, err := os.ReadFile(filepath.Join(ix.dir, snapName))
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if len(data) < 16 || binary.LittleEndian.Uint32(data[0:]) != snapMagic {
		return fmt.Errorf("chunkstore: bad snapshot")
	}
	body, tail := data[:len(data)-4], data[len(data)-4:]
	if crc32.Checksum(body, castagnoli) != binary.LittleEndian.Uint32(tail) {
		return fmt.Errorf("chunkstore: snapshot checksum mismatch")
	}
	p := body[12:]
	n := len(p) / entrySize
	if len(p)%entrySize != 0 || binary.LittleEndian.Uint64(data[4:]) != uint64(n) {
		return fmt.Errorf("chunkstore: snapshot length mismatch")
	}
	for i := 0; i < n; i++ {
		e, err := unmarshalEntry(p[i*entrySize:])
		if err != nil {
			return err
		}
		ix.m[e.Key] = e
	}
	return nil
}

// checkpoint folds the map into a new sorted snapshot and truncates the WAL.
// The caller holds ix.mu (or owns the index exclusively).
func (ix *index) checkpoint() error {
	ents := make([]*Entry, 0, len(ix.m))
	for _, e := range ix.m {
		ents = append(ents, e)
	}
	sort.Slice(ents, func(i, j int) bool { return bytes.Compare(ents[i].Key[:], ents[j].Key[:]) < 0 })
	var buf bytes.Buffer
	var h [12]byte
	binary.LittleEndian.PutUint32(h[0:], snapMagic)
	binary.LittleEndian.PutUint64(h[4:], uint64(len(ents)))
	buf.Write(h[:])
	for _, e := range ents {
		buf.Write(e.marshal())
	}
	var c [4]byte
	binary.LittleEndian.PutUint32(c[:], crc32.Checksum(buf.Bytes(), castagnoli))
	buf.Write(c[:])
	tmp := filepath.Join(ix.dir, snapName+".tmp")
	if err := os.WriteFile(tmp, buf.Bytes(), 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmp, filepath.Join(ix.dir, snapName)); err != nil {
		return err
	}
	// The snapshot now holds everything: restart the WAL.
	if ix.wal != nil {
		_ = ix.walBuf.Flush()                                 // a lost tail is in the snapshot
		if err := os.Truncate(ix.wal.Name(), 0); err != nil { // by name: Windows does not let an append handle do it
			return err
		}
		ix.walBuf.Reset(ix.wal)
		ix.walN = 0
		ix.appendWAL(opOpen, nil)
		return ix.walBuf.Flush()
	}
	return nil
}

func (ix *index) maybeCheckpoint() {
	if ix.walN >= walCheckpoint {
		_ = ix.checkpoint()
	}
}

func (ix *index) get(k ChunkKey) *Entry {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	return ix.m[k]
}

func (ix *index) put(e *Entry) {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if old := ix.m[e.Key]; old != nil {
		if p := ix.m[old.Parent]; p != nil && !old.Parent.IsZero() {
			p.children--
		}
		e.children = old.children
	}
	ix.m[e.Key] = e
	if p := ix.m[e.Parent]; p != nil && !e.Parent.IsZero() {
		p.children++
	}
	ix.appendWAL(opPut, e.marshal())
	ix.maybeCheckpoint()
}

func (ix *index) del(k ChunkKey) *Entry {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	e := ix.m[k]
	if e == nil {
		return nil
	}
	delete(ix.m, k)
	if p := ix.m[e.Parent]; p != nil && !e.Parent.IsZero() {
		p.children--
	}
	ix.appendWAL(opDel, k[:])
	ix.maybeCheckpoint()
	return e
}

// touch records a hit; the WAL write is buffered with the rest.
func (ix *index) touch(k ChunkKey, nowMs int64) {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	e := ix.m[k]
	if e == nil {
		return
	}
	e.Hits++
	e.LastAccess = nowMs
	var b [44]byte
	copy(b[:], k[:])
	binary.LittleEndian.PutUint32(b[32:], e.Hits)
	binary.LittleEndian.PutUint64(b[36:], uint64(e.LastAccess))
	ix.appendWAL(opTouch, b[:])
}

func (ix *index) flush() error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	if ix.walBuf == nil {
		return nil
	}
	return ix.walBuf.Flush()
}

func (ix *index) closeClean() error {
	ix.mu.Lock()
	defer ix.mu.Unlock()
	err := ix.checkpoint()
	if err == nil {
		ix.appendWAL(opClean, nil)
	}
	if ix.wal != nil {
		err = errors.Join(err, ix.walBuf.Flush(), ix.wal.Close())
		ix.wal, ix.walBuf = nil, nil
	}
	return err
}

// all returns every entry pointer (for eviction / recovery passes).
func (ix *index) all() []*Entry {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	out := make([]*Entry, 0, len(ix.m))
	for _, e := range ix.m {
		out = append(out, e)
	}
	return out
}

// maxSegment is the highest log segment any entry points into.
func (ix *index) maxSegment() (uint32, bool) {
	ix.mu.RLock()
	defer ix.mu.RUnlock()
	var mx uint32
	any := false
	for _, e := range ix.m {
		for _, l := range []seglog.Loc{e.Loc, e.StateLoc} {
			if (l != seglog.Loc{}) && (!any || l.Seg > mx) {
				mx, any = l.Seg, true
			}
		}
	}
	return mx, any
}

var _ = io.EOF
