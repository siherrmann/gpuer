// Package seglog is the shared storage layer of the storage-as-compute stores
// (chunk store, draft index, memory store): an append-only log of
// checksummed, page-aligned records spread over fixed-size segment files, read
// back with positioned reads and compacted in the background.
//
// A record is addressed by the Loc Append returned for it. Nothing is ever
// rewritten in place: an update appends a new record and the owner of the key
// index drops the old Loc with Free, which only feeds the live-bytes accounting
// that decides which segment Compact rewrites.
package seglog

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/siherrmann/gpuer/core/intconv"
)

// PageSize is the alignment of every record. It matches the page size of the
// NVMe devices the log targets and of O_DIRECT / FILE_FLAG_NO_BUFFERING reads.
const PageSize = 4096

const (
	recMagic   uint32 = 0x474c4553 // "SELG"
	headerSize        = 20
	segSuffix         = ".seg"
)

// Loc addresses one record.
type Loc struct {
	Seg uint32 // segment number
	Off uint64 // byte offset of the record header inside the segment
	Len uint32 // payload length in bytes
}

// Span is the on-disk size of the record: header + payload rounded up to align.
func (l Loc) Span(align int) int64 { return recordSpan(int64(l.Len), align) }

func (l Loc) String() string { return fmt.Sprintf("%d:%d+%d", l.Seg, l.Off, l.Len) }

// Options configure a Log.
type Options struct {
	// SegmentBytes is the size at which a segment is closed (default 1 GiB). A
	// record larger than a segment gets a segment of its own.
	SegmentBytes int64
	// Align pads every record to a multiple of this many bytes (default PageSize;
	// 1 disables padding).
	Align int
	// Sync fsyncs after every Append when true; otherwise only on Sync/Close.
	Sync bool
	// Direct opens segments for reading with the OS unbuffered mode (O_DIRECT /
	// FILE_FLAG_NO_BUFFERING) where the platform supports it, so a read is served
	// by the device rather than the page cache. It silently has no effect
	// elsewhere. Requires Align to be a multiple of PageSize to be used.
	Direct bool
}

func (o *Options) fill() {
	if o.SegmentBytes <= 0 {
		o.SegmentBytes = 1 << 30
	}
	if o.Align <= 0 {
		o.Align = PageSize
	}
}

// Record is one entry yielded by Scan.
type Record struct {
	Loc     Loc
	Kind    uint8
	Payload []byte
}

// ErrCorrupt is returned for a record whose header or checksum is wrong.
var ErrCorrupt = errors.New("seglog: corrupt record")

type segment struct {
	num    uint32
	f      *os.File // read/append handle
	rd     *os.File // optional unbuffered read handle
	size   int64    // bytes written (append offset)
	live   atomic.Int64
	sealed bool
}

// Log is an append-only segmented record log. It is safe for concurrent use.
type Log struct {
	dir  string
	opts Options

	mu     sync.RWMutex
	segs   map[uint32]*segment
	active *segment
	next   uint32
	closed bool

	appended atomic.Int64 // payload bytes ever appended in this process
	reads    atomic.Int64
	readByte atomic.Int64
}

// Open opens (creating if needed) the log in dir. Existing segments are kept;
// their live-byte counters start at their full size until the owner calls
// ResetLive from a recovered index.
func Open(dir string, opts Options) (*Log, error) {
	opts.fill()
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return nil, err
	}
	l := &Log{dir: dir, opts: opts, segs: map[uint32]*segment{}}
	ents, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var nums []uint32
	for _, e := range ents {
		if n, ok := parseSegName(e.Name()); ok {
			nums = append(nums, n)
		}
	}
	sort.Slice(nums, func(i, j int) bool { return nums[i] < nums[j] })
	for _, n := range nums {
		s, err := l.openSegment(n, false)
		if err != nil {
			_ = l.Close()
			return nil, err
		}
		s.sealed = true
		s.live.Store(s.size)
		l.segs[n] = s
		if n >= l.next {
			l.next = n + 1
		}
	}
	return l, nil
}

func segName(n uint32) string { return fmt.Sprintf("%08d%s", n, segSuffix) }

func parseSegName(name string) (uint32, bool) {
	if !strings.HasSuffix(name, segSuffix) {
		return 0, false
	}
	v, err := strconv.ParseUint(strings.TrimSuffix(name, segSuffix), 10, 32)
	return uint32(v), err == nil
}

func (l *Log) openSegment(n uint32, create bool) (*segment, error) {
	path := filepath.Join(l.dir, segName(n))
	flag := os.O_RDWR
	if create {
		flag |= os.O_CREATE | os.O_EXCL
	}
	f, err := os.OpenFile(path, flag, 0o600) // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	s := &segment{num: n, f: f, size: st.Size()}
	if l.opts.Direct && l.opts.Align%PageSize == 0 {
		s.rd, _ = openDirect(path) // nil on failure: reads fall back to f
	}
	return s, nil
}

func recordSpan(payload int64, align int) int64 {
	n := int64(headerSize) + payload
	a := int64(align)
	return (n + a - 1) / a * a
}

var crcTable = crc32.MakeTable(crc32.Castagnoli)

// Append writes payload as one record of the given kind and returns its Loc.
func (l *Log) Append(kind uint8, payload []byte) (Loc, error) {
	span := recordSpan(int64(len(payload)), l.opts.Align)
	buf := make([]byte, span)
	binary.LittleEndian.PutUint32(buf[0:], recMagic)
	binary.LittleEndian.PutUint32(buf[4:], intconv.To[uint32](len(payload)))
	binary.LittleEndian.PutUint32(buf[8:], crc32.Checksum(payload, crcTable))
	buf[12] = kind
	copy(buf[headerSize:], payload)
	// The header checksum covers bytes [0,16) so a torn header is detected too.
	binary.LittleEndian.PutUint32(buf[16:], crc32.Checksum(buf[:16], crcTable))

	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return Loc{}, os.ErrClosed
	}
	s := l.active
	if s == nil || (s.size > 0 && s.size+span > l.opts.SegmentBytes) {
		if s != nil {
			s.sealed = true
		}
		var err error
		if s, err = l.openSegment(l.next, true); err != nil {
			return Loc{}, err
		}
		l.segs[s.num] = s
		l.next++
		l.active = s
	}
	off := s.size
	if _, err := s.f.WriteAt(buf, off); err != nil {
		return Loc{}, err
	}
	if l.opts.Sync {
		if err := s.f.Sync(); err != nil {
			return Loc{}, err
		}
	}
	s.size += span
	s.live.Add(span)
	l.appended.Add(int64(len(payload)))
	return Loc{Seg: s.num, Off: intconv.To[uint64](off), Len: intconv.To[uint32](len(payload))}, nil
}

func (l *Log) segment(n uint32) (*segment, error) {
	l.mu.RLock()
	s := l.segs[n]
	closed := l.closed
	l.mu.RUnlock()
	if closed {
		return nil, os.ErrClosed
	}
	if s == nil {
		return nil, fmt.Errorf("seglog: no segment %d", n)
	}
	return s, nil
}

// Read returns the payload and kind of the record at loc, verifying checksums.
func (l *Log) Read(loc Loc) ([]byte, uint8, error) {
	span := loc.Span(l.opts.Align)
	buf := make([]byte, span)
	if err := l.readRaw(loc, buf); err != nil {
		return nil, 0, err
	}
	return decode(buf, loc)
}

// ReadRange returns n payload bytes starting at payload offset off of the
// record at loc, without reading the rest: one layer of a multi-layer record is
// one sequential read. The range is not checksum-verified (the record checksum
// covers only complete reads).
func (l *Log) ReadRange(loc Loc, off, n int) ([]byte, error) {
	if off < 0 || n < 0 || off+n > int(loc.Len) {
		return nil, fmt.Errorf("seglog: range %d+%d outside record of %d bytes", off, n, loc.Len)
	}
	s, err := l.segment(loc.Seg)
	if err != nil {
		return nil, err
	}
	out := make([]byte, n)
	if n == 0 {
		return out, nil
	}
	abs := intconv.To[int64](loc.Off) + headerSize + int64(off)
	done := false
	if s.rd != nil {
		// Unbuffered handles need aligned offsets and lengths.
		start := abs &^ (PageSize - 1)
		end := (abs + int64(n) + PageSize - 1) &^ (PageSize - 1)
		tmp := alignedBuf(int(end - start))
		m, err := s.rd.ReadAt(tmp, start)
		if (err == nil || errors.Is(err, io.EOF)) && int64(m) >= abs-start+int64(n) {
			copy(out, tmp[abs-start:])
			done = true
		}
	}
	if !done {
		if m, err := s.f.ReadAt(out, abs); err != nil && m < n {
			return nil, err
		}
	}
	l.reads.Add(1)
	l.readByte.Add(int64(n))
	return out, nil
}

func (l *Log) readRaw(loc Loc, buf []byte) error {
	s, err := l.segment(loc.Seg)
	if err != nil {
		return err
	}
	need := headerSize + int(loc.Len)
	done := false
	if s.rd != nil && intconv.To[int64](loc.Off)%PageSize == 0 && len(buf)%PageSize == 0 {
		ab := alignedBuf(len(buf))
		m, err := s.rd.ReadAt(ab, intconv.To[int64](loc.Off))
		if (err == nil || errors.Is(err, io.EOF)) && m >= need {
			copy(buf, ab[:m])
			done = true
		}
	}
	if !done {
		m, err := s.f.ReadAt(buf, intconv.To[int64](loc.Off))
		if err != nil && !(errors.Is(err, io.EOF) && m >= need) {
			return err
		}
	}
	l.reads.Add(1)
	l.readByte.Add(int64(len(buf)))
	return nil
}

func decode(buf []byte, loc Loc) ([]byte, uint8, error) {
	if len(buf) < headerSize || binary.LittleEndian.Uint32(buf[0:]) != recMagic {
		return nil, 0, ErrCorrupt
	}
	if crc32.Checksum(buf[:16], crcTable) != binary.LittleEndian.Uint32(buf[16:]) {
		return nil, 0, ErrCorrupt
	}
	n := binary.LittleEndian.Uint32(buf[4:])
	if n != loc.Len || int(n)+headerSize > len(buf) {
		return nil, 0, ErrCorrupt
	}
	payload := buf[headerSize : headerSize+int(n)]
	if crc32.Checksum(payload, crcTable) != binary.LittleEndian.Uint32(buf[8:]) {
		return nil, 0, ErrCorrupt
	}
	return payload, buf[12], nil
}

// Free records that the record at loc is no longer referenced. It only affects
// compaction accounting.
func (l *Log) Free(loc Loc) {
	l.mu.RLock()
	s := l.segs[loc.Seg]
	l.mu.RUnlock()
	if s != nil {
		s.live.Add(-loc.Span(l.opts.Align))
	}
}

// ResetLive sets every segment live-byte counter from a recovered index:
// call it after Open once the owner has rebuilt its index from Scan.
func (l *Log) ResetLive(live map[uint32]int64) {
	l.mu.RLock()
	defer l.mu.RUnlock()
	for n, s := range l.segs {
		s.live.Store(live[n])
	}
}

// Scan walks every intact record of every segment in write order, stopping a
// segment at its first torn or corrupt record (a crash can only damage the
// tail). fn returning false stops the scan. The payload is only valid during fn.
func (l *Log) Scan(fn func(Record) bool) error {
	l.mu.RLock()
	nums := make([]uint32, 0, len(l.segs))
	for n := range l.segs {
		nums = append(nums, n)
	}
	l.mu.RUnlock()
	sort.Slice(nums, func(i, j int) bool { return nums[i] < nums[j] })
	for _, n := range nums {
		s, err := l.segment(n)
		if err != nil {
			return err
		}
		if !l.scanSegment(s, fn) {
			return nil
		}
	}
	return nil
}

// scanSegment reports false when fn asked to stop.
func (l *Log) scanSegment(s *segment, fn func(Record) bool) bool { return l.scanSegmentFrom(s, 0, fn) }

// scanSegmentFrom scans from the record boundary start; reports false when fn asked to stop.
func (l *Log) scanSegmentFrom(s *segment, start int64, fn func(Record) bool) bool {
	l.mu.RLock()
	size := s.size
	l.mu.RUnlock()
	off := start
	hdr := make([]byte, headerSize)
	for off+headerSize <= size {
		if _, err := s.f.ReadAt(hdr, off); err != nil {
			return true
		}
		if binary.LittleEndian.Uint32(hdr[0:]) != recMagic ||
			crc32.Checksum(hdr[:16], crcTable) != binary.LittleEndian.Uint32(hdr[16:]) {
			return true
		}
		plen := binary.LittleEndian.Uint32(hdr[4:])
		if off+int64(headerSize)+int64(plen) > size {
			return true
		}
		buf := make([]byte, headerSize+int(plen))
		if _, err := s.f.ReadAt(buf, off); err != nil {
			return true
		}
		loc := Loc{Seg: s.num, Off: intconv.To[uint64](off), Len: plen}
		payload, kind, err := decode(buf, loc)
		if err != nil {
			return true
		}
		if !fn(Record{Loc: loc, Kind: kind, Payload: payload}) {
			return false
		}
		off += recordSpan(int64(plen), l.opts.Align)
	}
	return true
}

// SegmentInfo describes one segment for compaction decisions.
type SegmentInfo struct {
	Seg    uint32
	Size   int64
	Live   int64
	Sealed bool
}

// LiveFraction is Live/Size.
func (s SegmentInfo) LiveFraction() float64 {
	if s.Size == 0 {
		return 1
	}
	return float64(s.Live) / float64(s.Size)
}

// Segments lists every segment, oldest first.
func (l *Log) Segments() []SegmentInfo {
	l.mu.RLock()
	defer l.mu.RUnlock()
	out := make([]SegmentInfo, 0, len(l.segs))
	for _, s := range l.segs {
		out = append(out, SegmentInfo{Seg: s.num, Size: s.size, Live: s.live.Load(), Sealed: s.sealed})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Seg < out[j].Seg })
	return out
}

// CompactSegment rewrites the live records of one sealed segment to the log
// tail and deletes the segment. isLive reports whether the record at its old
// Loc is still referenced; relocate is called with (old, new) for every record
// moved so the owner can swing its index. The caller must not Free the old Locs.
func (l *Log) CompactSegment(seg uint32, isLive func(Record) bool, relocate func(old, new Loc) error) error {
	s, err := l.segment(seg)
	if err != nil {
		return err
	}
	l.mu.RLock()
	sealed := s.sealed && l.active != s
	l.mu.RUnlock()
	if !sealed {
		return fmt.Errorf("seglog: segment %d is still active", seg)
	}
	var firstErr error
	l.scanSegment(s, func(r Record) bool {
		if !isLive(r) {
			return true
		}
		nl, err := l.Append(r.Kind, append([]byte(nil), r.Payload...))
		if err == nil {
			err = relocate(r.Loc, nl)
		}
		if err != nil {
			firstErr = err
			return false
		}
		return true
	})
	if firstErr != nil {
		return firstErr
	}
	return l.dropSegment(seg)
}

func (l *Log) dropSegment(n uint32) error {
	l.mu.Lock()
	s := l.segs[n]
	delete(l.segs, n)
	l.mu.Unlock()
	if s == nil {
		return nil
	}
	err := s.f.Close()
	if s.rd != nil {
		err = errors.Join(err, s.rd.Close())
	}
	return errors.Join(err, os.Remove(filepath.Join(l.dir, segName(n))))
}

// Compact compacts every sealed segment whose live fraction is below threshold
// (the spec uses 0.5). It returns the number of segments reclaimed.
func (l *Log) Compact(threshold float64, isLive func(Record) bool, relocate func(old, new Loc) error) (int, error) {
	n := 0
	for _, si := range l.Segments() {
		if !si.Sealed || si.LiveFraction() >= threshold {
			continue
		}
		l.mu.RLock()
		isActive := l.active != nil && l.active.num == si.Seg
		l.mu.RUnlock()
		if isActive {
			continue
		}
		if err := l.CompactSegment(si.Seg, isLive, relocate); err != nil {
			return n, err
		}
		n++
	}
	return n, nil
}

// Seal closes the active segment so the next Append starts a new one (and the
// finished one becomes compactable).
func (l *Log) Seal() {
	l.mu.Lock()
	if l.active != nil {
		l.active.sealed = true
		l.active = nil
	}
	l.mu.Unlock()
}

// Sync flushes the active segment to stable storage.
func (l *Log) Sync() error {
	l.mu.RLock()
	s := l.active
	l.mu.RUnlock()
	if s == nil {
		return nil
	}
	return s.f.Sync()
}

// Stats are cumulative counters.
type Stats struct {
	AppendedBytes int64
	Reads         int64
	ReadBytes     int64
	DiskBytes     int64
	LiveBytes     int64
}

// Stats returns the counters.
func (l *Log) Stats() Stats {
	st := Stats{AppendedBytes: l.appended.Load(), Reads: l.reads.Load(), ReadBytes: l.readByte.Load()}
	for _, s := range l.Segments() {
		st.DiskBytes += s.Size
		st.LiveBytes += s.Live
	}
	return st
}

// Close closes every segment file.
func (l *Log) Close() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return nil
	}
	l.closed = true
	var first error
	for _, s := range l.segs {
		if err := s.f.Close(); err != nil && first == nil {
			first = err
		}
		if s.rd != nil {
			if err := s.rd.Close(); err != nil && first == nil {
				first = err
			}
		}
	}
	return first
}

// ScanFrom is Scan starting at the record boundary from (a Loc obtained from After or the zero Loc for the beginning): only the records written
// at or after that position are read, so a consumer that remembers the position of the last record it handled never rescans the log.
func (l *Log) ScanFrom(from Loc, fn func(Record) bool) error {
	l.mu.RLock()
	nums := make([]uint32, 0, len(l.segs))
	for n := range l.segs {
		if n >= from.Seg {
			nums = append(nums, n)
		}
	}
	l.mu.RUnlock()
	sort.Slice(nums, func(i, j int) bool { return nums[i] < nums[j] })
	for _, n := range nums {
		s, err := l.segment(n)
		if err != nil {
			return err
		}
		var start int64
		if n == from.Seg {
			start = intconv.To[int64](from.Off)
		}
		if !l.scanSegmentFrom(s, start, fn) {
			return nil
		}
	}
	return nil
}

// After returns the position right behind the record at loc (the start position for ScanFrom to continue after it).
func (l *Log) After(loc Loc) Loc {
	return Loc{Seg: loc.Seg, Off: loc.Off + intconv.To[uint64](loc.Span(l.opts.Align))}
}
