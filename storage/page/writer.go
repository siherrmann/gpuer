package page

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"os"
	"time"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Writer builds a paged record file by APPENDING: records are added one after the other, a page is cut when the next record
// does not fit (or on Cut), full pages are written out immediately, and Close seals the file. The page structure is exactly
// that of File/WriteFile (u16 count, count * (u32 node, u32 offset, u32 length), record bytes, zero padding), so a file
// written by a Writer is also readable by the unchanged OpenFile/File. On top of that a Writer file carries
//
//   - a CRC32C (Castagnoli, as in storage/seglog) in the LAST 4 bytes of every page, covering the other PageBytes-4 bytes
//     (File ignores the padding, WriteFile leaves it zero), so a torn or damaged page is detected per page;
//   - an optional HEAD region: HeadBytes opaque bytes per page (the caller's aggregate/monoid bytes, e.g. the 256 B page
//     header of the plan), kept in a small side file that Reader loads completely at open;
//   - an extension of the .top file (marker, head size, checksum) that tells Reader what it is looking at.
//
// Files (path is the common prefix): path.pages, path.head (only if HeadBytes > 0), path.map, path.top. The files are
// synced in this order and path.top is renamed into place LAST, so a file set without path.top is an unsealed (crashed)
// build and is never opened as a run; with lsm the whole directory is discarded or sealed as one unit.
//
// Node ids may be added in any order but must be unique and < 2^31; the node->page map is kept in memory (4 bytes per node
// up to the highest id, in segments) until Close. A record plus its 12-byte slot entry must fit into PageBytes-6.
type Writer struct {
	path    string
	o       WriterOptions
	pf      *os.File
	cur     []pendingRec
	used    int // bytes of record data in cur
	head    []byte
	headSet bool
	heads   []byte // pages * HeadBytes
	pages   int
	nodes   int64
	seg     map[int][]int32
	maxNode int32
	closed  bool
	scratch []byte
}

type pendingRec struct {
	node int32
	rec  []byte
}

// WriterOptions configure a Writer.
type WriterOptions struct {
	PageBytes int // default 64 KiB
	SegNodes  int // nodes per map segment (default 4096)
	// HeadBytes is the size of the per-page head in bytes (0: no head region).
	HeadBytes int
	// HeadMerge folds the head contribution given to Add into the page head: acc is nil for the first contribution of a page
	// and the result must not exceed HeadBytes. Typically an agg monoid on the encoded bytes. Required if Add gets heads.
	HeadMerge func(acc, part []byte) []byte
}

// Errors.
var (
	ErrRecordTooBig = errors.New("page: record does not fit into a page")
	ErrDuplicate    = errors.New("page: node added twice")
	ErrNotSealed    = errors.New("page: file set is not sealed (no .top with writer extension)")
	// ErrPageCorrupt: the page's checksum does not match (or its structure is invalid).
	ErrPageCorrupt = errors.New("page: page checksum mismatch")
	// ErrTruncated: the page lies (partly) beyond the end of the file.
	ErrTruncated = errors.New("page: page truncated")
	// ErrHeadCorrupt: the head region fails its checksum.
	ErrHeadCorrupt = errors.New("page: head region corrupt")
)

var sumTable = crc32.MakeTable(crc32.Castagnoli)

const (
	// SumBytes is the size of the per-page checksum at the end of every Writer page.
	SumBytes  = 4
	extMagic  = "PGW1"
	extVer    = 1
	topLenExt = 44
	headMagic = "PGH1"
)

// PageError reports a damaged page; the rest of the file stays usable.
type PageError struct {
	Page int
	Err  error
}

func (e *PageError) Error() string { return fmt.Sprintf("page %d: %v", e.Page, e.Err) }
func (e *PageError) Unwrap() error { return e.Err }

// NewWriter creates path.pages (and truncates leftovers of an earlier unsealed attempt).
func NewWriter(path string, o WriterOptions) (*Writer, error) {
	if o.PageBytes <= 0 {
		o.PageBytes = 64 << 10
	}
	if o.SegNodes <= 0 {
		o.SegNodes = 4096
	}
	if o.PageBytes < 64 || o.HeadBytes < 0 {
		return nil, errors.New("page: bad writer options")
	}
	for _, ext := range []string{".top", ".map", ".head"} { // an old sealed set must not survive a rebuild
		if err := os.Remove(path + ext); err != nil && !os.IsNotExist(err) {
			return nil, err
		}
	}
	pf, err := os.Create(path + ".pages") // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, err
	}
	return &Writer{path: path, o: o, pf: pf, seg: map[int][]int32{}, maxNode: -1, scratch: make([]byte, o.PageBytes)}, nil
}

// Capacity is the number of bytes available for records plus 12-byte slot entries in an empty page.
func (w *Writer) Capacity() int { return w.o.PageBytes - 2 - SumBytes }

// Pages is the number of pages started so far (including the open one); Nodes the number of records added.
func (w *Writer) Pages() int {
	if len(w.cur) > 0 {
		return w.pages + 1
	}
	return w.pages
}
func (w *Writer) Nodes() int64 { return w.nodes }

// Fits reports whether a record of n bytes still fits into the open page (false: Add would cut a new page first).
func (w *Writer) Fits(n int) bool { return w.fits(n) }

func (w *Writer) fits(n int) bool {
	return len(w.cur) < 65535 && 2+(len(w.cur)+1)*12+w.used+n+SumBytes <= w.o.PageBytes
}

// Add appends the record of node to the open page, cutting a new page first if it does not fit, and returns the page it
// landed on. head is the record's contribution to the page head (nil: none).
func (w *Writer) Add(node int32, rec []byte, head []byte) (int, error) {
	if w.closed {
		return 0, errors.New("page: writer closed")
	}
	if node < 0 {
		return 0, errors.New("page: negative node id")
	}
	if 2+12+len(rec)+SumBytes > w.o.PageBytes {
		return 0, fmt.Errorf("%w: %d bytes, capacity %d", ErrRecordTooBig, len(rec), w.o.PageBytes-2-12-SumBytes)
	}
	s, k := int(node)/w.o.SegNodes, int(node)%w.o.SegNodes
	if m, ok := w.seg[s]; ok && m[k] >= 0 {
		return 0, fmt.Errorf("%w: %d", ErrDuplicate, node)
	}
	if head != nil {
		if w.o.HeadBytes == 0 || w.o.HeadMerge == nil {
			return 0, errors.New("page: head contribution given but the writer has no HeadBytes/HeadMerge")
		}
	}
	if !w.fits(len(rec)) {
		if err := w.Cut(); err != nil {
			return 0, err
		}
	}
	if head != nil {
		var prev []byte
		if w.headSet {
			prev = w.head
		}
		acc := w.o.HeadMerge(prev, head)
		if len(acc) > w.o.HeadBytes {
			return 0, fmt.Errorf("page: merged head of %d bytes exceeds HeadBytes %d", len(acc), w.o.HeadBytes)
		}
		w.head = append(w.head[:0], acc...)
		w.headSet = true
	}
	m, ok := w.seg[s]
	if !ok {
		m = make([]int32, w.o.SegNodes)
		for i := range m {
			m[i] = -1
		}
		w.seg[s] = m
	}
	m[k] = intconv.To[int32](w.pages)
	if node > w.maxNode {
		w.maxNode = node
	}
	w.cur = append(w.cur, pendingRec{node, append([]byte(nil), rec...)})
	w.used += len(rec)
	w.nodes++
	return w.pages, nil
}

// SetHead replaces the head of the open page (overrides what HeadMerge accumulated).
func (w *Writer) SetHead(b []byte) error {
	if len(b) > w.o.HeadBytes {
		return fmt.Errorf("page: head of %d bytes exceeds HeadBytes %d", len(b), w.o.HeadBytes)
	}
	w.head = append(w.head[:0], b...)
	w.headSet = true
	return nil
}

// Cut ends the open page (no-op if it is empty); the next Add starts a new page. Callers that follow a precomputed Layout
// call it at every layout page boundary.
func (w *Writer) Cut() error {
	if len(w.cur) == 0 {
		return nil
	}
	buf := w.scratch
	for i := range buf {
		buf[i] = 0
	}
	binary.LittleEndian.PutUint16(buf, intconv.To[uint16](len(w.cur)))
	off := 2 + len(w.cur)*12
	for k, r := range w.cur {
		e := 2 + k*12
		binary.LittleEndian.PutUint32(buf[e:], uint32(r.node))
		binary.LittleEndian.PutUint32(buf[e+4:], intconv.To[uint32](off))
		binary.LittleEndian.PutUint32(buf[e+8:], intconv.To[uint32](len(r.rec)))
		copy(buf[off:], r.rec)
		off += len(r.rec)
	}
	n := w.o.PageBytes
	binary.LittleEndian.PutUint32(buf[n-SumBytes:], crc32.Checksum(buf[:n-SumBytes], sumTable))
	if _, err := w.pf.Write(buf); err != nil {
		return err
	}
	if w.o.HeadBytes > 0 {
		h := make([]byte, w.o.HeadBytes)
		copy(h, w.head)
		w.heads = append(w.heads, h...)
	}
	w.pages++
	w.cur, w.used, w.head, w.headSet = w.cur[:0], 0, w.head[:0], false
	return nil
}

// Sync cuts nothing; it fsyncs the pages written so far (the open page is not durable).
func (w *Writer) Sync() error { return w.pf.Sync() }

// Abort closes the writer and removes every file of the set.
func (w *Writer) Abort() {
	if !w.closed {
		w.closed = true
		_ = w.pf.Close()
	}
	for _, ext := range []string{".pages", ".head", ".map", ".top", ".top.tmp"} {
		_ = os.Remove(w.path + ext)
	}
}

// Close cuts the last page, writes head, map and top (in that order, each fsynced) and makes the set visible by renaming
// path.top.tmp to path.top.
func (w *Writer) Close() error {
	if w.closed {
		return errors.New("page: writer closed")
	}
	if err := w.Cut(); err != nil {
		return err
	}
	w.closed = true
	if err := w.pf.Sync(); err != nil {
		return err
	}
	if err := w.pf.Close(); err != nil {
		return err
	}
	if w.o.HeadBytes > 0 {
		b := make([]byte, 0, 16+len(w.heads)+4)
		b = append(b, headMagic...)
		b = binary.LittleEndian.AppendUint32(b, intconv.To[uint32](w.o.HeadBytes))
		b = binary.LittleEndian.AppendUint64(b, intconv.To[uint64](w.pages))
		b = append(b, w.heads...)
		b = binary.LittleEndian.AppendUint32(b, crc32.Checksum(b, sumTable))
		if err := writeSynced(w.path+".head", b); err != nil {
			return err
		}
	}
	// .map: byte-identical to WriteFile (dense segments up to the one holding the highest node, -1 for absent nodes)
	nseg := 0
	if w.maxNode >= 0 {
		nseg = int(w.maxNode)/w.o.SegNodes + 1
	}
	mf, err := os.Create(w.path + ".map")
	if err != nil {
		return err
	}
	sb := make([]byte, w.o.SegNodes*4)
	for s := 0; s < nseg; s++ {
		m, ok := w.seg[s]
		for k := 0; k < w.o.SegNodes; k++ {
			x := int32(-1)
			if ok {
				x = m[k]
			}
			binary.LittleEndian.PutUint32(sb[k*4:], uint32(x))
		}
		if _, err := mf.Write(sb); err != nil {
			_ = mf.Close()
			return err
		}
	}
	if err := mf.Sync(); err != nil {
		_ = mf.Close()
		return err
	}
	if err := mf.Close(); err != nil {
		return err
	}
	top := make([]byte, 24, topLenExt)
	binary.LittleEndian.PutUint32(top, intconv.To[uint32](w.o.PageBytes))
	binary.LittleEndian.PutUint32(top[4:], intconv.To[uint32](w.o.SegNodes))
	binary.LittleEndian.PutUint64(top[8:], intconv.To[uint64](w.maxNode+1)) // File.Nodes = id range, as WriteFile (len(l.Page))
	binary.LittleEndian.PutUint64(top[16:], intconv.To[uint64](w.pages))
	top = append(top, extMagic...)
	top = binary.LittleEndian.AppendUint32(top, extVer)
	top = binary.LittleEndian.AppendUint32(top, intconv.To[uint32](w.o.HeadBytes))
	top = binary.LittleEndian.AppendUint32(top, 1) // flags: bit 0 = page checksums
	top = binary.LittleEndian.AppendUint32(top, crc32.Checksum(top, sumTable))
	if err := writeSynced(w.path+".top.tmp", top); err != nil {
		return err
	}
	return renameRetry(w.path+".top.tmp", w.path+".top")
}

func writeSynced(path string, b []byte) error {
	f, err := os.Create(path) // #nosec G304 -- the caller names the file
	if err != nil {
		return err
	}
	if _, err := f.Write(b); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// renameRetry survives the Windows "Access is denied" of a rename onto a name another handle still holds.
func renameRetry(oldp, newp string) error {
	var err error
	wait := time.Millisecond
	for i := 0; i < 10; i++ {
		if err = os.Rename(oldp, newp); err == nil {
			return nil
		}
		time.Sleep(wait)
		wait *= 2
	}
	return err
}
