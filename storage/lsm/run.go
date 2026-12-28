package lsm

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"sort"

	"github.com/siherrmann/gpuer/core/intconv"
)

// Sorted run file: an immutable sequence of (key, value) entries in strictly ascending key order (bytes.Compare), cut into
// blocks of ~BlockBytes with a CRC32C each, a sparse index (first key of every block), an opaque HEAD blob (the aggregate
// of the run, e.g. agg monoid bytes) and a fixed footer. Opening reads the footer, the index and the head only (O(blocks)).
//
//	block  := u32 n | n * (uvarint klen | uvarint vlen | key | val) | u32 crc32c(preceding bytes of the block)
//	index  := nBlocks * (uvarint klen | key | u64 off | u32 len) | u32 crc
//	head   := bytes | u32 crc
//	footer := magic[8] | u32 version | u64 count | u32 nBlocks | u64 indexOff | u32 indexLen | u64 headOff | u32 headLen | pad | u32 crc (64 bytes)
const (
	runMagic      = "GLSMRUN1"
	runVersion    = 1
	footerSize    = 64
	defaultBlkLen = 16 << 10
)

var crcTable = crc32.MakeTable(crc32.Castagnoli)

// Errors of the run codec.
var (
	ErrCorrupt = errors.New("lsm: corrupt data")
	ErrOrder   = errors.New("lsm: keys must be added in strictly ascending order")
)

// RunInfo describes a finished run file.
type RunInfo struct {
	Count          int64
	Bytes          int64
	MinKey, MaxKey []byte
	Head           []byte
}

type blockRef struct {
	first []byte
	off   int64
	n     uint32
}

// RunWriter writes a sorted run to f. It does not close f.
type RunWriter struct {
	f          File
	blockBytes int
	blk        []byte
	blkN       uint32
	blkFirst   []byte
	index      []blockRef
	off        int64
	count      int64
	last       []byte
	min        []byte
	started    bool
	err        error
}

// NewRunWriter starts a run on f (blockBytes <= 0: 16 KiB).
func NewRunWriter(f File, blockBytes int) *RunWriter {
	if blockBytes <= 0 {
		blockBytes = defaultBlkLen
	}
	return &RunWriter{f: f, blockBytes: blockBytes, blk: make([]byte, 4, blockBytes+256)}
}

// Add appends one entry; key must be greater than the previous key.
func (w *RunWriter) Add(key, val []byte) error {
	if w.err != nil {
		return w.err
	}
	if w.started && bytes.Compare(key, w.last) <= 0 {
		return fmt.Errorf("%w: %x after %x", ErrOrder, key, w.last)
	}
	if !w.started {
		w.min = append([]byte(nil), key...)
		w.started = true
	}
	w.last = append(w.last[:0], key...)
	if w.blkN == 0 {
		w.blkFirst = append([]byte(nil), key...)
	}
	w.blk = binary.AppendUvarint(w.blk, uint64(len(key)))
	w.blk = binary.AppendUvarint(w.blk, uint64(len(val)))
	w.blk = append(w.blk, key...)
	w.blk = append(w.blk, val...)
	w.blkN++
	w.count++
	if len(w.blk) >= w.blockBytes {
		return w.flush()
	}
	return nil
}

func (w *RunWriter) flush() error {
	if w.err != nil {
		return w.err
	}
	if w.blkN == 0 {
		return nil
	}
	binary.LittleEndian.PutUint32(w.blk, w.blkN)
	w.blk = binary.LittleEndian.AppendUint32(w.blk, crc32.Checksum(w.blk, crcTable))
	if _, err := w.f.Write(w.blk); err != nil {
		w.err = err
		return err
	}
	w.index = append(w.index, blockRef{first: w.blkFirst, off: w.off, n: intconv.To[uint32](len(w.blk))})
	w.off += int64(len(w.blk))
	w.blk = w.blk[:4]
	w.blkN = 0
	return nil
}

func appendCRC(b []byte) []byte {
	return binary.LittleEndian.AppendUint32(b, crc32.Checksum(b, crcTable))
}

// Finish writes the last block, the index, head and footer and fsyncs f. The run is complete only when Finish returned nil.
func (w *RunWriter) Finish(head []byte) (RunInfo, error) {
	if err := w.flush(); err != nil {
		return RunInfo{}, err
	}
	var ix []byte
	for _, b := range w.index {
		ix = binary.AppendUvarint(ix, uint64(len(b.first)))
		ix = append(ix, b.first...)
		ix = binary.LittleEndian.AppendUint64(ix, uint64(b.off))
		ix = binary.LittleEndian.AppendUint32(ix, b.n)
	}
	ix = appendCRC(ix)
	hd := appendCRC(append([]byte(nil), head...))
	indexOff := w.off
	headOff := indexOff + int64(len(ix))
	foot := make([]byte, 0, footerSize)
	foot = append(foot, runMagic...)
	foot = binary.LittleEndian.AppendUint32(foot, runVersion)
	foot = binary.LittleEndian.AppendUint64(foot, uint64(w.count))
	foot = binary.LittleEndian.AppendUint32(foot, intconv.To[uint32](len(w.index)))
	foot = binary.LittleEndian.AppendUint64(foot, uint64(indexOff))
	foot = binary.LittleEndian.AppendUint32(foot, intconv.To[uint32](len(ix)))
	foot = binary.LittleEndian.AppendUint64(foot, uint64(headOff))
	foot = binary.LittleEndian.AppendUint32(foot, intconv.To[uint32](len(hd)))
	for len(foot) < footerSize-4 {
		foot = append(foot, 0)
	}
	foot = appendCRC(foot)
	out := append(append(ix, hd...), foot...)
	if _, err := w.f.Write(out); err != nil {
		return RunInfo{}, err
	}
	if err := w.f.Sync(); err != nil {
		return RunInfo{}, err
	}
	return RunInfo{Count: w.count, Bytes: headOff + int64(len(hd)) + footerSize, MinKey: w.min, MaxKey: append([]byte(nil), w.last...),
		Head: append([]byte(nil), head...)}, nil
}

// RunReader reads a sorted run. Safe for concurrent use (positioned reads only).
type RunReader struct {
	f     File
	count int64
	index []blockRef
	head  []byte
	size  int64
}

// OpenRun opens a run file: footer, index and head are read and verified, blocks are verified when read.
func OpenRun(f File) (*RunReader, error) {
	size, err := f.Size()
	if err != nil {
		return nil, err
	}
	if size < footerSize {
		return nil, fmt.Errorf("%w: run file of %d bytes", ErrCorrupt, size)
	}
	foot := make([]byte, footerSize)
	if _, err := f.ReadAt(foot, size-footerSize); err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	if string(foot[:8]) != runMagic || crc32.Checksum(foot[:footerSize-4], crcTable) != binary.LittleEndian.Uint32(foot[footerSize-4:]) {
		return nil, fmt.Errorf("%w: run footer", ErrCorrupt)
	}
	if v := binary.LittleEndian.Uint32(foot[8:]); v != runVersion {
		return nil, fmt.Errorf("lsm: run version %d not supported", v)
	}
	r := &RunReader{f: f, size: size, count: int64(binary.LittleEndian.Uint64(foot[12:]))}
	nBlocks := int(binary.LittleEndian.Uint32(foot[20:]))
	indexOff := int64(binary.LittleEndian.Uint64(foot[24:]))
	indexLen := int64(binary.LittleEndian.Uint32(foot[32:]))
	headOff := int64(binary.LittleEndian.Uint64(foot[36:]))
	headLen := int64(binary.LittleEndian.Uint32(foot[44:]))
	if indexOff < 0 || headOff < 0 || indexLen < 4 || headLen < 4 || indexOff > size-indexLen || headOff > size-headLen {
		return nil, fmt.Errorf("%w: run footer offsets", ErrCorrupt)
	}
	ix, err := readChecked(f, indexOff, indexLen)
	if err != nil {
		return nil, fmt.Errorf("index: %w", err)
	}
	for len(ix) > 0 {
		kl, n := binary.Uvarint(ix)
		if n <= 0 || len(ix)-n < 12 || kl > intconv.To[uint64](len(ix)-n-12) {
			return nil, fmt.Errorf("%w: run index", ErrCorrupt)
		}
		b := blockRef{first: append([]byte(nil), ix[n:n+intconv.To[int](kl)]...)}
		p := n + intconv.To[int](kl)
		b.off = int64(binary.LittleEndian.Uint64(ix[p:]))
		b.n = binary.LittleEndian.Uint32(ix[p+8:])
		r.index = append(r.index, b)
		ix = ix[p+12:]
	}
	if len(r.index) != nBlocks {
		return nil, fmt.Errorf("%w: run index has %d blocks, footer says %d", ErrCorrupt, len(r.index), nBlocks)
	}
	if r.head, err = readChecked(f, headOff, headLen); err != nil {
		return nil, fmt.Errorf("head: %w", err)
	}
	return r, nil
}

// readChecked reads n bytes at off whose last 4 bytes are a CRC32C of the rest, and returns the payload.
func readChecked(f File, off, n int64) ([]byte, error) {
	b := make([]byte, n)
	if _, err := f.ReadAt(b, off); err != nil && !errors.Is(err, io.EOF) {
		return nil, err
	}
	if crc32.Checksum(b[:n-4], crcTable) != binary.LittleEndian.Uint32(b[n-4:]) {
		return nil, ErrCorrupt
	}
	return b[:n-4], nil
}

// Count is the number of entries.
func (r *RunReader) Count() int64 { return r.count }

// Blocks is the number of data blocks.
func (r *RunReader) Blocks() int { return len(r.index) }

// Head is the head blob written by Finish (shared: do not modify).
func (r *RunReader) Head() []byte { return r.head }

// Bytes is the file size.
func (r *RunReader) Bytes() int64 { return r.size }

func (r *RunReader) readBlock(i int) ([]byte, error) {
	b := r.index[i]
	buf, err := readChecked(r.f, b.off, int64(b.n))
	if err != nil {
		return nil, fmt.Errorf("%w: block %d", ErrCorrupt, i)
	}
	return buf, nil
}

// decode walks the entries of a verified block; fn returns false to stop.
func decodeBlock(blk []byte, fn func(k, v []byte) bool) error {
	if len(blk) < 4 {
		return ErrCorrupt
	}
	n := int(binary.LittleEndian.Uint32(blk))
	p := blk[4:]
	for i := 0; i < n; i++ {
		kl, a := binary.Uvarint(p)
		if a <= 0 {
			return ErrCorrupt
		}
		vl, b := binary.Uvarint(p[a:])
		if b <= 0 {
			return ErrCorrupt
		}
		// The two lengths are checked against the remaining bytes one at a
		// time: kl+vl is unsigned and a damaged block can name two lengths
		// whose sum wraps (2^63 and 2^63 sum to 0), which passed a check on
		// the sum and then sliced past the block.
		rest := intconv.To[uint64](len(p) - a - b)
		if kl > rest || vl > rest-kl {
			return ErrCorrupt
		}
		p = p[a+b:]
		if !fn(p[:kl], p[kl:kl+vl]) {
			return nil
		}
		p = p[kl+vl:]
	}
	return nil
}

// Get returns the value of key (a copy).
func (r *RunReader) Get(key []byte) ([]byte, bool, error) {
	i := sort.Search(len(r.index), func(i int) bool { return bytes.Compare(r.index[i].first, key) > 0 }) - 1
	if i < 0 {
		return nil, false, nil
	}
	blk, err := r.readBlock(i)
	if err != nil {
		return nil, false, err
	}
	var val []byte
	found := false
	err = decodeBlock(blk, func(k, v []byte) bool {
		switch c := bytes.Compare(k, key); {
		case c == 0:
			val, found = append([]byte(nil), v...), true
			return false
		case c > 0:
			return false
		}
		return true
	})
	return val, found, err
}

// Iter is a forward iterator.
type Iter struct {
	r    *RunReader
	blk  int
	ents []kv
	pos  int
	err  error
}

type kv struct{ k, v []byte }

// Iter returns an iterator positioned at the first key >= start (nil: the beginning).
func (r *RunReader) Iter(start []byte) *Iter {
	it := &Iter{r: r}
	i := 0
	if start != nil {
		i = sort.Search(len(r.index), func(i int) bool { return bytes.Compare(r.index[i].first, start) > 0 }) - 1
		if i < 0 {
			i = 0
		}
	}
	it.blk = i
	it.load()
	if start != nil {
		for it.pos < len(it.ents) && bytes.Compare(it.ents[it.pos].k, start) < 0 {
			it.pos++
		}
		if it.pos == len(it.ents) && it.err == nil {
			it.blk++
			it.load()
		}
	}
	return it
}

func (it *Iter) load() {
	it.ents, it.pos = it.ents[:0], 0
	if it.blk >= len(it.r.index) || it.err != nil {
		return
	}
	blk, err := it.r.readBlock(it.blk)
	if err != nil {
		it.err = err
		return
	}
	// entries alias blk, which this iterator owns (readChecked allocates per call)
	it.err = decodeBlock(blk, func(k, v []byte) bool { it.ents = append(it.ents, kv{k, v}); return true })
}

// Next returns the next entry; the slices stay valid until the following block is loaded (copy to keep).
func (it *Iter) Next() (key, val []byte, ok bool) {
	for it.err == nil && it.pos >= len(it.ents) {
		if it.blk+1 >= len(it.r.index) {
			return nil, nil, false
		}
		it.blk++
		it.load()
	}
	if it.err != nil || it.pos >= len(it.ents) {
		return nil, nil, false
	}
	e := it.ents[it.pos]
	it.pos++
	return e.k, e.v, true
}

// Err is the first error met (a corrupt block).
func (it *Iter) Err() error { return it.err }

// Verify reads and checks every block; it returns the indexes of corrupt blocks (nil = all good).
func (r *RunReader) Verify() []int {
	var bad []int
	for i := range r.index {
		blk, err := r.readBlock(i)
		if err != nil || decodeBlock(blk, func(k, v []byte) bool { return true }) != nil {
			bad = append(bad, i)
		}
	}
	return bad
}
