package page

import (
	"encoding/binary"
	"errors"
	"io"
	"os"
	"sync"

	"github.com/siherrmann/gpuer/core/intconv"
)

// File is a read-only paged record store: data pages of PageBytes holding node records, plus a two-level
// node->page map (segments of SegNodes nodes). Opening reads only a small top directory (O(segments)), never the
// records or the segment maps: open time is constant in the number of nodes, a lookup costs one segment-map read
// (cached) plus one page read. It is the "open without rebuild" building block; the layout (which node goes to which
// page) is decided elsewhere (Layout).
//
// Format: <path>.pages (page i at i*PageBytes: u16 count, then count * (u32 node, u32 offset, u32 length), then the
// bytes), <path>.map (segment s: SegNodes * int32 page id at s*SegNodes*4), <path>.top (u32 pageBytes, u32 segNodes,
// u64 nodes, u64 pages).
type File struct {
	PageBytes, SegNodes int
	Nodes, Pages        int64
	pages, mp           *os.File
	mu                  sync.Mutex
	seg                 map[int][]int32
}

// WriteFile writes the layout of nodes with record(v) as payload. Pages must hold the records (records larger than
// a page are rejected). It streams page by page.
func WriteFile(path string, l Layout, pageBytes, segNodes int, record func(v int32) []byte) error {
	pf, err := os.Create(path + ".pages") // #nosec G304 -- the caller names the file
	if err != nil {
		return err
	}
	defer pf.Close()
	byPage := l.Order() // nodes sorted by page
	buf := make([]byte, pageBytes)
	i := 0
	for p := 0; p < l.NPages; p++ {
		j := i
		for j < len(byPage) && int(l.Page[byPage[j]]) == p {
			j++
		}
		cnt := j - i
		hdr := 2 + cnt*12
		off := hdr
		for k := range buf {
			buf[k] = 0
		}
		binary.LittleEndian.PutUint16(buf, uint16(cnt))
		for k := 0; k < cnt; k++ {
			v := byPage[i+k]
			rec := record(v)
			if off+len(rec) > pageBytes {
				return errors.New("page: record does not fit")
			}
			e := 2 + k*12
			binary.LittleEndian.PutUint32(buf[e:], uint32(v))
			binary.LittleEndian.PutUint32(buf[e+4:], uint32(off))
			binary.LittleEndian.PutUint32(buf[e+8:], intconv.To[uint32](len(rec)))
			copy(buf[off:], rec)
			off += len(rec)
		}
		if _, err := pf.Write(buf); err != nil {
			return err
		}
		i = j
	}
	mf, err := os.Create(path + ".map") // #nosec G304 -- the caller names the file
	if err != nil {
		return err
	}
	defer mf.Close()
	n := len(l.Page)
	seg := make([]byte, segNodes*4)
	for s := 0; s*segNodes < n; s++ {
		for k := 0; k < segNodes; k++ {
			v := s*segNodes + k
			x := int32(-1)
			if v < n {
				x = l.Page[v]
			}
			binary.LittleEndian.PutUint32(seg[k*4:], uint32(x))
		}
		if _, err := mf.Write(seg); err != nil {
			return err
		}
	}
	if err := errors.Join(pf.Close(), mf.Close()); err != nil {
		return err
	}
	top := make([]byte, 24)
	binary.LittleEndian.PutUint32(top, intconv.To[uint32](pageBytes))
	binary.LittleEndian.PutUint32(top[4:], intconv.To[uint32](segNodes))
	binary.LittleEndian.PutUint64(top[8:], uint64(n))
	binary.LittleEndian.PutUint64(top[16:], intconv.To[uint64](l.NPages))
	return os.WriteFile(path+".top", top, 0o600)
}

// maxSegMapBytes bounds the segment map one PageOf call allocates. The nodes per
// segment come out of the top file, so a damaged one would otherwise ask for
// gigabytes; 64 MiB is 16 million nodes in a SINGLE segment, four orders of
// magnitude past the 4096 the writer defaults to.
const maxSegMapBytes = 64 << 20

// OpenFile opens a File. direct selects unbuffered reads of the page file (Windows).
func OpenFile(path string, direct bool) (*File, error) {
	top, err := os.ReadFile(path + ".top") // #nosec G304 -- the caller names the file
	if err != nil || len(top) < 24 {
		return nil, errors.New("page: bad top file")
	}
	f := &File{PageBytes: int(binary.LittleEndian.Uint32(top)), SegNodes: int(binary.LittleEndian.Uint32(top[4:])),
		Nodes: int64(binary.LittleEndian.Uint64(top[8:])), Pages: int64(binary.LittleEndian.Uint64(top[16:])), seg: map[int][]int32{}}
	// The top file is on disk and may be damaged: a zero PageBytes or SegNodes
	// divides by zero in PageOf and in Reader, and SegNodes sizes the segment-map
	// allocation of every later lookup.
	if f.PageBytes <= 0 || f.SegNodes <= 0 || f.Nodes < 0 || f.Pages < 0 || int64(f.SegNodes)*4 > maxSegMapBytes {
		return nil, errors.New("page: bad top file")
	}
	if direct {
		f.pages, err = OpenDirect(path + ".pages")
	} else {
		f.pages, err = os.Open(path + ".pages") // #nosec G304 -- the caller names the file
	}
	if err != nil {
		return nil, err
	}
	if f.mp, err = os.Open(path + ".map"); err != nil { // #nosec G304 -- the caller names the file
		_ = f.pages.Close()
		return nil, err
	}
	return f, nil
}

// Close closes the files.
func (f *File) Close() error { return errors.Join(f.mp.Close(), f.pages.Close()) }

// PageOf returns the page of node v (loads the segment map on first use).
func (f *File) PageOf(v int32) (int, error) {
	s := int(v) / f.SegNodes
	f.mu.Lock()
	m, ok := f.seg[s]
	f.mu.Unlock()
	if !ok {
		b := make([]byte, f.SegNodes*4)
		if _, err := f.mp.ReadAt(b, int64(s)*int64(f.SegNodes)*4); err != nil && err != io.EOF {
			return 0, err
		}
		m = make([]int32, f.SegNodes)
		for i := range m {
			m[i] = int32(binary.LittleEndian.Uint32(b[i*4:]))
		}
		f.mu.Lock()
		f.seg[s] = m
		f.mu.Unlock()
	}
	return int(m[int(v)%f.SegNodes]), nil
}

// ReadPage reads page p into buf (len PageBytes, aligned for direct files).
func (f *File) ReadPage(p int, buf []byte) error {
	_, err := f.pages.ReadAt(buf[:f.PageBytes], int64(p)*int64(f.PageBytes))
	return err
}

// Record extracts node v's record from a page buffer (a view into buf). A page
// read off disk may be damaged, so a directory that does not fit the buffer, or
// a record that does not lie inside it, reads as "not on this page" rather than
// slicing past the end.
func Record(buf []byte, v int32) ([]byte, bool) {
	if len(buf) < 2 {
		return nil, false
	}
	cnt := int(binary.LittleEndian.Uint16(buf))
	for k := 0; k < cnt; k++ {
		e := 2 + k*12
		if e+12 > len(buf) {
			return nil, false
		}
		if int32(binary.LittleEndian.Uint32(buf[e:])) == v {
			off := int(binary.LittleEndian.Uint32(buf[e+4:]))
			n := int(binary.LittleEndian.Uint32(buf[e+8:]))
			if off+n > len(buf) {
				return nil, false
			}
			return buf[off : off+n], true
		}
	}
	return nil, false
}

// Get reads node v's record through the page file (one segment-map read when cold, one page read).
func (f *File) Get(v int32, buf []byte) ([]byte, error) {
	p, err := f.PageOf(v)
	if err != nil {
		return nil, err
	}
	if err := f.ReadPage(p, buf); err != nil {
		return nil, err
	}
	r, ok := Record(buf, v)
	if !ok {
		return nil, errors.New("page: node not on its page")
	}
	return r, nil
}
