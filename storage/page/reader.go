package page

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
)

// Reader reads a file set sealed by Writer: everything File does (it is embedded and its map/page access is reused) plus
// per-page checksum verification, the resident head region and detection of truncated or damaged pages. Opening reads the
// top file, the head file (HeadBytes * pages, verified as a whole) and the directory of the map; it never reads a data
// page. All methods are safe for concurrent use (positioned reads).
type Reader struct {
	*File
	HeadBytes int
	heads     []byte
	filePages int64 // complete pages actually present in the page file
}

// OpenReader opens a Writer file set. direct selects unbuffered page reads (Windows), as in OpenFile; buffers passed to the
// read methods must then be 4 KiB aligned (AlignedBuf).
func OpenReader(path string, direct bool) (*Reader, error) {
	top, err := os.ReadFile(path + ".top") // #nosec G304 -- the caller names the file
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrNotSealed, err)
	}
	if len(top) < topLenExt || string(top[24:28]) != extMagic {
		return nil, ErrNotSealed
	}
	if crc32.Checksum(top[:topLenExt-4], sumTable) != binary.LittleEndian.Uint32(top[topLenExt-4:]) {
		return nil, fmt.Errorf("page: top file damaged")
	}
	if v := binary.LittleEndian.Uint32(top[28:]); v != extVer {
		return nil, fmt.Errorf("page: writer format version %d not supported", v)
	}
	r := &Reader{HeadBytes: int(binary.LittleEndian.Uint32(top[32:]))}
	if r.File, err = OpenFile(path, direct); err != nil {
		return nil, err
	}
	if st, err := os.Stat(path + ".pages"); err == nil {
		r.filePages = st.Size() / int64(r.PageBytes)
	}
	if r.HeadBytes > 0 {
		b, err := os.ReadFile(path + ".head") // #nosec G304 -- the caller names the file
		if err != nil {
			_ = r.File.Close()
			return nil, fmt.Errorf("%w: %v", ErrHeadCorrupt, err)
		}
		want := 16 + int(r.Pages)*r.HeadBytes + 4
		if len(b) != want || string(b[:4]) != headMagic ||
			crc32.Checksum(b[:len(b)-4], sumTable) != binary.LittleEndian.Uint32(b[len(b)-4:]) ||
			int(binary.LittleEndian.Uint32(b[4:])) != r.HeadBytes || int64(binary.LittleEndian.Uint64(b[8:])) != r.Pages {
			_ = r.File.Close()
			return nil, ErrHeadCorrupt
		}
		r.heads = b[16 : len(b)-4]
	}
	return r, nil
}

// Head returns the head bytes of page p (a view; nil if the file has no head region).
func (r *Reader) Head(p int) []byte {
	if r.HeadBytes == 0 || p < 0 || int64(p) >= r.Pages {
		return nil
	}
	return r.heads[p*r.HeadBytes : (p+1)*r.HeadBytes]
}

// ResidentBytes is the memory held by the head region.
func (r *Reader) ResidentBytes() int { return len(r.heads) }

// ReadPageChecked reads page p into buf (len >= PageBytes) and verifies its checksum. Errors are *PageError wrapping
// ErrTruncated (page beyond the end of the file or cut short) or ErrPageCorrupt.
func (r *Reader) ReadPageChecked(p int, buf []byte) error {
	if p < 0 || int64(p) >= r.Pages {
		return fmt.Errorf("page: page %d out of range [0,%d)", p, r.Pages)
	}
	n, err := r.pages.ReadAt(buf[:r.PageBytes], int64(p)*int64(r.PageBytes))
	if n < r.PageBytes {
		if err == nil || errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
			return &PageError{p, ErrTruncated}
		}
		return err
	}
	if err != nil && !errors.Is(err, io.EOF) {
		return err
	}
	return checkPage(p, buf[:r.PageBytes])
}

func checkPage(p int, b []byte) error {
	n := len(b)
	if crc32.Checksum(b[:n-SumBytes], sumTable) != binary.LittleEndian.Uint32(b[n-SumBytes:]) {
		return &PageError{p, ErrPageCorrupt}
	}
	// a page that passes its checksum is structurally valid unless the writer was buggy; still never trust offsets blindly
	cnt := int(binary.LittleEndian.Uint16(b))
	if 2+cnt*12 > n-SumBytes {
		return &PageError{p, ErrPageCorrupt}
	}
	return nil
}

// Get returns node v's record (a view into buf) after verifying the page checksum.
func (r *Reader) Get(v int32, buf []byte) ([]byte, error) {
	if v < 0 || int64(v) >= r.Nodes {
		return nil, fmt.Errorf("page: node %d not in file", v)
	}
	p, err := r.PageOf(v)
	if err != nil {
		return nil, err
	}
	if p < 0 {
		return nil, fmt.Errorf("page: node %d not in file", v)
	}
	if err := r.ReadPageChecked(p, buf); err != nil {
		return nil, err
	}
	rec, ok := Record(buf, v)
	if !ok {
		return nil, fmt.Errorf("page: node %d is not on its page %d (map and page disagree)", v, p)
	}
	return rec, nil
}

// Verify reads every page and returns the damaged ones (sorted). A page beyond the end of the file counts as truncated.
// It is the scrub / recovery check; cost is one sequential read of the file.
func (r *Reader) Verify(buf []byte) []*PageError {
	var bad []*PageError
	for p := 0; int64(p) < r.Pages; p++ {
		if err := r.ReadPageChecked(p, buf); err != nil {
			var pe *PageError
			if errors.As(err, &pe) {
				bad = append(bad, pe)
			} else {
				bad = append(bad, &PageError{p, err})
			}
		}
	}
	return bad
}
