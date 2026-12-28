package page

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/graph"
)

// byteRec is the record of node v: len bytes counting up from v.
func byteRec(size func(v int32) int) func(v int32) []byte {
	return func(v int32) []byte {
		b := make([]byte, size(v))
		for i := range b {
			b[i] = byte(int(v) + i)
		}
		return b
	}
}

// writeTriples writes 10 nodes of 3 bytes each over pages of 4 records. The pages are 4 KiB: an unbuffered read takes whole sectors.
func writeTriples(t *testing.T) (path string, pageBytes int) {
	t.Helper()
	path = filepath.Join(t.TempDir(), "f")
	pageBytes = 4096
	l := PackOrder(ArrivalOrder(10), nil, 4)
	require.NoError(t, WriteFile(path, l, pageBytes, 16, byteRec(func(int32) int { return 3 })))
	return
}

// openTriples opens the file writeTriples wrote.
func openTriples(t *testing.T) (*File, int) {
	t.Helper()
	path, pb := writeTriples(t)
	f, err := OpenFile(path, false)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	return f, pb
}

func TestWriteFile(t *testing.T) {
	t.Run("writes the three files of the set", func(t *testing.T) {
		path, _ := writeTriples(t)
		for _, ext := range []string{".pages", ".map", ".top"} {
			assert.FileExistsf(t, path+ext, "missing %s", ext)
		}
	})

	t.Run("the top file carries the geometry", func(t *testing.T) {
		path, pb := writeTriples(t)
		top, err := os.ReadFile(path + ".top")
		require.NoError(t, err)
		require.Len(t, top, 24)
		assert.Equal(t, uint32(pb), binary.LittleEndian.Uint32(top))
		assert.Equal(t, uint32(16), binary.LittleEndian.Uint32(top[4:]))
		assert.Equal(t, uint64(10), binary.LittleEndian.Uint64(top[8:]), "the node id range")
		assert.Equal(t, uint64(3), binary.LittleEndian.Uint64(top[16:]), "pages of 4 records for 10 nodes")
	})

	t.Run("the page file is one page per layout page", func(t *testing.T) {
		path, pb := writeTriples(t)
		st, err := os.Stat(path + ".pages")
		require.NoError(t, err)
		assert.Equal(t, int64(3*pb), st.Size())
	})

	t.Run("refuses a record that does not fit", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "f")
		l := PackOrder(ArrivalOrder(2), nil, 1)
		err := WriteFile(path, l, 64, 16, byteRec(func(int32) int { return 100 }))
		assert.ErrorContains(t, err, "does not fit")
	})

	t.Run("writes a layout no node is in", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "f")
		require.NoError(t, WriteFile(path, PackOrder(nil, nil, 4), 256, 16, byteRec(func(int32) int { return 1 })))
		f, err := OpenFile(path, false)
		require.NoError(t, err)
		defer f.Close()
		assert.Zero(t, f.Pages)
		assert.Zero(t, f.Nodes)
	})

	t.Run("round trips a clustered layout of real sizes", func(t *testing.T) {
		const n = 5000
		s := synthN(n)
		sz := make([]uint32, n) // 12 B of slot entry per record plus the 2 B count
		for v := range sz {
			sz[v] = s.Size[v] + 12
		}
		l := PackOrder(graph.DendrogramOrder(graph.Louvain(s.G, 1, 1), n), sz, 8192-2)
		path := filepath.Join(t.TempDir(), "x")
		require.NoError(t, WriteFile(path, l, 8192, 1024, byteRec(func(v int32) int { return int(s.Size[v]) })))

		f, err := OpenFile(path, false)
		require.NoError(t, err)
		defer f.Close()
		buf := make([]byte, 8192)
		for _, v := range []int32{0, 1, 77, 1023, 1024, 4999} {
			rec, err := f.Get(v, buf)
			require.NoErrorf(t, err, "node %d", v)
			require.Lenf(t, rec, int(s.Size[v]), "node %d", v)
			require.Equalf(t, byte(int(v)+3), rec[3], "node %d", v)
		}
	})
}

func TestOpenFile(t *testing.T) {
	t.Run("reads the geometry of the set", func(t *testing.T) {
		f, pb := openTriples(t)
		assert.Equal(t, pb, f.PageBytes)
		assert.Equal(t, 16, f.SegNodes)
		assert.Equal(t, int64(10), f.Nodes)
		assert.Equal(t, int64(3), f.Pages)
	})

	t.Run("reports a missing or too short top file", func(t *testing.T) {
		dir := t.TempDir()
		_, err := OpenFile(filepath.Join(dir, "nothing"), false)
		assert.ErrorContains(t, err, "bad top file")
		require.NoError(t, os.WriteFile(filepath.Join(dir, "short.top"), []byte("abc"), 0o644))
		_, err = OpenFile(filepath.Join(dir, "short"), false)
		assert.ErrorContains(t, err, "bad top file")
	})

	t.Run("refuses a geometry that cannot be addressed", func(t *testing.T) {
		// A page or segment size of zero divides by zero in PageOf and in the
		// Reader, and the nodes per segment size every segment-map allocation.
		path, _ := writeTriples(t)
		top, err := os.ReadFile(path + ".top")
		require.NoError(t, err)
		for _, c := range []struct {
			name string
			mut  func(b []byte)
		}{
			{"no page bytes", func(b []byte) { binary.LittleEndian.PutUint32(b, 0) }},
			{"no nodes per segment", func(b []byte) { binary.LittleEndian.PutUint32(b[4:], 0) }},
			{"more nodes per segment than a map may hold", func(b []byte) { binary.LittleEndian.PutUint32(b[4:], 1<<30) }},
			{"a node count past the signed range", func(b []byte) { binary.LittleEndian.PutUint64(b[8:], 1<<63) }},
		} {
			t.Run(c.name, func(t *testing.T) {
				b := append([]byte(nil), top...)
				c.mut(b)
				require.NoError(t, os.WriteFile(path+".top", b, 0o644))
				_, err := OpenFile(path, false)
				assert.ErrorContains(t, err, "bad top file")
			})
		}
	})

	t.Run("reports a missing page file", func(t *testing.T) {
		path, _ := writeTriples(t)
		require.NoError(t, os.Remove(path+".pages"))
		_, err := OpenFile(path, false)
		assert.Error(t, err)
	})

	t.Run("opens unbuffered when asked", func(t *testing.T) {
		path, _ := writeTriples(t)
		f, err := OpenFile(path, true)
		require.NoError(t, err)
		defer f.Close()
		rec, err := f.Get(0, AlignedBuf(f.PageBytes))
		require.NoError(t, err)
		assert.Equal(t, []byte{0, 1, 2}, rec)
	})
}

func TestFile_Close(t *testing.T) {
	t.Run("closes both files", func(t *testing.T) {
		path, _ := writeTriples(t)
		f, err := OpenFile(path, false)
		require.NoError(t, err)
		assert.NoError(t, f.Close())
		_, err = f.Get(0, make([]byte, f.PageBytes))
		assert.Error(t, err, "a closed file serves nothing")
	})
}

func TestFile_PageOf(t *testing.T) {
	f, _ := openTriples(t)

	t.Run("is the page of the layout", func(t *testing.T) {
		for v, want := range []int{0, 0, 0, 0, 1, 1, 1, 1, 2, 2} {
			p, err := f.PageOf(int32(v))
			require.NoErrorf(t, err, "node %d", v)
			require.Equalf(t, want, p, "node %d", v)
		}
	})

	t.Run("is -1 for a node the layout has no page for", func(t *testing.T) {
		p, err := f.PageOf(15) // inside the first segment, past the nodes
		require.NoError(t, err)
		assert.Equal(t, -1, p)
	})

	t.Run("a segment past the map reads as absent", func(t *testing.T) {
		p, err := f.PageOf(1000)
		require.NoError(t, err)
		assert.Zero(t, p, "a short read leaves the segment zero")
	})

	t.Run("caches the segment it loaded", func(t *testing.T) {
		_, err := f.PageOf(0)
		require.NoError(t, err)
		assert.Contains(t, f.seg, 0)
	})
}

func TestFile_ReadPage(t *testing.T) {
	f, pb := openTriples(t)

	t.Run("reads the page into the buffer", func(t *testing.T) {
		buf := make([]byte, pb)
		require.NoError(t, f.ReadPage(0, buf))
		assert.Equal(t, uint16(4), binary.LittleEndian.Uint16(buf))
	})

	t.Run("reports a page past the end of the file", func(t *testing.T) {
		assert.Error(t, f.ReadPage(99, make([]byte, pb)))
	})
}

func TestRecord(t *testing.T) {
	f, pb := openTriples(t)
	buf := make([]byte, pb)
	require.NoError(t, f.ReadPage(0, buf))

	t.Run("extracts the record of a node on the page", func(t *testing.T) {
		rec, ok := Record(buf, 2)
		require.True(t, ok)
		assert.Equal(t, []byte{2, 3, 4}, rec)
	})

	t.Run("reports a node that is not on the page", func(t *testing.T) {
		rec, ok := Record(buf, 9)
		assert.False(t, ok)
		assert.Nil(t, rec)
	})

	t.Run("the record is a view into the buffer", func(t *testing.T) {
		rec, ok := Record(buf, 2)
		require.True(t, ok)
		rec[0] = 99
		again, _ := Record(buf, 2)
		assert.Equal(t, byte(99), again[0])
	})

	t.Run("a damaged page reads as a node that is not on it", func(t *testing.T) {
		// Every one of these used to slice past the buffer instead.
		short := []byte{1}
		_, ok := Record(short, 0)
		assert.False(t, ok, "a page too short to hold its own count")

		dir := make([]byte, 8) // a count of one, no room for its entry
		binary.LittleEndian.PutUint16(dir, 1)
		_, ok = Record(dir, 0)
		assert.False(t, ok, "a directory that does not fit the page")

		past := make([]byte, 32)
		binary.LittleEndian.PutUint16(past, 1)
		binary.LittleEndian.PutUint32(past[2:], 0)      // node 0
		binary.LittleEndian.PutUint32(past[6:], 16)     // at offset 16
		binary.LittleEndian.PutUint32(past[10:], 1<<20) // of a megabyte
		_, ok = Record(past, 0)
		assert.False(t, ok, "a record that runs past the page")
	})
}

func TestFile_Get(t *testing.T) {
	f, pb := openTriples(t)

	t.Run("returns the record of every node", func(t *testing.T) {
		buf := make([]byte, pb)
		for v := int32(0); v < 10; v++ {
			rec, err := f.Get(v, buf)
			require.NoErrorf(t, err, "node %d", v)
			require.Equalf(t, []byte{byte(v), byte(v + 1), byte(v + 2)}, rec, "node %d", v)
		}
	})

	t.Run("reports a node the file does not hold", func(t *testing.T) {
		_, err := f.Get(15, make([]byte, pb))
		assert.Error(t, err)
	})
}

// FuzzRecord feeds the page-directory parser arbitrary page bytes: a page comes
// off disk and may be damaged, so no input may panic, and a record it hands back
// must be a range of the page it was read from.
func FuzzRecord(f *testing.F) {
	page := func(entries ...int32) []byte {
		buf := make([]byte, 64)
		binary.LittleEndian.PutUint16(buf, uint16(len(entries)))
		for k, v := range entries {
			e := 2 + k*12
			binary.LittleEndian.PutUint32(buf[e:], uint32(v))
			binary.LittleEndian.PutUint32(buf[e+4:], uint32(32))
			binary.LittleEndian.PutUint32(buf[e+8:], uint32(4))
		}
		return buf
	}
	f.Add(page(7), int32(7))
	f.Add(page(1, 2, 3), int32(3))
	f.Add([]byte(nil), int32(0))
	f.Add(make([]byte, 2), int32(0))
	f.Fuzz(func(t *testing.T, data []byte, v int32) {
		rec, ok := Record(data, v)
		if !ok {
			return
		}
		require.LessOrEqual(t, len(rec), len(data))
		if len(rec) == 0 {
			return
		}
		lo := uintptr(unsafe.Pointer(&data[0]))
		off := uintptr(unsafe.Pointer(&rec[0])) - lo
		require.LessOrEqual(t, off+uintptr(len(rec)), uintptr(len(data)), "the record runs past the page it is a view of")
	})
}
