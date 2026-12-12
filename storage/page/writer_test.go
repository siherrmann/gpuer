package page

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/core/agg"
)

func TestPageError_Error(t *testing.T) {
	t.Run("names the page and the cause", func(t *testing.T) {
		assert.Equal(t, "page 7: "+ErrPageCorrupt.Error(), (&PageError{7, ErrPageCorrupt}).Error())
	})
}

func TestPageError_Unwrap(t *testing.T) {
	t.Run("the cause is reachable with errors.Is", func(t *testing.T) {
		var err error = &PageError{7, ErrTruncated}
		assert.ErrorIs(t, err, ErrTruncated)
		assert.NotErrorIs(t, err, ErrPageCorrupt)
	})
}

func TestNewWriter(t *testing.T) {
	t.Run("creates the page file", func(t *testing.T) {
		dir := t.TempDir()
		w, err := NewWriter(filepath.Join(dir, "a"), WriterOptions{})
		require.NoError(t, err)
		defer w.Abort()
		assert.FileExists(t, filepath.Join(dir, "a.pages"))
	})

	t.Run("fills in the default page and segment size", func(t *testing.T) {
		w := newWriter(t, WriterOptions{})
		defer w.Abort()
		assert.Equal(t, 64<<10, w.o.PageBytes)
		assert.Equal(t, 4096, w.o.SegNodes)
	})

	t.Run("refuses options no page can satisfy", func(t *testing.T) {
		dir := t.TempDir()
		_, err := NewWriter(filepath.Join(dir, "a"), WriterOptions{PageBytes: 32})
		assert.ErrorContains(t, err, "bad writer options")
		_, err = NewWriter(filepath.Join(dir, "a"), WriterOptions{HeadBytes: -1})
		assert.ErrorContains(t, err, "bad writer options")
	})

	t.Run("an earlier sealed set does not survive a rebuild", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 50)
		for _, ext := range []string{".top", ".map", ".head"} {
			require.FileExists(t, path+ext)
		}
		w, err := NewWriter(path, WriterOptions{PageBytes: 1024})
		require.NoError(t, err)
		defer w.Abort()
		for _, ext := range []string{".top", ".map", ".head"} {
			assert.NoFileExistsf(t, path+ext, "stale %s", ext)
		}
	})
}

func TestWriter_Capacity(t *testing.T) {
	t.Run("is the page minus the count and the checksum", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 1024})
		defer w.Abort()
		assert.Equal(t, 1024-2-SumBytes, w.Capacity())
	})
}

func TestWriter_Pages(t *testing.T) {
	w := newWriter(t, WriterOptions{PageBytes: 256})
	defer w.Abort()

	t.Run("an empty writer has no page", func(t *testing.T) {
		assert.Zero(t, w.Pages())
	})

	t.Run("the open page counts", func(t *testing.T) {
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		assert.Equal(t, 1, w.Pages())
	})

	t.Run("a cut page stays counted", func(t *testing.T) {
		require.NoError(t, w.Cut())
		assert.Equal(t, 1, w.Pages())
		_, err := w.Add(1, []byte("y"), nil)
		require.NoError(t, err)
		assert.Equal(t, 2, w.Pages())
	})
}

func TestWriter_Nodes(t *testing.T) {
	t.Run("counts the records added", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		assert.Zero(t, w.Nodes())
		for i := int32(0); i < 5; i++ {
			_, err := w.Add(i, []byte("x"), nil)
			require.NoError(t, err)
		}
		assert.Equal(t, int64(5), w.Nodes())
	})

	t.Run("a rejected record is not counted", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(0, make([]byte, 256), nil)
		require.Error(t, err)
		assert.Zero(t, w.Nodes())
	})
}

func TestWriter_Fits(t *testing.T) {
	t.Run("reports what still goes into the open page", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		assert.True(t, w.Fits(256-2-12-SumBytes))
		assert.False(t, w.Fits(256-2-12-SumBytes+1))
	})
}

func TestWriter_fits(t *testing.T) {
	t.Run("accounts for the slot entry of the record", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		max := 256 - 2 - 12 - SumBytes
		_, err := w.Add(0, make([]byte, max-20), nil)
		require.NoError(t, err)
		assert.True(t, w.fits(20-12))
		assert.False(t, w.fits(20-12+1), "a second record also costs 12 bytes of index")
	})

	t.Run("a page holds at most 65535 records", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 1 << 20, SegNodes: 1 << 16})
		defer w.Abort()
		for i := 0; i < 65535; i++ {
			_, err := w.Add(int32(i), nil, nil)
			require.NoError(t, err)
		}
		assert.False(t, w.fits(0), "the u16 count is full")
	})
}

func TestWriter_Add(t *testing.T) {
	t.Run("returns the page the record landed on", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		p, err := w.Add(0, make([]byte, 200), nil)
		require.NoError(t, err)
		assert.Zero(t, p)
		p, err = w.Add(1, make([]byte, 200), nil)
		require.NoError(t, err)
		assert.Equal(t, 1, p, "the second record cuts a page first")
	})

	t.Run("refuses a record no page can hold", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(0, make([]byte, 256), nil)
		assert.ErrorIs(t, err, ErrRecordTooBig)
	})

	t.Run("refuses a node added twice", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(7, []byte("x"), nil)
		require.NoError(t, err)
		_, err = w.Add(7, []byte("y"), nil)
		assert.ErrorIs(t, err, ErrDuplicate)
	})

	t.Run("refuses a negative node id", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(-1, []byte("x"), nil)
		assert.ErrorContains(t, err, "negative node id")
	})

	t.Run("refuses a head contribution without a head region", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(0, []byte("x"), []byte("h"))
		assert.ErrorContains(t, err, "no HeadBytes/HeadMerge")
	})

	t.Run("refuses a merged head larger than the head region", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256, HeadBytes: 4,
			HeadMerge: func(acc, part []byte) []byte { return append(acc, part...) }})
		defer w.Abort()
		_, err := w.Add(0, []byte("x"), []byte("12345"))
		assert.ErrorContains(t, err, "exceeds HeadBytes")
	})

	t.Run("refuses a record after Close", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		require.NoError(t, w.Close())
		_, err := w.Add(0, []byte("x"), nil)
		assert.ErrorContains(t, err, "writer closed")
	})

	t.Run("copies the record, so the caller may reuse the buffer", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		rec := []byte("abc")
		_, err := w.Add(0, rec, nil)
		require.NoError(t, err)
		copy(rec, "xyz")
		require.NoError(t, w.Close())
		r := openReader(t, w.path)
		got, err := r.Get(0, make([]byte, 256))
		require.NoError(t, err)
		assert.Equal(t, []byte("abc"), got)
	})

	t.Run("ids may be sparse and arrive in any order", func(t *testing.T) {
		rnd := rand.New(rand.NewSource(42))
		const pageBytes = 2048
		for trial := 0; trial < 4; trial++ {
			path := filepath.Join(t.TempDir(), "w")
			w, err := NewWriter(path, WriterOptions{PageBytes: pageBytes, SegNodes: 64, HeadBytes: 8, HeadMerge: sumMerge})
			require.NoError(t, err)
			oracle, pageOf, headWant := map[int32][]byte{}, map[int32]int{}, map[int]uint64{}
			maxID := 200 + rnd.Intn(3000)
			ids := rnd.Perm(maxID)
			for _, id := range ids[:len(ids)*(30+rnd.Intn(70))/100] {
				rec := randRec(rnd, 400)
				c := uint64(1 + rnd.Intn(5))
				p, err := w.Add(int32(id), rec, agg.Count{}.Put(nil, c))
				require.NoError(t, err)
				oracle[int32(id)], pageOf[int32(id)] = rec, p
				headWant[p] += c
			}
			require.NoError(t, w.Close())

			r, err := OpenReader(path, false)
			require.NoError(t, err)
			buf := make([]byte, pageBytes)
			for id, rec := range oracle {
				got, err := r.Get(id, buf)
				require.NoErrorf(t, err, "node %d", id)
				require.Equalf(t, rec, got, "node %d", id)
				p, err := r.PageOf(id)
				require.NoError(t, err)
				require.Equalf(t, pageOf[id], p, "node %d", id)
			}
			for p := 0; p < w.Pages(); p++ {
				v, _, err := agg.Count{}.Get(r.Head(p))
				require.NoErrorf(t, err, "page %d", p)
				require.Equalf(t, headWant[p], v, "page %d", p)
			}
			for id := int32(0); id < int32(maxID); id++ {
				if _, ok := oracle[id]; ok {
					continue
				}
				_, err := r.Get(id, buf)
				require.Errorf(t, err, "absent id %d", id)
			}
			require.Empty(t, r.Verify(buf))
			require.NoError(t, r.Close())
		}
	})

	t.Run("in layout order it writes what WriteFile writes", func(t *testing.T) {
		// The Writer's page structure is File's: written in layout order with Cut
		// at the layout's page boundaries it produces a byte-identical .map, the
		// same first 24 bytes of .top and the same .pages except the 4 checksum
		// bytes at the end of every page, which WriteFile leaves zero.
		const pageBytes, segNodes = 4096, 256
		for _, seed := range []int64{1, 2, 3} {
			rnd := rand.New(rand.NewSource(seed))
			n := 700 + rnd.Intn(500)
			recs := make([][]byte, n)
			size := make([]uint32, n)
			for v := range recs {
				recs[v] = randRec(rnd, 300)
				size[v] = uint32(len(recs[v]) + 12)
			}
			l := PackOrder(RandomOrder(n, seed), size, pageBytes-2-SumBytes)
			dir := t.TempDir()
			ref, out := filepath.Join(dir, "ref"), filepath.Join(dir, "out")
			require.NoError(t, WriteFile(ref, l, pageBytes, segNodes, func(v int32) []byte { return recs[v] }))

			w, err := NewWriter(out, WriterOptions{PageBytes: pageBytes, SegNodes: segNodes})
			require.NoError(t, err)
			cur := 0
			for _, v := range l.Order() { // nodes sorted by page, then id: exactly WriteFile's order
				if int(l.Page[v]) != cur {
					require.NoError(t, w.Cut())
					cur = int(l.Page[v])
				}
				p, err := w.Add(v, recs[v], nil)
				require.NoError(t, err)
				require.Equalf(t, cur, p, "Add returned page %d, the layout says %d", p, cur)
			}
			require.NoError(t, w.Close())
			require.Equal(t, l.NPages, w.Pages())

			a, err := os.ReadFile(ref + ".pages")
			require.NoError(t, err)
			b, err := os.ReadFile(out + ".pages")
			require.NoError(t, err)
			require.Len(t, b, len(a))
			for p := 0; p < l.NPages; p++ {
				pa, pb := a[p*pageBytes:(p+1)*pageBytes], b[p*pageBytes:(p+1)*pageBytes]
				require.Equalf(t, pa[:pageBytes-SumBytes], pb[:pageBytes-SumBytes], "seed %d page %d", seed, p)
				require.Equal(t, make([]byte, SumBytes), pa[pageBytes-SumBytes:], "WriteFile leaves the padding zero")
			}
			ma, _ := os.ReadFile(ref + ".map")
			mb, _ := os.ReadFile(out + ".map")
			require.Equalf(t, ma, mb, "seed %d: .map differs", seed)
			ta, _ := os.ReadFile(ref + ".top")
			tb, _ := os.ReadFile(out + ".top")
			require.Equalf(t, ta, tb[:24], "seed %d: .top differs", seed)

			f, err := OpenFile(out, false) // the unchanged File reads a Writer set
			require.NoError(t, err)
			buf := make([]byte, pageBytes)
			for v := 0; v < n; v++ {
				got, err := f.Get(int32(v), buf)
				require.NoErrorf(t, err, "node %d", v)
				require.Equalf(t, recs[v], got, "node %d", v)
			}
			require.NoError(t, f.Close())
		}
	})
}

func TestWriter_SetHead(t *testing.T) {
	opts := WriterOptions{PageBytes: 256, HeadBytes: 8, HeadMerge: sumMerge}

	t.Run("overrides what the merge accumulated", func(t *testing.T) {
		w := newWriter(t, opts)
		_, err := w.Add(0, []byte("x"), agg.Count{}.Put(nil, 5))
		require.NoError(t, err)
		require.NoError(t, w.SetHead(agg.Count{}.Put(nil, 99)))
		require.NoError(t, w.Close())
		v, _, err := agg.Count{}.Get(openReader(t, w.path).Head(0))
		require.NoError(t, err)
		assert.Equal(t, uint64(99), v)
	})

	t.Run("refuses a head larger than the head region", func(t *testing.T) {
		w := newWriter(t, opts)
		defer w.Abort()
		assert.ErrorContains(t, w.SetHead(make([]byte, 9)), "exceeds HeadBytes")
	})

	t.Run("a head set on one page does not carry into the next", func(t *testing.T) {
		w := newWriter(t, opts)
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.SetHead(agg.Count{}.Put(nil, 99)))
		require.NoError(t, w.Cut())
		_, err = w.Add(1, []byte("y"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		r := openReader(t, w.path)
		assert.Equal(t, make([]byte, 8), r.Head(1), "a page nothing contributed to has an empty head")
	})
}

func TestWriter_Cut(t *testing.T) {
	t.Run("an empty page is not written", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		require.NoError(t, w.Cut())
		require.NoError(t, w.Cut())
		assert.Zero(t, w.Pages())
	})

	t.Run("writes the page with its checksum over the whole page", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		_, err := w.Add(0, []byte("abc"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Cut())
		require.NoError(t, w.Close())
		b, err := os.ReadFile(w.path + ".pages")
		require.NoError(t, err)
		require.Len(t, b, 256)
		assert.Equal(t, crc32.Checksum(b[:256-SumBytes], sumTable), binary.LittleEndian.Uint32(b[256-SumBytes:]))
		assert.Equal(t, uint16(1), binary.LittleEndian.Uint16(b))
	})

	t.Run("the next record starts a new page", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Cut())
		p, err := w.Add(1, []byte("y"), nil)
		require.NoError(t, err)
		assert.Equal(t, 1, p)
	})

	t.Run("leaves no record of the cut page behind", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(0, bytes.Repeat([]byte("x"), 100), nil)
		require.NoError(t, err)
		require.NoError(t, w.Cut())
		assert.Empty(t, w.cur)
		assert.Zero(t, w.used)
	})
}

func TestWriter_Sync(t *testing.T) {
	t.Run("the pages written so far are on disk", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Cut())
		require.NoError(t, w.Sync())
		st, err := os.Stat(w.path + ".pages")
		require.NoError(t, err)
		assert.Equal(t, int64(256), st.Size())
	})

	t.Run("the open page is not made durable", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		defer w.Abort()
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Sync())
		st, err := os.Stat(w.path + ".pages")
		require.NoError(t, err)
		assert.Zero(t, st.Size())
	})
}

func TestWriter_Close(t *testing.T) {
	t.Run("cuts the last page and seals the set", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256, HeadBytes: 8, HeadMerge: sumMerge})
		_, err := w.Add(0, []byte("x"), agg.Count{}.Put(nil, 1))
		require.NoError(t, err)
		require.NoError(t, w.Close())
		for _, ext := range []string{".pages", ".head", ".map", ".top"} {
			assert.FileExistsf(t, w.path+ext, "missing %s", ext)
		}
		assert.Equal(t, int64(1), openReader(t, w.path).Pages, "the open page was cut")
	})

	t.Run("writes no head file without a head region", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		assert.NoFileExists(t, w.path+".head")
		assert.Zero(t, openReader(t, w.path).ResidentBytes())
	})

	t.Run("the top file carries the extension and its checksum", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 50)
		top, err := os.ReadFile(path + ".top")
		require.NoError(t, err)
		require.Len(t, top, topLenExt)
		assert.Equal(t, extMagic, string(top[24:28]))
		assert.Equal(t, uint32(extVer), binary.LittleEndian.Uint32(top[28:]))
		assert.Equal(t, uint32(8), binary.LittleEndian.Uint32(top[32:]), "HeadBytes")
		assert.Equal(t, crc32.Checksum(top[:topLenExt-4], sumTable), binary.LittleEndian.Uint32(top[topLenExt-4:]))
	})

	t.Run("the node count is the id range, as WriteFile writes it", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256, SegNodes: 32})
		_, err := w.Add(40, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		r := openReader(t, w.path)
		assert.Equal(t, int64(41), r.Nodes)
		assert.Equal(t, 2, len(mustReadMap(t, w.path))/32, "a segment per 32 ids up to the highest")
	})

	t.Run("an empty writer seals an empty set", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		require.NoError(t, w.Close())
		r := openReader(t, w.path)
		assert.Zero(t, r.Pages)
		_, err := r.Get(0, make([]byte, 256))
		assert.Error(t, err)
	})

	t.Run("closing twice is an error", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		require.NoError(t, w.Close())
		assert.ErrorContains(t, w.Close(), "writer closed")
	})

	t.Run("a record filling a page exactly needs no second one", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		_, err := w.Add(0, make([]byte, 256-2-12-SumBytes), nil)
		require.NoError(t, err)
		_, err = w.Add(1, []byte("y"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		assert.Equal(t, int64(2), openReader(t, w.path).Pages)
	})

	t.Run("more than 65535 records span pages whatever their size", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 1 << 20, SegNodes: 1 << 16})
		for i := 0; i < 70000; i++ {
			_, err := w.Add(int32(i), nil, nil)
			require.NoError(t, err)
		}
		require.NoError(t, w.Close())
		assert.Equal(t, 2, w.Pages(), "the u16 count caps a page at 65535 records")
	})
}

// mustReadMap reads the node->page map of a sealed set as int32s.
func mustReadMap(t *testing.T, path string) []int32 {
	t.Helper()
	b, err := os.ReadFile(path + ".map")
	require.NoError(t, err)
	out := make([]int32, len(b)/4)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out
}

func TestWriter_Abort(t *testing.T) {
	t.Run("removes every file of the set", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 50)
		w, err := NewWriter(path, WriterOptions{PageBytes: 1024})
		require.NoError(t, err)
		_, err = w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		w.Abort()
		for _, ext := range []string{".pages", ".head", ".map", ".top", ".top.tmp"} {
			assert.NoFileExistsf(t, path+ext, "Abort left %s", ext)
		}
	})

	t.Run("aborting twice is harmless", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		w.Abort()
		assert.NotPanics(t, w.Abort)
	})

	t.Run("an aborted writer accepts no more records", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		w.Abort()
		_, err := w.Add(0, []byte("x"), nil)
		assert.ErrorContains(t, err, "writer closed")
	})
}

func TestWriteSynced(t *testing.T) {
	t.Run("writes the bytes and they are on disk", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "f")
		require.NoError(t, writeSynced(path, []byte("hello")))
		b, err := os.ReadFile(path)
		require.NoError(t, err)
		assert.Equal(t, []byte("hello"), b)
	})

	t.Run("reports a path it cannot create", func(t *testing.T) {
		assert.Error(t, writeSynced(filepath.Join(t.TempDir(), "no", "such", "f"), nil))
	})
}

func TestRenameRetry(t *testing.T) {
	t.Run("renames the file", func(t *testing.T) {
		dir := t.TempDir()
		old, new := filepath.Join(dir, "a"), filepath.Join(dir, "b")
		require.NoError(t, os.WriteFile(old, []byte("x"), 0o644))
		require.NoError(t, renameRetry(old, new))
		assert.NoFileExists(t, old)
		assert.FileExists(t, new)
	})

	t.Run("gives up and reports the last error", func(t *testing.T) {
		dir := t.TempDir()
		err := renameRetry(filepath.Join(dir, "missing"), filepath.Join(dir, "b"))
		assert.True(t, errors.Is(err, os.ErrNotExist), "got %v", err)
	})
}

func BenchmarkWriter_Add(b *testing.B) {
	rec := make([]byte, 150)
	w, err := NewWriter(filepath.Join(b.TempDir(), "w"), WriterOptions{PageBytes: 64 << 10})
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(rec)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := w.Add(int32(i), rec, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	if err := w.Close(); err != nil {
		b.Fatal(err)
	}
}
