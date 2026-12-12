package page

import (
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"math/rand"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// damagePages flips a data byte of every listed page of a sealed set.
func damagePages(t *testing.T, path string, pageBytes int, pages ...int) {
	t.Helper()
	raw, err := os.ReadFile(path + ".pages")
	require.NoError(t, err)
	for _, p := range pages {
		raw[p*pageBytes+100] ^= 0x55
	}
	require.NoError(t, os.WriteFile(path+".pages", raw, 0o644))
}

func TestOpenReader(t *testing.T) {
	t.Run("reads the directory of a sealed set", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 400)
		r := openReader(t, path)
		assert.Equal(t, pb, r.PageBytes)
		assert.Equal(t, 8, r.HeadBytes)
		assert.Equal(t, int(r.Pages)*8, r.ResidentBytes())
		assert.Equal(t, int64(400), r.Nodes)
	})

	t.Run("refuses an unsealed set", func(t *testing.T) {
		// The writer crashed before Close wrote .top: the pages are there, the
		// set is not a run.
		w := newWriter(t, WriterOptions{PageBytes: 1024})
		defer w.Abort()
		for i := 0; i < 50; i++ {
			_, err := w.Add(int32(i), make([]byte, 100), nil)
			require.NoError(t, err)
		}
		require.NoError(t, w.Cut())
		require.NoError(t, w.Sync())
		_, err := OpenReader(w.path, false)
		assert.ErrorIs(t, err, ErrNotSealed)
	})

	t.Run("refuses a plain WriteFile set", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "f")
		l := PackOrder(ArrivalOrder(10), nil, 4)
		require.NoError(t, WriteFile(path, l, 256, 16, func(v int32) []byte { return []byte{byte(v)} }))
		_, err := OpenReader(path, false)
		assert.ErrorIs(t, err, ErrNotSealed)

		f, err := OpenFile(path, false) // File still reads it
		require.NoError(t, err)
		require.NoError(t, f.Close())
	})

	t.Run("refuses a damaged top file", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 50)
		top, err := os.ReadFile(path + ".top")
		require.NoError(t, err)
		top[10] ^= 1
		require.NoError(t, os.WriteFile(path+".top", top, 0o644))
		_, err = OpenReader(path, false)
		assert.ErrorContains(t, err, "top file damaged")
	})

	t.Run("refuses a format version it does not know", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 50)
		top, err := os.ReadFile(path + ".top")
		require.NoError(t, err)
		binary.LittleEndian.PutUint32(top[28:], extVer+1)
		binary.LittleEndian.PutUint32(top[topLenExt-4:], crc32.Checksum(top[:topLenExt-4], sumTable))
		require.NoError(t, os.WriteFile(path+".top", top, 0o644))
		_, err = OpenReader(path, false)
		assert.ErrorContains(t, err, "not supported")
	})

	t.Run("refuses a damaged head region", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 200)
		b, err := os.ReadFile(path + ".head")
		require.NoError(t, err)
		b[20] ^= 1
		require.NoError(t, os.WriteFile(path+".head", b, 0o644))
		_, err = OpenReader(path, false)
		assert.ErrorIs(t, err, ErrHeadCorrupt)
	})

	t.Run("refuses a missing head region", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 200)
		require.NoError(t, os.Remove(path+".head"))
		_, err := OpenReader(path, false)
		assert.ErrorIs(t, err, ErrHeadCorrupt)
	})
}

func TestReader_Head(t *testing.T) {
	path, _, _, _ := buildSmall(t, 200)
	r := openReader(t, path)

	t.Run("is the head bytes of the page", func(t *testing.T) {
		assert.Len(t, r.Head(0), 8)
	})

	t.Run("is nil outside the page range", func(t *testing.T) {
		assert.Nil(t, r.Head(-1))
		assert.Nil(t, r.Head(int(r.Pages)))
	})

	t.Run("is nil for a set without a head region", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		assert.Nil(t, openReader(t, w.path).Head(0))
	})
}

func TestReader_ResidentBytes(t *testing.T) {
	t.Run("is the head region the reader holds", func(t *testing.T) {
		path, _, _, _ := buildSmall(t, 200)
		r := openReader(t, path)
		assert.Equal(t, int(r.Pages)*r.HeadBytes, r.ResidentBytes())
	})

	t.Run("is nothing without a head region", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256})
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		assert.Zero(t, openReader(t, w.path).ResidentBytes())
	})
}

func TestReader_ReadPageChecked(t *testing.T) {
	t.Run("reads a page that passes its checksum", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 100)
		r := openReader(t, path)
		buf := make([]byte, pb)
		require.NoError(t, r.ReadPageChecked(0, buf))
		assert.NotZero(t, binary.LittleEndian.Uint16(buf), "the page holds records")
	})

	t.Run("refuses a page outside the range", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 100)
		r := openReader(t, path)
		buf := make([]byte, pb)
		assert.ErrorContains(t, r.ReadPageChecked(-1, buf), "out of range")
		assert.ErrorContains(t, r.ReadPageChecked(int(r.Pages), buf), "out of range")
	})

	t.Run("reports a damaged page", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 400)
		damagePages(t, path, pb, 2)
		r := openReader(t, path)
		err := r.ReadPageChecked(2, make([]byte, pb))
		assert.ErrorIs(t, err, ErrPageCorrupt)
		var pe *PageError
		require.ErrorAs(t, err, &pe)
		assert.Equal(t, 2, pe.Page)
	})

	t.Run("reports a page cut short by a truncated file", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 400)
		r0 := openReader(t, path)
		pages := int(r0.Pages)
		require.NoError(t, os.Truncate(path+".pages", int64((pages-1)*pb+pb/2)))
		r := openReader(t, path)
		assert.ErrorIs(t, r.ReadPageChecked(pages-1, make([]byte, pb)), ErrTruncated)
	})
}

func TestCheckPage(t *testing.T) {
	t.Run("a page whose checksum matches is accepted", func(t *testing.T) {
		b := make([]byte, 256)
		binary.LittleEndian.PutUint32(b[256-SumBytes:], crc32.Checksum(b[:256-SumBytes], sumTable))
		assert.NoError(t, checkPage(0, b))
	})

	t.Run("a changed byte is caught", func(t *testing.T) {
		b := make([]byte, 256)
		binary.LittleEndian.PutUint32(b[256-SumBytes:], crc32.Checksum(b[:256-SumBytes], sumTable))
		b[7] ^= 1
		assert.ErrorIs(t, checkPage(3, b), ErrPageCorrupt)
	})

	t.Run("a record count the page cannot hold is caught", func(t *testing.T) {
		// Only a buggy writer produces this, but a checksum that happens to
		// match must not make the reader trust the offsets behind it.
		b := make([]byte, 256)
		binary.LittleEndian.PutUint16(b, 1000)
		binary.LittleEndian.PutUint32(b[256-SumBytes:], crc32.Checksum(b[:256-SumBytes], sumTable))
		assert.ErrorIs(t, checkPage(0, b), ErrPageCorrupt)
	})
}

func TestReader_Get(t *testing.T) {
	t.Run("returns the record of every node", func(t *testing.T) {
		path, recs, _, pb := buildSmall(t, 400)
		r := openReader(t, path)
		buf := make([]byte, pb)
		for id, rec := range recs {
			got, err := r.Get(id, buf)
			require.NoErrorf(t, err, "node %d", id)
			require.Equalf(t, rec, got, "node %d", id)
		}
	})

	t.Run("refuses a node outside the id range", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 100)
		r := openReader(t, path)
		_, err := r.Get(-1, make([]byte, pb))
		assert.ErrorContains(t, err, "not in file")
		_, err = r.Get(10_000, make([]byte, pb))
		assert.ErrorContains(t, err, "not in file")
	})

	t.Run("refuses an id the map has no page for", func(t *testing.T) {
		w := newWriter(t, WriterOptions{PageBytes: 256, SegNodes: 32})
		_, err := w.Add(0, []byte("x"), nil)
		require.NoError(t, err)
		_, err = w.Add(20, []byte("y"), nil)
		require.NoError(t, err)
		require.NoError(t, w.Close())
		r := openReader(t, w.path)
		_, err = r.Get(5, make([]byte, 256))
		assert.ErrorContains(t, err, "not in file")
	})

	t.Run("reports the page error of a damaged page", func(t *testing.T) {
		path, recs, pageOf, pb := buildSmall(t, 400)
		r0 := openReader(t, path)
		pages := int(r0.Pages)
		require.GreaterOrEqual(t, pages, 10, "the test needs several pages")
		bad := map[int]bool{2: true, pages / 2: true, pages - 1: true}
		damagePages(t, path, pb, 2, pages/2, pages-1)
		raw, err := os.ReadFile(path + ".pages")
		require.NoError(t, err)
		raw[3*pb+pb-1] ^= 1 // damage only the checksum of page 3
		bad[3] = true
		require.NoError(t, os.WriteFile(path+".pages", raw, 0o644))

		r := openReader(t, path)
		buf := make([]byte, pb)
		for id, rec := range recs {
			got, err := r.Get(id, buf)
			if bad[pageOf[id]] {
				var pe *PageError
				require.ErrorAsf(t, err, &pe, "node %d on damaged page %d", id, pageOf[id])
				require.Equal(t, pageOf[id], pe.Page)
				require.ErrorIs(t, err, ErrPageCorrupt)
				continue
			}
			require.NoErrorf(t, err, "node %d on a good page", id)
			require.Equalf(t, rec, got, "node %d", id)
		}
	})

	t.Run("reports truncation for the nodes behind the end of the file", func(t *testing.T) {
		path, recs, pageOf, pb := buildSmall(t, 400)
		r0 := openReader(t, path)
		pages := int(r0.Pages)
		cutAt := pages - 3
		require.NoError(t, os.Truncate(path+".pages", int64(cutAt*pb+pb/2)))

		r := openReader(t, path)
		buf := make([]byte, pb)
		good, trunc := 0, 0
		for id, rec := range recs {
			got, err := r.Get(id, buf)
			if pageOf[id] >= cutAt {
				require.ErrorIsf(t, err, ErrTruncated, "node %d page %d", id, pageOf[id])
				trunc++
				continue
			}
			require.NoErrorf(t, err, "node %d", id)
			require.Equalf(t, rec, got, "node %d", id)
			good++
		}
		assert.Positive(t, good)
		assert.Positive(t, trunc)
	})

	t.Run("serves concurrent readers", func(t *testing.T) {
		path, recs, _, pb := buildSmall(t, 600)
		r := openReader(t, path)
		var wg sync.WaitGroup
		errc := make(chan error, 8)
		for g := 0; g < 8; g++ {
			wg.Add(1)
			go func(seed int64) {
				defer wg.Done()
				rnd := rand.New(rand.NewSource(seed))
				buf := make([]byte, pb)
				for i := 0; i < 2000; i++ {
					id := int32(rnd.Intn(600))
					got, err := r.Get(id, buf)
					if err != nil || string(got) != string(recs[id]) {
						errc <- fmt.Errorf("node %d: %v", id, err)
						return
					}
				}
			}(int64(g))
		}
		wg.Wait()
		close(errc)
		assert.NoError(t, <-errc)
	})
}

func TestReader_Verify(t *testing.T) {
	t.Run("a clean file reports nothing", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 400)
		assert.Empty(t, openReader(t, path).Verify(make([]byte, pb)))
	})

	t.Run("reports every damaged page, in order", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 400)
		pages := int(openReader(t, path).Pages)
		want := []int{2, pages / 2, pages - 1}
		damagePages(t, path, pb, want...)
		got := openReader(t, path).Verify(make([]byte, pb))
		require.Len(t, got, len(want))
		for i, pe := range got {
			assert.Equal(t, want[i], pe.Page)
			assert.ErrorIs(t, pe, ErrPageCorrupt)
		}
	})

	t.Run("counts every page behind the end of the file as truncated", func(t *testing.T) {
		path, _, _, pb := buildSmall(t, 400)
		pages := int(openReader(t, path).Pages)
		cutAt := pages - 3
		require.NoError(t, os.Truncate(path+".pages", int64(cutAt*pb+pb/2)))
		got := openReader(t, path).Verify(make([]byte, pb))
		require.Len(t, got, pages-cutAt)
		for _, pe := range got {
			assert.ErrorIs(t, pe, ErrTruncated)
		}
	})
}

// FuzzOpenReader seals a small set, then replaces its top and head directories
// with arbitrary bytes: those are the files a reader trusts before it reads
// anything else, so opening must not panic, and every lookup on a set it accepts
// must not panic either or allocate from a number it read out of the file. The
// set is sealed ONCE and its four files are copied per input, because sealing it
// again for every input is slower than the fuzzer.
func FuzzOpenReader(f *testing.F) {
	src, _, _, _ := buildSmall(f, 40)
	parts := map[string][]byte{}
	for _, name := range []string{".top", ".pages", ".map", ".head"} {
		b, err := os.ReadFile(src + name)
		require.NoError(f, err)
		parts[name] = b
	}
	f.Add(parts[".top"], parts[".head"])
	f.Add([]byte(nil), []byte(nil))
	f.Add(make([]byte, 36), make([]byte, 20))
	f.Fuzz(func(t *testing.T, top, head []byte) {
		path := filepath.Join(t.TempDir(), "s")
		for _, name := range []string{".pages", ".map"} {
			require.NoError(t, os.WriteFile(path+name, parts[name], 0o644))
		}
		require.NoError(t, os.WriteFile(path+".top", top, 0o644))
		require.NoError(t, os.WriteFile(path+".head", head, 0o644))
		r, err := OpenReader(path, false)
		if err != nil {
			return
		}
		defer r.Close()
		require.Positive(t, r.PageBytes)
		require.Positive(t, r.SegNodes)
		buf := make([]byte, r.PageBytes)
		for _, v := range []int32{0, 1, 39, 1 << 20} {
			_, _ = r.Get(v, buf)
		}
		for _, p := range []int{0, 1, int(r.Pages) - 1, 1 << 20} {
			_ = r.Head(p)
			_ = r.ReadPageChecked(p, buf)
		}
	})
}
