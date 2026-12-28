package kvcache

// The file-backed KV cache.
//
// The behaviours worth pinning are the ones whose failure modes are silent:
// a mapping the GPU can actually write through, a fresh backing that reads as
// zeros without anyone writing them, refusal when the volume cannot hold the
// cache (which otherwise corrupts the cache rather than failing), and removal
// of a multi-gigabyte scratch file on release.
//
// The driver is noCopyMockDriver (testsupport_test.go): NewKVFileBacking only
// ever reaches into the driver via MapHost and UnmapHost, so the mapping logic
// is verified without a GPU. The GPU view of the cache is the same
// host pages as fb.region, so reading and writing the region is what the GPU
// would see.

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func newBacking(t *testing.T, size int64) (*KVFileBacking, string, *noCopyMockDriver) {
	t.Helper()
	d := newNoCopyMockDriver(t)
	path := filepath.Join(t.TempDir(), "kv.bin")
	fb, err := NewKVFileBacking(d, path, size)
	require.NoError(t, err)
	require.NotNil(t, fb)
	t.Cleanup(fb.Close)
	return fb, path, d
}

func TestSupportsKVFile(t *testing.T) {
	t.Run("a driver that maps host memory does", func(t *testing.T) {
		assert.True(t, SupportsKVFile(newNoCopyMockDriver(t)))
	})
	t.Run("any other does not", func(t *testing.T) {
		assert.False(t, SupportsKVFile(struct{ backend.GPUDriver }{newCPUDriver(t)}))
	})
}

func TestNewKVFileBacking(t *testing.T) {
	t.Run("a driver without MapHost errors", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "kv.bin")
		fb, err := NewKVFileBacking(struct{ backend.GPUDriver }{newCPUDriver(t)}, path, 4096)
		assert.Error(t, err)
		assert.Nil(t, fb)
		assert.NoFileExists(t, path)
	})

	t.Run("a non-positive size errors", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		for _, n := range []int64{0, -1, -4096} {
			fb, err := NewKVFileBacking(d, filepath.Join(t.TempDir(), "kv.bin"), n)
			assert.ErrorContains(t, err, "non-positive size", "size %d", n)
			assert.Nil(t, fb)
		}
	})

	t.Run("maps a page-aligned scratch file sized for the cache", func(t *testing.T) {
		fb, path, d := newBacking(t, 5000)
		assert.Equal(t, alignUp(5000, pageSize), fb.Bytes())
		assert.Len(t, fb.region, int(fb.Bytes()))
		require.Len(t, d.allocs, 1)
		require.NotNil(t, fb.Buffer())
		assert.Equal(t, fb.Bytes(), fb.Buffer().Size())
		assert.Equal(t, uintptr(d.allocs[0]), fb.Buffer().Uintptr())

		st, err := os.Stat(path)
		require.NoError(t, err)
		assert.Equal(t, fb.Bytes(), st.Size())
	})

	t.Run("an exact page multiple is not padded", func(t *testing.T) {
		fb, _, _ := newBacking(t, pageSize*2)
		assert.Equal(t, pageSize*2, fb.Bytes())
	})

	t.Run("a fresh backing reads as zero without anyone writing it", func(t *testing.T) {
		fb, _, _ := newBacking(t, 1<<20)
		assert.True(t, fb.fresh)
		assert.Equal(t, make([]byte, len(fb.region)), fb.region)
	})

	t.Run("writes through the mapping reach the file", func(t *testing.T) {
		fb, path, _ := newBacking(t, 4096)
		fb.region[0], fb.region[100] = 0xAB, 0xCD
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		assert.Equal(t, byte(0xAB), data[0])
		assert.Equal(t, byte(0xCD), data[100])
	})

	t.Run("refuses a cache larger than the volume and leaves no scratch file", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		dir := t.TempDir()
		avail := AvailableBytesFor(dir)
		require.Positive(t, avail)
		fb, err := NewKVFileBacking(d, filepath.Join(dir, "huge.bin"), avail*4)
		require.Error(t, err, "must refuse a cache larger than the volume")
		assert.Nil(t, fb)
		assert.Contains(t, err.Error(), "free")

		entries, rerr := os.ReadDir(dir)
		require.NoError(t, rerr)
		assert.Empty(t, entries, "refused backing must leave no scratch file")
	})

	t.Run("a scratch file that cannot be created errors", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		fb, err := NewKVFileBacking(d, "/no/such/directory/gpuer-test/kv.bin", 4096)
		assert.ErrorContains(t, err, "create")
		assert.Nil(t, fb)
	})

	t.Run("a MapHost failure unmaps and removes the scratch file", func(t *testing.T) {
		d := &noCopyFailDriver{noCopyMockDriver: newNoCopyMockDriver(t)}
		path := filepath.Join(t.TempDir(), "kv.bin")
		fb, err := NewKVFileBacking(d, path, 4096)
		assert.ErrorContains(t, err, "wrap")
		assert.Nil(t, fb)
		assert.NoFileExists(t, path, "a failed wrap must not leave the scratch file behind")
	})
}

func TestKVFileBacking_Buffer(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var fb *KVFileBacking
		assert.Nil(t, fb.Buffer())
	})

	t.Run("returns the wrapped device view", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		assert.NotNil(t, fb.Buffer())
	})

	t.Run("is nil after Close", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		fb.Close()
		assert.Nil(t, fb.Buffer())
	})
}

func TestKVFileBacking_Bytes(t *testing.T) {
	t.Run("nil receiver returns zero", func(t *testing.T) {
		var fb *KVFileBacking
		assert.Zero(t, fb.Bytes())
	})

	t.Run("reports the mapped size, at least what was asked for", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		assert.GreaterOrEqual(t, fb.Bytes(), int64(4096))
		assert.Zero(t, fb.Bytes()%pageSize)
	})

	t.Run("an empty value reports zero", func(t *testing.T) {
		assert.Zero(t, (&KVFileBacking{}).Bytes())
	})
}

func TestKVFileBacking_Zero(t *testing.T) {
	t.Run("nil and empty backings are no-ops", func(t *testing.T) {
		assert.NotPanics(t, func() { (*KVFileBacking)(nil).Zero() })
		assert.NotPanics(t, func() { (&KVFileBacking{}).Zero() })
	})

	t.Run("the first Zero leaves a fresh (already zero) backing alone", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		require.True(t, fb.fresh)
		fb.Zero()
		assert.False(t, fb.fresh)
		assert.Equal(t, make([]byte, len(fb.region)), fb.region)
	})

	t.Run("a reused backing is cleared by the next Zero", func(t *testing.T) {
		fb, _, _ := newBacking(t, 1<<16)
		fb.Zero()
		for i := range fb.region {
			fb.region[i] = 0xFF
		}
		fb.Zero()
		assert.Equal(t, make([]byte, len(fb.region)), fb.region, "Zero must clear a reused backing")
	})

	t.Run("clearing is repeatable", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		fb.Zero()
		for round := 0; round < 3; round++ {
			fb.region[7] = byte(round + 1)
			fb.Zero()
			assert.Zero(t, fb.region[7], "round %d", round)
		}
	})
}

func TestKVFileBacking_Prefetch(t *testing.T) {
	t.Run("nil and empty backings are no-ops", func(t *testing.T) {
		assert.NotPanics(t, func() { (*KVFileBacking)(nil).Prefetch(0, 10) })
		assert.NotPanics(t, func() { (&KVFileBacking{}).Prefetch(0, 10) })
	})

	t.Run("in-range, clamped and degenerate ranges are all safe", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		n := fb.Bytes()
		ranges := []struct {
			name   string
			off, n int64
		}{
			{"whole cache", 0, n},
			{"tail", n - 16, 4096},
			{"past the end is clamped", n - 16, 1 << 30},
			{"negative offset", -1, 10},
			{"offset at the end", n, 10},
			{"offset beyond the end", n + 4096, 10},
			{"zero length", 0, 0},
			{"negative length", 0, -5},
		}
		for _, r := range ranges {
			assert.NotPanics(t, func() { fb.Prefetch(r.off, r.n) }, r.name)
		}
	})

	t.Run("does not change the cache contents", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		fb.region[3] = 0x42
		fb.Prefetch(0, fb.Bytes())
		assert.Equal(t, byte(0x42), fb.region[3])
	})
}

func TestKVFileBacking_Close(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { (*KVFileBacking)(nil).Close() })
	})

	t.Run("an empty backing is a no-op", func(t *testing.T) {
		assert.NotPanics(t, (&KVFileBacking{}).Close)
	})

	t.Run("unmaps the device view", func(t *testing.T) {
		fb, _, d := newBacking(t, 4096)
		buf := fb.Buffer()
		require.NotNil(t, buf)
		fb.Close()
		assert.Contains(t, d.freed, buf)
	})

	t.Run("unmaps, closes and removes the scratch file", func(t *testing.T) {
		fb, path, _ := newBacking(t, 4096)
		require.FileExists(t, path)
		fb.Close()
		assert.NoFileExists(t, path, "scratch file must be removed on Close")
		assert.Nil(t, fb.region)
		assert.Nil(t, fb.file)
		assert.Nil(t, fb.Buffer())
	})

	t.Run("a second Close is a no-op", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		fb.Close()
		assert.NotPanics(t, fb.Close)
	})

	t.Run("operations after Close are safe no-ops", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		fb.Close()
		assert.NotPanics(t, fb.Zero)
		assert.NotPanics(t, func() { fb.Prefetch(0, 10) })
	})
}

func TestKVFileBacking_unmapDevice(t *testing.T) {
	t.Run("drops the buffer reference and reports success", func(t *testing.T) {
		fb, _, _ := newBacking(t, 4096)
		require.NotNil(t, fb.buf)
		assert.NoError(t, fb.unmapDevice())
		assert.Nil(t, fb.buf)
	})

	t.Run("is idempotent", func(t *testing.T) {
		fb := &KVFileBacking{}
		assert.NoError(t, fb.unmapDevice())
		assert.NoError(t, fb.unmapDevice())
	})
}

func TestAvailableBytesFor(t *testing.T) {
	t.Run("a real directory is never negative", func(t *testing.T) {
		n := AvailableBytesFor(t.TempDir())
		assert.GreaterOrEqual(t, n, int64(0), "unknown must read as 0, never negative")
	})

	t.Run("an unreportable directory reads as 0, not an error", func(t *testing.T) {
		assert.Zero(t, AvailableBytesFor("/no/such/directory/gpuer-test"))
	})
}

func TestAlignUp(t *testing.T) {
	tests := []struct {
		name string
		n, a int64
		want int64
	}{
		{"zero stays zero", 0, 16384, 0},
		{"one rounds up to a page", 1, 16384, 16384},
		{"an exact multiple is unchanged", 16384, 16384, 16384},
		{"one past a multiple rounds up", 16385, 16384, 32768},
		{"works for a 4 KiB page", 4097, 4096, 8192},
		{"alignment of one is the identity", 12345, 1, 12345},
		{"large sizes do not overflow", 1<<40 + 1, 1 << 14, 1<<40 + 1<<14},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, alignUp(tc.n, tc.a))
		})
	}

	t.Run("the host page size is a power of two", func(t *testing.T) {
		assert.Positive(t, pageSize)
		assert.Zero(t, pageSize&(pageSize-1))
	})
}

// FuzzKVFileBacking_Prefetch checks that no prefetch range a caller computes
// from a model's shape can reach outside the mapping or change the cache.
func FuzzKVFileBacking_Prefetch(f *testing.F) {
	f.Add(int64(0), int64(4096))
	f.Add(int64(-1), int64(10))
	f.Add(int64(4095), int64(1<<62))
	f.Add(int64(1<<62), int64(1<<62))
	f.Add(int64(100), int64(-5))
	f.Fuzz(func(t *testing.T, off, n int64) {
		fb, _, _ := newBacking(t, 4096)
		fb.region[1] = 0x42
		fb.Prefetch(off, n)
		assert.Equal(t, byte(0x42), fb.region[1])
	})
}
