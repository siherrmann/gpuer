//go:build !windows

package kvcache

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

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

func TestNewColdStoreLazy(t *testing.T) {
	blobFor := func(layer int) ([]byte, error) {
		if layer == 0 || layer == 2 {
			return nil, nil
		}
		return []byte{byte(layer), byte(layer), byte(layer)}, nil
	}
	sizeFor := func(layer int) int64 {
		if layer == 0 || layer == 2 {
			return 0
		}
		return 3
	}

	t.Run("a negative resident count is treated as zero instead of panicking", func(t *testing.T) {
		for _, d := range []backend.GPUDriver{newNoCopyMockDriver(t), newCPUDriver(t)} {
			require.NotPanics(t, func() {
				cs, err := NewColdStoreLazy(d, 3, -1, filepath.Join(t.TempDir(), "cold.bin"), sizeFor, blobFor)
				require.NoError(t, err)
				if cs != nil {
					cs.Close()
				}
			})
		}
	})

	t.Run("a driver without no-copy support and no path or pack yields no store", func(t *testing.T) {
		d := newCPUDriver(t)
		cs, err := NewColdStoreLazy(d, 3, 1, "", sizeFor, blobFor)
		assert.NoError(t, err)
		assert.Nil(t, cs)
		cs, err = NewColdStoreLazy(d, 3, 1, filepath.Join(t.TempDir(), "cold.bin"), sizeFor, nil)
		assert.NoError(t, err)
		assert.Nil(t, cs)
	})

	t.Run("a driver without no-copy support streams from a read-based layer file", func(t *testing.T) {
		d := newCPUDriver(t)
		path := filepath.Join(t.TempDir(), "cold.bin")
		cs, err := NewColdStoreLazy(d, 3, 1, path, sizeFor, blobFor)
		require.NoError(t, err)
		require.NotNil(t, cs)
		assert.True(t, cs.Streamable())
		assert.False(t, cs.FileBacked(), "no zero-copy file mapping without the capability")
		assert.Nil(t, cs.Buffer(1))
		cs.Close()
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("a driver without no-copy support reports a bad streaming setup", func(t *testing.T) {
		cs, err := NewColdStoreLazy(newCPUDriver(t), 3, 1, filepath.Join(t.TempDir(), "cold.bin"), nil, blobFor)
		assert.Error(t, err)
		assert.Nil(t, cs)
	})

	t.Run("requires a file path", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs, err := NewColdStoreLazy(d, 3, 1, "", sizeFor, blobFor)
		assert.ErrorContains(t, err, "requires a file path")
		assert.Nil(t, cs)
	})

	t.Run("streams each layer through pack without holding them all at once", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		path := filepath.Join(t.TempDir(), "cold.bin")

		cs, err := NewColdStoreLazy(d, 3, 1, path, sizeFor, blobFor)
		require.NoError(t, err)
		require.NotNil(t, cs)
		defer cs.Close()

		assert.True(t, cs.FileBacked())
		assert.NotNil(t, cs.Buffer(1))
		assert.Nil(t, cs.Buffer(2), "an empty packed layer must have no cold buffer")
		require.Len(t, d.allocs, 1, "AllocNoCopy should be called once per non-empty cold layer")
		assert.Equal(t, alignUp(3, pageSize), cs.Bytes())
		assert.Equal(t, []byte{1, 1, 1}, cs.regions[1][:3], "the mapping shows the packed bytes")
	})

	t.Run("resident layers are never packed", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		var packed []int
		cs, err := NewColdStoreLazy(d, 4, 2, filepath.Join(t.TempDir(), "cold.bin"), sizeFor, func(l int) ([]byte, error) {
			packed = append(packed, l)
			return []byte{9}, nil
		})
		require.NoError(t, err)
		defer cs.Close()
		assert.Equal(t, []int{2, 3}, packed)
	})

	t.Run("a model with nothing cold still opens the scratch file", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs, err := NewColdStoreLazy(d, 2, 2, filepath.Join(t.TempDir(), "cold.bin"), sizeFor, blobFor)
		require.NoError(t, err)
		require.NotNil(t, cs)
		defer cs.Close()
		assert.True(t, cs.FileBacked())
		assert.Empty(t, d.allocs)
		assert.Zero(t, cs.Bytes())
	})

	t.Run("a pack failure cleans up and errors", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		path := filepath.Join(t.TempDir(), "cold.bin")
		wantErr := errors.New("pack blew up")

		cs, err := NewColdStoreLazy(d, 3, 1, path, sizeFor, func(layer int) ([]byte, error) {
			return nil, wantErr
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, wantErr)
		assert.Nil(t, cs)
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr), "a failed lazy store must remove its scratch file")
	})

	t.Run("a wrap failure cleans up and errors", func(t *testing.T) {
		d := &noCopyFailDriver{noCopyMockDriver: newNoCopyMockDriver(t)}
		path := filepath.Join(t.TempDir(), "cold.bin")
		cs, err := NewColdStoreLazy(d, 3, 1, path, sizeFor, blobFor)
		assert.ErrorContains(t, err, "wrap layer")
		assert.Nil(t, cs)
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("create failure errors", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs, err := NewColdStoreLazy(d, 3, 1, "/no/such/directory/gpuer-test/cold.bin", sizeFor, blobFor)
		assert.ErrorContains(t, err, "create")
		assert.Nil(t, cs)
	})
}

func TestNewColdStore(t *testing.T) {
	t.Run("a negative resident count is treated as zero instead of panicking", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		var cs *ColdStore
		require.NotPanics(t, func() {
			var err error
			cs, err = NewColdStore(d, [][]byte{{1, 2, 3}, {4, 5}}, -1, "")
			require.NoError(t, err)
		})
		require.NotNil(t, cs)
		defer cs.Close()
		for i := range cs.buffers {
			assert.NotNil(t, cs.buffers[i], "layer %d", i)
		}
	})

	t.Run("a driver without no-copy support yields no store", func(t *testing.T) {
		cs, err := NewColdStore(newCPUDriver(t), [][]byte{{1, 2, 3}}, 0, "")
		assert.NoError(t, err)
		assert.Nil(t, cs)
	})

	t.Run("anonymous backing maps every non-empty cold layer", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		blobs := [][]byte{
			make([]byte, 100),
			{1, 2, 3, 4, 5},
			{},
			make([]byte, int(pageSize)+10),
		}
		cs, err := NewColdStore(d, blobs, 1, "")
		require.NoError(t, err)
		require.NotNil(t, cs)
		defer cs.Close()

		assert.False(t, cs.FileBacked())
		assert.Nil(t, cs.Buffer(0), "resident layer must have no cold buffer")
		assert.NotNil(t, cs.Buffer(1))
		assert.Nil(t, cs.Buffer(2), "empty blob must have no cold buffer")
		assert.NotNil(t, cs.Buffer(3))
		assert.Equal(t, alignUp(5, pageSize)+alignUp(pageSize+10, pageSize), cs.Bytes())
		require.Len(t, d.allocs, 2, "AllocNoCopy should be called once per non-empty cold layer")
		assert.Equal(t, []byte{1, 2, 3, 4, 5}, cs.regions[1][:5], "the blob is copied into the mapping")
	})

	t.Run("the device buffer wraps the mapped pages", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs, err := NewColdStore(d, [][]byte{{}, {7, 8, 9}}, 1, "")
		require.NoError(t, err)
		defer cs.Close()
		buf := cs.Buffer(1)
		require.NotNil(t, buf)
		assert.Equal(t, alignUp(3, pageSize), buf.Size())
		assert.Equal(t, uintptr(d.allocs[0]), buf.Uintptr())
	})

	t.Run("file backing writes the blobs at page-aligned offsets and removes the file on Close", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		scratch := filepath.Join(t.TempDir(), "cold-test.bin")
		blob1 := []byte("hello cold layer one")
		blob2 := []byte("a different second cold layer, longer than the first")
		blobs := [][]byte{make([]byte, 8), blob1, blob2}

		cs, err := NewColdStore(d, blobs, 1, scratch)
		require.NoError(t, err)
		require.NotNil(t, cs)

		assert.True(t, cs.FileBacked())
		assert.NotNil(t, cs.Buffer(1))
		assert.NotNil(t, cs.Buffer(2))

		data, err := os.ReadFile(scratch)
		require.NoError(t, err)
		assert.Equal(t, blob1, data[:len(blob1)])
		off2 := alignUp(int64(len(blob1)), pageSize)
		assert.Equal(t, blob2, data[off2:off2+int64(len(blob2))])
		assert.Equal(t, blob1, cs.regions[1][:len(blob1)], "the mapping reads the file")

		cs.Close()
		_, err = os.Stat(scratch)
		assert.True(t, os.IsNotExist(err), "scratch file should be removed after Close")
	})

	t.Run("a model with nothing cold maps nothing", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs, err := NewColdStore(d, [][]byte{{1}, {2}}, 2, "")
		require.NoError(t, err)
		require.NotNil(t, cs)
		defer cs.Close()
		assert.Empty(t, d.allocs)
		assert.Zero(t, cs.Bytes())
	})

	t.Run("no blobs at all yields an empty store", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), nil, 0, "")
		require.NoError(t, err)
		require.NotNil(t, cs)
		assert.Zero(t, cs.Bytes())
		cs.Close()
	})

	t.Run("a wrap failure errors for both backings", func(t *testing.T) {
		d := &noCopyFailDriver{noCopyMockDriver: newNoCopyMockDriver(t)}
		cs, err := NewColdStore(d, [][]byte{{}, {1, 2, 3}}, 1, "")
		assert.ErrorContains(t, err, "wrap layer")
		assert.Nil(t, cs)

		path := filepath.Join(t.TempDir(), "cold.bin")
		cs, err = NewColdStore(d, [][]byte{{}, {1, 2, 3}}, 1, path)
		assert.ErrorContains(t, err, "wrap layer")
		assert.Nil(t, cs)
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr), "a failed file-backed store must remove its scratch file")
	})

	t.Run("a scratch file that cannot be created errors", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{{}, {1}}, 1, "/no/such/directory/gpuer-test/cold.bin")
		assert.ErrorContains(t, err, "create")
		assert.Nil(t, cs)
	})
}

func TestColdStore_stageFile(t *testing.T) {
	newStore := func(d *noCopyMockDriver, n int) *ColdStore {
		return &ColdStore{driver: d, regions: make([][]byte, n), buffers: make([]backend.DevicePtr, n)}
	}

	t.Run("writes, syncs and maps the cold layers", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		path := filepath.Join(t.TempDir(), "cold.bin")
		blobs := [][]byte{{9}, {1, 2, 3}, {}, {4, 5}}
		cs := newStore(d, len(blobs))
		defer cs.Close()

		require.NoError(t, cs.stageFile(d, blobs, 1, path))
		require.NotNil(t, cs.file)
		assert.Nil(t, cs.regions[0], "resident layer is not staged")
		assert.Nil(t, cs.regions[2], "empty layer is not staged")
		assert.Equal(t, []byte{1, 2, 3}, cs.regions[1][:3])
		assert.Equal(t, []byte{4, 5}, cs.regions[3][:2])
		assert.Equal(t, alignUp(3, pageSize), int64(len(cs.regions[1])))
		assert.NotNil(t, cs.buffers[1])
		assert.NotNil(t, cs.buffers[3])
	})

	t.Run("a scratch file that cannot be created errors without leaving a file handle", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs := newStore(d, 2)
		err := cs.stageFile(d, [][]byte{{1}, {2}}, 0, "/no/such/directory/gpuer-test/cold.bin")
		assert.ErrorContains(t, err, "create")
		assert.Nil(t, cs.file)
	})

	t.Run("a wrap failure errors and the caller can clean up with Close", func(t *testing.T) {
		d := &noCopyFailDriver{noCopyMockDriver: newNoCopyMockDriver(t)}
		path := filepath.Join(t.TempDir(), "cold.bin")
		cs := newStore(d.noCopyMockDriver, 2)
		err := cs.stageFile(d, [][]byte{{1}, {2}}, 0, path)
		assert.ErrorContains(t, err, "wrap layer 0")
		require.NotNil(t, cs.file)
		cs.Close()
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("an existing scratch file is truncated first", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		path := filepath.Join(t.TempDir(), "cold.bin")
		require.NoError(t, os.WriteFile(path, bytes.Repeat([]byte{0xFF}, 1<<16), 0o600))
		cs := newStore(d, 2)
		defer cs.Close()
		require.NoError(t, cs.stageFile(d, [][]byte{{}, {1, 2}}, 1, path))
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		assert.Equal(t, []byte{1, 2}, data[:2])
		assert.Len(t, data, 2, "stale tail bytes must not survive")
	})
}

func TestColdStore_FileBacked(t *testing.T) {
	t.Run("nil receiver is false", func(t *testing.T) {
		var cs *ColdStore
		assert.False(t, cs.FileBacked())
	})

	t.Run("anonymous backing is false", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{{}, {1}}, 1, "")
		require.NoError(t, err)
		defer cs.Close()
		assert.False(t, cs.FileBacked())
	})

	t.Run("file backing is true until Close", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{{}, {1}}, 1, filepath.Join(t.TempDir(), "c.bin"))
		require.NoError(t, err)
		assert.True(t, cs.FileBacked())
		cs.Close()
		assert.False(t, cs.FileBacked())
	})

	t.Run("a lazily staged zero-copy store is file-backed", func(t *testing.T) {
		cs, err := NewColdStoreLazy(newNoCopyMockDriver(t), 2, 1, filepath.Join(t.TempDir(), "c.bin"),
			func(int) int64 { return 1 }, func(int) ([]byte, error) { return []byte{1}, nil })
		require.NoError(t, err)
		defer cs.Close()
		assert.True(t, cs.FileBacked())
	})
}

func TestColdStore_Buffer(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var cs *ColdStore
		assert.Nil(t, cs.Buffer(0))
	})

	t.Run("only non-empty cold layers have a buffer", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{make([]byte, 8), {1, 2, 3}, {}, {4}}, 1, "")
		require.NoError(t, err)
		defer cs.Close()
		assert.Nil(t, cs.Buffer(0), "resident layer")
		assert.NotNil(t, cs.Buffer(1))
		assert.Nil(t, cs.Buffer(2), "empty blob")
		assert.NotNil(t, cs.Buffer(3))
	})

	t.Run("out-of-range layers return nil instead of panicking", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{{}, {1}}, 1, "")
		require.NoError(t, err)
		defer cs.Close()
		assert.Nil(t, cs.Buffer(2))
		assert.Nil(t, cs.Buffer(-1))
		assert.Nil(t, cs.Buffer(1<<30))
	})

	t.Run("a closed store has no buffers", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{{}, {1}}, 1, "")
		require.NoError(t, err)
		cs.Close()
		assert.Nil(t, cs.Buffer(1))
	})
}

func TestColdStore_Bytes(t *testing.T) {
	t.Run("nil receiver is zero", func(t *testing.T) {
		var cs *ColdStore
		assert.Zero(t, cs.Bytes())
	})

	t.Run("sums the page-aligned mapped size of every cold layer", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{make([]byte, 1000), {1, 2, 3}, make([]byte, int(pageSize)+1)}, 1, "")
		require.NoError(t, err)
		defer cs.Close()
		assert.Equal(t, alignUp(3, pageSize)+alignUp(pageSize+1, pageSize), cs.Bytes())
	})

	t.Run("is zero after Close", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{{}, {1}}, 1, "")
		require.NoError(t, err)
		cs.Close()
		assert.Zero(t, cs.Bytes())
	})

	t.Run("a streaming store maps nothing zero-copy", func(t *testing.T) {
		cs, err := NewColdStoreLazy(newCPUDriver(t), 2, 0, filepath.Join(t.TempDir(), "c.bin"),
			func(int) int64 { return 64 }, func(int) ([]byte, error) { return make([]byte, 64), nil })
		require.NoError(t, err)
		defer cs.Close()
		assert.Zero(t, cs.Bytes())
	})
}

func TestColdStore_Close(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var cs *ColdStore
		assert.NotPanics(t, cs.Close)
	})

	t.Run("an empty store is a no-op", func(t *testing.T) {
		assert.NotPanics(t, (&ColdStore{}).Close)
	})

	t.Run("frees every device buffer, unmaps every region and removes the file", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		path := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStore(d, [][]byte{{}, {1}, {2}}, 1, path)
		require.NoError(t, err)
		bufs := []interface{}{cs.buffers[1], cs.buffers[2]}

		cs.Close()
		require.Len(t, d.freed, 2)
		assert.ElementsMatch(t, bufs, []interface{}{d.freed[0], d.freed[1]})
		for i := range cs.regions {
			assert.Nil(t, cs.regions[i], "region %d", i)
			assert.Nil(t, cs.buffers[i], "buffer %d", i)
		}
		assert.Nil(t, cs.file)
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("a second Close frees nothing more", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs, err := NewColdStore(d, [][]byte{{}, {1}}, 1, "")
		require.NoError(t, err)
		cs.Close()
		freed := len(d.freed)
		assert.NotPanics(t, cs.Close)
		assert.Len(t, d.freed, freed)
	})

	t.Run("a store without a driver still unmaps its regions", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		cs, err := NewColdStore(d, [][]byte{{}, {1}}, 1, "")
		require.NoError(t, err)
		cs.driver = nil
		assert.NotPanics(t, cs.Close)
		assert.Nil(t, cs.regions[1])
		assert.Empty(t, d.freed)
	})

	t.Run("closes the streaming layer file of a read-based store", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStoreLazy(newCPUDriver(t), 2, 0, path,
			func(int) int64 { return 64 }, func(int) ([]byte, error) { return make([]byte, 64), nil })
		require.NoError(t, err)
		require.NotNil(t, cs)
		cs.Close()
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr))
	})
}

func TestColdStore_Prefetch(t *testing.T) {
	newStore := func(t *testing.T, path string) *ColdStore {
		t.Helper()
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{make([]byte, 8), {1, 2, 3}, {}}, 1, path)
		require.NoError(t, err)
		t.Cleanup(cs.Close)
		return cs
	}

	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var cs *ColdStore
		assert.NotPanics(t, func() { cs.Prefetch(0) })
	})

	t.Run("anonymous (non-file) backing is a no-op", func(t *testing.T) {
		cs := newStore(t, "")
		assert.NotPanics(t, func() { cs.Prefetch(1) })
	})

	t.Run("out-of-range layers are a no-op", func(t *testing.T) {
		cs := newStore(t, filepath.Join(t.TempDir(), "c.bin"))
		assert.NotPanics(t, func() { cs.Prefetch(99) })
		assert.NotPanics(t, func() { cs.Prefetch(-1) })
	})

	t.Run("a resident or empty layer has no region and is skipped", func(t *testing.T) {
		cs := newStore(t, filepath.Join(t.TempDir(), "c.bin"))
		assert.NotPanics(t, func() { cs.Prefetch(0) })
		assert.NotPanics(t, func() { cs.Prefetch(2) })
	})

	t.Run("a mapped file-backed layer prefetches without error", func(t *testing.T) {
		cs := newStore(t, filepath.Join(t.TempDir(), "c.bin"))
		assert.NotPanics(t, func() { cs.Prefetch(1) })
		assert.NoError(t, madviseWillNeed(cs.regions[1]))
	})
}

func TestColdStore_PrefetchAhead(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var cs *ColdStore
		assert.NotPanics(t, func() { cs.PrefetchAhead(0, 2) })
	})

	t.Run("a non-file backing is a no-op", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{{}, {1}}, 1, "")
		require.NoError(t, err)
		defer cs.Close()
		assert.NotPanics(t, func() { cs.PrefetchAhead(0, 2) })
	})

	t.Run("prefetches the next layers, tolerating a window past the end", func(t *testing.T) {
		cs, err := NewColdStore(newNoCopyMockDriver(t), [][]byte{make([]byte, 8), {1, 2, 3}, {4, 5, 6}}, 1, filepath.Join(t.TempDir(), "c.bin"))
		require.NoError(t, err)
		defer cs.Close()
		assert.NotPanics(t, func() { cs.PrefetchAhead(0, coldPrefetchAhead) })
		assert.NotPanics(t, func() { cs.PrefetchAhead(1, 50) })
		assert.NotPanics(t, func() { cs.PrefetchAhead(0, 0) })
		assert.NotPanics(t, func() { cs.PrefetchAhead(0, -3) })
	})

	t.Run("the lookahead is two layers", func(t *testing.T) {
		assert.Equal(t, 2, coldPrefetchAhead)
	})
}

func TestNewColdStoreLazyPersistent(t *testing.T) {
	size := func(int) int64 { return 4096 }
	pack := streamPack(size, nil)

	t.Run("a zero-copy driver ignores the key and behaves like NewColdStoreLazy", func(t *testing.T) {
		d := newNoCopyMockDriver(t)
		path := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStoreLazyPersistent(d, 3, 1, path, "key", size, pack)
		require.NoError(t, err)
		require.NotNil(t, cs)
		assert.True(t, cs.FileBacked())
		cs.Close()
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr), "nothing persists for zero-copy stores")
		_, statErr = os.Stat(path + ".meta")
		assert.True(t, os.IsNotExist(statErr))

		cs, err = NewColdStoreLazyPersistent(d, 3, 1, "", "key", size, pack)
		assert.ErrorContains(t, err, "requires a file path")
		assert.Nil(t, cs)
	})

	t.Run("an empty key behaves like NewColdStoreLazy", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStoreLazyPersistent(newCPUDriver(t), 3, 1, path, "", size, pack)
		require.NoError(t, err)
		require.NotNil(t, cs)
		assert.True(t, cs.Streamable())
		cs.Close()
		_, statErr := os.Stat(path)
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("an empty path or a missing pack func yields no store", func(t *testing.T) {
		d := newCPUDriver(t)
		cs, err := NewColdStoreLazyPersistent(d, 3, 1, "", "key", size, pack)
		assert.NoError(t, err)
		assert.Nil(t, cs)
		cs, err = NewColdStoreLazyPersistent(d, 3, 1, filepath.Join(t.TempDir(), "c.bin"), "key", size, nil)
		assert.NoError(t, err)
		assert.Nil(t, cs)
	})

	t.Run("a missing size func is an error", func(t *testing.T) {
		cs, err := NewColdStoreLazyPersistent(newCPUDriver(t), 3, 1, filepath.Join(t.TempDir(), "c.bin"), "key", nil, pack)
		assert.Error(t, err)
		assert.Nil(t, cs)
	})

	t.Run("a discrete-GPU style driver keeps the file and a sidecar across Close", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStoreLazyPersistent(newCPUDriver(t), 3, 1, path, "key", size, pack)
		require.NoError(t, err)
		require.NotNil(t, cs)
		assert.True(t, cs.Streamable())
		assert.False(t, cs.FileBacked())
		cs.Close()
		_, statErr := os.Stat(path)
		assert.NoError(t, statErr)
		_, statErr = os.Stat(path + ".meta")
		assert.NoError(t, statErr)
	})
}
