package kvcache

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// streamPack returns a pack func that fills layer l with byte(l+1) for
// size(l) bytes and counts how often each layer was packed.
func streamPack(size func(int) int64, packs []int32) func(int) ([]byte, error) {
	return func(layer int) ([]byte, error) {
		if packs != nil {
			atomic.AddInt32(&packs[layer], 1)
		}
		return bytes.Repeat([]byte{byte(layer + 1)}, int(size(layer))), nil
	}
}

// newStreamFile opens a layerFile in a temp dir with the given layer sizes
// (layers below numResident are not reserved) and closes it with the test.
func newStreamFile(t *testing.T, sizes []int64, numResident int, packs []int32) *layerFile {
	t.Helper()
	size := func(l int) int64 { return sizes[l] }
	lf, err := newLayerFile(filepath.Join(t.TempDir(), "cold.bin"), len(sizes), numResident, size, streamPack(size, packs))
	require.NoError(t, err)
	require.NotNil(t, lf)
	t.Cleanup(lf.close)
	return lf
}

// newStreamStore opens a streaming ColdStore with uniform layers.
func newStreamStore(t *testing.T, numLayers, numResident int, layerBytes int64, packs []int32) *ColdStore {
	t.Helper()
	size := func(int) int64 { return layerBytes }
	cs, err := NewColdStoreLazy(newCPUDriver(t), numLayers, numResident, filepath.Join(t.TempDir(), "cold.bin"), size, streamPack(size, packs))
	require.NoError(t, err)
	require.NotNil(t, cs)
	t.Cleanup(cs.Close)
	require.True(t, cs.Streamable())
	return cs
}

func TestNewLayerFile(t *testing.T) {
	size := func(int) int64 { return 8 }
	pack := func(int) ([]byte, error) { return make([]byte, 8), nil }
	path := func(t *testing.T) string { return filepath.Join(t.TempDir(), "cold.bin") }

	t.Run("a missing path, size func or pack func is rejected", func(t *testing.T) {
		lf, err := newLayerFile("", 4, 1, size, pack)
		assert.ErrorContains(t, err, "needs a path")
		assert.Nil(t, lf)
		lf, err = newLayerFile(path(t), 4, 1, nil, pack)
		assert.Error(t, err)
		assert.Nil(t, lf)
		lf, err = newLayerFile(path(t), 4, 1, size, nil)
		assert.Error(t, err)
		assert.Nil(t, lf)
	})

	t.Run("reserves aligned ranges from sizes alone without packing", func(t *testing.T) {
		var sized []int
		sizeOf := func(l int) int64 {
			sized = append(sized, l)
			return map[int]int64{1: 100, 2: 0, 3: 70000}[l]
		}
		packed := false
		p := path(t)
		lf, err := newLayerFile(p, 4, 1, sizeOf, func(int) ([]byte, error) { packed = true; return nil, nil })
		require.NoError(t, err)
		t.Cleanup(lf.close)

		assert.Equal(t, []int{1, 2, 3}, sized, "resident layers are never sized")
		assert.Equal(t, []int64{-1, 0, -1, 65536}, lf.offs)
		assert.Equal(t, []int64{0, 100, 0, 70000}, lf.sizes)
		assert.Equal(t, int64(65536+70000), lf.fileSize)
		assert.Equal(t, int64(70000), lf.max)
		assert.Equal(t, []bool{false, false, false, false}, lf.staged)
		assert.False(t, packed, "construction must not pack anything")

		st, err := os.Stat(p)
		require.NoError(t, err)
		assert.Equal(t, lf.fileSize, st.Size())
	})

	t.Run("maps the whole file once and opens parallel readers", func(t *testing.T) {
		lf, err := newLayerFile(path(t), 3, 0, func(int) int64 { return 4096 }, pack)
		require.NoError(t, err)
		t.Cleanup(lf.close)
		assert.NotNil(t, lf.mapping)
		assert.Len(t, lf.whole, int(lf.fileSize))
		assert.NotNil(t, lf.unmapWhole)
		assert.Len(t, lf.readers, 8)
	})

	t.Run("a model with nothing cold gets an empty file and no mapping", func(t *testing.T) {
		p := path(t)
		lf, err := newLayerFile(p, 3, 3, size, pack)
		require.NoError(t, err)
		t.Cleanup(lf.close)
		assert.Zero(t, lf.fileSize)
		assert.Nil(t, lf.mapping)
		assert.Nil(t, lf.whole)
		assert.Zero(t, lf.max)
		st, err := os.Stat(p)
		require.NoError(t, err)
		assert.Zero(t, st.Size())
	})

	t.Run("zero layers is valid", func(t *testing.T) {
		lf, err := newLayerFile(path(t), 0, 0, size, pack)
		require.NoError(t, err)
		t.Cleanup(lf.close)
		assert.Empty(t, lf.offs)
	})

	t.Run("an existing file is truncated and starts out zeroed", func(t *testing.T) {
		p := path(t)
		require.NoError(t, os.WriteFile(p, bytes.Repeat([]byte{0xFF}, 1<<20), 0o600))
		lf, err := newLayerFile(p, 2, 0, func(int) int64 { return 4096 }, pack)
		require.NoError(t, err)
		t.Cleanup(lf.close)
		data, err := os.ReadFile(p)
		require.NoError(t, err)
		assert.Len(t, data, int(lf.fileSize))
		assert.Equal(t, make([]byte, 4096), data[:4096])
	})

	t.Run("a path in a missing directory errors", func(t *testing.T) {
		lf, err := newLayerFile(filepath.Join(t.TempDir(), "no", "such", "dir", "cold.bin"), 2, 0, size, pack)
		assert.ErrorContains(t, err, "create")
		assert.Nil(t, lf)
	})
}

func TestNewLayerFilePersistent(t *testing.T) {
	size := func(int) int64 { return 4096 }
	pack := streamPack(size, nil)

	t.Run("a missing path, size func or pack func is rejected", func(t *testing.T) {
		_, err := newLayerFilePersistent("", "k", 2, 0, size, pack)
		assert.Error(t, err)
		_, err = newLayerFilePersistent(filepath.Join(t.TempDir(), "c.bin"), "k", 2, 0, nil, pack)
		assert.Error(t, err)
		_, err = newLayerFilePersistent(filepath.Join(t.TempDir(), "c.bin"), "k", 2, 0, size, nil)
		assert.Error(t, err)
	})

	t.Run("a negative resident count is clamped to zero", func(t *testing.T) {
		var lf *layerFile
		require.NotPanics(t, func() {
			var err error
			lf, err = newLayerFilePersistent(filepath.Join(t.TempDir(), "c.bin"), "model", 3, -2, size, pack)
			require.NoError(t, err)
		})
		t.Cleanup(lf.close)
		assert.Equal(t, 0, lf.numResident)
	})

	t.Run("remembers its key and resident floor", func(t *testing.T) {
		lf, err := newLayerFilePersistent(filepath.Join(t.TempDir(), "c.bin"), "model", 4, 1, size, pack)
		require.NoError(t, err)
		t.Cleanup(lf.close)
		assert.Equal(t, "model", lf.persistKey)
		assert.Equal(t, 1, lf.numResident)
	})

	t.Run("adopts the staged layers and bytes of a previous store with the same key", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		first, err := newLayerFilePersistent(p, "model", 3, 1, size, pack)
		require.NoError(t, err)
		require.NoError(t, first.ensureStaged(1))
		first.close()
		_, err = os.Stat(p + ".meta")
		require.NoError(t, err, "close must write the sidecar")

		second, err := newLayerFilePersistent(p, "model", 3, 1, size, pack)
		require.NoError(t, err)
		t.Cleanup(second.close)
		assert.Equal(t, []bool{false, true, false}, second.staged)
		_, err = os.Stat(p + ".meta")
		assert.True(t, os.IsNotExist(err), "the sidecar is removed while the file may be rewritten")

		got := make([]byte, 4096)
		_, err = second.f.ReadAt(got, second.offs[1])
		require.NoError(t, err)
		assert.Equal(t, bytes.Repeat([]byte{2}, 4096), got, "the staged bytes survive reopening")
	})

	t.Run("another key starts from scratch", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		first, err := newLayerFilePersistent(p, "model", 3, 1, size, pack)
		require.NoError(t, err)
		require.NoError(t, first.ensureStaged(1))
		first.close()

		second, err := newLayerFilePersistent(p, "other", 3, 1, size, pack)
		require.NoError(t, err)
		t.Cleanup(second.close)
		assert.Equal(t, []bool{false, false, false}, second.staged)
	})

	t.Run("an empty key never reads or leaves a sidecar", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		writeMeta(t, p, layerMeta{Key: "", NumResident: 1, Sizes: []int64{0, 4096, 4096}, Staged: []bool{false, true, true}})
		lf, err := newLayerFilePersistent(p, "", 3, 1, size, pack)
		require.NoError(t, err)
		assert.Equal(t, []bool{false, false, false}, lf.staged)
		lf.close()
		_, err = os.Stat(p)
		assert.True(t, os.IsNotExist(err))
	})
}

func TestLayerFile_ensureStaged(t *testing.T) {
	sizes := []int64{50, 100, 200, 0, 300}

	t.Run("packs a layer once and writes it at its reserved offset", func(t *testing.T) {
		packs := make([]int32, len(sizes))
		lf := newStreamFile(t, sizes, 1, packs)
		require.NoError(t, lf.ensureStaged(2))
		require.NoError(t, lf.ensureStaged(2))
		assert.Equal(t, int32(1), atomic.LoadInt32(&packs[2]))
		assert.True(t, lf.staged[2])

		got := make([]byte, 200)
		_, err := lf.f.ReadAt(got, lf.offs[2])
		require.NoError(t, err)
		assert.Equal(t, bytes.Repeat([]byte{3}, 200), got)
	})

	t.Run("out-of-range layers, resident layers and empty layers are no-ops", func(t *testing.T) {
		packs := make([]int32, len(sizes))
		lf := newStreamFile(t, sizes, 1, packs)
		assert.NoError(t, lf.ensureStaged(-1))
		assert.NoError(t, lf.ensureStaged(len(sizes)))
		assert.NoError(t, lf.ensureStaged(0), "resident layer")
		assert.NoError(t, lf.ensureStaged(3), "zero-sized layer")
		for l := range packs {
			assert.Zero(t, atomic.LoadInt32(&packs[l]), "layer %d", l)
		}
	})

	t.Run("a pack error is wrapped and the layer stays unstaged", func(t *testing.T) {
		boom := errors.New("pack failed")
		lf, err := newLayerFile(filepath.Join(t.TempDir(), "c.bin"), 2, 0, func(int) int64 { return 16 },
			func(int) ([]byte, error) { return nil, boom })
		require.NoError(t, err)
		t.Cleanup(lf.close)
		err = lf.ensureStaged(1)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "pack layer 1")
		assert.False(t, lf.staged[1])
	})

	t.Run("a blob of the wrong length is rejected", func(t *testing.T) {
		lf, err := newLayerFile(filepath.Join(t.TempDir(), "c.bin"), 1, 0, func(int) int64 { return 16 },
			func(int) ([]byte, error) { return make([]byte, 15), nil })
		require.NoError(t, err)
		t.Cleanup(lf.close)
		assert.ErrorContains(t, lf.ensureStaged(0), "packed 15 B, reserved 16 B")
		assert.False(t, lf.staged[0])
	})

	t.Run("a closed store cannot stage", func(t *testing.T) {
		packs := make([]int32, len(sizes))
		lf := newStreamFile(t, sizes, 1, packs)
		lf.close()
		assert.ErrorContains(t, lf.ensureStaged(1), "store is closed")
		assert.Zero(t, atomic.LoadInt32(&packs[1]))
	})

	t.Run("concurrent callers pack a layer exactly once", func(t *testing.T) {
		packs := make([]int32, len(sizes))
		lf := newStreamFile(t, sizes, 0, packs)
		var wg sync.WaitGroup
		errs := make(chan error, 16)
		for i := 0; i < 16; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				errs <- lf.ensureStaged(4)
			}()
		}
		wg.Wait()
		close(errs)
		for err := range errs {
			assert.NoError(t, err)
		}
		assert.Equal(t, int32(1), atomic.LoadInt32(&packs[4]))
	})

	t.Run("different layers stage in parallel", func(t *testing.T) {
		var active, maxSeen int32
		lf, err := newLayerFile(filepath.Join(t.TempDir(), "c.bin"), 4, 0, func(int) int64 { return 64 },
			func(int) ([]byte, error) {
				n := atomic.AddInt32(&active, 1)
				for {
					m := atomic.LoadInt32(&maxSeen)
					if n <= m || atomic.CompareAndSwapInt32(&maxSeen, m, n) {
						break
					}
				}
				for dl := time.Now().Add(2 * time.Second); atomic.LoadInt32(&maxSeen) < 2 && time.Now().Before(dl); {
					runtime.Gosched()
				} // rendezvous: wait until two stages overlap (bounded)
				atomic.AddInt32(&active, -1)
				return make([]byte, 64), nil
			})
		require.NoError(t, err)
		t.Cleanup(lf.close)
		var wg sync.WaitGroup
		for l := 0; l < 4; l++ {
			wg.Add(1)
			go func() { defer wg.Done(); assert.NoError(t, lf.ensureStaged(l)) }()
		}
		wg.Wait()
		assert.GreaterOrEqual(t, atomic.LoadInt32(&maxSeen), int32(2))
	})
}

func TestLayerFile_close(t *testing.T) {
	t.Run("nil receiver is a no-op", func(t *testing.T) {
		var lf *layerFile
		assert.NotPanics(t, lf.close)
	})

	t.Run("removes the scratch file of a non-persistent store", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		lf, err := newLayerFile(p, 2, 0, func(int) int64 { return 4096 }, streamPack(func(int) int64 { return 4096 }, nil))
		require.NoError(t, err)
		lf.close()
		_, err = os.Stat(p)
		assert.True(t, os.IsNotExist(err))
	})

	t.Run("releases the mapping, the readers and the file handle", func(t *testing.T) {
		lf := newStreamFile(t, []int64{4096, 4096}, 0, nil)
		readers := append([]*os.File(nil), lf.readers...)
		f := lf.f
		lf.close()
		assert.Nil(t, lf.f)
		assert.Nil(t, lf.whole)
		assert.Nil(t, lf.mapping)
		assert.Nil(t, lf.unmapWhole)
		for _, r := range readers {
			_, err := r.Stat()
			assert.Error(t, err, "reader must be closed")
		}
		_, err := f.Stat()
		assert.Error(t, err, "file must be closed")
	})

	t.Run("a persistent store keeps its file and writes the sidecar", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		size := func(int) int64 { return 4096 }
		lf, err := newLayerFilePersistent(p, "model", 2, 0, size, streamPack(size, nil))
		require.NoError(t, err)
		require.NoError(t, lf.ensureStaged(0))
		lf.close()
		_, err = os.Stat(p)
		assert.NoError(t, err)
		staged, ok := readLayerMeta(p, "model", 0, []int64{4096, 4096})
		require.True(t, ok)
		assert.Equal(t, []bool{true, false}, staged)
	})

	t.Run("a second close is a no-op", func(t *testing.T) {
		lf := newStreamFile(t, []int64{64}, 0, nil)
		lf.close()
		assert.NotPanics(t, lf.close)
	})
}

func TestColdStore_Streamable(t *testing.T) {
	t.Run("nil receiver is false", func(t *testing.T) {
		var cs *ColdStore
		assert.False(t, cs.Streamable())
	})

	t.Run("a store without a layer file is false", func(t *testing.T) {
		assert.False(t, (&ColdStore{}).Streamable())
	})

	t.Run("a lazily staged store is true", func(t *testing.T) {
		assert.True(t, newStreamStore(t, 3, 1, 64, nil).Streamable())
	})

	t.Run("stays true after Close because the layer file is kept", func(t *testing.T) {
		cs := newStreamStore(t, 3, 1, 64, nil)
		cs.Close()
		assert.True(t, cs.Streamable())
	})
}

func TestColdStore_MaxLayerBytes(t *testing.T) {
	t.Run("nil receiver and non-streaming store are zero", func(t *testing.T) {
		var cs *ColdStore
		assert.Zero(t, cs.MaxLayerBytes())
		assert.Zero(t, (&ColdStore{}).MaxLayerBytes())
	})

	t.Run("is the largest cold layer", func(t *testing.T) {
		sizes := []int64{999, 100, 300, 200}
		size := func(l int) int64 { return sizes[l] }
		cs, err := NewColdStoreLazy(newCPUDriver(t), 4, 1, filepath.Join(t.TempDir(), "c.bin"), size, streamPack(size, nil))
		require.NoError(t, err)
		require.NotNil(t, cs)
		t.Cleanup(cs.Close)
		assert.Equal(t, int64(300), cs.MaxLayerBytes(), "the resident layer 0 must not count")
	})

	t.Run("a store with nothing cold reports zero", func(t *testing.T) {
		assert.Zero(t, newStreamStore(t, 2, 2, 64, nil).MaxLayerBytes())
	})
}

func TestColdStore_ReadLayer(t *testing.T) {
	t.Run("a store that cannot stream errors", func(t *testing.T) {
		var cs *ColdStore
		_, err := cs.ReadLayer(0, make([]byte, 8))
		assert.ErrorContains(t, err, "not staged")
		_, err = (&ColdStore{}).ReadLayer(0, make([]byte, 8))
		assert.ErrorContains(t, err, "not staged")
	})

	t.Run("reads back the packed bytes of a layer", func(t *testing.T) {
		cs := newStreamStore(t, 4, 1, 4096, nil)
		for l := 1; l < 4; l++ {
			dst := make([]byte, 4096)
			n, err := cs.ReadLayer(l, dst)
			require.NoError(t, err)
			assert.Equal(t, 4096, n)
			assert.Equal(t, bytes.Repeat([]byte{byte(l + 1)}, 4096), dst)
		}
	})

	t.Run("stages on first use and never packs a staged layer again", func(t *testing.T) {
		packs := make([]int32, 3)
		cs := newStreamStore(t, 3, 1, 64, packs)
		dst := make([]byte, 64)
		for i := 0; i < 3; i++ {
			_, err := cs.ReadLayer(2, dst)
			require.NoError(t, err)
		}
		assert.Equal(t, int32(1), atomic.LoadInt32(&packs[2]))
		assert.Zero(t, atomic.LoadInt32(&packs[1]), "only the requested layer is packed")
	})

	t.Run("a larger destination is only filled up to the layer size", func(t *testing.T) {
		cs := newStreamStore(t, 2, 0, 16, nil)
		dst := bytes.Repeat([]byte{0xEE}, 32)
		n, err := cs.ReadLayer(1, dst)
		require.NoError(t, err)
		assert.Equal(t, 16, n)
		assert.Equal(t, bytes.Repeat([]byte{2}, 16), dst[:16])
		assert.Equal(t, bytes.Repeat([]byte{0xEE}, 16), dst[16:], "bytes past the layer are untouched")
	})

	t.Run("a destination smaller than the layer errors", func(t *testing.T) {
		cs := newStreamStore(t, 2, 0, 64, nil)
		n, err := cs.ReadLayer(1, make([]byte, 63))
		assert.ErrorContains(t, err, "needs 64 B, scratch is 63 B")
		assert.Zero(t, n)
	})

	t.Run("out-of-range and resident layers error", func(t *testing.T) {
		cs := newStreamStore(t, 3, 1, 64, nil)
		for _, l := range []int{-1, 0, 3, 100} {
			_, err := cs.ReadLayer(l, make([]byte, 64))
			assert.ErrorContains(t, err, "not staged", "layer %d", l)
		}
	})

	t.Run("a pack failure surfaces from the read", func(t *testing.T) {
		boom := errors.New("pack failed")
		cs, err := NewColdStoreLazy(newCPUDriver(t), 2, 0, filepath.Join(t.TempDir(), "c.bin"),
			func(int) int64 { return 8 }, func(int) ([]byte, error) { return nil, boom })
		require.NoError(t, err)
		t.Cleanup(cs.Close)
		_, err = cs.ReadLayer(1, make([]byte, 8))
		assert.ErrorIs(t, err, boom)
	})

	t.Run("reading after Close errors instead of panicking", func(t *testing.T) {
		cs := newStreamStore(t, 3, 0, 64, nil)
		_, err := cs.ReadLayer(1, make([]byte, 64))
		require.NoError(t, err)
		cs.Close()
		assert.NotPanics(t, func() {
			_, err = cs.ReadLayer(1, make([]byte, 64))
		})
		assert.Error(t, err, "a staged layer cannot be read from a closed file")
		_, err = cs.ReadLayer(2, make([]byte, 64))
		assert.ErrorContains(t, err, "closed", "an unstaged layer cannot be packed into a closed file")
	})
}

func TestLayerFile_readParallel(t *testing.T) {
	const big = 9 << 20
	pattern := func(n int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(i % 253)
		}
		return b
	}
	newFile := func(t *testing.T, n int) (*layerFile, []byte) {
		t.Helper()
		want := pattern(n)
		lf, err := newLayerFile(filepath.Join(t.TempDir(), "c.bin"), 1, 0,
			func(int) int64 { return int64(n) },
			func(int) ([]byte, error) { return want, nil })
		require.NoError(t, err)
		t.Cleanup(lf.close)
		require.NoError(t, lf.ensureStaged(0))
		return lf, want
	}

	t.Run("copies out of the whole-file mapping when there is one", func(t *testing.T) {
		lf, want := newFile(t, 4096)
		require.NotNil(t, lf.whole)
		dst := make([]byte, 4096)
		require.NoError(t, lf.readParallel(dst, lf.offs[0]))
		assert.Equal(t, want, dst)
	})

	t.Run("reads a sub-range at an offset", func(t *testing.T) {
		lf, want := newFile(t, 4096)
		dst := make([]byte, 100)
		require.NoError(t, lf.readParallel(dst, lf.offs[0]+50))
		assert.Equal(t, want[50:150], dst)
	})

	t.Run("without a mapping a small read goes through ReadAt", func(t *testing.T) {
		lf, want := newFile(t, 4096)
		lf.whole = nil
		dst := make([]byte, 4096)
		require.NoError(t, lf.readParallel(dst, lf.offs[0]))
		assert.Equal(t, want, dst)
	})

	t.Run("without a mapping a large read is split across the readers", func(t *testing.T) {
		lf, want := newFile(t, big)
		lf.whole = nil
		require.NotEmpty(t, lf.readers)
		dst := make([]byte, big)
		require.NoError(t, lf.readParallel(dst, lf.offs[0]))
		assert.True(t, bytes.Equal(want, dst))
	})

	t.Run("a large read with no readers falls back to one ReadAt", func(t *testing.T) {
		lf, want := newFile(t, big)
		lf.whole = nil
		for _, r := range lf.readers {
			_ = r.Close()
		}
		lf.readers = nil
		dst := make([]byte, big)
		require.NoError(t, lf.readParallel(dst, lf.offs[0]))
		assert.True(t, bytes.Equal(want, dst))
	})

	t.Run("a failing reader surfaces its error", func(t *testing.T) {
		lf, _ := newFile(t, big)
		lf.whole = nil
		for _, r := range lf.readers {
			_ = r.Close()
		}
		assert.Error(t, lf.readParallel(make([]byte, big), lf.offs[0]))
	})

	t.Run("a failing single read surfaces its error", func(t *testing.T) {
		lf, _ := newFile(t, 4096)
		lf.whole = nil
		require.NoError(t, lf.f.Close())
		assert.Error(t, lf.readParallel(make([]byte, 4096), lf.offs[0]))
	})
}

func TestColdStore_MapLayer(t *testing.T) {
	t.Run("a store that cannot stream errors", func(t *testing.T) {
		var cs *ColdStore
		b, unmap, err := cs.MapLayer(0)
		assert.ErrorContains(t, err, "not staged")
		assert.Nil(t, b)
		assert.Nil(t, unmap)
	})

	t.Run("maps the staged bytes of a layer", func(t *testing.T) {
		cs := newStreamStore(t, 3, 1, 4096, nil)
		b, unmap, err := cs.MapLayer(2)
		require.NoError(t, err)
		require.NotNil(t, unmap)
		assert.Equal(t, bytes.Repeat([]byte{3}, 4096), b)
		unmap()
	})

	t.Run("stages the layer on first use", func(t *testing.T) {
		packs := make([]int32, 3)
		cs := newStreamStore(t, 3, 1, 64, packs)
		_, unmap, err := cs.MapLayer(2)
		require.NoError(t, err)
		unmap()
		assert.Equal(t, int32(1), atomic.LoadInt32(&packs[2]))
	})

	t.Run("out-of-range and resident layers error", func(t *testing.T) {
		cs := newStreamStore(t, 3, 1, 64, nil)
		for _, l := range []int{-1, 0, 3} {
			_, _, err := cs.MapLayer(l)
			assert.ErrorContains(t, err, "not staged", "layer %d", l)
		}
	})

	t.Run("a pack failure surfaces from the mapping", func(t *testing.T) {
		boom := errors.New("pack failed")
		cs, err := NewColdStoreLazy(newCPUDriver(t), 2, 0, filepath.Join(t.TempDir(), "c.bin"),
			func(int) int64 { return 8 }, func(int) ([]byte, error) { return nil, boom })
		require.NoError(t, err)
		t.Cleanup(cs.Close)
		_, _, err = cs.MapLayer(1)
		assert.ErrorIs(t, err, boom)
	})

	t.Run("creates the file mapping lazily when none exists and reuses it", func(t *testing.T) {
		cs := newStreamStore(t, 3, 1, 4096, nil)
		cs.lf.mapping.close()
		cs.lf.mapping = nil

		b, unmap, err := cs.MapLayer(1)
		require.NoError(t, err)
		assert.Equal(t, bytes.Repeat([]byte{2}, 4096), b)
		unmap()
		require.NotNil(t, cs.lf.mapping)

		first := cs.lf.mapping
		_, unmap, err = cs.MapLayer(2)
		require.NoError(t, err)
		unmap()
		assert.Same(t, first, cs.lf.mapping)
	})
}

func TestCopyParallel(t *testing.T) {
	pattern := func(n int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(i%251 + 1)
		}
		return b
	}

	tests := []struct {
		name string
		n    int
	}{
		{"empty", 0},
		{"a few bytes", 7},
		{"just below the parallel threshold", 8<<20 - 1},
		{"exactly the parallel threshold", 8 << 20},
		{"above the threshold and not a multiple of the chunk", 8<<20 + 4097},
		{"several chunks", 33<<20 + 13},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			src := pattern(tc.n)
			dst := make([]byte, tc.n)
			copyParallel(dst, src)
			assert.True(t, bytes.Equal(src, dst))
		})
	}

	t.Run("a larger destination keeps its tail", func(t *testing.T) {
		src := pattern(10 << 20)
		dst := bytes.Repeat([]byte{0xAA}, 10<<20+8)
		copyParallel(dst, src)
		assert.True(t, bytes.Equal(src, dst[:10<<20]))
		assert.Equal(t, bytes.Repeat([]byte{0xAA}, 8), dst[10<<20:])
	})
}

func TestColdStore_StageLayers(t *testing.T) {
	// StageLayers must pack every cold layer exactly once, run the packs
	// concurrently (that is its whole point: one pack at a time capped
	// promotion at one CPU thread), and leave each layer's bytes readable.
	t.Run("packs every cold layer once, concurrently, and leaves them readable", func(t *testing.T) {
		const numLayers, numResident, layerBytes = 12, 2, 1 << 20
		var (
			packs   [numLayers]int32
			active  int32
			maxSeen int32
			mu      sync.Mutex
		)
		pack := func(layer int) ([]byte, error) {
			atomic.AddInt32(&packs[layer], 1)
			n := atomic.AddInt32(&active, 1)
			mu.Lock()
			if n > maxSeen {
				maxSeen = n
			}
			mu.Unlock()
			for dl := time.Now().Add(2 * time.Second); func() bool { mu.Lock(); defer mu.Unlock(); return maxSeen < 2 }() && time.Now().Before(dl); {
				runtime.Gosched()
			} // rendezvous: wait until two packs overlap (bounded)
			atomic.AddInt32(&active, -1)
			return bytes.Repeat([]byte{byte(layer + 1)}, layerBytes), nil
		}
		cs, err := NewColdStoreLazy(newCPUDriver(t), numLayers, numResident, filepath.Join(t.TempDir(), "cold.bin"),
			func(int) int64 { return layerBytes }, pack)
		require.NoError(t, err)
		require.NotNil(t, cs)
		t.Cleanup(cs.Close)
		require.True(t, cs.Streamable())

		require.NoError(t, cs.StageLayers(context.Background(), numResident, numLayers, 4))

		assert.GreaterOrEqual(t, maxSeen, int32(2), "layers must be packed concurrently, not one after another")
		buf := make([]byte, layerBytes)
		for l := numResident; l < numLayers; l++ {
			require.Equal(t, int32(1), atomic.LoadInt32(&packs[l]), "layer %d must be packed exactly once", l)
			n, err := cs.ReadLayer(l, buf)
			require.NoError(t, err)
			require.Equal(t, layerBytes, n)
			assert.Equal(t, byte(l+1), buf[0])
			assert.Equal(t, byte(l+1), buf[layerBytes-1])
			assert.Equal(t, int32(1), atomic.LoadInt32(&packs[l]), "reading a staged layer must not pack it again")
		}
		for l := 0; l < numResident; l++ {
			assert.Zero(t, atomic.LoadInt32(&packs[l]), "resident layers are never staged")
		}
	})

	t.Run("a cancelled context stops staging instead of packing the rest of the model", func(t *testing.T) {
		packs := make([]int32, 6)
		cs := newStreamStore(t, 6, 1, 4096, packs)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		assert.ErrorIs(t, cs.StageLayers(ctx, 1, 6, 2), context.Canceled)
		for l := range packs {
			assert.Zero(t, atomic.LoadInt32(&packs[l]), "layer %d", l)
		}
	})

	t.Run("a store that cannot stream is a no-op", func(t *testing.T) {
		var cs *ColdStore
		assert.NoError(t, cs.StageLayers(context.Background(), 0, 4, 2))
		assert.NoError(t, (&ColdStore{}).StageLayers(context.Background(), 0, 4, 2))
	})

	t.Run("stages only the requested range", func(t *testing.T) {
		packs := make([]int32, 8)
		cs := newStreamStore(t, 8, 1, 64, packs)
		require.NoError(t, cs.StageLayers(context.Background(), 3, 6, 2))
		for l := range packs {
			want := int32(0)
			if l >= 3 && l < 6 {
				want = 1
			}
			assert.Equal(t, want, atomic.LoadInt32(&packs[l]), "layer %d", l)
		}
	})

	t.Run("an out-of-range window is clamped to the model", func(t *testing.T) {
		packs := make([]int32, 4)
		cs := newStreamStore(t, 4, 1, 64, packs)
		require.NoError(t, cs.StageLayers(context.Background(), -5, 100, 2))
		assert.Zero(t, atomic.LoadInt32(&packs[0]), "resident layer 0 has nothing to stage")
		for l := 1; l < 4; l++ {
			assert.Equal(t, int32(1), atomic.LoadInt32(&packs[l]), "layer %d", l)
		}
	})

	t.Run("an empty or inverted window does nothing", func(t *testing.T) {
		packs := make([]int32, 4)
		cs := newStreamStore(t, 4, 1, 64, packs)
		assert.NoError(t, cs.StageLayers(context.Background(), 2, 2, 2))
		assert.NoError(t, cs.StageLayers(context.Background(), 3, 1, 2))
		for l := range packs {
			assert.Zero(t, atomic.LoadInt32(&packs[l]), "layer %d", l)
		}
	})

	t.Run("fewer than one worker still stages everything", func(t *testing.T) {
		packs := make([]int32, 4)
		cs := newStreamStore(t, 4, 1, 64, packs)
		require.NoError(t, cs.StageLayers(context.Background(), 1, 4, 0))
		for l := 1; l < 4; l++ {
			assert.Equal(t, int32(1), atomic.LoadInt32(&packs[l]), "layer %d", l)
		}
	})

	t.Run("returns the first pack error and skips the remaining layers", func(t *testing.T) {
		boom := errors.New("pack failed")
		var calls int32
		cs, err := NewColdStoreLazy(newCPUDriver(t), 40, 0, filepath.Join(t.TempDir(), "c.bin"),
			func(int) int64 { return 8 },
			func(int) ([]byte, error) {
				atomic.AddInt32(&calls, 1)
				return nil, boom
			})
		require.NoError(t, err)
		t.Cleanup(cs.Close)
		assert.ErrorIs(t, cs.StageLayers(context.Background(), 0, 40, 1), boom)
		assert.Equal(t, int32(1), atomic.LoadInt32(&calls), "a single worker stops at the first failure")
	})

	t.Run("is idempotent", func(t *testing.T) {
		packs := make([]int32, 4)
		cs := newStreamStore(t, 4, 1, 64, packs)
		require.NoError(t, cs.StageLayers(context.Background(), 1, 4, 2))
		require.NoError(t, cs.StageLayers(context.Background(), 1, 4, 2))
		for l := 1; l < 4; l++ {
			assert.Equal(t, int32(1), atomic.LoadInt32(&packs[l]), "layer %d", l)
		}
	})
}
