//go:build windows

package kvcache

import (
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewColdStoreLazy(t *testing.T) {
	size := func(int) int64 { return 4096 }
	pack := streamPack(size, nil)

	t.Run("an empty path means no cold store", func(t *testing.T) {
		cs, err := NewColdStoreLazy(nil, 4, 2, "", size, pack)
		require.NoError(t, err)
		assert.Nil(t, cs)
	})

	t.Run("a missing pack func means no cold store", func(t *testing.T) {
		cs, err := NewColdStoreLazy(nil, 4, 2, "irrelevant", nil, nil)
		require.NoError(t, err)
		assert.Nil(t, cs)
	})

	t.Run("a missing size func is an error", func(t *testing.T) {
		cs, err := NewColdStoreLazy(nil, 4, 2, filepath.Join(t.TempDir(), "c.bin"), nil, pack)
		assert.Error(t, err)
		assert.Nil(t, cs)
	})

	t.Run("builds a streaming store without needing a driver", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStoreLazy(nil, 4, 1, p, size, pack)
		require.NoError(t, err)
		require.NotNil(t, cs)
		assert.True(t, cs.Streamable())
		assert.Equal(t, int64(4096), cs.MaxLayerBytes())
		_, err = os.Stat(p)
		assert.NoError(t, err)
		cs.Close()
		_, err = os.Stat(p)
		assert.True(t, os.IsNotExist(err), "the scratch file is removed on Close")
	})

	t.Run("a path in a missing directory is an error", func(t *testing.T) {
		cs, err := NewColdStoreLazy(nil, 4, 1, filepath.Join(t.TempDir(), "no", "dir", "c.bin"), size, pack)
		assert.Error(t, err)
		assert.Nil(t, cs)
	})
}

func TestNewColdStore(t *testing.T) {
	t.Run("never builds a zero-copy store on Windows", func(t *testing.T) {
		cs, err := NewColdStore(nil, nil, 2, "irrelevant")
		require.NoError(t, err)
		assert.Nil(t, cs)
	})

	t.Run("ignores real blobs, driver and path", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStore(newCPUDriver(t), [][]byte{{1, 2, 3}, {4, 5, 6}}, 0, p)
		require.NoError(t, err)
		assert.Nil(t, cs)
		_, err = os.Stat(p)
		assert.True(t, os.IsNotExist(err), "no scratch file may be created")
	})
}

func TestColdStore_FileBacked(t *testing.T) {
	t.Run("nil, zero and streaming stores are not file-backed", func(t *testing.T) {
		var nilStore *ColdStore
		assert.False(t, nilStore.FileBacked())
		assert.False(t, (&ColdStore{}).FileBacked())
		assert.False(t, newStreamStore(t, 3, 1, 64, nil).FileBacked(), "streaming reads are not zero-copy file backing")
	})
}

func TestColdStore_Buffer(t *testing.T) {
	cs := newStreamStore(t, 3, 1, 64, nil)

	t.Run("there is never a zero-copy device buffer", func(t *testing.T) {
		for _, l := range []int{-1, 0, 1, 2, 3, 100} {
			assert.Nil(t, cs.Buffer(l), "layer %d", l)
		}
	})

	t.Run("nil receiver returns nil", func(t *testing.T) {
		var nilStore *ColdStore
		assert.Nil(t, nilStore.Buffer(0))
	})
}

func TestColdStore_Bytes(t *testing.T) {
	t.Run("no memory is mapped zero-copy", func(t *testing.T) {
		var nilStore *ColdStore
		assert.Zero(t, nilStore.Bytes())
		assert.Zero(t, (&ColdStore{}).Bytes())
		assert.Zero(t, newStreamStore(t, 3, 1, 64, nil).Bytes())
	})
}

func TestColdStore_Close(t *testing.T) {
	t.Run("nil and zero-value stores are no-ops", func(t *testing.T) {
		var nilStore *ColdStore
		assert.NotPanics(t, nilStore.Close)
		assert.NotPanics(t, (&ColdStore{}).Close)
	})

	t.Run("removes the scratch file of a streaming store", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		size := func(int) int64 { return 64 }
		cs, err := NewColdStoreLazy(nil, 3, 1, p, size, streamPack(size, nil))
		require.NoError(t, err)
		cs.Close()
		_, err = os.Stat(p)
		assert.True(t, os.IsNotExist(err))
	})

	t.Run("a second Close is a no-op", func(t *testing.T) {
		cs := newStreamStore(t, 3, 1, 64, nil)
		cs.Close()
		assert.NotPanics(t, cs.Close)
	})
}

func TestColdStore_Prefetch(t *testing.T) {
	t.Run("is a no-op for every store and layer", func(t *testing.T) {
		var nilStore *ColdStore
		cs := newStreamStore(t, 3, 1, 64, nil)
		for _, l := range []int{-1, 0, 1, 99} {
			assert.NotPanics(t, func() { nilStore.Prefetch(l) })
			assert.NotPanics(t, func() { (&ColdStore{}).Prefetch(l) })
			assert.NotPanics(t, func() { cs.Prefetch(l) })
		}
	})
}

func TestColdStore_PrefetchAhead(t *testing.T) {
	t.Run("is a no-op for every store and distance", func(t *testing.T) {
		var nilStore *ColdStore
		cs := newStreamStore(t, 3, 1, 64, nil)
		for _, ahead := range []int{-1, 0, 2, 99} {
			assert.NotPanics(t, func() { nilStore.PrefetchAhead(0, ahead) })
			assert.NotPanics(t, func() { (&ColdStore{}).PrefetchAhead(0, ahead) })
			assert.NotPanics(t, func() { cs.PrefetchAhead(0, ahead) })
		}
	})
}

func TestNewColdStoreLazyPersistent(t *testing.T) {
	size := func(int) int64 { return 4096 }

	t.Run("an empty path or a missing pack func means no cold store", func(t *testing.T) {
		cs, err := NewColdStoreLazyPersistent(nil, 4, 1, "", "key", size, streamPack(size, nil))
		require.NoError(t, err)
		assert.Nil(t, cs)
		cs, err = NewColdStoreLazyPersistent(nil, 4, 1, "irrelevant", "key", size, nil)
		require.NoError(t, err)
		assert.Nil(t, cs)
	})

	t.Run("a missing size func is an error", func(t *testing.T) {
		cs, err := NewColdStoreLazyPersistent(nil, 4, 1, filepath.Join(t.TempDir(), "c.bin"), "key", nil, streamPack(size, nil))
		assert.Error(t, err)
		assert.Nil(t, cs)
	})

	t.Run("a key keeps the file and a sidecar across Close", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStoreLazyPersistent(nil, 4, 1, p, "key", size, streamPack(size, nil))
		require.NoError(t, err)
		require.NotNil(t, cs)
		assert.True(t, cs.Streamable())
		cs.Close()
		_, err = os.Stat(p)
		assert.NoError(t, err)
		_, err = os.Stat(p + ".meta")
		assert.NoError(t, err)
	})

	t.Run("an empty key behaves like the plain constructor and removes its file", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		cs, err := NewColdStoreLazyPersistent(nil, 4, 1, p, "", size, streamPack(size, nil))
		require.NoError(t, err)
		require.NotNil(t, cs)
		cs.Close()
		_, err = os.Stat(p)
		assert.True(t, os.IsNotExist(err))
	})

	t.Run("a second store with the same key adopts the staged layers", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "c.bin")
		packs := make([]int32, 4)
		pack := streamPack(size, packs)

		cs, err := NewColdStoreLazyPersistent(nil, 4, 1, p, "key", size, pack)
		require.NoError(t, err)
		_, err = cs.ReadLayer(2, make([]byte, 4096))
		require.NoError(t, err)
		cs.Close()

		cs, err = NewColdStoreLazyPersistent(nil, 4, 1, p, "key", size, pack)
		require.NoError(t, err)
		t.Cleanup(cs.Close)
		dst := make([]byte, 4096)
		_, err = cs.ReadLayer(2, dst)
		require.NoError(t, err)
		assert.Equal(t, byte(3), dst[0])
		assert.Equal(t, int32(1), atomic.LoadInt32(&packs[2]), "the staged layer is not packed again")
	})
}
