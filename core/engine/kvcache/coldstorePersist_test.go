package kvcache

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const persistLayers, persistResident, persistBytes = 6, 1, 1 << 16

// openPersistent opens a persistent store whose pack func counts its calls and
// fills layer l with byte(l+1).
func openPersistent(t *testing.T, path, key string, packs *int32, size int64) *ColdStore {
	t.Helper()
	cs, err := NewColdStoreLazyPersistent(newCPUDriver(t), persistLayers, persistResident, path, key,
		func(int) int64 { return size },
		func(layer int) ([]byte, error) {
			atomic.AddInt32(packs, 1)
			return bytes.Repeat([]byte{byte(layer + 1)}, int(size)), nil
		})
	require.NoError(t, err)
	require.NotNil(t, cs)
	return cs
}

// readAll reads every cold layer and checks its fill byte.
func readAll(t *testing.T, cs *ColdStore, size int64) {
	t.Helper()
	buf := make([]byte, size)
	for l := persistResident; l < persistLayers; l++ {
		n, err := cs.ReadLayer(l, buf)
		require.NoError(t, err)
		require.Equal(t, int(size), n)
		require.Equal(t, byte(l+1), buf[0])
		require.Equal(t, byte(l+1), buf[size-1])
	}
}

// writeMeta writes a sidecar for path with the given content.
func writeMeta(t *testing.T, path string, m layerMeta) {
	t.Helper()
	raw, err := json.Marshal(m)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(layerMetaPath(path), raw, 0o600))
}

func TestLayerMetaPath(t *testing.T) {
	tests := []struct {
		name, in, want string
	}{
		{"appends the sidecar suffix", "cold.bin", "cold.bin.meta"},
		{"keeps the directory", filepath.Join("a", "b", "cold.bin"), filepath.Join("a", "b", "cold.bin") + ".meta"},
		{"an empty path yields only the suffix", "", ".meta"},
		{"a path that already has a suffix gets another", "x.meta", "x.meta.meta"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, layerMetaPath(tc.in))
		})
	}
}

func TestReadLayerMeta(t *testing.T) {
	sizes := []int64{0, 100, 200}
	valid := layerMeta{Key: "k", NumResident: 1, Sizes: sizes, Staged: []bool{false, true, false}}

	t.Run("a matching sidecar returns the staged flags", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		writeMeta(t, path, valid)
		staged, ok := readLayerMeta(path, "k", 1, sizes)
		assert.True(t, ok)
		assert.Equal(t, []bool{false, true, false}, staged)
	})

	t.Run("a missing sidecar is not trusted", func(t *testing.T) {
		staged, ok := readLayerMeta(filepath.Join(t.TempDir(), "cold.bin"), "k", 1, sizes)
		assert.False(t, ok)
		assert.Nil(t, staged)
	})

	t.Run("a corrupt sidecar is not trusted", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		require.NoError(t, os.WriteFile(layerMetaPath(path), []byte("{not json"), 0o600))
		_, ok := readLayerMeta(path, "k", 1, sizes)
		assert.False(t, ok)
	})

	t.Run("an empty sidecar is not trusted", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		require.NoError(t, os.WriteFile(layerMetaPath(path), nil, 0o600))
		_, ok := readLayerMeta(path, "k", 1, sizes)
		assert.False(t, ok)
	})

	mismatches := []struct {
		name  string
		mod   func(m *layerMeta)
		key   string
		res   int
		sizes []int64
	}{
		{"another key", func(m *layerMeta) {}, "other", 1, sizes},
		{"another resident floor", func(m *layerMeta) {}, "k", 2, sizes},
		{"another layer size", func(m *layerMeta) {}, "k", 1, []int64{0, 100, 201}},
		{"another layer count", func(m *layerMeta) {}, "k", 1, []int64{0, 100}},
		{"a staged list of the wrong length", func(m *layerMeta) { m.Staged = []bool{true} }, "k", 1, sizes},
		{"no staged list at all", func(m *layerMeta) { m.Staged = nil }, "k", 1, sizes},
	}
	for _, tc := range mismatches {
		t.Run("a sidecar for "+tc.name+" is not trusted", func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "cold.bin")
			m := valid
			tc.mod(&m)
			writeMeta(t, path, m)
			staged, ok := readLayerMeta(path, tc.key, tc.res, tc.sizes)
			assert.False(t, ok)
			assert.Nil(t, staged)
		})
	}
}

func TestLayerFile_persist(t *testing.T) {
	t.Run("writes a sidecar that readLayerMeta accepts", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		sizes := []int64{0, 64, 128}
		lf := &layerFile{path: path, persistKey: "model", numResident: 1, sizes: sizes, staged: []bool{false, true, false}}
		lf.persist()

		staged, ok := readLayerMeta(path, "model", 1, sizes)
		require.True(t, ok)
		assert.Equal(t, []bool{false, true, false}, staged)
	})

	t.Run("leaves no temporary file behind", func(t *testing.T) {
		dir := t.TempDir()
		path := filepath.Join(dir, "cold.bin")
		lf := &layerFile{path: path, persistKey: "model", sizes: []int64{8}, staged: []bool{true}}
		lf.persist()

		entries, err := os.ReadDir(dir)
		require.NoError(t, err)
		require.Len(t, entries, 1)
		assert.Equal(t, "cold.bin.meta", entries[0].Name())
	})

	t.Run("replaces an older sidecar", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		lf := &layerFile{path: path, persistKey: "model", sizes: []int64{8, 8}, staged: []bool{false, false}}
		lf.persist()
		lf.staged = []bool{true, true}
		lf.persist()

		staged, ok := readLayerMeta(path, "model", 0, []int64{8, 8})
		require.True(t, ok)
		assert.Equal(t, []bool{true, true}, staged)
	})

	t.Run("an unwritable location is silently skipped", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "missing-dir", "cold.bin")
		lf := &layerFile{path: path, persistKey: "model", sizes: []int64{8}, staged: []bool{true}}
		assert.NotPanics(t, lf.persist)
		_, err := os.Stat(layerMetaPath(path))
		assert.True(t, os.IsNotExist(err))
	})

	t.Run("a store with the same key reuses the packed layers", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		var packs int32

		cs := openPersistent(t, path, "model-a", &packs, persistBytes)
		require.NoError(t, cs.StageLayers(context.Background(), persistResident, persistLayers, 2))
		require.Equal(t, int32(persistLayers-persistResident), atomic.LoadInt32(&packs))
		cs.Close()
		_, err := os.Stat(path)
		require.NoError(t, err, "a persistent store keeps its file")

		packs = 0
		cs = openPersistent(t, path, "model-a", &packs, persistBytes)
		readAll(t, cs, persistBytes)
		assert.Zero(t, atomic.LoadInt32(&packs), "nothing is packed again")
		cs.Close()
	})

	t.Run("only the layers that were staged are reused", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		var packs int32

		cs := openPersistent(t, path, "model-a", &packs, persistBytes)
		_, err := cs.ReadLayer(persistResident, make([]byte, persistBytes))
		require.NoError(t, err)
		cs.Close()

		packs = 0
		cs = openPersistent(t, path, "model-a", &packs, persistBytes)
		readAll(t, cs, persistBytes)
		assert.Equal(t, int32(persistLayers-persistResident-1), atomic.LoadInt32(&packs))
		cs.Close()
	})

	t.Run("a different key or different layer sizes repack", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		var packs int32
		cs := openPersistent(t, path, "model-a", &packs, persistBytes)
		require.NoError(t, cs.StageLayers(context.Background(), persistResident, persistLayers, 2))
		cs.Close()

		for name, c := range map[string]struct {
			key  string
			size int64
		}{"other key": {"model-b", persistBytes}, "other size": {"model-a", persistBytes * 2}} {
			t.Run(name, func(t *testing.T) {
				packs = 0
				cs := openPersistent(t, path, c.key, &packs, c.size)
				readAll(t, cs, c.size)
				assert.Equal(t, int32(persistLayers-persistResident), atomic.LoadInt32(&packs))
				cs.Close()
			})
		}
	})

	t.Run("a store that never wrote its sidecar is not trusted", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		var packs int32
		cs := openPersistent(t, path, "model-a", &packs, persistBytes)
		require.NoError(t, cs.StageLayers(context.Background(), persistResident, persistLayers, 2))
		cs.Close()
		require.NoError(t, os.Remove(path+".meta"))

		packs = 0
		cs = openPersistent(t, path, "model-a", &packs, persistBytes)
		readAll(t, cs, persistBytes)
		assert.Equal(t, int32(persistLayers-persistResident), atomic.LoadInt32(&packs))
		cs.Close()
	})

	t.Run("a file whose length changed behind the sidecar is not trusted", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		var packs int32
		cs := openPersistent(t, path, "model-a", &packs, persistBytes)
		require.NoError(t, cs.StageLayers(context.Background(), persistResident, persistLayers, 2))
		cs.Close()
		require.NoError(t, os.Truncate(path, 4096))

		packs = 0
		cs = openPersistent(t, path, "model-a", &packs, persistBytes)
		readAll(t, cs, persistBytes)
		assert.Equal(t, int32(persistLayers-persistResident), atomic.LoadInt32(&packs))
		cs.Close()
	})

	t.Run("the plain constructor still deletes its file on close", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "cold.bin")
		cs, err := NewColdStoreLazy(newCPUDriver(t), 3, 1, path, func(int) int64 { return 4096 },
			func(int) ([]byte, error) { return make([]byte, 4096), nil })
		require.NoError(t, err)
		require.NotNil(t, cs)
		cs.Close()
		_, err = os.Stat(path)
		assert.True(t, os.IsNotExist(err))
		_, err = os.Stat(path + ".meta")
		assert.True(t, os.IsNotExist(err), "a non-persistent store never writes a sidecar")
	})
}
