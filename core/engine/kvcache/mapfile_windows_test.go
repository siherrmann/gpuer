//go:build windows

package kvcache

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mapGranularity is the Windows allocation granularity a view offset must be a
// multiple of; layerFile aligns every layer to it.
const mapGranularity = 64 << 10

// writeMapFile creates a file of n bytes where byte i is byte(i%251).
func writeMapFile(t *testing.T, n int) (*os.File, []byte) {
	t.Helper()
	data := make([]byte, n)
	for i := range data {
		data[i] = byte(i % 251)
	}
	f, err := os.OpenFile(filepath.Join(t.TempDir(), "map.bin"), os.O_RDWR|os.O_CREATE, 0o600)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	_, err = f.Write(data)
	require.NoError(t, err)
	return f, data
}

func TestNewFileMapping(t *testing.T) {
	t.Run("creates a read-only mapping object for a non-empty file", func(t *testing.T) {
		f, _ := writeMapFile(t, mapGranularity)
		m, err := newFileMapping(f)
		require.NoError(t, err)
		require.NotNil(t, m)
		assert.NotZero(t, m.h)
		m.close()
	})

	t.Run("an empty file cannot be mapped", func(t *testing.T) {
		f, _ := writeMapFile(t, 0)
		m, err := newFileMapping(f)
		assert.ErrorContains(t, err, "CreateFileMapping")
		assert.Nil(t, m)
	})

	t.Run("a closed file cannot be mapped", func(t *testing.T) {
		f, _ := writeMapFile(t, 4096)
		require.NoError(t, f.Close())
		m, err := newFileMapping(f)
		assert.Error(t, err)
		assert.Nil(t, m)
	})
}

func TestFileMapping_view(t *testing.T) {
	f, data := writeMapFile(t, 2*mapGranularity)
	m, err := newFileMapping(f)
	require.NoError(t, err)
	t.Cleanup(m.close)

	t.Run("maps the whole file", func(t *testing.T) {
		b, unmap, err := m.view(0, int64(len(data)))
		require.NoError(t, err)
		require.NotNil(t, unmap)
		assert.Equal(t, data, b)
		unmap()
	})

	t.Run("maps a granularity-aligned sub-range", func(t *testing.T) {
		b, unmap, err := m.view(mapGranularity, 1000)
		require.NoError(t, err)
		require.Len(t, b, 1000)
		assert.Equal(t, data[mapGranularity:mapGranularity+1000], b)
		unmap()
	})

	t.Run("an unaligned offset is rejected", func(t *testing.T) {
		b, unmap, err := m.view(1, 16)
		assert.ErrorContains(t, err, "MapViewOfFile")
		assert.Nil(t, b)
		assert.Nil(t, unmap)
	})

	t.Run("a range past the end of the file is rejected", func(t *testing.T) {
		_, _, err := m.view(0, int64(len(data))+mapGranularity)
		assert.Error(t, err)
	})
}

func TestFileMapping_close(t *testing.T) {
	f, data := writeMapFile(t, mapGranularity)

	t.Run("earlier views stay valid after the mapping handle is closed", func(t *testing.T) {
		m, err := newFileMapping(f)
		require.NoError(t, err)
		b, unmap, err := m.view(0, int64(len(data)))
		require.NoError(t, err)
		defer unmap()
		assert.NotPanics(t, m.close)
		assert.Equal(t, data, b)
	})

	t.Run("a closed mapping can no longer create views", func(t *testing.T) {
		m, err := newFileMapping(f)
		require.NoError(t, err)
		m.close()
		_, _, err = m.view(0, 16)
		assert.Error(t, err)
	})
}
