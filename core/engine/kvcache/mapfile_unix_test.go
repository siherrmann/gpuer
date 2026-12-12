//go:build !windows

package kvcache

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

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
	t.Run("wraps the file without touching it", func(t *testing.T) {
		f, _ := writeMapFile(t, mapAlign)
		m, err := newFileMapping(f)
		require.NoError(t, err)
		require.NotNil(t, m)
		assert.Same(t, f, m.f)
	})

	t.Run("an empty file still yields a mapping object", func(t *testing.T) {
		f, _ := writeMapFile(t, 0)
		m, err := newFileMapping(f)
		require.NoError(t, err)
		assert.NotNil(t, m)
	})
}

func TestFileMapping_view(t *testing.T) {
	f, data := writeMapFile(t, 2*mapAlign)
	m, err := newFileMapping(f)
	require.NoError(t, err)

	t.Run("maps the whole file read-only", func(t *testing.T) {
		b, unmap, err := m.view(0, int64(len(data)))
		require.NoError(t, err)
		require.NotNil(t, unmap)
		assert.Equal(t, data, b)
		unmap()
	})

	t.Run("maps an aligned sub-range", func(t *testing.T) {
		b, unmap, err := m.view(mapAlign, 1000)
		require.NoError(t, err)
		require.Len(t, b, 1000)
		assert.Equal(t, data[mapAlign:mapAlign+1000], b)
		unmap()
	})

	t.Run("a view reflects later writes to the file (MAP_SHARED)", func(t *testing.T) {
		b, unmap, err := m.view(0, 16)
		require.NoError(t, err)
		defer unmap()
		_, err = f.WriteAt([]byte{0xAB}, 3)
		require.NoError(t, err)
		assert.Equal(t, byte(0xAB), b[3])
	})

	t.Run("an unaligned offset is rejected", func(t *testing.T) {
		b, unmap, err := m.view(1, 16)
		assert.Error(t, err)
		assert.Nil(t, b)
		assert.Nil(t, unmap)
	})

	t.Run("a zero length is rejected", func(t *testing.T) {
		_, _, err := m.view(0, 0)
		assert.Error(t, err)
	})
}

func TestFileMapping_close(t *testing.T) {
	f, data := writeMapFile(t, mapAlign)
	m, err := newFileMapping(f)
	require.NoError(t, err)

	t.Run("is a no-op and keeps earlier views valid", func(t *testing.T) {
		b, unmap, err := m.view(0, int64(len(data)))
		require.NoError(t, err)
		defer unmap()
		assert.NotPanics(t, m.close)
		assert.Equal(t, data, b)
	})

	t.Run("can be called repeatedly", func(t *testing.T) {
		assert.NotPanics(t, m.close)
		assert.NotPanics(t, m.close)
	})
}
