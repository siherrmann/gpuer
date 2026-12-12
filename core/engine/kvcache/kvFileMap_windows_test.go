//go:build windows

package kvcache

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newSizedFile creates a file of size zero bytes and closes it on cleanup.
func newSizedFile(t *testing.T, size int64) (*os.File, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "map.bin")
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE, 0o600)
	require.NoError(t, err)
	t.Cleanup(func() { _ = f.Close() })
	require.NoError(t, f.Truncate(size))
	return f, path
}

func TestMapShared(t *testing.T) {
	t.Run("maps the file writable and shared", func(t *testing.T) {
		f, path := newSizedFile(t, 1<<16)
		m, err := mapShared(f, 1<<16)
		require.NoError(t, err)
		t.Cleanup(func() { _ = unmapShared(m) })
		require.Len(t, m, 1<<16)
		assert.Equal(t, make([]byte, 1<<16), m, "an extended file reads as zeros")
		m[0], m[1<<16-1] = 0xAB, 0xCD
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		assert.Equal(t, byte(0xAB), data[0])
		assert.Equal(t, byte(0xCD), data[1<<16-1])
	})

	t.Run("a size beyond 4 GiB splits into both size words", func(t *testing.T) {
		f, _ := newSizedFile(t, 5<<30)
		m, err := mapShared(f, 5<<30)
		require.NoError(t, err)
		t.Cleanup(func() { _ = unmapShared(m) })
		m[5<<30-1] = 1
		assert.Len(t, m, 5<<30)
	})

	t.Run("an empty mapping errors", func(t *testing.T) {
		f, _ := newSizedFile(t, 0)
		_, err := mapShared(f, 0)
		assert.ErrorContains(t, err, "CreateFileMapping")
	})
}

func TestUnmapShared(t *testing.T) {
	t.Run("an unmapped view lets the file be removed", func(t *testing.T) {
		f, path := newSizedFile(t, 4096)
		m, err := mapShared(f, 4096)
		require.NoError(t, err)
		require.NoError(t, unmapShared(m))
		require.NoError(t, f.Close())
		assert.NoError(t, os.Remove(path))
	})

	t.Run("a range that is not a view errors", func(t *testing.T) {
		assert.Error(t, unmapShared(make([]byte, 16)))
	})
}
