//go:build windows

package gpubase

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenLibrary(t *testing.T) {
	t.Run("bare system library name loads", func(t *testing.T) {
		h, err := OpenLibrary("kernel32.dll")
		require.NoError(t, err)
		assert.NotZero(t, h)
	})

	t.Run("absolute path loads with altered search path", func(t *testing.T) {
		root := os.Getenv("SystemRoot")
		if root == "" {
			t.Skip("SystemRoot not set")
		}
		path := filepath.Join(root, "System32", "kernel32.dll")
		if _, err := os.Stat(path); err != nil {
			t.Skip("kernel32.dll not found at " + path)
		}
		h, err := OpenLibrary(path)
		require.NoError(t, err)
		assert.NotZero(t, h)
	})

	t.Run("unknown bare name fails", func(t *testing.T) {
		h, err := OpenLibrary("definitely_not_a_real_library_xyz.dll")
		assert.Error(t, err)
		assert.Zero(t, h)
	})

	t.Run("missing file at an absolute path fails", func(t *testing.T) {
		h, err := OpenLibrary(filepath.Join(t.TempDir(), "missing.dll"))
		assert.Error(t, err)
		assert.Zero(t, h)
	})

	t.Run("path that is not a library fails", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "garbage.dll")
		require.NoError(t, os.WriteFile(path, []byte("not a pe image"), 0o600))
		h, err := OpenLibrary(path)
		assert.Error(t, err)
		assert.Zero(t, h)
	})

	t.Run("embedded NUL in a path is rejected before the syscall", func(t *testing.T) {
		h, err := OpenLibrary("C:\\bad\x00name.dll")
		assert.Error(t, err)
		assert.Zero(t, h)
	})
}
