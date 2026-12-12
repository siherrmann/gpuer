//go:build !windows

package gpubase

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOpenLibrary(t *testing.T) {
	t.Run("system C library loads", func(t *testing.T) {
		name := "libc.so.6"
		if runtime.GOOS == "darwin" {
			name = "/usr/lib/libSystem.B.dylib"
		}
		h, err := OpenLibrary(name)
		if err != nil {
			t.Skip("system C library not loadable on this platform: " + err.Error())
		}
		assert.NotZero(t, h)
	})

	t.Run("unknown library fails", func(t *testing.T) {
		h, err := OpenLibrary("libdefinitely_not_a_real_library_xyz.so")
		assert.Error(t, err)
		assert.Zero(t, h)
	})

	t.Run("file that is not a library fails", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "garbage.so")
		require.NoError(t, os.WriteFile(path, []byte("not an object file"), 0o600))
		h, err := OpenLibrary(path)
		assert.Error(t, err)
		assert.Zero(t, h)
	})
}
