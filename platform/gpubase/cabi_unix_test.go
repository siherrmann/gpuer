//go:build !windows

package gpubase

import (
	"os"
	"runtime"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func openLibc(t *testing.T) uintptr {
	t.Helper()
	name := "libc.so.6"
	if runtime.GOOS == "darwin" {
		name = "/usr/lib/libSystem.B.dylib"
	}
	lib, err := OpenLibrary(name)
	if err != nil {
		t.Skip("system C library not loadable on this platform: " + err.Error())
	}
	return lib
}

func TestSymbol(t *testing.T) {
	lib := openLibc(t)

	t.Run("exported function resolves", func(t *testing.T) {
		fn, err := Symbol(lib, "getpid")
		require.NoError(t, err)
		assert.NotZero(t, fn)
	})

	t.Run("unknown function fails", func(t *testing.T) {
		fn, err := Symbol(lib, "no_such_export_xyz")
		assert.Error(t, err)
		assert.Zero(t, fn)
	})
}

func TestCallC(t *testing.T) {
	lib := openLibc(t)

	t.Run("no arguments", func(t *testing.T) {
		fn, err := Symbol(lib, "getpid")
		require.NoError(t, err)
		assert.Equal(t, uintptr(os.Getpid()), CallC(fn))
	})

	t.Run("pointer argument", func(t *testing.T) {
		fn, err := Symbol(lib, "strlen")
		require.NoError(t, err)
		s := []byte("hello\x00")
		assert.Equal(t, uintptr(5), CallC(fn, uintptr(unsafe.Pointer(&s[0]))))
	})
}
