//go:build windows

package gpubase

import (
	"os"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSymbol(t *testing.T) {
	lib, err := OpenLibrary("kernel32.dll")
	require.NoError(t, err)

	t.Run("exported function resolves", func(t *testing.T) {
		fn, err := Symbol(lib, "GetCurrentProcessId")
		require.NoError(t, err)
		assert.NotZero(t, fn)
	})

	t.Run("unknown function fails", func(t *testing.T) {
		fn, err := Symbol(lib, "NoSuchExportXyz")
		assert.Error(t, err)
		assert.Zero(t, fn)
	})
}

func TestCallC(t *testing.T) {
	lib, err := OpenLibrary("kernel32.dll")
	require.NoError(t, err)

	t.Run("no arguments", func(t *testing.T) {
		fn, err := Symbol(lib, "GetCurrentProcessId")
		require.NoError(t, err)
		assert.Equal(t, uintptr(os.Getpid()), CallC(fn))
	})

	t.Run("pointer argument", func(t *testing.T) {
		fn, err := Symbol(lib, "lstrlenA")
		require.NoError(t, err)
		s := []byte("hello\x00")
		assert.Equal(t, uintptr(5), CallC(fn, uintptr(unsafe.Pointer(&s[0]))))
	})
}
