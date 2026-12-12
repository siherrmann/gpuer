package cuda

import (
	"runtime"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadSymbols(t *testing.T) {
	// Pick the OS whose library names cannot exist on this host.
	foreign := "linux"
	if runtime.GOOS == "linux" {
		foreign = "windows"
	}

	t.Run("unsupported OS", func(t *testing.T) {
		installFakeCuda(t)
		for _, goos := range []string{"darwin", "plan9", ""} {
			LoadOnce = sync.Once{}
			LoadErr = nil
			CudaLoaded = false
			mockGOOS = goos
			err := LoadSymbols()
			require.Error(t, err)
			assert.ErrorContains(t, err, "unsupported OS: "+goos)
			assert.False(t, CudaLoaded)
		}
	})

	t.Run("missing CUDA library reports a load failure", func(t *testing.T) {
		installFakeCuda(t)
		LoadOnce = sync.Once{}
		LoadErr = nil
		CudaLoaded = false
		mockGOOS = foreign
		err := LoadSymbols()
		require.Error(t, err)
		assert.ErrorContains(t, err, "failed to load library")
		assert.False(t, CudaLoaded)
	})

	t.Run("result is memoized by LoadOnce", func(t *testing.T) {
		installFakeCuda(t)
		LoadOnce = sync.Once{}
		LoadErr = nil
		mockGOOS = "darwin"
		first := LoadSymbols()
		require.Error(t, first)

		// A later call must not re-run detection even with another OS set.
		mockGOOS = foreign
		second := LoadSymbols()
		assert.Equal(t, first, second)
		assert.ErrorContains(t, second, "unsupported OS: darwin")
	})

	t.Run("already loaded returns the stored error", func(t *testing.T) {
		installFakeCuda(t)
		LoadErr = nil
		assert.NoError(t, LoadSymbols())
		LoadErr = assert.AnError
		assert.ErrorIs(t, LoadSymbols(), assert.AnError)
	})
}

func TestLoadLibrary(t *testing.T) {
	t.Run("nonexistent library", func(t *testing.T) {
		h, err := loadLibrary([]string{"nonexistent_cuda_lib_12345.so"})
		assert.Equal(t, uintptr(0), h)
		assert.ErrorContains(t, err, "failed to load library")
	})
	t.Run("all candidates missing keeps the last error", func(t *testing.T) {
		h, err := loadLibrary([]string{"nonexistent_a_12345.so", "nonexistent_b_12345.so"})
		assert.Equal(t, uintptr(0), h)
		assert.Error(t, err)
	})
	t.Run("empty candidate list", func(t *testing.T) {
		h, err := loadLibrary(nil)
		assert.Equal(t, uintptr(0), h)
		assert.Error(t, err)
	})
	t.Run("falls through to the first loadable candidate", func(t *testing.T) {
		h, err := loadLibrary([]string{"nonexistent_cuda_lib_12345.so", systemLibrary()})
		require.NoError(t, err)
		assert.NotEqual(t, uintptr(0), h)
	})
	t.Run("first loadable candidate wins", func(t *testing.T) {
		h, err := loadLibrary([]string{systemLibrary(), "nonexistent_cuda_lib_12345.so"})
		require.NoError(t, err)
		assert.NotEqual(t, uintptr(0), h)
	})
}
