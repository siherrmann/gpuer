package rocm

import (
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLoadSymbols(t *testing.T) {
	t.Run("unsupported OS", func(t *testing.T) {
		saveGlobals(t)
		LoadOnce = sync.Once{}
		LoadErr = nil
		mockGOOS = "darwin"
		err := LoadSymbols()
		assert.ErrorContains(t, err, "unsupported OS: darwin")
	})

	t.Run("result is cached by the once guard", func(t *testing.T) {
		saveGlobals(t)
		LoadOnce = sync.Once{}
		LoadErr = nil
		mockGOOS = "plan9"
		first := LoadSymbols()
		require.Error(t, first)
		mockGOOS = runtime.GOOS
		assert.Equal(t, first, LoadSymbols(), "later calls return the first outcome")
	})

	t.Run("already loaded", func(t *testing.T) {
		saveGlobals(t)
		markLoaded()
		assert.NoError(t, LoadSymbols())
	})

	t.Run("done once but HIP never loaded", func(t *testing.T) {
		saveGlobals(t)
		markLoaded()
		HipLoaded = false
		assert.ErrorContains(t, LoadSymbols(), "HIP not loaded")
	})

	t.Run("recorded load error is returned", func(t *testing.T) {
		saveGlobals(t)
		markLoaded()
		LoadErr = assert.AnError
		assert.ErrorIs(t, LoadSymbols(), assert.AnError)
	})

	t.Run("linux library names are not found on a non-linux host", func(t *testing.T) {
		if runtime.GOOS == "linux" {
			t.Skip("host is linux: the real library may exist")
		}
		saveGlobals(t)
		LoadOnce = sync.Once{}
		LoadErr = nil
		HipLoaded = false
		mockGOOS = "linux"
		assert.ErrorContains(t, LoadSymbols(), "failed to load library")
	})

	t.Run("windows library names resolve consistently", func(t *testing.T) {
		saveGlobals(t)
		LoadOnce = sync.Once{}
		LoadErr = nil
		HipLoaded = false
		mockGOOS = "windows"
		err := LoadSymbols()
		if err == nil {
			assert.True(t, HipLoaded)
			assert.NotNil(t, HipInit)
		}
	})
}

func TestLoadLibrary(t *testing.T) {
	t.Run("nonexistent library", func(t *testing.T) {
		h, err := loadLibrary([]string{"nonexistent_hip_lib_12345.so"})
		assert.ErrorContains(t, err, "failed to load library")
		assert.Equal(t, uintptr(0), h)
	})
	t.Run("all candidates failing wraps the last error", func(t *testing.T) {
		_, err := loadLibrary([]string{"nonexistent_a_12345.so", "nonexistent_b_12345.so"})
		require.Error(t, err)
		assert.ErrorContains(t, err, "failed to load library")
	})
	t.Run("no candidates", func(t *testing.T) {
		h, err := loadLibrary(nil)
		assert.Error(t, err)
		assert.Equal(t, uintptr(0), h)
	})
}

func TestRocmSDKInstallCandidates(t *testing.T) {
	mk := func(t *testing.T, root, version, file string) string {
		dir := filepath.Join(root, "AMD", "ROCm", version, "bin")
		require.NoError(t, os.MkdirAll(dir, 0o755))
		p := filepath.Join(dir, file)
		require.NoError(t, os.WriteFile(p, []byte("x"), 0o644))
		return p
	}

	t.Run("finds installs newest first", func(t *testing.T) {
		root := t.TempDir()
		old := mk(t, root, "6.1", "hipblas.dll")
		newer := mk(t, root, "7.2", "hipblas.dll")
		t.Setenv("ProgramFiles", root)
		t.Setenv("ProgramW6432", "")
		assert.Equal(t, []string{newer, old}, rocmSDKInstallCandidates("hipblas.dll"))
	})
	t.Run("versions compare numerically, not lexically", func(t *testing.T) {
		root := t.TempDir()
		v7 := mk(t, root, "7.2", "hipblas.dll")
		v10 := mk(t, root, "10.0", "hipblas.dll")
		t.Setenv("ProgramFiles", root)
		t.Setenv("ProgramW6432", "")
		assert.Equal(t, []string{v10, v7}, rocmSDKInstallCandidates("hipblas.dll"))
	})
	t.Run("only the requested file name matches", func(t *testing.T) {
		root := t.TempDir()
		mk(t, root, "7.2", "other.dll")
		t.Setenv("ProgramFiles", root)
		t.Setenv("ProgramW6432", "")
		assert.Empty(t, rocmSDKInstallCandidates("hipblas.dll"))
	})
	t.Run("both program files roots are searched", func(t *testing.T) {
		r1, r2 := t.TempDir(), t.TempDir()
		a := mk(t, r1, "6.0", "hipblas.dll")
		b := mk(t, r2, "7.0", "hipblas.dll")
		t.Setenv("ProgramFiles", r1)
		t.Setenv("ProgramW6432", r2)
		assert.ElementsMatch(t, []string{a, b}, rocmSDKInstallCandidates("hipblas.dll"))
	})
	t.Run("empty directory yields no candidates", func(t *testing.T) {
		t.Setenv("ProgramFiles", t.TempDir())
		t.Setenv("ProgramW6432", "")
		assert.Empty(t, rocmSDKInstallCandidates("hipblas.dll"))
	})
	t.Run("without env vars the default root is used", func(t *testing.T) {
		t.Setenv("ProgramFiles", "")
		t.Setenv("ProgramW6432", "")
		assert.Empty(t, rocmSDKInstallCandidates("definitely-not-a-real-file.dll"))
	})
}

func TestRocmVersionLess(t *testing.T) {
	t.Run("compares components numerically", func(t *testing.T) {
		assert.True(t, rocmVersionLess("7.2", "10.0"))
		assert.False(t, rocmVersionLess("10.0", "7.2"))
		assert.True(t, rocmVersionLess("6.1", "6.1.1"))
		assert.False(t, rocmVersionLess("6.1", "6.1"))
	})
	t.Run("non-numeric components fall back to string order", func(t *testing.T) {
		assert.True(t, rocmVersionLess("a", "b"))
	})
}

func TestSdkVersionOf(t *testing.T) {
	t.Run("extracts the version directory", func(t *testing.T) {
		assert.Equal(t, "7.2", sdkVersionOf(filepath.Join("AMD", "ROCm", "7.2", "bin", "hipblas.dll")))
	})
}
