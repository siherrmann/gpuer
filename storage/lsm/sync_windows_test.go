//go:build windows

package lsm

import (
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSyncDirOS(t *testing.T) {
	t.Run("is a no-op: NTFS journals its metadata operations", func(t *testing.T) {
		assert.NoError(t, syncDirOS(t.TempDir()))
	})

	t.Run("a directory that is not there is no error either", func(t *testing.T) {
		assert.NoError(t, syncDirOS(filepath.Join(t.TempDir(), "missing")))
	})

	t.Run("a store on the real file system works without it", func(t *testing.T) {
		st, err := Open(Options{FS: OSFS{}, Dir: t.TempDir()})
		require.NoError(t, err)
		defer st.Close()
		assert.NotNil(t, st.Current())
	})
}
