//go:build windows

package lsm

import (
	"fmt"
	"io/fs"
	"syscall"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTransientOS(t *testing.T) {
	t.Run("the errors a rename over an open handle produces are transient", func(t *testing.T) {
		// ACCESS_DENIED, SHARING_VIOLATION and LOCK_VIOLATION: they clear as
		// soon as the reader, the virus scanner or the indexer lets go.
		for _, en := range []syscall.Errno{5, 32, 33} {
			require.Truef(t, transientOS(en), "errno %d", en)
			require.Truef(t, transientOS(fmt.Errorf("rename: %w", en)), "errno %d wrapped", en)
		}
	})

	t.Run("another errno is not", func(t *testing.T) {
		for _, en := range []syscall.Errno{2, 80, 183} {
			require.Falsef(t, transientOS(en), "errno %d", en)
		}
	})

	t.Run("an error that is no errno is not", func(t *testing.T) {
		assert.False(t, transientOS(nil))
		assert.False(t, transientOS(ErrCorrupt))
	})

	t.Run("isTransient agrees", func(t *testing.T) {
		assert.True(t, isTransient(syscall.Errno(32)))
		assert.False(t, isTransient(fs.ErrNotExist))
	})
}
