//go:build !windows

package lsm

import (
	"syscall"
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestTransientOS(t *testing.T) {
	t.Run("a busy device is transient", func(t *testing.T) {
		assert.True(t, transientOS(syscall.EBUSY))
		assert.True(t, transientOS(syscall.EAGAIN))
	})

	t.Run("a missing file and no error are not", func(t *testing.T) {
		assert.False(t, transientOS(syscall.ENOENT))
		assert.False(t, transientOS(nil))
	})

	t.Run("isTransient agrees", func(t *testing.T) {
		assert.True(t, isTransient(syscall.EBUSY))
		assert.True(t, isTransient(syscall.EAGAIN))
	})
}
