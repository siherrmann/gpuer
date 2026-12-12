//go:build !darwin && !linux && !windows

package kvcache

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAvailableBytes(t *testing.T) {
	t.Run("free space is not reportable and reads as zero without error", func(t *testing.T) {
		n, err := availableBytes(t.TempDir())
		assert.NoError(t, err)
		assert.Zero(t, n)
	})

	t.Run("a nonexistent directory is not an error either", func(t *testing.T) {
		n, err := availableBytes("/no/such/directory/gpuer-test")
		assert.NoError(t, err)
		assert.Zero(t, n)
	})
}
