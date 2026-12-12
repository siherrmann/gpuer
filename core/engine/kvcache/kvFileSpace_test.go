//go:build darwin || linux

package kvcache

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestAvailableBytes(t *testing.T) {
	t.Run("a real directory reports positive free space", func(t *testing.T) {
		n, err := availableBytes(t.TempDir())
		assert.NoError(t, err)
		assert.Positive(t, n)
	})

	t.Run("a nonexistent directory errors", func(t *testing.T) {
		_, err := availableBytes("/no/such/directory/gpuer-test")
		assert.Error(t, err)
	})
}
