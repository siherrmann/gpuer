//go:build !darwin && !linux

package kvcache

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestMadviseWillNeed(t *testing.T) {
	t.Run("empty slice is a no-op", func(t *testing.T) {
		assert.NoError(t, madviseWillNeed(nil))
	})

	t.Run("a real region is accepted and ignored", func(t *testing.T) {
		assert.NoError(t, madviseWillNeed(make([]byte, 4096)))
	})
}
