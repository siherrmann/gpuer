//go:build darwin || linux

package kvcache

import (
	"syscall"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMadviseWillNeed(t *testing.T) {
	t.Run("empty slice is a no-op", func(t *testing.T) {
		assert.NoError(t, madviseWillNeed(nil))
		assert.NoError(t, madviseWillNeed([]byte{}))
	})

	t.Run("a real page-backed region succeeds", func(t *testing.T) {
		// madvise needs a page-aligned address, which a Go heap slice does not
		// guarantee, so use an anonymous mapping like the cold store does.
		b, err := syscall.Mmap(-1, 0, int(pageSize), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		require.NoError(t, err)
		defer func() { _ = syscall.Munmap(b) }()
		assert.NoError(t, madviseWillNeed(b))
	})

	t.Run("a multi-page region succeeds", func(t *testing.T) {
		b, err := syscall.Mmap(-1, 0, int(pageSize)*4, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		require.NoError(t, err)
		defer func() { _ = syscall.Munmap(b) }()
		assert.NoError(t, madviseWillNeed(b))
		assert.NoError(t, madviseWillNeed(b[:100]), "a partial first page is rounded by the kernel")
	})

	t.Run("an unaligned start inside a mapping is rounded to its page and accepted", func(t *testing.T) {
		b, err := syscall.Mmap(-1, 0, int(pageSize)*2, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		require.NoError(t, err)
		defer func() { _ = syscall.Munmap(b) }()
		assert.NoError(t, madviseWillNeed(b[1:]))
		assert.NoError(t, madviseWillNeed(b[pageSize+7:pageSize+9]))
	})

	t.Run("a range outside any mapping is reported", func(t *testing.T) {
		b, err := syscall.Mmap(-1, 0, int(pageSize)*2, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
		require.NoError(t, err)
		require.NoError(t, syscall.Munmap(b))
		assert.Error(t, madviseWillNeed(b[1:]))
	})
}
