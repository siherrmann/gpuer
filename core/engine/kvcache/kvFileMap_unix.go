//go:build !windows

package kvcache

import (
	"os"
	"syscall"
)

// mapShared maps size bytes of f read-write and shared, so writes through the
// mapping are writes to the file.
func mapShared(f *os.File, size int64) ([]byte, error) {
	return syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
}

// unmapShared releases a mapping from mapShared.
func unmapShared(b []byte) error { return syscall.Munmap(b) }
