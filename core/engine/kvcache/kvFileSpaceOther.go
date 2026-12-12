//go:build !darwin && !linux

package kvcache

// availableBytes reports no space on the systems without statfs.
func availableBytes(dir string) (int64, error) { return 0, nil }
