//go:build !darwin && !linux

package kvcache

// madviseWillNeed does nothing here: the system has no madvise, and a cold
// layer is read in by the first access.
func madviseWillNeed(b []byte) error { return nil }
