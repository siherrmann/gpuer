//go:build windows

package lsm

// syncDirOS: NTFS has no directory fsync (opening a directory for FlushFileBuffers needs backup semantics); metadata
// operations such as MoveFileEx are journaled, so the call is a no-op.
func syncDirOS(dir string) error { return nil }
