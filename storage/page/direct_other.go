//go:build !windows

package page

import "os"

// OpenDirect opens path read-only (no unbuffered mode on this platform in this library).
func OpenDirect(path string) (*os.File, error) { return os.Open(path) } // #nosec G304 -- the caller names the file

// AlignedBuf returns an n-byte buffer.
func AlignedBuf(n int) []byte { return make([]byte, n) }
