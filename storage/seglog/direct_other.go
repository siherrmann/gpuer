//go:build !windows && !linux

package seglog

import "os"

func openDirect(path string) (*os.File, error) { return nil, os.ErrInvalid }

func alignedBuf(n int) []byte { return make([]byte, n) }
