//go:build !windows

package main

import "os"

func openDirect(path string) (*os.File, error) { return os.Open(path) } // #nosec G304 -- the developer names the file

func aligned(n int) []byte { return make([]byte, n) }
