//go:build linux

package seglog

import (
	"os"
	"syscall"
	"unsafe"
)

func openDirect(path string) (*os.File, error) {
	return os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0) // #nosec G304 -- the caller names the file
}

// alignedBuf returns n bytes (n a multiple of PageSize) whose address is page aligned.
func alignedBuf(n int) []byte {
	b := make([]byte, n+PageSize)
	off := int(uintptr(unsafe.Pointer(&b[0])) & (PageSize - 1)) // #nosec G103 -- only the address is read, to align the buffer
	if off != 0 {
		off = PageSize - off
	}
	return b[off : off+n]
}
