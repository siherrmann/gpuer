//go:build windows

package seglog

import (
	"os"
	"syscall"
	"unsafe"
)

const fileFlagNoBuffering = 0x20000000

func openDirect(path string) (*os.File, error) {
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	h, err := syscall.CreateFile(p, syscall.GENERIC_READ,
		syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE|syscall.FILE_SHARE_DELETE,
		nil, syscall.OPEN_EXISTING, syscall.FILE_ATTRIBUTE_NORMAL|fileFlagNoBuffering, 0)
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(h), path), nil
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
