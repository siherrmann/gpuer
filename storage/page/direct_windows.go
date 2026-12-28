//go:build windows

package page

import (
	"os"
	"syscall"
	"unsafe"
)

// OpenDirect opens path read-only with unbuffered I/O (FILE_FLAG_NO_BUFFERING): reads bypass the OS cache, so
// timings are those of the device. Offsets, lengths and buffers must be 4 KiB aligned (see AlignedBuf).
func OpenDirect(path string) (*os.File, error) {
	p, err := syscall.UTF16PtrFromString(path)
	if err != nil {
		return nil, err
	}
	h, err := syscall.CreateFile(p, syscall.GENERIC_READ, syscall.FILE_SHARE_READ|syscall.FILE_SHARE_WRITE|syscall.FILE_SHARE_DELETE,
		nil, syscall.OPEN_EXISTING, syscall.FILE_ATTRIBUTE_NORMAL|0x20000000, 0)
	if err != nil {
		return nil, err
	}
	return os.NewFile(uintptr(h), path), nil
}

// AlignedBuf returns an n-byte slice whose address is 4 KiB aligned.
func AlignedBuf(n int) []byte {
	b := make([]byte, n+4096)
	off := int(uintptr(unsafe.Pointer(&b[0])) & 4095) // #nosec G103 -- only the address is read, to align the buffer
	if off != 0 {
		off = 4096 - off
	}
	return b[off : off+n]
}
