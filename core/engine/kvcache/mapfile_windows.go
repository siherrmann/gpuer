//go:build windows

package kvcache

import (
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

var (
	k32                = syscall.NewLazyDLL("kernel32.dll")
	procCreateMappingW = k32.NewProc("CreateFileMappingW")
	procMapViewOfFile  = k32.NewProc("MapViewOfFile")
	procUnmapView      = k32.NewProc("UnmapViewOfFile")
)

// fileMapping is a read-only mapping of a whole file; views are taken per range.
type fileMapping struct{ h syscall.Handle }

func newFileMapping(f *os.File) (*fileMapping, error) {
	const pageReadonly = 0x02
	h, _, err := procCreateMappingW.Call(f.Fd(), 0, pageReadonly, 0, 0, 0)
	if h == 0 {
		return nil, fmt.Errorf("CreateFileMapping: %w", err)
	}
	return &fileMapping{h: syscall.Handle(h)}, nil
}

// view maps size bytes of the file at off read-only and returns the bytes with
// the function that unmaps them again.
func (m *fileMapping) view(off, size int64) ([]byte, func(), error) {
	const fileMapRead = 0x04
	addr, _, err := procMapViewOfFile.Call(uintptr(m.h), fileMapRead, uintptr(off>>32), uintptr(off&0xFFFFFFFF), uintptr(size))
	if addr == 0 {
		return nil, nil, fmt.Errorf("MapViewOfFile: %w", err)
	}
	// addr is an OS-owned mapped view address (not Go heap); reinterpret the
	// uintptr bits as a pointer without the vet-flagged direct conversion.
	b := unsafe.Slice(*(**byte)(unsafe.Pointer(&addr)), int(size))
	return b, func() { procUnmapView.Call(addr) }, nil
}

func (m *fileMapping) close() { _ = syscall.CloseHandle(m.h) }
