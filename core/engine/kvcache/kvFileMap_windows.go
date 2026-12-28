//go:build windows

package kvcache

import (
	"fmt"
	"os"
	"unsafe"

	"golang.org/x/sys/windows"

	"github.com/siherrmann/gpuer/core/intconv"
)

// mapShared maps size bytes of f read-write as a view of a file mapping, so
// writes through the view are writes to the file. The mapping handle is closed
// at once: the view keeps the section alive until unmapShared.
func mapShared(f *os.File, size int64) ([]byte, error) {
	h, err := windows.CreateFileMapping(windows.Handle(f.Fd()), nil, windows.PAGE_READWRITE,
		intconv.To[uint32](size>>32), intconv.Wrap[uint32](size), nil)
	if err != nil {
		return nil, fmt.Errorf("CreateFileMapping: %w", err)
	}
	defer func() { _ = windows.CloseHandle(h) }()
	addr, err := windows.MapViewOfFile(h, windows.FILE_MAP_WRITE, 0, 0, intconv.To[uintptr](size))
	if err != nil {
		return nil, fmt.Errorf("MapViewOfFile: %w", err)
	}
	// addr is an OS-owned view address, not Go heap; reinterpret its bits as a
	// pointer without the vet-flagged direct conversion.
	return unsafe.Slice(*(**byte)(unsafe.Pointer(&addr)), int(size)), nil // #nosec G103 -- addr is the address of the mapping, which has size bytes
}

// unmapShared releases a view from mapShared.
func unmapShared(b []byte) error {
	return windows.UnmapViewOfFile(uintptr(unsafe.Pointer(&b[0]))) // #nosec G103 -- the system call takes the address of the value
}
