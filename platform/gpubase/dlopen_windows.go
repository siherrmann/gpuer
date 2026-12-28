//go:build windows

package gpubase

import (
	"strings"
	"syscall"
	"unsafe"
)

// loadWithAlteredSearchPath (Win32 LOAD_WITH_ALTERED_SEARCH_PATH) makes
// LoadLibraryExW resolve a DLL's OWN dependencies against the directory
// the DLL itself was loaded from, not just the calling process's usual
// search locations (its own directory, System32, PATH).

var (
	kernel32      = syscall.NewLazyDLL("kernel32.dll")
	procLoadLibEx = kernel32.NewProc("LoadLibraryExW")
)

// OpenLibrary loads a DLL by name or path, using LOAD_WITH_ALTERED_SEARCH_PATH
// when given a path so the DLL's own dependencies resolve relative to it.
func OpenLibrary(name string) (uintptr, error) {
	const loadWithAlteredSearchPath = 0x00000008
	if !strings.ContainsAny(name, `\/`) {
		handle, err := syscall.LoadLibrary(name)
		return uintptr(handle), err
	}

	p, err := syscall.UTF16PtrFromString(name)
	if err != nil {
		return 0, err
	}
	r1, _, errno := procLoadLibEx.Call(uintptr(unsafe.Pointer(p)), 0, loadWithAlteredSearchPath) // #nosec G103 -- the system call takes the address of the value
	if r1 == 0 {
		return 0, errno
	}
	return r1, nil
}
