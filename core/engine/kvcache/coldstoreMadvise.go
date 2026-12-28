//go:build darwin || linux

package kvcache

import (
	"syscall"
	"unsafe"

	"github.com/siherrmann/gpuer/core/intconv"
)

// madviseWillNeed asks the kernel to read a mapped range in, so the first
// access of a cold layer does not fault page by page. The start is rounded
// down to its page: Linux rejects an unaligned address with EINVAL, and a
// prefetch at an arbitrary offset of a mapping (KVFileBacking.Prefetch) would
// otherwise silently do nothing there. The rounded start lies in the same page
// as b[0], so it is still inside the mapping.
func madviseWillNeed(b []byte) error {
	if len(b) == 0 {
		return nil
	}
	addr := uintptr(unsafe.Pointer(&b[0])) // #nosec G103 -- the address of host memory for a call that takes one
	start := addr &^ (intconv.Wrap[uintptr](pageSize) - 1)
	_, _, errno := syscall.Syscall(syscall.SYS_MADVISE, start, addr-start+uintptr(len(b)), uintptr(syscall.MADV_WILLNEED))
	if errno != 0 {
		return errno
	}
	return nil
}
