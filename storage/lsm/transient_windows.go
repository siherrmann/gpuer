//go:build windows

package lsm

import (
	"errors"
	"syscall"
)

// transientOS reports the Windows errors that a rename over a file another handle holds open produces: ACCESS_DENIED (5),
// SHARING_VIOLATION (32) and LOCK_VIOLATION (33). They clear as soon as the other handle (a reader, a virus scanner, the
// indexer) is closed.
func transientOS(err error) bool {
	var en syscall.Errno
	if errors.As(err, &en) {
		return en == 5 || en == 32 || en == 33
	}
	return false
}
