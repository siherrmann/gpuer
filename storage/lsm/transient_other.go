//go:build !windows

package lsm

import (
	"errors"
	"syscall"
)

func transientOS(err error) bool {
	return errors.Is(err, syscall.EBUSY) || errors.Is(err, syscall.EAGAIN)
}
