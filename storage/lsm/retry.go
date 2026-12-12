package lsm

import (
	"errors"
	"io/fs"
	"time"
)

// ErrTransient marks an error (from an FS implementation or an injected fault) that is worth retrying.
var ErrTransient = errors.New("lsm: transient file-system error")

// RetryPolicy bounds the retries of operations that fail transiently. On Windows a rename over a file that another handle
// holds open fails with "Access is denied" (observed for scope.json.tmp); the handle is normally released within
// milliseconds, so a short exponential backoff makes the swap reliable.
type RetryPolicy struct {
	Attempts int           // total attempts (default 12)
	Initial  time.Duration // first wait (default 1 ms)
	Max      time.Duration // cap of one wait (default 100 ms)
}

func (p RetryPolicy) fill() RetryPolicy {
	if p.Attempts <= 0 {
		p.Attempts = 12
	}
	if p.Initial <= 0 {
		p.Initial = time.Millisecond
	}
	if p.Max <= 0 {
		p.Max = 100 * time.Millisecond
	}
	return p
}

// isTransient reports whether err is worth retrying: ErrTransient, a permission error (Windows maps ACCESS_DENIED to it) or
// a platform specific sharing/lock violation.
func isTransient(err error) bool {
	return errors.Is(err, ErrTransient) || errors.Is(err, fs.ErrPermission) || transientOS(err)
}

// retry runs op until it succeeds, fails non-transiently or the attempts are used up (the last error is returned).
func retry(p RetryPolicy, sleep func(time.Duration), op func() error) error {
	p = p.fill()
	wait := p.Initial
	var err error
	for i := 0; i < p.Attempts; i++ {
		if err = op(); err == nil || !isTransient(err) {
			return err
		}
		if i == p.Attempts-1 {
			break
		}
		sleep(wait)
		if wait *= 2; wait > p.Max {
			wait = p.Max
		}
	}
	return err
}

// RenameRetry renames oldp to newp, retrying transient failures with backoff. Exported so other packages that swap files
// next to a manifest (WAL segments, FORMAT) use the same policy.
func RenameRetry(fsys FS, oldp, newp string, p RetryPolicy) error {
	return retry(p, time.Sleep, func() error { return fsys.Rename(oldp, newp) })
}
