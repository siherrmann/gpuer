package draftindex

import (
	"syscall"
	"time"
	"unsafe"
)

// Go's monotonic clock on Windows ticks with the system timer (0.5 to 15 ms),
// far too coarse for microsecond lookups; QueryPerformanceCounter is not.

var (
	k32     = syscall.NewLazyDLL("kernel32.dll")
	qpcProc = k32.NewProc("QueryPerformanceCounter")
	qpfProc = k32.NewProc("QueryPerformanceFrequency")
	qpcFreq = func() int64 {
		var f int64
		_, _, _ = qpfProc.Call(uintptr(unsafe.Pointer(&f))) // #nosec G103 -- the system call takes the address of the value
		return f
	}()
)

// Now returns a high resolution timestamp for Since.
func now() int64 {
	var c int64
	_, _, _ = qpcProc.Call(uintptr(unsafe.Pointer(&c))) // #nosec G103 -- the system call takes the address of the value
	return c
}

func since(t0 int64) time.Duration {
	return time.Duration((now() - t0) * int64(time.Second) / qpcFreq)
}
