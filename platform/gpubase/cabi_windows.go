//go:build windows

package gpubase

import "syscall"

// Symbol resolves an exported function of a library opened with OpenLibrary.
func Symbol(lib uintptr, name string) (uintptr, error) {
	return syscall.GetProcAddress(syscall.Handle(lib), name)
}

// CallC calls a C function with up to 20 integer/pointer arguments and returns its integer result. purego cannot register the
// 19-argument GemmEx signature on Windows, so this goes through syscall.SyscallN.
func CallC(fn uintptr, args ...uintptr) uintptr {
	r, _, _ := syscall.SyscallN(fn, args...)
	return r
}
