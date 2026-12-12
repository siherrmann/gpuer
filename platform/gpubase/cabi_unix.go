//go:build !windows

package gpubase

import "github.com/ebitengine/purego"

// Symbol resolves an exported function of a library opened with OpenLibrary.
func Symbol(lib uintptr, name string) (uintptr, error) { return purego.Dlsym(lib, name) }

// CallC calls a C function with integer/pointer arguments and returns its integer result. UNTESTED on this platform family
// (developed on Windows).
func CallC(fn uintptr, args ...uintptr) uintptr {
	r, _, _ := purego.SyscallN(fn, args...)
	return r
}
