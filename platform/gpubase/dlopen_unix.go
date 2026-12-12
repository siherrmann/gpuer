//go:build !windows

package gpubase

import "github.com/ebitengine/purego"

// OpenLibrary dlopens a shared library by name or path with RTLD_NOW|RTLD_GLOBAL.
func OpenLibrary(name string) (uintptr, error) {
	return purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
}
