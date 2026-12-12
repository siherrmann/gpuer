// Package platform holds no code: the GPU backends live in its subpackages
// (cpu, metal, cuda, rocm, and gpubase for what the accelerator backends
// share). What lives here are the checks across them — that every kernel name
// of backend is defined by every platform, and that an optional capability is
// gated by a driver Caps method and has a base kernel that covers the same
// work everywhere else.
package platform
