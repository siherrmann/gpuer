// Package backend is the contract every GPU backend implements: the driver
// (device memory, streams, modules, command buffers), the math engine (one
// method per kernel), the memory manager over the three storage tiers, and
// the registry of kernel names every platform has to define.
//
// It holds no platform code and no device code. A kernel name is a constant
// here with a note on what the kernel does (kernelNames*.go); platform/cpu,
// platform/metal, platform/cuda and platform/rocm each define all of them,
// which platform/doc_test.go checks.
package backend
