// Package gpuer is the facade of the library: it detects the GPU backend of
// the machine and wires its driver, math engine and memory manager together
// into one Gpuer value.
//
// Two layers sit behind it. The driver and the math engine are the
// cross-platform primitives — allocate device memory, move tensors, run a
// single kernel — with the same Go API on Metal, CUDA, ROCm and the portable
// CPU backend. On top of them the core/engine subpackages compile many of those
// kernels into one GPU-resident program (core/engine/program builds it,
// core/engine/compile lowers it, core/engine/graph runs it), so a whole transformer
// layer or a whole decode loop runs without a host round trip per op.
//
// Everything in this package is platform detection and lifecycle; the work
// itself lives in backend (the contract), platform/<vendor> (one
// implementation per path) and core/engine.
package gpuer
