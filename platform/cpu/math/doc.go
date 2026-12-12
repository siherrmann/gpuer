// Package math is the CPU implementation of every backend kernel, in Go.
// Each kernel is registered under the name backend declares for it and reads
// its arguments in the same order as the device kernels, so a program compiled
// for a GPU runs here unchanged.
//
// The kernels are the reference the GPU kernels are checked against, which is
// why they stay readable: the vector inner loops have an AVX2 path and a
// portable one, and the two are compared against each other in the tests.
package math
