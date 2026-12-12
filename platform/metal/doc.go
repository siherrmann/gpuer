// Package metal is the Apple Silicon backend: a driver over Metal through
// Objective-C runtime calls, with indirect command buffers behind the planned
// command buffer. The kernels live in the math subpackage.
//
// Its implementation is built only on darwin (and under the metal build tag);
// elsewhere the package is this file alone, and the facade's own stub reports
// that the platform is unsupported.
package metal
