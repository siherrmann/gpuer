// Package field trains a neural radiance field on the GPU: a multiresolution hash encoding feeds a small density
// network, whose geometry features and the spherical-harmonics encoding of the view direction feed a color network;
// rays are marched through an occupancy grid and composited front to back. Every step runs on the device through the
// training_field kernels and the bf16 training GEMM of backend, so a step never moves activations to the host.
//
// The package depends only on two narrow interfaces, Device and Dispatcher, which backend.GPUDriver and
// backend.MathEngine satisfy.
package field
