//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathAudio.go: the Metal implementations of backend.Audio.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) STFT(ctx backend.DriverContext, in, out backend.DevicePtr, batch, signalLen, fftSize, hopSize, windowSize int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_STFT)

	numFrames := (signalLen-windowSize)/hopSize + 1
	fftBins := fftSize/2 + 1
	if numFrames <= 0 || fftBins <= 0 || batch <= 0 {
		return nil
	}

	grid := [3]uint32{uint32(numFrames), uint32(fftBins), uint32(batch)}
	threadgroup := [3]uint32{1, 1, 1}

	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(signalLen), int32(fftSize), int32(hopSize), int32(windowSize), int32(batch)}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}

var _ backend.CustomWindowSTFT = (*MathEngine)(nil)

// STFTWithWindow is STFT with a caller-supplied window (trained ASR preprocessors ship their own) instead of the
// kernel's periodic Hann.
func (e *MathEngine) STFTWithWindow(ctx backend.DriverContext, in, window, out backend.DevicePtr, batch, signalLen, fftSize, hopSize, windowSize int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_STFT_CUSTOM_WINDOW)
	if ps == 0 {
		return fmt.Errorf("%s missing", backend.KERNEL_STFT_CUSTOM_WINDOW)
	}
	numFrames := (signalLen-windowSize)/hopSize + 1
	fftBins := fftSize/2 + 1
	if numFrames <= 0 || fftBins <= 0 || batch <= 0 {
		return nil
	}
	grid := [3]uint32{uint32(fftBins), uint32(numFrames), uint32(batch)}
	threadgroup := [3]uint32{16, 1, 1}
	buffers := []backend.DevicePtr{in, window, out}
	args := []any{int32(batch), int32(signalLen), int32(fftSize), int32(hopSize), int32(windowSize)}
	return e.loader.DispatchCompute(ps, grid, threadgroup, buffers, args, e.getQueue(ctx))
}
