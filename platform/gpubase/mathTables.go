package gpubase

import (
	"errors"

	"github.com/siherrmann/gpuer/backend"
)

func (e *MathEngineBase) tableKernel(name string) (backend.Function, error) {
	fn := e.getKernel(name)
	if fn == nil {
		return nil, errors.New(name + " not loaded (rebuild the platform kernel library)")
	}
	return fn, nil
}

// FirstInSet: one thread per row.
func (e *MathEngineBase) FirstInSet(ctx backend.DriverContext, topI, set, out backend.DevicePtr, rows, k, width int) error {
	if rows <= 0 {
		return nil
	}
	fn, err := e.tableKernel(backend.KERNEL_FIRST_IN_SET)
	if err != nil {
		return err
	}
	return e.dispatch1D(ctx, fn, rows, topI, set, out, int32(k), int32(width), int32(rows))
}

// SinCosTable: one thread per (row, frequency).
func (e *MathEngineBase) SinCosTable(ctx backend.DriverContext, out, pos, freqs backend.DevicePtr, rows, half int, layout backend.SinCosLayout, base, denom float32) error {
	if rows <= 0 || half <= 0 {
		return nil
	}
	fn, err := e.tableKernel(backend.KERNEL_SINCOS_TABLE)
	if err != nil {
		return err
	}
	return e.dispatch1D(ctx, fn, rows*half, out, pos, freqs, int32(rows), int32(half), int32(layout), base, denom)
}

func (e *MathEngineBase) HannWindow(ctx backend.DriverContext, out backend.DevicePtr, n int, denom float32) error {
	if n <= 0 {
		return nil
	}
	fn, err := e.tableKernel(backend.KERNEL_HANN_WINDOW)
	if err != nil {
		return err
	}
	return e.dispatch1D(ctx, fn, n, out, int32(n), denom)
}

func (e *MathEngineBase) DftBasis(ctx backend.DriverContext, win, cosB, sinB backend.DevicePtr, bins, frameLen, fft int) error {
	if bins <= 0 || frameLen <= 0 {
		return nil
	}
	fn, err := e.tableKernel(backend.KERNEL_DFT_BASIS)
	if err != nil {
		return err
	}
	return e.dispatch1D(ctx, fn, bins*frameLen, win, cosB, sinB, int32(bins), int32(frameLen), int32(fft))
}

func (e *MathEngineBase) MelFilterBank(ctx backend.DriverContext, out backend.DevicePtr, bins, mels int, fmin, fmax float32, sampleRate int) error {
	if bins <= 1 || mels <= 0 {
		return nil
	}
	fn, err := e.tableKernel(backend.KERNEL_MEL_FILTER_BANK)
	if err != nil {
		return err
	}
	return e.dispatch1D(ctx, fn, bins*mels, out, int32(bins), int32(mels), fmin, fmax, int32(sampleRate))
}
