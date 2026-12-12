//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// mathTables.go: the table ops of backend.tableOps on Metal; kernels in shaders/tables.metal. UNTESTED ON HARDWARE.

func (e *MathEngine) tableDispatch(ctx backend.DriverContext, name backend.KernelName, threads int, buffers []backend.DevicePtr, args []any) error {
	if threads <= 0 {
		return nil
	}
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(string(name))
	if ps == 0 {
		return fmt.Errorf("%s not found in the Metal library", name)
	}
	return e.dispatch1D(ctx, ps, threads, buffers, args)
}

func (e *MathEngine) FirstInSet(ctx backend.DriverContext, topI, set, out backend.DevicePtr, rows, k, width int) error {
	return e.tableDispatch(ctx, backend.KERNEL_FIRST_IN_SET, rows, []backend.DevicePtr{topI, set, out}, []any{int32(k), int32(width), int32(rows)})
}

func (e *MathEngine) SinCosTable(ctx backend.DriverContext, out, pos, freqs backend.DevicePtr, rows, half int, layout backend.SinCosLayout, base, denom float32) error {
	return e.tableDispatch(ctx, backend.KERNEL_SINCOS_TABLE, rows*half, []backend.DevicePtr{out, pos, freqs},
		[]any{int32(rows), int32(half), int32(layout), base, denom})
}

func (e *MathEngine) HannWindow(ctx backend.DriverContext, out backend.DevicePtr, n int, denom float32) error {
	return e.tableDispatch(ctx, backend.KERNEL_HANN_WINDOW, n, []backend.DevicePtr{out}, []any{int32(n), denom})
}

func (e *MathEngine) DftBasis(ctx backend.DriverContext, win, cosB, sinB backend.DevicePtr, bins, frameLen, fft int) error {
	return e.tableDispatch(ctx, backend.KERNEL_DFT_BASIS, bins*frameLen, []backend.DevicePtr{win, cosB, sinB}, []any{int32(bins), int32(frameLen), int32(fft)})
}

func (e *MathEngine) MelFilterBank(ctx backend.DriverContext, out backend.DevicePtr, bins, mels int, fmin, fmax float32, sampleRate int) error {
	if bins <= 1 {
		return nil
	}
	return e.tableDispatch(ctx, backend.KERNEL_MEL_FILTER_BANK, bins*mels, []backend.DevicePtr{out}, []any{int32(bins), int32(mels), fmin, fmax, int32(sampleRate)})
}
