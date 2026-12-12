//go:build metal || darwin

package math

import "github.com/siherrmann/gpuer/backend"

// mathActivation.go: the Metal implementations of backend.Activation.
//
// Split out of math.go in round 3, which had grown to 2322 lines and 107
// top-level declarations. The split mirrors backend/math*.go one for one, so
// each interface has exactly one implementation file here.

func (e *MathEngine) SoftCap(ctx backend.DriverContext, in, out backend.DevicePtr, capVal float32, n int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_SOFTCAP)
	buffers := []backend.DevicePtr{in, out}
	args := []any{capVal, int32(n)}
	return e.dispatch1D(ctx, ps, (n+3)/4, buffers, args)
}

func (e *MathEngine) SwiGLU(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_SWIGLU)
	buffers := []backend.DevicePtr{gate, up, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}

func (e *MathEngine) GeGLU(ctx backend.DriverContext, gate, up, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_GEGLU)
	buffers := []backend.DevicePtr{gate, up, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, numElements, buffers, args)
}

func (e *MathEngine) GELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_GELU)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}

func (e *MathEngine) GELUTanh(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_GELU_TANH)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}

func (e *MathEngine) QuickGELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_QUICK_GELU)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}

func (e *MathEngine) ReLU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_RELU)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}

func (e *MathEngine) SiLU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_SILU)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}

func (e *MathEngine) Sigmoid(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_SIGMOID)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements)}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}

// ELU applies the exponential linear unit (with slope alpha for x < 0) elementwise to in, writing numElements results to out.
func (e *MathEngine) ELU(ctx backend.DriverContext, in, out backend.DevicePtr, numElements int, alpha float32) error {
	if err := e.initLoader(); err != nil {
		return err
	}
	ps := e.getKernelPS(backend.KERNEL_ELU)
	buffers := []backend.DevicePtr{in, out}
	args := []any{int32(numElements), alpha}
	return e.dispatch1D(ctx, ps, (numElements+3)/4, buffers, args)
}
