package gpubase

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/intconv"
)

func (e *MathEngineBase) LSTMStep(ctx backend.DriverContext, gx, hhT, hIn, cIn, hOut, cOut backend.DevicePtr, hiddenDim int) error {
	if hiddenDim <= 0 || hiddenDim%4 != 0 {
		return fmt.Errorf("LSTMStep: hidden dim %d must be a positive multiple of 4", hiddenDim)
	}
	fn := e.getKernel(backend.KERNEL_LSTM_STEP)
	if fn == nil {
		return fmt.Errorf("lstm_step_kernel not loaded (rebuild the platform kernel library)")
	}
	return e.Driver.LaunchKernel(fn, (hiddenDim+31)/32, 1, 1, 128, 1, 1, (hiddenDim+128)*4, ctx.Stream,
		gx, hhT, hIn, cIn, hOut, cOut, intconv.To[int32](hiddenDim))
}
