//go:build metal || darwin

package math

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
)

// LSTMStep (backend lstmOps) on Metal: shaders/lstm.metal. Its scratch is sized per launch, for hiddenDim.
func (e *MathEngine) LSTMStep(ctx backend.DriverContext, gx, hhT, hIn, cIn, hOut, cOut backend.DevicePtr, hiddenDim int) error {
	if hiddenDim <= 0 || hiddenDim%4 != 0 {
		return fmt.Errorf("LSTMStep: hidden dim %d must be a positive multiple of 4", hiddenDim)
	}
	return e.stateDispatch(ctx, backend.KERNEL_LSTM_STEP, [3]uint32{uint32((hiddenDim + 31) / 32), 1, 1}, [3]uint32{128, 1, 1},
		[]backend.DevicePtr{gx, hhT, hIn, cIn, hOut, cOut}, []any{int32(hiddenDim)}, (hiddenDim+128)*4)
}
