package math

import (
	"fmt"
	stdmath "math"

	"github.com/siherrmann/gpuer/backend"
)

// LSTMStep (backend lstmOps): the single-step form of BiLSTMPacked, same loops and same order of the recurrent product.
func (e *MathEngine) LSTMStep(ctx backend.DriverContext, gx, hhT, hIn, cIn, hOut, cOut backend.DevicePtr, H int) error {
	if H <= 0 || H%4 != 0 {
		return fmt.Errorf("LSTMStep: hidden dim %d must be a positive multiple of 4", H)
	}
	H4 := 4 * H
	g, whh := toFloat32Slice(gx), toFloat32Slice(hhT)
	hs, cs, ho, co := toFloat32Slice(hIn), toFloat32Slice(cIn), toFloat32Slice(hOut), toFloat32Slice(cOut)
	sigm := func(x float32) float32 { return float32(1 / (1 + stdmath.Exp(-float64(x)))) }
	pre := make([]float32, H4)
	copy(pre, g[:H4])
	for kk := 0; kk < H; kk++ {
		hv := hs[kk]
		if hv == 0 {
			continue
		}
		row := whh[kk*H4 : (kk+1)*H4]
		for r := range pre {
			pre[r] += row[r] * hv
		}
	}
	for u := 0; u < H; u++ {
		ig, fg := sigm(pre[u]), sigm(pre[H+u])
		gg := float32(stdmath.Tanh(float64(pre[2*H+u])))
		og := sigm(pre[3*H+u])
		cn := fg*cs[u] + ig*gg
		co[u] = cn
		ho[u] = og * float32(stdmath.Tanh(float64(cn)))
	}
	return nil
}
