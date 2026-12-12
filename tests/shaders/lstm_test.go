package shaders

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestLSTMStep(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name   string
		hidden int
		steps  int
	}{
		{"SingleBlock", 4, 1},
		{"RaggedSecondBlock", 36, 1},
		{"TwoBlocks", 64, 1},
		{"WideHidden", 128, 1},
		{"StateCarriesAcrossSteps", 32, 5},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			hd := tc.hidden
			hhT := harness.GenerateRandomFloats(201, hd*4*hd, -0.5, 0.5)
			dHH := h.AllocAndUploadFloats(t, hhT)
			zero := make([]float32, hd)
			dH := [2]backend.DevicePtr{h.AllocAndUploadFloats(t, zero), h.AllocDevice(t, int64(hd*4))}
			dC := [2]backend.DevicePtr{h.AllocAndUploadFloats(t, zero), h.AllocDevice(t, int64(hd*4))}
			defer func() {
				for i := range dH {
					_ = h.Driver.Free(dH[i])
					_ = h.Driver.Free(dC[i])
				}
				_ = h.Driver.Free(dHH)
			}()

			hRef, cRef := make([]float64, hd), make([]float64, hd)
			cur := 0
			for step := 0; step < tc.steps; step++ {
				gx := harness.GenerateRandomFloats(int64(210+step), 4*hd, -2, 2)
				dGx := h.AllocAndUploadFloats(t, gx)

				require.NoError(t, h.MathEng.LSTMStep(h.Ctx, dGx, dHH, dH[cur], dC[cur], dH[1-cur], dC[1-cur], hd))
				h.Synchronize(t)
				_ = h.Driver.Free(dGx)
				cur = 1 - cur

				hRef, cRef = lstmStepOracle(gx, hhT, hRef, cRef)
				gotH, gotC := h.DownloadFloats(t, dH[cur], hd), h.DownloadFloats(t, dC[cur], hd)
				for u := 0; u < hd; u++ {
					assert.InDelta(t, hRef[u], gotH[u], 1e-5, fmt.Sprintf("step %d h[%d]", step, u))
					assert.InDelta(t, cRef[u], gotC[u], 1e-5, fmt.Sprintf("step %d c[%d]", step, u))
				}
			}
		})
	}
}

// lstmStepOracle is one PyTorch-order (i, f, g, o) LSTM step in float64 with the transposed recurrent weight hhT [H, 4H].
func lstmStepOracle(gx, hhT []float32, h, c []float64) (hNew, cNew []float64) {
	hd := len(h)
	hNew, cNew = make([]float64, hd), make([]float64, hd)
	pre := make([]float64, 4*hd)
	for r := range pre {
		pre[r] = float64(gx[r])
		for k := 0; k < hd; k++ {
			pre[r] += h[k] * float64(hhT[k*4*hd+r])
		}
	}
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	for u := 0; u < hd; u++ {
		cNew[u] = sig(pre[hd+u])*c[u] + sig(pre[u])*math.Tanh(pre[2*hd+u])
		hNew[u] = sig(pre[3*hd+u]) * math.Tanh(cNew[u])
	}
	return hNew, cNew
}

// TestBiLSTMPacked checks the whole-sequence kernel against LSTMStep advanced
// token by token: the forward direction of the packed kernel has to reach the
// same hidden states as the single-step kernel it shares its gate order with.
func TestBiLSTMPacked(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	const hd, length = 32, 6

	t.Run("forward direction matches LSTMStep token by token", func(t *testing.T) {
		gx := harness.GenerateRandomFloats(5, length*4*hd, -1, 1)
		hhT := harness.GenerateRandomFloats(6, hd*4*hd, -0.3, 0.3)
		dGx := h.AllocAndUploadFloats(t, gx)
		dHH := h.AllocAndUploadFloats(t, hhT)
		dSeq := h.AllocAndUploadFloats(t, make([]float32, length*hd))
		dStart := h.AllocAndUploadBytes(t, int32Bytes([]int32{0}))
		dLen := h.AllocAndUploadBytes(t, int32Bytes([]int32{length}))
		zero := make([]float32, hd)
		dH := [2]backend.DevicePtr{h.AllocAndUploadFloats(t, zero), h.AllocAndUploadFloats(t, zero)}
		dC := [2]backend.DevicePtr{h.AllocAndUploadFloats(t, zero), h.AllocAndUploadFloats(t, zero)}
		defer func() {
			for _, p := range []backend.DevicePtr{dGx, dHH, dSeq, dStart, dLen, dH[0], dH[1], dC[0], dC[1]} {
				_ = h.Driver.Free(p)
			}
		}()

		require.NoError(t, h.MathEng.BiLSTMPacked(h.Ctx, dGx, dHH, dSeq, dStart, dLen, 1, length, hd, 1))
		h.Synchronize(t)
		want := h.DownloadFloats(t, dSeq, length*hd)

		cur := 0
		for step := 0; step < length; step++ {
			row := dGx.Offset(int64(step*4*hd)*4, int64(4*hd)*4)
			require.NoError(t, h.MathEng.LSTMStep(h.Ctx, row, dHH, dH[cur], dC[cur], dH[1-cur], dC[1-cur], hd))
			h.Synchronize(t)
			cur = 1 - cur
			got := h.DownloadFloats(t, dH[cur], hd)
			for u := range got {
				assert.InDeltaf(t, want[step*hd+u], got[u], 1e-6, "step %d unit %d", step, u)
			}
		}
	})
}
