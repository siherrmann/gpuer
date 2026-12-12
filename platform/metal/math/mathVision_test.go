//go:build metal || darwin

package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

// conv2DFloat64OracleAt is output element idx ([batch, outChan, outH, outW] order) of the 2D convolution, summed in
// float64 straight from the definition.
func conv2DFloat64OracleAt(in, weight, bias []float32, idx, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW int) float32 {
	outH := (inH-kH+2*pH)/sH + 1
	outW := (inW-kW+2*pW)/sW + 1
	ow, oh := idx%outW, idx/outW%outH
	oc, b := idx/(outW*outH)%outChan, idx/(outW*outH*outChan)
	var acc float64
	if bias != nil {
		acc = float64(bias[oc])
	}
	for ic := 0; ic < inChan; ic++ {
		for kh := 0; kh < kH; kh++ {
			ih := oh*sH - pH + kh
			if ih < 0 || ih >= inH {
				continue
			}
			for kw := 0; kw < kW; kw++ {
				iw := ow*sW - pW + kw
				if iw < 0 || iw >= inW {
					continue
				}
				acc += float64(in[((b*inChan+ic)*inH+ih)*inW+iw]) * float64(weight[((oc*inChan+ic)*kH+kh)*kW+kw])
			}
		}
	}
	return float32(acc)
}

func depthwiseConv2DFloat64Oracle(in, weight, bias []float32, channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW int) []float32 {
	out := make([]float32, channels*outH*outW)
	for c := 0; c < channels; c++ {
		var bv float64
		if bias != nil {
			bv = float64(bias[c])
		}
		for oh := 0; oh < outH; oh++ {
			for ow := 0; ow < outW; ow++ {
				acc := bv
				for kh := 0; kh < kH; kh++ {
					ih := oh*sH - padTop + kh
					if ih < 0 || ih >= inH {
						continue
					}
					for kw := 0; kw < kW; kw++ {
						iw := ow*sW - padLeft + kw
						if iw < 0 || iw >= inW {
							continue
						}
						inIdx := (c*inH+ih)*inW + iw
						wIdx := (c*kH+kh)*kW + kw
						acc += float64(in[inIdx]) * float64(weight[wIdx])
					}
				}
				out[(c*outH+oh)*outW+ow] = float32(acc)
			}
		}
	}
	return out
}

func gemma4VisionRopeFloat64Oracle(q, k []float32, xPos, yPos []int32, seqLen, numHeads, headDim int, theta float64) (qOut, kOut []float32) {
	half := headDim / 2
	quarter := half / 2
	qOut = append([]float32(nil), q...)
	var kOutSlice []float32
	if k != nil {
		kOutSlice = append([]float32(nil), k...)
	}

	rotateHalfInPlace := func(buf []float32, base, offset int, pos float64) {
		for m := 0; m < quarter; m++ {
			invFreq := 1.0 / math.Pow(theta, float64(2*m)/float64(half))
			angle := pos * invFreq
			c, s := math.Cos(angle), math.Sin(angle)
			i1, i2 := base+offset+m, base+offset+quarter+m
			v1, v2 := float64(buf[i1]), float64(buf[i2])
			buf[i1] = float32(v1*c - v2*s)
			buf[i2] = float32(v2*c + v1*s)
		}
	}

	for tok := 0; tok < seqLen; tok++ {
		xp, yp := float64(xPos[tok]), float64(yPos[tok])
		for h := 0; h < numHeads; h++ {
			base := (tok*numHeads + h) * headDim
			rotateHalfInPlace(qOut, base, 0, xp)
			rotateHalfInPlace(qOut, base, half, yp)
			if kOutSlice != nil {
				rotateHalfInPlace(kOutSlice, base, 0, xp)
				rotateHalfInPlace(kOutSlice, base, half, yp)
			}
		}
	}
	return qOut, kOutSlice
}

func TestMathEngine_RoPE2D3D(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn := devZeros(t, d, 4)
		assert.NotPanics(t, func() { _ = eng.RoPE2D3D(ctx, dIn, nil, 1, 1, 1, 4, 2, 10000.0) })

	})
}

func TestMathEngine_VisionRoPE2D(t *testing.T) {
	t.Run("PositionZeroIsIdentity", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const seqLen, numHeads, headDim = 3, 2, 8
		q := ramp(seqLen*numHeads*headDim, 0.1)
		k := ramp(seqLen*numHeads*headDim, 0.2)
		pos := make([]int32, seqLen)
		dQ, dK := devF32(t, d, q), devF32(t, d, k)
		dH, dW := devBytes(t, d, testInt32ToBytes(pos)), devBytes(t, d, testInt32ToBytes(pos))
		require.NoError(t, eng.VisionRoPE2D(ctx, dQ, dK, dH, dW, seqLen, numHeads, headDim, 10000.0))
		assertClose(t, q, readF32(t, d, dQ, len(q)), 1e-5)
		assertClose(t, k, readF32(t, d, dK, len(k)), 1e-5)

	})
}

func TestMathEngine_Gemma4VisionRoPE(t *testing.T) {
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		const seqLen, numHeads, headDim = 7, 3, 64
		const theta = 100.0

		hQ := make([]float32, seqLen*numHeads*headDim)
		hK := make([]float32, seqLen*numHeads*headDim)
		for i := range hQ {
			hQ[i] = float32((i%29)-14) * 0.031
			hK[i] = float32((i%23)-11) * 0.043
		}
		hX := make([]int32, seqLen)
		hY := make([]int32, seqLen)
		for i := range hX {
			hX[i] = int32(i % 5)
			hY[i] = int32(i / 2)
		}

		dQ, _ := d.Alloc(int64(len(hQ) * 4))
		dK, _ := d.Alloc(int64(len(hK) * 4))
		dX, _ := d.Alloc(int64(len(hX) * 4))
		dY, _ := d.Alloc(int64(len(hY) * 4))
		defer d.Free(dQ)
		defer d.Free(dK)
		defer d.Free(dX)
		defer d.Free(dY)

		_ = d.MemcpyH2D(dQ, testFloat32ToBytes(hQ))
		_ = d.MemcpyH2D(dK, testFloat32ToBytes(hK))
		_ = d.MemcpyH2D(dX, testInt32ToBytes(hX))
		_ = d.MemcpyH2D(dY, testInt32ToBytes(hY))

		if err := mathEng.Gemma4VisionRoPE(ctx, dQ, dK, dX, dY, seqLen, numHeads, headDim, theta); err != nil {
			require.Failf(t, "failed", "gemma4 vision rope: %v", err)
		}
		_ = d.SynchronizeDevice()

		qOracle, kOracle := gemma4VisionRopeFloat64Oracle(hQ, hK, hX, hY, seqLen, numHeads, headDim, theta)
		gotQ := make([]float32, len(hQ))
		gotK := make([]float32, len(hK))
		_ = d.MemcpyD2H(testFloat32ToBytes(gotQ), dQ)
		_ = d.MemcpyD2H(testFloat32ToBytes(gotK), dK)

		if err := testAssertDrift(qOracle, gotQ, 1e-4); err != nil {
			require.Failf(t, "failed", "Q diverges from float64 oracle: %v", err)
		}
		if err := testAssertDrift(kOracle, gotK, 1e-4); err != nil {
			require.Failf(t, "failed", "K diverges from float64 oracle: %v", err)
		}
		t.Logf("✅ gemma4 vision rope matches independent float64 oracle")

	})
}

func TestMathEngine_Conv2D(t *testing.T) {
	t.Run("Padding", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		require.NoError(t, testVerifyConv2DPadding(d, eng))

	})
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dW, dOut := devZeros(t, d, 9), devZeros(t, d, 4), devZeros(t, d, 4)
		assert.NotPanics(t, func() { _ = eng.Conv2D(ctx, dIn, dW, nil, dOut, 1, 1, 1, 3, 3, 2, 2, 1, 1, 0, 0) })

	})
	t.Run("SmokeBiasAndNilBias", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dBias, dOut := devZeros(t, d, 4), devZeros(t, d, 2), devZeros(t, d, 4)
		assert.NotPanics(t, func() {
			_ = eng.Conv2D(ctx, dIn, dIn, dBias, dOut, 1, 1, 1, 2, 2, 1, 1, 1, 1, 0, 0)
			_ = eng.Conv2D(ctx, dIn, dIn, nil, dOut, 1, 1, 1, 2, 2, 1, 1, 1, 1, 0, 0)
		})

	})
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		cases := []struct {
			name                             string
			batch, inChan, outChan, inH, inW int
			kH, kW, sH, sW, pH, pW           int
		}{
			{"3x3_s1p1_64to32_17x19", 1, 64, 32, 17, 19, 3, 3, 1, 1, 1, 1},
			{"1x1_s1p0_128to64_9x11", 1, 128, 64, 9, 11, 1, 1, 1, 1, 0, 0},
			{"3x3_s1p1_inChanNot4_11to6_8x8", 1, 11, 6, 8, 8, 3, 3, 1, 1, 1, 1},
			{"3x3_s1p1_outChanNotOCTile_64to13_6x6", 1, 64, 13, 6, 6, 3, 3, 1, 1, 1, 1},
			{"sdxl_3x3_s1p1_2560to1280_32x32", 1, 2560, 1280, 32, 32, 3, 3, 1, 1, 1, 1},
			{"sdxl_3x3_s1p1_320to320_64x64", 1, 320, 320, 64, 64, 3, 3, 1, 1, 1, 1},
			{"sdxl_3x3_s2p1_320to320_64to32", 1, 320, 320, 64, 64, 3, 3, 2, 2, 1, 1},
			{"3x3_s2p1_odd_37to45_23x29", 1, 37, 45, 23, 29, 3, 3, 2, 2, 1, 1},
			{"3x3_s1p1_odd_19to27_13x7", 1, 19, 27, 13, 7, 3, 3, 1, 1, 1, 1},
			{"batch2_slots_across_items_24to40_9x10", 2, 24, 40, 9, 10, 3, 3, 1, 1, 1, 1},
			{"batch3_tiny_outChan_5to3_6x5", 3, 5, 3, 6, 5, 3, 3, 1, 1, 1, 1},
			{"7x7_s2p3_stem_3to64_33x31", 1, 3, 64, 33, 31, 7, 7, 2, 2, 3, 3},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				outH := (c.inH-c.kH+2*c.pH)/c.sH + 1
				outW := (c.inW-c.kW+2*c.pW)/c.sW + 1
				inN := c.batch * c.inChan * c.inH * c.inW
				wN := c.outChan * c.inChan * c.kH * c.kW
				outN := c.batch * c.outChan * outH * outW

				hIn := make([]float32, inN)
				for i := range hIn {
					hIn[i] = float32((i%23)-11) * 0.037
				}
				// Past a fan-in of 576 the weights shrink by 1/sqrt(fan-in), which keeps every output O(1) whatever
				// the reduction length.
				ws := 0.051 * min(1, 24/math.Sqrt(float64(c.inChan*c.kH*c.kW)))
				hW := make([]float32, wN)
				for i := range hW {
					hW[i] = float32(float64((i%17)-8) * ws)
				}
				hBias := make([]float32, c.outChan)
				for i := range hBias {
					hBias[i] = float32(i%5) * 0.1
				}

				dIn, _ := d.Alloc(int64(inN * 4))
				dW, _ := d.Alloc(int64(wN * 4))
				dBias, _ := d.Alloc(int64(c.outChan * 4))
				dOutTiled, _ := d.Alloc(int64(outN * 4))
				defer d.Free(dIn)
				defer d.Free(dW)
				defer d.Free(dBias)
				defer d.Free(dOutTiled)

				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))
				_ = d.MemcpyH2D(dW, testFloat32ToBytes(hW))
				_ = d.MemcpyH2D(dBias, testFloat32ToBytes(hBias))

				if err := mathEng.Conv2D(ctx, dIn, dW, dBias, dOutTiled,
					c.batch, c.inChan, c.outChan, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW); err != nil {
					require.Failf(t, "failed", "conv2d: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOut := make([]float32, outN)
				_ = d.MemcpyD2H(testFloat32ToBytes(hOut), dOutTiled)
				// Every output of a small conv, an evenly spread sample of ~20000 of a large one (the oracle sums in
				// float64 on the CPU), always including the last element.
				step := max(1, outN/20000)
				var ref, got []float32
				for i := 0; i < outN; i += step {
					ref = append(ref, conv2DFloat64OracleAt(hIn, hW, hBias, i, c.inChan, c.outChan, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW))
					got = append(got, hOut[i])
				}
				ref = append(ref, conv2DFloat64OracleAt(hIn, hW, hBias, outN-1, c.inChan, c.outChan, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW))
				got = append(got, hOut[outN-1])
				if err := testAssertDrift(ref, got, 1e-4); err != nil {
					require.Failf(t, "failed", "conv2d diverges from float64 oracle: %v", err)
				}
			})
		}

	})
}

func TestMathEngine_DepthwiseConv2D(t *testing.T) {
	t.Run("MatchesFloat64Oracle", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		cases := []struct {
			name                                 string
			channels, inH, inW                   int
			kH, kW, sH, sW                       int
			padTop, padBottom, padLeft, padRight int
		}{
			{"1x3_s1x2_pad0x1_6ch_1x17", 6, 1, 17, 1, 3, 1, 2, 0, 0, 1, 1},
			{"1x9_s1_leftpad8_5ch_1x40", 5, 1, 48, 1, 9, 1, 1, 0, 0, 0, 0},
			{"3x3_s2p1_4ch_17x19", 4, 17, 19, 3, 3, 2, 2, 1, 1, 1, 1},
			{"causal_k3s2_asym_pad2-1_8ch_9x11", 8, 9, 11, 3, 3, 2, 2, 2, 1, 2, 1},
		}

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				outH := (c.inH+c.padTop+c.padBottom-c.kH)/c.sH + 1
				outW := (c.inW+c.padLeft+c.padRight-c.kW)/c.sW + 1
				inN := c.channels * c.inH * c.inW
				wN := c.channels * c.kH * c.kW
				outN := c.channels * outH * outW

				hIn := make([]float32, inN)
				for i := range hIn {
					hIn[i] = float32((i%23)-11) * 0.037
				}
				hW := make([]float32, wN)
				for i := range hW {
					hW[i] = float32((i%17)-8) * 0.051
				}
				hBias := make([]float32, c.channels)
				for i := range hBias {
					hBias[i] = float32(i%5) * 0.1
				}

				dIn, _ := d.Alloc(int64(inN * 4))
				dW, _ := d.Alloc(int64(wN * 4))
				dBias, _ := d.Alloc(int64(c.channels * 4))
				dOut, _ := d.Alloc(int64(outN * 4))
				defer d.Free(dIn)
				defer d.Free(dW)
				defer d.Free(dBias)
				defer d.Free(dOut)

				_ = d.MemcpyH2D(dIn, testFloat32ToBytes(hIn))
				_ = d.MemcpyH2D(dW, testFloat32ToBytes(hW))
				_ = d.MemcpyH2D(dBias, testFloat32ToBytes(hBias))

				if err := mathEng.DepthwiseConv2D(ctx, dIn, dW, dBias, dOut,
					c.channels, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.padTop, c.padLeft, outH, outW); err != nil {
					require.Failf(t, "failed", "depthwise conv2d: %v", err)
				}
				_ = d.SynchronizeDevice()

				hOracle := depthwiseConv2DFloat64Oracle(hIn, hW, hBias, c.channels, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.padTop, c.padLeft, outH, outW)
				hGot := make([]float32, outN)
				_ = d.MemcpyD2H(testFloat32ToBytes(hGot), dOut)

				if err := testAssertDrift(hOracle, hGot, 1e-4); err != nil {
					require.Failf(t, "failed", "depthwise conv2d diverges from float64 oracle: %v", err)
				}
				t.Logf("✅ %s: matches float64 oracle (outH=%d outW=%d)", c.name, outH, outW)
			})
		}

	})
}

func TestMathEngine_ConvTranspose2D(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		batch, inC, outC, inH, inW := 1, 4, 4, 8, 8
		kH, kW, sH, sW, pH, pW := 3, 3, 2, 2, 1, 1
		outH := (inH-1)*sH - 2*pH + kH
		outW := (inW-1)*sW - 2*pW + kW
		dIn := devZeros(t, d, batch*inC*inH*inW)
		dW := devZeros(t, d, outC*inC*kH*kW)
		dOut := devZeros(t, d, batch*outC*outH*outW)
		require.NoError(t, eng.ConvTranspose2D(ctx, dIn, dW, nil, dOut, batch, inC, outC, inH, inW, kH, kW, sH, sW, pH, pW))

	})
}

func TestMathEngine_Idefics3Merge(t *testing.T) {
	t.Run("Smoke", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dOut := devZeros(t, d, 256), devZeros(t, d, 256)
		assert.NotPanics(t, func() { _ = eng.Idefics3Merge(ctx, dIn, dOut, 4, 4, 2, 4) })

	})
}

func TestMathEngine_Conv1D(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn := devF32(t, d, []float32{1, 2, 3, 4, 5})
		dW := devF32(t, d, []float32{1, 2, 3})
		dOut := devZeros(t, d, 3)
		require.NoError(t, eng.Conv1D(ctx, dIn, dW, nil, dOut, 1, 1, 5, 3, 1, 1, 1, 3))
		assertClose(t, []float32{14, 20, 26}, readF32(t, d, dOut, 3), 1e-4)

	})
	t.Run("Errors", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dW, dOut := devZeros(t, d, 8), devZeros(t, d, 8), devZeros(t, d, 8)
		t.Run("groups must divide the channel counts", func(t *testing.T) {
			err := eng.Conv1D(ctx, dIn, dW, nil, dOut, 3, 3, 4, 1, 1, 1, 2, 4)
			assert.ErrorContains(t, err, "groups")
		})
		t.Run("input shorter than one window", func(t *testing.T) {
			err := eng.Conv1D(ctx, dIn, dW, nil, dOut, 1, 1, 2, 3, 1, 1, 1, 0)
			assert.ErrorContains(t, err, "outT")
		})

	})
}

func TestMathEngine_ConvTranspose1D(t *testing.T) {
	t.Run("MatchesCPU", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn := devF32(t, d, []float32{1, 2, 3})
		dW := devF32(t, d, []float32{1, 10})
		dOut := devZeros(t, d, 6)
		require.NoError(t, eng.ConvTranspose1D(ctx, dIn, dW, nil, dOut, 1, 1, 3, 2, 2, 1, 6))
		assertClose(t, []float32{1, 10, 2, 20, 3, 30}, readF32(t, d, dOut, 6), 1e-4)

	})
	t.Run("Errors", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dIn, dW, dOut := devZeros(t, d, 8), devZeros(t, d, 8), devZeros(t, d, 8)
		t.Run("groups must divide the channel counts", func(t *testing.T) {
			err := eng.ConvTranspose1D(ctx, dIn, dW, nil, dOut, 3, 3, 4, 1, 1, 2, 4)
			assert.ErrorContains(t, err, "groups")
		})
		t.Run("output length must match the transposed-conv formula", func(t *testing.T) {
			err := eng.ConvTranspose1D(ctx, dIn, dW, nil, dOut, 1, 1, 3, 2, 2, 1, 7)
			assert.ErrorContains(t, err, "outT")
		})

	})
}

func TestMathEngine_RoPEInterleaved(t *testing.T) {
	t.Run("Properties", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const numHeads, numKVHeads, headDim = 2, 1, 8
		q := ramp(numHeads*headDim, 0.3)
		k := ramp(numKVHeads*headDim, 0.4)
		norm := func(x []float32) float64 {
			var s float64
			for _, v := range x {
				s += float64(v) * float64(v)
			}
			return math.Sqrt(s)
		}
		t.Run("position zero is the identity", func(t *testing.T) {
			dQ, dK := devF32(t, d, q), devF32(t, d, k)
			require.NoError(t, eng.RoPEInterleaved(ctx, dQ, dK, numHeads, numKVHeads, headDim, 0, 10000.0))
			assertClose(t, q, readF32(t, d, dQ, len(q)), 1e-5)
			assertClose(t, k, readF32(t, d, dK, len(k)), 1e-5)
		})
		t.Run("rotation preserves the vector norm", func(t *testing.T) {
			dQ, dK := devF32(t, d, q), devF32(t, d, k)
			require.NoError(t, eng.RoPEInterleaved(ctx, dQ, dK, numHeads, numKVHeads, headDim, 5, 10000.0))
			gotQ := readF32(t, d, dQ, len(q))
			assert.InDelta(t, norm(q), norm(gotQ), 1e-4)
			assert.NotEqual(t, q, gotQ, "a non-zero position must rotate the vector")
		})
		t.Run("odd head dim is rejected", func(t *testing.T) {
			dQ, dK := devF32(t, d, q), devF32(t, d, k)
			assert.ErrorContains(t, eng.RoPEInterleaved(ctx, dQ, dK, numHeads, numKVHeads, 7, 1, 10000.0), "odd")
		})

	})
}

func TestMathEngine_RoPEInterleavedBatched(t *testing.T) {
	t.Run("Properties", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const numRows, numHeads, numKVHeads, headDim = 3, 2, 1, 8
		q := ramp(numRows*numHeads*headDim, 0.3)
		k := ramp(numRows*numKVHeads*headDim, 0.4)
		t.Run("first row at position zero is the identity, later rows rotate", func(t *testing.T) {
			dQ, dK := devF32(t, d, q), devF32(t, d, k)
			require.NoError(t, eng.RoPEInterleavedBatched(ctx, dQ, dK, numRows, numHeads, numKVHeads, headDim, 0, 10000.0))
			got := readF32(t, d, dQ, len(q))
			rowLen := numHeads * headDim
			assertClose(t, q[:rowLen], got[:rowLen], 1e-5)
			assert.NotEqual(t, q[rowLen:], got[rowLen:])
		})
		t.Run("odd head dim is rejected", func(t *testing.T) {
			dQ, dK := devF32(t, d, q), devF32(t, d, k)
			assert.ErrorContains(t, eng.RoPEInterleavedBatched(ctx, dQ, dK, numRows, numHeads, numKVHeads, 7, 0, 10000.0), "odd")
		})
		t.Run("no rows is a no-op", func(t *testing.T) {
			dQ, dK := devF32(t, d, q), devF32(t, d, k)
			assert.NoError(t, eng.RoPEInterleavedBatched(ctx, dQ, dK, 0, numHeads, numKVHeads, headDim, 0, 10000.0))
		})

	})
}
