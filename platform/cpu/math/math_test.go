package math

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewMathEngine(t *testing.T) {
	t.Run("smoke: driver round trip and engine ops", func(t *testing.T) {
		d := cpu.NewDriver()
		require.NoError(t, d.Init())

		assert.Equal(t, "cpu", d.Name())

		dA, err := d.Alloc(64)
		require.NoError(t, err)
		defer d.Free(dA)

		assert.Equal(t, int64(64), dA.Size())

		hIn := make([]byte, 64)
		for i := range hIn {
			hIn[i] = byte(i)
		}

		err = d.MemcpyH2D(dA, hIn)
		require.NoError(t, err)

		hOut := make([]byte, 64)
		err = d.MemcpyD2H(hOut, dA)
		require.NoError(t, err)

		assert.Equal(t, hIn, hOut, "memcpy round trip")

		dB, _ := d.Alloc(64)
		defer d.Free(dB)
		err = d.MemcpyD2D(dB, 0, dA, 0, 64)
		require.NoError(t, err)

		stream, err := d.CreateStream()
		require.NoError(t, err)
		defer d.DestroyStream(stream)

		_ = d.MemcpyH2DAsync(dA, hIn, stream)
		_ = d.MemcpyD2HAsync(hOut, dA, stream)
		_ = d.MemcpyD2DAsync(dB, 0, dA, 0, 64, stream)
		_ = d.SynchronizeDevice()
		_ = d.SynchronizeDevice()

		offsetPtr := dA.Offset(4, 4)
		assert.Equal(t, int64(4), offsetPtr.Size())

		_, err = d.Alloc(-10)
		assert.Error(t, err, "negative allocation size")

		me := NewMathEngine(d)
		defer me.Close()

		ctx := backend.DriverContext{Driver: d, Stream: stream}

		hRMSIn := []float32{1.0, 2.0, 3.0, 4.0}
		dRMSIn, _ := d.Alloc(16)
		defer d.Free(dRMSIn)
		_ = d.MemcpyH2D(dRMSIn, float32ToBytes(hRMSIn))

		dRMSW, _ := d.Alloc(16)
		defer d.Free(dRMSW)
		_ = d.MemcpyH2D(dRMSW, float32ToBytes([]float32{1.0, 1.0, 1.0, 1.0}))

		dRMSOut, _ := d.Alloc(16)
		defer d.Free(dRMSOut)

		err = me.RMSNorm(ctx, dRMSIn, dRMSW, dRMSOut, 1, 4, 1e-5)
		require.NoError(t, err)
		err = me.Softmax(ctx, dRMSIn, dRMSOut, 1, 4, 1.0)
		require.NoError(t, err)

		err = me.SwiGLU(ctx, dRMSIn, dRMSIn, dRMSOut, 4)
		require.NoError(t, err)

		err = me.ResidualAdd(ctx, dRMSOut, dRMSIn, 4)
		require.NoError(t, err)

		pool, _ := d.Alloc(2 * 32 * 2 * 2 * 4 * 4 * 4)
		defer d.Free(pool)
		me.SetKVCachePool(pool)

		hQIn := make([]byte, 34)
		hQIn[0], hQIn[1] = 0x00, 0x3C
		for i := 0; i < 32; i++ {
			hQIn[2+i] = byte(int8(i - 16))
		}
		dQIn, _ := d.Alloc(34)
		defer d.Free(dQIn)
		_ = d.MemcpyH2D(dQIn, hQIn)

		dBigOut, _ := d.Alloc(128)
		defer d.Free(dBigOut)

		err = me.Dequantize(ctx, dQIn, dBigOut, 32, backend.QUANT_Q_8_0)
		require.NoError(t, err)
		gotQ8Bytes := make([]byte, 128)
		require.NoError(t, d.MemcpyD2H(gotQ8Bytes, dBigOut))
		for i := 0; i < 32; i++ {
			got := *(*float32)(unsafe.Pointer(&gotQ8Bytes[i*4]))
			assert.Equalf(t, float32(i-16), got, "Q8_0 dequant element %d", i)
		}

		err = me.Dequantize(ctx, dQIn, dBigOut, 16, backend.QUANT_FP_8)
		require.NoError(t, err)

		hQA := []byte{127, 0, 0, 127}
		dQA, _ := d.Alloc(4)
		defer d.Free(dQA)
		_ = d.MemcpyH2D(dQA, hQA)

		hQB := []float32{1.0, 2.0, 3.0, 4.0}
		dQB, _ := d.Alloc(16)
		defer d.Free(dQB)
		_ = d.MemcpyH2D(dQB, float32ToBytes(hQB))

		t.Run("QuantizedMatMul (A float, B quantized -- the real production convention)", func(t *testing.T) {
			hA := make([]float32, 32)
			for i := range hA {
				hA[i] = 1.0
			}
			dA, _ := d.Alloc(128)
			defer d.Free(dA)
			require.NoError(t, d.MemcpyH2D(dA, float32ToBytes(hA)))

			dC, _ := d.Alloc(4)
			defer d.Free(dC)

			require.NoError(t, me.QuantizedMatMul(ctx, dA, dQIn, dC, 1, 1, 32, false, true, backend.QUANT_Q_8_0))

			gotBytes := make([]byte, 4)
			require.NoError(t, d.MemcpyD2H(gotBytes, dC))
			got := *(*float32)(unsafe.Pointer(&gotBytes[0]))
			assert.Equal(t, float32(-16), got)
		})

		err = me.GELU(ctx, dRMSIn, dRMSOut, 4)
		require.NoError(t, err)
		err = me.QuickGELU(ctx, dRMSIn, dRMSOut, 4)
		require.NoError(t, err)

		_ = me.LayerNorm(ctx, dRMSIn, nil, nil, dRMSOut, 1, 4, 1e-5)
		_ = me.RoPE2D3D(ctx, dRMSIn, nil, 1, 1, 1, 4, 2, 10000.0)

		dVisPos, _ := d.Alloc(4)
		defer d.Free(dVisPos)
		_ = me.VisionRoPE2D(ctx, dRMSIn, nil, dVisPos, dVisPos, 1, 1, 4, 10000.0)

		dConvIn, _ := d.Alloc(36)
		defer d.Free(dConvIn)
		dConvW, _ := d.Alloc(16)
		defer d.Free(dConvW)
		dConvOut, _ := d.Alloc(16)
		defer d.Free(dConvOut)
		_ = me.Conv2D(ctx, dConvIn, dConvW, nil, dConvOut, 1, 1, 1, 3, 3, 2, 2, 1, 1, 0, 0)
		_ = me.TransposePermute(ctx, dRMSIn, dRMSOut, []int{2, 2}, []int{1, 0})

		dSTFTOut, _ := d.Alloc(48)
		defer d.Free(dSTFTOut)
		_ = me.STFT(ctx, dConvIn, dSTFTOut, 1, 9, 4, 2, 4)

		dDequantKIn, _ := d.Alloc(16)
		defer d.Free(dDequantKIn)
		_ = me.Dequantize(ctx, dDequantKIn, dBigOut, 16, backend.QUANT_Q_4_K)

		dNewIn, _ := d.Alloc(16)
		defer d.Free(dNewIn)
		dNewOut, _ := d.Alloc(16)
		defer d.Free(dNewOut)
		dNewBias, _ := d.Alloc(8)
		defer d.Free(dNewBias)

		_ = me.ElementwiseMul(ctx, dNewIn, dNewIn, dNewOut, 4)
		_ = me.ElementwiseAdd(ctx, dNewIn, dNewIn, dNewOut, 4)
		_ = me.Scale(ctx, dNewIn, dNewOut, 4, 2.0)
		_ = me.BiasAdd(ctx, dNewIn, dNewBias, dNewOut, 2, 2)
		_ = me.ReLU(ctx, dNewIn, dNewOut, 4)
		_ = me.SiLU(ctx, dNewIn, dNewOut, 4)
		_ = me.Sigmoid(ctx, dNewIn, dNewOut, 4)

		_ = me.GroupNorm(ctx, dNewIn, nil, nil, dNewOut, 1, 2, 2, 1, 1, 1e-5)
		dConvTransOut, _ := d.Alloc(64)
		defer d.Free(dConvTransOut)
		_ = me.ConvTranspose2D(ctx, dConvIn, dConvW, nil, dConvTransOut, 1, 1, 1, 2, 2, 2, 2, 1, 1, 0, 0)
		_ = me.Concat(ctx, dNewIn, dNewIn, dNewOut, 1, 2, 2)
		_ = me.Slice(ctx, dNewIn, dNewOut, 1, 4, 0, 2)
		_ = me.CrossAttention(ctx, dNewIn, dNewIn, dNewIn, dNewOut, 1, 2, 2, 1, 2, 1.0)
		_ = me.Sqrt(ctx, dNewIn, dNewOut, 4)
		_ = me.Exp(ctx, dNewIn, dNewOut, 4)
		_ = me.Clamp(ctx, dNewIn, dNewOut, 4, -1.0, 1.0)
		dUpOut, _ := d.Alloc(64)
		defer d.Free(dUpOut)
		_ = me.NearestUpsample2D(ctx, dNewIn, dUpOut, 1, 1, 2, 2, 2)
	})
	t.Run("smoke: additional engine ops", func(t *testing.T) {
		d := cpu.NewDriver()
		require.NoError(t, d.Init())
		defer d.Close()

		me := NewMathEngine(d)
		require.NotNil(t, me)
		defer me.Close()

		ctx := backend.DriverContext{Driver: d}

		t.Run("RMSNormUnscaled and SoftCap", func(t *testing.T) {
			dIn, _ := d.Alloc(64)
			dOut, _ := d.Alloc(64)
			defer d.Free(dIn)
			defer d.Free(dOut)

			assert.NoError(t, me.SoftCap(ctx, dIn, dOut, 30.0, 16))
			assert.NoError(t, me.GELUTanh(ctx, dIn, dOut, 16))
		})

		t.Run("Sampling and Embeddings", func(t *testing.T) {
			dLogits, _ := d.Alloc(1024)
			dTokens, _ := d.Alloc(64)
			dTable, _ := d.Alloc(1024)
			dOut, _ := d.Alloc(256)
			dTokID, _ := d.Alloc(4)
			defer d.Free(dLogits)
			defer d.Free(dTokens)
			defer d.Free(dTable)
			defer d.Free(dOut)
			defer d.Free(dTokID)

			assert.NoError(t, me.EmbeddingLookup(ctx, dTable, dOut, 2, 16, backend.QUANT_FP_32, 1.0))
		})

		t.Run("Diffusion Ops", func(t *testing.T) {
			dA, _ := d.Alloc(64)
			dB, _ := d.Alloc(64)
			dC, _ := d.Alloc(64)
			dD, _ := d.Alloc(64)
			defer d.Free(dA)
			defer d.Free(dB)
			defer d.Free(dC)
			defer d.Free(dD)

			assert.NoError(t, me.CFGGuidance(ctx, dA, dB, dC, 16, 7.5))
			assert.NoError(t, me.EulerStep(ctx, dA, dB, dC, 16, 0.5, 0.5, 0.1, 0.05))
			assert.NoError(t, me.ConcatDualEmb(ctx, dA, dB, dC, 4, 2, 2))
			assert.NoError(t, me.BiasAddNCHW(ctx, dA, dB, dC, 1, 2, 8))
		})

		t.Run("VLM Merge Ops and DispatchKernel", func(t *testing.T) {
			dIn, _ := d.Alloc(128)
			dOut, _ := d.Alloc(128)
			defer d.Free(dIn)
			defer d.Free(dOut)

			assert.NoError(t, me.Idefics3Merge(ctx, dIn, dOut, 4, 4, 2, 2))
			assert.NoError(t, me.AddAndScale(ctx, dIn, dIn, dOut, 0.5, 16))
			assert.NoError(t, me.TransposePLE(ctx, dIn, dOut, 4, 2, 2))
			assert.NoError(t, me.TensorConcat(ctx, []backend.DevicePtr{dIn, dIn}, dOut, 0, [][]int{{4, 4}, {4, 4}}))
			assert.ErrorIs(t, me.DispatchKernel(ctx, "mega", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil), backend.ErrBatchUnsupported)
		})

		t.Run("Additional Ops", func(t *testing.T) {
			dIn, _ := d.Alloc(128)
			dOut, _ := d.Alloc(128)
			dW, _ := d.Alloc(128)
			defer d.Free(dIn)
			defer d.Free(dOut)
			defer d.Free(dW)

			assert.NoError(t, me.GeGLU(ctx, dIn, dW, dOut, 16))
			assert.NoError(t, me.MatMul(ctx, dIn, dW, dOut, 2, 2, 2, false, false))
			assert.NoError(t, me.Gemm(false, false, 2, 2, 2, 1.0, dIn, 2, dW, 2, 0.0, dOut, 2, nil))

			tok, _ := d.Alloc(4)
			defer d.Free(tok)

			assert.NotNil(t, me.Module())
			assert.Zero(t, me.GetKernel("rmsnorm"))
			assert.NoError(t, me.ComputeEulerSchedule(ctx, dIn, dIn, dIn, dIn, dIn, 1000, 20, 0.00085, 0.012))
		})

		t.Run("Dequantize Types", func(t *testing.T) {
			dIn, _ := d.Alloc(128)
			dOut, _ := d.Alloc(128)
			defer d.Free(dIn)
			defer d.Free(dOut)

			for _, qt := range []backend.QuantType{backend.QUANT_Q_4_0, backend.QUANT_Q_8_0, backend.QUANT_FP_8, backend.QUANT_BF_16, backend.QUANT_FP_16} {
				_ = me.Dequantize(ctx, dIn, dOut, 16, qt)
			}
			_ = me.Dequantize(ctx, dIn, dOut, 16, backend.QUANT_Q_6_K)
		})
	})
	t.Run("stores the driver", func(t *testing.T) {
		d := cpu.NewDriver()
		e := NewMathEngine(d)
		require.NotNil(t, e)
		assert.Same(t, d, e.driver)
		assert.Nil(t, e.KVCachePool)
	})

}

func TestMathEngine_GatherLogits(t *testing.T) {
	t.Run("gathers the requested logits per batch row", func(t *testing.T) {
		d := cpu.NewDriver()
		require.NoError(t, d.Init())
		engine := &MathEngine{}

		const vocab, n, batch = 8, 3, 2
		logits := []float32{
			0, 1, 2, 3, 4, 5, 6, 7,
			10, 11, 12, 13, 14, 15, 16, 17,
		}
		indices := []int32{
			5, 2, 7,
			0, 6, 1,
		}

		logitsPtr, indicesPtr, outPtr := gatherFixture(t, d, logits, indices, n*batch)
		defer d.Free(logitsPtr)
		defer d.Free(indicesPtr)
		defer d.Free(outPtr)

		require.NoError(t, engine.GatherLogits(backend.DriverContext{}, logitsPtr, indicesPtr, outPtr, n, vocab, batch))

		got := readFloats(t, d, outPtr, n*batch)
		want := []float32{5, 2, 7, 10, 16, 11}
		assert.Equal(t, want, got)

		stillThere := readFloats(t, d, logitsPtr, len(logits))
		assert.Equal(t, logits, stillThere, "GatherLogits must not mutate the logits buffer")
	})
	t.Run("pads unused slots and rejects out of range tokens", func(t *testing.T) {
		d := cpu.NewDriver()
		require.NoError(t, d.Init())
		engine := &MathEngine{}

		const vocab, n, batch = 4, 4, 1
		logits := []float32{0, 1, 2, 3}
		indices := []int32{2, -1, 99, -7}

		logitsPtr, indicesPtr, outPtr := gatherFixture(t, d, logits, indices, n*batch)
		defer d.Free(logitsPtr)
		defer d.Free(indicesPtr)
		defer d.Free(outPtr)

		require.NoError(t, engine.GatherLogits(backend.DriverContext{}, logitsPtr, indicesPtr, outPtr, n, vocab, batch))

		got := readFloats(t, d, outPtr, n*batch)
		assert.Equal(t, float32(2), got[0])
		for _, i := range []int{1, 2, 3} {
			assert.Truef(t, math.IsInf(float64(got[i]), -1), "out[%d] = %v, want -Inf for an unused or out-of-range slot", i, got[i])
		}
	})
}

func TestHalfToFloat32(t *testing.T) {
	t.Run("subnormal decode matches fp16ToFloat32", func(t *testing.T) {
		for _, h := range []uint16{0x02b5, 0x0001, 0x03ff, 0x0400, 0x11f6, 0x3c00, 0x8001} {
			a, b := halfToFloat32(h), fp16ToFloat32(h)
			t.Logf("0x%04x halfToFloat32=%g fp16ToFloat32=%g", h, a, b)
			assert.Equalf(t, b, a, "0x%04x: halfToFloat32 vs fp16ToFloat32", h)
			if h == 0x0001 {
				assert.Equal(t, float32(5.9604645e-08), a)
			}
		}
	})
	t.Run("known values", func(t *testing.T) {
		assert.Equal(t, float32(1), halfToFloat32(0x3c00))
		assert.Equal(t, float32(-2), halfToFloat32(0xc000))
		assert.Equal(t, float32(0), halfToFloat32(0))
	})

}

func TestMathEngine_SetKVCachePool(t *testing.T) {
	t.Run("stores the pool", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		p := cpu.WrapBytes(make([]byte, 8))
		e.SetKVCachePool(p)
		assert.Same(t, p, e.KVCachePool)
	})
	t.Run("replaces and clears the pool", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		e.SetKVCachePool(cpu.WrapBytes(make([]byte, 8)))
		e.SetKVCachePool(nil)
		assert.Nil(t, e.KVCachePool)
	})

}

func TestMathEngine_Close(t *testing.T) {
	t.Run("is a no-op that returns nil", func(t *testing.T) {
		e := NewMathEngine(cpu.NewDriver())
		assert.NoError(t, e.Close())
		assert.NoError(t, e.Close())
	})

}

func TestMathEngine_Gemm(t *testing.T) {
	e := testEngine()
	a := []float32{1, 2, 3, 4}
	b := []float32{5, 6, 7, 8}
	t.Run("plain product", func(t *testing.T) {
		c := make([]float32, 4)
		require.NoError(t, e.Gemm(false, false, 2, 2, 2, 1, devF(a), 2, devF(b), 2, 0, devF(c), 2, nil))
		assert.Equal(t, []float32{19, 22, 43, 50}, c)
	})
	t.Run("alpha and beta", func(t *testing.T) {
		c := []float32{1, 1, 1, 1}
		require.NoError(t, e.Gemm(false, false, 2, 2, 2, 2, devF(a), 2, devF(b), 2, 3, devF(c), 2, nil))
		assert.Equal(t, []float32{41, 47, 89, 103}, c)
	})
	t.Run("transposed operands", func(t *testing.T) {
		c := make([]float32, 4)
		require.NoError(t, e.Gemm(true, true, 2, 2, 2, 1, devF(a), 2, devF(b), 2, 0, devF(c), 2, nil))
		// A^T = [1 3; 2 4], B^T = [5 7; 6 8]
		assert.Equal(t, []float32{23, 31, 34, 46}, c)
	})
	t.Run("short output buffer errors", func(t *testing.T) {
		assert.Error(t, e.Gemm(false, false, 2, 2, 2, 1, devF(a), 2, devF(b), 2, 0, devF(make([]float32, 1)), 2, nil))
	})

}

func TestMathEngine_MatMul(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	a := []float32{1, 2, 3, 4, 5, 6} // 2x3
	b := []float32{1, 0, 0, 1, 1, 1} // 3x2
	t.Run("row major product", func(t *testing.T) {
		c := make([]float32, 4)
		require.NoError(t, e.MatMul(ctx, devF(a), devF(b), devF(c), 2, 2, 3, false, false))
		assert.Equal(t, []float32{4, 5, 10, 11}, c)
	})
	t.Run("transposeB reads B as n x k", func(t *testing.T) {
		bt := []float32{1, 0, 1, 0, 1, 1} // 2x3 = b^T
		c := make([]float32, 4)
		require.NoError(t, e.MatMul(ctx, devF(a), devF(bt), devF(c), 2, 2, 3, false, true))
		assert.Equal(t, []float32{4, 5, 10, 11}, c)
	})
	t.Run("transposeA reads A as k x m", func(t *testing.T) {
		at := []float32{1, 4, 2, 5, 3, 6} // 3x2 = a^T
		c := make([]float32, 4)
		require.NoError(t, e.MatMul(ctx, devF(at), devF(b), devF(c), 2, 2, 3, true, false))
		assert.Equal(t, []float32{4, 5, 10, 11}, c)
	})
	t.Run("short buffer errors", func(t *testing.T) {
		assert.Error(t, e.MatMul(ctx, devF(a), devF(b), devF(make([]float32, 1)), 2, 2, 3, false, false))
	})

}

func TestMathEngine_MatMulCustom(t *testing.T) {
	e := testEngine()
	t.Run("behaves like MatMul", func(t *testing.T) {
		a := []float32{1, 2, 3, 4}
		b := []float32{5, 6, 7, 8}
		c1, c2 := make([]float32, 4), make([]float32, 4)
		require.NoError(t, e.MatMul(backend.DriverContext{}, devF(a), devF(b), devF(c1), 2, 2, 2, false, false))
		require.NoError(t, e.MatMulCustom(backend.DriverContext{}, devF(a), devF(b), devF(c2), 2, 2, 2, false, false))
		assert.Equal(t, c1, c2)
	})

}

func TestFp16ToFloat32(t *testing.T) {
	t.Run("normal numbers", func(t *testing.T) {
		assert.Equal(t, float32(1), fp16ToFloat32(0x3c00))
		assert.Equal(t, float32(-2), fp16ToFloat32(0xc000))
		assert.Equal(t, float32(65504), fp16ToFloat32(0x7bff))
		assert.Equal(t, float32(0.5), fp16ToFloat32(0x3800))
	})
	t.Run("signed zero", func(t *testing.T) {
		assert.Equal(t, float32(0), fp16ToFloat32(0))
		assert.True(t, math.Signbit(float64(fp16ToFloat32(0x8000))))
	})
	t.Run("subnormals", func(t *testing.T) {
		assert.Equal(t, float32(5.9604645e-08), fp16ToFloat32(0x0001))
		assert.Equal(t, float32(6.097555e-05), fp16ToFloat32(0x03ff))
		assert.Equal(t, float32(-5.9604645e-08), fp16ToFloat32(0x8001))
	})
	t.Run("infinity and nan", func(t *testing.T) {
		assert.True(t, math.IsInf(float64(fp16ToFloat32(0x7c00)), 1))
		assert.True(t, math.IsInf(float64(fp16ToFloat32(0xfc00)), -1))
		assert.True(t, math.IsNaN(float64(fp16ToFloat32(0x7e00))))
	})
	t.Run("round trip with the test encoder", func(t *testing.T) {
		for _, v := range []float32{0.25, -3.5, 100, 0.0009765625} {
			assert.Equal(t, v, fp16ToFloat32(floatToHalfBits(v)))
		}
	})

}

func TestBlockScaleHalf(t *testing.T) {
	t.Run("reads a little endian half at the offset", func(t *testing.T) {
		b := []byte{0x00, 0x3c, 0x00, 0xc0}
		assert.Equal(t, float32(1), blockScaleHalf(b, 0))
		assert.Equal(t, float32(-2), blockScaleHalf(b, 2))
	})
	t.Run("out of range offset panics", func(t *testing.T) {
		assert.Panics(t, func() { blockScaleHalf([]byte{0, 0x3c}, 1) })
	})

}

func TestMathEngine_Dequantize(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	run := func(t *testing.T, in []byte, n int, qt backend.QuantType, outLen int) []float32 {
		t.Helper()
		out := make([]float32, outLen)
		require.NoError(t, e.Dequantize(ctx, cpu.WrapBytes(in), devF(out), n, qt))
		return out
	}
	t.Run("q8_0", func(t *testing.T) {
		blk := make([]byte, 34)
		blk[0], blk[1] = 0x00, 0x3c
		for i := 0; i < 32; i++ {
			blk[2+i] = byte(int8(i - 16))
		}
		out := run(t, blk, 32, backend.QUANT_Q_8_0, 32)
		for i := range out {
			assert.Equal(t, float32(i-16), out[i], "element %d", i)
		}
	})
	t.Run("q8_0 partial block only fills numElements", func(t *testing.T) {
		blk := make([]byte, 34)
		blk[0], blk[1] = 0x00, 0x3c
		for i := 0; i < 32; i++ {
			blk[2+i] = 1
		}
		out := run(t, blk, 5, backend.QUANT_Q_8_0, 32)
		assert.Equal(t, []float32{1, 1, 1, 1, 1, 0}, out[:6])
	})
	t.Run("q4_0 uses the GGUF nibble layout", func(t *testing.T) {
		src := randFloats(rand.New(rand.NewSource(71)), 64, 1)
		buf, ref := packQ4_0GGUF(src)
		out := run(t, buf, 64, backend.QUANT_Q_4_0, 64)
		assertClose(t, "q4_0", out, ref, 1e-6, 1e-6)
	})
	t.Run("fp8 divides by 127", func(t *testing.T) {
		out := run(t, []byte{127, 0x81, 0, 64}, 4, backend.QUANT_FP_8, 4)
		assert.InDelta(t, 1.0, float64(out[0]), 1e-6)
		assert.InDelta(t, -1.0, float64(out[1]), 1e-6)
		assert.Equal(t, float32(0), out[2])
		assert.InDelta(t, 64.0/127.0, float64(out[3]), 1e-6)
	})
	t.Run("fp8 stops at the end of the input", func(t *testing.T) {
		out := run(t, []byte{127}, 3, backend.QUANT_FP_8, 3)
		assert.InDelta(t, 1.0, float64(out[0]), 1e-6)
		assert.Equal(t, []float32{0, 0}, out[1:])
	})
	t.Run("bf16", func(t *testing.T) {
		bits := math.Float32bits(-1.5) >> 16
		out := run(t, []byte{byte(bits), byte(bits >> 8)}, 1, backend.QUANT_BF_16, 1)
		assert.Equal(t, float32(-1.5), out[0])
	})
	t.Run("fp16", func(t *testing.T) {
		out := run(t, []byte{0x00, 0x3c, 0x00, 0xc0}, 2, backend.QUANT_FP_16, 2)
		assert.Equal(t, []float32{1, -2}, out)
	})
	t.Run("fp32 fallback copies floats", func(t *testing.T) {
		out := run(t, float32Bytes([]float32{1.5, -2.5, 3}), 3, backend.QUANT_FP_32, 3)
		assert.Equal(t, []float32{1.5, -2.5, 3}, out)
	})
	t.Run("fp32 fallback ignores a truncated tail", func(t *testing.T) {
		out := run(t, float32Bytes([]float32{1.5, -2.5})[:6], 2, backend.QUANT_FP_32, 2)
		assert.Equal(t, []float32{1.5, 0}, out)
	})
	t.Run("pq_2_0 delegates to the PQ decoder", func(t *testing.T) {
		in := make([]byte, PQ_2_0_BLOCK_BYTES)
		want := make([]float32, 128)
		dequantPQ2_0(in, want, 128)
		out := run(t, in, 128, backend.QUANT_PQ_2_0, 128)
		assert.Equal(t, want, out)
	})
	t.Run("non-cpu input panics", func(t *testing.T) {
		assert.Panics(t, func() {
			_ = e.Dequantize(ctx, mocks.NewMockDevicePtr(t), devF(make([]float32, 1)), 1, backend.QUANT_FP_32)
		})
	})

}

func TestDequantizeBytesToFloats(t *testing.T) {
	t.Run("q8_0 matches dequantRow", func(t *testing.T) {
		src := randFloats(rand.New(rand.NewSource(72)), 64, 1)
		buf, ref := packQ8_0GGUF(src)
		assertClose(t, "q8_0", dequantizeBytesToFloats(buf, 64, backend.QUANT_Q_8_0), ref, 1e-6, 1e-6)
	})
	t.Run("q4_0 matches the GGUF layout", func(t *testing.T) {
		src := randFloats(rand.New(rand.NewSource(73)), 64, 1)
		buf, ref := packQ4_0GGUF(src)
		got := dequantizeBytesToFloats(buf, 64, backend.QUANT_Q_4_0)
		assertClose(t, "q4_0", got, ref, 1e-6, 1e-6)
	})
	t.Run("q6_k matches dequantizeQ6_K", func(t *testing.T) {
		src := randFloats(rand.New(rand.NewSource(74)), 256, 1)
		buf, ref := packQ6_KGGUF(src, rand.New(rand.NewSource(75)))
		assertClose(t, "q6_k", dequantizeBytesToFloats(buf, 256, backend.QUANT_Q_6_K), ref, 1e-5, 1e-6)
	})
	t.Run("q4_k matches dequantizeQ4_K", func(t *testing.T) {
		buf := make([]byte, 144)
		buf[1] = 0x3c
		buf[4] = 3
		for i := 16; i < 144; i++ {
			buf[i] = 0x21
		}
		want := make([]float32, 256)
		dequantizeQ4_K(buf, want, 256)
		assert.Equal(t, want, dequantizeBytesToFloats(buf, 256, backend.QUANT_Q_4_K))
	})
	t.Run("default decodes fp32 and ignores truncated tails", func(t *testing.T) {
		got := dequantizeBytesToFloats(float32Bytes([]float32{1, 2, 3})[:10], 3, backend.QUANT_FP_32)
		assert.Equal(t, []float32{1, 2, 0}, got)
	})
	t.Run("output has numElements entries", func(t *testing.T) {
		assert.Len(t, dequantizeBytesToFloats(nil, 7, backend.QUANT_Q_8_0), 7)
	})

}

func TestMathEngine_QuantizedMatMul(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("float A times q8_0 B equals the dense product", func(t *testing.T) {
		r := rand.New(rand.NewSource(76))
		const m, n, k = 3, 4, 64
		a := randFloats(r, m*k, 1)
		w := randFloats(r, n*k, 1)
		buf, deq := packRows(packQ8_0GGUF, w, n, k)
		c := make([]float32, m*n)
		require.NoError(t, e.QuantizedMatMul(ctx, devF(a), cpu.WrapBytes(buf), devF(c), m, n, k, false, true, backend.QUANT_Q_8_0))
		want := denseRef(a, deq, m, n, k, false)
		for i := range c {
			assert.InDelta(t, want[i], float64(c[i]), 1e-3, "index %d", i)
		}
	})
	t.Run("rejects a short output buffer", func(t *testing.T) {
		buf, _ := packQ8_0GGUF(make([]float32, 32))
		err := e.QuantizedMatMul(ctx, devF(make([]float32, 32)), cpu.WrapBytes(buf), devF(make([]float32, 1)), 2, 1, 32, false, true, backend.QUANT_Q_8_0)
		assert.Error(t, err)
	})
	t.Run("non-cpu B panics", func(t *testing.T) {
		assert.Panics(t, func() {
			_ = e.QuantizedMatMul(ctx, devF(make([]float32, 32)), mocks.NewMockDevicePtr(t), devF(make([]float32, 1)), 1, 1, 32, false, true, backend.QUANT_Q_8_0)
		})
	})

}

func TestMathEngine_QuantizedMatMulHalf(t *testing.T) {
	e := testEngine()
	t.Run("computes the fp32 product", func(t *testing.T) {
		r := rand.New(rand.NewSource(77))
		const m, n, k = 3, 4, 64
		a := randFloats(r, m*k, 1)
		w := randFloats(r, n*k, 1)
		buf, deq := packRows(packQ8_0GGUF, w, n, k)
		c := make([]float32, m*n)
		require.NoError(t, e.QuantizedMatMulHalf(backend.DriverContext{}, devF(a), cpu.WrapBytes(buf), devF(c), m, n, k, backend.QUANT_Q_8_0))
		want := denseRef(a, deq, m, n, k, false)
		for i := range c {
			assert.InDelta(t, want[i], float64(c[i]), 1e-3, "index %d", i)
		}
	})
}

func TestMathEngine_VisionRoPE2D(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("height position rotates the first quarter pair", func(t *testing.T) {
		q := []float32{1, 1, 0, 0}
		require.NoError(t, e.VisionRoPE2D(ctx, devF(q), nil, devI([]int32{1}), devI([]int32{0}), 1, 1, 4, 10000))
		// i=0 uses the height position (angle 1), i=1 uses the width position (angle 0).
		assert.InDelta(t, math.Cos(1), float64(q[0]), 1e-6)
		assert.InDelta(t, math.Sin(1), float64(q[2]), 1e-6)
		assert.InDelta(t, 1.0, float64(q[1]), 1e-6)
		assert.InDelta(t, 0.0, float64(q[3]), 1e-6)
	})
	t.Run("width position rotates the second pair", func(t *testing.T) {
		q := []float32{1, 1, 0, 0}
		require.NoError(t, e.VisionRoPE2D(ctx, devF(q), nil, devI([]int32{0}), devI([]int32{2}), 1, 1, 4, 10000))
		assert.InDelta(t, 1.0, float64(q[0]), 1e-6)
		assert.InDelta(t, math.Cos(2), float64(q[1]), 1e-6)
		assert.InDelta(t, math.Sin(2), float64(q[3]), 1e-6)
	})
	t.Run("k is rotated identically when present", func(t *testing.T) {
		q := []float32{1, 1, 0, 0}
		k := []float32{1, 1, 0, 0}
		require.NoError(t, e.VisionRoPE2D(ctx, devF(q), devF(k), devI([]int32{1}), devI([]int32{2}), 1, 1, 4, 10000))
		assert.Equal(t, q, k)
	})
	t.Run("zero positions are the identity", func(t *testing.T) {
		q := []float32{1, 2, 3, 4}
		require.NoError(t, e.VisionRoPE2D(ctx, devF(q), nil, devI([]int32{0}), devI([]int32{0}), 1, 1, 4, 10000))
		assert.Equal(t, []float32{1, 2, 3, 4}, q)
	})

}

func TestMathEngine_Conv2D(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	in := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	t.Run("valid convolution with a ones kernel", func(t *testing.T) {
		out := make([]float32, 4)
		w := []float32{1, 1, 1, 1}
		require.NoError(t, e.Conv2D(ctx, devF(in), devF(w), nil, devF(out), 1, 1, 1, 3, 3, 2, 2, 1, 1, 0, 0))
		assert.Equal(t, []float32{12, 16, 24, 28}, out)
	})
	t.Run("bias is added per output channel", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.Conv2D(ctx, devF(in), devF([]float32{1, 1, 1, 1}), devF([]float32{100}), devF(out), 1, 1, 1, 3, 3, 2, 2, 1, 1, 0, 0))
		assert.Equal(t, []float32{112, 116, 124, 128}, out)
	})
	t.Run("stride two", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.Conv2D(ctx, devF(in), devF([]float32{1, 0, 0, 0}), nil, devF(out), 1, 1, 1, 3, 3, 2, 2, 2, 2, 0, 0))
		assert.Equal(t, []float32{1}, out)
	})
	t.Run("zero padding treats the border as zeros", func(t *testing.T) {
		out := make([]float32, 4)
		w := make([]float32, 9)
		for i := range w {
			w[i] = 1
		}
		require.NoError(t, e.Conv2D(ctx, devF([]float32{1, 2, 3, 4}), devF(w), nil, devF(out), 1, 1, 1, 2, 2, 3, 3, 1, 1, 1, 1))
		assert.Equal(t, []float32{10, 10, 10, 10}, out)
	})
	t.Run("channels are summed", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.Conv2D(ctx, devF([]float32{1, 2, 10, 20}), devF([]float32{1, 1, 1, 1}), nil, devF(out), 1, 2, 1, 1, 2, 1, 2, 1, 1, 0, 0))
		assert.Equal(t, []float32{33}, out)
	})

}

func TestMathEngine_TransposePermute(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("2d transpose", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, e.TransposePermute(ctx, devF([]float32{1, 2, 3, 4, 5, 6}), devF(out), []int{2, 3}, []int{1, 0}))
		assert.Equal(t, []float32{1, 4, 2, 5, 3, 6}, out)
	})
	t.Run("identity permutation", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, e.TransposePermute(ctx, devF([]float32{1, 2, 3, 4, 5, 6}), devF(out), []int{2, 3}, []int{0, 1}))
		assert.Equal(t, []float32{1, 2, 3, 4, 5, 6}, out)
	})
	t.Run("3d permutation matches the reference", func(t *testing.T) {
		in := []float32{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
		out := make([]float32, 24)
		require.NoError(t, e.TransposePermute(ctx, devF(in), devF(out), []int{2, 3, 4}, []int{2, 0, 1}))
		assert.Equal(t, refPermute(in, []int{2, 3, 4}, []int{2, 0, 1}), out)
	})

}

func TestMathEngine_STFT(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("constant signal puts the window energy in the dc bin", func(t *testing.T) {
		in := []float32{1, 1, 1, 1, 1, 1, 1, 1}
		out := make([]float32, 3*3*2)
		require.NoError(t, e.STFT(ctx, devF(in), devF(out), 1, 8, 4, 2, 4))
		for f := 0; f < 3; f++ {
			assert.InDelta(t, 2.0, float64(out[(f*3)*2]), 1e-5, "frame %d dc real", f)
			assert.InDelta(t, 0.0, float64(out[(f*3)*2+1]), 1e-5, "frame %d dc imag", f)
			assert.InDelta(t, 0.0, float64(out[(f*3+2)*2]), 1e-5, "frame %d nyquist", f)
		}
	})
	t.Run("impulse gives the windowed phasor", func(t *testing.T) {
		in := []float32{0, 1, 0, 0}
		out := make([]float32, 3*2)
		require.NoError(t, e.STFT(ctx, devF(in), devF(out), 1, 4, 4, 1, 4))
		// window[1] = 0.5; bin 1: 0.5*exp(-i*pi/2) = -0.5i
		assert.InDelta(t, 0.5, float64(out[0]), 1e-5)
		assert.InDelta(t, 0.0, float64(out[2]), 1e-5)
		assert.InDelta(t, -0.5, float64(out[3]), 1e-5)
	})

}

func TestDequantizeQ4_K(t *testing.T) {
	mk := func(dmin uint16) []byte {
		b := make([]byte, 144)
		b[0], b[1] = 0x00, 0x3c // d = 1
		b[2], b[3] = byte(dmin), byte(dmin>>8)
		for i := 0; i < 4; i++ {
			b[4+i] = 2 // sub-block scales 0..3 = 2, mins 0
		}
		for i := 16; i < 144; i++ {
			b[i] = 0x21 // low nibble 1, high nibble 2
		}
		return b
	}
	t.Run("scales pick low and high nibbles per 32 values", func(t *testing.T) {
		out := make([]float32, 256)
		dequantizeQ4_K(mk(0), out, 256)
		for l := 0; l < 32; l++ {
			assert.Equal(t, float32(2), out[l])
			assert.Equal(t, float32(4), out[32+l])
			assert.Equal(t, float32(2), out[64+l])
			assert.Equal(t, float32(4), out[96+l])
		}
		for i := 128; i < 256; i++ {
			assert.Equal(t, float32(0), out[i], "sub-blocks with zero scale")
		}
	})
	t.Run("dmin subtracts the sub-block minimum", func(t *testing.T) {
		b := mk(0x3c00)
		b[4+4] = 1 // min of sub-block 0 = 1
		out := make([]float32, 256)
		dequantizeQ4_K(b, out, 256)
		assert.Equal(t, float32(2-1), out[0])
		assert.Equal(t, float32(4), out[32])
	})
	t.Run("numElements limits the writes", func(t *testing.T) {
		out := make([]float32, 256)
		dequantizeQ4_K(mk(0), out, 40)
		assert.Equal(t, float32(2), out[0])
		assert.Equal(t, float32(4), out[39])
		assert.Equal(t, float32(0), out[40])
	})
	t.Run("truncated super block is skipped", func(t *testing.T) {
		out := make([]float32, 256)
		dequantizeQ4_K(mk(0)[:100], out, 256)
		assert.Equal(t, make([]float32, 256), out)
	})
	t.Run("two super blocks", func(t *testing.T) {
		in := append(mk(0), mk(0)...)
		out := make([]float32, 512)
		dequantizeQ4_K(in, out, 512)
		assert.Equal(t, float32(2), out[256])
	})

}

func TestDequantizeQ6_K(t *testing.T) {
	t.Run("matches the packed reference", func(t *testing.T) {
		r := rand.New(rand.NewSource(77))
		src := randFloats(r, 512, 1)
		buf, ref := packRows(func(f []float32) ([]byte, []float32) { return packQ6_KGGUF(f, r) }, src, 2, 256)
		out := make([]float32, 512)
		dequantizeQ6_K(buf, out, 512)
		assertClose(t, "q6_k", out, ref, 1e-5, 1e-6)
	})
	t.Run("zero quants decode to minus 32 times scale", func(t *testing.T) {
		b := make([]byte, 210)
		for i := 192; i < 208; i++ {
			b[i] = 1
		}
		b[209] = 0x3c // d = 1 (bytes 208,209 little endian: 0x3c00)
		out := make([]float32, 256)
		dequantizeQ6_K(b, out, 256)
		for i, v := range out {
			assert.Equal(t, float32(-32), v, "index %d", i)
		}
	})
	t.Run("numElements limits the writes", func(t *testing.T) {
		b := make([]byte, 210)
		for i := 192; i < 208; i++ {
			b[i] = 1
		}
		b[209] = 0x3c
		out := make([]float32, 256)
		dequantizeQ6_K(b, out, 10)
		assert.Equal(t, float32(-32), out[9])
		assert.Equal(t, float32(0), out[10])
	})
	t.Run("truncated super block is skipped", func(t *testing.T) {
		out := make([]float32, 256)
		dequantizeQ6_K(make([]byte, 100), out, 256)
		assert.Equal(t, make([]float32, 256), out)
	})

}

func TestMathEngine_GroupNorm(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("single group normalizes the whole sample", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.GroupNorm(ctx, devF([]float32{1, 2, 3, 4}), nil, nil, devF(out), 1, 2, 1, 2, 1, 0))
		std := math.Sqrt(1.25)
		for i, v := range []float64{1, 2, 3, 4} {
			assert.InDelta(t, (v-2.5)/std, float64(out[i]), 1e-5)
		}
	})
	t.Run("one group per channel", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.GroupNorm(ctx, devF([]float32{1, 3, 10, 20}), nil, nil, devF(out), 1, 2, 1, 2, 2, 0))
		assert.InDelta(t, -1.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 1.0, float64(out[1]), 1e-5)
		assert.InDelta(t, -1.0, float64(out[2]), 1e-5)
		assert.InDelta(t, 1.0, float64(out[3]), 1e-5)
	})
	t.Run("gamma and beta are per channel", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.GroupNorm(ctx, devF([]float32{1, 3, 10, 20}), devF([]float32{2, 3}), devF([]float32{5, 7}), devF(out), 1, 2, 1, 2, 2, 0))
		assert.InDelta(t, -2.0+5, float64(out[0]), 1e-5)
		assert.InDelta(t, 3.0+7, float64(out[3]), 1e-5)
	})
	t.Run("constant input stays finite", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.GroupNorm(ctx, devF([]float32{5, 5, 5, 5}), nil, nil, devF(out), 1, 2, 1, 2, 1, 1e-5))
		assert.Equal(t, make([]float32, 4), out)
	})

}

func TestMathEngine_BatchNorm1D(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("uses running statistics per channel", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.BatchNorm1D(ctx, devF([]float32{1, 3, 10, 14}), devF([]float32{1, 2}), devF([]float32{0, 1}), devF([]float32{2, 12}), devF([]float32{1, 4}), devF(out), 2, 2, 0))
		assert.InDelta(t, -1.0, float64(out[0]), 1e-6)
		assert.InDelta(t, 1.0, float64(out[1]), 1e-6)
		assert.InDelta(t, -1.0, float64(out[2]), 1e-6)
		assert.InDelta(t, 3.0, float64(out[3]), 1e-6)
	})
	t.Run("eps keeps zero variance finite", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.BatchNorm1D(ctx, devF([]float32{5}), devF([]float32{1}), devF([]float32{0}), devF([]float32{5}), devF([]float32{0}), devF(out), 1, 1, 1e-5))
		assert.Equal(t, float32(0), out[0])
	})

}

func TestMathEngine_ConvTranspose2D(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	in := []float32{1, 2, 3, 4}
	w := []float32{1, 1, 1, 1}
	t.Run("overlapping stride one", func(t *testing.T) {
		out := make([]float32, 9)
		require.NoError(t, e.ConvTranspose2D(ctx, devF(in), devF(w), nil, devF(out), 1, 1, 1, 2, 2, 2, 2, 1, 1, 0, 0))
		assert.Equal(t, []float32{1, 3, 2, 4, 10, 6, 3, 7, 4}, out)
	})
	t.Run("stride two tiles the kernel", func(t *testing.T) {
		out := make([]float32, 16)
		require.NoError(t, e.ConvTranspose2D(ctx, devF(in), devF([]float32{1, 2, 3, 4}), nil, devF(out), 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0))
		assert.Equal(t, []float32{1, 2, 2, 4, 3, 4, 6, 8, 3, 6, 4, 8, 9, 12, 12, 16}, out)
	})
	t.Run("bias initialises the output", func(t *testing.T) {
		out := make([]float32, 9)
		require.NoError(t, e.ConvTranspose2D(ctx, devF(make([]float32, 4)), devF(w), devF([]float32{7}), devF(out), 1, 1, 1, 2, 2, 2, 2, 1, 1, 0, 0))
		for _, v := range out {
			assert.Equal(t, float32(7), v)
		}
	})
	t.Run("padding crops the border", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.ConvTranspose2D(ctx, devF(in), devF(w), nil, devF(out), 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1))
		assert.Equal(t, []float32{10}, out)
	})

}

func TestMathEngine_Concat(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("interleaves rows of A and B", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, e.Concat(ctx, devF([]float32{1, 2}), devF([]float32{10, 11, 20, 21}), devF(out), 2, 1, 2))
		assert.Equal(t, []float32{1, 10, 11, 2, 20, 21}, out)
	})
	t.Run("single outer row is a plain append", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Concat(ctx, devF([]float32{1}), devF([]float32{2, 3}), devF(out), 1, 1, 2))
		assert.Equal(t, []float32{1, 2, 3}, out)
	})

}

func TestMathEngine_TensorConcat(t *testing.T) {
	e := testEngine()
	d, ctx := newCPUCtx(t)
	_ = d
	t.Run("no inputs is a no-op", func(t *testing.T) {
		assert.NoError(t, e.TensorConcat(ctx, nil, devF(make([]float32, 1)), 0, nil))
	})
	t.Run("single input is copied", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.TensorConcat(ctx, []backend.DevicePtr{devF([]float32{1, 2, 3})}, devF(out), 0, nil))
		assert.Equal(t, []float32{1, 2, 3}, out)
	})
	t.Run("two inputs along the inner dimension", func(t *testing.T) {
		out := make([]float32, 6)
		ins := []backend.DevicePtr{devF([]float32{1, 2}), devF([]float32{10, 11, 20, 21})}
		require.NoError(t, e.TensorConcat(ctx, ins, devF(out), 1, [][]int{{2, 1}, {2, 2}}))
		assert.Equal(t, []float32{1, 10, 11, 2, 20, 21}, out)
	})
	t.Run("three inputs along the inner dimension", func(t *testing.T) {
		out := make([]float32, 6)
		ins := []backend.DevicePtr{devF([]float32{1, 2}), devF([]float32{10, 20}), devF([]float32{100, 200})}
		require.NoError(t, e.TensorConcat(ctx, ins, devF(out), 1, [][]int{{2, 1}, {2, 1}, {2, 1}}))
		assert.Equal(t, []float32{1, 10, 100, 2, 20, 200}, out)
	})
	t.Run("concat along the outer dimension appends", func(t *testing.T) {
		out := make([]float32, 4)
		ins := []backend.DevicePtr{devF([]float32{1, 2}), devF([]float32{3, 4})}
		require.NoError(t, e.TensorConcat(ctx, ins, devF(out), 0, [][]int{{1, 2}, {1, 2}}))
		assert.Equal(t, []float32{1, 2, 3, 4}, out)
	})
	t.Run("missing shapes error", func(t *testing.T) {
		ins := []backend.DevicePtr{devF([]float32{1}), devF([]float32{2})}
		err := e.TensorConcat(ctx, ins, devF(make([]float32, 2)), 0, [][]int{{1}})
		assert.ErrorContains(t, err, "shapes length mismatch")
	})

}

func TestMathEngine_Slice(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("copies the window of every outer row", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.Slice(ctx, devF([]float32{0, 1, 2, 3, 4, 5, 6, 7}), devF(out), 2, 4, 1, 2))
		assert.Equal(t, []float32{1, 2, 5, 6}, out)
	})
	t.Run("full slice is a copy", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Slice(ctx, devF([]float32{1, 2, 3}), devF(out), 1, 3, 0, 3))
		assert.Equal(t, []float32{1, 2, 3}, out)
	})

}

func TestMathEngine_CrossAttention(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("is non-causal attention", func(t *testing.T) {
		q := []float32{0, 0}
		k := []float32{0, 0, 0, 0}
		v := []float32{2, 2, 4, 4}
		out := make([]float32, 2)
		require.NoError(t, e.CrossAttention(ctx, devF(q), devF(k), devF(v), devF(out), 1, 1, 2, 1, 2, 1))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 3.0, float64(out[1]), 1e-5)
	})
	t.Run("matches CrossAttentionCausal with isCausal false", func(t *testing.T) {
		r := rand.New(rand.NewSource(79))
		q, k, v := randFloats(r, 2*4, 1), randFloats(r, 3*4, 1), randFloats(r, 3*4, 1)
		a, b := make([]float32, 8), make([]float32, 8)
		require.NoError(t, e.CrossAttention(ctx, devF(q), devF(k), devF(v), devF(a), 1, 2, 3, 1, 4, 0.5))
		require.NoError(t, e.CrossAttentionCausal(ctx, devF(q), devF(k), devF(v), devF(b), 1, 2, 3, 1, 4, 0.5, false))
		assert.Equal(t, a, b)
	})

}

func TestRelativePositionBucketCPU(t *testing.T) {
	cases := []struct {
		name                string
		rel, bucket, maxPos int
		want                int
	}{
		{"small positive stays", 1, 8, 16, 1},
		{"small negative stays", -3, 8, 16, -3},
		{"boundary at mid stays", 4, 8, 16, 4},
		{"far positive is log bucketed", 10, 8, 16, 7},
		{"far negative mirrors", -10, 8, 16, -7},
		{"zero", 0, 8, 16, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, relativePositionBucketCPU(c.rel, c.bucket, c.maxPos))
		})
	}

}

func TestClampIntCPU(t *testing.T) {
	cases := []struct {
		name         string
		v, lo, hi, w int
	}{
		{"inside", 5, 0, 10, 5},
		{"below", -3, 0, 10, 0},
		{"above", 30, 0, 10, 10},
		{"at lower bound", 0, 0, 10, 0},
		{"at upper bound", 10, 0, 10, 10},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.w, clampIntCPU(c.v, c.lo, c.hi))
		})
	}

}

func TestMathEngine_WindowedAttention(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	q := []float32{0, 0}
	k := []float32{0, 0}
	v := []float32{2, 4}
	t.Run("one segment attends all tokens", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.WindowedAttention(ctx, devF(q), devF(k), devF(v), devI([]int32{0, 2}), devF(out), 1, 2, 1, 1, 1, 0, 2))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 3.0, float64(out[1]), 1e-5)
	})
	t.Run("separate segments isolate tokens", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.WindowedAttention(ctx, devF(q), devF(k), devF(v), devI([]int32{0, 1, 2}), devF(out), 2, 2, 1, 1, 1, 0, 2))
		assert.InDelta(t, 2.0, float64(out[0]), 1e-5)
		assert.InDelta(t, 4.0, float64(out[1]), 1e-5)
	})
	t.Run("query range limits which rows are written", func(t *testing.T) {
		out := []float32{-1, -1}
		require.NoError(t, e.WindowedAttention(ctx, devF(q), devF(k), devF(v), devI([]int32{0, 2}), devF(out), 1, 2, 1, 1, 1, 1, 1))
		assert.Equal(t, float32(-1), out[0])
		assert.InDelta(t, 3.0, float64(out[1]), 1e-5)
	})
	t.Run("no segments falls back to all tokens", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.WindowedAttention(ctx, devF(q), devF(k), devF(v), devI([]int32{0}), devF(out), 0, 2, 1, 1, 1, 0, 2))
		assert.InDelta(t, 3.0, float64(out[0]), 1e-5)
	})
	t.Run("scale sharpens the softmax", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.WindowedAttention(ctx, devF([]float32{1, 1}), devF([]float32{5, 0}), devF(v), devI([]int32{0, 2}), devF(out), 1, 2, 1, 1, 10, 0, 1))
		assert.InDelta(t, 2.0, float64(out[0]), 1e-4)
	})

}

func TestMathEngine_Sqrt(t *testing.T) {
	e := testEngine()
	t.Run("square roots", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Sqrt(backend.DriverContext{}, devF([]float32{0, 4, 2}), devF(out), 3))
		assert.Equal(t, float32(0), out[0])
		assert.Equal(t, float32(2), out[1])
		assert.InDelta(t, math.Sqrt2, float64(out[2]), 1e-6)
	})
	t.Run("negative input gives NaN", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.Sqrt(backend.DriverContext{}, devF([]float32{-1}), devF(out), 1))
		assert.True(t, math.IsNaN(float64(out[0])))
	})

}

func TestMathEngine_Exp(t *testing.T) {
	e := testEngine()
	t.Run("exponentials", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Exp(backend.DriverContext{}, devF([]float32{0, 1, -1}), devF(out), 3))
		assert.Equal(t, float32(1), out[0])
		assert.InDelta(t, math.E, float64(out[1]), 1e-6)
		assert.InDelta(t, 1/math.E, float64(out[2]), 1e-6)
	})
	t.Run("overflow gives infinity", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.Exp(backend.DriverContext{}, devF([]float32{1000}), devF(out), 1))
		assert.True(t, math.IsInf(float64(out[0]), 1))
	})

}

func TestMathEngine_LogEpsilon(t *testing.T) {
	e := testEngine()
	t.Run("matches math.Log of x plus floor", func(t *testing.T) {
		in := []float32{0, 1e-4, 0.5, 1, 10, 12345.6}
		out := make([]float32, len(in))
		require.NoError(t, e.LogEpsilon(backend.DriverContext{}, devF(in), devF(out), len(in), 1e-3))
		for i, x := range in {
			assert.InDelta(t, math.Log(float64(x)+1e-3), float64(out[i]), 1e-5, "i=%d", i)
		}
	})
	t.Run("zero input gives the log of the floor", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.LogEpsilon(backend.DriverContext{}, devF([]float32{0, 0}), devF(out), 2, 1e-3))
		assert.InDelta(t, math.Log(1e-3), float64(out[0]), 1e-5)
		assert.Equal(t, out[0], out[1])
	})
	t.Run("in place", func(t *testing.T) {
		buf := []float32{1, 2, 3}
		require.NoError(t, e.LogEpsilon(backend.DriverContext{}, devF(buf), devF(buf), 3, 0))
		assert.InDelta(t, math.Log(3), float64(buf[2]), 1e-6)
	})
}

func TestMathEngine_Clamp(t *testing.T) {
	e := testEngine()
	t.Run("limits to the range", func(t *testing.T) {
		out := make([]float32, 5)
		require.NoError(t, e.Clamp(backend.DriverContext{}, devF([]float32{-5, -1, 0.5, 1, 7}), devF(out), 5, -1, 1))
		assert.Equal(t, []float32{-1, -1, 0.5, 1, 1}, out)
	})
	t.Run("numElements limits the work", func(t *testing.T) {
		out := make([]float32, 3)
		require.NoError(t, e.Clamp(backend.DriverContext{}, devF([]float32{9, 9, 9}), devF(out), 1, 0, 1))
		assert.Equal(t, []float32{1, 0, 0}, out)
	})

}

func TestMathEngine_NearestUpsample2D(t *testing.T) {
	e := testEngine()
	t.Run("scale two repeats every pixel", func(t *testing.T) {
		out := make([]float32, 16)
		require.NoError(t, e.NearestUpsample2D(backend.DriverContext{}, devF([]float32{1, 2, 3, 4}), devF(out), 1, 1, 2, 2, 2))
		assert.Equal(t, []float32{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}, out)
	})
	t.Run("scale one is a copy", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.NearestUpsample2D(backend.DriverContext{}, devF([]float32{1, 2, 3, 4}), devF(out), 1, 1, 2, 2, 1))
		assert.Equal(t, []float32{1, 2, 3, 4}, out)
	})
	t.Run("channels and batches are independent", func(t *testing.T) {
		out := make([]float32, 16)
		require.NoError(t, e.NearestUpsample2D(backend.DriverContext{}, devF([]float32{1, 2, 3, 4}), devF(out), 2, 2, 1, 1, 2))
		assert.Equal(t, []float32{1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4}, out)
	})

}

func TestMathEngine_CFGGuidance(t *testing.T) {
	e := testEngine()
	t.Run("extrapolates from the unconditional prediction", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CFGGuidance(backend.DriverContext{}, devF([]float32{3, 0}), devF([]float32{1, 2}), devF(out), 2, 7.5))
		assert.Equal(t, []float32{1 + 7.5*2, 2 + 7.5*(-2)}, out)
	})
	t.Run("scale one returns the conditional prediction", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CFGGuidance(backend.DriverContext{}, devF([]float32{3, 0}), devF([]float32{1, 2}), devF(out), 2, 1))
		assert.Equal(t, []float32{3, 0}, out)
	})
	t.Run("scale zero returns the unconditional prediction", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.CFGGuidance(backend.DriverContext{}, devF([]float32{3, 0}), devF([]float32{1, 2}), devF(out), 2, 0))
		assert.Equal(t, []float32{1, 2}, out)
	})

}

func TestMathEngine_EulerStep(t *testing.T) {
	e := testEngine()
	t.Run("adds the scaled model output", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.EulerStep(backend.DriverContext{}, devF([]float32{1, 2}), devF([]float32{10, -10}), devF(out), 2, 0.5, 0.5, 0.1, 0.05))
		assert.Equal(t, []float32{1.5, 1.5}, out)
	})
	t.Run("count is limited by the output length", func(t *testing.T) {
		out := make([]float32, 1)
		require.NoError(t, e.EulerStep(backend.DriverContext{}, devF([]float32{1, 2}), devF([]float32{1, 1}), devF(out), 2, 0, 0, 0, 1))
		assert.Equal(t, []float32{2}, out)
	})

}

func TestMathEngine_ComputeEulerSchedule(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("non-positive step counts are no-ops", func(t *testing.T) {
		assert.NoError(t, e.ComputeEulerSchedule(ctx, nil, nil, nil, nil, nil, 0, 5, 0.1, 0.2))
		assert.NoError(t, e.ComputeEulerSchedule(ctx, nil, nil, nil, nil, nil, 1000, 0, 0.1, 0.2))
	})
	t.Run("timesteps descend from the last training step to zero", func(t *testing.T) {
		ts := make([]int32, 3)
		require.NoError(t, e.ComputeEulerSchedule(ctx, devI(ts), nil, nil, nil, nil, 1000, 3, 0.00085, 0.012))
		assert.Equal(t, []int32{999, 500, 0}, ts)
	})
	t.Run("single inference step uses the last timestep", func(t *testing.T) {
		ts := make([]int32, 1)
		require.NoError(t, e.ComputeEulerSchedule(ctx, devI(ts), nil, nil, nil, nil, 1000, 1, 0.00085, 0.012))
		assert.Equal(t, []int32{999}, ts)
	})
	t.Run("schedule tables are consistent", func(t *testing.T) {
		const steps = 4
		ts := make([]int32, steps)
		sig := make([]float32, steps+1)
		dt := make([]float32, steps)
		sq1m := make([]float32, steps)
		sqa := make([]float32, steps)
		require.NoError(t, e.ComputeEulerSchedule(ctx, devI(ts), devF(sig), devF(dt), devF(sq1m), devF(sqa), 1000, steps, 0.00085, 0.012))
		assert.Equal(t, float32(0), sig[steps], "final sigma is zero")
		for i := 0; i < steps; i++ {
			assert.Greater(t, sig[i], float32(0))
			assert.InDelta(t, float64(sig[i+1]-sig[i]), float64(dt[i]), 1e-6)
			assert.InDelta(t, 1.0, float64(sq1m[i]*sq1m[i]+sqa[i]*sqa[i]), 1e-5)
			if i > 0 {
				assert.Less(t, sig[i], sig[i-1], "sigmas decrease")
			}
		}
		// sigma = sqrt((1-ac)/ac) = sqrt(1-ac)/sqrt(ac)
		assert.InDelta(t, float64(sq1m[0]/sqa[0]), float64(sig[0]), float64(sig[0])*1e-3)
	})

}

func TestMathEngine_ConcatDualEmb(t *testing.T) {
	e := testEngine()
	t.Run("joins the two embeddings per position", func(t *testing.T) {
		out := make([]float32, 6)
		require.NoError(t, e.ConcatDualEmb(backend.DriverContext{}, devF([]float32{1, 2}), devF([]float32{10, 11, 20, 21}), devF(out), 2, 1, 2))
		assert.Equal(t, []float32{1, 10, 11, 2, 20, 21}, out)
	})

}

func TestMathEngine_BiasAddNCHW(t *testing.T) {
	e := testEngine()
	t.Run("adds one bias per channel", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.BiasAddNCHW(backend.DriverContext{}, devF([]float32{1, 1, 1, 1}), devF([]float32{10, 20}), devF(out), 1, 2, 2))
		assert.Equal(t, []float32{11, 11, 21, 21}, out)
	})
	t.Run("batches repeat the channel pattern", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.BiasAddNCHW(backend.DriverContext{}, devF([]float32{0, 0, 0, 0}), devF([]float32{1, 2}), devF(out), 2, 2, 1))
		assert.Equal(t, []float32{1, 2, 1, 2}, out)
	})

}

func TestMathEngine_Idefics3Merge(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("groups scaleFactor squared patches per token", func(t *testing.T) {
		in := make([]float32, 16)
		for i := range in {
			in[i] = float32(i)
		}
		out := make([]float32, 16)
		require.NoError(t, e.Idefics3Merge(ctx, devF(in), devF(out), 4, 4, 2, 1))
		assert.Equal(t, []float32{0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15}, out)
	})
	t.Run("channels stay contiguous", func(t *testing.T) {
		in := []float32{0, 1, 10, 11, 20, 21, 30, 31}
		out := make([]float32, 8)
		require.NoError(t, e.Idefics3Merge(ctx, devF(in), devF(out), 2, 2, 2, 2))
		assert.Equal(t, in, out)
	})
	t.Run("empty buffers are a no-op", func(t *testing.T) {
		assert.NoError(t, e.Idefics3Merge(ctx, nil, nil, 4, 4, 2, 1))
	})

}

func TestToFloat32Slice(t *testing.T) {
	t.Run("nil pointer", func(t *testing.T) {
		assert.Nil(t, toFloat32Slice(nil))
	})
	t.Run("non-cpu pointer", func(t *testing.T) {
		assert.Nil(t, toFloat32Slice(mocks.NewMockDevicePtr(t)))
	})
	t.Run("empty cpu pointer", func(t *testing.T) {
		assert.Nil(t, toFloat32Slice(cpu.WrapBytes(nil)))
	})
	t.Run("view shares memory", func(t *testing.T) {
		src := []float32{1, 2, 3}
		v := toFloat32Slice(devF(src))
		require.Len(t, v, 3)
		v[1] = 9
		assert.Equal(t, float32(9), src[1])
	})
	t.Run("partial trailing bytes are dropped", func(t *testing.T) {
		assert.Len(t, toFloat32Slice(cpu.WrapBytes(make([]byte, 10))), 2)
	})

}

func TestToInt32Slice(t *testing.T) {
	t.Run("nil pointer", func(t *testing.T) {
		assert.Nil(t, toInt32Slice(nil))
	})
	t.Run("non-cpu pointer", func(t *testing.T) {
		assert.Nil(t, toInt32Slice(mocks.NewMockDevicePtr(t)))
	})
	t.Run("view shares memory", func(t *testing.T) {
		src := []int32{4, 5}
		v := toInt32Slice(devI(src))
		require.Len(t, v, 2)
		v[0] = -1
		assert.Equal(t, int32(-1), src[0])
	})
	t.Run("partial trailing bytes are dropped", func(t *testing.T) {
		assert.Len(t, toInt32Slice(cpu.WrapBytes(make([]byte, 7))), 1)
	})

}

func TestMathEngine_TransposePLE(t *testing.T) {
	e := testEngine()
	t.Run("swaps sequence and layer axes", func(t *testing.T) {
		out := make([]float32, 4)
		require.NoError(t, e.TransposePLE(backend.DriverContext{}, devF([]float32{1, 2, 3, 4}), devF(out), 2, 2, 1))
		assert.Equal(t, []float32{1, 3, 2, 4}, out)
	})
	t.Run("ple dimension stays contiguous", func(t *testing.T) {
		in := []float32{1, 2, 3, 4, 5, 6, 7, 8} // s0:l0=(1,2) l1=(3,4); s1:l0=(5,6) l1=(7,8)
		out := make([]float32, 8)
		require.NoError(t, e.TransposePLE(backend.DriverContext{}, devF(in), devF(out), 2, 2, 2))
		assert.Equal(t, []float32{1, 2, 5, 6, 3, 4, 7, 8}, out)
	})
	t.Run("short output is truncated safely", func(t *testing.T) {
		out := make([]float32, 2)
		require.NoError(t, e.TransposePLE(backend.DriverContext{}, devF([]float32{1, 2, 3, 4}), devF(out), 2, 2, 1))
		assert.Equal(t, []float32{1, 3}, out)
	})

}

func TestMathEngine_DispatchKernel(t *testing.T) {
	e := testEngine()
	ctx := backend.DriverContext{}
	t.Run("unknown kernel is reported as unsupported", func(t *testing.T) {
		err := e.DispatchKernel(ctx, "no_such_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
		assert.ErrorContains(t, err, "no_such_kernel")
	})
	t.Run("runs a registered kernel with buffers then scalars", func(t *testing.T) {
		a, b, o := devF([]float32{1, 2}), devF([]float32{10, 20}), devF(make([]float32, 2))
		err := e.DispatchKernel(ctx, "add_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{a, b, o}, []any{int32(2)})
		require.NoError(t, err)
		assert.Equal(t, []float32{11, 22}, toFloat32Slice(o))
	})
	t.Run("kernel argument errors propagate", func(t *testing.T) {
		err := e.DispatchKernel(ctx, "add_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, nil, nil)
		assert.Error(t, err)
	})

}

func TestMathEngine_Module(t *testing.T) {
	t.Run("returns the cpu kernel module", func(t *testing.T) {
		m := testEngine().Module()
		require.NotNil(t, m)
		assert.Equal(t, cpu.KernelModule(), m)
	})

}

func TestMathEngine_GetKernel(t *testing.T) {
	t.Run("always returns zero", func(t *testing.T) {
		e := testEngine()
		assert.Zero(t, e.GetKernel("rmsnorm"))
		assert.Zero(t, e.GetKernel(""))
	})

}

func TestMathEngine_MaxThreadsPerThreadgroup(t *testing.T) {
	t.Run("always returns zero", func(t *testing.T) {
		e := testEngine()
		assert.Zero(t, e.MaxThreadsPerThreadgroup("rmsnorm"))
		assert.Zero(t, e.MaxThreadsPerThreadgroup(""))
	})

}

func TestMathEngine_HasKernel(t *testing.T) {
	e := testEngine()
	t.Run("registered kernel", func(t *testing.T) {
		assert.True(t, e.HasKernel("add_kernel"))
	})
	t.Run("unknown kernel", func(t *testing.T) {
		assert.False(t, e.HasKernel("definitely_not_a_kernel"))
		assert.False(t, e.HasKernel(""))
	})

}
