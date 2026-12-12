//go:build metal || darwin

package math

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/fp16"
	"github.com/siherrmann/gpuer/platform/metal"
)

func testAssertDrift(ref, out []float32, eps float64) error {
	if len(ref) != len(out) {
		return fmt.Errorf("length mismatch: ref=%d, out=%d", len(ref), len(out))
	}
	for i := range ref {
		drift := math.Abs(float64(ref[i] - out[i]))
		if drift > eps {
			return fmt.Errorf("drift too large at index %d: ref=%f, out=%f, drift=%f (eps=%f)", i, ref[i], out[i], drift, eps)
		}
	}
	return nil
}

func testFloat32ToBytes(slice []float32) []byte {
	header := *(*struct {
		addr uintptr
		len  int
		cap  int
	})(unsafe.Pointer(&slice))

	byteHeader := struct {
		addr uintptr
		len  int
		cap  int
	}{
		addr: header.addr,
		len:  header.len * 4,
		cap:  header.cap * 4,
	}
	return *(*[]byte)(unsafe.Pointer(&byteHeader))
}

func testInt32ToBytes(slice []int32) []byte {
	if len(slice) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&slice[0])), len(slice)*4)
}

func float16bits(f float32) uint16 {
	b := *(*uint32)(unsafe.Pointer(&f))
	sign := uint16((b >> 16) & 0x8000)
	exp := int32((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 0x1f {
		return sign | 0x7c00
	}
	h := uint32(exp<<10) | (mant >> 13)
	if mant&0x1000 != 0 {
		h++
	}
	return sign | uint16(h)
}

func f16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	var bits uint32
	switch {
	case exp == 0 && mant == 0:
		bits = sign
	case exp == 0x1f:
		bits = sign | 0x7f800000 | (mant << 13)
	default:
		bits = sign | ((exp - 15 + 127) << 23) | (mant << 13)
	}
	return *(*float32)(unsafe.Pointer(&bits))
}

func testVerifyRMSNorm(driver *metal.Driver, mathEng *MathEngine, isGemma bool) error {
	batchSeq := 4
	hiddenDim := 64
	size := batchSeq * hiddenDim
	eps := float32(1e-5)

	hIn := make([]float32, size)
	hGamma := make([]float32, hiddenDim)
	hOut := make([]float32, size)

	r := rand.New(rand.NewSource(42))
	for i := range hIn {
		hIn[i] = r.Float32()
	}
	for i := range hGamma {
		hGamma[i] = r.Float32()
	}

	hRef := make([]float32, size)
	for b := 0; b < batchSeq; b++ {
		offset := b * hiddenDim
		var sum float32
		for c := 0; c < hiddenDim; c++ {
			v := hIn[offset+c]
			sum += v * v
		}
		mean := sum / float32(hiddenDim)
		invRms := 1.0 / math.Sqrt(float64(mean+eps))
		for c := 0; c < hiddenDim; c++ {
			scale := hGamma[c]
			if isGemma {
				scale = 1.0 + hGamma[c]
			}
			hRef[offset+c] = (hIn[offset+c] * float32(invRms)) * scale
		}
	}

	dIn, _ := driver.Alloc(int64(size * 4))
	dGamma, _ := driver.Alloc(int64(hiddenDim * 4))
	dOut, _ := driver.Alloc(int64(size * 4))
	defer func() {
		_ = driver.Free(dIn)
		_ = driver.Free(dGamma)
		_ = driver.Free(dOut)
	}()

	_ = driver.MemcpyH2D(dIn, testFloat32ToBytes(hIn))
	_ = driver.MemcpyH2D(dGamma, testFloat32ToBytes(hGamma))

	stream, _ := driver.CreateStream()
	defer func() { _ = driver.DestroyStream(stream) }()

	ctx := backend.DriverContext{Driver: driver, Stream: stream}

	var err error
	if isGemma {
		err = mathEng.RMSNorm(ctx, dIn, dGamma, dOut, batchSeq, hiddenDim, eps, backend.NORM_TYPE_GEMMA)
	} else {
		err = mathEng.RMSNorm(ctx, dIn, dGamma, dOut, batchSeq, hiddenDim, eps)
	}
	if err != nil {
		return err
	}
	_ = driver.SynchronizeDevice()

	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dOut)
	return testAssertDrift(hRef, hOut, 1e-4)
}

func testVerifyBatchNorm1D(driver *metal.Driver, mathEng *MathEngine) error {
	channels := 6
	length := 17
	size := channels * length
	eps := float32(1e-5)

	hIn := make([]float32, size)
	hGamma := make([]float32, channels)
	hBeta := make([]float32, channels)
	hMean := make([]float32, channels)
	hVar := make([]float32, channels)
	hOut := make([]float32, size)

	r := rand.New(rand.NewSource(7))
	for i := range hIn {
		hIn[i] = r.Float32()*4 - 2
	}
	for c := 0; c < channels; c++ {
		hGamma[c] = r.Float32()*2 - 1
		hBeta[c] = r.Float32()*2 - 1
		hMean[c] = r.Float32()*2 - 1
		hVar[c] = r.Float32()*3 + 0.01
	}

	hRef := make([]float32, size)
	for c := 0; c < channels; c++ {
		invStd := 1.0 / math.Sqrt(float64(hVar[c])+float64(eps))
		for t := 0; t < length; t++ {
			idx := c*length + t
			hRef[idx] = float32((float64(hIn[idx]-hMean[c]))*invStd)*hGamma[c] + hBeta[c]
		}
	}

	dIn, _ := driver.Alloc(int64(size * 4))
	dGamma, _ := driver.Alloc(int64(channels * 4))
	dBeta, _ := driver.Alloc(int64(channels * 4))
	dMean, _ := driver.Alloc(int64(channels * 4))
	dVar, _ := driver.Alloc(int64(channels * 4))
	dOut, _ := driver.Alloc(int64(size * 4))
	defer func() {
		_ = driver.Free(dIn)
		_ = driver.Free(dGamma)
		_ = driver.Free(dBeta)
		_ = driver.Free(dMean)
		_ = driver.Free(dVar)
		_ = driver.Free(dOut)
	}()

	_ = driver.MemcpyH2D(dIn, testFloat32ToBytes(hIn))
	_ = driver.MemcpyH2D(dGamma, testFloat32ToBytes(hGamma))
	_ = driver.MemcpyH2D(dBeta, testFloat32ToBytes(hBeta))
	_ = driver.MemcpyH2D(dMean, testFloat32ToBytes(hMean))
	_ = driver.MemcpyH2D(dVar, testFloat32ToBytes(hVar))

	stream, _ := driver.CreateStream()
	defer func() { _ = driver.DestroyStream(stream) }()

	ctx := backend.DriverContext{Driver: driver, Stream: stream}

	if err := mathEng.BatchNorm1D(ctx, dIn, dGamma, dBeta, dMean, dVar, dOut, channels, length, eps); err != nil {
		return err
	}
	_ = driver.SynchronizeDevice()

	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dOut)
	return testAssertDrift(hRef, hOut, 1e-4)
}

func testVerifySoftmax(driver *metal.Driver, mathEng *MathEngine) error {
	rows := 4
	cols := 32
	size := rows * cols
	scale := float32(0.5)

	hIn := make([]float32, size)
	hOut := make([]float32, size)

	r := rand.New(rand.NewSource(42))
	for i := range hIn {
		hIn[i] = r.Float32()
	}

	hRef := make([]float32, size)
	for rIdx := 0; rIdx < rows; rIdx++ {
		offset := rIdx * cols
		var maxVal float32 = -1e30
		for c := 0; c < cols; c++ {
			val := hIn[offset+c] * scale
			if val > maxVal {
				maxVal = val
			}
		}
		var sum float32
		for c := 0; c < cols; c++ {
			expVal := float32(math.Exp(float64(hIn[offset+c]*scale - maxVal)))
			hRef[offset+c] = expVal
			sum += expVal
		}
		for c := 0; c < cols; c++ {
			hRef[offset+c] /= sum
		}
	}

	dIn, _ := driver.Alloc(int64(size * 4))
	dOut, _ := driver.Alloc(int64(size * 4))
	defer func() {
		_ = driver.Free(dIn)
		_ = driver.Free(dOut)
	}()

	_ = driver.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

	stream, _ := driver.CreateStream()
	defer func() { _ = driver.DestroyStream(stream) }()
	ctx := backend.DriverContext{Driver: driver, Stream: stream}

	if err := mathEng.Softmax(ctx, dIn, dOut, rows, cols, scale); err != nil {
		return err
	}
	_ = driver.SynchronizeDevice()

	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dOut)
	return testAssertDrift(hRef, hOut, 1e-4)
}

func testVerifySwiGLU(driver *metal.Driver, mathEng *MathEngine) error {
	numElements := 128
	hGate := make([]float32, numElements)
	hUp := make([]float32, numElements)
	hOut := make([]float32, numElements)

	r := rand.New(rand.NewSource(42))
	for i := 0; i < numElements; i++ {
		hGate[i] = r.Float32()
		hUp[i] = r.Float32()
	}

	hRef := make([]float32, numElements)
	for i := 0; i < numElements; i++ {
		g := float64(hGate[i])
		swish := g / (1.0 + math.Exp(-g))
		hRef[i] = float32(swish * float64(hUp[i]))
	}

	dGate, _ := driver.Alloc(int64(numElements * 4))
	dUp, _ := driver.Alloc(int64(numElements * 4))
	dOut, _ := driver.Alloc(int64(numElements * 4))
	defer func() {
		_ = driver.Free(dGate)
		_ = driver.Free(dUp)
		_ = driver.Free(dOut)
	}()

	_ = driver.MemcpyH2D(dGate, testFloat32ToBytes(hGate))
	_ = driver.MemcpyH2D(dUp, testFloat32ToBytes(hUp))

	stream, _ := driver.CreateStream()
	defer func() { _ = driver.DestroyStream(stream) }()
	ctx := backend.DriverContext{Driver: driver, Stream: stream}

	if err := mathEng.SwiGLU(ctx, dGate, dUp, dOut, numElements); err != nil {
		return err
	}
	_ = driver.SynchronizeDevice()

	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dOut)
	return testAssertDrift(hRef, hOut, 1e-4)
}

func testVerifyGELU(driver *metal.Driver, mathEng *MathEngine, isQuick bool) error {
	size := 64
	hIn := make([]float32, size)
	hOut := make([]float32, size)

	r := rand.New(rand.NewSource(42))
	for i := range hIn {
		hIn[i] = r.Float32()
	}

	hRef := make([]float32, size)
	for i, x := range hIn {
		if isQuick {
			hRef[i] = x / (1.0 + float32(math.Exp(float64(-1.702*x))))
		} else {
			hRef[i] = 0.5 * x * (1.0 + float32(math.Erf(float64(x*0.70710678118))))
		}
	}

	dIn, _ := driver.Alloc(int64(size * 4))
	dOut, _ := driver.Alloc(int64(size * 4))
	defer func() {
		_ = driver.Free(dIn)
		_ = driver.Free(dOut)
	}()

	_ = driver.MemcpyH2D(dIn, testFloat32ToBytes(hIn))

	stream, _ := driver.CreateStream()
	defer func() { _ = driver.DestroyStream(stream) }()
	ctx := backend.DriverContext{Driver: driver, Stream: stream}

	var err error
	if isQuick {
		err = mathEng.QuickGELU(ctx, dIn, dOut, size)
	} else {
		err = mathEng.GELU(ctx, dIn, dOut, size)
	}
	if err != nil {
		return err
	}
	_ = driver.SynchronizeDevice()

	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dOut)
	return testAssertDrift(hRef, hOut, 5e-4)
}

func testVerifyResidualAdd(driver *metal.Driver, mathEng *MathEngine) error {
	size := 128
	hAccum := make([]float32, size)
	hRes := make([]float32, size)
	hOut := make([]float32, size)

	r := rand.New(rand.NewSource(42))
	for i := 0; i < size; i++ {
		hAccum[i] = r.Float32()
		hRes[i] = r.Float32()
	}

	hRef := make([]float32, size)
	for i := 0; i < size; i++ {
		hRef[i] = hAccum[i] + hRes[i]
	}

	dAccum, _ := driver.Alloc(int64(size * 4))
	dRes, _ := driver.Alloc(int64(size * 4))
	defer func() {
		_ = driver.Free(dAccum)
		_ = driver.Free(dRes)
	}()

	_ = driver.MemcpyH2D(dAccum, testFloat32ToBytes(hAccum))
	_ = driver.MemcpyH2D(dRes, testFloat32ToBytes(hRes))

	stream, _ := driver.CreateStream()
	defer func() { _ = driver.DestroyStream(stream) }()
	ctx := backend.DriverContext{Driver: driver, Stream: stream}

	if err := mathEng.ResidualAdd(ctx, dAccum, dRes, size); err != nil {
		return err
	}
	_ = driver.SynchronizeDevice()

	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dAccum)
	return testAssertDrift(hRef, hOut, 1e-4)
}

func testVerifyDequantize(driver *metal.Driver, mathEng *MathEngine) error {
	numElements := 32
	hIn := make([]byte, 34)
	hIn[0], hIn[1] = 0x00, 0x3C
	for i := 0; i < 32; i++ {
		hIn[2+i] = byte(i)
	}

	dIn, _ := driver.Alloc(34)
	defer driver.Free(dIn)
	_ = driver.MemcpyH2D(dIn, hIn)

	dOut, _ := driver.Alloc(32 * 4)
	defer driver.Free(dOut)

	ctx := backend.DriverContext{Driver: driver}
	err := mathEng.Dequantize(ctx, dIn, dOut, numElements, backend.QUANT_Q_8_0)
	if err != nil {
		return err
	}

	hOut := make([]float32, 32)
	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dOut)

	if hOut[10] != 10.0 {
		return fmt.Errorf("Dequantize failed: expected hOut[10] to be 10.0, got %f", hOut[10])
	}

	hInFP8 := make([]byte, 16)
	for i := 0; i < 16; i++ {
		hInFP8[i] = 127
	}
	dInFP8, _ := driver.Alloc(16)
	defer driver.Free(dInFP8)
	_ = driver.MemcpyH2D(dInFP8, hInFP8)

	dOutFP8, _ := driver.Alloc(16 * 4)
	defer driver.Free(dOutFP8)

	err = mathEng.Dequantize(ctx, dInFP8, dOutFP8, 16, backend.QUANT_FP_8)
	if err != nil {
		return err
	}

	hOutFP8 := make([]float32, 16)
	_ = driver.MemcpyD2H(testFloat32ToBytes(hOutFP8), dOutFP8)
	if hOutFP8[0] < 0.99 {
		return fmt.Errorf("Dequantize FP8 failed: got %f", hOutFP8[0])
	}

	hInBF16 := []uint16{0x3F80, 0x4000, 0x4040, 0x4080}
	dInBF16, _ := driver.Alloc(int64(len(hInBF16) * 2))
	defer driver.Free(dInBF16)
	_ = driver.MemcpyH2D(dInBF16, unsafe.Slice((*byte)(unsafe.Pointer(&hInBF16[0])), len(hInBF16)*2))

	dOutBF16, _ := driver.Alloc(int64(len(hInBF16) * 4))
	defer driver.Free(dOutBF16)

	if err := mathEng.Dequantize(ctx, dInBF16, dOutBF16, len(hInBF16), backend.QUANT_BF_16); err != nil {
		return fmt.Errorf("Dequantize BF16 failed: %w", err)
	}

	hOutBF16 := make([]float32, len(hInBF16))
	_ = driver.MemcpyD2H(testFloat32ToBytes(hOutBF16), dOutBF16)
	if hOutBF16[0] != 1.0 || hOutBF16[1] != 2.0 || hOutBF16[2] != 3.0 || hOutBF16[3] != 4.0 {
		return fmt.Errorf("Dequantize BF16 wrong output: %v", hOutBF16)
	}

	hInFP16 := []uint16{0x3C00, 0x4000, 0x4200, 0x4400}
	dInFP16, _ := driver.Alloc(int64(len(hInFP16) * 2))
	defer driver.Free(dInFP16)
	_ = driver.MemcpyH2D(dInFP16, unsafe.Slice((*byte)(unsafe.Pointer(&hInFP16[0])), len(hInFP16)*2))

	dOutFP16, _ := driver.Alloc(int64(len(hInFP16) * 4))
	defer driver.Free(dOutFP16)

	if err := mathEng.Dequantize(ctx, dInFP16, dOutFP16, len(hInFP16), backend.QUANT_FP_16); err != nil {
		return fmt.Errorf("Dequantize FP16 failed: %w", err)
	}

	hOutFP16 := make([]float32, len(hInFP16))
	_ = driver.MemcpyD2H(testFloat32ToBytes(hOutFP16), dOutFP16)
	if hOutFP16[0] != 1.0 || hOutFP16[1] != 2.0 || hOutFP16[2] != 3.0 || hOutFP16[3] != 4.0 {
		return fmt.Errorf("Dequantize FP16 wrong output: %v", hOutFP16)
	}

	return nil
}

func testVerifyConv2DPadding(driver *metal.Driver, mathEng *MathEngine) error {
	batch, inChan, outChan, inH, inW := 1, 1, 1, 4, 4
	kH, kW, sH, sW, pH, pW := 3, 3, 1, 1, 1, 1

	hIn := make([]float32, batch*inChan*inH*inW)
	hW := make([]float32, outChan*inChan*kH*kW)
	for i := range hIn {
		hIn[i] = float32(i + 1)
	}
	for i := range hW {
		hW[i] = 1.0
	}

	outH := (inH-kH+2*pH)/sH + 1
	outW := (inW-kW+2*pW)/sW + 1
	hRef := make([]float32, batch*outChan*outH*outW)

	for b := 0; b < batch; b++ {
		for oc := 0; oc < outChan; oc++ {
			for oh := 0; oh < outH; oh++ {
				for ow := 0; ow < outW; ow++ {
					var val float32 = 0.0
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
								inIdx := ((b*inChan+ic)*inH+ih)*inW + iw
								wIdx := ((oc*inChan+ic)*kH+kh)*kW + kw
								val += hIn[inIdx] * hW[wIdx]
							}
						}
					}
					outIdx := ((b*outChan+oc)*outH+oh)*outW + ow
					hRef[outIdx] = val
				}
			}
		}
	}

	dIn, _ := driver.Alloc(int64(len(hIn) * 4))
	dW, _ := driver.Alloc(int64(len(hW) * 4))
	dOut, _ := driver.Alloc(int64(len(hRef) * 4))
	defer func() {
		_ = driver.Free(dIn)
		_ = driver.Free(dW)
		_ = driver.Free(dOut)
	}()

	_ = driver.MemcpyH2D(dIn, testFloat32ToBytes(hIn))
	_ = driver.MemcpyH2D(dW, testFloat32ToBytes(hW))

	stream, _ := driver.CreateStream()
	defer func() { _ = driver.DestroyStream(stream) }()
	ctx := backend.DriverContext{Driver: driver, Stream: stream}

	if err := mathEng.Conv2D(ctx, dIn, dW, nil, dOut, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW); err != nil {
		return err
	}
	_ = driver.SynchronizeDevice()

	hOut := make([]float32, len(hRef))
	_ = driver.MemcpyD2H(testFloat32ToBytes(hOut), dOut)
	return testAssertDrift(hRef, hOut, 1e-4)
}

func TestMathEngine_getZeroBias(t *testing.T) {
	t.Run("CachedZeroBuffer", func(t *testing.T) {

		d, eng, _ := newTestEngine(t)
		p := eng.getZeroBias(8)
		require.NotNil(t, p)
		assertClose(t, make([]float32, 8), readF32(t, d, p, 8), 0)
		assert.Equal(t, p, eng.getZeroBias(8), "second call must hit the cache")
		q := eng.getZeroBias(16)
		require.NotNil(t, q)
		assert.NotEqual(t, p, q)

	})
}

func TestNewMathEngine(t *testing.T) {
	t.Run("LoadsKernelLibrary", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		defer d.Close()
		eng, err := NewMathEngine(d)
		require.NoError(t, err)
		require.NotNil(t, eng)
		defer eng.Close()
		assert.NotEmpty(t, eng.kernels)
		assert.NotZero(t, eng.library)
		assert.NotNil(t, eng.loader)

	})
}

func TestMathEngine_initLoader(t *testing.T) {
	t.Run("Idempotent", func(t *testing.T) {

		_, eng, _ := newOwnedTestEngine(t)
		require.NoError(t, eng.initLoader())
		loader, lib := eng.loader, eng.library
		require.NotNil(t, loader)
		require.NoError(t, eng.initLoader())
		assert.Same(t, loader, eng.loader, "second init is a no-op")
		assert.Equal(t, lib, eng.library)
		assert.NotEmpty(t, eng.kernels)

	})
}

func TestMathEngine_getKernelPS(t *testing.T) {
	t.Run("ResolvesKnownAndUnknownKernels", func(t *testing.T) {

		_, eng, _ := newTestEngine(t)
		ps := eng.getKernelPS("add_kernel")
		assert.NotZero(t, ps)
		assert.Equal(t, ps, eng.getKernelPS("add_kernel"), "resolution is cached and stable")
		assert.Zero(t, eng.getKernelPS("this_kernel_does_not_exist_kernel"))

	})
	t.Run("NilOrUninitializedEngine", func(t *testing.T) {

		var eng *MathEngine
		assert.Zero(t, eng.getKernelPS("add_kernel"))
		assert.Zero(t, (&MathEngine{}).getKernelPS("add_kernel"))

	})
	t.Run("GemmMMAStandaloneQuantWeights", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()
		if err := mathEng.initLoader(); err != nil {
			require.Failf(t, "failed", "initLoader: %v", err)
		}
		ps := mathEng.getKernelPS("gemm_mma_kernel")
		if ps == 0 {
			require.Fail(t, "gemm_mma_kernel not in metallib")
		}

		const (
			inDim  = 256
			outDim = 128
			M      = 24
		)
		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		in := make([]float32, M*inDim)
		for i := range in {
			in[i] = float32((i%19)-9) * 0.04
		}
		dIn, _ := d.Alloc(int64(len(in) * 4))
		defer d.Free(dIn)
		_ = d.MemcpyH2D(dIn, testFloat32ToBytes(in))

		ref := func(wDeq []float32) []float32 {
			out := make([]float32, M*outDim)
			for m := 0; m < M; m++ {
				for r := 0; r < outDim; r++ {
					var s float32
					for k := 0; k < inDim; k++ {
						s += in[m*inDim+k] * wDeq[r*inDim+k]
					}
					out[m*outDim+r] = s
				}
			}
			return out
		}
		check := func(name string, quantType int, wBytes []byte, wDeq []float32) {
			dW, _ := d.Alloc(int64(len(wBytes)))
			dOut, _ := d.Alloc(int64(M * outDim * 4))
			defer d.Free(dW)
			defer d.Free(dOut)
			_ = d.MemcpyH2D(dW, wBytes)
			grid := [3]uint32{(outDim + 63) / 64, (M + 63) / 64, 1}
			args := []any{uint32(M), uint32(inDim), uint32(outDim), uint32(quantType)}
			if err := mathEng.loader.DispatchCompute(ps, grid, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dIn, dW, dOut}, args, mathEng.getQueue(ctx)); err != nil {
				require.Failf(t, "failed", "%s dispatch: %v", name, err)
			}
			_ = d.SynchronizeDevice()
			got := make([]float32, M*outDim)
			_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
			want := ref(wDeq)
			var dot, na, nb float64
			for i := range want {
				dot += float64(got[i]) * float64(want[i])
				na += float64(got[i]) * float64(got[i])
				nb += float64(want[i]) * float64(want[i])
			}
			cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
			if cos < 0.999 {
				require.Failf(t, "failed", "%s: cosine %g < 0.999 (got[:4]=%v want[:4]=%v)", name, cos, got[:4], want[:4])
			}
			t.Logf("✅ gemm_mma_standalone %s (M=%d): cosine %.6f", name, M, cos)
		}

		{
			nB := inDim / 32
			wB := make([]byte, outDim*nB*34)
			wD := make([]float32, outDim*inDim)
			for r := 0; r < outDim; r++ {
				for b := 0; b < nB; b++ {
					sc := f16ToF32(float16bits(0.01 * float32(1+((r+b)%9))))
					bp := r*nB*34 + b*34
					hs := float16bits(sc)
					wB[bp], wB[bp+1] = byte(hs), byte(hs>>8)
					for i := 0; i < 32; i++ {
						q := int8(((r*7 + b*3 + i*5) % 255) - 127)
						wB[bp+2+i] = byte(q)
						wD[r*inDim+b*32+i] = float32(q) * sc
					}
				}
			}
			check("q8_0", 3, wB, wD)
		}
		{
			nB := inDim / 32
			wB := make([]byte, outDim*nB*18)
			wD := make([]float32, outDim*inDim)
			for r := 0; r < outDim; r++ {
				for b := 0; b < nB; b++ {
					sc := f16ToF32(float16bits(0.02 * float32(1+((r*3+b)%6))))
					bp := r*nB*18 + b*18
					hs := float16bits(sc)
					wB[bp], wB[bp+1] = byte(hs), byte(hs>>8)
					for i := 0; i < 16; i++ {
						n0, n1 := (r+b+i)%16, (r*2+b*3+i)%16
						wB[bp+2+i] = byte(n0 | (n1 << 4))
						wD[r*inDim+b*32+i] = float32(n0-8) * sc
						wD[r*inDim+b*32+16+i] = float32(n1-8) * sc
					}
				}
			}
			check("q4_0", 7, wB, wD)
		}

	})
	t.Run("Q8_0GEMVKernels", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "failed to create metal math engine: %v", err)
		}
		defer mathEng.Close()
		if err := mathEng.initLoader(); err != nil {
			require.Failf(t, "failed", "initLoader: %v", err)
		}

		const (
			inDim  = 256
			outDim = 96
		)
		numBlocks := (inDim + 31) / 32
		rowBytes := numBlocks * 34

		wBytes := make([]byte, outDim*rowBytes)
		wDeq := make([]float32, outDim*inDim)
		for r := 0; r < outDim; r++ {
			for b := 0; b < numBlocks; b++ {
				scale := float32(0.01) * float32(1+((r*7+b*3)%11))
				hs := float16bits(scale)
				scale = f16ToF32(hs)
				bp := r*rowBytes + b*34
				wBytes[bp] = byte(hs & 0xff)
				wBytes[bp+1] = byte(hs >> 8)
				for i := 0; i < 32; i++ {
					k := b*32 + i
					if k >= inDim {
						break
					}
					q := int8(((r*13 + k*5 + 7) % 255) - 127)
					wBytes[bp+2+i] = byte(q)
					wDeq[r*inDim+k] = float32(q) * scale
				}
			}
		}

		ref := func(in []float32, M int) []float32 {
			out := make([]float32, M*outDim)
			for m := 0; m < M; m++ {
				for r := 0; r < outDim; r++ {
					var s float32
					for k := 0; k < inDim; k++ {
						s += in[m*inDim+k] * wDeq[r*inDim+k]
					}
					out[m*outDim+r] = s
				}
			}
			return out
		}

		dW, _ := d.Alloc(int64(len(wBytes)))
		defer d.Free(dW)
		_ = d.MemcpyH2D(dW, wBytes)

		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}

		check := func(name string, M int, extraArgs []any, grid, tg [3]uint32) {
			ps := mathEng.getKernelPS(name)
			if ps == 0 {
				require.Failf(t, "failed", "%s not found in metallib", name)
			}
			in := make([]float32, M*inDim)
			for i := range in {
				in[i] = float32((i%17)-8) * 0.05
			}
			dIn, _ := d.Alloc(int64(len(in) * 4))
			dOut, _ := d.Alloc(int64(M * outDim * 4))
			defer d.Free(dIn)
			defer d.Free(dOut)
			_ = d.MemcpyH2D(dIn, testFloat32ToBytes(in))
			args := append([]any{}, extraArgs...)
			if err := mathEng.loader.DispatchCompute(ps, grid, tg,
				[]backend.DevicePtr{dIn, dW, dOut}, args, mathEng.getQueue(ctx)); err != nil {
				require.Failf(t, "failed", "%s dispatch: %v", name, err)
			}
			_ = d.SynchronizeDevice()
			got := make([]float32, M*outDim)
			_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
			want := ref(in, M)
			var maxRel float64
			for i := range want {
				den := float64(want[i])
				if den < 0 {
					den = -den
				}
				if den < 1e-4 {
					den = 1e-4
				}
				rel := float64(got[i]-want[i]) / den
				if rel < 0 {
					rel = -rel
				}
				if rel > maxRel {
					maxRel = rel
				}
			}
			if maxRel > 2e-3 {
				require.Failf(t, "failed", "%s (M=%d): maxRel %g too high (got[:4]=%v want[:4]=%v)", name, M, maxRel, got[:4], want[:4])
			}
			t.Logf("✅ %s (M=%d): maxRel %.2e", name, M, maxRel)
		}

		groups := uint32(d.CoreCount())
		if groups == 0 {
			groups = 16
		}
		check("gemv_q8_0_kernel", 1,
			[]any{uint32(inDim), uint32(outDim)},
			[3]uint32{uint32(outDim+7) / 8, 1, 1}, [3]uint32{64, 1, 1})
		check("gemv_batched_q8_0_kernel", 4,
			[]any{uint32(4), uint32(inDim), uint32(outDim)},
			[3]uint32{uint32(outDim+3) / 4, 1, 1}, [3]uint32{64, 1, 1})

	})
	t.Run("Q4_0GEMVKernels", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()
		if err := mathEng.initLoader(); err != nil {
			require.Failf(t, "failed", "initLoader: %v", err)
		}

		const (
			inDim  = 256
			outDim = 96
		)
		numBlocks := (inDim + 31) / 32
		rowBytes := numBlocks * 18

		wBytes := make([]byte, outDim*rowBytes)
		wDeq := make([]float32, outDim*inDim)
		for r := 0; r < outDim; r++ {
			for b := 0; b < numBlocks; b++ {
				scale := f16ToF32(float16bits(float32(0.02) * float32(1+((r*5+b*2)%7))))
				bp := r*rowBytes + b*18
				hs := float16bits(scale)
				wBytes[bp] = byte(hs & 0xff)
				wBytes[bp+1] = byte(hs >> 8)
				for i := 0; i < 16; i++ {
					n0 := (r*3 + b*7 + i) % 16
					n1 := (r*11 + b*5 + i*3) % 16
					wBytes[bp+2+i] = byte(n0 | (n1 << 4))
					wDeq[r*inDim+b*32+i] = float32(n0-8) * scale
					wDeq[r*inDim+b*32+16+i] = float32(n1-8) * scale
				}
			}
		}

		ref := func(in []float32, M int) []float32 {
			out := make([]float32, M*outDim)
			for m := 0; m < M; m++ {
				for r := 0; r < outDim; r++ {
					var s float32
					for k := 0; k < inDim; k++ {
						s += in[m*inDim+k] * wDeq[r*inDim+k]
					}
					out[m*outDim+r] = s
				}
			}
			return out
		}

		dW, _ := d.Alloc(int64(len(wBytes)))
		defer d.Free(dW)
		_ = d.MemcpyH2D(dW, wBytes)
		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}
		groups := uint32(d.CoreCount())
		if groups == 0 {
			groups = 16
		}

		runShaped := func(name string, M int, args []any, grid, tg [3]uint32) {
			ps := mathEng.getKernelPS(name)
			if ps == 0 {
				require.Failf(t, "failed", "%s not in metallib", name)
			}
			in := make([]float32, M*inDim)
			for i := range in {
				in[i] = float32((i%13)-6) * 0.07
			}
			dIn, _ := d.Alloc(int64(len(in) * 4))
			dOut, _ := d.Alloc(int64(M * outDim * 4))
			defer d.Free(dIn)
			defer d.Free(dOut)
			_ = d.MemcpyH2D(dIn, testFloat32ToBytes(in))
			if err := mathEng.loader.DispatchCompute(ps, grid, tg,
				[]backend.DevicePtr{dIn, dW, dOut}, args, mathEng.getQueue(ctx)); err != nil {
				require.Failf(t, "failed", "%s dispatch: %v", name, err)
			}
			_ = d.SynchronizeDevice()
			got := make([]float32, M*outDim)
			_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
			want := ref(in, M)
			var maxRel float64
			for i := range want {
				den := float64(want[i])
				if den < 0 {
					den = -den
				}
				if den < 1e-4 {
					den = 1e-4
				}
				rel := float64(got[i]-want[i]) / den
				if rel < 0 {
					rel = -rel
				}
				if rel > maxRel {
					maxRel = rel
				}
			}
			if maxRel > 2e-3 {
				require.Failf(t, "failed", "%s (M=%d): maxRel %g (got[:4]=%v want[:4]=%v)", name, M, maxRel, got[:4], want[:4])
			}
			t.Logf("✅ %s (M=%d): maxRel %.2e", name, M, maxRel)
		}

		runShaped("gemv_q4_0_kernel", 1, []any{uint32(inDim), uint32(outDim)},
			[3]uint32{uint32(outDim+7) / 8, 1, 1}, [3]uint32{64, 1, 1})
		runShaped("gemv_batched_q4_0_kernel", 4, []any{uint32(4), uint32(inDim), uint32(outDim)},
			[3]uint32{uint32(outDim+3) / 4, 1, 1}, [3]uint32{64, 1, 1})

	})
	t.Run("Q5KGEMVKernels", func(t *testing.T) {

		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			t.Skip("Metal is not supported in this environment")
		}
		mathEng, err := NewMathEngine(d)
		if err != nil {
			require.Failf(t, "failed", "new metal math engine: %v", err)
		}
		defer mathEng.Close()
		if err := mathEng.initLoader(); err != nil {
			require.Failf(t, "failed", "initLoader: %v", err)
		}

		const (
			inDim  = 512
			outDim = 80
		)
		numSB := inDim / 256
		rowBytes := numSB * 176

		packScales := func(sc6, mn6 [8]byte) [12]byte {
			var s [12]byte
			for j := 0; j < 4; j++ {
				s[j] = sc6[j] & 0x3F
				s[j+4] = mn6[j] & 0x3F
				s[j] |= (sc6[j+4] & 0x30) << 2
				s[j+4] |= (mn6[j+4] & 0x30) << 2
				s[j+8] = (sc6[j+4] & 0x0F) | ((mn6[j+4] & 0x0F) << 4)
			}
			return s
		}

		wBytes := make([]byte, outDim*rowBytes)
		wDeq := make([]float32, outDim*inDim)
		for r := 0; r < outDim; r++ {
			for sb := 0; sb < numSB; sb++ {
				dv := f16ToF32(float16bits(0.03 * float32(1+((r+sb)%5))))
				mv := f16ToF32(float16bits(0.02 * float32(1+((r*2+sb)%4))))
				var sc6, mn6 [8]byte
				for j := 0; j < 8; j++ {
					sc6[j] = byte((r*3 + sb*5 + j*7) % 64)
					mn6[j] = byte((r*2 + sb*3 + j*11) % 64)
				}
				sp := packScales(sc6, mn6)
				base := r*rowBytes + sb*176
				hd := float16bits(dv)
				hm := float16bits(mv)
				wBytes[base] = byte(hd & 0xff)
				wBytes[base+1] = byte(hd >> 8)
				wBytes[base+2] = byte(hm & 0xff)
				wBytes[base+3] = byte(hm >> 8)
				copy(wBytes[base+4:base+16], sp[:])
				qh := wBytes[base+16 : base+48]
				qs := wBytes[base+48 : base+176]
				for lane := 0; lane < 32; lane++ {
					var hbyte byte
					for t := 0; t < 8; t++ {
						q5 := (r*7 + sb*13 + lane*3 + t*5) % 32
						lo := byte(q5 & 0x0F)
						hi := byte((q5 >> 4) & 1)
						qi := (t/2)*32 + lane
						if t%2 == 0 {
							qs[qi] = (qs[qi] &^ 0x0F) | lo
						} else {
							qs[qi] = (qs[qi] &^ 0xF0) | (lo << 4)
						}
						hbyte |= hi << uint(t)
						g := t
						sc := dv * float32(sc6[g])
						mn := mv * float32(mn6[g])
						wDeq[r*inDim+sb*256+t*32+lane] = float32(q5)*sc - mn
					}
					qh[lane] = hbyte
				}
			}
		}

		ref := func(in []float32, M int) []float32 {
			out := make([]float32, M*outDim)
			for m := 0; m < M; m++ {
				for r := 0; r < outDim; r++ {
					var s float32
					for k := 0; k < inDim; k++ {
						s += in[m*inDim+k] * wDeq[r*inDim+k]
					}
					out[m*outDim+r] = s
				}
			}
			return out
		}

		dW, _ := d.Alloc(int64(len(wBytes)))
		defer d.Free(dW)
		_ = d.MemcpyH2D(dW, wBytes)
		stream, _ := d.CreateStream()
		defer d.DestroyStream(stream)
		ctx := backend.DriverContext{Driver: d, Stream: stream}
		groups := uint32(d.CoreCount())
		if groups == 0 {
			groups = 16
		}

		run := func(name string, M int, args []any, grid, tg [3]uint32) {
			ps := mathEng.getKernelPS(name)
			if ps == 0 {
				require.Failf(t, "failed", "%s not in metallib", name)
			}
			in := make([]float32, M*inDim)
			for i := range in {
				in[i] = float32((i%11)-5) * 0.06
			}
			dIn, _ := d.Alloc(int64(len(in) * 4))
			dOut, _ := d.Alloc(int64(M * outDim * 4))
			defer d.Free(dIn)
			defer d.Free(dOut)
			_ = d.MemcpyH2D(dIn, testFloat32ToBytes(in))
			if err := mathEng.loader.DispatchCompute(ps, grid, tg,
				[]backend.DevicePtr{dIn, dW, dOut}, args, mathEng.getQueue(ctx)); err != nil {
				require.Failf(t, "failed", "%s dispatch: %v", name, err)
			}
			_ = d.SynchronizeDevice()
			got := make([]float32, M*outDim)
			_ = d.MemcpyD2H(testFloat32ToBytes(got), dOut)
			want := ref(in, M)
			var maxRel float64
			for i := range want {
				den := float64(want[i])
				if den < 0 {
					den = -den
				}
				if den < 1e-3 {
					den = 1e-3
				}
				rel := float64(got[i]-want[i]) / den
				if rel < 0 {
					rel = -rel
				}
				if rel > maxRel {
					maxRel = rel
				}
			}
			if maxRel > 3e-3 {
				require.Failf(t, "failed", "%s (M=%d): maxRel %g (got[:4]=%v want[:4]=%v)", name, M, maxRel, got[:4], want[:4])
			}
			t.Logf("✅ %s (M=%d): maxRel %.2e", name, M, maxRel)
		}

		run("gemv_q5_K_kernel", 1, []any{uint32(inDim), uint32(outDim)},
			[3]uint32{(outDim + 3) / 4, 1, 1}, [3]uint32{64, 1, 1})
		run("gemv_batched_q5_K_kernel", 4, []any{uint32(4), uint32(inDim), uint32(outDim)},
			[3]uint32{(outDim + 3) / 4, 1, 1}, [3]uint32{64, 1, 1})

	})
}

func TestMathEngine_Close(t *testing.T) {
	t.Run("ReleasesResources", func(t *testing.T) {

		d, eng, _ := newOwnedTestEngine(t)
		_ = d
		require.NoError(t, eng.Close())
		assert.Nil(t, eng.kernels)
		assert.Nil(t, eng.descriptors)
		assert.Zero(t, eng.library)
		assert.Nil(t, eng.zeroBiasCache)

	})
}

func TestMathEngine_getQueue(t *testing.T) {
	t.Run("ExplicitAndDefaultStream", func(t *testing.T) {

		_, eng, ctx := newTestEngine(t)
		assert.Equal(t, ctx.Stream, eng.getQueue(ctx), "an explicit stream is used as-is")
		def := eng.getQueue(backend.DriverContext{})
		require.NotNil(t, def, "a missing stream falls back to the default stream")
		assert.Equal(t, def, eng.getQueue(backend.DriverContext{}), "default stream is created once")

	})
}

func TestMathEngine_fallbackGemm(t *testing.T) {
	t.Run("SmallProduct", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		dA := devF32(t, d, []float32{1, 2, 3, 4})
		dB := devF32(t, d, []float32{5, 6, 7, 8})
		dC := devZeros(t, d, 4)
		require.NoError(t, eng.fallbackGemm(false, false, 2, 2, 2, 1.0, dA, 2, dB, 2, 0.0, dC, 2, ctx.Stream))
		assertClose(t, []float32{19, 22, 43, 50}, readF32(t, d, dC, 4), 1e-4)

	})
	t.Run("applies alpha and beta", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		dA := devF32(t, d, []float32{1, 2, 3, 4})
		dB := devF32(t, d, []float32{5, 6, 7, 8})
		dC := devF32(t, d, []float32{1, 1, 1, 1})
		require.NoError(t, eng.fallbackGemm(false, false, 2, 2, 2, 2.0, dA, 2, dB, 2, 0.5, dC, 2, ctx.Stream))
		assertClose(t, []float32{38.5, 44.5, 86.5, 100.5}, readF32(t, d, dC, 4), 1e-4)
	})
	t.Run("beta 0 does not read C", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		nan := float32(math.NaN())
		dA := devF32(t, d, []float32{1, 2, 3, 4})
		dB := devF32(t, d, []float32{5, 6, 7, 8})
		dC := devF32(t, d, []float32{nan, nan, nan, nan})
		require.NoError(t, eng.fallbackGemm(false, false, 2, 2, 2, 0.5, dA, 2, dB, 2, 0, dC, 2, ctx.Stream))
		assertClose(t, []float32{9.5, 11, 21.5, 25}, readF32(t, d, dC, 4), 1e-4)
	})
}

func TestMathEngine_gemmF32(t *testing.T) {
	t.Run("honours the transposes and row strides", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		// A^T stored as [K=2, M=2] with stride 3, B stored as [N=2, K=2] (transB).
		dA := devF32(t, d, []float32{1, 3, 0, 2, 4, 0})
		dB := devF32(t, d, []float32{5, 7, 6, 8})
		dC := devZeros(t, d, 4)
		require.NoError(t, eng.gemmF32(true, true, 2, 2, 2, dA, 3, dB, 2, dC, 2, ctx.Stream))
		require.NoError(t, d.SynchronizeDevice())
		assertClose(t, []float32{19, 22, 43, 50}, readF32(t, d, dC, 4), 1e-4)
	})
}

// q4KExperimentWeights returns outDim rows of well-formed Q4_K super-blocks: random quants and scales with d and dmin
// kept to small positive fp16 values, so the GEMV reference stays finite.
func q4KExperimentWeights(inDim, outDim int) []byte {
	w := make([]byte, outDim*((inDim+255)/256)*144)
	x := uint32(0x9E3779B9)
	next := func() uint32 {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		return x
	}
	for i := range w {
		w[i] = byte(next())
	}
	for off := 0; off < len(w); off += 144 {
		for _, at := range []int{off, off + 2} {
			r := next()
			binary.LittleEndian.PutUint16(w[at:], (uint16(12+(r%5))<<10)|(uint16(r>>8)&0x03FF))
		}
	}
	return w
}

// q4KGemvReference is the float64 Q4_K GEMV: out[r] = sum_k dequant(w[r][k]) * x[k].
func q4KGemvReference(w []byte, x []float32, inDim, outDim int) []float32 {
	numSB := (inDim + 255) / 256
	rowBytes := numSB * 144
	scaleMin := func(j int, sc []byte) (byte, byte) {
		if j < 4 {
			return sc[j] & 63, sc[j+4] & 63
		}
		return (sc[j+4] & 0x0F) | ((sc[j-4] >> 6) << 4), (sc[j+4] >> 4) | ((sc[j] >> 6) << 4)
	}
	out := make([]float32, outDim)
	for r := range out {
		row := w[r*rowBytes : (r+1)*rowBytes]
		var acc float64
		for ib := 0; ib < numSB; ib++ {
			sb := row[ib*144 : ib*144+144]
			d := float64(fp16.ToFloat32(binary.LittleEndian.Uint16(sb[0:2])))
			dmin := float64(fp16.ToFloat32(binary.LittleEndian.Uint16(sb[2:4])))
			scales, qs := sb[4:16], sb[16:144]
			for j := 0; j < 256 && ib*256+j < inDim; j++ {
				s, l := j/32, j%32
				sc, mn := scaleMin(s, scales)
				q := qs[(s/2)*32+l] & 0x0F
				if s%2 == 1 {
					q = qs[(s/2)*32+l] >> 4
				}
				acc += (float64(q)*d*float64(sc) - dmin*float64(mn)) * float64(x[ib*256+j])
			}
		}
		out[r] = float32(acc)
	}
	return out
}

// assertGemvMatches checks got against the float64 reference with fp32 accumulation error relative to the largest output.
func assertGemvMatches(t *testing.T, want, got []float32) {
	t.Helper()
	var maxAbs float64
	for _, v := range want {
		maxAbs = math.Max(maxAbs, math.Abs(float64(v)))
	}
	assertClose(t, want, got, maxAbs*3e-5+1e-5)
}

// q4KExperimentInput is a deterministic small-magnitude activation row.
func q4KExperimentInput(inDim int) []float32 {
	x := make([]float32, inDim)
	for i := range x {
		x[i] = 0.005 * float32((i%13)-6)
	}
	return x
}

func TestMathEngine_Q4KGEMVLlamaShapeExperiment(t *testing.T) {
	t.Run("ZeroWeightsGiveZeroOutput", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const inDim, outDim = 256, 4
		dA := devZeros(t, d, inDim)
		dB := devBytes(t, d, make([]byte, outDim*144))
		dC := devZeros(t, d, outDim)
		require.NoError(t, eng.Q4KGEMVLlamaShapeExperiment(ctx, dA, dB, dC, inDim, outDim))
		assertClose(t, make([]float32, outDim), readF32(t, d, dC, outDim), 1e-6)
	})

	for _, c := range []struct {
		name          string
		inDim, outDim int
	}{
		{"MatchesReference_small_64x512", 512, 64},
		{"MatchesReference_gate_10240x2560", 2560, 10240},
	} {
		t.Run(c.name, func(t *testing.T) {
			d, eng, ctx := newTestEngine(t)
			w, x := q4KExperimentWeights(c.inDim, c.outDim), q4KExperimentInput(c.inDim)
			dC := devZeros(t, d, c.outDim)
			require.NoError(t, eng.Q4KGEMVLlamaShapeExperiment(ctx, devF32(t, d, x), devBytes(t, d, w), dC, c.inDim, c.outDim))
			assertGemvMatches(t, q4KGemvReference(w, x, c.inDim, c.outDim), readF32(t, d, dC, c.outDim))
		})
	}
}

func TestMathEngine_Q4KGEMVResidualExperiment(t *testing.T) {
	t.Run("ZeroWeightsGiveZeroOutput", func(t *testing.T) {
		d, eng, ctx := newTestEngine(t)
		const inDim, outDim = 256, 4
		dA := devZeros(t, d, inDim)
		dB := devBytes(t, d, make([]byte, outDim*144))
		dC := devZeros(t, d, outDim)
		dRes := devZeros(t, d, outDim)
		require.NoError(t, eng.Q4KGEMVResidualExperiment(ctx, dA, dB, dC, dRes, inDim, outDim))
		assertClose(t, make([]float32, outDim), readF32(t, d, dC, outDim), 1e-6)
	})

	for _, c := range []struct {
		name          string
		inDim, outDim int
	}{
		{"MatchesReferencePlusResidual_small_64x512", 512, 64},
		{"MatchesReferencePlusResidual_gate_10240x2560", 2560, 10240},
	} {
		t.Run(c.name, func(t *testing.T) {
			d, eng, ctx := newTestEngine(t)
			w, x := q4KExperimentWeights(c.inDim, c.outDim), q4KExperimentInput(c.inDim)
			residual := make([]float32, c.outDim)
			for i := range residual {
				residual[i] = 0.25 * float32((i%9)-4)
			}
			dC := devZeros(t, d, c.outDim)
			require.NoError(t, eng.Q4KGEMVResidualExperiment(ctx, devF32(t, d, x), devBytes(t, d, w), dC, devF32(t, d, residual), c.inDim, c.outDim))
			want := q4KGemvReference(w, x, c.inDim, c.outDim)
			for i := range want {
				want[i] += residual[i]
			}
			assertGemvMatches(t, want, readF32(t, d, dC, c.outDim))
		})
	}
}

func TestFloat32ToBytes(t *testing.T) {
	t.Run("LittleEndianBytes", func(t *testing.T) {

		assert.Nil(t, float32ToBytes(nil))
		raw := float32ToBytes([]float32{1.0, -2.0})
		require.Len(t, raw, 8)
		assert.Equal(t, []byte{0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0xc0}, raw, "little-endian IEEE-754")

	})
}

func TestMathEngine_dispatch1D(t *testing.T) {
	t.Run("ElementwiseAdd", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 300
		a, b := ramp(n, 0.5), ramp(n, 0.25)
		want := make([]float32, n)
		for i := range want {
			want[i] = a[i] + b[i]
		}
		dA, dB, dC := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, n)
		ps := eng.getKernelPS("add_kernel")
		require.NotZero(t, ps)
		require.NoError(t, eng.dispatch1D(ctx, ps, n, []backend.DevicePtr{dA, dB, dC}, []any{int32(n)}))
		assertClose(t, want, readF32(t, d, dC, n), 1e-5)

	})
}

func TestMathEngine_dispatch2D(t *testing.T) {
	t.Run("BiasAdd", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const rows, cols = 5, 19
		in, bias := ramp(rows*cols, 0.5), ramp(cols, 0.25)
		want := make([]float32, rows*cols)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				want[r*cols+c] = in[r*cols+c] + bias[c]
			}
		}
		dIn, dBias, dOut := devF32(t, d, in), devF32(t, d, bias), devZeros(t, d, rows*cols)
		ps := eng.getKernelPS("bias_add_kernel")
		require.NotZero(t, ps)
		require.NoError(t, eng.dispatch2D(ctx, ps, rows, cols, []backend.DevicePtr{dIn, dBias, dOut}, []any{int32(rows), int32(cols)}))
		assertClose(t, want, readF32(t, d, dOut, rows*cols), 1e-5)

	})
}

func TestMathEngine_dispatch3D(t *testing.T) {
	t.Run("ElementwiseAdd", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 100
		a, b := ramp(n, 0.5), ramp(n, 0.25)
		want := make([]float32, n)
		for i := range want {
			want[i] = a[i] + b[i]
		}
		dA, dB, dC := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, n)
		ps := eng.getKernelPS("add_kernel")
		require.NotZero(t, ps)
		require.NoError(t, eng.dispatch3D(ctx, ps, n, 1, 1, []backend.DevicePtr{dA, dB, dC}, []any{int32(n)}))
		assertClose(t, want, readF32(t, d, dC, n), 1e-5)

	})
}

func TestMathEngine_SetManagedDispatch(t *testing.T) {
	t.Run("ToggleAroundDispatch", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 64
		a, b := ramp(n, 0.5), ramp(n, 0.25)
		want := make([]float32, n)
		for i := range want {
			want[i] = a[i] + b[i]
		}
		dA, dB, dC := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, n)
		assert.NotPanics(t, func() { eng.SetManagedDispatch(ctx, true) })
		require.NoError(t, eng.ElementwiseAdd(ctx, dA, dB, dC, n))
		eng.EncoderMemoryBarrier(ctx)
		assert.NotPanics(t, func() { eng.SetManagedDispatch(ctx, false) })
		require.NoError(t, d.SynchronizeDevice())
		assertClose(t, want, readF32(t, d, dC, n), 1e-5)

	})
}

func TestMathEngine_EncoderMemoryBarrier(t *testing.T) {
	t.Run("BetweenDispatches", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 64
		a := ramp(n, 0.5)
		want := make([]float32, n)
		for i := range want {
			want[i] = a[i] * 2
		}
		dA, dB, dC := devF32(t, d, a), devF32(t, d, a), devZeros(t, d, n)
		dD := devZeros(t, d, n)
		eng.SetManagedDispatch(ctx, true)
		defer eng.SetManagedDispatch(ctx, false)
		require.NoError(t, eng.ElementwiseAdd(ctx, dA, dB, dC, n))
		assert.NotPanics(t, func() { eng.EncoderMemoryBarrier(ctx) })
		require.NoError(t, eng.ElementwiseAdd(ctx, dC, dD, dD, n))
		assert.NotPanics(t, func() { eng.EncoderMemoryBarrier(ctx) })
		require.NoError(t, d.SynchronizeDevice())
		assertClose(t, want, readF32(t, d, dC, n), 1e-5)

	})
}

func TestMathEngine_SetGPUProfiling(t *testing.T) {
	t.Run("Toggle", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 64
		dA, dB, dC := devF32(t, d, ramp(n, 0.5)), devF32(t, d, ramp(n, 0.25)), devZeros(t, d, n)
		assert.NotPanics(t, func() { eng.SetGPUProfiling(ctx, true) })
		require.NoError(t, eng.ElementwiseAdd(ctx, dA, dB, dC, n))
		require.NoError(t, d.SynchronizeDevice())
		assert.NotPanics(t, func() { eng.SetGPUProfiling(ctx, false) })
		eng.DrainGPUTimings(ctx)

	})
}

func TestMathEngine_SetProfileLabel(t *testing.T) {
	t.Run("DoesNotPanic", func(t *testing.T) {

		_, eng, ctx := newTestEngine(t)
		assert.NotPanics(t, func() { eng.SetProfileLabel(ctx, "add") })
		assert.NotPanics(t, func() { eng.SetProfileLabel(ctx, "") })

	})
}

func TestMathEngine_DrainGPUTimings(t *testing.T) {
	t.Run("ClearsTimings", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 64
		dA, dB, dC := devF32(t, d, ramp(n, 0.5)), devF32(t, d, ramp(n, 0.25)), devZeros(t, d, n)
		eng.SetGPUProfiling(ctx, true)
		eng.SetProfileLabel(ctx, "add")
		require.NoError(t, eng.ElementwiseAdd(ctx, dA, dB, dC, n))
		require.NoError(t, d.SynchronizeDevice())
		timings := eng.DrainGPUTimings(ctx)
		eng.SetGPUProfiling(ctx, false)
		for _, tm := range timings {
			assert.GreaterOrEqual(t, tm.GPUSeconds, 0.0)
		}
		assert.Empty(t, eng.DrainGPUTimings(ctx), "draining clears the recorded timings")

	})
}

func TestMathEngine_DispatchRaw(t *testing.T) {
	t.Run("ByKernelName", func(t *testing.T) {

		d, eng, ctx := newTestEngine(t)
		const n = 517
		a, b := ramp(n, 0.5), ramp(n, 0.25)
		want := make([]float32, n)
		for i := range want {
			want[i] = a[i] + b[i]
		}
		dA, dB, dC := devF32(t, d, a), devF32(t, d, b), devZeros(t, d, n)
		t.Run("dispatches a library kernel by name", func(t *testing.T) {
			err := eng.DispatchRaw(ctx, "add_kernel",
				[3]uint32{uint32((n + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
				[]backend.DevicePtr{dA, dB, dC}, []any{int32(n)})
			require.NoError(t, err)
			assertClose(t, want, readF32(t, d, dC, n), 1e-5)
		})
		t.Run("unknown kernel is reported", func(t *testing.T) {
			err := eng.DispatchRaw(ctx, "definitely_not_a_real_kernel",
				[3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, []backend.DevicePtr{dA}, nil)
			assert.ErrorContains(t, err, "not found")
		})

	})
}

func TestMathEngine_PipelineInfo(t *testing.T) {
	t.Run("KnownAndUnknownKernel", func(t *testing.T) {

		_, eng, _ := newTestEngine(t)
		maxThreads, tgMem := eng.PipelineInfo("add_kernel")
		assert.Positive(t, maxThreads)
		assert.GreaterOrEqual(t, tgMem, 0)
		maxThreads, tgMem = eng.PipelineInfo("definitely_not_a_real_kernel")
		assert.Zero(t, maxThreads)
		assert.Zero(t, tgMem)

	})
}

func TestMathEngine_Module(t *testing.T) {
	t.Run("NotNil", func(t *testing.T) {

		_, eng, _ := newTestEngine(t)
		assert.NotNil(t, eng.Module())
		_ = eng.GetKernel("rmsnorm_kernel")

	})
}

// BenchmarkMathEngine_gemmF32 measures the fallback GEMM at an attention shape.
func BenchmarkMathEngine_gemmF32(b *testing.B) {
	d := metal.NewDriver()
	if err := d.Init(); err != nil {
		b.Skip("Metal is not supported in this environment")
	}
	mathEng, err := NewMathEngine(d)
	if err != nil {
		b.Fatalf("new metal math engine: %v", err)
	}
	defer mathEng.Close()

	stream, _ := d.CreateStream()
	defer d.DestroyStream(stream)

	m, n, k := 1024, 4096, 40
	hA := make([]float32, m*k)
	hB := make([]float32, n*k)
	for i := range hA {
		hA[i] = float32((i%13)-6) * 0.05
	}
	for i := range hB {
		hB[i] = float32((i%11)-5) * 0.05
	}
	dA, _ := d.Alloc(int64(len(hA) * 4))
	dB, _ := d.Alloc(int64(len(hB) * 4))
	dOut, _ := d.Alloc(int64(m * n * 4))
	defer d.Free(dA)
	defer d.Free(dB)
	defer d.Free(dOut)
	_ = d.MemcpyH2D(dA, testFloat32ToBytes(hA))
	_ = d.MemcpyH2D(dB, testFloat32ToBytes(hB))

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := mathEng.gemmF32(false, false, m, n, k, dA, k, dB, n, dOut, n, stream); err != nil {
			b.Fatalf("gemm_f32: %v", err)
		}
		_ = d.SynchronizeDevice()
	}
}
