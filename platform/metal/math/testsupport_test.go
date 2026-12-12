//go:build metal || darwin

package math

import (
	"encoding/binary"
	"math"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
)

var (
	sharedEnvOnce   sync.Once
	sharedEnvDriver *metal.Driver
	sharedEnvEngine *MathEngine
	sharedEnvSkip   string
	sharedEnvErr    error
)

// newTestEngine returns the shared Metal driver and engine with a fresh context; skips without a device and never closes the engine.
func newTestEngine(t *testing.T) (*metal.Driver, *MathEngine, backend.DriverContext) {
	t.Helper()
	sharedEnvOnce.Do(func() {
		d := metal.NewDriver()
		if err := d.Init(); err != nil {
			sharedEnvSkip = "Metal is not supported in this environment"
			return
		}
		eng, err := NewMathEngine(d)
		if err != nil {
			sharedEnvErr = err
			return
		}
		sharedEnvDriver = d
		sharedEnvEngine = eng
	})
	if sharedEnvSkip != "" {
		t.Skip(sharedEnvSkip)
	}
	require.NoError(t, sharedEnvErr)
	stream, err := sharedEnvDriver.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = sharedEnvDriver.DestroyStream(stream) })
	return sharedEnvDriver, sharedEnvEngine, backend.DriverContext{Driver: sharedEnvDriver, Stream: stream}
}

// newOwnedTestEngine returns a private driver and engine the test may mutate and close.
func newOwnedTestEngine(t *testing.T) (*metal.Driver, *MathEngine, backend.DriverContext) {
	t.Helper()
	d := metal.NewDriver()
	if err := d.Init(); err != nil {
		t.Skip("Metal is not supported in this environment")
	}
	eng, err := NewMathEngine(d)
	require.NoError(t, err)
	stream, err := d.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() {
		_ = d.DestroyStream(stream)
		_ = eng.Close()
		_ = d.Close()
	})
	return d, eng, backend.DriverContext{Driver: d, Stream: stream}
}

// devF32 uploads data to a new device buffer that is freed when the test ends.
func devF32(t *testing.T, d *metal.Driver, data []float32) backend.DevicePtr {
	t.Helper()
	n := len(data)
	if n == 0 {
		n = 1
	}
	ptr, err := d.Alloc(int64(n * 4))
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(ptr) })
	if len(data) > 0 {
		require.NoError(t, d.MemcpyH2D(ptr, testFloat32ToBytes(data)))
	}
	return ptr
}

// devZeros allocates a zero-filled device buffer of n float32 values.
func devZeros(t *testing.T, d *metal.Driver, n int) backend.DevicePtr {
	t.Helper()
	return devF32(t, d, make([]float32, n))
}

// devBytes allocates a device buffer holding raw bytes (e.g. quantized weights).
func devBytes(t *testing.T, d *metal.Driver, raw []byte) backend.DevicePtr {
	t.Helper()
	ptr, err := d.Alloc(int64(len(raw)))
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.Free(ptr) })
	require.NoError(t, d.MemcpyH2D(ptr, raw))
	return ptr
}

// readF32 synchronizes the device and reads n float32 values back.
func readF32(t *testing.T, d *metal.Driver, ptr backend.DevicePtr, n int) []float32 {
	t.Helper()
	require.NoError(t, d.SynchronizeDevice())
	out := make([]float32, n)
	require.NoError(t, d.MemcpyD2H(testFloat32ToBytes(out), ptr))
	return out
}

// assertClose checks got against want within an absolute tolerance.
func assertClose(t *testing.T, want, got []float32, eps float64) {
	t.Helper()
	require.Len(t, got, len(want))
	for i := range want {
		assert.InDelta(t, float64(want[i]), float64(got[i]), eps, "index %d", i)
	}
}

// ramp returns n deterministic, mixed-sign test values.
func ramp(n int, scale float32) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = float32((i%13)-6) * scale
	}
	return out
}

// checkUnary runs a one-input/one-output element-wise op on the shared engine and compares it with want.
func checkUnary(t *testing.T, apply func(e *MathEngine, ctx backend.DriverContext, in, out backend.DevicePtr, n int) error, in, want []float32, eps float64) {
	t.Helper()
	d, eng, ctx := newTestEngine(t)
	dIn := devF32(t, d, in)
	dOut := devZeros(t, d, len(in))
	require.NoError(t, apply(eng, ctx, dIn, dOut, len(in)))
	assertClose(t, want, readF32(t, d, dOut, len(in)), eps)
}

// cachedAttentionOracle is a float64 reference for one query row: q [nHeads,headDim], kv [capacity,nHeads,headDim], keys [windowStart,validLen).
func cachedAttentionOracle(q, k, v []float32, nHeads, headDim, windowStart, validLen int, scale float32) []float32 {
	out := make([]float32, nHeads*headDim)
	for h := 0; h < nHeads; h++ {
		n := validLen - windowStart
		scores := make([]float64, n)
		maxS := math.Inf(-1)
		for p := windowStart; p < validLen; p++ {
			var dot float64
			for i := 0; i < headDim; i++ {
				dot += float64(q[h*headDim+i]) * float64(k[(p*nHeads+h)*headDim+i])
			}
			s := dot * float64(scale)
			scores[p-windowStart] = s
			if s > maxS {
				maxS = s
			}
		}
		var sum float64
		for i := range scores {
			scores[i] = math.Exp(scores[i] - maxS)
			sum += scores[i]
		}
		for i := 0; i < headDim; i++ {
			var acc float64
			for p := windowStart; p < validLen; p++ {
				acc += scores[p-windowStart] / sum * float64(v[(p*nHeads+h)*headDim+i])
			}
			out[h*headDim+i] = float32(acc)
		}
	}
	return out
}

// devI32 uploads int32 data to a new device buffer that is freed when the test ends.
func devI32(t *testing.T, d *metal.Driver, data []int32) backend.DevicePtr {
	t.Helper()
	raw := make([]byte, 4*max(len(data), 1))
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[4*i:], uint32(v))
	}
	return devBytes(t, d, raw)
}

// devI64 uploads int64 data to a new device buffer that is freed when the test ends.
func devI64(t *testing.T, d *metal.Driver, data []int64) backend.DevicePtr {
	t.Helper()
	raw := make([]byte, 8*max(len(data), 1))
	for i, v := range data {
		binary.LittleEndian.PutUint64(raw[8*i:], uint64(v))
	}
	return devBytes(t, d, raw)
}

// devF16 uploads data converted to IEEE half precision.
func devF16(t *testing.T, d *metal.Driver, data []float32) backend.DevicePtr {
	t.Helper()
	raw := make([]byte, 2*max(len(data), 1))
	for i, v := range data {
		binary.LittleEndian.PutUint16(raw[2*i:], float16bits(v))
	}
	return devBytes(t, d, raw)
}

// readI32 synchronizes the device and reads n int32 values back.
func readI32(t *testing.T, d *metal.Driver, ptr backend.DevicePtr, n int) []int32 {
	t.Helper()
	require.NoError(t, d.SynchronizeDevice())
	raw := make([]byte, 4*n)
	require.NoError(t, d.MemcpyD2H(raw, ptr))
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out
}

// readF16 synchronizes the device and reads n half-precision values back as float32.
func readF16(t *testing.T, d *metal.Driver, ptr backend.DevicePtr, n int) []float32 {
	t.Helper()
	require.NoError(t, d.SynchronizeDevice())
	raw := make([]byte, 2*n)
	require.NoError(t, d.MemcpyD2H(raw, ptr))
	out := make([]float32, n)
	for i := range out {
		out[i] = f16ToF32(binary.LittleEndian.Uint16(raw[2*i:]))
	}
	return out
}
