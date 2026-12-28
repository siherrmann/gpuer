// Package harness is the GPU test environment shared by the kernel-correctness
// tests (tests/shaders) and the benchmarks/probes (tests/bench): backend
// selection, device-buffer helpers, the PyTorch reference runner (torchref container) and the raw
// ICB harness. It contains no tests itself.
package harness

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/membytes"
	"github.com/siherrmann/gpuer/tests/torchref"
)

const (
	// DefaultCosineSimilarity is the minimum cosine similarity a kernel output
	// must reach against its reference to count as matching.
	DefaultCosineSimilarity float64 = 0.999999
)

// Harness is backend-agnostic — it drives whichever real GPU
// backend (Metal, ROCm, CUDA) gpuer.DetectPlatform() resolves to on the
// machine running the tests, entirely through the generic
// backend.GPUDriver/backend.MathEngine interfaces. This is what lets the
// same correctness tests verify newly-ported ROCm/CUDA kernels against
// exactly the tests Metal has always run, instead of a separate duplicated
// suite per backend; platform/doc_test.go lists what a platform
// deliberately lacks.
type Harness struct {
	Driver  backend.GPUDriver
	MathEng backend.MathEngine
	Ctx     backend.DriverContext

	gp *gpuer.Gpuer
}

// New creates a Harness on the backend gpuer.DetectPlatform resolves to and
// skips t when the machine has no GPU (Metal, CUDA or ROCm) and fails it when
// the detected backend does not start. Callers must defer Close.
func New(t testing.TB) *Harness {
	t.Helper()
	platform := gpuer.DetectPlatform()
	if platform == gpuer.PLATFORM_CPU {
		t.Skip("no GPU backend (Metal/CUDA/ROCm) available in this environment")
	}

	// The platform was detected, so a failing New (a shader that does not
	// compile, a missing kernel) is a defect, not a missing capability.
	gp, err := gpuer.New(platform)
	require.NoError(t, err, "%s backend failed to start", platform)

	stream, err := gp.Driver.CreateStream()
	require.NoError(t, err, "failed to create stream")

	return &Harness{
		Driver:  gp.Driver,
		MathEng: gp.Engine,
		Ctx:     backend.DriverContext{Driver: gp.Driver, Stream: stream},
		gp:      gp,
	}
}

// Close destroys the stream and releases the GPU handle.
func (h *Harness) Close() {
	if h.Ctx.Stream != nil {
		_ = h.Driver.DestroyStream(h.Ctx.Stream)
	}
	if h.gp != nil {
		_ = h.gp.Close()
		h.gp = nil
	}
}

// AllocAndUploadFloats allocates a device buffer and uploads data to it.
func (h *Harness) AllocAndUploadFloats(t testing.TB, data []float32) backend.DevicePtr {
	ptr, err := h.Driver.Alloc(int64(len(data) * 4))
	require.NoError(t, err)
	byteSlice := membytes.Of(data)
	err = h.Driver.MemcpyH2D(ptr, byteSlice)
	require.NoError(t, err)
	return ptr
}

// AllocAndUploadBytes allocates a device buffer and uploads data to it.
func (h *Harness) AllocAndUploadBytes(t testing.TB, data []byte) backend.DevicePtr {
	ptr, err := h.Driver.Alloc(int64(len(data)))
	require.NoError(t, err)
	err = h.Driver.MemcpyH2D(ptr, data)
	require.NoError(t, err)
	return ptr
}

// AllocDevice allocates an uninitialised device buffer of sizeBytes.
func (h *Harness) AllocDevice(t testing.TB, sizeBytes int64) backend.DevicePtr {
	ptr, err := h.Driver.Alloc(sizeBytes)
	require.NoError(t, err)
	return ptr
}

// DownloadFloats reads count float32 values back from ptr.
func (h *Harness) DownloadFloats(t testing.TB, ptr backend.DevicePtr, count int) []float32 {
	out := make([]float32, count)
	byteSlice := membytes.Of(out)[:count*4]
	err := h.Driver.MemcpyD2H(byteSlice, ptr)
	require.NoError(t, err)
	return out
}

// CopyDevice copies sizeBytes from src to dst on the device.
func (h *Harness) CopyDevice(t testing.TB, dst, src backend.DevicePtr, sizeBytes int64) {
	err := h.Driver.MemcpyD2D(dst, 0, src, 0, sizeBytes)
	require.NoError(t, err)
}

// Synchronize commits deferred work and waits for the device.
func (h *Harness) Synchronize(t testing.TB) {
	err := h.Driver.CommitDeferred(h.Ctx.Stream)
	require.NoError(t, err)
	err = h.Driver.SynchronizeDevice()
	require.NoError(t, err)
}

// GenerateRandomFloats returns count deterministic uniform values in
// [minVal, maxVal) for the given seed.
func GenerateRandomFloats(seed int64, count int, minVal, maxVal float32) []float32 {
	rng := rand.New(rand.NewSource(seed)) // #nosec G404 -- seeded so that a run can be repeated, not security
	res := make([]float32, count)
	span := maxVal - minVal
	for i := range res {
		res[i] = minVal + rng.Float32()*span
	}
	return res
}

// RunPyTorchReference runs pyScript with the named inputs preloaded as torch
// tensors (float32, int32 or uint8 slices) and returns the float32 values of
// the script variable result. It uses a 10 s timeout.
func RunPyTorchReference(t *testing.T, pyScript string, inputs map[string]any) []float32 {
	return RunPyTorchReferenceWithTimeout(t, pyScript, inputs, 10*time.Second)
}

// RunPyTorchReferenceWithTimeout is RunPyTorchReference with an explicit timeout.
//
// The script runs inside the torchref container (the only place Python runs; t is skipped
// when no Docker daemon is reachable). float32 inputs cross as torchref tensors, int32 and
// uint8 inputs as raw blobs. The container call has its own fixed 5 minute limit, so timeout
// only bounds how long the caller expects the reference to take and is not enforced separately.
func RunPyTorchReferenceWithTimeout(t *testing.T, pyScript string, inputs map[string]any, timeout time.Duration) []float32 {
	_ = timeout
	env := torchref.Shared(t)

	tensors := map[string]torchref.Tensor{}
	blobs := map[string][]byte{}
	var inputLoaders string
	for name, val := range inputs {
		switch v := val.(type) {
		case []float32:
			tensors[name] = torchref.T(v, len(v))
			inputLoaders += fmt.Sprintf("%s = torch.from_numpy(_T[%q].copy())\n", name, name)
		case []int32:
			b := make([]byte, 4*len(v))
			for i, x := range v {
				binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
			}
			blobs[name] = b
			inputLoaders += fmt.Sprintf("%s = torch.from_numpy(_B[%q].view(np.int32).copy())\n", name, name)
		case []byte:
			blobs[name] = v
			inputLoaders += fmt.Sprintf("%s = torch.from_numpy(_B[%q].copy())\n", name, name)
		default:
			t.Fatalf("unsupported input type for %s: %T", name, val)
		}
	}

	fullScript := fmt.Sprintf(`
import numpy as np, torch
import protocol
_T, _P, _B = protocol.load()
%s
%s
protocol.save(result=np.array(result, dtype=np.float32))
`, inputLoaders, pyScript)

	res := env.RunWithBlobs(t, fullScript, nil, tensors, blobs)
	out, ok := res["result"]
	if !ok {
		t.Fatalf("PyTorch reference produced no result tensor")
	}
	return out.Data
}

// AssertCosineSimilarity requires actual and expected to have equal length and
// a cosine similarity of at least minCosSim.
func AssertCosineSimilarity(t *testing.T, actual, expected []float32, minCosSim float64) {
	require.Equal(t, len(expected), len(actual), "slice length mismatch")
	var dot, sumA, sumB float64
	for i := range actual {
		a := float64(actual[i])
		b := float64(expected[i])
		dot += a * b
		sumA += a * a
		sumB += b * b
	}
	require.True(t, sumA > 0, "actual norm is 0")
	require.True(t, sumB > 0, "expected norm is 0")
	cosSim := dot / (math.Sqrt(sumA) * math.Sqrt(sumB))
	require.GreaterOrEqual(t, cosSim, minCosSim, fmt.Sprintf("Cosine similarity %.8f is less than threshold %.8f", cosSim, minCosSim))
}

// DownloadInts reads count int32 values back from ptr.
func (h *Harness) DownloadInts(t testing.TB, ptr backend.DevicePtr, count int) []int32 {
	t.Helper()
	out := make([]int32, count)
	err := h.Driver.MemcpyD2H(membytes.Of(out)[:count*4], ptr)
	require.NoError(t, err)
	return out
}
