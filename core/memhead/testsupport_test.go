package memhead

import (
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"
)

// testDim, testVocab and testDp keep the fixtures small enough to run on the
// CPU backend in milliseconds while still exercising every path.
const (
	testDim   = 8
	testVocab = 32
	testDp    = 16
)

// newHead is an empty head on the CPU backend, closed at test end, with the
// driver context its device calls take.
func newHead(t *testing.T, cfg Config) (*TwoScale, backend.DriverContext) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	t.Cleanup(func() { _ = d.Close() })
	e := cpumath.NewMathEngine(d)
	stream, err := d.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = d.DestroyStream(stream) })

	if cfg.Dim == 0 {
		cfg.Dim = testDim
	}
	if cfg.Vocab == 0 {
		cfg.Vocab = testVocab
	}
	if cfg.Dp == 0 {
		cfg.Dp = testDp
	}
	h, err := New(d, e, cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = h.Close() })
	return h, backend.DriverContext{Driver: d, Stream: stream}
}

// randRows is n deterministic pseudo-random rows of testDim elements.
func randRows(seed int64, n int) []float32 {
	r := rand.New(rand.NewSource(seed))
	out := make([]float32, n*testDim)
	for i := range out {
		out[i] = float32(r.NormFloat64())
	}
	return out
}

// batch uploads rows as a write batch with the given tokens.
func batch(t *testing.T, h *TwoScale, rows []float32, tokens []int32) backend.MemHeadBatch {
	t.Helper()
	keys, err := h.up(rows)
	require.NoError(t, err)
	t.Cleanup(func() { _ = h.drv.Free(keys) })
	return backend.MemHeadBatch{Keys: keys, Tokens: tokens, N: len(tokens)}
}

// tokens is n tokens cycling through the vocabulary, so several places share a
// token and the dictionary gets more than one entry.
func tokens(n int) []int32 {
	out := make([]int32, n)
	for i := range out {
		out[i] = int32(i % 5)
	}
	return out
}

// written is a head holding one tag of n places, with its centring vector
// fixed by that write.
func written(t *testing.T, n int, cfg Config) (*TwoScale, backend.DriverContext) {
	t.Helper()
	h, ctx := newHead(t, cfg)
	require.NoError(t, h.Write(ctx, batch(t, h, randRows(1, n), tokens(n)), 7, 1))
	return h, ctx
}

// unitRows downloads n rows of d elements and reports their Euclidean norms.
func unitRows(t *testing.T, h *TwoScale, ctx backend.DriverContext, p backend.DevicePtr, n int) []float64 {
	t.Helper()
	got, err := h.down(ctx, p, n*h.d)
	require.NoError(t, err)
	norms := make([]float64, n)
	for r := 0; r < n; r++ {
		var s float64
		for i := 0; i < h.d; i++ {
			v := float64(got[r*h.d+i])
			s += v * v
		}
		norms[r] = math.Sqrt(s)
	}
	return norms
}
