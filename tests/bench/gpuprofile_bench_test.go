package bench

// Per-dispatch GPU timing of a chain, through the driver's own profiler.

import (
	"fmt"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// BenchmarkGPUProfilePerStage reports the GPU time of every dispatch of a
// chain, through the per-dispatch timing the driver offers, so a slow stage
// can be found without an external profiler.
func BenchmarkGPUProfilePerStage(b *testing.B) {
	h := harness.New(b)
	defer h.Close()
	_, ok := h.MathEng.(backend.GPUProfiler)
	require.Truef(b, ok, "%s offers no per-dispatch GPU timing", h.Driver.Name())
	const split = "off"

	b.Run("Q4K_GEMV_chain", func(b *testing.B) {
		profileChain(b, h, split, []chainOp{
			{inDim: 2560, outDim: 10240, reps: 8, batchM: 1},
			{inDim: 10240, outDim: 2560, reps: 8, batchM: 1},
			{inDim: 4096, outDim: 4096, reps: 16, batchM: 1},
		})
	})

	b.Run("Q4K_GEMM_prefill_chain", func(b *testing.B) {
		profileChain(b, h, split, []chainOp{
			{inDim: 2560, outDim: 8192, reps: 6, batchM: 15},
			{inDim: 8192, outDim: 2560, reps: 6, batchM: 15},
			{inDim: 4096, outDim: 4096, reps: 8, batchM: 15},
		})
	})

	b.Run("Q4K_GEMM_prefill_chain_M128", func(b *testing.B) {
		profileChain(b, h, split, []chainOp{
			{inDim: 2560, outDim: 8192, reps: 6, batchM: 128},
			{inDim: 8192, outDim: 2560, reps: 6, batchM: 128},
			{inDim: 4096, outDim: 4096, reps: 8, batchM: 128},
		})
	})
}

type chainOp struct {
	inDim, outDim, reps, batchM int
}

func profileChain(b *testing.B, h *harness.Harness, split string, ops []chainOp) {
	b.Helper()
	profiler, ok := h.MathEng.(backend.GPUProfiler)
	require.True(b, ok, "caller must check backend.GPUProfiler support before calling profileChain")

	var pool []byte
	type wref struct {
		off           uint64
		inDim, outDim int
		batchM        int
	}
	var refs []wref
	for _, op := range ops {
		for r := 0; r < op.reps; r++ {
			// Weight values are irrelevant to a timing profile: well-formed
			// (finite-scale) pseudo-random Q4_K blocks stream the same bytes.
			wb := make([]byte, fixtures.Q4KBytes(op.outDim, op.inDim))
			fixtures.FillPseudoRandomQ4K(wb)
			refs = append(refs, wref{off: uint64(len(pool)), inDim: op.inDim, outDim: op.outDim, batchM: op.batchM})
			pool = append(pool, wb...)
		}
	}
	dW := h.AllocAndUploadBytes(b, pool)
	defer h.Driver.Free(dW)

	maxDim := 0
	for _, op := range ops {
		if d := max(op.inDim, op.outDim) * max(op.batchM, 1); d > maxDim {
			maxDim = d
		}
	}
	offA, offB := uint64(0), uint64(maxDim)
	total := int(offB) + maxDim

	kb := gprogram.NewProgramBuilder()
	streamedByOpKind := map[string]float64{}
	for _, w := range refs {
		if w.batchM <= 1 {
			kb.Q4KGEMV(offA, w.off, offB, w.inDim, w.outDim)
		} else {
			kb.Q4KGEMM(offA, w.off, offB, w.batchM, w.inDim, w.outDim)
		}
		numSB := (w.inDim + 255) / 256
		streamedByOpKind[fmt.Sprintf("%dx%d", w.inDim, w.outDim)] += float64(w.outDim) * float64(numSB) * 144
	}
	prog, err := kb.Build()
	require.NoError(b, err)

	r := gengine.NewVMRunner(h.Driver, h.MathEng)
	defer r.Close()
	require.NoError(b, r.EnsureBuffers(total+64))

	seed := make([]float32, total)
	for i := range seed {
		seed[i] = 0.005 * float32((i%13)-6)
	}
	require.NoError(b, h.Driver.MemcpyH2D(r.ActivationPool().Offset(0, int64(total)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), total*4)))

	st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
	st.Pad[0] = uint32(total)

	groups := uint32(h.Driver.CoreCount())
	if groups < 1 {
		groups = 1
	}

	require.NoError(b, r.ExecutePlanned(h.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dW}, groups))
	require.NoError(b, h.Driver.CommitDeferred(h.Ctx.Stream))
	require.NoError(b, h.Driver.SynchronizeDevice())

	profiler.SetGPUProfiling(h.Ctx, true)
	require.NoError(b, r.ExecutePlanned(h.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dW}, groups))
	require.NoError(b, h.Driver.CommitDeferred(h.Ctx.Stream))
	require.NoError(b, h.Driver.SynchronizeDevice())
	timings := profiler.DrainGPUTimings(h.Ctx)
	profiler.SetGPUProfiling(h.Ctx, false)

	require.NotEmpty(b, timings, "no GPU timings captured — GPUStartTime/GPUEndTime unavailable?")

	var totalGPU float64
	b.Logf("%-58s %12s", "stage", "GPU us")
	b.Logf("%s", "-------------------------------------------------------------------------")
	for _, tm := range timings {
		totalGPU += tm.GPUSeconds
		b.Logf("%-58s %12.1f", tm.Label, tm.GPUSeconds*1e6)
	}
	b.Logf("%s", "-------------------------------------------------------------------------")
	b.Logf("%-58s %12.1f", "TOTAL", totalGPU*1e6)

	var streamed float64
	for _, s := range streamedByOpKind {
		streamed += s
	}
	if totalGPU > 0 {
		b.Logf("streamed %.1f MB of Q4_K weights in %.3f ms GPU  =>  %.1f GB/s",
			streamed/1e6, totalGPU*1e3, streamed/totalGPU/1e9)
	}
}
