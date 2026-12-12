// Package bench holds the benchmarks and the GPU profiler probes of the
// kernels and of the command buffer machinery. Nothing here runs under a plain
// `go test`; a benchmark runs with -bench.
package bench

// Weight-bandwidth benchmarks for the GEMV kernels. Gemma-4 E4B
// decode is bounded by how fast the GPU streams the ~2.3 GB Q4_K weight set per
// token, so these build ONE VM program containing many GEMV ops over a
// large distinct-weight pool (so every op touches fresh DRAM, not L2), dispatch
// it ONCE, and report sustained EFFECTIVE BANDWIDTH (GB/s) plus a projected
// decode tok/s. Building one big program per dispatch is what keeps the fixed
// dispatch/sync cost from dominating the measurement (the real runner also does
// a single dispatch for the whole 42-layer decode step).
//
//   go test ./tests/bench/ -run x -bench Benchmark_GEMV
//
// M2 Pro (16-core) STC peak ~200 GB/s => ~87 tok/s ceiling for E4B decode.
//
// benchGroups/benchHarness/newBenchHarness/(*harness.Raw).close moved to
// benchHarness_test.go (no build tag — genericized to backend.GPUDriver/
// backend.MathEngine so this file's benchmarks run against whichever
// backend is active, not just Metal). The two benchmarks that call
// Metal-only MathEngine methods (PipelineInfo, Q4KGEMVLlamaShapeExperiment)
// moved to metalOnlyBench_test.go, which keeps the metal||darwin tag.

import (
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// benchGEMVChain measures a chain of reps q4_K GEMV dispatches of this shape
// in one command buffer, the decode pattern of a transformer layer.
func benchGEMVChain(b *testing.B, inDim, outDim, reps int) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	groups := harness.Groups(bh.D)

	oneW := fixtures.Q4KBytes(outDim, inDim)
	pool := make([]byte, oneW*int64(reps))
	fixtures.FillPseudoRandom(pool)
	dW, err := bh.D.Alloc(int64(len(pool)))
	require.NoError(b, err)
	defer bh.D.Free(dW)
	require.NoError(b, bh.D.MemcpyH2D(dW, pool))

	offA := uint64(0)
	offB := uint64(maxi(inDim, outDim))
	total := int(offB) + maxi(inDim, outDim)

	kb := gprogram.NewProgramBuilder()
	for r := 0; r < reps; r++ {
		wOff := uint64(int64(r) * oneW)
		in, out := offA, offB
		if r%2 == 1 {
			in, out = offB, offA
		}
		if inDim != outDim {
			in = offA
			out = offB
		}
		kb.Q4KGEMV(in, wOff, out, inDim, outDim)
	}
	prog, err := kb.Build()
	require.NoError(b, err)
	require.NoError(b, bh.RT.EnsureBuffers(total+64))

	seed := make([]float32, total)
	for i := range seed {
		seed[i] = 0.005 * float32((i%13)-6)
	}
	require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(total)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), total*4)))

	st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
	st.Pad[0] = uint32(total)
	run := func() {
		require.NoError(b, bh.RT.ExecutePlanned(bh.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dW}, groups))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	run()

	streamed := float64(oneW) * float64(reps)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	gbps := streamed / spi / 1e9
	projTokS := gbps * 1e9 / 2.3e9
	b.ReportMetric(gbps, "GB/s")
	b.ReportMetric(projTokS, "proj-tok/s")
	b.ReportMetric(float64(groups), "groups")
}

func maxi(a, b int) int {
	if a > b {
		return a
	}
	return b
}

// The MLP projections of a 2560-wide model.
func Benchmark_GEMV_gate_2560x10240(b *testing.B) { benchGEMVChain(b, 2560, 10240, 40) }
func Benchmark_GEMV_down_10240x2560(b *testing.B) { benchGEMVChain(b, 10240, 2560, 40) }
func Benchmark_GEMV_wide_4096x4096(b *testing.B)  { benchGEMVChain(b, 4096, 4096, 96) }

// The attention projections of the same model, where the chains are longer
// and each GEMV is smaller.
func Benchmark_GEMV_q_2560x2048(b *testing.B)  { benchGEMVChain(b, 2560, 2048, 150) }
func Benchmark_GEMV_kv_2560x512(b *testing.B)  { benchGEMVChain(b, 2560, 512, 600) }
func Benchmark_GEMV_wo_2048x2560(b *testing.B) { benchGEMVChain(b, 2048, 2560, 150) }

// benchFlashDecodeChain measures a chain of reps flash decode dispatches over
// a cache filled to tokenPos.
func benchFlashDecodeChain(b *testing.B, nHeads, nKVHeads, headDim, windowSize, tokenPos, reps int) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	groups := harness.Groups(bh.D)

	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	qDim := nHeads * headDim
	kvDim := nKVHeads * headDim
	maxSeqLen := windowSize
	if maxSeqLen < tokenPos+1 {
		maxSeqLen = tokenPos + 1
	}
	kPlane := nKVHeads * maxSeqLen * headDim

	dKV, err := bh.D.Alloc(int64(reps) * int64(2*kPlane) * 4)
	require.NoError(b, err)
	defer bh.D.Free(dKV)
	kvSeed := make([]byte, int64(reps)*int64(2*kPlane)*4)
	fixtures.FillPseudoRandom(kvSeed)
	require.NoError(b, bh.D.MemcpyH2D(dKV, kvSeed))

	offQ := uint64(0)
	offOut := uint64(qDim)
	offScratch := offOut + uint64(qDim)
	scratchFloats := nHeads * 16 * (headDim + 2)
	total := int(offScratch) + scratchFloats

	kb := gprogram.NewProgramBuilder()
	for r := 0; r < reps; r++ {
		kb.FlashAttentionBatchedDecodeSplit(offQ, uint64(r*2*kPlane), uint64(r*2*kPlane+kPlane), offOut, offScratch, 1, nHeads, nKVHeads, headDim, scale, 0.0, windowSize)
	}
	prog, err := kb.Build()
	require.NoError(b, err)
	require.NoError(b, bh.RT.EnsureBuffers(total+64))

	seed := make([]float32, qDim)
	for i := range seed {
		seed[i] = 0.01 * float32((i%13)-6)
	}
	require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(qDim)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), qDim*4)))

	st := gprogram.VMRuntimeState{TokenPos: int32(tokenPos), MaxSeqLen: int32(maxSeqLen), ActiveBatchSize: 1}
	st.Pad[0] = uint32(total)
	run := func() {
		require.NoError(b, bh.RT.ExecutePlanned(bh.Ctx, prog, st, total+64, gengine.VMBuffers{KV: dKV}, groups))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	run()

	streamed := float64(reps) * float64(2*kvDim*(tokenPos+1)) * 4
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	gbps := streamed / spi / 1e9
	nsPerLayer := spi * 1e9 / float64(reps)
	b.ReportMetric(gbps, "GB/s")
	b.ReportMetric(nsPerLayer, "ns/layer")
}

func Benchmark_FlashDecode_swa_h8kv2_d256_w512(b *testing.B) {
	benchFlashDecodeChain(b, 8, 2, 256, 512, 511, 42)
}

// One GEMV as wide as the whole chain above, to separate dispatch cost from
// bandwidth.
func Benchmark_GEMV_onebig_4096(b *testing.B) { benchGEMVChain(b, 4096, 4096*96, 1) }

// benchGEMMChain measures a chain of reps q4_K GEMM dispatches over batchM
// rows, the prefill counterpart of benchGEMVChain.
func benchGEMMChain(b *testing.B, batchM, inDim, outDim, reps int) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	groups := harness.Groups(bh.D)

	oneW := fixtures.Q4KBytes(outDim, inDim)
	pool := make([]byte, oneW*int64(reps))
	fixtures.FillPseudoRandom(pool)
	dW, err := bh.D.Alloc(int64(len(pool)))
	require.NoError(b, err)
	defer bh.D.Free(dW)
	require.NoError(b, bh.D.MemcpyH2D(dW, pool))

	offIn := uint64(0)
	offOut := uint64(batchM * inDim)
	total := int(offOut) + batchM*outDim

	kb := gprogram.NewProgramBuilder()
	for r := 0; r < reps; r++ {
		kb.Q4KGEMM(offIn, uint64(int64(r)*oneW), offOut, batchM, inDim, outDim)
	}
	prog, err := kb.Build()
	require.NoError(b, err)
	require.NoError(b, bh.RT.EnsureBuffers(total+64))

	seed := make([]float32, total)
	for i := range seed {
		seed[i] = 0.005 * float32((i%13)-6)
	}
	require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(total)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), total*4)))

	st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: int32(batchM)}
	st.Pad[0] = uint32(total)
	run := func() {
		require.NoError(b, bh.RT.ExecutePlanned(bh.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dW}, groups))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	run()

	streamed := float64(oneW) * float64(reps)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	b.ReportMetric(streamed/spi/1e9, "GB/s")
	b.ReportMetric(float64(batchM)*streamed/spi/1e9/2.3e9, "proj-tokprefill/s")
}

// The prefill projections of a 2560-wide model over a 15-row tile.
func Benchmark_GEMM_gate_2560x8192(b *testing.B) { benchGEMMChain(b, 15, 2560, 8192, 24) }
func Benchmark_GEMM_down_8192x2560(b *testing.B) { benchGEMMChain(b, 15, 8192, 2560, 24) }
func Benchmark_GEMM_wide_4096x4096(b *testing.B) { benchGEMMChain(b, 15, 4096, 4096, 32) }

// benchDedicatedQ4KGEMV measures the same chain on a dedicated command queue,
// so queue contention shows up as the difference to benchGEMVChain.
func benchDedicatedQ4KGEMV(b *testing.B, inDim, outDim, reps int) {
	bh := harness.NewRaw(b)
	defer bh.Close()

	oneW := fixtures.Q4KBytes(outDim, inDim)
	pool := make([]byte, oneW*int64(reps))
	fixtures.FillPseudoRandom(pool)
	dW, err := bh.D.Alloc(int64(len(pool)))
	require.NoError(b, err)
	defer bh.D.Free(dW)
	require.NoError(b, bh.D.MemcpyH2D(dW, pool))

	dIn, err := bh.D.Alloc(int64(inDim * 4))
	require.NoError(b, err)
	defer bh.D.Free(dIn)
	dOut, err := bh.D.Alloc(int64(outDim * 4))
	require.NoError(b, err)
	defer bh.D.Free(dOut)
	seed := make([]float32, inDim)
	for i := range seed {
		seed[i] = 0.005 * float32((i%13)-6)
	}
	require.NoError(b, bh.D.MemcpyH2D(dIn, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), inDim*4)))

	run := func() {
		for r := 0; r < reps; r++ {
			wR := dW.Offset(int64(r)*oneW, oneW)
			require.NoError(b, bh.Me.QuantizedMatMul(bh.Ctx, dIn, wR, dOut, 1, outDim, inDim, false, false, backendQ4K()))
		}
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	run()
	streamed := float64(oneW) * float64(reps)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	gbps := streamed / spi / 1e9
	b.ReportMetric(gbps, "GB/s")
	b.ReportMetric(gbps*1e9/2.3e9, "proj-tok/s")
}

func BenchmarkDedicated_GEMV_gate_2560x10240(b *testing.B) { benchDedicatedQ4KGEMV(b, 2560, 10240, 40) }

// benchLlamaShapeQ4KGEMV/BenchmarkLlamaShape_GEMV_gate_2560x10240 and
// BenchmarkVariant_PipelineInfo moved to metalOnlyBench_test.go — they call
// Metal-only MathEngine methods (Q4KGEMVLlamaShapeExperiment, PipelineInfo)
// not on the generic backend.MathEngine interface.

func BenchmarkDedicated_GEMV_down_10240x2560(b *testing.B) { benchDedicatedQ4KGEMV(b, 10240, 2560, 40) }
func BenchmarkDedicated_GEMV_wide_4096x4096(b *testing.B)  { benchDedicatedQ4KGEMV(b, 4096, 4096, 96) }

func backendQ4K() backend.QuantType { return backend.QUANT_Q_4_K }
