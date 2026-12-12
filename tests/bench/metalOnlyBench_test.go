//go:build metal || darwin

package bench

// Benchmarks split out of metalBench_test.go because they call Metal-only
// MathEngine methods (not on the generic backend.MathEngine interface) —
// everything else in that file is backend-generic (benchHarness_test.go).

import (
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/platform/metal/math"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// BenchmarkVariant_PipelineInfo measures how long the driver takes to report
// the pipeline state of a kernel, which the compiler asks for per dispatch.
func BenchmarkVariant_PipelineInfo(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	me, ok := bh.Me.(*math.MathEngine)
	require.True(b, ok, "this file is built for Metal only")
	names := []string{"exec_ops", "exec_ops_gemv"}
	for _, name := range names {
		mt, tg := me.PipelineInfo(name)
		b.Logf("%-16s maxThreadsPerTG=%d  staticThreadgroupMem=%d B", name, mt, tg)
	}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		me.PipelineInfo(names[i%len(names)])
	}
}

// benchLlamaShapeQ4KGEMV measures a GEMV chain at the shapes of a Llama-family
// model, where the output dimension is not a multiple of the tile width.
func benchLlamaShapeQ4KGEMV(b *testing.B, inDim, outDim, reps int) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	me, ok := bh.Me.(*math.MathEngine)
	require.True(b, ok, "this file is built for Metal only")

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
			require.NoError(b, me.Q4KGEMVLlamaShapeExperiment(bh.Ctx, dIn, wR, dOut, inDim, outDim))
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

func BenchmarkLlamaShape_GEMV_gate_2560x10240(b *testing.B) {
	benchLlamaShapeQ4KGEMV(b, 2560, 10240, 40)
}

// Round 3: the deferred-shift, N_DST=4 and memory-only A/B probes that lived
// here measured standalone kernels that no longer exist -- their core became
// the body of gemv_q4_K_kernel in round 84, and Metal now carries
// only production kernels. BenchmarkLlamaShape_GEMV_gate_2560x10240 above
// still measures that core; the correctness gate is q4kDeferredshift_test.go.
