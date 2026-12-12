package bench

// Throughput benchmark of the batched quantised GEMM (the prefill tile) at
// the dimensions of a 27B model.

import (
	"testing"
	"time"

	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// BenchmarkCompileProgram_GEMMChain measures a chain of batched q4_0 GEMM
// dispatches at a prefill tile of 512 rows, replayed as one command buffer.
// Correctness at these shapes is covered by tests/shaders.
func BenchmarkCompileProgram_GEMMChain(b *testing.B) {
	const k, n, m = 5120, 17408, 512
	w := make([]byte, n*(k/32)*18)
	fixtures.FillWellFormedKBlocks(w, 18)
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	x := harness.GenerateRandomFloats(5, m*k, -1, 1)
	act := make([]float32, m*k+m*n+64)
	copy(act, x)
	dA := bh.AllocFloats(b, act)
	defer d.Free(dA)
	dW, err := d.Alloc(int64(len(w)))
	require.NoError(b, err)
	defer d.Free(dW)
	require.NoError(b, d.MemcpyH2D(dW, w))
	kb := gprogram.NewProgramBuilder()
	for i := 0; i < 8; i++ {
		kb.QuantizedGEMM(0, 0, uint64(m*k), m, k, n, gprogram.QUANT_Q_4_0)
	}
	prog, err := kb.Build()
	require.NoError(b, err)
	compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, Weights: dW})
	require.NoError(b, err)
	run := func() {
		require.NoError(b, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
		require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
		require.NoError(b, d.SynchronizeDevice())
	}
	run()
	const reps = 5
	t0 := time.Now()
	for i := 0; i < reps; i++ {
		run()
	}
	per := time.Since(t0) / (reps * 8)
	flops := 2 * float64(m) * float64(n) * float64(k)
	b.Logf("GEMM Q4_0 M=%d N=%d K=%d: %.2f ms  %.1f TFLOPS", m, n, k, float64(per.Microseconds())/1000, flops/per.Seconds()/1e12)
}
