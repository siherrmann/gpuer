package bench

// Benchmark_RMSNorm_hidden2560 isolates rmsnorm_kernel's real per-call cost
// at Gemma-4E's hiddenDim (2560), using the same benchGEMVChain-style
// chained-ICB pattern the GEMV/GEMM benchmarks use -- so its number is
// directly comparable to Benchmark_GEMV_*'s. Built to follow up Round 114's
// finding that rmsnorm_kernel dispatches at grid=[1,1,1] tg=[32,1,1] (32
// threads) in the real decode ICB dump, and runs 2-3x per layer (input
// norm, post-attention norm, MLP norm) -- more dispatches per layer than
// flash-decode's one pair, at an even smaller grid.
import (
	"testing"
	"unsafe"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

func benchRMSNormChain(b *testing.B, dim, reps int) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	groups := harness.Groups(bh.D)

	oneW := int64(dim * 4)
	pool := make([]byte, oneW*int64(reps))
	fixtures.FillPseudoRandom(pool)
	dW, err := bh.D.Alloc(int64(len(pool)))
	require.NoError(b, err)
	defer bh.D.Free(dW)
	require.NoError(b, bh.D.MemcpyH2D(dW, pool))

	offA := uint64(0)
	offB := uint64(dim)
	total := int(offB) + dim

	kb := gprogram.NewProgramBuilder()
	for r := 0; r < reps; r++ {
		wOff := uint64(int64(r) * oneW)
		in, out := offA, offB
		if r%2 == 1 {
			in, out = offB, offA
		}
		kb.RMSNormBatched(in, wOff, out, dim, 1e-6, 0, 1)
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

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	perCallUs := (spi / float64(reps)) * 1e6
	b.ReportMetric(perCallUs, "us/call")
	b.ReportMetric(float64(groups), "groups")
}

func Benchmark_RMSNorm_hidden2560(b *testing.B) { benchRMSNormChain(b, 2560, 150) }
