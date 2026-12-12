package bench

// Isolated throughput probe for the q5_K M==1 GEMV.
//
// q5_K is ~7% of the bytes a Qwen3.8 decode token streams, so its cost is well
// inside the run-to-run noise of an end-to-end model measurement - the only
// honest way to A/B its dequant core is to dispatch it on its own, which is
// what this does. `reps` distinct weight slabs are streamed per iteration so the
// kernel reads from DRAM rather than replaying one cached slab.

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
)

func benchQ5KGEMV(b *testing.B, inDim, outDim, reps int) {
	bh := harness.NewRaw(b)
	defer bh.Close()

	const blkBytes, blkElems = 176, 256
	rowBytes := int64((inDim + blkElems - 1) / blkElems * blkBytes)
	oneW := rowBytes * int64(outDim)

	pool := make([]byte, oneW*int64(reps))

	fixtures.FillWellFormedKBlocks(pool, blkBytes)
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

	grid := [3]uint32{uint32((outDim + 3) / 4), 1, 1}
	tg := [3]uint32{64, 1, 1}
	run := func() {
		for r := 0; r < reps; r++ {
			wR := dW.Offset(int64(r)*oneW, oneW)
			require.NoError(b, bh.Me.DispatchKernel(bh.Ctx, "gemv_q5_K_kernel", grid, tg,
				[]backend.DevicePtr{dIn, wR, dOut},
				[]any{uint32(inDim), uint32(outDim)}))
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
	b.ReportMetric(streamed/spi/1e9, "GB/s")
}

// The two q5_K shapes the deferred-shift dequantiser was measured on.
func BenchmarkQ5KGEMV_4096x4096(b *testing.B) { benchQ5KGEMV(b, 4096, 4096, 24) }
func BenchmarkQ5KGEMV_2560x5120(b *testing.B) { benchQ5KGEMV(b, 2560, 5120, 24) }
