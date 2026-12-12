package bench

// Round 96 point 5: what does one small dispatch actually cost?
//
// 797 of the 1252 dispatches a Qwen3.8 decode token issues move only 133 MB
// between them - 0.9% of the token's 14.7 GB. If each still costs a fixed
// launch + barrier, they set a floor on decode that no amount of bandwidth work
// removes, and fusing the DeltaNet chain becomes the top decode lever. If the
// fixed cost is small, fusion is not worth building.
//
// Method: dispatch the SAME tiny kernel n times over a buffer small enough that
// the memory traffic is negligible, and vary n. The per-dispatch cost is the
// slope, which cancels the fixed harness/sync overhead in the intercept.

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/tests/harness"
)

// benchDispatchCount measures n trivial dispatches in one command buffer, so
// the cost per dispatch can be read off the slope over n.
func benchDispatchCount(b *testing.B, n int) {
	bh := harness.NewRaw(b)
	defer bh.Close()

	const elems = 2048
	dIn, err := bh.D.Alloc(elems * 4)
	require.NoError(b, err)
	defer bh.D.Free(dIn)
	dOut, err := bh.D.Alloc(elems * 4)
	require.NoError(b, err)
	defer bh.D.Free(dOut)

	run := func() {
		for i := 0; i < n; i++ {
			require.NoError(b, bh.Me.Scale(bh.Ctx, dIn, dOut, elems, 1.0001))
		}
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	run()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	perDispatch := b.Elapsed().Seconds() / float64(b.N) / float64(n)
	b.ReportMetric(perDispatch*1e6, "us/dispatch")
}

func BenchmarkDispatchOverhead_100(b *testing.B)  { benchDispatchCount(b, 100) }
func BenchmarkDispatchOverhead_400(b *testing.B)  { benchDispatchCount(b, 400) }
func BenchmarkDispatchOverhead_1600(b *testing.B) { benchDispatchCount(b, 1600) }
