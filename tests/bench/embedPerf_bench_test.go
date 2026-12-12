package bench

// Timing benchmark of the batched embedding lookup at the dimensions of a 4B
// model.

import (
	"testing"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// BenchmarkMathEngine_BatchEmbeddingLookup measures the batched embedding
// lookup of every K-quant format at the vocabulary and width of a 4B model.
func BenchmarkMathEngine_BatchEmbeddingLookup(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	const vocab, dim, seq = 262144, 2560, 512
	for _, q := range []struct {
		name string
		t    backend.QuantType
		blk  int
		el   int
	}{{"q6_K", backend.QUANT_Q_6_K, 210, 256}, {"q4_K", backend.QUANT_Q_4_K, 144, 256}, {"q5_K", backend.QUANT_Q_5_K, 176, 256}} {
		rowBytes := dim / q.el * q.blk
		table, err := d.Alloc(int64(vocab) * int64(rowBytes))
		require.NoError(b, err)
		defer d.Free(table)
		out, err := d.Alloc(int64(seq * dim * 4))
		require.NoError(b, err)
		defer d.Free(out)
		ids := make([]int32, seq)
		for i := range ids {
			ids[i] = int32((i * 7919) % vocab)
		}
		dIDs := bh.AllocFloats(b, make([]float32, seq))
		defer d.Free(dIDs)
		require.NoError(b, d.MemcpyH2D(dIDs, fixtures.Int32Bytes(ids)))
		run := func() time.Duration {
			require.NoError(b, d.SynchronizeDevice())
			t0 := time.Now()
			for i := 0; i < 5; i++ {
				require.NoError(b, bh.Me.BatchEmbeddingLookup(bh.Ctx, table, out, dIDs, seq, dim, q.t, 1.0))
			}
			require.NoError(b, d.SynchronizeDevice())
			return time.Since(t0) / 5
		}
		run()
		b.Logf("%s: %.2f ms per %d-row lookup", q.name, float64(run().Microseconds())/1000, seq)
	}
}
