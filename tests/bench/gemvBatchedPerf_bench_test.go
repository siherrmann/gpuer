package bench

// Achieved-bandwidth benchmarks of the quantised GEMV path at M = 1..16 rows,
// the shape a speculative-verify batch has. Every iteration reads a DIFFERENT
// region of one large weight buffer, so the reported B/s is the bandwidth the
// kernel really gets from memory.

import (
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// batchedRows are the batch sizes a verify step produces.
var batchedRows = []int{1, 2, 3, 4, 5, 8, 9, 12, 16}

// batchedShapes are the projection shapes of a 2560-wide model.
var batchedShapes = []gemvShape{{10240, 2560}, {2560, 10240}, {2560, 2560}, {4096, 2560}}

// BenchmarkMathEngine_QuantizedMatMulBatched sweeps the batch size for every
// weight format, so the point where the kernel stops being bandwidth bound is
// visible.
func BenchmarkMathEngine_QuantizedMatMulBatched(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D

	const pool = 1 << 30
	dW := gemvWeightPool(b, bh, pool)
	dX := bh.AllocFloats(b, harness.GenerateRandomFloats(7, 16*10240, -1, 1))
	defer d.Free(dX)
	dY, err := d.Alloc(16 * 10240 * 4)
	require.NoError(b, err)
	defer d.Free(dY)

	for _, q := range gemvQuants() {
		if q.q == backend.QUANT_PQ_2_0 {
			continue // the batched form has no pq2_0 kernel
		}
		for _, s := range batchedShapes {
			bytes := int64(s.n) * int64(q.bpr(s.k))
			stride := (bytes + 255) &^ 255
			nreg := int(pool / stride)
			for _, m := range batchedRows {
				call := func(i int) error {
					w := dW.Offset(int64(i%nreg)*stride, bytes)
					return bh.Me.QuantizedMatMul(bh.Ctx, dX, w, dY, m, s.n, s.k, false, false, q.q)
				}
				b.Run(fmt.Sprintf("%s/N%d_K%d/M%d", q.name, s.n, s.k, m), func(b *testing.B) {
					b.SetBytes(bytes)
					require.NoError(b, call(0))
					require.NoError(b, d.SynchronizeDevice())
					b.ResetTimer()
					for i := 0; i < b.N; i++ {
						require.NoError(b, call(i))
					}
					require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
					require.NoError(b, d.SynchronizeDevice())
				})
			}
		}
	}
}

// midBatchRows are the row counts of a block-diffusion pass or a wide verify tile: past the 16 rows the batched GEMV
// takes, well short of a prefill tile.
var midBatchRows = []int{1, 2, 4, 8, 16, 17, 32, 48, 64}

// midBatchShapes are the projections of Qwen3-0.6B (gate/up, down, q, k/v) and its 151936-row LM head.
var midBatchShapes = []gemvShape{{3072, 1024}, {1024, 3072}, {2048, 1024}, {1024, 1024}, {151936, 1024}}

// BenchmarkMathEngine_QuantizedMatMulMidBatch sweeps 1 to 64 rows over a small model's shapes for the dense and the
// common quantised formats. Weights stay one region (the LM head alone is 300 MB in bf16), so the figure is the
// time of one call at a resident matrix, the case of the passes that read the same layer for every row.
func BenchmarkMathEngine_QuantizedMatMulMidBatch(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D
	const maxM = 64
	quants := []gemvQuant{
		{"BF16", backend.QUANT_BF_16, func(k int) int { return k * 2 }},
		{"F32", backend.QUANT_FP_32, func(k int) int { return k * 4 }},
		{"Q8_0", backend.QUANT_Q_8_0, func(k int) int { return k / 32 * 34 }},
		{"Q4_K", backend.QUANT_Q_4_K, func(k int) int { return k / 256 * 144 }},
	}
	// mmaCode is gemm_mma_kernel's quantType constant of a format.
	mmaCode := map[backend.QuantType]uint32{backend.QUANT_BF_16: 5, backend.QUANT_FP_32: 0, backend.QUANT_Q_8_0: 3, backend.QUANT_Q_4_K: 2}
	dX := bh.AllocFloats(b, harness.GenerateRandomFloats(7, maxM*3072, -1, 1))
	defer d.Free(dX)
	dY, err := d.Alloc(maxM * 151936 * 4)
	require.NoError(b, err)
	defer d.Free(dY)
	for _, q := range quants {
		for _, s := range midBatchShapes {
			bytes := int64(s.n) * int64(q.bpr(s.k))
			dW := gemvWeightPool(b, bh, bytes)
			for _, m := range midBatchRows {
				engine := func() error { return bh.Me.QuantizedMatMul(bh.Ctx, dX, dW, dY, m, s.n, s.k, false, false, q.q) }
				// mma is the matrix-unit GEMM of a prefill tile at the same shape, dispatched directly.
				mma := func() error {
					return bh.Me.DispatchKernel(bh.Ctx, "gemm_mma_kernel", [3]uint32{uint32(s.n+63) / 64, uint32(m+63) / 64, 1}, [3]uint32{256, 1, 1},
						[]backend.DevicePtr{dX, dW, dY}, []any{uint32(m), uint32(s.k), uint32(s.n), mmaCode[q.q]})
				}
				for _, path := range []struct {
					name string
					call func() error
				}{{"engine", engine}, {"mma", mma}} {
					b.Run(fmt.Sprintf("%s/N%d_K%d/M%d/%s", q.name, s.n, s.k, m, path.name), func(b *testing.B) {
						b.ReportAllocs()
						b.SetBytes(bytes)
						call := path.call
						require.NoError(b, call())
						require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
						require.NoError(b, d.SynchronizeDevice())
						b.ResetTimer()
						for range b.N {
							require.NoError(b, call())
						}
						require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
						require.NoError(b, d.SynchronizeDevice())
					})
				}
			}
		}
	}
}
