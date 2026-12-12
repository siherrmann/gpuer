package bench

// GPU-time dominated benchmarks of the GEMV / GEMM family at the projection shapes of a 2560-wide model (Gemma 4
// E4B): one op is a chain of dispatches over distinct weight regions closed by one commit and sync, so launch
// overhead and the commit round trip do not hide the kernel, and a few warm-up ops before the timer let the GPU
// clock leave its idle state. These are what the kernel optimisation pass of platform/KERNEL_OPTIMIZATION.md
// measures with -benchtime 10x.

import (
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// familyShapes are the gate/up and down projections of a 2560-wide model with a 10240-wide MLP.
var familyShapes = []gemvShape{{10240, 2560}, {2560, 10240}}

// familyQuants are the weight formats of the family with the packed bytes of a row of k elements.
func familyQuants() []gemvQuant {
	return []gemvQuant{
		{"Q4_K", backend.QUANT_Q_4_K, func(k int) int { return k / 256 * 144 }},
		{"Q6_K", backend.QUANT_Q_6_K, func(k int) int { return k / 256 * 210 }},
		{"Q8_0", backend.QUANT_Q_8_0, func(k int) int { return k / 32 * 34 }},
		{"Q4_0", backend.QUANT_Q_4_0, func(k int) int { return k / 32 * 18 }},
		{"BF16", backend.QUANT_BF_16, func(k int) int { return k * 2 }},
		{"F16", backend.QUANT_FP_16, func(k int) int { return k * 2 }},
	}
}

// runFamilyChain times op, which enqueues reps dispatches; b.SetBytes is the weight bytes of the whole chain.
func runFamilyChain(b *testing.B, bh *harness.Raw, bytes int64, reps int, op func(r int) error) {
	b.ReportAllocs()
	b.SetBytes(bytes * int64(reps))
	chain := func() {
		for r := 0; r < reps; r++ {
			require.NoError(b, op(r))
		}
		require.NoError(b, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	for range 5 {
		chain()
	}
	b.ResetTimer()
	for range b.N {
		chain()
	}
}

// BenchmarkGEMVFamily_Chain measures the single-row and batched GEMV of every format at M = 1, 4, 9 and 16 rows,
// each dispatch reading a different weight region so the figure is memory bandwidth, not cache bandwidth.
func BenchmarkGEMVFamily_Chain(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const pool = 1 << 30
	dW := gemvWeightPool(b, bh, pool)
	dX := bh.AllocFloats(b, harness.GenerateRandomFloats(7, 16*10240, -1, 1))
	defer bh.D.Free(dX)
	dY, err := bh.D.Alloc(16 * 10240 * 4)
	require.NoError(b, err)
	defer bh.D.Free(dY)
	for _, q := range familyQuants() {
		for _, s := range familyShapes {
			bytes := int64(s.n) * int64(q.bpr(s.k))
			stride := (bytes + 255) &^ 255
			reps := min(int(pool/stride), 32)
			for _, m := range []int{1, 4, 9, 16} {
				b.Run(fmt.Sprintf("%s/N%d_K%d/M%d", q.name, s.n, s.k, m), func(b *testing.B) {
					runFamilyChain(b, bh, bytes, reps, func(r int) error {
						return bh.Me.QuantizedMatMul(bh.Ctx, dX, dW.Offset(int64(r)*stride, bytes), dY, m, s.n, s.k, false, false, q.q)
					})
				})
			}
		}
	}
}

// BenchmarkGEMMFamily_MMA measures gemm_mma_kernel, the matrix-unit GEMM of a prefill tile, at M = 64 and 512 rows.
func BenchmarkGEMMFamily_MMA(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const pool = 1 << 28
	dW := gemvWeightPool(b, bh, pool)
	dX := bh.AllocFloats(b, harness.GenerateRandomFloats(7, 512*10240, -1, 1))
	defer bh.D.Free(dX)
	dY, err := bh.D.Alloc(512 * 10240 * 4)
	require.NoError(b, err)
	defer bh.D.Free(dY)
	for _, q := range familyQuants() {
		if _, ok := backend.GemmMMAQuantCode(q.q); !ok {
			continue
		}
		for _, s := range familyShapes {
			bytes := int64(s.n) * int64(q.bpr(s.k))
			stride := (bytes + 255) &^ 255
			for _, m := range []int{64, 512} {
				reps := min(int(pool/stride), 4*512/m)
				b.Run(fmt.Sprintf("%s/N%d_K%d/M%d", q.name, s.n, s.k, m), func(b *testing.B) {
					runFamilyChain(b, bh, bytes, reps, func(r int) error {
						return bh.Me.QuantizedMatMulHalf(bh.Ctx, dX, dW.Offset(int64(r)*stride, bytes), dY, m, s.n, s.k, q.q)
					})
					b.ReportMetric(2*float64(m)*float64(s.n)*float64(s.k)*float64(reps)*float64(b.N)/b.Elapsed().Seconds()/1e12, "TFLOPS")
				})
			}
		}
	}
}
