package bench

// Achieved-bandwidth benchmarks of the quantised GEMV kernels at LLM decode
// shapes. Every iteration reads a DIFFERENT region of one large weight buffer,
// so the last-level cache of the GPU cannot serve the weights and the reported
// B/s is the bandwidth the kernel really gets from memory.

import (
	crand "crypto/rand"
	"fmt"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// gemvShape is one decode-shaped weight matrix: n output rows of k elements.
type gemvShape struct{ n, k int }

// gemvQuant is one weight format with the packed bytes of a row of k elements.
type gemvQuant struct {
	name string
	q    backend.QuantType
	bpr  func(k int) int
}

func gemvQuants() []gemvQuant {
	return []gemvQuant{
		{"Q4_0", backend.QUANT_Q_4_0, func(k int) int { return k / 32 * 18 }},
		{"PQ2_0", backend.QUANT_PQ_2_0, func(k int) int { return k / 128 * 34 }},
		{"Q8_0", backend.QUANT_Q_8_0, func(k int) int { return k / 32 * 34 }},
		{"Q4_K", backend.QUANT_Q_4_K, func(k int) int { return k / 256 * 144 }},
		{"Q6_K", backend.QUANT_Q_6_K, func(k int) int { return k / 256 * 210 }},
	}
}

// gemvWeightPool is a pool of random bytes large enough that a run of GEMVs
// never reads the same region twice.
func gemvWeightPool(tb testing.TB, bh *harness.Raw, bytes int64) backend.DevicePtr {
	tb.Helper()
	dW, err := bh.D.Alloc(bytes)
	require.NoError(tb, err)
	tb.Cleanup(func() { _ = bh.D.Free(dW) })
	chunk := make([]byte, 64<<20)
	_, _ = crand.Read(chunk)
	for off := int64(0); off < bytes; off += int64(len(chunk)) {
		sz := int64(len(chunk))
		if off+sz > bytes {
			sz = bytes - off
		}
		require.NoError(tb, bh.D.MemcpyH2D(dW.Offset(off, sz), chunk[:sz]))
	}
	return dW
}

// BenchmarkMathEngine_QuantizedMatMul measures the single-row GEMV of every
// weight format at the shapes of a decode step, deferred and synchronised.
func BenchmarkMathEngine_QuantizedMatMul(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	d := bh.D

	const pool = 3 << 30
	dW := gemvWeightPool(b, bh, pool)
	dX := bh.AllocFloats(b, harness.GenerateRandomFloats(7, 17408, -1, 1))
	defer d.Free(dX)
	dY, err := d.Alloc(248320 * 4)
	require.NoError(b, err)
	defer d.Free(dY)

	shapes := []gemvShape{{17408, 5120}, {5120, 17408}, {5120, 5120}, {248320, 5120}, {10240, 2560}}
	for _, q := range gemvQuants() {
		for _, s := range shapes {
			bytes := int64(s.n) * int64(q.bpr(s.k))
			stride := (bytes + 255) &^ 255
			nreg := int(pool / stride)
			if nreg < 2 {
				continue
			}
			call := func(i int) error {
				w := dW.Offset(int64(i%nreg)*stride, bytes)
				return bh.Me.QuantizedMatMul(bh.Ctx, dX, w, dY, 1, s.n, s.k, false, false, q.q)
			}
			name := fmt.Sprintf("%s/N%d_K%d", q.name, s.n, s.k)
			b.Run(name, func(b *testing.B) {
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
			b.Run(name+"/synced", func(b *testing.B) {
				b.SetBytes(bytes)
				require.NoError(b, call(0))
				require.NoError(b, d.SynchronizeDevice())
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					require.NoError(b, call(i))
					require.NoError(b, d.CommitDeferred(bh.Ctx.Stream))
					require.NoError(b, d.SynchronizeDevice())
				}
			})
		}
	}
}

// icbGEMVChain compiles ops q4_0 GEMVs of this shape into one command buffer
// and returns it with the bytes one GEMV reads.
func icbGEMVChain(b *testing.B, bh *harness.Raw, n, k, ops int) (*gcompile.CompiledProgram, int64) {
	b.Helper()
	rowBytes := k / 32 * 18
	matBytes := int64(n) * int64(rowBytes)
	stride := (matBytes + 255) &^ 255
	dW := gemvWeightPool(b, bh, stride*int64(ops)+1<<20)
	dA := bh.AllocFloats(b, harness.GenerateRandomFloats(9, k+n+1024, -1, 1))
	b.Cleanup(func() { _ = bh.D.Free(dA) })

	kb := gprogram.NewProgramBuilder()
	for i := 0; i < ops; i++ {
		kb.QuantizedGEMV(0, uint64(int64(i)*stride), uint64(k), k, n, gprogram.QUANT_Q_4_0)
	}
	prog, err := kb.Build()
	require.NoError(b, err)
	compiled, err := gcompile.CompileProgram(bh.D, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, Weights: dW})
	require.NoError(b, err)
	b.Cleanup(compiled.Release)
	return compiled, matBytes
}

// BenchmarkCompileProgram_GEMVChain measures a chain of q4_0 GEMVs replayed as
// one command buffer, which is the form a decode step takes.
func BenchmarkCompileProgram_GEMVChain(b *testing.B) {
	const n, k, ops = 17408, 5120, 32
	bh := harness.NewRaw(b)
	defer bh.Close()
	compiled, matBytes := icbGEMVChain(b, bh, n, k, ops)

	run := func() {
		require.NoError(b, bh.D.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
		require.NoError(b, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	run()
	b.SetBytes(matBytes * int64(ops))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
}

// BenchmarkCompileProgram_GEMVSustained is BenchmarkCompileProgram_GEMVChain
// over a longer chain: run it with -benchtime=5m to see the bandwidth a
// thermally throttled machine still sustains.
func BenchmarkCompileProgram_GEMVSustained(b *testing.B) {
	const n, k, ops = 17408, 5120, 64
	bh := harness.NewRaw(b)
	defer bh.Close()
	compiled, matBytes := icbGEMVChain(b, bh, n, k, ops)

	run := func() {
		require.NoError(b, bh.D.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	run()
	b.SetBytes(matBytes * int64(ops))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
}
