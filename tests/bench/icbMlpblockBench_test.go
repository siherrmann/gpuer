package bench

// Real Tier-1 validation (2026-09-02): the user's idea of compiling the SAME
// VM-opcode program the compiler already builds into an ICB, instead of
// hand-writing per-op launch configs â€” exactly what the deleted graph.go's
// buildSteps()/ConvertProgramToGraph() did (map each VMMicroOp to a
// standalone-kernel dispatch descriptor), just repurposed for REPEATED
// per-token REPLAY (ExecutePlanned) instead of build-once-run-once test
// verification, and pointed at the best current kernels
// (gemv_q4_K_kernel, the unified GEMV) with
// tuned per-op launch dims instead of generic ones.
//
// This benchmark builds the MLP block (RMSNorm -> Gate/Up GEMV -> SwiGLU ->
// Down GEMV -> residual-add) â€” the highest byte-volume part of a decode layer
// (Round 76: gate+up+down alone are ~3x the byte volume of the whole
// attention block's Q/K/V/Wo projections combined) â€” TWICE:
//   1. As an ICB, compiled once, replayed per "token".
//   2. Through the current gpuer's VM path (BuildMLPBlock's own op
//      sequence, same real Gemma-4 E4B shapes), for a same-machine,

import (
	"testing"

	"github.com/siherrmann/gpuer/tests/internal/fixtures"
)

func benchMLPBlock_ICBReplay(b *testing.B) {
	m := fixtures.SetupMLPBlockICB(b)
	defer m.Bh.Close()
	defer m.Bh.D.Free(m.ActBuf)
	defer m.Bh.D.Free(m.Wp.Buf)
	defer m.Bh.D.Free(m.Resources[2])

	for i := 0; i < 20; i++ {
		m.Run(b)
	}

	streamed := float64(fixtures.Q4KBytes(fixtures.MLP_INTER_DIM, fixtures.MLP_HIDDEN_DIM))*2 + float64(fixtures.Q4KBytes(fixtures.MLP_HIDDEN_DIM, fixtures.MLP_INTER_DIM))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m.Run(b)
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	b.ReportMetric(streamed/spi/1e9, "GB/s")
	b.ReportMetric(spi*1e3, "ms/layer")
}
func benchMLPBlock(b *testing.B) {
	m := fixtures.SetupMLPBlock(b)
	defer m.Bh.Close()
	defer m.Bh.D.Free(m.Wp.Buf)

	for i := 0; i < 20; i++ {
		m.Run(b)
	}

	streamed := float64(fixtures.Q4KBytes(fixtures.MLP_INTER_DIM, fixtures.MLP_HIDDEN_DIM))*2 + float64(fixtures.Q4KBytes(fixtures.MLP_HIDDEN_DIM, fixtures.MLP_INTER_DIM))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		m.Run(b)
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	b.ReportMetric(streamed/spi/1e9, "GB/s")
	b.ReportMetric(spi*1e3, "ms/layer")
}

func BenchmarkMLPBlock_ICBReplay(b *testing.B) { benchMLPBlock_ICBReplay(b) }
func BenchmarkMLPBlock(b *testing.B)           { benchMLPBlock(b) }
