//go:build metal || darwin

package bench

// Diagnostic for the GPU-clock-ramp finding from live Instruments tracing
// (2026-09-01, llama.cpp-comparison investigation): the "GPU Performance
// State" track shows gpuer's real decode bursts (<1s) never leaving Minimum
// clock, while a sustained multi-second load does climb to Maximum after
// roughly a 1s ramp. This runs the same GEMV chain in a tight loop for
// several seconds and reports GB/s bucketed by wall-clock second, to quantify
// whether that ramp actually changes measured bandwidth (i.e. whether short
// real-world generations are being measured at an artificially low clock).
//
//	go test ./tests/bench/ -run x -bench BenchmarkClockRamp

import (
	"testing"
	"time"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/metal"
	metalmath "github.com/siherrmann/gpuer/platform/metal/math"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

// BenchmarkClockRamp runs the same GEMV chain in a tight loop and reports the
// bandwidth bucketed by wall-clock second, to show how much of the measured
// bandwidth of a short run is lost to the roughly one second the GPU clock
// takes to ramp. Run it with -benchtime=10s or longer.
func BenchmarkClockRamp(b *testing.B) {

	d := metal.NewDriver()
	require.NoError(b, d.Init())
	defer d.Close()
	me, err := metalmath.NewMathEngine(d)
	require.NoError(b, err)
	defer me.Close()
	stream, err := d.CreateStream()
	require.NoError(b, err)
	defer d.DestroyStream(stream)
	rt := gengine.NewVMRunner(d, me)
	defer rt.Close()
	ctx := backend.DriverContext{Driver: d, Stream: stream}
	groups := harness.Groups(d)

	inDim, outDim, reps := 4096, 4096, 96
	oneW := fixtures.Q4KBytes(outDim, inDim)
	pool := make([]byte, oneW*int64(reps))
	fixtures.FillPseudoRandom(pool)
	dW, err := d.Alloc(int64(len(pool)))
	require.NoError(b, err)
	defer d.Free(dW)
	require.NoError(b, d.MemcpyH2D(dW, pool))

	offA := uint64(0)
	offB := uint64(maxi(inDim, outDim))
	total := int(offB) + maxi(inDim, outDim)

	kb := gprogram.NewProgramBuilder()
	for r := 0; r < reps; r++ {
		wOff := uint64(int64(r) * oneW)
		kb.Q4KGEMV(offA, wOff, offB, inDim, outDim)
	}
	prog, err := kb.Build()
	require.NoError(b, err)
	require.NoError(b, rt.EnsureBuffers(total+64))

	seed := make([]float32, total)
	for i := range seed {
		seed[i] = 0.005 * float32((i%13)-6)
	}
	require.NoError(b, d.MemcpyH2D(rt.ActivationPool().Offset(0, int64(total)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), total*4)))

	st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
	st.Pad[0] = uint32(total)
	run := func() {
		require.NoError(b, rt.ExecutePlanned(ctx, prog, st, total+64, gengine.VMBuffers{Weights: dW}, groups))
		require.NoError(b, d.SynchronizeDevice())
	}
	run()

	streamed := float64(oneW) * float64(reps)

	const duration = 8 * time.Second
	type bucket struct {
		n     int
		total time.Duration
	}
	buckets := make([]bucket, 12)
	start := time.Now()
	for time.Since(start) < duration {
		iterStart := time.Now()
		run()
		iterDur := time.Since(iterStart)
		idx := int(iterStart.Sub(start) / time.Second)
		if idx >= len(buckets) {
			idx = len(buckets) - 1
		}
		buckets[idx].n++
		buckets[idx].total += iterDur
	}

	b.Log("second | iters | avg ms/iter |   GB/s")
	for i, bk := range buckets {
		if bk.n == 0 {
			continue
		}
		avg := bk.total.Seconds() / float64(bk.n)
		b.Logf("%6d | %5d | %11.3f | %6.1f", i, bk.n, avg*1000, streamed/avg/1e9)
	}
}
