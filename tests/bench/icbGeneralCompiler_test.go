package bench

import (
	"testing"
	"unsafe"

	gengine "github.com/siherrmann/gpuer/core/engine"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"

	"github.com/stretchr/testify/require"
)

func fullLayerStreamedBytes() float64 {
	qDim := fixtures.ATTN_N_HEADS * fixtures.ATTN_HEAD_DIM
	kvDim := fixtures.ATTN_NKV_HEADS * fixtures.ATTN_HEAD_DIM
	return float64(fixtures.Q4KBytes(qDim, fixtures.ATTN_HIDDEN_DIM)) +
		float64(fixtures.Q4KBytes(kvDim, fixtures.ATTN_HIDDEN_DIM))*2 +
		float64(fixtures.Q4KBytes(fixtures.ATTN_HIDDEN_DIM, qDim)) +
		float64(fixtures.Q4KBytes(fixtures.MLP_INTER_DIM, fixtures.MLP_HIDDEN_DIM))*2 +
		float64(fixtures.Q4KBytes(fixtures.MLP_HIDDEN_DIM, fixtures.MLP_INTER_DIM))
}

func BenchmarkFullLayer_ICBReplay(b *testing.B) {
	o := fixtures.FullLayerActOffsets()
	kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)

	bh := harness.NewRaw(b)
	defer bh.Close()
	wp := fixtures.NewFullLayerWeightPool(b, bh)
	defer bh.D.Free(wp.Buf)
	prog := fixtures.BuildFullLayerProgram(o, wp)

	actBuf, err := bh.D.Alloc(int64(o.Total) * 4)
	require.NoError(b, err)
	defer bh.D.Free(actBuf)
	seed := fixtures.SeedFullLayerActivations(o)
	require.NoError(b, bh.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))

	dKV, err := bh.D.Alloc(2 * kPlane * 4)
	require.NoError(b, err)
	defer bh.D.Free(dKV)
	require.NoError(b, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

	stateWords := []uint32{uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN), 0, 1}
	dState, err := bh.D.Alloc(16)
	require.NoError(b, err)
	defer bh.D.Free(dState)
	require.NoError(b, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&stateWords[0])), 16)))

	compiled, err := gcompile.CompileProgram(bh.D, bh.Me.Module(), prog, gcompile.PlannedBuffers{
		ActPool: actBuf, Weights: wp.Buf, KV: dKV, State: dState,
	})
	require.NoError(b, err)
	require.NoError(b, compiled.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))

	run := func() {
		require.NoError(b, bh.D.ExecutePlanned(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
		require.NoError(b, bh.D.CommitDeferred(bh.Ctx.Stream))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	for i := 0; i < 20; i++ {
		run()
	}

	streamed := fullLayerStreamedBytes()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	b.ReportMetric(streamed/spi/1e9, "GB/s")
	b.ReportMetric(spi*1e3, "ms/layer")
}

func BenchmarkFullLayer(b *testing.B) {
	o := fixtures.FullLayerActOffsets()
	kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)

	bh := harness.NewRaw(b)
	defer bh.Close()
	groups := harness.Groups(bh.D)
	wp := fixtures.NewFullLayerWeightPool(b, bh)
	defer bh.D.Free(wp.Buf)
	prog := fixtures.BuildFullLayerProgram(o, wp)

	dKV, err := bh.D.Alloc(2 * kPlane * 4)
	require.NoError(b, err)
	defer bh.D.Free(dKV)
	require.NoError(b, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*4)))

	twb := int(o.Total) + 64
	require.NoError(b, bh.RT.EnsureBuffers(twb))
	seed := fixtures.SeedFullLayerActivations(o)
	require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(o.Total)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))

	st := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1}
	st.Pad[0] = uint32(o.Total)
	run := func() {
		require.NoError(b, bh.RT.ExecutePlanned(bh.Ctx, prog, st, twb, gengine.VMBuffers{Weights: wp.Buf, KV: dKV}, groups))
		require.NoError(b, bh.D.SynchronizeDevice())
	}
	for i := 0; i < 20; i++ {
		run()
	}

	streamed := fullLayerStreamedBytes()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	b.ReportMetric(streamed/spi/1e9, "GB/s")
	b.ReportMetric(spi*1e3, "ms/layer")
}
