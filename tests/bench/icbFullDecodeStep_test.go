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

func fullDecodeStreamedBytes() float64 {
	return fullLayerStreamedBytes()*float64(fixtures.FULL_DECODE_NUM_LAYERS) +
		float64(fixtures.Q4KBytes(fixtures.PLE_LM_TEST_VOCAB_SIZE, fixtures.ATTN_HIDDEN_DIM))*2
}

func benchFullDecodeStep(b *testing.B, viaRunner bool) {
	bh := harness.NewRaw(b)
	defer bh.Close()

	o := fixtures.FullDecodeActLayout(fixtures.FULL_DECODE_NUM_LAYERS)
	wp := fixtures.NewFusedLayerWeightPool(b, bh)
	defer bh.D.Free(wp.Buf)
	lp := fixtures.NewPLELMWeightPool(b, bh, fixtures.FULL_DECODE_NUM_LAYERS)
	defer bh.D.Free(lp.Buf)
	prog := fixtures.BuildFullDecodeStepProgram(o, wp, lp, fixtures.FULL_DECODE_NUM_LAYERS)

	kPlane := int64(fixtures.ATTN_NKV_HEADS * fixtures.ATTN_MAX_SEQ_LEN * fixtures.ATTN_HEAD_DIM)
	seed := make([]float32, o.Total)
	for i := range seed {
		seed[i] = 0.01 * float32(i%13-6)
	}
	tokID := int32(fixtures.PLE_LM_TEST_TOK_ID)

	dKV, err := bh.D.Alloc(2 * kPlane * fixtures.FULL_DECODE_NUM_LAYERS * 4)
	require.NoError(b, err)
	defer bh.D.Free(dKV)
	require.NoError(b, bh.D.MemcpyH2D(dKV, make([]byte, 2*kPlane*fixtures.FULL_DECODE_NUM_LAYERS*4)))
	outputRing, err := bh.D.Alloc(256 * 4)
	require.NoError(b, err)
	defer bh.D.Free(outputRing)
	require.NoError(b, bh.D.MemcpyH2D(outputRing, make([]byte, 256*4)))
	readyCount, err := bh.D.Alloc(4)
	require.NoError(b, err)
	defer bh.D.Free(readyCount)
	require.NoError(b, bh.D.MemcpyH2D(readyCount, make([]byte, 4)))

	var run func()
	if viaRunner {
		groups := harness.Groups(bh.D)
		bh.RT.SetPLEBuffers(lp.Buf.Offset(lp.OffPLETokenEmbd, lp.SzPLETokenEmbd), lp.Buf.Offset(lp.OffPLEModelProj, lp.SzPLEModelProj), lp.Buf.Offset(lp.OffPLENorm, lp.SzPLENorm))
		twb := int(o.Total) + 64
		require.NoError(b, bh.RT.EnsureBuffers(twb))
		require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(0, int64(o.Total)*4),
			unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))
		require.NoError(b, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(int64(o.TokIds)*4, 4), unsafe.Slice((*byte)(unsafe.Pointer(&tokID)), 4)))

		st := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1, EOSTokenID: -1, MaxTokensToGen: 1, VocabSize: fixtures.PLE_LM_TEST_VOCAB_SIZE}
		st.Pad[0] = uint32(o.Total)
		run = func() {
			require.NoError(b, bh.RT.ExecutePlanned(bh.Ctx, prog, st, twb, gengine.VMBuffers{
				Weights: wp.Buf, KV: dKV, OutputRing: outputRing, ReadyCount: readyCount,
				PinnedRows: lp.Buf.Offset(lp.OffLMHead, lp.SzLMHead),
			}, groups))
			require.NoError(b, bh.D.SynchronizeDevice())
		}
	} else {
		actBuf, err := bh.D.Alloc(int64(o.Total) * 4)
		require.NoError(b, err)
		defer bh.D.Free(actBuf)
		require.NoError(b, bh.D.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seed[0])), len(seed)*4)))
		require.NoError(b, bh.D.MemcpyH2D(actBuf.Offset(int64(o.TokIds)*4, 4), unsafe.Slice((*byte)(unsafe.Pointer(&tokID)), 4)))
		stateWords := gprogram.VMRuntimeState{TokenPos: fixtures.ATTN_TOKEN_POS, MaxSeqLen: fixtures.ATTN_MAX_SEQ_LEN, ActiveBatchSize: 1, EOSTokenID: -1, MaxTokensToGen: 1, VocabSize: fixtures.PLE_LM_TEST_VOCAB_SIZE}
		dState, err := bh.D.Alloc(int64(unsafe.Sizeof(stateWords)))
		require.NoError(b, err)
		defer bh.D.Free(dState)
		require.NoError(b, bh.D.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&stateWords)), int(unsafe.Sizeof(stateWords)))))

		compiled, err := gcompile.CompileProgram(bh.D, bh.Me.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, Weights: wp.Buf, KV: dKV, State: dState,
			PLETokenEmbd: lp.Buf.Offset(lp.OffPLETokenEmbd, lp.SzPLETokenEmbd),
			PLEModelProj: lp.Buf.Offset(lp.OffPLEModelProj, lp.SzPLEModelProj),
			PLEProjNorm:  lp.Buf.Offset(lp.OffPLENorm, lp.SzPLENorm),
			PinnedRows:   lp.Buf.Offset(lp.OffLMHead, lp.SzLMHead),
			OutputRing:   outputRing, ReadyCount: readyCount,
		})
		require.NoError(b, err)
		defer bh.D.Free(compiled.ConstBuf)
		require.NoError(b, compiled.SetTokenPos(uint32(fixtures.ATTN_TOKEN_POS), uint32(fixtures.ATTN_MAX_SEQ_LEN)))
		run = func() {
			require.NoError(b, bh.D.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
			require.NoError(b, bh.D.CommitDeferred(bh.Ctx.Stream))
			require.NoError(b, bh.D.SynchronizeDevice())
		}
	}

	for i := 0; i < 20; i++ {
		run()
	}
	streamed := fullDecodeStreamedBytes()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		run()
	}
	b.StopTimer()
	spi := b.Elapsed().Seconds() / float64(b.N)
	b.ReportMetric(streamed/spi/1e9, "GB/s")
	b.ReportMetric(spi*1e3, "ms/token")
	b.ReportMetric(1.0/spi, "tok/s")
}

// One whole decode step, replayed as one command buffer and dispatched op by
// op, so the two forms can be compared directly.
func BenchmarkFullDecodeStep_ICBBulk(b *testing.B) { benchFullDecodeStep(b, false) }

func BenchmarkFullDecodeStep(b *testing.B) { benchFullDecodeStep(b, true) }
