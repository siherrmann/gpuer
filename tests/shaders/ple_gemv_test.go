package shaders

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPLEUpdateBatched(t *testing.T) {
	t.Run("ICBCompilerPLEUpdateBatched", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			numLayers = 3
			pleDim    = 256
			hiddenDim = 256
			vocab     = 8
			N         = 5
		)
		total := numLayers * pleDim
		projScale := float32(1.0 / float64(hiddenDim))
		toks := []int32{2, 5, 0, 7, 3}

		inAll := make([]float32, N*hiddenDim)
		for p := 0; p < N; p++ {
			copy(inAll[p*hiddenDim:], harness.GenerateRandomFloats(int64(8400+p), hiddenDim, -1, 1))
		}
		modelProj := harness.GenerateRandomFloats(8402, total*hiddenDim, -0.05, 0.05)
		projNorm := harness.GenerateRandomFloats(8403, pleDim, 0.5, 1.5)
		tokEmbdF := harness.GenerateRandomFloats(8404, vocab*total, -0.1, 0.1)
		tokEmbdBytes, tokEmbdRef := packQ4KMatrix(t, tokEmbdF, vocab, total)

		offHidden := uint64(0)
		offPLE := uint64(N * hiddenDim)
		offTokIds := offPLE + uint64(numLayers*N*pleDim)
		totalAct := int64(offTokIds) + N

		dModelProj := h.AllocAndUploadFloats(t, modelProj)
		defer h.Driver.Free(dModelProj)
		dProjNorm := h.AllocAndUploadFloats(t, projNorm)
		defer h.Driver.Free(dProjNorm)
		dTokEmbd := h.AllocAndUploadBytes(t, tokEmbdBytes)
		defer h.Driver.Free(dTokEmbd)

		kb := gprogram.NewProgramBuilder()
		kb.PLEUpdateWithScale(offHidden, offPLE, offTokIds, numLayers, pleDim, hiddenDim, projScale, gprogram.QUANT_Q_4_K)
		prog, err := kb.Build()
		require.NoError(t, err)

		actBuf, err := h.Driver.Alloc(totalAct * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		require.NoError(t, h.Driver.MemcpyH2D(actBuf, make([]byte, totalAct*4)))
		require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offHidden)*4, int64(len(inAll))*4), unsafe.Slice((*byte)(unsafe.Pointer(&inAll[0])), len(inAll)*4)))
		require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offTokIds)*4, N*4), unsafe.Slice((*byte)(unsafe.Pointer(&toks[0])), N*4)))

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 16, ActiveBatchSize: N, EOSTokenID: -1, MaxTokensToGen: 1}
		dState, err := h.Driver.Alloc(int64(unsafe.Sizeof(st)))
		require.NoError(t, err)
		defer h.Driver.Free(dState)
		require.NoError(t, h.Driver.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st)), int(unsafe.Sizeof(st)))))

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, State: dState,
			PLETokenEmbd: dTokEmbd, PLEModelProj: dModelProj, PLEProjNorm: dProjNorm,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)
		icbPLE := h.DownloadFloats(t, actBuf.Offset(int64(offPLE)*4, int64(numLayers*N*pleDim)*4), numLayers*N*pleDim)

		r := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer r.Close()
		r.SetPLEBuffers(dTokEmbd, dModelProj, dProjNorm)
		twb := int(totalAct) + 64
		require.NoError(t, r.EnsureBuffers(twb))
		uploadAct(t, h, r, 0, make([]float32, totalAct))
		uploadAct(t, h, r, offHidden, inAll)
		require.NoError(t, h.Driver.MemcpyH2D(
			r.ActivationPool().Offset(int64(offTokIds)*4, int64(N*4)),
			unsafe.Slice((*byte)(unsafe.Pointer(&toks[0])), N*4)))
		stMK := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 16, ActiveBatchSize: N, EOSTokenID: -1, MaxTokensToGen: 1}
		stMK.Pad[0] = uint32(totalAct)
		require.NoError(t, r.ExecutePlanned(h.Ctx, prog, stMK, twb, gengine.VMBuffers{}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)
		mkPLE := downloadAct(t, h, r, offPLE, numLayers*N*pleDim)

		require.Truef(t, allFinite(icbPLE), "ICB batched PLE NaN/Inf: %v", icbPLE[:8])
		require.Truef(t, allFinite(mkPLE), "VMRunner.ExecutePlanned batched PLE NaN/Inf: %v", mkPLE[:8])

		invSqrt2 := float32(0.7071067811865475)
		tokScale := float32(math.Sqrt(float64(pleDim)))
		for p := 0; p < N; p++ {
			inA := inAll[p*hiddenDim : (p+1)*hiddenDim]
			curTok := int(toks[p])
			for layer := 0; layer < numLayers; layer++ {
				pv := make([]float64, pleDim)
				var sumSq float64
				for e := 0; e < pleDim; e++ {
					ge := layer*pleDim + e
					var dot float64
					for k := 0; k < hiddenDim; k++ {
						dot += float64(inA[k]) * float64(modelProj[ge*hiddenDim+k])
					}
					pv[e] = dot * float64(projScale)
					sumSq += pv[e] * pv[e]
				}
				invScale := 1.0 / math.Sqrt(sumSq/float64(pleDim)+1e-6)
				for e := 0; e < pleDim; e++ {
					ge := layer*pleDim + e
					normedProj := pv[e] * invScale * float64(projNorm[e])
					tokVal := float64(tokEmbdRef[curTok*total+ge])
					want := float32((normedProj + tokVal*float64(tokScale)) * float64(invSqrt2))
					gi := (layer*N+p)*pleDim + e
					assert.InDeltaf(t, want, icbPLE[gi], 2e-2+5e-2*math.Abs(float64(want)), "ICB pos %d layer %d elem %d", p, layer, e)
					assert.InDeltaf(t, want, mkPLE[gi], 2e-2+5e-2*math.Abs(float64(want)), "MK pos %d layer %d elem %d", p, layer, e)
				}
			}
		}
	})

	t.Run("Metal_BatchedPLEUpdate", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			numLayers = 3
			pleDim    = 256
			hiddenDim = 256
			vocab     = 8
			N         = 5
		)
		total := numLayers * pleDim
		projScale := float32(1.0 / float64(hiddenDim))
		toks := []int32{2, 5, 0, 7, 3}

		inAll := make([]float32, N*hiddenDim)
		for p := 0; p < N; p++ {
			copy(inAll[p*hiddenDim:], harness.GenerateRandomFloats(int64(7400+p), hiddenDim, -1, 1))
		}
		modelProj := harness.GenerateRandomFloats(7402, total*hiddenDim, -0.05, 0.05)
		projNorm := harness.GenerateRandomFloats(7403, pleDim, 0.5, 1.5)
		tokEmbdF := harness.GenerateRandomFloats(7404, vocab*total, -0.1, 0.1)
		tokEmbdBytes, tokEmbdRef := packQ4KMatrix(t, tokEmbdF, vocab, total)

		offHidden := uint64(0)
		offPLE := uint64(N * hiddenDim)
		offTokIds := offPLE + uint64(numLayers*N*pleDim)
		totalAct := int(offTokIds) + N
		twb := totalAct + 64

		dModelProj := h.AllocAndUploadFloats(t, modelProj)
		defer h.Driver.Free(dModelProj)
		dProjNorm := h.AllocAndUploadFloats(t, projNorm)
		defer h.Driver.Free(dProjNorm)
		dTokEmbd := h.AllocAndUploadBytes(t, tokEmbdBytes)
		defer h.Driver.Free(dTokEmbd)

		r := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer r.Close()
		r.SetPLEBuffers(dTokEmbd, dModelProj, dProjNorm)
		kb := gprogram.NewProgramBuilder()
		kb.PLEUpdateWithScale(offHidden, offPLE, offTokIds, numLayers, pleDim, hiddenDim, projScale, gprogram.QUANT_Q_4_K)
		prog, err := kb.Build()
		require.NoError(t, err)
		require.NoError(t, r.EnsureBuffers(twb))
		uploadAct(t, h, r, 0, make([]float32, totalAct))
		uploadAct(t, h, r, offHidden, inAll)
		require.NoError(t, h.Driver.MemcpyH2D(
			r.ActivationPool().Offset(int64(offTokIds)*4, int64(N*4)),
			unsafe.Slice((*byte)(unsafe.Pointer(&toks[0])), N*4)))

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 16, ActiveBatchSize: N}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, r.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		got := downloadAct(t, h, r, offPLE, numLayers*N*pleDim)
		require.Truef(t, allFinite(got), "batched PLE NaN/Inf: %v", got[:8])

		invSqrt2 := float32(0.7071067811865475)
		tokScale := float32(math.Sqrt(float64(pleDim)))
		for p := 0; p < N; p++ {
			inA := inAll[p*hiddenDim : (p+1)*hiddenDim]
			curTok := int(toks[p])
			for layer := 0; layer < numLayers; layer++ {
				pv := make([]float64, pleDim)
				var sumSq float64
				for e := 0; e < pleDim; e++ {
					ge := layer*pleDim + e
					var dot float64
					for k := 0; k < hiddenDim; k++ {
						dot += float64(inA[k]) * float64(modelProj[ge*hiddenDim+k])
					}
					pv[e] = dot * float64(projScale)
					sumSq += pv[e] * pv[e]
				}
				invScale := 1.0 / math.Sqrt(sumSq/float64(pleDim)+1e-6)
				for e := 0; e < pleDim; e++ {
					ge := layer*pleDim + e
					normedProj := pv[e] * invScale * float64(projNorm[e])
					tokVal := float64(tokEmbdRef[curTok*total+ge])
					want := float32((normedProj + tokVal*float64(tokScale)) * float64(invSqrt2))

					gi := (layer*N+p)*pleDim + e
					assert.InDeltaf(t, want, got[gi], 2e-2+5e-2*math.Abs(float64(want)),
						"pos %d layer %d elem %d", p, layer, e)
				}
			}
		}
	})

	t.Run("ICBPLEUpdateBatched_RealGemma4EDims_Decode", func(t *testing.T) {
		testICBPLEUpdateBatched_RealGemma4EDims(t, 1)
	})

	t.Run("ICBPLEUpdateBatched_RealGemma4EDims_Prefill", func(t *testing.T) {
		testICBPLEUpdateBatched_RealGemma4EDims(t, 17)
	})

	t.Run("TorchPLEUpdateBatched", func(t *testing.T) {
		env := torchref.Shared(t)
		cases := []pleCase{
			{name: "fp32_single_row", fmt: "fp32", rows: 1, hidden: 512},
			{name: "fp32_rows5", fmt: "fp32", rows: 5, hidden: 512},
			{name: "fp32_rows17_hidden640", fmt: "fp32", rows: 17, hidden: 640},
			{name: "fp32_tiny_scale_eps_matters", fmt: "fp32", rows: 3, hidden: 512, scale: 0.003},
			{name: "fp32_ragged_k_514", fmt: "fp32", rows: 5, hidden: 514},
			{name: "fp32_rows48_grid_stride", fmt: "fp32", rows: 48, hidden: 512},
			{name: "fp16_table", fmt: "fp16", rows: 3, hidden: 512},
			{name: "bf16_table", fmt: "bf16", rows: 4, hidden: 512},
			{name: "q4_K_table", fmt: "q4_K", rows: 7, hidden: 512},
			{name: "q5_K_table", fmt: "q5_K", rows: 7, hidden: 512},
			{name: "q6_K_table", fmt: "q6_K", rows: 7, hidden: 512},
			{name: "q4_K_out_of_range_token_uses_row0", fmt: "q4_K", rows: 4, hidden: 512, negToken: true},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				pleTorchRun(t, env, bh, tc, 2e-4)
			})
		}
	})
}

func TestPLEUpdate(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Metal_PLEUpdate", func(t *testing.T) {
		const (
			numLayers = 3
			pleDim    = 256
			hiddenDim = 256
			vocab     = 4
			curTok    = 2
		)
		total := numLayers * pleDim
		projScale := float32(1.0 / float64(hiddenDim))

		inA := harness.GenerateRandomFloats(1601, hiddenDim, -1, 1)
		modelProj := harness.GenerateRandomFloats(1602, total*hiddenDim, -0.05, 0.05)
		projNorm := harness.GenerateRandomFloats(1603, pleDim, 0.5, 1.5)
		tokEmbdF := harness.GenerateRandomFloats(1604, vocab*total, -0.1, 0.1)
		tokEmbdBytes, tokEmbdRef := packQ4KMatrix(t, tokEmbdF, vocab, total)

		offHidden := uint64(0)
		offPLE := uint64(hiddenDim)
		offTokIds := offPLE + uint64(total)
		totalAct := int(offTokIds) + 4
		twb := totalAct + 64

		dModelProj := h.AllocAndUploadFloats(t, modelProj)
		defer h.Driver.Free(dModelProj)
		dProjNorm := h.AllocAndUploadFloats(t, projNorm)
		defer h.Driver.Free(dProjNorm)
		dTokEmbd := h.AllocAndUploadBytes(t, tokEmbdBytes)
		defer h.Driver.Free(dTokEmbd)

		kb := gprogram.NewProgramBuilder()
		kb.PLEUpdateWithScale(offHidden, offPLE, offTokIds, numLayers, pleDim, hiddenDim, projScale, gprogram.QUANT_Q_4_K)
		prog, err := kb.Build()
		require.NoError(t, err)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()
		runner.SetPLEBuffers(dTokEmbd, dModelProj, dProjNorm)
		require.NoError(t, runner.EnsureBuffers(twb))
		uploadAct(t, h, runner, 0, make([]float32, totalAct))
		uploadAct(t, h, runner, offHidden, inA)
		tokBuf := []int32{curTok}
		require.NoError(t, h.Driver.MemcpyH2D(
			runner.ActivationPool().Offset(int64(offTokIds)*4, 4),
			unsafe.Slice((*byte)(unsafe.Pointer(&tokBuf[0])), 4)))

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1, SampledToken: curTok}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		got := downloadAct(t, h, runner, offPLE, total)
		require.Truef(t, allFinite(got), "PLE update produced NaN/Inf: %v", got[:8])

		want := make([]float32, total)
		invSqrt2 := float32(0.7071067811865475)
		tokScale := float32(math.Sqrt(float64(pleDim)))
		for layer := 0; layer < numLayers; layer++ {
			pv := make([]float64, pleDim)
			var sumSq float64
			for p := 0; p < pleDim; p++ {
				ge := layer*pleDim + p
				var dot float64
				for k := 0; k < hiddenDim; k++ {
					dot += float64(inA[k]) * float64(modelProj[ge*hiddenDim+k])
				}
				pv[p] = dot * float64(projScale)
				sumSq += pv[p] * pv[p]
			}
			invScale := 1.0 / math.Sqrt(sumSq/float64(pleDim)+1e-6)
			for p := 0; p < pleDim; p++ {
				ge := layer*pleDim + p
				normedProj := pv[p] * invScale * float64(projNorm[p])
				tokVal := float64(tokEmbdRef[curTok*total+ge])
				want[ge] = float32((normedProj + tokVal*float64(tokScale)) * float64(invSqrt2))
			}
		}

		require.True(t, allFinite(want))
		harness.AssertCosineSimilarity(t, got, want, 0.999)
		for i := range want {
			assert.InDeltaf(t, want[i], got[i], 2e-2+5e-2*math.Abs(float64(want[i])), "layer %d elem %d", i/pleDim, i%pleDim)
		}
	})

	t.Run("Metal_PLEUpdateNoBuffersIsNoop", func(t *testing.T) {
		const numLayers, pleDim, hiddenDim = 2, 256, 256
		total := numLayers * pleDim
		offHidden := uint64(0)
		offPLE := uint64(hiddenDim)
		offTokIds := offPLE + uint64(total)
		totalAct := int(offTokIds) + 4
		twb := totalAct + 64

		sentinel := harness.GenerateRandomFloats(1701, total, -3, 3)

		kb := gprogram.NewProgramBuilder()
		kb.PLEUpdateWithScale(offHidden, offPLE, offTokIds, numLayers, pleDim, hiddenDim, 1.0/float32(hiddenDim), gprogram.QUANT_Q_4_K)
		prog, err := kb.Build()
		require.NoError(t, err)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()

		require.NoError(t, runner.EnsureBuffers(twb))
		uploadAct(t, h, runner, 0, make([]float32, totalAct))
		uploadAct(t, h, runner, offPLE, sentinel)

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		got := downloadAct(t, h, runner, offPLE, total)
		for i := range sentinel {
			assert.InDeltaf(t, sentinel[i], got[i], 1e-6, "PLEScratch[%d] was modified with no PLE buffers bound", i)
		}
	})

	t.Run("PLEUpdateGEMVMatchesOriginal", func(t *testing.T) {
		const numLayers, pleDim, hidden = 6, 256, 512
		total := numLayers * pleDim
		for _, tc := range []struct {
			name  string
			quant gprogram.VMQuantType
			rows  int
		}{
			{"fp32_rows9", gprogram.QUANT_FP_32, 9},
			{"q4k_rows16", gprogram.QUANT_Q_4_K, 16},
			{"q4k_rows21_two_chunks", gprogram.QUANT_Q_4_K, 21},
			{"q4k_rows3", gprogram.QUANT_Q_4_K, 3},
			{"q4k_single_row", gprogram.QUANT_Q_4_K, 1},
			{"q8_0_rows9", gprogram.QUANT_Q_8_0, 9},
		} {
			t.Run(tc.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()

				rows := tc.rows
				const vocab = 40

				embd := pleTestTable(tc.quant, vocab, total)
				proj := harness.GenerateRandomFloats(4, total*hidden, -0.05, 0.05)
				norm := harness.GenerateRandomFloats(5, pleDim, 0.5, 1.5)
				hiddenIn := harness.GenerateRandomFloats(6, rows*hidden, -2, 2)
				toks := make([]int32, rows)
				for i := range toks {
					toks[i] = int32((i * 7) % vocab)
				}

				offHid, offTok := 0, rows*hidden
				offOut := offTok + rows
				act := make([]float32, offOut+numLayers*rows*pleDim)
				copy(act, hiddenIn)
				for i, tk := range toks {
					act[offTok+i] = math.Float32frombits(uint32(tk))
				}

				run := func(d backend.GPUDriver, me backend.MathEngine, ctx backend.DriverContext) []float32 {
					dAct := allocFloats(t, d, act)
					defer d.Free(dAct)
					dEmbd, err := d.Alloc(int64(len(embd)))
					require.NoError(t, err)
					defer d.Free(dEmbd)
					require.NoError(t, d.MemcpyH2D(dEmbd, embd))
					dProj := allocFloats(t, d, proj)
					defer d.Free(dProj)
					dNorm := allocFloats(t, d, norm)
					defer d.Free(dNorm)
					st := make([]uint32, 16)
					st[3] = uint32(rows)
					dState, err := d.Alloc(64)
					require.NoError(t, err)
					defer d.Free(dState)
					require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
					dW, err := d.Alloc(4096)
					require.NoError(t, err)
					defer d.Free(dW)

					prog, err := gprogram.NewProgramBuilder().
						PLEUpdateWithScale(uint64(offHid), uint64(offOut), uint64(offTok), numLayers, pleDim, hidden, 0.0, tc.quant).Build()
					require.NoError(t, err)
					compiled, err := gcompile.CompileProgram(d, me.Module(), prog, gcompile.PlannedBuffers{
						ActPool: dAct, Weights: dW, State: dState,
						PLETokenEmbd: dEmbd, PLEModelProj: dProj, PLEProjNorm: dNorm, RowsPerSeq: 0,
					})
					require.NoError(t, err)
					require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, ctx.Stream, compiled.Resources))
					require.NoError(t, d.CommitDeferred(ctx.Stream))
					require.NoError(t, d.SynchronizeDevice())
					out := make([]float32, numLayers*rows*pleDim)
					require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dAct.Offset(int64(offOut)*4, int64(len(out))*4)))
					return out
				}

				cg, err := gpuer.New(gpuer.PLATFORM_CPU)
				require.NoError(t, err)
				defer cg.Close()
				cs, err := cg.Driver.CreateStream()
				require.NoError(t, err)
				want := run(cg.Driver, cg.Engine, backend.DriverContext{Driver: cg.Driver, Stream: cs})
				got := run(bh.D, bh.Me, bh.Ctx)
				var ss float64
				for _, v := range want {
					ss += float64(v) * float64(v)
				}
				rms := math.Sqrt(ss / float64(len(want)))
				require.Greater(t, rms, 0.0)
				bad, maxd := 0, 0.0
				for i := range want {
					dd := math.Abs(float64(got[i]) - float64(want[i]))
					maxd = math.Max(maxd, dd)
					if math.IsNaN(float64(got[i])) || dd > 2e-5*rms+1e-6 {
						bad++
					}
				}
				t.Logf("rms %.3g maxdiff %.3g bad %d/%d", rms, maxd, bad, len(want))
				require.Zero(t, bad)
			})
		}
	})

	t.Run("PLEUpdateWMMAMatchesOriginal", func(t *testing.T) {
		const numLayers, pleDim, hidden = 6, 256, 512
		total := numLayers * pleDim
		for _, tc := range []struct {
			name  string
			quant gprogram.VMQuantType
			rows  int
		}{
			{"fp32_tile64", gprogram.QUANT_FP_32, 64},
			{"q4k_ragged_70", gprogram.QUANT_Q_4_K, 70},
			{"q4k_single_row", gprogram.QUANT_Q_4_K, 1},
			{"q8_0_tile64", gprogram.QUANT_Q_8_0, 64},
			{"q8_0_ragged_70", gprogram.QUANT_Q_8_0, 70},
		} {
			t.Run(tc.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				rows := tc.rows
				const vocab = 40

				embd := pleTestTable(tc.quant, vocab, total)
				proj := harness.GenerateRandomFloats(4, total*hidden, -0.05, 0.05)
				norm := harness.GenerateRandomFloats(5, pleDim, 0.5, 1.5)
				hiddenIn := harness.GenerateRandomFloats(6, rows*hidden, -2, 2)
				toks := make([]int32, rows)
				for i := range toks {
					toks[i] = int32((i * 7) % vocab)
				}

				offHid, offTok := 0, rows*hidden
				offOut := offTok + rows
				act := make([]float32, offOut+numLayers*rows*pleDim)
				copy(act, hiddenIn)
				for i, tk := range toks {
					act[offTok+i] = math.Float32frombits(uint32(tk))
				}

				run := func(rowsPerSeq int) []float32 {
					dAct := bh.AllocFloats(t, act)
					defer d.Free(dAct)
					dEmbd, err := d.Alloc(int64(len(embd)))
					require.NoError(t, err)
					defer d.Free(dEmbd)
					require.NoError(t, d.MemcpyH2D(dEmbd, embd))
					dProj := bh.AllocFloats(t, proj)
					defer d.Free(dProj)
					dNorm := bh.AllocFloats(t, norm)
					defer d.Free(dNorm)
					st := make([]uint32, 16)
					st[3] = uint32(rows)
					dState, err := d.Alloc(64)
					require.NoError(t, err)
					defer d.Free(dState)
					require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
					dW, err := d.Alloc(4096)
					require.NoError(t, err)
					defer d.Free(dW)

					prog, err := gprogram.NewProgramBuilder().
						PLEUpdateWithScale(uint64(offHid), uint64(offOut), uint64(offTok), numLayers, pleDim, hidden, 0.0, tc.quant).Build()
					require.NoError(t, err)
					compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
						ActPool: dAct, Weights: dW, State: dState,
						PLETokenEmbd: dEmbd, PLEModelProj: dProj, PLEProjNorm: dNorm, RowsPerSeq: rowsPerSeq,
					})
					require.NoError(t, err)
					require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
					require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
					require.NoError(t, d.SynchronizeDevice())
					out := make([]float32, numLayers*rows*pleDim)
					require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dAct.Offset(int64(offOut)*4, int64(len(out))*4)))
					return out
				}

				want := run(0)
				got := run(16)
				var ss float64
				for _, v := range want {
					ss += float64(v) * float64(v)
				}
				rms := math.Sqrt(ss / float64(len(want)))
				require.Greater(t, rms, 0.0)
				bad, maxd := 0, 0.0
				for i := range want {
					dd := math.Abs(float64(got[i]) - float64(want[i]))
					maxd = math.Max(maxd, dd)
					if math.IsNaN(float64(got[i])) || dd > 1e-2*rms+1e-4 {
						bad++
					}
				}
				t.Logf("rms %.3g maxdiff %.3g bad %d/%d", rms, maxd, bad, len(want))
				require.Zero(t, bad)
			})
		}
	})

	t.Run("TorchPLEProjWMMAFinish", func(t *testing.T) {
		env := torchref.Shared(t)
		cases := []pleCase{
			{name: "fp32_rows16_tile_boundary", fmt: "fp32", rows: 16, hidden: 512},
			{name: "fp32_rows17", fmt: "fp32", rows: 17, hidden: 512},
			{name: "fp32_rows64_hidden640", fmt: "fp32", rows: 64, hidden: 640},
			{name: "fp32_ragged_k_514", fmt: "fp32", rows: 20, hidden: 514},
			{name: "fp32_rows300_second_m_tile", fmt: "fp32", rows: 300, hidden: 512},
			{name: "fp32_rows1_partial_tile", fmt: "fp32", rows: 1, hidden: 512},
			{name: "fp32_rows15_partial_tile", fmt: "fp32", rows: 15, hidden: 512},
			{name: "fp32_tiny_scale_eps_matters", fmt: "fp32", rows: 20, hidden: 512, scale: 0.003},
			{name: "fp16_table", fmt: "fp16", rows: 16, hidden: 512},
			{name: "bf16_table", fmt: "bf16", rows: 33, hidden: 512},
			{name: "q4_K_ragged_70", fmt: "q4_K", rows: 70, hidden: 512},
			{name: "q5_K_table", fmt: "q5_K", rows: 20, hidden: 512},
			{name: "q6_K_table", fmt: "q6_K", rows: 20, hidden: 512},
			{name: "q4_K_out_of_range_token_uses_row0", fmt: "q4_K", rows: 18, hidden: 512, negToken: true},
		}
		for _, tc := range cases {
			tc.runtimeRM = 16
			t.Run(tc.name, func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				// fp16 operand tiles with fp32 accumulation: measured error ~4e-4 of output RMS, 3e-3 keeps margin yet catches a wrong eps, gamma or row offset.
				pleTorchRun(t, env, bh, tc, 3e-3)
			})
		}
	})

	t.Run("NNShaders_PLEUpdate", func(t *testing.T) {
		numLayers := 42
		pleDim := 256
		hiddenDim := 2560
		curTok := int32(105)
		totalPLEElements := numLayers * pleDim

		inA := harness.GenerateRandomFloats(6001, hiddenDim, -1.0, 1.0)

		vocabSize := 256
		pleEmbdData := harness.GenerateRandomFloats(6002, vocabSize*totalPLEElements, -0.5, 0.5)
		pleModelProjData := harness.GenerateRandomFloats(6003, totalPLEElements*hiddenDim, -0.05, 0.05)
		pleProjNormData := harness.GenerateRandomFloats(6004, pleDim, 0.8, 1.2)

		dPleEmbd := h.AllocAndUploadFloats(t, pleEmbdData)
		dPleProj := h.AllocAndUploadFloats(t, pleModelProjData)
		dPleNorm := h.AllocAndUploadFloats(t, pleProjNormData)

		defer func() {
			_ = h.Driver.Free(dPleEmbd)
			_ = h.Driver.Free(dPleProj)
			_ = h.Driver.Free(dPleNorm)
		}()

		pyScript := fmt.Sprintf(`
import math
import numpy as np
import torch

in_a = in_a_val.view(1, %d)
tok_emb = ple_emb_val.view(%d, %d)[%d].view(%d, %d)
proj_w = ple_proj_val.view(%d, %d)
proj_norm_g = ple_norm_val.view(%d)

# Step A: Projections: (in_a / sqrt(hidden_dim)) @ proj_w.T
proj_out = torch.matmul(in_a / math.sqrt(%d), proj_w.t()).view(%d, %d)

# Step B: RMSNorm per layer
rms = torch.rsqrt(torch.mean(proj_out ** 2, dim=-1, keepdim=True) + 1e-6)
normed_proj = proj_out * rms * proj_norm_g

# Step C: Combine with tok_emb * sqrt(ple_dim)
tok_val = tok_emb * math.sqrt(%d)
out = (tok_val + normed_proj) / math.sqrt(2.0)
result = out.view(-1).numpy()
`, hiddenDim, vocabSize, totalPLEElements, curTok, numLayers, pleDim, totalPLEElements, hiddenDim, pleDim, hiddenDim, numLayers, pleDim, pleDim)

		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{
			"in_a_val":     inA,
			"ple_emb_val":  pleEmbdData,
			"ple_proj_val": pleModelProjData,
			"ple_norm_val": pleProjNormData,
		})

		offHidden := uint64(0)
		offPLE := uint64(hiddenDim)
		offTokIds := offPLE + uint64(totalPLEElements)
		totalAct := int(offTokIds) + 4
		twb := totalAct + 64

		builder := gprogram.NewProgramBuilder()
		builder.PLEUpdate(offHidden, offPLE, offTokIds, numLayers, pleDim, hiddenDim, gprogram.QUANT_FP_32)
		prog, errProg := builder.Build()
		require.NoError(t, errProg)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()
		runner.SetPLEBuffers(dPleEmbd, dPleProj, dPleNorm)
		require.NoError(t, runner.EnsureBuffers(twb))
		uploadAct(t, h, runner, offHidden, inA)
		tokArr := []int32{curTok}
		require.NoError(t, h.Driver.MemcpyH2D(
			runner.ActivationPool().Offset(int64(offTokIds)*4, 4),
			unsafe.Slice((*byte)(unsafe.Pointer(&tokArr[0])), 4)))

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1, SampledToken: curTok}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		actualOut := downloadAct(t, h, runner, offPLE, totalPLEElements)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < totalPLEElements; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})
}

func packQ5KRandomRows(t *testing.T, rows, totalElements int) ([]byte, []float32) {
	t.Helper()
	require.Equal(t, 0, totalElements%256, "Q5_K requires totalElements %% 256 == 0")
	const blkBytes = 176
	blocksPerRow := totalElements / 256
	rowBytes := blocksPerRow * blkBytes
	buf := make([]byte, rows*rowBytes)
	fixtures.FillWellFormedKBlocks(buf, blkBytes)

	ref := make([]float32, rows*totalElements)
	dummyX := make([]float32, totalElements)
	for i := range dummyX {
		dummyX[i] = 1.0
	}
	for r := 0; r < rows; r++ {
		row := buf[r*rowBytes : (r+1)*rowBytes]
		for i := 0; i < totalElements; i++ {
			sb := i / 256
			blk := row[sb*blkBytes : sb*blkBytes+blkBytes]
			d := float64(half2float(uint16(blk[0]) | uint16(blk[1])<<8))
			dmin := float64(half2float(uint16(blk[2]) | uint16(blk[3])<<8))
			scales, qh, qs := blk[4:16], blk[16:48], blk[48:176]
			j := i % 256
			s := j / 32
			l := j % 32
			sc, mn := scaleMinK4(s, scales)
			nib := qs[(s/2)*32+l]
			q := int(nib & 0x0F)
			if s%2 == 1 {
				q = int(nib >> 4)
			}
			q |= int((qh[l]>>uint(s))&1) << 4
			ref[r*totalElements+i] = float32(float64(q)*d*float64(sc) - dmin*float64(mn))
		}
	}
	return buf, ref
}

func testICBPLEUpdateBatched_RealGemma4EDims(t *testing.T, batchSize int) {
	h := harness.New(t)
	defer h.Close()

	const (
		numLayers = 42
		pleDim    = 256
		hiddenDim = 2560
		vocab     = 11
	)
	total := numLayers * pleDim
	projScale := float32(1.0 / float64(hiddenDim))

	toks := make([]int32, batchSize)
	for i := range toks {
		toks[i] = int32((i*3 + 1) % vocab)
	}

	inAll := make([]float32, batchSize*hiddenDim)
	for p := 0; p < batchSize; p++ {
		copy(inAll[p*hiddenDim:], harness.GenerateRandomFloats(int64(9100+p), hiddenDim, -1, 1))
	}
	modelProj := harness.GenerateRandomFloats(9200, total*hiddenDim, -0.05, 0.05)
	projNorm := harness.GenerateRandomFloats(9300, pleDim, 0.5, 1.5)
	tokEmbdBytes, tokEmbdRef := packQ5KRandomRows(t, vocab, total)

	offHidden := uint64(0)
	offPLE := uint64(batchSize * hiddenDim)
	offTokIds := offPLE + uint64(numLayers*batchSize*pleDim)
	totalAct := int64(offTokIds) + int64(batchSize)

	dModelProj := h.AllocAndUploadFloats(t, modelProj)
	defer h.Driver.Free(dModelProj)
	dProjNorm := h.AllocAndUploadFloats(t, projNorm)
	defer h.Driver.Free(dProjNorm)
	dTokEmbd := h.AllocAndUploadBytes(t, tokEmbdBytes)
	defer h.Driver.Free(dTokEmbd)

	kb := gprogram.NewProgramBuilder()
	kb.PLEUpdateWithScale(offHidden, offPLE, offTokIds, numLayers, pleDim, hiddenDim, projScale, gprogram.QUANT_Q_5_K)
	prog, err := kb.Build()
	require.NoError(t, err)

	actBuf, err := h.Driver.Alloc(totalAct * 4)
	require.NoError(t, err)
	defer h.Driver.Free(actBuf)
	require.NoError(t, h.Driver.MemcpyH2D(actBuf, make([]byte, totalAct*4)))
	require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offHidden)*4, int64(len(inAll))*4), unsafe.Slice((*byte)(unsafe.Pointer(&inAll[0])), len(inAll)*4)))
	require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offTokIds)*4, int64(batchSize)*4), unsafe.Slice((*byte)(unsafe.Pointer(&toks[0])), batchSize*4)))

	st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 64, ActiveBatchSize: int32(batchSize), EOSTokenID: -1, MaxTokensToGen: 1}
	dState, err := h.Driver.Alloc(int64(unsafe.Sizeof(st)))
	require.NoError(t, err)
	defer h.Driver.Free(dState)
	require.NoError(t, h.Driver.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st)), int(unsafe.Sizeof(st)))))

	compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
		ActPool: actBuf, State: dState,
		PLETokenEmbd: dTokEmbd, PLEModelProj: dModelProj, PLEProjNorm: dProjNorm,
	})
	require.NoError(t, err)
	require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)
	icbPLE := h.DownloadFloats(t, actBuf.Offset(int64(offPLE)*4, int64(numLayers*batchSize*pleDim)*4), numLayers*batchSize*pleDim)
	require.Truef(t, allFinite(icbPLE), "ICB batched PLE (real dims, Q5_K) NaN/Inf: %v", icbPLE[:8])

	invSqrt2 := float32(0.7071067811865475)
	tokScale := float32(math.Sqrt(float64(pleDim)))
	var maxAbsDiff, maxAbsWant float64
	for p := 0; p < batchSize; p++ {
		inA := inAll[p*hiddenDim : (p+1)*hiddenDim]
		curTok := int(toks[p])
		for layer := 0; layer < numLayers; layer++ {
			pv := make([]float64, pleDim)
			var sumSq float64
			for e := 0; e < pleDim; e++ {
				ge := layer*pleDim + e
				var dot float64
				for k := 0; k < hiddenDim; k++ {
					dot += float64(inA[k]) * float64(modelProj[ge*hiddenDim+k])
				}
				pv[e] = dot * float64(projScale)
				sumSq += pv[e] * pv[e]
			}
			invScale := 1.0 / math.Sqrt(sumSq/float64(pleDim)+1e-6)
			for e := 0; e < pleDim; e++ {
				ge := layer*pleDim + e
				normedProj := pv[e] * invScale * float64(projNorm[e])
				tokVal := float64(tokEmbdRef[curTok*total+ge])
				want := float32((normedProj + tokVal*float64(tokScale)) * float64(invSqrt2))
				gi := (layer*batchSize+p)*pleDim + e
				diff := math.Abs(float64(want) - float64(icbPLE[gi]))
				if diff > maxAbsDiff {
					maxAbsDiff = diff
				}
				if a := math.Abs(float64(want)); a > maxAbsWant {
					maxAbsWant = a
				}
				assert.InDeltaf(t, want, icbPLE[gi], 2e-2+5e-2*math.Abs(float64(want)),
					"batchSize=%d pos %d layer %d elem %d", batchSize, p, layer, e)
			}
		}
	}
	t.Logf("batchSize=%d maxAbsDiff=%v maxAbsWant=%v", batchSize, maxAbsDiff, maxAbsWant)
}

// pleTestTable is a well-formed per-layer token-embedding table of vocab rows of total values in the given format: FP32, Q8_0 (34-byte blocks of an fp16 scale and 32 int8) or a Q4_K superblock layout.
func pleTestTable(quant gprogram.VMQuantType, vocab, total int) []byte {
	switch quant {
	case gprogram.QUANT_FP_32:
		return harness.FloatBytes(harness.GenerateRandomFloats(3, vocab*total, -0.5, 0.5))
	case gprogram.QUANT_Q_8_0:
		const blk = 34
		blocks := vocab * (total / 32)
		out := make([]byte, blocks*blk)
		rnd := harness.GenerateRandomFloats(3, blocks*32, -127, 127)
		for b := 0; b < blocks; b++ {
			out[b*blk], out[b*blk+1] = 0x66, 0x2E // fp16 0.1
			for i := 0; i < 32; i++ {
				out[b*blk+2+i] = byte(int8(rnd[b*32+i]))
			}
		}
		return out
	}
	numSB := (total + 255) / 256
	out := make([]byte, vocab*numSB*144)
	fixtures.FillWellFormedKBlocks(out, 144)
	return out
}

func allocFloats(t *testing.T, d backend.GPUDriver, v []float32) backend.DevicePtr {
	t.Helper()
	p, err := d.Alloc(int64(len(v)) * 4)
	require.NoError(t, err)
	require.NoError(t, d.MemcpyH2D(p, harness.FloatBytes(v)))
	return p
}

const pleTorchScript = `
import numpy as np, torch, torch.nn.functional as F, protocol, dequant
ins, p, blobs = protocol.load()
L, D, H, V, R = int(p["L"]), int(p["D"]), int(p["H"]), int(p["V"]), int(p["R"])
fmt = p["fmt"]
scale = float(p["scale"]) if float(p["scale"]) != 0.0 else 1.0 / np.sqrt(H)
x = torch.from_numpy(np.asarray(ins["x"], dtype=np.float64)).reshape(R, H)
W = torch.from_numpy(np.asarray(ins["proj"], dtype=np.float64)).reshape(L * D, H)
g = torch.from_numpy(np.asarray(ins["norm"], dtype=np.float64))
toks = np.asarray(ins["toks"], dtype=np.float64).astype(np.int64)
toks = np.where((toks < 0) | (toks >= 262144), 0, toks)
if fmt == "fp32":
    table = np.asarray(ins["emb"], dtype=np.float64).reshape(V, L * D)
elif fmt == "fp16":
    table = np.frombuffer(blobs["emb"].tobytes(), dtype="<f2").astype(np.float64).reshape(V, L * D)
elif fmt == "bf16":
    u = np.frombuffer(blobs["emb"].tobytes(), dtype="<u2").astype(np.uint32) << 16
    table = u.view(np.float32).astype(np.float64).reshape(V, L * D)
else:
    table = dequant.dequant_matrix(fmt, blobs["emb"], V, L * D)
table = torch.from_numpy(np.ascontiguousarray(table))
proj = (x @ W.T) * scale
proj = proj.reshape(R, L, D)
normed = F.rms_norm(proj, (D,), weight=g, eps=1e-6)
tok = table[torch.from_numpy(toks)].reshape(R, L, D) * float(np.sqrt(D))
out = (normed + tok) / float(np.sqrt(2.0))
protocol.save(y=out.permute(1, 0, 2).contiguous().numpy())
`

type pleCase struct {
	name      string
	fmt       string // fp32 | fp16 | bf16 | q4_K | q5_K | q6_K
	rows      int
	hidden    int
	scale     float32 // 0 => 1/sqrt(hidden)
	negToken  bool    // out-of-range token ids (-1 at position 1, 262144 at position 2) fall back to row 0
	runtimeRM int     // RowsPerSeq handed to the compiler (0: batched kernel, >=16: GEMM form)
}

// pleTorchQuant maps the script format name to the program quant type and the K-block size in bytes.
func pleTorchQuant(f string) (gprogram.VMQuantType, int) {
	switch f {
	case "fp16":
		return gprogram.QUANT_FP_16, 0
	case "bf16":
		return gprogram.QUANT_BF_16, 0
	case "q4_K":
		return gprogram.QUANT_Q_4_K, 144
	case "q5_K":
		return gprogram.QUANT_Q_5_K, 176
	case "q6_K":
		return gprogram.QUANT_Q_6_K, 210
	}
	return gprogram.QUANT_FP_32, 0
}

func pleHalfBits(v float32) uint16 {
	b := math.Float32bits(v)
	sign := uint16(b>>16) & 0x8000
	exp := int((b>>23)&0xFF) - 127 + 15
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7BFF
	}
	return sign | uint16(exp)<<10 | uint16((b>>13)&0x3FF)
}

func pleShrinkKQuantScales(buf []byte, blockSize int) {
	x := uint32(0x1234ABCD)
	next := func() uint32 {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		return x
	}
	put := func(off int) {
		r := next()
		h := uint16(1+(r&1))<<10 | uint16(r>>8)&0x03FF
		buf[off], buf[off+1] = byte(h), byte(h>>8)
	}
	for off := 0; off+blockSize <= len(buf); off += blockSize {
		switch blockSize {
		case 144, 176:
			put(off)
			put(off + 2)
		case 210:
			put(off + 208)
		}
	}
}

// pleTorchRun builds the inputs of tc, runs the GPU program and the torch reference and compares.
func pleTorchRun(t *testing.T, env *torchref.Env, bh *harness.Raw, tc pleCase, relTol float64) {
	t.Helper()
	const numLayers, pleDim, vocab = 6, 256, 40
	total := numLayers * pleDim
	hidden, rows := tc.hidden, tc.rows
	quant, kBlk := pleTorchQuant(tc.fmt)

	var embd []byte
	tensors := map[string]torchref.Tensor{}
	blobs := map[string][]byte{}
	switch tc.fmt {
	case "fp32":
		f := harness.GenerateRandomFloats(3, vocab*total, -0.5, 0.5)
		embd = harness.FloatBytes(f)
		tensors["emb"] = torchref.T(f, vocab*total)
	case "fp16", "bf16":
		f := harness.GenerateRandomFloats(3, vocab*total, -0.5, 0.5)
		embd = make([]byte, vocab*total*2)
		for i, v := range f {
			var h uint16
			if tc.fmt == "fp16" {
				h = pleHalfBits(v)
			} else {
				h = uint16(math.Float32bits(v) >> 16)
			}
			embd[2*i], embd[2*i+1] = byte(h), byte(h>>8)
		}
		blobs["emb"] = embd
	default:
		numSB := (total + 255) / 256
		embd = make([]byte, vocab*numSB*kBlk)
		fixtures.FillWellFormedKBlocks(embd, kBlk)
		pleShrinkKQuantScales(embd, kBlk)
		blobs["emb"] = embd
	}
	proj := harness.GenerateRandomFloats(4, total*hidden, -0.05, 0.05)
	norm := harness.GenerateRandomFloats(5, pleDim, 0.5, 1.5)
	hiddenIn := harness.GenerateRandomFloats(6, rows*hidden, -2, 2)
	toks := make([]int32, rows)
	for i := range toks {
		toks[i] = int32((i*7 + 3) % vocab)
	}
	if tc.negToken && rows > 1 {
		toks[1] = -1
	}
	if tc.negToken && rows > 2 {
		toks[2] = 262144
	}
	tokF := make([]float32, rows)
	for i, tk := range toks {
		tokF[i] = float32(tk)
	}
	tensors["x"] = torchref.T(hiddenIn, rows, hidden)
	tensors["proj"] = torchref.T(proj, total, hidden)
	tensors["norm"] = torchref.T(norm, pleDim)
	tensors["toks"] = torchref.T(tokF, rows)
	ref := env.RunWithBlobs(t, pleTorchScript, map[string]any{
		"L": numLayers, "D": pleDim, "H": hidden, "V": vocab, "R": rows, "fmt": tc.fmt, "scale": float64(tc.scale),
	}, tensors, blobs)
	want := ref["y"].Data
	require.Len(t, want, numLayers*rows*pleDim)

	d := bh.D
	offTok := rows * hidden
	offOut := offTok + rows
	act := make([]float32, offOut+numLayers*rows*pleDim)
	copy(act, hiddenIn)
	for i, tk := range toks {
		act[offTok+i] = math.Float32frombits(uint32(tk))
	}
	dAct := bh.AllocFloats(t, act)
	defer d.Free(dAct)
	dEmbd, err := d.Alloc(int64(len(embd)))
	require.NoError(t, err)
	defer d.Free(dEmbd)
	require.NoError(t, d.MemcpyH2D(dEmbd, embd))
	dProj := bh.AllocFloats(t, proj)
	defer d.Free(dProj)
	dNorm := bh.AllocFloats(t, norm)
	defer d.Free(dNorm)
	st := make([]uint32, 16)
	st[3] = uint32(rows) // ActiveBatchSize
	dState, err := d.Alloc(64)
	require.NoError(t, err)
	defer d.Free(dState)
	require.NoError(t, d.MemcpyH2D(dState, unsafe.Slice((*byte)(unsafe.Pointer(&st[0])), 64)))
	dW, err := d.Alloc(4096)
	require.NoError(t, err)
	defer d.Free(dW)

	prog, err := gprogram.NewProgramBuilder().
		PLEUpdateWithScale(0, uint64(offOut), uint64(offTok), numLayers, pleDim, hidden, tc.scale, quant).Build()
	require.NoError(t, err)
	compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{
		ActPool: dAct, Weights: dW, State: dState,
		PLETokenEmbd: dEmbd, PLEModelProj: dProj, PLEProjNorm: dNorm, RowsPerSeq: tc.runtimeRM,
	})
	require.NoError(t, err)
	require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
	require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, d.SynchronizeDevice())
	got := make([]float32, numLayers*rows*pleDim)
	require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&got[0])), len(got)*4),
		dAct.Offset(int64(offOut)*4, int64(len(got))*4)))
	assertCloseRMS(t, got, want, relTol, "PLE "+tc.name)
}
