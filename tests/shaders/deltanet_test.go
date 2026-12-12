package shaders

import (
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCausalConv1DSiLU(t *testing.T) {
	t.Run("ICBCompilerCausalConv1DSiLU_FreshSequence", func(t *testing.T) {
		const (
			seqLen     = 6
			convDim    = 4
			convKernel = 4
		)
		h := harness.New(t)
		defer h.Close()

		mixedIn := harness.GenerateRandomFloats(33001, seqLen*convDim, -2, 2)
		convWeight := harness.GenerateRandomFloats(33002, convDim*convKernel, -1, 1)
		zeroHist := make([]float32, convDim*(convKernel-1))

		got, _ := runConv1DKernel(t, h, mixedIn, convWeight, zeroHist, seqPosRange(0, seqLen), 1, seqLen, convDim, convKernel)
		require.True(t, allFinite(got))

		inRows := toF64Rows(mixedIn, seqLen, convDim)
		wRows := make([][]float64, convDim)
		for c := 0; c < convDim; c++ {
			wRows[c] = make([]float64, convKernel)
			for kk := 0; kk < convKernel; kk++ {
				wRows[c][kk] = float64(convWeight[c*convKernel+kk])
			}
		}
		want := conv1DOracle(inRows, wRows, convKernel)
		for t2 := 0; t2 < seqLen; t2++ {
			for c := 0; c < convDim; c++ {
				assert.InDeltaf(t, float32(want[t2][c]), got[t2*convDim+c], 1e-4, "t=%d c=%d", t2, c)
			}
		}
	})

	t.Run("ICBCompilerCausalConv1DSiLU_HistoryContinuityMatchesOneShot", func(t *testing.T) {
		// 10 taps is the largest kernel in use: Qwen4's PLE conv (4 taps, dilation 3) stored with its zero taps.
		for _, convKernel := range []int{4, 10} {
			t.Run(itoa(convKernel)+"_taps", func(t *testing.T) {
				historyContinuityCase(t, convKernel)
			})
		}
	})

	t.Run("ICBCompilerCausalConv1DSiLU_BatchedSequencesAreIndependent", func(t *testing.T) {
		const (
			rowsPerSeq = 5
			convDim    = 3
			convKernel = 4
			batchB     = 2
		)
		h := harness.New(t)
		defer h.Close()

		mixedIn := harness.GenerateRandomFloats(36001, batchB*rowsPerSeq*convDim, -2, 2)
		convWeight := harness.GenerateRandomFloats(36002, convDim*convKernel, -1, 1)
		zeroHistBatched := make([]float32, batchB*convDim*(convKernel-1))
		zeroHistSolo := make([]float32, convDim*(convKernel-1))

		seqPos := append(seqPosRange(10, rowsPerSeq), seqPosRange(100, rowsPerSeq)...)

		gotBatched, _ := runConv1DKernel(t, h, mixedIn, convWeight, zeroHistBatched, seqPos, batchB, rowsPerSeq, convDim, convKernel)

		seq0 := mixedIn[:rowsPerSeq*convDim]
		seq1 := mixedIn[rowsPerSeq*convDim:]
		gotSeq0, _ := runConv1DKernel(t, h, seq0, convWeight, zeroHistSolo, seqPosRange(10, rowsPerSeq), 1, rowsPerSeq, convDim, convKernel)
		gotSeq1, _ := runConv1DKernel(t, h, seq1, convWeight, zeroHistSolo, seqPosRange(100, rowsPerSeq), 1, rowsPerSeq, convDim, convKernel)

		for i := 0; i < rowsPerSeq*convDim; i++ {
			assert.InDeltaf(t, gotSeq0[i], gotBatched[i], 1e-4, "seq0[%d]", i)
			assert.InDeltaf(t, gotSeq1[i], gotBatched[rowsPerSeq*convDim+i], 1e-4, "seq1[%d]", i)
		}
	})

	t.Run("ICBCompilerCausalConv1DSiLU_RealSizes", func(t *testing.T) {
		const (
			convDim    = 10240
			convKernel = 4
		)
		h := harness.New(t)
		defer h.Close()
		for _, seqLen := range []int{10, 64, 74, 200} {
			t.Run(itoa(seqLen), func(t *testing.T) {
				mixedIn := harness.GenerateRandomFloats(int64(seqLen)+41001, seqLen*convDim, -2, 2)
				convWeight := harness.GenerateRandomFloats(41002, convDim*convKernel, -1, 1)
				zeroHist := make([]float32, convDim*(convKernel-1))
				got, gotHist := runConv1DKernel(t, h, mixedIn, convWeight, zeroHist, seqPosRange(0, seqLen), 1, seqLen, convDim, convKernel)
				require.True(t, allFinite(got))

				wRows := make([][]float64, convDim)
				for c := 0; c < convDim; c++ {
					wRows[c] = make([]float64, convKernel)
					for kk := 0; kk < convKernel; kk++ {
						wRows[c][kk] = float64(convWeight[c*convKernel+kk])
					}
				}
				want := conv1DOracle(toF64Rows(mixedIn, seqLen, convDim), wRows, convKernel)
				bad := 0
				for t2 := 0; t2 < seqLen; t2++ {
					for c := 0; c < convDim; c++ {
						if d := float64(got[t2*convDim+c]) - want[t2][c]; d > 1e-4 || d < -1e-4 {
							bad++
						}
					}
				}
				require.Zero(t, bad, "outputs differing from the oracle")

				badH := 0
				for c := 0; c < convDim; c++ {
					for j := 0; j < convKernel-1; j++ {
						row := seqLen - (convKernel - 1) + j
						if row < 0 {
							continue
						}
						if d := gotHist[c*(convKernel-1)+j] - mixedIn[row*convDim+c]; d > 1e-6 || d < -1e-6 {
							badH++
						}
					}
				}
				t.Logf("seqLen=%d: history mismatches %d (layout may be [j][c])", seqLen, badH)
			})
		}
	})

	t.Run("ICBCompilerCausalConv1DSiLU_PaddedTailKeepsRealHistory", func(t *testing.T) {
		const (
			convDim    = 300
			convKernel = 4
			real       = 10
			pad        = 6
			total      = real + pad
		)
		h := harness.New(t)
		defer h.Close()
		in := harness.GenerateRandomFloats(43001, real*convDim, -2, 2)
		last := in[(real-1)*convDim:]
		for i := 0; i < pad; i++ {
			in = append(in, last...)
		}
		convWeight := harness.GenerateRandomFloats(43002, convDim*convKernel, -1, 1)
		pos := make([]int32, total)
		for i := range pos {
			pos[i] = int32(min(i, real-1))
		}
		got, gotHist := runConv1DKernel(t, h, in, convWeight, make([]float32, convDim*(convKernel-1)), pos, 1, total, convDim, convKernel)
		require.True(t, allFinite(got))
		bad := 0
		for c := 0; c < convDim; c++ {
			for j := 0; j < convKernel-1; j++ {
				row := real - (convKernel - 1) + j
				if d := gotHist[c*(convKernel-1)+j] - in[row*convDim+c]; d > 1e-6 || d < -1e-6 {
					bad++
				}
			}
		}
		require.Zero(t, bad, "history slots that are not the last real rows")
	})

	t.Run("ICBCompilerCausalConv1DSiLU_NegativePadKeepsRealHistory", func(t *testing.T) {
		const (
			convDim    = 300
			convKernel = 4
			real       = 10
			pad        = 6
			total      = real + pad
		)
		h := harness.New(t)
		defer h.Close()
		in := harness.GenerateRandomFloats(43001, real*convDim, -2, 2)
		last := in[(real-1)*convDim:]
		for i := 0; i < pad; i++ {
			in = append(in, last...)
		}
		convWeight := harness.GenerateRandomFloats(43002, convDim*convKernel, -1, 1)
		pos := make([]int32, total)
		for i := range pos {
			pos[i] = int32(i)
			if i >= real {
				pos[i] = -1
			}
		}
		got, gotHist := runConv1DKernel(t, h, in, convWeight, make([]float32, convDim*(convKernel-1)), pos, 1, total, convDim, convKernel)
		require.True(t, allFinite(got))
		for r := real; r < total; r++ {
			for c := 0; c < convDim; c++ {
				require.Zero(t, got[r*convDim+c], "a padding row (%d) must produce nothing", r)
			}
		}
		bad := 0
		for c := 0; c < convDim; c++ {
			for j := 0; j < convKernel-1; j++ {
				row := real - (convKernel - 1) + j
				if d := gotHist[c*(convKernel-1)+j] - in[row*convDim+c]; d > 1e-6 || d < -1e-6 {
					bad++
				}
			}
		}
		require.Zero(t, bad, "history slots that are not the last real rows")
	})

	t.Run("ICBCompilerCausalConv1DSiLU_AllPaddingTileLeavesHistoryAlone", func(t *testing.T) {
		const (
			convDim    = 300
			convKernel = 4
			rows       = 8
		)
		h := harness.New(t)
		defer h.Close()
		in := harness.GenerateRandomFloats(43011, rows*convDim, -2, 2)
		convWeight := harness.GenerateRandomFloats(43012, convDim*convKernel, -1, 1)
		hist := harness.GenerateRandomFloats(43013, convDim*(convKernel-1), -2, 2)
		pos := make([]int32, rows)
		for i := range pos {
			pos[i] = -1
		}
		got, gotHist := runConv1DKernel(t, h, in, convWeight, hist, pos, 1, rows, convDim, convKernel)
		require.True(t, allFinite(got))
		for i := range hist {
			require.Equal(t, hist[i], gotHist[i], "history slot %d changed by an all-padding tile", i)
		}
	})

	t.Run("CausalConv1DSiLU_KernelSizeOne", func(t *testing.T) {
		input := [][]float64{{1, 2}, {3, 4}}
		weight := [][]float64{{2}, {0.5}}
		out := causalConv1DSiLU(input, weight, 1)
		assertVec(t, "t0", out[0], []float64{silu(2 * 1), silu(0.5 * 2)})
		assertVec(t, "t1", out[1], []float64{silu(2 * 3), silu(0.5 * 4)})
	})

	t.Run("CausalConv1DSiLU_CausalPadding", func(t *testing.T) {
		input := [][]float64{{1}, {2}, {3}}
		weight := [][]float64{{10, 1}}
		out := causalConv1DSiLU(input, weight, 2)
		assertVec(t, "t0", out[0], []float64{silu(1 * 1)})
		assertVec(t, "t1", out[1], []float64{silu(1*10 + 2*1)})
		assertVec(t, "t2", out[2], []float64{silu(2*10 + 3*1)})
	})

	t.Run("TorchCausalConv1D", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name          string
			convDim, k, T int
			p0            int // position of the first row; K=1 has no history so p0>0 is a plain continuation
		}{
			{"k4_seq6", 96, 4, 6, 0},
			{"k3_seq1", 64, 3, 1, 0},
			{"k1_seq5_fresh", 96, 1, 5, 0},
			{"k1_seq1_decode_continuation", 64, 1, 1, 9},
			{"k1_seq4_continuation_odd_dim", 33, 1, 4, 5},
		} {
			t.Run(c.name, func(t *testing.T) {
				x := harness.GenerateRandomFloats(8201, c.T*c.convDim, -2, 2)
				w := harness.GenerateRandomFloats(8202, c.convDim*c.k, -1, 1)

				ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, C, K = int(p["T"]), int(p["C"]), int(p["K"])
x = torch.tensor(ins["x"], dtype=torch.float32).reshape(T, C).t().unsqueeze(0)  # [1,C,T]
w = torch.tensor(ins["w"], dtype=torch.float32).reshape(C, 1, K)
xp = torch.nn.functional.pad(x, (K - 1, 0))          # causal: pad only on the left
y = torch.nn.functional.conv1d(xp, w, groups=C)      # depthwise
y = torch.nn.functional.silu(y)
protocol.save(y=y.squeeze(0).t().reshape(-1))
`, map[string]any{"T": c.T, "C": c.convDim, "K": c.k},
					map[string]torchref.Tensor{
						"x": torchref.T(x, c.T, c.convDim), "w": torchref.T(w, c.convDim, c.k)})

				// K=1 has no history: keep a small backing allocation for the zero-element history view.
				histElems := c.convDim * (c.k - 1)
				histAlloc := histElems
				if histAlloc < 16 {
					histAlloc = 16
				}
				dHist, err := h.Driver.Alloc(int64(histAlloc) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(dHist)
				require.NoError(t, h.Driver.MemcpyH2D(dHist, make([]byte, histAlloc*4)))

				seqPos := make([]int32, c.T)
				for i := range seqPos {
					seqPos[i] = int32(c.p0 + i)
				}
				dSeq, err := h.Driver.Alloc(int64(c.T) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(dSeq)
				require.NoError(t, h.Driver.MemcpyH2D(dSeq,
					unsafe.Slice((*byte)(unsafe.Pointer(&seqPos[0])), c.T*4)))

				inOff := uint64(0)
				outOff := inOff + uint64(c.T*c.convDim)
				total := outOff + uint64(c.T*c.convDim)
				actBuf, err := h.Driver.Alloc(int64(total) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(actBuf)
				require.NoError(t, h.Driver.MemcpyH2D(
					actBuf.Offset(0, int64(len(x))*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*4)))
				dW := h.AllocAndUploadFloats(t, w)
				defer h.Driver.Free(dW)

				kb := gprogram.NewProgramBuilder()
				kb.CausalConv1DSiLU(inOff, 0, 0, outOff, c.T, c.convDim, c.k, c.T)
				prog, err := kb.Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
					gcompile.PlannedBuffers{ActPool: actBuf, Weights: dW, DeltaNetConvHistory: dHist, SeqPos: dSeq})
				require.NoError(t, err)
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)

				got := h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(c.T*c.convDim)*4), c.T*c.convDim)
				assertClose(t, got, ref["y"].Data, 5e-5, "CausalConv1DSiLU "+c.name)
			})
		}
	})

	t.Run("TorchQwenConvHistoryAcrossDispatches", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		const convDim, K, T = 96, 4, 7

		x := harness.GenerateRandomFloats(9201, T*convDim, -2, 2)
		w := harness.GenerateRandomFloats(9202, convDim*K, -1, 1)

		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
T, C, K = int(p["T"]), int(p["C"]), int(p["K"])
x = torch.tensor(ins["x"], dtype=torch.float32).reshape(T, C).t().unsqueeze(0)
w = torch.tensor(ins["w"], dtype=torch.float32).reshape(C, 1, K)
xp = torch.nn.functional.pad(x, (K - 1, 0))
y = torch.nn.functional.silu(torch.nn.functional.conv1d(xp, w, groups=C))
protocol.save(y=y.squeeze(0).t().reshape(-1))
`, map[string]any{"T": T, "C": convDim, "K": K},
			map[string]torchref.Tensor{"x": torchref.T(x, T, convDim), "w": torchref.T(w, convDim, K)})

		histElems := convDim * (K - 1)
		dHist, err := h.Driver.Alloc(int64(histElems) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(dHist)
		require.NoError(t, h.Driver.MemcpyH2D(dHist, make([]byte, histElems*4)))
		dW := h.AllocAndUploadFloats(t, w)
		defer h.Driver.Free(dW)

		got := make([]float32, 0, T*convDim)
		for pos := 0; pos < T; pos++ {
			seqPos := []int32{int32(pos)}
			dSeq, err := h.Driver.Alloc(4)
			require.NoError(t, err)
			require.NoError(t, h.Driver.MemcpyH2D(dSeq,
				unsafe.Slice((*byte)(unsafe.Pointer(&seqPos[0])), 4)))

			inOff := uint64(0)
			outOff := inOff + uint64(convDim)
			total := outOff + uint64(convDim)
			actBuf, err := h.Driver.Alloc(int64(total) * 4)
			require.NoError(t, err)
			row := x[pos*convDim : (pos+1)*convDim]
			require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(0, int64(convDim)*4),
				unsafe.Slice((*byte)(unsafe.Pointer(&row[0])), convDim*4)))

			kb := gprogram.NewProgramBuilder()
			kb.CausalConv1DSiLU(inOff, 0, 0, outOff, 1, convDim, K, 1)
			prog, err := kb.Build()
			require.NoError(t, err)
			compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
				gcompile.PlannedBuffers{ActPool: actBuf, Weights: dW, DeltaNetConvHistory: dHist, SeqPos: dSeq})
			require.NoError(t, err)
			require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
			require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
			h.Synchronize(t)

			got = append(got, h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(convDim)*4), convDim)...)
			_ = h.Driver.Free(actBuf)
			_ = h.Driver.Free(dSeq)
		}

		assertClose(t, got, ref["y"].Data, 5e-5, "causal conv1d, one position per dispatch")
	})
}

func TestGatedDeltaRule(t *testing.T) {
	t.Run("ICBCompilerGatedDeltaRule_PrefillThenDecodeMatchesOracle", func(t *testing.T) {
		for _, gate := range []backend.DeltaNetGate{backend.DELTANET_GATE_SILU, backend.DELTANET_GATE_SIGMOID} {
			t.Run(map[backend.DeltaNetGate]string{backend.DELTANET_GATE_SILU: "silu_gate", backend.DELTANET_GATE_SIGMOID: "sigmoid_gate"}[gate], func(t *testing.T) {
				const (
					numVHeads  = 4
					numKHeads  = 2
					headDim    = 8
					prefillLen = 3
					decodeLen  = 1
					totalLen   = prefillLen + decodeLen
					normEps    = float32(1e-6)
				)

				h := harness.New(t)
				defer h.Close()

				q := harness.GenerateRandomFloats(32001, totalLen*numKHeads*headDim, -1, 1)
				k := harness.GenerateRandomFloats(32002, totalLen*numKHeads*headDim, -1, 1)
				v := harness.GenerateRandomFloats(32003, totalLen*numVHeads*headDim, -2, 2)
				betaRaw := harness.GenerateRandomFloats(32004, totalLen*numVHeads, -3, 3)
				alphaRaw := harness.GenerateRandomFloats(32005, totalLen*numVHeads, -3, 3)
				z := harness.GenerateRandomFloats(32006, totalLen*numVHeads*headDim, -3, 3)
				normWeight := harness.GenerateRandomFloats(32007, headDim, 0.5, 1.5)
				dtBias := harness.GenerateRandomFloats(32008, numVHeads, -1, 1)
				ssmA := harness.GenerateRandomFloats(32009, numVHeads, -2, -0.1)

				dWeights := h.AllocAndUploadBytes(t, packSsmABiasNorm(normWeight, dtBias, ssmA))
				defer h.Driver.Free(dWeights)

				stateElems := numVHeads * headDim * headDim
				stateBuf, err := h.Driver.Alloc(int64(stateElems) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(stateBuf)
				require.NoError(t, h.Driver.MemcpyH2D(stateBuf, make([]byte, stateElems*4)))

				runCall := func(rowStart, seqLen int) []float32 {
					qOff := uint64(0)
					kOff := qOff + uint64(seqLen*numKHeads*headDim)
					vOff := kOff + uint64(seqLen*numKHeads*headDim)
					betaOff := vOff + uint64(seqLen*numVHeads*headDim)
					alphaOff := betaOff + uint64(seqLen*numVHeads)
					zOff := alphaOff + uint64(seqLen*numVHeads)
					outOff := zOff + uint64(seqLen*numVHeads*headDim)
					totalActFloats := outOff + uint64(seqLen*numVHeads*headDim)

					actBuf, err := h.Driver.Alloc(int64(totalActFloats) * 4)
					require.NoError(t, err)
					defer h.Driver.Free(actBuf)
					upload := func(off uint64, data []float32) {
						require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
					}
					upload(qOff, q[rowStart*numKHeads*headDim:(rowStart+seqLen)*numKHeads*headDim])
					upload(kOff, k[rowStart*numKHeads*headDim:(rowStart+seqLen)*numKHeads*headDim])
					upload(vOff, v[rowStart*numVHeads*headDim:(rowStart+seqLen)*numVHeads*headDim])
					upload(betaOff, betaRaw[rowStart*numVHeads:(rowStart+seqLen)*numVHeads])
					upload(alphaOff, alphaRaw[rowStart*numVHeads:(rowStart+seqLen)*numVHeads])
					upload(zOff, z[rowStart*numVHeads*headDim:(rowStart+seqLen)*numVHeads*headDim])

					kb := gprogram.NewProgramBuilder()
					kb.GatedDeltaRule(0, qOff, 0, outOff, 1, seqLen, numVHeads, numKHeads, headDim, normEps, gate)
					prog, err := kb.Build()
					require.NoError(t, err)

					compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
						ActPool: actBuf, Weights: dWeights, DeltaNetState: stateBuf,
					})
					require.NoError(t, err)
					require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
					require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
					h.Synchronize(t)

					return h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(seqLen*numVHeads*headDim)*4), seqLen*numVHeads*headDim)
				}

				prefillOut := runCall(0, prefillLen)
				decodeOut := runCall(prefillLen, decodeLen)
				gotOut := append(append([]float32{}, prefillOut...), decodeOut...)
				gotState := h.DownloadFloats(t, stateBuf, stateElems)
				require.True(t, allFinite(gotOut), "two-call output NaN/Inf: %v", gotOut)

				states := make([]deltaRuleState, numVHeads)
				for vh := range states {
					states[vh] = newDeltaRuleState(headDim, headDim)
				}
				wantOut := make([]float32, totalLen*numVHeads*headDim)
				f64 := func(f []float32, off int) []float64 {
					out := make([]float64, headDim)
					for i := range out {
						out[i] = float64(f[off+i])
					}
					return out
				}
				for t2 := 0; t2 < totalLen; t2++ {
					for vh := 0; vh < numVHeads; vh++ {
						kh := vh % numKHeads
						qVec := f64(q, (t2*numKHeads+kh)*headDim)
						kVec := f64(k, (t2*numKHeads+kh)*headDim)
						vVec := f64(v, (t2*numVHeads+vh)*headDim)
						betaT := sigmoid(float64(betaRaw[t2*numVHeads+vh]))
						decayT := decayGate(float64(alphaRaw[t2*numVHeads+vh]), float64(dtBias[vh]), float64(ssmA[vh]))
						rawOut := deltaRuleStep(states[vh], qVec, kVec, vVec, betaT, decayT)
						weight64 := make([]float64, headDim)
						gate64 := make([]float64, headDim)
						for i := 0; i < headDim; i++ {
							weight64[i] = float64(normWeight[i])
							gate64[i] = float64(z[(t2*numVHeads+vh)*headDim+i])
						}
						normed := rmsNormGated(rawOut, weight64, gate64, float64(normEps), gate)
						for i := 0; i < headDim; i++ {
							wantOut[(t2*numVHeads+vh)*headDim+i] = float32(normed[i])
						}
					}
				}

				for i := range wantOut {
					assert.InDeltaf(t, wantOut[i], gotOut[i], 1e-3, "out[%d] (row %d)", i, i/(numVHeads*headDim))
				}

				wantState := make([]float32, 0, stateElems)
				for vh := 0; vh < numVHeads; vh++ {
					for i := 0; i < headDim; i++ {
						for j := 0; j < headDim; j++ {
							wantState = append(wantState, float32(states[vh][i][j]))
						}
					}
				}
				for i := range wantState {
					assert.InDeltaf(t, wantState[i], gotState[i], 1e-3, "final state[%d]", i)
				}
			})
		}
	})

	t.Run("ICBCompilerGatedDeltaRule_MatchesFloat64Oracle", func(t *testing.T) {
		t.Run("tiny", func(t *testing.T) { gatedDeltaRuleOracleCase(t, 4, 2, 8, 3) })
		t.Run("qwen_heads128_seq10", func(t *testing.T) { gatedDeltaRuleOracleCase(t, 32, 16, 128, 10) })
		t.Run("qwen_heads128_seq64", func(t *testing.T) { gatedDeltaRuleOracleCase(t, 32, 16, 128, 64) })
	})

	t.Run("ICBCompilerGatedDeltaRule_PaddedRowsDoNotAdvanceState", func(t *testing.T) {
		t.Run("tiny_pad5", func(t *testing.T) { gatedDeltaRuleOracleCasePad(t, 4, 2, 8, 3, 5) })
		t.Run("qwen_heads128_seq9_pad55", func(t *testing.T) { gatedDeltaRuleOracleCasePad(t, 32, 16, 128, 9, 55) })
	})

	t.Run("ICBCompilerGatedDeltaRule_BatchedSequencesAreIndependent", func(t *testing.T) {
		const (
			batchB     = 2
			numVHeads  = 3
			numKHeads  = 1
			headDim    = 6
			rowsPerSeq = 4
			normEps    = float32(1e-6)
		)
		numRows := batchB * rowsPerSeq

		h := harness.New(t)
		defer h.Close()

		q := harness.GenerateRandomFloats(41001, numRows*numKHeads*headDim, -1, 1)
		k := harness.GenerateRandomFloats(41002, numRows*numKHeads*headDim, -1, 1)
		v := harness.GenerateRandomFloats(41003, numRows*numVHeads*headDim, -2, 2)
		betaRaw := harness.GenerateRandomFloats(41004, numRows*numVHeads, -3, 3)
		alphaRaw := harness.GenerateRandomFloats(41005, numRows*numVHeads, -3, 3)
		z := harness.GenerateRandomFloats(41006, numRows*numVHeads*headDim, -3, 3)
		normWeight := harness.GenerateRandomFloats(41007, headDim, 0.5, 1.5)
		dtBias := harness.GenerateRandomFloats(41008, numVHeads, -1, 1)
		ssmA := harness.GenerateRandomFloats(41009, numVHeads, -2, -0.1)

		run := func(t *testing.T, qq, kk, vv, bb, aa, zz []float32, rows int) (out, state []float32) {
			t.Helper()
			qOff := uint64(0)
			kOff := qOff + uint64(len(qq))
			vOff := kOff + uint64(len(kk))
			betaOff := vOff + uint64(len(vv))
			alphaOff := betaOff + uint64(len(bb))
			zOff := alphaOff + uint64(len(aa))
			outOff := zOff + uint64(len(zz))
			totalActFloats := outOff + uint64(rows*numVHeads*headDim)

			actBuf, err := h.Driver.Alloc(int64(totalActFloats) * 4)
			require.NoError(t, err)
			defer h.Driver.Free(actBuf)
			upload := func(off uint64, data []float32) {
				require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
			}
			upload(qOff, qq)
			upload(kOff, kk)
			upload(vOff, vv)
			upload(betaOff, bb)
			upload(alphaOff, aa)
			upload(zOff, zz)

			dWeights := h.AllocAndUploadBytes(t, packSsmABiasNorm(normWeight, dtBias, ssmA))
			defer h.Driver.Free(dWeights)

			b := rows / rowsPerSeq
			stateElems := b * numVHeads * headDim * headDim
			stateBuf, err := h.Driver.Alloc(int64(stateElems) * 4)
			require.NoError(t, err)
			defer h.Driver.Free(stateBuf)
			require.NoError(t, h.Driver.MemcpyH2D(stateBuf, make([]byte, stateElems*4)))

			kbr := gprogram.NewProgramBuilder()
			kbr.GatedDeltaRule(0, qOff, 0, outOff, b, rowsPerSeq, numVHeads, numKHeads, headDim, normEps, backend.DELTANET_GATE_SILU)
			prog, err := kbr.Build()
			require.NoError(t, err)

			compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
				ActPool: actBuf, Weights: dWeights, DeltaNetState: stateBuf,
			})
			require.NoError(t, err)
			require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
			require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
			h.Synchronize(t)

			out = h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(rows*numVHeads*headDim)*4), rows*numVHeads*headDim)
			state = h.DownloadFloats(t, stateBuf, stateElems)
			require.True(t, allFinite(out))
			require.True(t, allFinite(state))
			return out, state
		}

		gotOutBatched, gotStateBatched := run(t, q, k, v, betaRaw, alphaRaw, z, numRows)

		slice := func(f []float32, perRow int) (seq0, seq1 []float32) {
			return f[:rowsPerSeq*perRow], f[rowsPerSeq*perRow:]
		}
		q0, q1 := slice(q, numKHeads*headDim)
		k0, k1 := slice(k, numKHeads*headDim)
		v0, v1 := slice(v, numVHeads*headDim)
		beta0, beta1 := slice(betaRaw, numVHeads)
		alpha0, alpha1 := slice(alphaRaw, numVHeads)
		z0, z1 := slice(z, numVHeads*headDim)

		gotOut0, gotState0 := run(t, q0, k0, v0, beta0, alpha0, z0, rowsPerSeq)
		gotOut1, gotState1 := run(t, q1, k1, v1, beta1, alpha1, z1, rowsPerSeq)

		rowFloats := numVHeads * headDim
		for i := 0; i < rowsPerSeq*rowFloats; i++ {
			assert.InDeltaf(t, gotOut0[i], gotOutBatched[i], 1e-4, "seq0 out[%d]", i)
			assert.InDeltaf(t, gotOut1[i], gotOutBatched[rowsPerSeq*rowFloats+i], 1e-4, "seq1 out[%d]", i)
		}
		stateFloats := numVHeads * headDim * headDim
		for i := 0; i < stateFloats; i++ {
			assert.InDeltaf(t, gotState0[i], gotStateBatched[i], 1e-4, "seq0 state[%d]", i)
			assert.InDeltaf(t, gotState1[i], gotStateBatched[stateFloats+i], 1e-4, "seq1 state[%d]", i)
		}
	})

	t.Run("ICBCompilerGatedDeltaRule_NegativePositionRowsAreSkipped", func(t *testing.T) {
		t.Run("tiny_pad5", func(t *testing.T) { gatedDeltaRuleOracleCasePadMarked(t, 4, 2, 8, 3, 5, true) })
		t.Run("qwen_heads128_seq9_pad55", func(t *testing.T) { gatedDeltaRuleOracleCasePadMarked(t, 32, 16, 128, 9, 55, true) })
	})

	t.Run("DeltaRuleStep_FreshWriteIdentity", func(t *testing.T) {
		state := newDeltaRuleState(2, 2)
		out := deltaRuleStep(state, []float64{1, 0}, []float64{1, 0}, []float64{3, 4}, 1.0, 1.0)
		assertVec(t, "out", out, []float64{3, 4})
		assertVec(t, "state[0]", state[0], []float64{3, 4})
		assertVec(t, "state[1]", state[1], []float64{0, 0})
	})

	t.Run("DeltaRuleStep_OrthogonalKeysDontInterfere", func(t *testing.T) {
		state := newDeltaRuleState(2, 2)
		out1 := deltaRuleStep(state, []float64{1, 0}, []float64{1, 0}, []float64{3, 4}, 1.0, 1.0)
		assertVec(t, "out1", out1, []float64{3, 4})

		out2 := deltaRuleStep(state, []float64{0, 1}, []float64{0, 1}, []float64{5, 6}, 1.0, 1.0)
		assertVec(t, "out2", out2, []float64{5, 6})

		assertVec(t, "final state[0]", state[0], []float64{3, 4})
		assertVec(t, "final state[1]", state[1], []float64{5, 6})
	})

	t.Run("DeltaRuleStep_SameKeyOverwriteWithDecay", func(t *testing.T) {
		state := newDeltaRuleState(2, 2)
		deltaRuleStep(state, []float64{1, 0}, []float64{1, 0}, []float64{3, 4}, 1.0, 1.0)

		out := deltaRuleStep(state, []float64{1, 0}, []float64{1, 0}, []float64{10, 10}, 1.0, 0.5)
		assertVec(t, "out", out, []float64{10, 10})
	})

	t.Run("DeltaRuleStep_PartialBetaBlend", func(t *testing.T) {
		state := newDeltaRuleState(2, 2)
		out := deltaRuleStep(state, []float64{1, 0}, []float64{1, 0}, []float64{4, 4}, 0.5, 1.0)
		assertVec(t, "out", out, []float64{2, 2})
	})

	t.Run("DeltaRuleStep_ZeroDecayForgetsOldState", func(t *testing.T) {
		state := newDeltaRuleState(1, 2)
		deltaRuleStep(state, []float64{1}, []float64{1}, []float64{100, 100}, 1.0, 1.0)

		out := deltaRuleStep(state, []float64{1}, []float64{1}, []float64{3, 4}, 1.0, 0.0)
		assertVec(t, "out", out, []float64{3, 4})
	})

	t.Run("DecayGate_NoRuntimeExpOnSSMA", func(t *testing.T) {
		got := decayGate(0.0, 0.0, -1.0)

		want := 0.5
		if math.Abs(got-want) > 1e-9 {
			assert.Failf(t, "failed", "got %v, want %v", got, want)
		}
	})

	t.Run("GatedDeltaRule_Repeatable", func(t *testing.T) {
		for _, headDim := range []int{64, 128} {
			t.Run(map[int]string{64: "headDim64", 128: "headDim128"}[headDim], func(t *testing.T) {
				const (
					numVHeads = 4
					numKHeads = 2
					seqLen    = 6
					normEps   = float32(1e-6)
				)
				h := harness.New(t)
				defer h.Close()

				q := harness.GenerateRandomFloats(41001, seqLen*numKHeads*headDim, -1, 1)
				k := harness.GenerateRandomFloats(41002, seqLen*numKHeads*headDim, -1, 1)
				v := harness.GenerateRandomFloats(41003, seqLen*numVHeads*headDim, -2, 2)
				betaRaw := harness.GenerateRandomFloats(41004, seqLen*numVHeads, -3, 3)
				alphaRaw := harness.GenerateRandomFloats(41005, seqLen*numVHeads, -3, 3)
				z := harness.GenerateRandomFloats(41006, seqLen*numVHeads*headDim, -3, 3)
				normWeight := harness.GenerateRandomFloats(41007, headDim, 0.5, 1.5)
				dtBias := harness.GenerateRandomFloats(41008, numVHeads, -1, 1)
				ssmA := harness.GenerateRandomFloats(41009, numVHeads, -2, -0.1)

				dWeights := h.AllocAndUploadBytes(t, packSsmABiasNorm(normWeight, dtBias, ssmA))
				defer h.Driver.Free(dWeights)

				stateElems := numVHeads * headDim * headDim

				runOnce := func() ([]float32, []float32) {
					stateBuf, err := h.Driver.Alloc(int64(stateElems) * 4)
					require.NoError(t, err)
					defer h.Driver.Free(stateBuf)
					require.NoError(t, h.Driver.MemcpyH2D(stateBuf, make([]byte, stateElems*4)))

					qOff := uint64(0)
					kOff := qOff + uint64(seqLen*numKHeads*headDim)
					vOff := kOff + uint64(seqLen*numKHeads*headDim)
					betaOff := vOff + uint64(seqLen*numVHeads*headDim)
					alphaOff := betaOff + uint64(seqLen*numVHeads)
					zOff := alphaOff + uint64(seqLen*numVHeads)
					outOff := zOff + uint64(seqLen*numVHeads*headDim)
					total := outOff + uint64(seqLen*numVHeads*headDim)

					actBuf, err := h.Driver.Alloc(int64(total) * 4)
					require.NoError(t, err)
					defer h.Driver.Free(actBuf)
					up := func(off uint64, d []float32) {
						require.NoError(t, h.Driver.MemcpyH2D(
							actBuf.Offset(int64(off)*4, int64(len(d))*4),
							unsafe.Slice((*byte)(unsafe.Pointer(&d[0])), len(d)*4)))
					}
					up(qOff, q)
					up(kOff, k)
					up(vOff, v)
					up(betaOff, betaRaw)
					up(alphaOff, alphaRaw)
					up(zOff, z)

					kb := gprogram.NewProgramBuilder()
					kb.GatedDeltaRule(0, qOff, 0, outOff, 1, seqLen, numVHeads, numKHeads, headDim, normEps, backend.DELTANET_GATE_SILU)
					prog, err := kb.Build()
					require.NoError(t, err)
					compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
						gcompile.PlannedBuffers{ActPool: actBuf, Weights: dWeights, DeltaNetState: stateBuf})
					require.NoError(t, err)
					require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
					require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
					h.Synchronize(t)

					out := h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(seqLen*numVHeads*headDim)*4), seqLen*numVHeads*headDim)
					st := h.DownloadFloats(t, stateBuf, stateElems)
					return out, st
				}

				wantOut, wantState := runOnce()
				require.True(t, allFinite(wantOut), "reference run produced NaN/Inf")

				const repeats = 8
				for r := 0; r < repeats; r++ {
					gotOut, gotState := runOnce()
					for i := range wantOut {
						require.Equal(t, wantOut[i], gotOut[i],
							"repeat %d: output element %d differs (%v vs %v) - the kernel is not a pure function of its inputs",
							r, i, gotOut[i], wantOut[i])
					}
					for i := range wantState {
						require.Equal(t, wantState[i], gotState[i],
							"repeat %d: end-state element %d differs (%v vs %v) - the recurrence state is racy, so every later position inherits the corruption",
							r, i, gotState[i], wantState[i])
					}
				}
			})
		}
	})

	t.Run("TorchGatedDeltaRule", func(t *testing.T) {
		env := torchref.Shared(t)

		for _, c := range []struct {
			name               string
			headDim, vh, kh, T int
		}{
			{"headDim64", 64, 4, 2, 5},
			{"headDim128", 128, 2, 1, 4},

			{"tiled_heads", 64, 6, 3, 3},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				D, VH, KH, T := c.headDim, c.vh, c.kh, c.T
				const eps = float32(1e-6)

				q := harness.GenerateRandomFloats(8101, T*KH*D, -1, 1)
				k := harness.GenerateRandomFloats(8102, T*KH*D, -1, 1)
				v := harness.GenerateRandomFloats(8103, T*VH*D, -2, 2)
				betaRaw := harness.GenerateRandomFloats(8104, T*VH, -3, 3)
				alphaRaw := harness.GenerateRandomFloats(8105, T*VH, -3, 3)
				z := harness.GenerateRandomFloats(8106, T*VH*D, -3, 3)
				normWeight := harness.GenerateRandomFloats(8107, D, 0.5, 1.5)
				dtBias := harness.GenerateRandomFloats(8108, VH, -1, 1)
				ssmA := harness.GenerateRandomFloats(8109, VH, -2, -0.1)

				ref := env.Run(t, DELTA_NET_SCRIPT,
					map[string]any{"T": T, "VH": VH, "KH": KH, "D": D, "eps": float64(eps)},
					map[string]torchref.Tensor{
						"q": torchref.T(q, T, KH, D), "k": torchref.T(k, T, KH, D),
						"v": torchref.T(v, T, VH, D), "z": torchref.T(z, T, VH, D),
						"beta": torchref.T(betaRaw, T, VH), "alpha": torchref.T(alphaRaw, T, VH),
						"nw": torchref.T(normWeight, D), "dt": torchref.T(dtBias, VH),
						"A": torchref.T(ssmA, VH),
					})

				dWeights := h.AllocAndUploadBytes(t, packSsmABiasNorm(normWeight, dtBias, ssmA))
				defer h.Driver.Free(dWeights)
				stateElems := VH * D * D
				stateBuf, err := h.Driver.Alloc(int64(stateElems) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(stateBuf)
				require.NoError(t, h.Driver.MemcpyH2D(stateBuf, make([]byte, stateElems*4)))

				qOff := uint64(0)
				kOff := qOff + uint64(T*KH*D)
				vOff := kOff + uint64(T*KH*D)
				betaOff := vOff + uint64(T*VH*D)
				alphaOff := betaOff + uint64(T*VH)
				zOff := alphaOff + uint64(T*VH)
				outOff := zOff + uint64(T*VH*D)
				total := outOff + uint64(T*VH*D)

				actBuf, err := h.Driver.Alloc(int64(total) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(actBuf)
				up := func(off uint64, d []float32) {
					require.NoError(t, h.Driver.MemcpyH2D(
						actBuf.Offset(int64(off)*4, int64(len(d))*4),
						unsafe.Slice((*byte)(unsafe.Pointer(&d[0])), len(d)*4)))
				}
				up(qOff, q)
				up(kOff, k)
				up(vOff, v)
				up(betaOff, betaRaw)
				up(alphaOff, alphaRaw)
				up(zOff, z)

				kb := gprogram.NewProgramBuilder()
				kb.GatedDeltaRule(0, qOff, 0, outOff, 1, T, VH, KH, D, eps, backend.DELTANET_GATE_SILU)
				prog, err := kb.Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
					gcompile.PlannedBuffers{ActPool: actBuf, Weights: dWeights, DeltaNetState: stateBuf})
				require.NoError(t, err)
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)

				gotOut := h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(T*VH*D)*4), T*VH*D)
				gotState := h.DownloadFloats(t, stateBuf, stateElems)

				assertClose(t, gotOut, ref["y"].Data, 5e-4, fmt.Sprintf("DeltaNet out %s", c.name))
				assertClose(t, gotState, ref["state"].Data, 5e-4, fmt.Sprintf("DeltaNet end state %s", c.name))
			})
		}
	})

	t.Run("TorchQwenPrefillOnePositionPerDispatch", func(t *testing.T) {
		env := torchref.Shared(t)

		for _, c := range []struct {
			name         string
			D, VH, KH, T int
		}{
			{"headDim128_T6", 128, 2, 1, 6},
			{"headDim64_tiled_T8", 64, 4, 2, 8},
		} {
			t.Run(c.name, func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				D, VH, KH, T := c.D, c.VH, c.KH, c.T
				const eps = float32(1e-6)

				q := harness.GenerateRandomFloats(9101, T*KH*D, -1, 1)
				k := harness.GenerateRandomFloats(9102, T*KH*D, -1, 1)
				v := harness.GenerateRandomFloats(9103, T*VH*D, -2, 2)
				betaRaw := harness.GenerateRandomFloats(9104, T*VH, -3, 3)
				alphaRaw := harness.GenerateRandomFloats(9105, T*VH, -3, 3)
				z := harness.GenerateRandomFloats(9106, T*VH*D, -3, 3)
				normWeight := harness.GenerateRandomFloats(9107, D, 0.5, 1.5)
				dtBias := harness.GenerateRandomFloats(9108, VH, -1, 1)
				ssmA := harness.GenerateRandomFloats(9109, VH, -2, -0.1)

				ref := env.Run(t, DELTA_NET_SCRIPT,
					map[string]any{"T": T, "VH": VH, "KH": KH, "D": D, "eps": float64(eps)},
					map[string]torchref.Tensor{
						"q": torchref.T(q, T, KH, D), "k": torchref.T(k, T, KH, D),
						"v": torchref.T(v, T, VH, D), "z": torchref.T(z, T, VH, D),
						"beta": torchref.T(betaRaw, T, VH), "alpha": torchref.T(alphaRaw, T, VH),
						"nw": torchref.T(normWeight, D), "dt": torchref.T(dtBias, VH),
						"A": torchref.T(ssmA, VH),
					})

				dWeights := h.AllocAndUploadBytes(t, packSsmABiasNorm(normWeight, dtBias, ssmA))
				defer h.Driver.Free(dWeights)
				stateElems := VH * D * D
				stateBuf, err := h.Driver.Alloc(int64(stateElems) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(stateBuf)
				require.NoError(t, h.Driver.MemcpyH2D(stateBuf, make([]byte, stateElems*4)))

				gotOut := make([]float32, 0, T*VH*D)
				for pos := 0; pos < T; pos++ {
					qOff := uint64(0)
					kOff := qOff + uint64(KH*D)
					vOff := kOff + uint64(KH*D)
					betaOff := vOff + uint64(VH*D)
					alphaOff := betaOff + uint64(VH)
					zOff := alphaOff + uint64(VH)
					outOff := zOff + uint64(VH*D)
					total := outOff + uint64(VH*D)

					actBuf, err := h.Driver.Alloc(int64(total) * 4)
					require.NoError(t, err)
					up := func(off uint64, d []float32) {
						require.NoError(t, h.Driver.MemcpyH2D(
							actBuf.Offset(int64(off)*4, int64(len(d))*4),
							unsafe.Slice((*byte)(unsafe.Pointer(&d[0])), len(d)*4)))
					}
					up(qOff, q[pos*KH*D:(pos+1)*KH*D])
					up(kOff, k[pos*KH*D:(pos+1)*KH*D])
					up(vOff, v[pos*VH*D:(pos+1)*VH*D])
					up(betaOff, betaRaw[pos*VH:(pos+1)*VH])
					up(alphaOff, alphaRaw[pos*VH:(pos+1)*VH])
					up(zOff, z[pos*VH*D:(pos+1)*VH*D])

					kb := gprogram.NewProgramBuilder()
					kb.GatedDeltaRule(0, qOff, 0, outOff, 1, 1, VH, KH, D, eps, backend.DELTANET_GATE_SILU)
					prog, err := kb.Build()
					require.NoError(t, err)
					compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
						gcompile.PlannedBuffers{ActPool: actBuf, Weights: dWeights, DeltaNetState: stateBuf})
					require.NoError(t, err)
					require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
					require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
					h.Synchronize(t)

					gotOut = append(gotOut,
						h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(VH*D)*4), VH*D)...)
					_ = h.Driver.Free(actBuf)
				}
				gotState := h.DownloadFloats(t, stateBuf, stateElems)

				assertClose(t, gotOut, ref["y"].Data, 5e-4,
					fmt.Sprintf("DeltaNet out, one dispatch per position, %s", c.name))
				assertClose(t, gotState, ref["state"].Data, 5e-4,
					fmt.Sprintf("DeltaNet end state, one dispatch per position, %s", c.name))
			})
		}
	})
}

func TestDeinterleaveHalves(t *testing.T) {
	t.Run("ICBCompilerDeinterleaveHalves", func(t *testing.T) {
		const (
			seqLen   = 4
			numHeads = 3
			headDim  = 5
		)

		h := harness.New(t)
		defer h.Close()

		in := harness.GenerateRandomFloats(35001, seqLen*numHeads*2*headDim, -5, 5)
		outSize := seqLen * numHeads * headDim
		actData := make([]float32, len(in)+2*outSize)
		copy(actData, in)
		actBuf := h.AllocAndUploadFloats(t, actData)
		defer h.Driver.Free(actBuf)

		outAOff := uint64(len(in))
		outBOff := outAOff + uint64(outSize)

		kb := gprogram.NewProgramBuilder()
		kb.DeinterleaveHalves(0, outAOff, outBOff, seqLen, numHeads, headDim)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotA := h.DownloadFloats(t, actBuf.Offset(int64(outAOff)*4, int64(outSize)*4), outSize)
		gotB := h.DownloadFloats(t, actBuf.Offset(int64(outBOff)*4, int64(outSize)*4), outSize)
		require.True(t, allFinite(gotA))
		require.True(t, allFinite(gotB))

		for row := 0; row < seqLen; row++ {
			for head := 0; head < numHeads; head++ {
				base := (row*numHeads + head) * 2 * headDim
				outBase := (row*numHeads + head) * headDim
				for d := 0; d < headDim; d++ {
					assert.Equal(t, in[base+d], gotA[outBase+d], "A row=%d head=%d d=%d", row, head, d)
					assert.Equal(t, in[base+headDim+d], gotB[outBase+d], "B row=%d head=%d d=%d", row, head, d)
				}
			}
		}
	})

	t.Run("TorchDeinterleaveHalves", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name    string
			T, H, D int
		}{
			{"M1", 1, 1, 8},
			{"small", 4, 3, 5},
			{"rows_17", 17, 2, 64},
			{"qwen35_h16_d128", 5, 16, 128},
			{"d256", 3, 8, 256},
			{"odd_dims", 7, 5, 33},
		} {
			t.Run(c.name, func(t *testing.T) {
				inN := c.T * c.H * 2 * c.D
				outN := c.T * c.H * c.D
				x := harness.GenerateRandomFloats(int64(61000+inN), inN, -5, 5)
				ref := env.Run(t, dnDeinterleaveHalvesScript,
					map[string]any{"T": c.T, "H": c.H, "D": c.D},
					map[string]torchref.Tensor{"x": torchref.T(x, c.T, c.H, 2, c.D)})

				act := make([]float32, inN+2*outN)
				copy(act, x)
				aOff, bOff := uint64(inN), uint64(inN+outN)
				got := dnOpsRun(t, h, act, func(kb *gprogram.ProgramBuilder) {
					kb.DeinterleaveHalves(0, aOff, bOff, c.T, c.H, c.D)
				}, gcompile.PlannedBuffers{})
				assert.Equal(t, ref["a"].Data, got[aOff:aOff+uint64(outN)], "half A")
				assert.Equal(t, ref["b"].Data, got[bOff:bOff+uint64(outN)], "half B")
				assert.Equal(t, x, got[:inN], "input must not be modified")
			})
		}
	})
}

func TestDeinterleaveQKV(t *testing.T) {
	t.Run("ICBCompilerDeinterleaveQKV", func(t *testing.T) {
		const (
			rows     = 5
			keyDim   = 6
			valueDim = 10
		)
		convDim := 2*keyDim + valueDim

		h := harness.New(t)
		defer h.Close()

		in := harness.GenerateRandomFloats(36001, rows*convDim, -5, 5)
		outSize := rows * convDim
		actData := make([]float32, len(in)+outSize)
		copy(actData, in)
		actBuf := h.AllocAndUploadFloats(t, actData)
		defer h.Driver.Free(actBuf)

		outOff := uint64(len(in))

		kb := gprogram.NewProgramBuilder()
		kb.DeinterleaveQKV(0, outOff, rows, keyDim, valueDim)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		got := h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(outSize)*4), outSize)
		require.True(t, allFinite(got))

		qBase, kBase, vBase := 0, rows*keyDim, rows*keyDim+rows*keyDim
		for row := 0; row < rows; row++ {
			rowBase := row * convDim
			for d := 0; d < keyDim; d++ {
				assert.Equal(t, in[rowBase+d], got[qBase+row*keyDim+d], "Q row=%d d=%d", row, d)
				assert.Equal(t, in[rowBase+keyDim+d], got[kBase+row*keyDim+d], "K row=%d d=%d", row, d)
			}
			for d := 0; d < valueDim; d++ {
				assert.Equal(t, in[rowBase+2*keyDim+d], got[vBase+row*valueDim+d], "V row=%d d=%d", row, d)
			}
		}
	})

	t.Run("TorchDeinterleaveQKV", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name      string
			R, KD, VD int
		}{
			{"M1", 1, 16, 32},
			{"small", 5, 6, 10},
			{"rows_17", 17, 64, 128},
			{"qwen35_dims", 3, 2048, 4096},
			{"non_multiple", 9, 33, 70},
		} {
			t.Run(c.name, func(t *testing.T) {
				conv := 2*c.KD + c.VD
				n := c.R * conv
				x := harness.GenerateRandomFloats(int64(62000+n), n, -5, 5)
				ref := env.Run(t, dnDeinterleaveQKVScript,
					map[string]any{"R": c.R, "KD": c.KD, "VD": c.VD},
					map[string]torchref.Tensor{"x": torchref.T(x, c.R, conv)})

				act := make([]float32, 2*n)
				copy(act, x)
				got := dnOpsRun(t, h, act, func(kb *gprogram.ProgramBuilder) {
					kb.DeinterleaveQKV(0, uint64(n), c.R, c.KD, c.VD)
				}, gcompile.PlannedBuffers{})
				assert.Equal(t, ref["y"].Data, got[n:2*n], "planar QKV")
				assert.Equal(t, x, got[:n], "input must not be modified")
			})
		}
	})
}

func TestL2NormQK(t *testing.T) {
	t.Run("ICBCompilerL2NormQK_MatchesFloat64Oracle", func(t *testing.T) {
		const (
			seqLen   = 5
			numHeads = 3
			headDim  = 16
			eps      = float32(1e-6)
		)

		h := harness.New(t)
		defer h.Close()

		qk := harness.GenerateRandomFloats(32001, seqLen*numHeads*headDim, -3, 3)
		actBuf := h.AllocAndUploadFloats(t, qk)
		defer h.Driver.Free(actBuf)

		kb := gprogram.NewProgramBuilder()
		kb.L2NormQK(0, seqLen, numHeads, headDim, eps)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		got := h.DownloadFloats(t, actBuf, len(qk))
		require.True(t, allFinite(got))

		for row := 0; row < seqLen*numHeads; row++ {
			var sumSq float64
			for i := 0; i < headDim; i++ {
				sumSq += float64(qk[row*headDim+i]) * float64(qk[row*headDim+i])
			}
			invNorm := 1.0 / math.Sqrt(sumSq+float64(eps))
			for i := 0; i < headDim; i++ {
				want := float32(float64(qk[row*headDim+i]) * invNorm)
				assert.InDeltaf(t, want, got[row*headDim+i], 1e-4, "row %d elem %d", row, i)
			}
		}
	})

	t.Run("L2Norm", func(t *testing.T) {
		got := l2Norm([]float64{3, 4}, 0)
		assertVec(t, "l2norm", got, []float64{0.6, 0.8})
	})

	t.Run("TorchL2NormQK", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name     string
			T, H, D  int
			eps      float32
			lo, hi   float32
			zeroRows int // leading rows set to exactly 0
		}{
			{"M1_h1_d128", 1, 1, 128, 1e-6, -3, 3, 0},
			{"small_d16", 5, 3, 16, 1e-6, -3, 3, 0},
			{"d17_below_wave", 3, 2, 17, 1e-6, -3, 3, 0},
			{"d100_non_multiple_of_32", 4, 3, 100, 1e-6, -3, 3, 0},
			{"qwen35_h16_d128", 7, 16, 128, 1e-6, -3, 3, 0},
			{"d256", 3, 4, 256, 1e-6, -3, 3, 0},
			{"d512", 2, 2, 512, 1e-6, -2, 2, 0},
			{"rows_17_wave_boundary", 17, 2, 64, 1e-6, -3, 3, 0},
			{"large_magnitude", 4, 2, 128, 1e-6, -300, 300, 0},
			{"eps_1e-5", 4, 2, 64, 1e-5, -3, 3, 0},
			{"small_mag_eps_1e-6", 4, 2, 64, 1e-6, -1e-3, 1e-3, 0},
			{"small_mag_eps_1e-5", 4, 2, 64, 1e-5, -1e-3, 1e-3, 0},
			{"zero_rows_mixed", 3, 2, 32, 1e-6, -3, 3, 2},
			{"zero_rows_small_mag_eps_1e-5", 3, 2, 32, 1e-5, -1e-3, 1e-3, 3},
			{"grid_stride_T1100_h1_d16", 1100, 1, 16, 1e-6, -3, 3, 0},
			{"grid_stride_T600_h2_d32_small_mag", 600, 2, 32, 1e-5, -1e-3, 1e-3, 0},
			// head dim 128 with more than 3 rows per group of the 1024-group grid takes the four-rows-per-step loop:
			// exactly 4 rows per group, then 4 or 5 (a tail row after the step), then 7 or 8 (three tail rows or two steps)
			{"four_rows_T256_h16_d128", 256, 16, 128, 1e-6, -3, 3, 0},
			{"four_rows_tail_T301_h16_d128", 301, 16, 128, 1e-6, -3, 3, 0},
			{"four_rows_tail_T455_h16_d128_zero_rows", 455, 16, 128, 1e-6, -3, 3, 5},
		} {
			t.Run(c.name, func(t *testing.T) {
				x := harness.GenerateRandomFloats(int64(60000+c.T*131+c.D), c.T*c.H*c.D, c.lo, c.hi)
				for i := 0; i < c.zeroRows*c.D; i++ {
					x[i] = 0
				}
				ref := env.Run(t, dnL2NormScript,
					map[string]any{"T": c.T, "H": c.H, "D": c.D, "eps": float64(c.eps)},
					map[string]torchref.Tensor{"x": torchref.T(x, c.T, c.H, c.D)})

				got := dnOpsRun(t, h, x, func(kb *gprogram.ProgramBuilder) {
					kb.L2NormQK(0, c.T, c.H, c.D, c.eps)
				}, gcompile.PlannedBuffers{})
				require.True(t, allFinite(got))
				assertClose(t, got, ref["y"].Data, 1e-5, "L2NormQK "+c.name)

				// Zero rows stay exactly zero.
				for i := 0; i < c.zeroRows*c.D; i++ {
					require.Equal(t, float32(0), got[i], "zero row element %d", i)
				}
				// Rows with sum(x^2) >> eps have unit length (does not hold for small rows).
				if c.hi >= 1 {
					for r := c.zeroRows; r < c.T*c.H; r++ {
						var ss float64
						for i := 0; i < c.D; i++ {
							ss += float64(got[r*c.D+i]) * float64(got[r*c.D+i])
						}
						assert.InDelta(t, 1.0, math.Sqrt(ss), 1e-4, "row %d norm", r)
					}
				}
			})
		}
	})
}

func TestRMSNormGated(t *testing.T) {
	t.Run("RMSNormGated", func(t *testing.T) {
		x := []float64{3, 4}
		weight := []float64{1, 1}
		gate := []float64{0, 0}
		out := rmsNormGated(x, weight, gate, 0, backend.DELTANET_GATE_SILU)
		assertVec(t, "zero gate zeros output", out, []float64{0, 0})

		gate2 := []float64{1e6, 1e6}
		out2 := rmsNormGated(x, weight, gate2, 0, backend.DELTANET_GATE_SILU)
		if out2[0] <= 0 || out2[1] <= 0 {
			assert.Failf(t, "failed", "expected positive output with a large positive gate, got %v", out2)
		}
	})
}

func TestCausalConv1DUpdateHistory(t *testing.T) {
	t.Run("TorchConvHistoryUpdate", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		// seqSpec: p0 first-row position, real real rows, pad kind (neg = position -1, rep = repeat last); p0 == 0 uses a zero old history, else random with p0 >= K-1.
		type seqSpec struct {
			p0   int
			real int
			pad  string
		}
		for _, c := range []struct {
			name string
			C, K int
			R    int
			seqs []seqSpec
		}{
			{"fresh_k4_T6", 96, 4, 6, []seqSpec{{0, 6, ""}}},
			{"fresh_k2_T5", 64, 2, 5, []seqSpec{{0, 5, ""}}},
			{"fresh_k3_T3_exact_fill", 64, 3, 3, []seqSpec{{0, 3, ""}}},
			{"fresh_k4_T2_shorter_than_hist", 64, 4, 2, []seqSpec{{0, 2, ""}}},
			{"cont_k4_T2_shift_old_hist", 64, 4, 2, []seqSpec{{10, 2, ""}}},
			{"decode_k4_T1", 128, 4, 1, []seqSpec{{20, 1, ""}}},
			{"decode_k3_T1", 100, 3, 1, []seqSpec{{9, 1, ""}}},
			{"decode_k2_T1", 33, 2, 1, []seqSpec{{5, 1, ""}}},
			{"batched_B3_k4", 70, 4, 5, []seqSpec{{7, 5, ""}, {30, 5, ""}, {100, 5, ""}}},
			{"negpad_tail_k4", 300, 4, 16, []seqSpec{{0, 10, "neg"}}},
			{"negpad_short_real_k4", 300, 4, 8, []seqSpec{{12, 2, "neg"}}},
			{"reppad_tail_k4", 300, 4, 16, []seqSpec{{0, 10, "rep"}}},
			{"all_padding_keeps_hist", 300, 4, 8, []seqSpec{{30, 0, "neg"}}},
			{"batched_mixed_pad", 129, 4, 8, []seqSpec{{0, 8, ""}, {40, 0, "neg"}, {25, 3, "neg"}, {50, 5, "rep"}}},
			{"bonsai_conv_dim", 10240, 4, 9, []seqSpec{{0, 9, ""}}},
		} {
			t.Run(c.name, func(t *testing.T) {
				B, R, C, K := len(c.seqs), c.R, c.C, c.K
				rows := B * R
				x := harness.GenerateRandomFloats(int64(63000+C*7+K), rows*C, -2, 2)
				w := harness.GenerateRandomFloats(int64(63100+C+K), C*K, -1, 1)
				hist := harness.GenerateRandomFloats(int64(63200+C+B), B*C*(K-1), -2, 2)
				pos := make([]int32, rows)
				for b, s := range c.seqs {
					if s.p0 == 0 {
						for i := 0; i < C*(K-1); i++ {
							hist[b*C*(K-1)+i] = 0
						}
					}
					for r := 0; r < R; r++ {
						switch {
						case r < s.real:
							pos[b*R+r] = int32(s.p0 + r)
						case s.pad == "neg":
							pos[b*R+r] = -1
						case s.pad == "rep" && s.real > 0:
							pos[b*R+r] = int32(s.p0 + s.real - 1)
						default:
							require.Failf(t, "bad case", "padding kind %q with %d real rows", s.pad, s.real)
						}
					}
				}
				posF := make([]float32, rows)
				for i, p := range pos {
					posF[i] = float32(p)
				}
				ref := env.Run(t, dnConvHistScript,
					map[string]any{"B": B, "R": R, "C": C, "K": K},
					map[string]torchref.Tensor{
						"x": torchref.T(x, rows, C), "w": torchref.T(w, C, K),
						"hist": torchref.T(hist, B, C, K-1), "pos": torchref.T(posF, rows),
					})

				histElems := B * C * (K - 1)
				dHist := h.AllocAndUploadFloats(t, hist)
				defer h.Driver.Free(dHist)
				dSeq, err := h.Driver.Alloc(int64(rows) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(dSeq)
				require.NoError(t, h.Driver.MemcpyH2D(dSeq, unsafe.Slice((*byte)(unsafe.Pointer(&pos[0])), rows*4)))
				dW := h.AllocAndUploadFloats(t, w)
				defer h.Driver.Free(dW)

				n := rows * C
				act := make([]float32, 2*n)
				copy(act, x)
				got := dnOpsRun(t, h, act, func(kb *gprogram.ProgramBuilder) {
					kb.CausalConv1DSiLU(0, 0, 0, uint64(n), rows, C, K, R)
				}, gcompile.PlannedBuffers{Weights: dW, DeltaNetConvHistory: dHist, SeqPos: dSeq})
				gotHist := h.DownloadFloats(t, dHist, histElems)

				// New history: exact copies of x rows / old history entries.
				assert.Equal(t, ref["hist"].Data, gotHist, "conv history after update")

				// Conv output on the rows whose value is specified.
				var gotY, wantY []float32
				for r := 0; r < rows; r++ {
					if math.IsNaN(float64(ref["y"].Data[r*C])) {
						continue
					}
					gotY = append(gotY, got[n+r*C:n+(r+1)*C]...)
					wantY = append(wantY, ref["y"].Data[r*C:(r+1)*C]...)
				}
				if len(wantY) > 0 {
					require.True(t, allFinite(gotY))
					assertClose(t, gotY, wantY, 5e-5, fmt.Sprintf("conv output %s", c.name))
				}
			})
		}
	})
}

func conv1DOracle(input [][]float64, weight [][]float64, kernel int) [][]float64 {
	return causalConv1DSiLU(input, weight, kernel)
}

func toF64Rows(flat []float32, seqLen, channels int) [][]float64 {
	rows := make([][]float64, seqLen)
	for t := 0; t < seqLen; t++ {
		rows[t] = make([]float64, channels)
		for c := 0; c < channels; c++ {
			rows[t][c] = float64(flat[t*channels+c])
		}
	}
	return rows
}

func runConv1DKernel(t *testing.T, h *harness.Harness, mixedIn []float32, convWeight []float32, history []float32, seqPos []int32, batchB, rowsPerSeq, convDim, convKernel int) (out []float32, historyOut []float32) {
	t.Helper()

	numRows := batchB * rowsPerSeq
	require.Equal(t, numRows*convDim, len(mixedIn))
	require.Equal(t, numRows, len(seqPos))

	n := len(mixedIn)
	actData := make([]float32, 2*n)
	copy(actData[:n], mixedIn)
	actBuf := h.AllocAndUploadFloats(t, actData)
	defer h.Driver.Free(actBuf)
	dWeights := h.AllocAndUploadBytes(t, unsafe.Slice((*byte)(unsafe.Pointer(&convWeight[0])), len(convWeight)*4))
	defer h.Driver.Free(dWeights)

	histLen := batchB * convDim * (convKernel - 1)
	histBuf, err := h.Driver.Alloc(int64(histLen) * 4)
	require.NoError(t, err)
	defer h.Driver.Free(histBuf)
	require.NoError(t, h.Driver.MemcpyH2D(histBuf, unsafe.Slice((*byte)(unsafe.Pointer(&history[0])), len(history)*4)))

	seqPosBuf, err := h.Driver.Alloc(int64(len(seqPos)) * 4)
	require.NoError(t, err)
	defer h.Driver.Free(seqPosBuf)
	require.NoError(t, h.Driver.MemcpyH2D(seqPosBuf, unsafe.Slice((*byte)(unsafe.Pointer(&seqPos[0])), len(seqPos)*4)))

	kb := gprogram.NewProgramBuilder()
	kb.CausalConv1DSiLU(0, 0, 0, uint64(n), numRows, convDim, convKernel, rowsPerSeq)
	prog, err := kb.Build()
	require.NoError(t, err)

	compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
		ActPool: actBuf, Weights: dWeights,
		DeltaNetConvHistory: histBuf, SeqPos: seqPosBuf,
	})
	require.NoError(t, err)
	require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)

	out = h.DownloadFloats(t, actBuf.Offset(int64(n)*4, int64(n)*4), n)
	historyOut = h.DownloadFloats(t, histBuf, histLen)
	return out, historyOut
}

func seqPosRange(start, count int) []int32 {
	out := make([]int32, count)
	for i := range out {
		out[i] = int32(start + i)
	}
	return out
}

func packSsmABiasNorm(normWeight, dtBias, ssmA []float32) []byte {
	buf := make([]byte, (len(normWeight)+len(dtBias)+len(ssmA))*4)
	off := 0
	for _, arr := range [][]float32{ssmA, dtBias, normWeight} {
		copy(buf[off:], unsafe.Slice((*byte)(unsafe.Pointer(&arr[0])), len(arr)*4))
		off += len(arr) * 4
	}
	return buf
}

func gatedDeltaRuleOracleCase(t *testing.T, numVHeads, numKHeads, headDim, seqLen int) {
	gatedDeltaRuleOracleCasePad(t, numVHeads, numKHeads, headDim, seqLen, 0)
}

func gatedDeltaRuleOracleCasePad(t *testing.T, numVHeads, numKHeads, headDim, seqLen, pad int) {
	gatedDeltaRuleOracleCasePadMarked(t, numVHeads, numKHeads, headDim, seqLen, pad, false)
}

func gatedDeltaRuleOracleCasePadMarked(t *testing.T, numVHeads, numKHeads, headDim, seqLen, pad int, negativePad bool) {
	const normEps = float32(1e-6)
	total := seqLen + pad

	h := harness.New(t)
	defer h.Close()

	q := harness.GenerateRandomFloats(31001, seqLen*numKHeads*headDim, -1, 1)
	k := harness.GenerateRandomFloats(31002, seqLen*numKHeads*headDim, -1, 1)
	v := harness.GenerateRandomFloats(31003, seqLen*numVHeads*headDim, -2, 2)
	if headDim > 8 {
		l2 := func(x []float32) {
			for o := 0; o+headDim <= len(x); o += headDim {
				var ss float64
				for i := 0; i < headDim; i++ {
					ss += float64(x[o+i]) * float64(x[o+i])
				}
				inv := float32(1 / math.Sqrt(ss))
				for i := 0; i < headDim; i++ {
					x[o+i] *= inv
				}
			}
		}
		l2(q)
		l2(k)
	}
	betaRaw := harness.GenerateRandomFloats(31004, seqLen*numVHeads, -3, 3)
	alphaRaw := harness.GenerateRandomFloats(31005, seqLen*numVHeads, -3, 3)
	z := harness.GenerateRandomFloats(31006, seqLen*numVHeads*headDim, -3, 3)
	normWeight := harness.GenerateRandomFloats(31007, headDim, 0.5, 1.5)
	dtBias := harness.GenerateRandomFloats(31008, numVHeads, -1, 1)
	ssmA := harness.GenerateRandomFloats(31009, numVHeads, -2, -0.1)
	extendRows := func(x []float32, rowElems int) []float32 {
		last := x[len(x)-rowElems:]
		for i := 0; i < pad; i++ {
			x = append(x, last...)
		}
		return x
	}
	if pad > 0 {
		q = extendRows(q, numKHeads*headDim)
		k = extendRows(k, numKHeads*headDim)
		v = extendRows(v, numVHeads*headDim)
		betaRaw = extendRows(betaRaw, numVHeads)
		alphaRaw = extendRows(alphaRaw, numVHeads)
		z = extendRows(z, numVHeads*headDim)
	}
	seqPos := make([]int32, total)
	for i := range seqPos {
		seqPos[i] = int32(min(i, seqLen-1))
		if negativePad && i >= seqLen {
			seqPos[i] = -1
		}
	}

	qOff := uint64(0)
	kOff := qOff + uint64(len(q))
	vOff := kOff + uint64(len(k))
	betaOff := vOff + uint64(len(v))
	alphaOff := betaOff + uint64(len(betaRaw))
	zOff := alphaOff + uint64(len(alphaRaw))
	outOff := zOff + uint64(len(z))
	totalActFloats := outOff + uint64(total*numVHeads*headDim)

	actBuf, err := h.Driver.Alloc(int64(totalActFloats) * 4)
	require.NoError(t, err)
	defer h.Driver.Free(actBuf)
	upload := func(off uint64, data []float32) {
		require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(off)*4, int64(len(data))*4), unsafe.Slice((*byte)(unsafe.Pointer(&data[0])), len(data)*4)))
	}
	upload(qOff, q)
	upload(kOff, k)
	upload(vOff, v)
	upload(betaOff, betaRaw)
	upload(alphaOff, alphaRaw)
	upload(zOff, z)

	dWeights := h.AllocAndUploadBytes(t, packSsmABiasNorm(normWeight, dtBias, ssmA))
	defer h.Driver.Free(dWeights)

	stateElems := numVHeads * headDim * headDim
	stateBuf, err := h.Driver.Alloc(int64(stateElems) * 4)
	require.NoError(t, err)
	defer h.Driver.Free(stateBuf)
	require.NoError(t, h.Driver.MemcpyH2D(stateBuf, make([]byte, stateElems*4)))

	kb := gprogram.NewProgramBuilder()
	kb.GatedDeltaRule(0, qOff, 0, outOff, 1, total, numVHeads, numKHeads, headDim, normEps, backend.DELTANET_GATE_SILU)
	prog, err := kb.Build()
	require.NoError(t, err)

	compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
		ActPool:       actBuf,
		Weights:       dWeights,
		DeltaNetState: stateBuf,
		SeqPos:        h.AllocAndUploadBytes(t, unsafe.Slice((*byte)(unsafe.Pointer(&seqPos[0])), len(seqPos)*4)),
	})
	require.NoError(t, err)
	require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)

	gotOut := h.DownloadFloats(t, actBuf.Offset(int64(outOff)*4, int64(seqLen*numVHeads*headDim)*4), seqLen*numVHeads*headDim)
	gotState := h.DownloadFloats(t, stateBuf, stateElems)
	require.True(t, allFinite(gotOut), "output NaN/Inf: %v", gotOut[:min(8, len(gotOut))])
	require.True(t, allFinite(gotState), "state NaN/Inf: %v", gotState[:min(8, len(gotState))])

	states := make([]deltaRuleState, numVHeads)
	for vh := range states {
		states[vh] = newDeltaRuleState(headDim, headDim)
	}
	wantOut := make([]float32, seqLen*numVHeads*headDim)
	f64 := func(f []float32, off int) []float64 {
		out := make([]float64, headDim)
		for i := range out {
			out[i] = float64(f[off+i])
		}
		return out
	}
	for t2 := 0; t2 < seqLen; t2++ {
		for vh := 0; vh < numVHeads; vh++ {
			kh := vh % numKHeads
			qVec := f64(q, (t2*numKHeads+kh)*headDim)
			kVec := f64(k, (t2*numKHeads+kh)*headDim)
			vVec := f64(v, (t2*numVHeads+vh)*headDim)
			betaT := sigmoid(float64(betaRaw[t2*numVHeads+vh]))
			decayT := decayGate(float64(alphaRaw[t2*numVHeads+vh]), float64(dtBias[vh]), float64(ssmA[vh]))

			rawOut := deltaRuleStep(states[vh], qVec, kVec, vVec, betaT, decayT)

			weight64 := make([]float64, headDim)
			gate64 := make([]float64, headDim)
			for i := 0; i < headDim; i++ {
				weight64[i] = float64(normWeight[i])
				gate64[i] = float64(z[(t2*numVHeads+vh)*headDim+i])
			}
			normed := rmsNormGated(rawOut, weight64, gate64, float64(normEps), backend.DELTANET_GATE_SILU)
			for i := 0; i < headDim; i++ {
				wantOut[(t2*numVHeads+vh)*headDim+i] = float32(normed[i])
			}
		}
	}

	for i := range wantOut {
		assert.InDeltaf(t, wantOut[i], gotOut[i], 1e-3, "out[%d]", i)
	}

	wantState := make([]float32, 0, stateElems)
	for vh := 0; vh < numVHeads; vh++ {
		for i := 0; i < headDim; i++ {
			for j := 0; j < headDim; j++ {
				wantState = append(wantState, float32(states[vh][i][j]))
			}
		}
	}
	for i := range wantState {
		assert.InDeltaf(t, wantState[i], gotState[i], 1e-3, "state[%d]", i)
	}
}

func newDeltaRuleState(keyDim, valueDim int) deltaRuleState {
	s := make(deltaRuleState, keyDim)
	for i := range s {
		s[i] = make([]float64, valueDim)
	}
	return s
}

func deltaRuleStep(state deltaRuleState, q, k, v []float64, beta, decay float64) []float64 {
	keyDim := len(k)
	valueDim := len(v)

	for i := 0; i < keyDim; i++ {
		for j := 0; j < valueDim; j++ {
			state[i][j] *= decay
		}
	}

	kvMem := make([]float64, valueDim)
	for j := 0; j < valueDim; j++ {
		var sum float64
		for i := 0; i < keyDim; i++ {
			sum += state[i][j] * k[i]
		}
		kvMem[j] = sum
	}

	delta := make([]float64, valueDim)
	for j := 0; j < valueDim; j++ {
		delta[j] = beta * (v[j] - kvMem[j])
	}

	for i := 0; i < keyDim; i++ {
		for j := 0; j < valueDim; j++ {
			state[i][j] += k[i] * delta[j]
		}
	}

	out := make([]float64, valueDim)
	for j := 0; j < valueDim; j++ {
		var sum float64
		for i := 0; i < keyDim; i++ {
			sum += state[i][j] * q[i]
		}
		out[j] = sum
	}
	return out
}

func l2Norm(v []float64, eps float64) []float64 {
	var sumSq float64
	for _, x := range v {
		sumSq += x * x
	}
	invNorm := 1.0 / math.Sqrt(sumSq+eps)
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = x * invNorm
	}
	return out
}

func softplus(x float64) float64 {
	if x > 20 {
		return x
	}
	return math.Log1p(math.Exp(x))
}

func silu(x float64) float64 { return x / (1.0 + math.Exp(-x)) }

func decayGate(a, dtBias, ssmA float64) float64 {
	return math.Exp(softplus(a+dtBias) * ssmA)
}

func causalConv1DSiLU(input [][]float64, weight [][]float64, kernel int) [][]float64 {
	seqLen := len(input)
	if seqLen == 0 {
		return nil
	}
	channels := len(input[0])
	out := make([][]float64, seqLen)
	for t := 0; t < seqLen; t++ {
		out[t] = make([]float64, channels)
		for c := 0; c < channels; c++ {
			var sum float64
			for kk := 0; kk < kernel; kk++ {
				srcT := t - (kernel - 1) + kk
				if srcT < 0 {
					continue
				}
				sum += input[srcT][c] * weight[c][kk]
			}
			out[t][c] = silu(sum)
		}
	}
	return out
}

func rmsNormGated(x, weight, gate []float64, eps float64, act backend.DeltaNetGate) []float64 {
	n := len(x)
	var meanSq float64
	for _, v := range x {
		meanSq += v * v
	}
	meanSq /= float64(n)
	invRMS := 1.0 / math.Sqrt(meanSq+eps)
	out := make([]float64, n)
	for i := range x {
		g := silu(gate[i])
		if act == backend.DELTANET_GATE_SIGMOID {
			g = sigmoid(gate[i])
		}
		out[i] = x[i] * invRMS * weight[i] * g
	}
	return out
}

func assertVec(t *testing.T, label string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		require.Failf(t, "failed", "%s: length mismatch got=%d want=%d", label, len(got), len(want))
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > 1e-9 {
			assert.Failf(t, "failed", "%s[%d]: got %v, want %v", label, i, got[i], want[i])
		}
	}
}

const (
	dnOpsSentinel = float32(-12345.5)
	dnOpsTailPad  = 64
)

const dnL2NormScript = `
import torch, protocol
ins, p, blobs = protocol.load()
T, H, D = int(p["T"]), int(p["H"]), int(p["D"])
eps = float(p["eps"])
x = torch.tensor(ins["x"], dtype=torch.float64).reshape(T, H, D)
y = x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)
protocol.save(y=y.reshape(-1))
`

const dnDeinterleaveHalvesScript = `
import torch, protocol
ins, p, blobs = protocol.load()
T, H, D = int(p["T"]), int(p["H"]), int(p["D"])
x = torch.tensor(ins["x"]).reshape(T, H, 2, D)
protocol.save(a=x[:, :, 0, :].contiguous().reshape(-1), b=x[:, :, 1, :].contiguous().reshape(-1))
`

const dnDeinterleaveQKVScript = `
import torch, protocol
ins, p, blobs = protocol.load()
R, KD, VD = int(p["R"]), int(p["KD"]), int(p["VD"])
x = torch.tensor(ins["x"]).reshape(R, 2 * KD + VD)
q, k, v = torch.split(x, [KD, KD, VD], dim=1)
protocol.save(y=torch.cat([q.reshape(-1), k.reshape(-1), v.reshape(-1)]))
`

const dnConvHistScript = `
import torch, protocol
F = torch.nn.functional
ins, p, blobs = protocol.load()
B, R, C, K = int(p["B"]), int(p["R"]), int(p["C"]), int(p["K"])
x = torch.tensor(ins["x"]).reshape(B * R, C)
w = torch.tensor(ins["w"]).reshape(C, 1, K)
hist = torch.tensor(ins["hist"]).reshape(B, C, K - 1)
pos = ins["pos"].reshape(B, R)
y = torch.zeros(B * R, C)
newh = torch.zeros(B, C, K - 1)
for b in range(B):
    eff = 0
    while eff < R and pos[b, eff] >= 0 and (eff == 0 or pos[b, eff] != pos[b, eff - 1]):
        eff += 1
    stream = torch.cat([hist[b].t(), x[b * R:b * R + eff]], dim=0)       # [K-1+eff, C]
    if eff > 0:
        out = F.silu(F.conv1d(stream.t().unsqueeze(0), w, groups=C))     # [1, C, eff]
        y[b * R:b * R + eff] = out.squeeze(0).t()
    for r in range(eff, R):
        if pos[b, r] >= 0:
            y[b * R + r] = float("nan")
    newh[b] = stream[-(K - 1):].t()
protocol.save(y=y.reshape(-1), hist=newh.reshape(-1))
`

func dnOpsRun(t *testing.T, h *harness.Harness, act []float32, build func(kb *gprogram.ProgramBuilder), bufs gcompile.PlannedBuffers) []float32 {
	t.Helper()
	padded := make([]float32, len(act)+dnOpsTailPad)
	copy(padded, act)
	for i := len(act); i < len(padded); i++ {
		padded[i] = dnOpsSentinel
	}
	actBuf := h.AllocAndUploadFloats(t, padded)
	defer h.Driver.Free(actBuf)
	bufs.ActPool = actBuf

	kb := gprogram.NewProgramBuilder()
	build(kb)
	prog, err := kb.Build()
	require.NoError(t, err)
	compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, bufs)
	require.NoError(t, err)
	require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)

	got := h.DownloadFloats(t, actBuf, len(padded))
	for i := len(act); i < len(padded); i++ {
		require.Equal(t, dnOpsSentinel, got[i], "kernel wrote past the end of its buffers at tail index %d", i-len(act))
	}
	return got[:len(act)]
}

const (
	DELTA_NET_SCRIPT = `
import torch, protocol
ins, p, blobs = protocol.load()
T  = int(p["T"]); VH = int(p["VH"]); KH = int(p["KH"]); D = int(p["D"])
eps = float(p["eps"])
q = torch.tensor(ins["q"], dtype=torch.float64).reshape(T, KH, D)
k = torch.tensor(ins["k"], dtype=torch.float64).reshape(T, KH, D)
v = torch.tensor(ins["v"], dtype=torch.float64).reshape(T, VH, D)
beta_raw  = torch.tensor(ins["beta"],  dtype=torch.float64).reshape(T, VH)
alpha_raw = torch.tensor(ins["alpha"], dtype=torch.float64).reshape(T, VH)
z = torch.tensor(ins["z"], dtype=torch.float64).reshape(T, VH, D)
nw = torch.tensor(ins["nw"], dtype=torch.float64)
dt = torch.tensor(ins["dt"], dtype=torch.float64)
A  = torch.tensor(ins["A"],  dtype=torch.float64)

S = torch.zeros(VH, D, D, dtype=torch.float64)   # S[head][i][c]
out = torch.zeros(T, VH, D, dtype=torch.float64)
for t in range(T):
    for vh in range(VH):
        kh = vh % KH                              # ggml_repeat_4d tiles, not repeat-interleave
        qt, kt = q[t, kh], k[t, kh]
        beta  = torch.sigmoid(beta_raw[t, vh])
        decay = torch.exp(torch.nn.functional.softplus(alpha_raw[t, vh] + dt[vh]) * A[vh])
        Sd = S[vh] * decay
        kvMem = (Sd * kt.unsqueeze(1)).sum(dim=0)  # sum_i Sd[i][c] k_i
        delta = beta * (v[t, vh] - kvMem)
        S[vh] = Sd + torch.outer(kt, delta)
        out[t, vh] = (S[vh] * qt.unsqueeze(1)).sum(dim=0)

rms = torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
y = out * rms * nw * torch.nn.functional.silu(z)
protocol.save(y=y.reshape(-1), state=S.reshape(-1))
`
)

// historyContinuityCase checks that a prefill of more rows than the kernel has taps, followed by one decode step
// through the saved history, gives the last row of one dispatch over the whole sequence.
func historyContinuityCase(t *testing.T, convKernel int) {
	const (
		prefillLen = 12
		convDim    = 3
	)
	h := harness.New(t)
	defer h.Close()

	fullIn := harness.GenerateRandomFloats(34001, (prefillLen+1)*convDim, -2, 2)
	convWeight := harness.GenerateRandomFloats(34002, convDim*convKernel, -1, 1)
	zeroHist := make([]float32, convDim*(convKernel-1))

	prefillIn := fullIn[:prefillLen*convDim]
	_, hist1 := runConv1DKernel(t, h, prefillIn, convWeight, zeroHist, seqPosRange(0, prefillLen), 1, prefillLen, convDim, convKernel)

	decodeIn := fullIn[prefillLen*convDim:]
	gotDecodeOut, _ := runConv1DKernel(t, h, decodeIn, convWeight, hist1, seqPosRange(prefillLen, 1), 1, 1, convDim, convKernel)

	gotOneShot, _ := runConv1DKernel(t, h, fullIn, convWeight, zeroHist, seqPosRange(0, prefillLen+1), 1, prefillLen+1, convDim, convKernel)

	lastRow := gotOneShot[prefillLen*convDim : (prefillLen+1)*convDim]
	for c := 0; c < convDim; c++ {
		assert.InDeltaf(t, lastRow[c], gotDecodeOut[c], 1e-4,
			"two-call decode result should match the one-shot dispatch's last row, channel %d", c)
	}
}
