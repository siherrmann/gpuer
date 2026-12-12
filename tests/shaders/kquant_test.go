package shaders

import (
	"fmt"
	"math"
	"strings"
	"testing"
	"unsafe"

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

func TestGEMV(t *testing.T) {
	t.Run("GEMVUnified_MatchesCPUOracles", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		formats := []struct {
			name     string
			kernel   string
			rows     int
			blkBytes int
			blkElems int
			oracle   func(row []byte, x []float32, inDim int) float64
		}{
			{"q4_0", "gemv_q4_0_kernel", 8, 18, 32, oracleQ4_0},
			{"q8_0", "gemv_q8_0_kernel", 8, 34, 32, oracleQ8_0},
			{"q4_K", "gemv_q4_K_kernel", 4, 144, 256, func(r []byte, x []float32, n int) float64 {
				return float64(cpuQ4KGemv(r, x, n, 1)[0])
			}},
			{"q5_K", "gemv_q5_K_kernel", 4, 176, 256, oracleQ5_K},
			{"q6_K", "gemv_q6_K_kernel", 4, 210, 256, oracleQ6_K},
		}
		shapes := []struct {
			name          string
			inDim, outDim int
		}{
			{"many_rows_1024x2048", 1024, 2048},
			{"long_rows_10240x64", 10240, 64},
			{"small_256x64", 256, 64},
			{"odd_rows_512x77", 512, 77},
			{"odd_rows_512x30", 512, 30},
			{"single_row_256x1", 256, 1},
		}

		for _, f := range formats {
			for _, sh := range shapes {
				t.Run(f.name+"/"+sh.name, func(t *testing.T) {
					nb := (sh.inDim + f.blkElems - 1) / f.blkElems
					rowBytes := nb * f.blkBytes
					w := make([]byte, sh.outDim*rowBytes)
					fixtures.FillWellFormedKBlocks(w, f.blkBytes)

					x := make([]float32, sh.inDim)
					for i := range x {
						x[i] = float32(math.Sin(float64(i)*0.019)) * 0.5
					}

					dW := h.AllocAndUploadBytes(t, w)
					dX := h.AllocAndUploadFloats(t, x)
					dO := h.AllocDevice(t, int64(sh.outDim*4))
					defer func() {
						_ = h.Driver.Free(dW)
						_ = h.Driver.Free(dX)
						_ = h.Driver.Free(dO)
					}()

					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.kernel,
						[3]uint32{uint32((sh.outDim + f.rows - 1) / f.rows), 1, 1},
						[3]uint32{64, 1, 1},
						[]backend.DevicePtr{dX, dW, dO},
						[]any{uint32(sh.inDim), uint32(sh.outDim)}))
					h.Synchronize(t)
					got := h.DownloadFloats(t, dO, sh.outDim)

					want := make([]float64, sh.outDim)
					var maxAbs float64
					for r := 0; r < sh.outDim; r++ {
						want[r] = f.oracle(w[r*rowBytes:(r+1)*rowBytes], x, sh.inDim)
						if a := math.Abs(want[r]); a > maxAbs {
							maxAbs = a
						}
					}
					tol := maxAbs*3e-5 + 1e-5
					for r := 0; r < sh.outDim; r++ {
						require.InDelta(t, want[r], float64(got[r]), tol,
							"row %d: %s disagrees with the float64 oracle", r, f.kernel)
					}
				})
			}
		}
	})

	t.Run("ICBCompilerGEMVFamily", func(t *testing.T) {
		const inDim, outDim = 512, 40

		t.Run("Q6K", func(t *testing.T) {
			h := harness.New(t)
			defer h.Close()

			wf := harness.GenerateRandomFloats(9501, inDim*outDim, -0.12, 0.12)
			wBytes, wRef := packQ6KMatrix(t, wf, outDim, inDim)
			dW := h.AllocAndUploadBytes(t, wBytes)
			defer h.Driver.Free(dW)

			in := harness.GenerateRandomFloats(9502, inDim, -1.5, 1.5)
			actBuf, err := h.Driver.Alloc(int64(inDim+outDim) * 4)
			require.NoError(t, err)
			defer h.Driver.Free(actBuf)
			require.NoError(t, h.Driver.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&in[0])), inDim*4)))

			kb := gprogram.NewProgramBuilder()
			kb.Q6KGEMV(0, 0, uint64(inDim), inDim, outDim)
			prog, err := kb.Build()
			require.NoError(t, err)

			compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf, Weights: dW})
			require.NoError(t, err)
			require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
			require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
			h.Synchronize(t)

			got := h.DownloadFloats(t, actBuf.Offset(int64(inDim)*4, int64(outDim)*4), outDim)
			require.True(t, allFinite(got), "Q6K GEMV NaN/Inf: %v", got)
			want := refGEMV(in, wRef, outDim, inDim)
			harness.AssertCosineSimilarity(t, got, want, 0.999)
		})

		t.Run("Dense", func(t *testing.T) {
			h := harness.New(t)
			defer h.Close()

			w := harness.GenerateRandomFloats(9503, inDim*outDim, -0.12, 0.12)
			dW := h.AllocAndUploadFloats(t, w)
			defer h.Driver.Free(dW)

			in := harness.GenerateRandomFloats(9504, inDim, -1.5, 1.5)
			actBuf, err := h.Driver.Alloc(int64(inDim+outDim) * 4)
			require.NoError(t, err)
			defer h.Driver.Free(actBuf)
			require.NoError(t, h.Driver.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&in[0])), inDim*4)))

			kb := gprogram.NewProgramBuilder()
			kb.QuantizedGEMV(0, 0, uint64(inDim), inDim, outDim, gprogram.QUANT_FP_32)
			prog, err := kb.Build()
			require.NoError(t, err)

			compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf, Weights: dW})
			require.NoError(t, err)
			require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
			require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
			h.Synchronize(t)

			got := h.DownloadFloats(t, actBuf.Offset(int64(inDim)*4, int64(outDim)*4), outDim)
			require.True(t, allFinite(got), "Dense GEMV NaN/Inf: %v", got)
			want := refGEMV(in, w, outDim, inDim)
			harness.AssertCosineSimilarity(t, got, want, 0.999)
		})

		t.Run("BF16", func(t *testing.T) {
			h := harness.New(t)
			defer h.Close()

			w := harness.GenerateRandomFloats(9505, inDim*outDim, -0.12, 0.12)
			wBytes := truncF32ToBF16Bytes(w)

			wTrunc := make([]float32, len(w))
			for i := range w {
				b0, b1 := wBytes[2*i], wBytes[2*i+1]
				bf16 := uint32(b0) | uint32(b1)<<8
				wTrunc[i] = math.Float32frombits(bf16 << 16)
			}
			dW := h.AllocAndUploadBytes(t, wBytes)
			defer h.Driver.Free(dW)

			in := harness.GenerateRandomFloats(9506, inDim, -1.5, 1.5)
			actBuf, err := h.Driver.Alloc(int64(inDim+outDim) * 4)
			require.NoError(t, err)
			defer h.Driver.Free(actBuf)
			require.NoError(t, h.Driver.MemcpyH2D(actBuf, unsafe.Slice((*byte)(unsafe.Pointer(&in[0])), inDim*4)))

			kb := gprogram.NewProgramBuilder()
			kb.QuantizedGEMV(0, 0, uint64(inDim), inDim, outDim, gprogram.QUANT_BF_16)
			prog, err := kb.Build()
			require.NoError(t, err)

			compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf, Weights: dW})
			require.NoError(t, err)
			require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
			require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
			h.Synchronize(t)

			got := h.DownloadFloats(t, actBuf.Offset(int64(inDim)*4, int64(outDim)*4), outDim)
			require.True(t, allFinite(got), "BF16 GEMV NaN/Inf: %v", got)
			want := refGEMV(in, wTrunc, outDim, inDim)
			harness.AssertCosineSimilarity(t, got, want, 0.999)
		})
	})

	t.Run("Metal_QuantizedGEMV", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name   string
			inDim  int
			outDim int
		}{
			{"256x40", 256, 40},
			{"512x33", 512, 33},
			{"768x8", 768, 8},
		}

		for _, tc := range cases {
			t.Run("Q4K/"+tc.name, func(t *testing.T) {
				in := harness.GenerateRandomFloats(int64(11+tc.inDim), tc.inDim, -1.5, 1.5)
				wf := harness.GenerateRandomFloats(int64(22+tc.outDim), tc.inDim*tc.outDim, -0.12, 0.12)
				wBytes, wRef := packQ4KMatrix(t, wf, tc.outDim, tc.inDim)

				offIn := uint64(0)
				offOut := uint64(tc.inDim)
				totalAct := tc.inDim + tc.outDim
				totalActWithBarrier := totalAct + 64

				dW := h.AllocAndUploadBytes(t, wBytes)
				defer h.Driver.Free(dW)

				kb := gprogram.NewProgramBuilder()
				kb.Q4KGEMV(offIn, 0, offOut, tc.inDim, tc.outDim)
				prog, err := kb.Build()
				require.NoError(t, err)

				runner := gengine.NewVMRunner(h.Driver, h.MathEng)
				defer runner.Close()
				require.NoError(t, runner.EnsureBuffers(totalActWithBarrier))
				uploadAct(t, h, runner, offIn, in)

				st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 128, ActiveBatchSize: 1}
				st.Pad[0] = uint32(totalAct)
				require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, totalActWithBarrier, gengine.VMBuffers{Weights: dW}))
				_ = h.Driver.CommitDeferred(h.Ctx.Stream)
				h.Synchronize(t)

				got := downloadAct(t, h, runner, offOut, tc.outDim)
				want := refGEMV(in, wRef, tc.outDim, tc.inDim)

				require.True(t, allFinite(got), "Q4K GEMV produced NaN/Inf: %v", got)
				harness.AssertCosineSimilarity(t, got, want, 0.9995)
				for i := range want {
					assert.InDelta(t, want[i], got[i], 2e-3+2e-2*math.Abs(float64(want[i])), "row %d", i)
				}
			})

			t.Run("Q6K/"+tc.name, func(t *testing.T) {
				in := harness.GenerateRandomFloats(int64(33+tc.inDim), tc.inDim, -1.5, 1.5)
				wf := harness.GenerateRandomFloats(int64(44+tc.outDim), tc.inDim*tc.outDim, -0.12, 0.12)
				wBytes, wRef := packQ6KMatrix(t, wf, tc.outDim, tc.inDim)

				offIn := uint64(0)
				offOut := uint64(tc.inDim)
				totalAct := tc.inDim + tc.outDim
				totalActWithBarrier := totalAct + 64

				dW := h.AllocAndUploadBytes(t, wBytes)
				defer h.Driver.Free(dW)

				kb := gprogram.NewProgramBuilder()
				kb.Q6KGEMV(offIn, 0, offOut, tc.inDim, tc.outDim)
				prog, err := kb.Build()
				require.NoError(t, err)

				runner := gengine.NewVMRunner(h.Driver, h.MathEng)
				defer runner.Close()
				require.NoError(t, runner.EnsureBuffers(totalActWithBarrier))
				uploadAct(t, h, runner, offIn, in)

				st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 128, ActiveBatchSize: 1}
				st.Pad[0] = uint32(totalAct)
				require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, totalActWithBarrier, gengine.VMBuffers{Weights: dW}))
				_ = h.Driver.CommitDeferred(h.Ctx.Stream)
				h.Synchronize(t)

				got := downloadAct(t, h, runner, offOut, tc.outDim)
				want := refGEMV(in, wRef, tc.outDim, tc.inDim)

				require.True(t, allFinite(got), "Q6K GEMV produced NaN/Inf: %v", got)
				harness.AssertCosineSimilarity(t, got, want, 0.9995)
				for i := range want {
					assert.InDelta(t, want[i], got[i], 2e-3+2e-2*math.Abs(float64(want[i])), "row %d", i)
				}
			})
		}
	})

	t.Run("Metal_QuantDecoderKnownValues", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		blk := make([]byte, Q_4K_BLOCK_BYTES)
		d := float32(0.01)
		dmin := float32(0.02)
		d16 := f32ToF16(d)
		dmin16 := f32ToF16(dmin)
		blk[0], blk[1] = byte(d16), byte(d16>>8)
		blk[2], blk[3] = byte(dmin16), byte(dmin16>>8)
		sc6 := [8]int{10, 20, 30, 40, 50, 60, 15, 25}
		min6 := [8]int{1, 2, 3, 4, 5, 6, 7, 8}
		scales := blk[4:16]
		for j := 0; j < 4; j++ {
			scales[j] = byte((sc6[j] & 0x3F) | ((sc6[j+4] >> 4 & 0x3) << 6))
			scales[j+4] = byte((min6[j] & 0x3F) | ((min6[j+4] >> 4 & 0x3) << 6))
			scales[j+8] = byte((sc6[j+4] & 0x0F) | ((min6[j+4] & 0x0F) << 4))
		}
		qs := blk[16:144]

		setNib := func(i, val int) {
			b, l := i/32, i%32
			idx := (b/2)*32 + l
			if b%2 == 0 {
				qs[idx] = (qs[idx] &^ 0x0F) | byte(val&0x0F)
			} else {
				qs[idx] = (qs[idx] & 0x0F) | byte((val&0x0F)<<4)
			}
		}
		for i := 0; i < 256; i++ {
			setNib(i, (i%13)&0x0F)
		}

		const inDim = 256
		for _, sel := range []int{0, 1, 31, 32, 33, 95, 128, 200, 255} {
			in := make([]float32, inDim)
			in[sel] = 1.0
			offOut := uint64(inDim)
			totalAct := inDim + 1
			totalActWithBarrier := totalAct + 64

			dW := h.AllocAndUploadBytes(t, blk)
			kb := gprogram.NewProgramBuilder()
			kb.Q4KGEMV(0, 0, offOut, inDim, 1)
			prog, err := kb.Build()
			require.NoError(t, err)

			runner := gengine.NewVMRunner(h.Driver, h.MathEng)
			require.NoError(t, runner.EnsureBuffers(totalActWithBarrier))
			uploadAct(t, h, runner, 0, in)
			st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
			st.Pad[0] = uint32(totalAct)
			require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, totalActWithBarrier, gengine.VMBuffers{Weights: dW}))
			_ = h.Driver.CommitDeferred(h.Ctx.Stream)
			h.Synchronize(t)
			got := downloadAct(t, h, runner, offOut, 1)[0]
			want := refQ4KWeight(blk, sel)
			assert.InDelta(t, want, got, 1e-4, "Q4_K decode mismatch at weight index %d", sel)
			runner.Close()
			_ = h.Driver.Free(dW)
		}
	})

	t.Run("Q4_0GEMVLlamaShape_MatchesOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name          string
			inDim, outDim int
		}{
			{"small_64x512", 64, 512},
			{"one_block_row", 32, 64},
			{"gate_2560x10240", 2560, 10240},
			{"down_10240x2560", 10240, 2560},

			{"ragged_rows_256x77", 256, 77},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				w := q4_0Blocks(tc.inDim, tc.outDim, 0x9E3779B9)
				x := make([]float32, tc.inDim)
				for i := range x {
					x[i] = float32(math.Sin(float64(i)*0.017)) * 0.5
				}

				dW := h.AllocAndUploadBytes(t, w)
				dX := h.AllocAndUploadFloats(t, x)
				dNew := h.AllocDevice(t, int64(tc.outDim*4))
				defer func() {
					_ = h.Driver.Free(dW)
					_ = h.Driver.Free(dX)
					_ = h.Driver.Free(dNew)
				}()

				args := []any{uint32(tc.inDim), uint32(tc.outDim)}
				bufs := []backend.DevicePtr{dX, dW, dNew}
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_q4_0_kernel",
					[3]uint32{uint32(tc.outDim+7) / 8, 1, 1}, [3]uint32{64, 1, 1}, bufs, args))

				h.Synchronize(t)

				got := h.DownloadFloats(t, dNew, tc.outDim)
				cpu := cpuQ4_0Gemv(w, x, tc.inDim, tc.outDim)

				absN, relN := maxAbsRel(got, cpu)
				t.Logf("%s: new vs CPU f64  maxAbs=%.3e maxRel=%.3e relL2=%.3e", tc.name, absN, relN, relL2(got, cpu))
				harness.AssertCosineSimilarity(t, got, cpu, 0.999999)
				require.Less(t, relL2(got, cpu), 1e-4, "llama-shaped q4_0 kernel diverges from the float64 oracle")

				for i := range cpu {
					assert.InDelta(t, cpu[i], got[i], 2e-3*(1+math.Abs(float64(cpu[i]))), "row %d", i)
				}
			})
		}
	})

	t.Run("Q8_0GEMVLlamaShape_MatchesOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name          string
			inDim, outDim int
		}{
			{"small_64x512", 64, 512},
			{"gate_2560x10240", 2560, 10240},
			{"lm_head_2560x4096", 2560, 4096},
			{"ragged_rows_256x77", 256, 77},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				w := q8_0Blocks(tc.inDim, tc.outDim, 0x85EBCA6B)
				x := make([]float32, tc.inDim)
				for i := range x {
					x[i] = float32(math.Cos(float64(i)*0.013)) * 0.4
				}

				dW := h.AllocAndUploadBytes(t, w)
				dX := h.AllocAndUploadFloats(t, x)
				dNew := h.AllocDevice(t, int64(tc.outDim*4))
				defer func() {
					_ = h.Driver.Free(dW)
					_ = h.Driver.Free(dX)
					_ = h.Driver.Free(dNew)
				}()

				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_q8_0_kernel",
					[3]uint32{uint32(tc.outDim+7) / 8, 1, 1}, [3]uint32{64, 1, 1},
					[]backend.DevicePtr{dX, dW, dNew},
					[]any{uint32(tc.inDim), uint32(tc.outDim)}))
				h.Synchronize(t)

				got := h.DownloadFloats(t, dNew, tc.outDim)
				cpu := cpuQ8_0Gemv(w, x, tc.inDim, tc.outDim)
				absN, relN := maxAbsRel(got, cpu)
				t.Logf("%s: new vs CPU f64  maxAbs=%.3e maxRel=%.3e relL2=%.3e", tc.name, absN, relN, relL2(got, cpu))
				harness.AssertCosineSimilarity(t, got, cpu, 0.999999)
				require.Less(t, relL2(got, cpu), 1e-4, "llama-shaped q8_0 kernel diverges from the float64 oracle")
			})
		}
	})

	t.Run("TorchQuantGEMVRealShapes", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		type shape struct {
			name          string
			inDim, outDim int
		}
		// 32-element block formats; 576 = 18 blocks is not a multiple of 256.
		legacy := []shape{
			{"smolvlm_qkv_576x192", 576, 192},
			{"smolvlm_ffn_576x1536", 576, 1536},
			{"gemma_proj_2560x256", 2560, 256},
			{"qwen_proj_5120x64", 5120, 64},
			{"gemma_down_10240x33", 10240, 33},
		}
		kquant := []shape{
			{"gemma_proj_2560x256", 2560, 256},
			{"gemma_ffn_2560x1025", 2560, 1025},
			{"qwen_proj_5120x64", 5120, 64},
			{"gemma_down_10240x33", 10240, 33},
			{"smollm_1536x576", 1536, 576},
		}

		for _, f := range quantFormats {
			shapes := kquant
			if f.blkElems == 32 {
				shapes = legacy
			}
			cases := make([]gemvCase, len(shapes))
			for i, sh := range shapes {
				cases[i] = newGemvCase(f, sh.name, sh.inDim, sh.outDim, 7000+int64(10*i), false)
			}
			want := gemvTorchRef(t, env, f.name, cases)
			for i, c := range cases {
				t.Run(f.name+"/"+c.name, func(t *testing.T) {
					dW := h.AllocAndUploadBytes(t, c.w)
					dX := h.AllocAndUploadFloats(t, c.x)
					dO := h.AllocDevice(t, int64(c.outDim*4))
					defer func() {
						_ = h.Driver.Free(dW)
						_ = h.Driver.Free(dX)
						_ = h.Driver.Free(dO)
					}()
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.single,
						[3]uint32{uint32((c.outDim + f.rows - 1) / f.rows), 1, 1}, [3]uint32{64, 1, 1},
						[]backend.DevicePtr{dX, dW, dO},
						[]any{uint32(c.inDim), uint32(c.outDim)}))
					h.Synchronize(t)
					assertClose(t, h.DownloadFloats(t, dO, c.outDim), want[i], gemvTol(c.inDim),
						f.name+" GEMV "+c.name)
				})
			}
		}
	})

	t.Run("TorchQuantGEMVCompiled", func(t *testing.T) {
		env := torchref.Shared(t)
		bh := harness.NewRaw(t)
		defer bh.Close()

		for _, f := range quantFormats {
			specs := []struct {
				name          string
				inDim, outDim int
			}{
				{"ragged_rows_512x77", 512, 77},
				{"single_row_512x1", 512, 1},
				{"proj_2560x130", 2560, 130},
				{"ffn_down_10240x33", 10240, 33},
			}
			if f.blkElems == 32 {
				// 18 blocks per row, not a multiple of 256 (K-quants need K%256==0).
				specs = append(specs, struct {
					name          string
					inDim, outDim int
				}{"smolvlm_qkv_576x192", 576, 192})
			}
			cases := make([]gemvCase, len(specs))
			for i, s := range specs {
				cases[i] = newGemvCase(f, s.name, s.inDim, s.outDim, 7900+int64(10*i), false)
			}
			want := gemvTorchRef(t, env, f.name, cases)
			for i, c := range cases {
				t.Run(f.name+"/"+c.name, func(t *testing.T) {
					outOff := uint64(c.inDim)
					act := make([]float32, c.inDim+c.outDim+64)
					copy(act, c.x)
					got := compiledGEMV(t, bh, func(pb *gprogram.ProgramBuilder) {
						pb.QuantizedGEMV(0, 0, outOff, c.inDim, c.outDim, quantTypeByName[f.name])
					}, c.w, nil, act, outOff, c.outDim)
					assertClose(t, got, want[i], gemvTol(c.inDim), "compiled "+f.name+" GEMV "+c.name)
				})
			}
		}
	})

	t.Run("TorchQuantGEMV", func(t *testing.T) {
		const quantGEMVScript = `
import numpy as np, protocol, dequant
ins, p, blobs = protocol.load()
W = dequant.dequant_matrix(p["fmt"], blobs["w"], int(p["outDim"]), int(p["inDim"]))
x = np.asarray(ins["x"], dtype=np.float64)
protocol.save(y=(x @ W.T))
`
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		shapes := []struct {
			name          string
			inDim, outDim int
		}{
			{"square_512x512", 512, 512},
			{"ragged_rows_512x77", 512, 77},
			{"ragged_rows_512x30", 512, 30},
			{"single_row_256x1", 256, 1},

			{"partial_block_768x40", 768, 40},
		}

		for _, f := range quantFormats {
			for _, sh := range shapes {
				if sh.inDim%f.blkElems != 0 && f.blkElems == 32 {
					continue // a 32-element block format has no partial block
				}
				t.Run(f.name+"/"+sh.name, func(t *testing.T) {
					nb := (sh.inDim + f.blkElems - 1) / f.blkElems
					w := make([]byte, sh.outDim*nb*f.blkBytes)
					fixtures.FillWellFormedKBlocks(w, f.blkBytes)
					x := harness.GenerateRandomFloats(5100, sh.inDim, -1, 1)

					ref := env.RunWithBlobs(t, quantGEMVScript,
						map[string]any{"fmt": f.name, "inDim": sh.inDim, "outDim": sh.outDim},
						map[string]torchref.Tensor{"x": torchref.T(x, sh.inDim)},
						map[string][]byte{"w": w})

					dW := h.AllocAndUploadBytes(t, w)
					dX := h.AllocAndUploadFloats(t, x)
					dO := h.AllocDevice(t, int64(sh.outDim*4))
					defer func() {
						_ = h.Driver.Free(dW)
						_ = h.Driver.Free(dX)
						_ = h.Driver.Free(dO)
					}()
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.single,
						[3]uint32{uint32((sh.outDim + f.rows - 1) / f.rows), 1, 1}, [3]uint32{64, 1, 1},
						[]backend.DevicePtr{dX, dW, dO},
						[]any{uint32(sh.inDim), uint32(sh.outDim)}))
					h.Synchronize(t)

					assertClose(t, h.DownloadFloats(t, dO, sh.outDim), ref["y"].Data, 5e-5,
						f.name+" GEMV "+sh.name)
				})
			}
		}
	})
}

func TestGEMVBatched(t *testing.T) {
	t.Run("GEMVBatchedUnified_BitIdenticalToSingleColumn", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		formats := []struct {
			name            string
			batched, single string
			rowsB, rowsS    int
			blkBytes        int
			blkElems        int
		}{
			{"q4_0", "gemv_batched_q4_0_kernel", "gemv_q4_0_kernel", 4, 8, 18, 32},
			{"q8_0", "gemv_batched_q8_0_kernel", "gemv_q8_0_kernel", 4, 8, 34, 32},
			{"q4_K", "gemv_batched_q4_K_kernel", "gemv_q4_K_kernel", 4, 4, 144, 256},
			{"q5_K", "gemv_batched_q5_K_kernel", "gemv_q5_K_kernel", 4, 4, 176, 256},
			{"q6_K", "gemv_batched_q6_K_kernel", "gemv_q6_K_kernel", 2, 4, 210, 256},
		}
		shapes := []struct {
			name          string
			inDim, outDim int
		}{
			{"512x260", 512, 260},
			{"1024x64", 1024, 64},
			{"256x1", 256, 1},
		}
		batches := []int{1, 2, 3, 5, 7, 8, 16}

		for _, f := range formats {
			for _, sh := range shapes {
				for _, M := range batches {
					t.Run(f.name+"/"+sh.name+"/M"+itoa(M), func(t *testing.T) {
						nb := (sh.inDim + f.blkElems - 1) / f.blkElems
						w := make([]byte, sh.outDim*nb*f.blkBytes)
						fixtures.FillWellFormedKBlocks(w, f.blkBytes)

						x := make([]float32, M*sh.inDim)
						for i := range x {
							x[i] = float32(math.Sin(float64(i)*0.013)) * 0.5
						}

						dW := h.AllocAndUploadBytes(t, w)
						dX := h.AllocAndUploadFloats(t, x)
						dB := h.AllocDevice(t, int64(M*sh.outDim*4))
						dS := h.AllocDevice(t, int64(sh.outDim*4))
						defer func() {
							_ = h.Driver.Free(dW)
							_ = h.Driver.Free(dX)
							_ = h.Driver.Free(dB)
							_ = h.Driver.Free(dS)
						}()

						gridFor := func(rows int) [3]uint32 {
							return [3]uint32{uint32((sh.outDim + rows - 1) / rows), 1, 1}
						}
						require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.batched,
							gridFor(f.rowsB), [3]uint32{64, 1, 1},
							[]backend.DevicePtr{dX, dW, dB},
							[]any{uint32(M), uint32(sh.inDim), uint32(sh.outDim)}))
						h.Synchronize(t)
						got := h.DownloadFloats(t, dB, M*sh.outDim)

						for m := 0; m < M; m++ {
							col := dX.Offset(int64(m*sh.inDim*4), int64(sh.inDim*4))
							require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.single,
								gridFor(f.rowsS), [3]uint32{64, 1, 1},
								[]backend.DevicePtr{col, dW, dS},
								[]any{uint32(sh.inDim), uint32(sh.outDim)}))
							h.Synchronize(t)
							want := h.DownloadFloats(t, dS, sh.outDim)

							bad := 0
							for n := range want {
								if want[n] != got[m*sh.outDim+n] {
									bad++
								}
							}
							assert.Zero(t, bad, "column %d: rows differing bitwise", m)
						}
					})
				}
			}
		}
	})

	t.Run("TorchGEMVBatchedQ4_0", func(t *testing.T) { runTorchGemvBatchedBoundary(t, "q4_0") })

	t.Run("TorchGEMVBatchedQ8_0", func(t *testing.T) { runTorchGemvBatchedBoundary(t, "q8_0") })

	t.Run("TorchGEMVBatchedQ4K", func(t *testing.T) { runTorchGemvBatchedBoundary(t, "q4_K") })

	t.Run("TorchGEMVBatchedQ5K", func(t *testing.T) { runTorchGemvBatchedBoundary(t, "q5_K") })

	t.Run("TorchGEMVBatchedQ6K", func(t *testing.T) { runTorchGemvBatchedBoundary(t, "q6_K") })

	t.Run("TorchQuantGEMVBatched", func(t *testing.T) {
		const quantGEMMScript = `
import numpy as np, protocol, dequant
ins, p, blobs = protocol.load()
W = dequant.dequant_matrix(p["fmt"], blobs["w"], int(p["outDim"]), int(p["inDim"]))
X = np.asarray(ins["x"], dtype=np.float64).reshape(int(p["M"]), int(p["inDim"]))
protocol.save(y=(X @ W.T))
`
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		const inDim, outDim = 512, 68

		for _, f := range quantFormats {
			for _, M := range []int{1, 2, 3, 5, 7, 8, 16} {
				rows := f.batchedRows
				t.Run(fmt.Sprintf("%s/M%d", f.name, M), func(t *testing.T) {
					nb := (inDim + f.blkElems - 1) / f.blkElems
					w := make([]byte, outDim*nb*f.blkBytes)
					fixtures.FillWellFormedKBlocks(w, f.blkBytes)
					x := harness.GenerateRandomFloats(5200, M*inDim, -1, 1)

					ref := env.RunWithBlobs(t, quantGEMMScript,
						map[string]any{"fmt": f.name, "inDim": inDim, "outDim": outDim, "M": M},
						map[string]torchref.Tensor{"x": torchref.T(x, M, inDim)},
						map[string][]byte{"w": w})

					dW := h.AllocAndUploadBytes(t, w)
					dX := h.AllocAndUploadFloats(t, x)
					dO := h.AllocDevice(t, int64(M*outDim*4))
					defer func() {
						_ = h.Driver.Free(dW)
						_ = h.Driver.Free(dX)
						_ = h.Driver.Free(dO)
					}()
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.batched,
						[3]uint32{uint32((outDim + rows - 1) / rows), 1, 1}, [3]uint32{64, 1, 1},
						[]backend.DevicePtr{dX, dW, dO},
						[]any{uint32(M), uint32(inDim), uint32(outDim)}))
					h.Synchronize(t)

					assertClose(t, h.DownloadFloats(t, dO, M*outDim), ref["y"].Data, 5e-5,
						fmt.Sprintf("%s batched GEMV M=%d", f.name, M))
				})
			}
		}
	})
}

func TestGEMVPinnedSplit(t *testing.T) {
	t.Run("PinnedSplitGEMV_Widening_MatchesOracle", func(t *testing.T) {
		testPinnedSplitGEMVShape(t, 256, 512, 128)
	})

	t.Run("PinnedSplitGEMV_Narrowing_MatchesOracle", func(t *testing.T) {
		testPinnedSplitGEMVShape(t, 512, 256, 64)
	})

	t.Run("PinnedSplitGEMV_RealBonsaiGateScale_MatchesOracle", func(t *testing.T) {
		testPinnedSplitGEMVShape(t, 5120, 17408, 4352)
	})

	t.Run("PinnedSplitGEMV_RealBonsaiDownScale_MatchesOracle", func(t *testing.T) {
		testPinnedSplitGEMVShape(t, 17408, 5120, 1280)
	})

	t.Run("TorchGEMVPinnedSplit", func(t *testing.T) {
		env := torchref.Shared(t)
		bh := harness.NewRaw(t)
		defer bh.Close()

		for _, name := range []string{"q4_0", "q8_0", "q4_K", "q5_K", "q6_K"} {
			f := quantFmtByName(t, name)
			specs := []struct {
				name                      string
				inDim, outDim, pinnedRows int
			}{
				{"hot_not_tile_multiple_512x96_h5", 512, 96, 5},
				{"half_split_512x128_h64", 512, 128, 64},
				{"all_cold_512x64_h0", 512, 64, 0},
				{"all_hot_512x64_h64", 512, 64, 64},
				{"one_hot_row_512x77_h1", 512, 77, 1},
				{"gemma_scale_2560x1024_h256", 2560, 1024, 256},
				{"nonzero_offsets_512x96_h37", 512, 96, 37},
			}
			cases := make([]gemvCase, len(specs))
			for i, s := range specs {
				cases[i] = newGemvCase(f, s.name, s.inDim, s.outDim, 8100+int64(10*i), false)
			}
			want := gemvTorchRef(t, env, f.name, cases)
			for i, c := range cases {
				pinnedRows := specs[i].pinnedRows
				t.Run(f.name+"/"+c.name, func(t *testing.T) {
					nb := (c.inDim + f.blkElems - 1) / f.blkElems
					rb := nb * f.blkBytes
					// Byte offsets of the weights and pinned rows; one case is non-zero to catch a kernel that drops InBOffset.
					var wOff, hotOff uint64
					if strings.HasPrefix(c.name, "nonzero_offsets") {
						wOff, hotOff = 256, 512
					}
					hot := make([]byte, int(hotOff)+max(pinnedRows, 1)*rb) // slot must be bound even when no row reads it
					copy(hot[hotOff:], c.w[:pinnedRows*rb])
					cold := make([]byte, int(wOff)+len(c.w))
					copy(cold[wOff:], c.w)
					clear(cold[int(wOff) : int(wOff)+pinnedRows*rb])
					for i := 0; i < int(wOff); i++ {
						cold[i] = 0x5a // pad poisoned: reading it gives garbage, not zeros
					}
					for i := 0; i < int(hotOff); i++ {
						hot[i] = 0x5a
					}
					outOff := uint64(c.inDim)
					act := make([]float32, c.inDim+c.outDim+64)
					copy(act, c.x)
					got := compiledGEMV(t, bh, func(pb *gprogram.ProgramBuilder) {
						pb.QuantizedGEMVPinnedSplit(0, wOff, outOff, hotOff, c.inDim, c.outDim, pinnedRows, quantTypeByName[f.name])
					}, cold, hot, act, outOff, c.outDim)
					assert.Len(t, got, c.outDim)
					assertClose(t, got, want[i], gemvTol(c.inDim), "pinned-split "+f.name+" "+c.name)
				})
			}
		}
	})
}

func TestPQ2_0GEMV(t *testing.T) {
	t.Run("PQ2_0MetalAlgorithm_GEMV", func(t *testing.T) {
		shapes := []struct{ inDim, outDim int }{{128, 1}, {128, 9}, {256, 64}, {640, 77}, {5120, 130}, {17408, 24}}
		for _, sh := range shapes {
			for _, M := range []int{1, 2, 3, 5, 8, 13, 16} {
				t.Run(fmt.Sprintf("%dx%d/M%d", sh.inDim, sh.outDim, M), func(t *testing.T) {
					w := pq2_0Blocks(sh.inDim, sh.outDim, 17)
					rb := (sh.inDim + 127) / 128 * 34
					x := sinFloats(M*sh.inDim, 0.011)
					got := make([]float32, M*sh.outDim)
					if M == 1 {
						// gemv_pq2_0_kernel: NR=4, two simdgroups per threadgroup -> 8 rows/group.
						for g := 0; g < (sh.outDim+7)/8; g++ {
							for sg := 0; sg < 2; sg++ {
								fr := g*8 + sg*4
								if fr >= sh.outDim {
									continue
								}
								mslGemvPQ2(x, w, got, 1, 1, sh.inDim, sh.outDim, fr, 4)
							}
						}
					} else {
						// gemv_batched_pq2_0_kernel: NR=2, two simdgroups -> 4 rows/group; MROWS is M rounded up to pow2.
						mrows := 2
						for mrows < M {
							mrows <<= 1
						}
						for g := 0; g < (sh.outDim+3)/4; g++ {
							for sg := 0; sg < 2; sg++ {
								fr := g*4 + sg*2
								if fr >= sh.outDim {
									continue
								}
								mslGemvPQ2(x, w, got, M, mrows, sh.inDim, sh.outDim, fr, 2)
							}
						}
					}
					var maxAbs float64
					want := make([]float64, M*sh.outDim)
					for m := 0; m < M; m++ {
						for r := 0; r < sh.outDim; r++ {
							v := oraclePQ2_0(w[r*rb:(r+1)*rb], x[m*sh.inDim:(m+1)*sh.inDim], sh.inDim)
							want[m*sh.outDim+r] = v
							maxAbs = math.Max(maxAbs, math.Abs(v))
						}
					}
					tol := maxAbs*3e-5 + 1e-5
					for i := range want {
						require.InDelta(t, want[i], float64(got[i]), tol, "element %d", i)
					}
				})
			}
		}
	})

	t.Run("PQ2_0GEMV_MatchesOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		shapes := []struct{ inDim, outDim int }{
			{128, 1}, {128, 9}, {256, 64}, {640, 77}, {5120, 130}, {17408, 24}, {6144, 8},
		}
		for _, sh := range shapes {
			for _, M := range []int{1, 3, 8, 16} {
				t.Run(fmt.Sprintf("%dx%d/M%d", sh.inDim, sh.outDim, M), func(t *testing.T) {
					w := pq2_0Blocks(sh.inDim, sh.outDim, 17)
					rb := (sh.inDim + 127) / 128 * 34
					x := sinFloats(M*sh.inDim, 0.011)
					dW := h.AllocAndUploadBytes(t, w)
					dX := h.AllocAndUploadFloats(t, x)
					dO := h.AllocDevice(t, int64(M*sh.outDim*4))
					defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dX); _ = h.Driver.Free(dO) }()

					if M == 1 {
						require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_pq2_0_kernel",
							[3]uint32{uint32((sh.outDim + 7) / 8), 1, 1}, [3]uint32{64, 1, 1},
							[]backend.DevicePtr{dX, dW, dO}, []any{uint32(sh.inDim), uint32(sh.outDim)}))
					} else {
						require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_batched_pq2_0_kernel",
							[3]uint32{uint32((sh.outDim + 3) / 4), 1, 1}, [3]uint32{64, 1, 1},
							[]backend.DevicePtr{dX, dW, dO}, []any{uint32(M), uint32(sh.inDim), uint32(sh.outDim)}))
					}
					h.Synchronize(t)
					got := h.DownloadFloats(t, dO, M*sh.outDim)
					var maxAbs float64
					want := make([]float64, M*sh.outDim)
					for m := 0; m < M; m++ {
						for r := 0; r < sh.outDim; r++ {
							v := oraclePQ2_0(w[r*rb:(r+1)*rb], x[m*sh.inDim:(m+1)*sh.inDim], sh.inDim)
							want[m*sh.outDim+r] = v
							maxAbs = math.Max(maxAbs, math.Abs(v))
						}
					}
					tol := maxAbs*3e-5 + 1e-5
					for i := range want {
						require.InDelta(t, want[i], float64(got[i]), tol, "element %d (col %d row %d)", i, i/sh.outDim, i%sh.outDim)
					}
				})
			}
		}
	})

	t.Run("TorchPQ2_0GEMV", func(t *testing.T) {
		const script = `
import numpy as np, torch, protocol, dequant
ins, p, blobs = protocol.load()
Ws = [torch.from_numpy(dequant.dequant_matrix("pq2_0", blobs["w%d" % i], s["outDim"], s["inDim"]))
      for i, s in enumerate(p["shapes"])]
out = {}
for c, cs in enumerate(p["cases"]):
    sh = p["shapes"][cs["shape"]]
    X = torch.from_numpy(ins["x%d" % c].astype(np.float64)).reshape(cs["M"], sh["inDim"])
    out["y%d" % c] = torch.matmul(X, Ws[cs["shape"]].T).numpy()
protocol.save(**out)
`
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		shapes := []struct{ inDim, outDim int }{
			{128, 1}, {128, 9}, {256, 64}, {640, 77}, {1280, 30}, {5120, 66},
		}
		ms := []int{1, 2, 3, 5, 8, 16}

		type gemvCase struct{ shape, M int }
		var cases []gemvCase
		paramShapes := []map[string]any{}
		blobs := map[string][]byte{}
		for i, sh := range shapes {
			blobs[fmt.Sprintf("w%d", i)] = pq2_0Blocks(sh.inDim, sh.outDim, uint32(31+i))
			paramShapes = append(paramShapes, map[string]any{"inDim": sh.inDim, "outDim": sh.outDim})
			for _, m := range ms {
				cases = append(cases, gemvCase{i, m})
			}
		}
		paramCases := []map[string]any{}
		inputs := map[string]torchref.Tensor{}
		xs := make([][]float32, len(cases))
		for c, k := range cases {
			sh := shapes[k.shape]
			xs[c] = harness.GenerateRandomFloats(int64(7000+c), k.M*sh.inDim, -1, 1)
			inputs[fmt.Sprintf("x%d", c)] = torchref.T(xs[c], k.M, sh.inDim)
			paramCases = append(paramCases, map[string]any{"shape": k.shape, "M": k.M})
		}
		ref := env.RunWithBlobs(t, script, map[string]any{"shapes": paramShapes, "cases": paramCases}, inputs, blobs)

		for c, k := range cases {
			sh := shapes[k.shape]
			t.Run(fmt.Sprintf("K%d_N%d/M%d", sh.inDim, sh.outDim, k.M), func(t *testing.T) {
				dW := h.AllocAndUploadBytes(t, blobs[fmt.Sprintf("w%d", k.shape)])
				dX := h.AllocAndUploadFloats(t, xs[c])
				dO := h.AllocDevice(t, int64(k.M*sh.outDim*4))
				defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dX); _ = h.Driver.Free(dO) }()
				if k.M == 1 {
					// gemv_pq2_0_kernel: 8 output rows per 64-thread workgroup.
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_pq2_0_kernel",
						[3]uint32{uint32((sh.outDim + 7) / 8), 1, 1}, [3]uint32{64, 1, 1},
						[]backend.DevicePtr{dX, dW, dO}, []any{uint32(sh.inDim), uint32(sh.outDim)}))
				} else {
					// gemv_batched_pq2_0_kernel: 4 output rows per workgroup, M columns.
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_batched_pq2_0_kernel",
						[3]uint32{uint32((sh.outDim + 3) / 4), 1, 1}, [3]uint32{64, 1, 1},
						[]backend.DevicePtr{dX, dW, dO}, []any{uint32(k.M), uint32(sh.inDim), uint32(sh.outDim)}))
				}
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, k.M*sh.outDim), ref[fmt.Sprintf("y%d", c)].Data, 5e-5,
					fmt.Sprintf("pq2_0 GEMV K%d N%d M%d", sh.inDim, sh.outDim, k.M))
			})
		}
	})
}

func TestQ4_1GEMV(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Q4_1GEMV_MatchesOracle", func(t *testing.T) {
		shapes := []struct{ inDim, outDim int }{{32, 1}, {64, 9}, {2048, 512}, {512, 2048}, {640, 77}, {5120, 130}}
		for _, sh := range shapes {
			for _, M := range []int{1, 3, 8, 16} {
				t.Run(fmt.Sprintf("%dx%d/M%d", sh.inDim, sh.outDim, M), func(t *testing.T) {
					w := q4_1Blocks(sh.inDim, sh.outDim, 17)
					rb := (sh.inDim + 31) / 32 * 20
					x := sinFloats(M*sh.inDim, 0.011)
					dW := h.AllocAndUploadBytes(t, w)
					dX := h.AllocAndUploadFloats(t, x)
					dO := h.AllocDevice(t, int64(M*sh.outDim*4))
					defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dX); _ = h.Driver.Free(dO) }()
					if M == 1 {
						require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_q4_1_kernel",
							[3]uint32{uint32((sh.outDim + 7) / 8), 1, 1}, [3]uint32{64, 1, 1},
							[]backend.DevicePtr{dX, dW, dO}, []any{uint32(sh.inDim), uint32(sh.outDim)}))
					} else {
						require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_batched_q4_1_kernel",
							[3]uint32{uint32((sh.outDim + 3) / 4), 1, 1}, [3]uint32{64, 1, 1},
							[]backend.DevicePtr{dX, dW, dO}, []any{uint32(M), uint32(sh.inDim), uint32(sh.outDim)}))
					}
					h.Synchronize(t)
					got := h.DownloadFloats(t, dO, M*sh.outDim)
					var maxAbs float64
					want := make([]float64, M*sh.outDim)
					for m := 0; m < M; m++ {
						for r := 0; r < sh.outDim; r++ {
							v := oracleQ4_1(w[r*rb:(r+1)*rb], x[m*sh.inDim:(m+1)*sh.inDim], sh.inDim)
							want[m*sh.outDim+r] = v
							maxAbs = math.Max(maxAbs, math.Abs(v))
						}
					}
					tol := maxAbs*3e-5 + 1e-5
					for i := range want {
						require.InDelta(t, want[i], float64(got[i]), tol, "element %d (col %d row %d)", i, i/sh.outDim, i%sh.outDim)
					}
				})
			}
		}
	})
}

func TestQ4_1FusedProjections(t *testing.T) {
	t.Run("Q4_1FusedProjections", func(t *testing.T) {
		const inDim = 256
		bh := harness.NewRaw(t)
		defer bh.Close()
		d := bh.D
		type tc struct {
			name       string
			n          [3]int
			swiglu     bool
			sameInput  bool
			wantLaunch int
		}
		for _, c := range []tc{
			{"qkv", [3]int{512, 128, 128}, false, true, 1},
			{"qkv_small", [3]int{8, 4, 4}, false, true, 1},
			{"gateup_swiglu", [3]int{384, 384, 0}, true, true, 1},
			{"different_inputs", [3]int{64, 64, 64}, false, false, 3},
		} {
			t.Run(c.name, func(t *testing.T) {
				n := c.n
				ws := make([][]byte, 3)
				var wAll []byte
				offs := make([]uint64, 3)
				for i := 0; i < 3; i++ {
					if n[i] == 0 {
						continue
					}
					ws[i] = q4_1Blocks(inDim, n[i], uint32(40+i))
					offs[i] = uint64(len(wAll))
					wAll = append(wAll, ws[i]...)
				}
				xs := [][]float32{sinFloats(inDim, 0.013), sinFloats(inDim, 0.021), sinFloats(inDim, 0.034)}
				// activation pool: x0 x1 x2 | out0 out1 out2 (| swiglu out)
				offX := []uint64{0, inDim, 2 * inDim}
				offOut := []uint64{3 * inDim, 3*inDim + 1024, 3*inDim + 2048}
				act := make([]float32, 3*inDim+4096)
				for i := range xs {
					copy(act[offX[i]:], xs[i])
				}
				dAct := bh.AllocFloats(t, act)
				defer d.Free(dAct)
				dW, err := d.Alloc(int64(len(wAll)))
				require.NoError(t, err)
				defer d.Free(dW)
				require.NoError(t, d.MemcpyH2D(dW, wAll))
				b := gprogram.NewProgramBuilder()
				in := func(i int) uint64 {
					if c.sameInput {
						return offX[0]
					}
					return offX[i]
				}
				if c.swiglu {
					b.QuantizedGEMV(in(0), offs[0], offOut[0], inDim, n[0], gprogram.QUANT_Q_4_1)
					b.QuantizedGEMV(in(1), offs[1], offOut[1], inDim, n[1], gprogram.QUANT_Q_4_1)
					b.SwiGLU(offOut[0], offOut[1], offOut[2], n[0])
				} else {
					for i := 0; i < 3; i++ {
						b.QuantizedGEMV(in(i), offs[i], offOut[i], inDim, n[i], gprogram.QUANT_Q_4_1)
					}
				}
				prog, err := b.Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dAct, Weights: dW})
				require.NoError(t, err)
				require.Equal(t, c.wantLaunch, compiled.NumCommands)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				read := func(off uint64, cnt int) []float32 {
					out := make([]float32, cnt)
					require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), cnt*4), dAct.Offset(int64(off)*4, int64(cnt)*4)))
					return out
				}
				rb := inDim / 32 * 20
				ref := func(i, row int) float64 {
					return oracleQ4_1(ws[i][row*rb:(row+1)*rb], xs[map[bool]int{true: 0, false: i}[c.sameInput]], inDim)
				}
				if c.swiglu {
					got := read(offOut[2], n[0])
					for r := 0; r < n[0]; r++ {
						g, u := ref(0, r), ref(1, r)
						want := u * (g / (1 + math.Exp(-g)))
						require.InDelta(t, want, float64(got[r]), 3e-4*math.Max(1, math.Abs(want)), "row %d", r)
					}
					return
				}
				for i := 0; i < 3; i++ {
					got := read(offOut[i], n[i])
					for r := 0; r < n[i]; r++ {
						want := ref(i, r)
						require.InDelta(t, want, float64(got[r]), 3e-4*math.Max(1, math.Abs(want)), "matrix %d row %d", i, r)
					}
				}
			})
		}
	})
}

func TestQ4KGEMVResidual(t *testing.T) {
	t.Run("TorchQ4KGEMVResidual", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()
		f := quantFmtByName(t, "q4_K")

		specs := []struct {
			name          string
			inDim, outDim int
			zeroResidual  bool
		}{
			{"square_512x512", 512, 512, false},
			{"ragged_rows_512x77", 512, 77, false},
			{"single_row_256x1", 256, 1, false},
			{"partial_block_768x40", 768, 40, false},
			{"gemma_proj_2560x1025", 2560, 1025, false},
			{"gemma_down_10240x33", 10240, 33, false},
			{"zero_residual_512x64", 512, 64, true},
		}
		cases := make([]gemvCase, len(specs))
		for i, s := range specs {
			cases[i] = newGemvCase(f, s.name, s.inDim, s.outDim, 7500+int64(10*i), true)
			if s.zeroResidual {
				cases[i].r = make([]float32, s.outDim)
			}
		}
		want := gemvTorchRef(t, env, f.name, cases)

		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				dW := h.AllocAndUploadBytes(t, c.w)
				dX := h.AllocAndUploadFloats(t, c.x)
				dR := h.AllocAndUploadFloats(t, c.r)
				dO := h.AllocDevice(t, int64(c.outDim*4))
				defer func() {
					_ = h.Driver.Free(dW)
					_ = h.Driver.Free(dX)
					_ = h.Driver.Free(dR)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_residual_q4_K_kernel",
					[3]uint32{uint32((c.outDim + 3) / 4), 1, 1}, [3]uint32{64, 1, 1},
					[]backend.DevicePtr{dX, dW, dO, dR},
					[]any{uint32(c.inDim), uint32(c.outDim)}))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, c.outDim), want[i], gemvTol(c.inDim),
					"q4_K GEMV+residual "+c.name)
			})
		}
	})

	t.Run("TorchQ4KGEMVResidualCompiled", func(t *testing.T) {
		env := torchref.Shared(t)
		bh := harness.NewRaw(t)
		defer bh.Close()
		f := quantFmtByName(t, "q4_K")

		specs := []struct {
			name          string
			inDim, outDim int
			inPlace       bool
		}{
			{"separate_out_512x77", 512, 77, false},
			{"separate_out_2560x256", 2560, 256, false},
			{"in_place_512x64", 512, 64, true},
			{"in_place_2560x128", 2560, 128, true},
		}
		cases := make([]gemvCase, len(specs))
		for i, s := range specs {
			cases[i] = newGemvCase(f, s.name, s.inDim, s.outDim, 7700+int64(10*i), true)
		}
		want := gemvTorchRef(t, env, f.name, cases)

		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				outOff, resOff := uint64(c.inDim), uint64(c.inDim+c.outDim)
				act := make([]float32, c.inDim+2*c.outDim+64)
				copy(act, c.x)
				copy(act[resOff:], c.r)
				if specs[i].inPlace {
					outOff = resOff
				}
				got := compiledGEMV(t, bh, func(pb *gprogram.ProgramBuilder) {
					pb.Q4KGEMVWithResidualAdd(0, 0, outOff, resOff, c.inDim, c.outDim)
				}, c.w, nil, act, outOff, c.outDim)
				assertClose(t, got, want[i], gemvTol(c.inDim), "compiled q4_K GEMV+residual "+c.name)
			})
		}
	})
}
