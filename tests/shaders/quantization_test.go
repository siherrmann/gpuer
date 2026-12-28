package shaders

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	gcompile "github.com/siherrmann/gpuer/core/engine/compile"
	gprogram "github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/core/fp16"
	"github.com/siherrmann/gpuer/tests/harness"
	"github.com/siherrmann/gpuer/tests/internal/fixtures"
	"github.com/siherrmann/gpuer/tests/torchref"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestBF16GEMV(t *testing.T) {
	t.Run("BF16GEMV_AlignmentsMatchOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		shapes := []struct{ inDim, outDim int }{{5120, 48}, {5120, 1}, {2560, 31}, {1000, 17}, {4097, 9}, {5120, 3000}}
		for _, sh := range shapes {
			for _, pad := range []int{0, 2, 4, 16} {
				t.Run(fmt.Sprintf("%dx%d/pad%d", sh.inDim, sh.outDim, pad), func(t *testing.T) {
					wf := harness.GenerateRandomFloats(int64(sh.inDim+sh.outDim), sh.inDim*sh.outDim, -1, 1)
					raw := make([]byte, pad+2*len(wf))
					wq := make([]float64, len(wf))
					for i, v := range wf {
						b := uint16(math.Float32bits(v) >> 16)
						raw[pad+2*i], raw[pad+2*i+1] = byte(b), byte(b>>8)
						wq[i] = float64(math.Float32frombits(uint32(b) << 16))
					}
					x := sinFloats(sh.inDim, 0.017)
					dW := h.AllocAndUploadBytes(t, raw)
					dX := h.AllocAndUploadFloats(t, x)
					dO := h.AllocDevice(t, int64(sh.outDim*4))
					defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dX); _ = h.Driver.Free(dO) }()
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_bf16_kernel",
						[3]uint32{uint32(sh.outDim), 1, 1}, [3]uint32{1024, 1, 1},
						[]backend.DevicePtr{dX, dW.Offset(int64(pad), int64(2*len(wf))), dO},
						[]any{uint32(sh.inDim), uint32(sh.outDim)}))
					h.Synchronize(t)
					got := h.DownloadFloats(t, dO, sh.outDim)
					for r := 0; r < sh.outDim; r++ {
						var want float64
						for k := 0; k < sh.inDim; k++ {
							want += wq[r*sh.inDim+k] * float64(x[k])
						}
						require.InDelta(t, want, float64(got[r]), 1e-3, "row %d", r)
					}
				})
			}
		}
	})

	t.Run("TorchBF16GEMV", func(t *testing.T) {
		runDenseGEMV(t, "gemv_bf16_kernel", "bf16")
	})
}

func TestDenseGEMVBatched(t *testing.T) {
	t.Run("DenseGEMVBatched_MatchesOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		// The launch shape the compiler gives the dense batched GEMV: row blocks under DenseGEMVRowBlocks, one
		// simdgroup per output row (strided over the grid) otherwise.
		rowBlocks := false
		if p, ok := h.Driver.(interface{ DenseGEMVRowBlocks() bool }); ok {
			rowBlocks = p.DenseGEMVRowBlocks()
		}
		type fmtCase struct {
			name   string
			kernel string
			bytes  int
		}
		formats := []fmtCase{
			{"fp32", "gemv_batched_f32_kernel", 4},
			{"bf16", "gemv_batched_bf16_kernel", 2},
			{"fp16", "gemv_batched_f16_kernel", 2},
		}
		shapes := []struct{ inDim, outDim int }{{5120, 48}, {2560, 2047}, {2560, 2048}, {1000, 17}, {4097, 9}, {515, 3000}}
		for _, f := range formats {
			for _, sh := range shapes {
				for _, pad := range []int{0, 2, 4, 16} {
					if f.bytes == 4 && pad == 2 {
						continue
					}
					t.Run(fmt.Sprintf("%s/%dx%d/pad%d", f.name, sh.inDim, sh.outDim, pad), func(t *testing.T) {
						wf := harness.GenerateRandomFloats(int64(sh.inDim+sh.outDim), sh.inDim*sh.outDim, -1, 1)
						var raw []byte
						wq := make([]float64, len(wf))
						switch f.name {
						case "fp32":
							raw = make([]byte, pad+4*len(wf))
							for i, v := range wf {
								b := math.Float32bits(v)
								raw[pad+4*i], raw[pad+4*i+1], raw[pad+4*i+2], raw[pad+4*i+3] = byte(b), byte(b>>8), byte(b>>16), byte(b>>24)
								wq[i] = float64(v)
							}
						case "bf16":
							raw = make([]byte, pad+2*len(wf))
							for i, v := range wf {
								b := uint16(math.Float32bits(v) >> 16)
								raw[pad+2*i], raw[pad+2*i+1] = byte(b), byte(b>>8)
								wq[i] = float64(math.Float32frombits(uint32(b) << 16))
							}
						default:
							var body []byte
							body, wq = fp16Weights(wf)
							raw = append(make([]byte, pad), body...)
						}
						dW := h.AllocAndUploadBytes(t, raw)
						defer func() { _ = h.Driver.Free(dW) }()
						wptr := dW.Offset(int64(pad), int64(len(raw)-pad))
						for _, M := range []int{2, 3, 7, 9, 16} {
							x := make([]float32, M*sh.inDim)
							for i := range x {
								x[i] = float32(math.Sin(float64(i)*0.0137)) * float32(0.3+math.Cos(float64(i)*0.0031)*2.5)
							}
							dX := h.AllocAndUploadFloats(t, x)
							dO := h.AllocDevice(t, int64(M*sh.outDim*4))
							rows := (uint32(sh.outDim) + 7) / 8
							if rowBlocks && sh.outDim < 2048 {
								rows = uint32(sh.outDim)
							}
							require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.kernel,
								[3]uint32{rows, 1, 1}, [3]uint32{256, 1, 1},
								[]backend.DevicePtr{dX, wptr, dO},
								[]any{uint32(M), uint32(sh.inDim), uint32(sh.outDim)}))
							h.Synchronize(t)
							got := h.DownloadFloats(t, dO, M*sh.outDim)
							for m := 0; m < M; m++ {
								for r := 0; r < sh.outDim; r++ {
									var want float64
									for k := 0; k < sh.inDim; k++ {
										want += wq[r*sh.inDim+k] * float64(x[m*sh.inDim+k])
									}
									require.InDelta(t, want, float64(got[m*sh.outDim+r]), 2e-4*math.Sqrt(float64(sh.inDim))+1e-4, "M=%d m=%d row %d", M, m, r)
								}
							}
							_ = h.Driver.Free(dX)
							_ = h.Driver.Free(dO)
						}
					})
				}
			}
		}
	})

	t.Run("TorchDenseGEMVBatched", func(t *testing.T) {
		env := torchref.Shared(t)

		// gemv_batched_f32_kernel clamps M to 16 (MG_GEMV_BATCH_MAXM); the compiler only routes 2..16 to it.
		var cases []tgdLinearCase
		for _, m := range []int{1, 2, 3, 4, 5, 7, 8, 9, 15, 16} {
			cases = append(cases, tgdLinearCase{fmt.Sprintf("M%d_k96_n70", m), m, 96, 70})
		}
		cases = append(cases,
			tgdLinearCase{"M2_odd_in_67x33", 2, 67, 33},
			tgdLinearCase{"M5_odd_in_130x1", 5, 130, 1},
			tgdLinearCase{"M16_k512_n77", 16, 512, 77},
			tgdLinearCase{"M3_tiny_in_3x9", 3, 3, 9},
		)
		xs, ws, refs := tgdLinearData(t, env, 7500, cases)

		t.Run("compiled", func(t *testing.T) {
			bh := harness.NewRaw(t)
			defer bh.Close()
			for i, c := range cases {
				t.Run(c.name, func(t *testing.T) {
					got := tgdRunCompiled(t, bh, xs[i], ws[i], c.m, c.k, c.n)
					tgdAssertClose(t, got, refs[i], 1e-4, "dense batched GEMV (compiled) "+c.name)
				})
			}
		})

		t.Run("kernel", func(t *testing.T) {
			h := harness.New(t)
			defer h.Close()
			for i, c := range cases {
				t.Run(c.name, func(t *testing.T) {
					dX := h.AllocAndUploadFloats(t, xs[i])
					dW := h.AllocAndUploadFloats(t, ws[i])
					dO := h.AllocDevice(t, int64(c.m*c.n*4))
					defer func() {
						_ = h.Driver.Free(dX)
						_ = h.Driver.Free(dW)
						_ = h.Driver.Free(dO)
					}()
					groups := uint32(16)
					if c.n < 16 {
						groups = uint32(c.n)
					}
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "gemv_batched_f32_kernel",
						[3]uint32{groups, 1, 1}, [3]uint32{256, 1, 1},
						[]backend.DevicePtr{dX, dW, dO},
						[]any{uint32(c.m), uint32(c.k), uint32(c.n)}))
					h.Synchronize(t)
					tgdAssertClose(t, h.DownloadFloats(t, dO, c.m*c.n), refs[i], 1e-4, "gemv_batched_f32_kernel "+c.name)
				})
			}
		})
	})
}

func TestFP16GEMV(t *testing.T) {
	t.Run("FP16GEMV_AlignmentsMatchOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		shapes := []struct{ inDim, outDim int }{{5120, 48}, {5120, 1}, {1000, 17}, {4097, 9}, {37, 5}}
		for _, sh := range shapes {
			for _, pad := range []int{0, 2, 4, 16} {
				t.Run(fmt.Sprintf("%dx%d/pad%d", sh.inDim, sh.outDim, pad), func(t *testing.T) {
					wf := harness.GenerateRandomFloats(int64(sh.inDim+sh.outDim), sh.inDim*sh.outDim, -1, 1)
					packed, wq := fp16Weights(wf)
					raw := make([]byte, pad+len(packed))
					copy(raw[pad:], packed)
					x := sinFloats(sh.inDim, 0.017)
					dW := h.AllocAndUploadBytes(t, raw)
					dX := h.AllocAndUploadFloats(t, x)
					dO := h.AllocDevice(t, int64(sh.outDim*4))
					defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dX); _ = h.Driver.Free(dO) }()
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, string(backend.KERNEL_GEMV_F16),
						[3]uint32{uint32(sh.outDim), 1, 1}, [3]uint32{1024, 1, 1},
						[]backend.DevicePtr{dX, dW.Offset(int64(pad), int64(len(packed))), dO},
						[]any{uint32(sh.inDim), uint32(sh.outDim)}))
					h.Synchronize(t)
					got := h.DownloadFloats(t, dO, sh.outDim)
					for r := 0; r < sh.outDim; r++ {
						var want float64
						for k := 0; k < sh.inDim; k++ {
							want += wq[r*sh.inDim+k] * float64(x[k])
						}
						require.InDelta(t, want, float64(got[r]), 1e-3, "row %d", r)
					}
				})
			}
		}
	})

	t.Run("TorchFP16GEMV", func(t *testing.T) {
		runDenseGEMV(t, string(backend.KERNEL_GEMV_F16), "fp16")
	})
}

func TestPQ2_0GEMM(t *testing.T) {
	t.Run("PQ2_0GEMM_MatchesOracle", func(t *testing.T) {
		for _, k := range []int{128, 640, 5120} {
			for _, n := range []int{200, 576} {
				for _, m := range []int{5, 70, 300} {
					name := fmt.Sprintf("K%d/N%d/M%d", k, n, m)
					t.Run(name, func(t *testing.T) {
						bh := harness.NewRaw(t)
						defer bh.Close()
						d := bh.D
						x := harness.GenerateRandomFloats(int64(m*n+k), m*k, -1, 1)
						wBytes := pq2_0Blocks(k, n, 13)
						act := make([]float32, m*k+m*n+64)
						copy(act, x)
						dA := bh.AllocFloats(t, act)
						defer d.Free(dA)
						dW, err := d.Alloc(int64(len(wBytes)))
						require.NoError(t, err)
						defer d.Free(dW)
						require.NoError(t, d.MemcpyH2D(dW, wBytes))
						kb := gprogram.NewProgramBuilder()
						kb.QuantizedGEMM(0, 0, uint64(m*k), m, k, n, gprogram.QUANT_PQ_2_0)
						prog, err := kb.Build()
						require.NoError(t, err)
						compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, Weights: dW})
						require.NoError(t, err)
						require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
						require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
						require.NoError(t, d.SynchronizeDevice())
						out := make([]float32, m*n)
						require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dA.Offset(int64(m*k)*4, int64(m*n)*4)))
						rb := (k + 127) / 128 * 34
						var ss float64
						wants := make([]float64, m*n)
						for mi := 0; mi < m; mi++ {
							for col := 0; col < n; col++ {
								w := oraclePQ2_0(wBytes[col*rb:(col+1)*rb], x[mi*k:(mi+1)*k], k)
								wants[mi*n+col] = w
								ss += w * w
							}
						}
						rms := math.Sqrt(ss / float64(m*n))
						bad := 0
						for idx, want := range wants {
							got := float64(out[idx])
							if math.IsNaN(got) || math.Abs(got-want)/rms > 5e-3 {
								bad++
							}
						}
						require.Zero(t, bad, "%s: %d of %d outputs differ from the float64 oracle", name, bad, len(wants))
					})
				}
			}
		}
	})

	t.Run("TorchPQ2_0GEMM", func(t *testing.T) {
		const script = `
import numpy as np, torch, protocol, dequant
ins, p, blobs = protocol.load()
out = {}
for c, cs in enumerate(p["cases"]):
    W = torch.from_numpy(dequant.dequant_matrix("pq2_0", blobs["w%d" % c], cs["N"], cs["K"]))
    X = torch.from_numpy(ins["x%d" % c].astype(np.float64)).reshape(cs["M"], cs["K"])
    out["y%d" % c] = torch.matmul(X, W.T).numpy()
protocol.save(**out)
`
		env := torchref.Shared(t)
		cases := []struct{ K, N, M int }{
			{128, 200, 5}, {640, 200, 16}, {640, 200, 17}, {640, 200, 70}, {1280, 96, 33}, {640, 576, 5},
		}
		inputs := map[string]torchref.Tensor{}
		blobs := map[string][]byte{}
		paramCases := []map[string]any{}
		xs := make([][]float32, len(cases))
		for c, k := range cases {
			blobs[fmt.Sprintf("w%d", c)] = pq2_0Blocks(k.K, k.N, uint32(13+c))
			xs[c] = harness.GenerateRandomFloats(int64(8000+c), k.M*k.K, -1, 1)
			inputs[fmt.Sprintf("x%d", c)] = torchref.T(xs[c], k.M, k.K)
			paramCases = append(paramCases, map[string]any{"K": k.K, "N": k.N, "M": k.M})
		}
		ref := env.RunWithBlobs(t, script, map[string]any{"cases": paramCases}, inputs, blobs)

		for c, k := range cases {
			t.Run(fmt.Sprintf("K%d_N%d/M%d", k.K, k.N, k.M), func(t *testing.T) {
				bh := harness.NewRaw(t)
				defer bh.Close()
				d := bh.D
				w := blobs[fmt.Sprintf("w%d", c)]
				act := make([]float32, k.M*k.K+k.M*k.N+64)
				copy(act, xs[c])
				dA := bh.AllocFloats(t, act)
				defer d.Free(dA)
				dW, err := d.Alloc(int64(len(w)))
				require.NoError(t, err)
				defer d.Free(dW)
				require.NoError(t, d.MemcpyH2D(dW, w))
				kb := gprogram.NewProgramBuilder()
				kb.QuantizedGEMM(0, 0, uint64(k.M*k.K), k.M, k.K, k.N, gprogram.QUANT_PQ_2_0)
				prog, err := kb.Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, Weights: dW})
				require.NoError(t, err)
				require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
				require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
				require.NoError(t, d.SynchronizeDevice())
				got := pq2DownloadAct(t, d, dA, int64(k.M*k.K), k.M*k.N)
				// fp16 MMA operands: tolerance relative to the largest output (about 4x RMS).
				assertClose(t, got, ref[fmt.Sprintf("y%d", c)].Data, 5e-3,
					fmt.Sprintf("pq2_0 GEMM K%d N%d M%d", k.K, k.N, k.M))
			})
		}
	})
}

func TestPQ2_0EmbeddingDequantize(t *testing.T) {
	t.Run("PQ2_0EmbeddingAndDequantize", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		const dim, vocab = 640, 9
		w := pq2_0Blocks(dim, vocab, 5)
		rb := (dim + 127) / 128 * 34
		dW := h.AllocAndUploadBytes(t, w)
		dO := h.AllocDevice(t, int64(dim*4))
		dD := h.AllocDevice(t, int64(vocab*dim*4))
		defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dO); _ = h.Driver.Free(dD) }()

		ref := func(row int) []float64 {
			out := make([]float64, dim)
			for j := 0; j < dim; j++ {
				blk := w[row*rb+(j/128)*34:]
				d := float64(half2float(binary.LittleEndian.Uint16(blk[0:2])))
				code := int(blk[2+(j%128)/4]>>(uint(j%4)*2)) & 3
				out[j] = d * float64(code-1)
			}
			return out
		}
		for _, tok := range []int{0, 4, vocab - 1} {
			require.NoError(t, h.MathEng.EmbeddingLookup(h.Ctx, dW, dO, tok, dim, backend.QUANT_PQ_2_0, 1))
			h.Synchronize(t)
			got := h.DownloadFloats(t, dO, dim)
			want := ref(tok)
			for j := range want {
				require.InDelta(t, want[j], float64(got[j]), 1e-6, "token %d elem %d", tok, j)
			}
		}
		require.NoError(t, h.MathEng.Dequantize(h.Ctx, dW, dD, vocab*dim, backend.QUANT_PQ_2_0))
		h.Synchronize(t)
		all := h.DownloadFloats(t, dD, vocab*dim)
		for r := 0; r < vocab; r++ {
			want := ref(r)
			for j := range want {
				require.InDelta(t, want[j], float64(all[r*dim+j]), 1e-6, "dequant row %d elem %d", r, j)
			}
		}
	})

	t.Run("TorchPQ2_0EmbeddingDequantize", func(t *testing.T) {
		const script = `
import numpy as np, torch, torch.nn.functional as F, protocol, dequant
ins, p, blobs = protocol.load()
out = {}
for c, cs in enumerate(p["cases"]):
    W = torch.from_numpy(dequant.dequant_matrix("pq2_0", blobs["w%d" % c], cs["vocab"], cs["dim"]))
    out["w%d" % c] = W.numpy()
    out["e%d" % c] = F.embedding(torch.tensor(cs["tokens"]), W).numpy()
protocol.save(**out)
`
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()
		cases := []struct {
			dim, vocab int
			tokens     []int
		}{
			{128, 4, []int{0, 3}},
			{640, 9, []int{0, 4, 8}},
			{1024, 16, []int{1, 7, 15}},
		}
		blobs := map[string][]byte{}
		paramCases := []map[string]any{}
		for c, k := range cases {
			blobs[fmt.Sprintf("w%d", c)] = pq2_0Blocks(k.dim, k.vocab, uint32(5+c))
			paramCases = append(paramCases, map[string]any{"dim": k.dim, "vocab": k.vocab, "tokens": k.tokens})
		}
		ref := env.RunWithBlobs(t, script, map[string]any{"cases": paramCases}, nil, blobs)

		for c, k := range cases {
			w := blobs[fmt.Sprintf("w%d", c)]
			t.Run(fmt.Sprintf("dim%d_vocab%d", k.dim, k.vocab), func(t *testing.T) {
				dW := h.AllocAndUploadBytes(t, w)
				dO := h.AllocDevice(t, int64(k.dim*4))
				dD := h.AllocDevice(t, int64(k.vocab*k.dim*4))
				defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dO); _ = h.Driver.Free(dD) }()
				emb := ref[fmt.Sprintf("e%d", c)].Data
				for ti, tok := range k.tokens {
					require.NoError(t, h.MathEng.EmbeddingLookup(h.Ctx, dW, dO, tok, k.dim, backend.QUANT_PQ_2_0, 1))
					h.Synchronize(t)
					assertClose(t, h.DownloadFloats(t, dO, k.dim), emb[ti*k.dim:(ti+1)*k.dim], 1e-6,
						fmt.Sprintf("pq2_0 embedding token %d", tok))
				}
				require.NoError(t, h.MathEng.Dequantize(h.Ctx, dW, dD, k.vocab*k.dim, backend.QUANT_PQ_2_0))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dD, k.vocab*k.dim), ref[fmt.Sprintf("w%d", c)].Data, 1e-6, "pq2_0 dequantize")
			})
		}
	})
}

func TestQ4_1QuantizedMatMul(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Q4_1QuantizedMatMul_MatchesOracle", func(t *testing.T) {
		for _, M := range []int{1, 5, 40} {
			const k, n = 640, 200
			w := q4_1Blocks(k, n, 3)
			rb := k / 32 * 20
			x := sinFloats(M*k, 0.017)
			dW := h.AllocAndUploadBytes(t, w)
			dX := h.AllocAndUploadFloats(t, x)
			dO := h.AllocDevice(t, int64(M*n*4))
			require.NoError(t, h.MathEng.QuantizedMatMul(h.Ctx, dX, dW, dO, M, n, k, false, false, backend.QUANT_Q_4_1))
			h.Synchronize(t)
			got := h.DownloadFloats(t, dO, M*n)
			for m := 0; m < M; m++ {
				for r := 0; r < n; r++ {
					want := oracleQ4_1(w[r*rb:(r+1)*rb], x[m*k:(m+1)*k], k)
					require.InDelta(t, want, float64(got[m*n+r]), 2e-3, "M=%d m=%d r=%d", M, m, r)
				}
			}
			_ = h.Driver.Free(dW)
			_ = h.Driver.Free(dX)
			_ = h.Driver.Free(dO)
		}
	})
}

func TestQ4_1GEMM(t *testing.T) {
	t.Run("Q4_1GEMM_MatchesOracle", func(t *testing.T) {
		for _, k := range []int{32, 640, 2048} {
			for _, n := range []int{200, 576} {
				for _, m := range []int{5, 70, 300} {
					name := fmt.Sprintf("K%d/N%d/M%d", k, n, m)
					t.Run(name, func(t *testing.T) {
						bh := harness.NewRaw(t)
						defer bh.Close()
						d := bh.D
						x := harness.GenerateRandomFloats(int64(m*n+k), m*k, -1, 1)
						wBytes := q4_1Blocks(k, n, 13)
						act := make([]float32, m*k+m*n+64)
						copy(act, x)
						dA := bh.AllocFloats(t, act)
						defer d.Free(dA)
						dW, err := d.Alloc(int64(len(wBytes)))
						require.NoError(t, err)
						defer d.Free(dW)
						require.NoError(t, d.MemcpyH2D(dW, wBytes))
						kb := gprogram.NewProgramBuilder()
						kb.QuantizedGEMM(0, 0, uint64(m*k), m, k, n, gprogram.QUANT_Q_4_1)
						prog, err := kb.Build()
						require.NoError(t, err)
						compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, Weights: dW})
						require.NoError(t, err)
						require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
						require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
						require.NoError(t, d.SynchronizeDevice())
						out := make([]float32, m*n)
						require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*4), dA.Offset(int64(m*k)*4, int64(m*n)*4)))
						rb := (k + 31) / 32 * 20
						var ss float64
						wants := make([]float64, m*n)
						for mi := 0; mi < m; mi++ {
							for col := 0; col < n; col++ {
								w := oracleQ4_1(wBytes[col*rb:(col+1)*rb], x[mi*k:(mi+1)*k], k)
								wants[mi*n+col] = w
								ss += w * w
							}
						}
						rms := math.Sqrt(ss / float64(m*n))
						bad := 0
						for idx, want := range wants {
							got := float64(out[idx])
							if math.IsNaN(got) || math.Abs(got-want)/rms > 5e-3 {
								bad++
							}
						}
						require.Zero(t, bad, "%s: %d of %d outputs differ from the float64 oracle", name, bad, len(wants))
					})
				}
			}
		}
	})
}

func TestQ4_1Dequantize(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Q4_1Dequantize", func(t *testing.T) {
		const dim, rows = 640, 9
		w := q4_1Blocks(dim, rows, 5)
		rb := dim / 32 * 20
		dW := h.AllocAndUploadBytes(t, w)
		dD := h.AllocDevice(t, int64(rows*dim*4))
		defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dD) }()
		require.NoError(t, h.MathEng.Dequantize(h.Ctx, dW, dD, rows*dim, backend.QUANT_Q_4_1))
		h.Synchronize(t)
		all := h.DownloadFloats(t, dD, rows*dim)
		for r := 0; r < rows; r++ {
			for j := 0; j < dim; j++ {
				require.InDelta(t, q4_1Weight(w[r*rb:(r+1)*rb], j), float64(all[r*dim+j]), 1e-6, "row %d elem %d", r, j)
			}
		}
	})
}

func TestQuantizedMatMul(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("QuantizedMatMul_Q8_0", func(t *testing.T) {
		M := 4
		N := 64
		K := 32

		aFloats := harness.GenerateRandomFloats(501, M*K, -0.5, 0.5)
		rawB := harness.GenerateRandomFloats(502, N*K, -50.0, 50.0)

		packedB, dequantB := packQ8_0(rawB)

		dA := h.AllocAndUploadFloats(t, aFloats)
		dB := h.AllocDevice(t, int64(len(packedB)))
		dC := h.AllocDevice(t, int64(M*N*4))
		defer func() {
			_ = h.Driver.Free(dA)
			_ = h.Driver.Free(dB)
			_ = h.Driver.Free(dC)
		}()

		err := h.Driver.MemcpyH2D(dB, packedB)
		require.NoError(t, err)

		pyScript := fmt.Sprintf(`
A = a_val.view(%d, %d)
W = b_val.view(%d, %d)
C = torch.matmul(A, W.t())
result = C.view(-1).numpy()
`, M, K, N, K)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"a_val": aFloats, "b_val": dequantB[:N*K]})

		for i := 0; i < numIters; i++ {
			err = h.MathEng.QuantizedMatMul(h.Ctx, dA, dB, dC, M, N, K, false, false, backend.QUANT_Q_8_0)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dC, M*N)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < M*N; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-3, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("QuantizedMatMulDenseBatchedNoDivideByZero", func(t *testing.T) {
		const inDim, outDim = 256, 64
		for _, m := range []int{1, 2, 8, 16, 20} {
			w := harness.GenerateRandomFloats(int64(m)+11, inDim*outDim, -0.2, 0.2)
			in := harness.GenerateRandomFloats(int64(m)+12, m*inDim, -1.0, 1.0)

			dW := h.AllocAndUploadFloats(t, w)
			dIn := h.AllocAndUploadFloats(t, in)
			dOut := h.AllocDevice(t, int64(m*outDim)*4)

			require.NotPanics(t, func() {
				require.NoError(t, h.MathEng.QuantizedMatMul(h.Ctx, dIn, dW, dOut,
					m, outDim, inDim, false, false, backend.QUANT_FP_32))
			}, "dense batched matmul at M=%d", m)
			h.Synchronize(t)

			got := h.DownloadFloats(t, dOut, m*outDim)
			for r := 0; r < m; r++ {
				for c := 0; c < outDim; c++ {
					var want float64
					for k := 0; k < inDim; k++ {
						want += float64(in[r*inDim+k]) * float64(w[c*inDim+k])
					}
					assert.InDelta(t, want, float64(got[r*outDim+c]), 1e-2,
						"M=%d row %d col %d", m, r, c)
				}
			}
			_ = h.Driver.Free(dW)
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}
	})

	t.Run("TorchQuantizedMatMul", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		// eager formats: the compiled-GEMM set plus FP8 (int8 / 127).
		formats := append([]torchGemmFormat{}, torchGemmFormats...)
		formats = append(formats, torchGemmFormat{"fp8", 0, backend.QUANT_FP_8, 0, 1, 1})

		type opt struct {
			name           string
			m              int
			transA, transB bool
		}
		// Untransposed A/B hits the fused GEMV kernels for whole-block K; any transpose forces the dequantise + MatMul branch.
		opts := []opt{
			{"M1", 1, false, false}, {"M3", 3, false, false},
			{"M16", 16, false, false}, {"M17", 17, false, false},
			{"M1_transB", 1, false, true}, {"M5_transB", 5, false, true},
			{"M17_transB", 17, false, true},
		}
		maxM := 17

		for _, f := range formats {
			k, n := 64, 40
			switch {
			case f.blkElems == 256:
				k = 512
			case f.blkBytes == 0 && f.name != "fp8":
				k = 100 // dense formats have no K alignment requirement
			}
			o := append([]opt{}, opts...)
			if f.name == "fp32" || f.name == "q8_0" {
				o = append(o, opt{"M5_transA", 5, true, false}, opt{"M5_transAB", 5, true, true})
			}
			t.Run(fmt.Sprintf("%s/K%d_N%d", f.name, k, n), func(t *testing.T) {
				var w []byte
				if f.name == "fp8" {
					w = make([]byte, n*k)
					for i, v := range harness.GenerateRandomFloats(7301, n*k, -127, 127) {
						w[i] = byte(int8(math.Round(float64(v))))
					}
				} else {
					w = torchGemmWeightBytes(f, n, k, 7300)
				}
				x := harness.GenerateRandomFloats(7302, maxM*k, -1, 1)
				ref := env.RunWithBlobs(t, torchGemmRefScript,
					map[string]any{"fmt": f.name, "inDim": k, "outDim": n, "M": maxM},
					map[string]torchref.Tensor{"x": torchref.T(x, maxM, k)},
					map[string][]byte{"w": w})
				want := ref["y"].Data
				require.Len(t, want, maxM*n)

				for _, c := range o {
					t.Run(c.name, func(t *testing.T) {
						a := make([]float32, c.m*k)
						copy(a, x[:c.m*k])
						if c.transA { // A is stored [K, M]
							for mi := 0; mi < c.m; mi++ {
								for ki := 0; ki < k; ki++ {
									a[ki*c.m+mi] = x[mi*k+ki]
								}
							}
						}
						dA := h.AllocAndUploadFloats(t, a)
						dB := h.AllocAndUploadBytes(t, w)
						dC := h.AllocDevice(t, int64(c.m*n*4))
						defer func() {
							_ = h.Driver.Free(dA)
							_ = h.Driver.Free(dB)
							_ = h.Driver.Free(dC)
						}()
						require.NoError(t, h.MathEng.QuantizedMatMul(h.Ctx, dA, dB, dC,
							c.m, n, k, c.transA, c.transB, f.eager))
						h.Synchronize(t)

						got := h.DownloadFloats(t, dC, c.m*n)
						require.True(t, allFinite(got), "non-finite output")
						assertClose(t, got, want[:c.m*n], 1e-4,
							fmt.Sprintf("QuantizedMatMul %s %s", f.name, c.name))
					})
				}
			})
		}
	})
}

func TestDequantize(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("Dequantize_Q8_0", func(t *testing.T) {
		dim := 1024
		rawFloats := harness.GenerateRandomFloats(101, dim, -100.0, 100.0)
		packedBytes, expectedRef := packQ8_0(rawFloats)

		dIn := h.AllocDevice(t, int64(len(packedBytes)))
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		err := h.Driver.MemcpyH2D(dIn, packedBytes)
		require.NoError(t, err)

		pyScript := `result = ref_val.numpy()`
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"ref_val": expectedRef})

		for i := 0; i < numIters; i++ {
			err = h.MathEng.Dequantize(h.Ctx, dIn, dOut, dim, backend.QUANT_Q_8_0)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("Dequantize_Q4_0", func(t *testing.T) {
		dim := 1024
		rawFloats := harness.GenerateRandomFloats(201, dim, 0.0, 15.0)
		packedBytes, expectedRef := packQ4_0(rawFloats)

		dIn := h.AllocDevice(t, int64(len(packedBytes)))
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		err := h.Driver.MemcpyH2D(dIn, packedBytes)
		require.NoError(t, err)

		pyScript := `result = ref_val.numpy()`
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"ref_val": expectedRef})

		for i := 0; i < numIters; i++ {
			err = h.MathEng.Dequantize(h.Ctx, dIn, dOut, dim, backend.QUANT_Q_4_0)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("Dequantize_BF16", func(t *testing.T) {
		dim := 1024
		rawFloats := harness.GenerateRandomFloats(301, dim, -10.0, 10.0)
		packedBytes, expectedRef := packBF16(rawFloats)

		dIn := h.AllocDevice(t, int64(len(packedBytes)))
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		err := h.Driver.MemcpyH2D(dIn, packedBytes)
		require.NoError(t, err)

		pyScript := `result = ref_val.numpy()`
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"ref_val": expectedRef})

		for i := 0; i < numIters; i++ {
			err = h.MathEng.Dequantize(h.Ctx, dIn, dOut, dim, backend.QUANT_BF_16)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("Dequantize_FP8", func(t *testing.T) {
		dim := 1024
		rawFloats := harness.GenerateRandomFloats(401, dim, -100.0, 100.0)
		packedBytes := make([]byte, dim)
		expectedRef := make([]float32, dim)
		for i, f := range rawFloats {
			v := int8(f)
			packedBytes[i] = byte(v)
			expectedRef[i] = float32(v) / 127.0
		}

		dIn := h.AllocDevice(t, int64(dim))
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		err := h.Driver.MemcpyH2D(dIn, packedBytes)
		require.NoError(t, err)

		pyScript := `result = ref_val.numpy()`
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"ref_val": expectedRef})

		for i := 0; i < numIters; i++ {
			err = h.MathEng.Dequantize(h.Ctx, dIn, dOut, dim, backend.QUANT_FP_8)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchDequantize", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		formats := []struct {
			dqFormat
			sizes  []int
			relTol float64
		}{
			// Q4_0 / Q8_0: d is an exactly-representable fp16 and the multiplier a small integer, so the fp32 product is exact.
			{dqFormat{"q4_0", backend.QUANT_Q_4_0, 18, 32}, []int{32, 7, 1000, 4096, 66560}, 1e-6},
			{dqFormat{"q8_0", backend.QUANT_Q_8_0, 34, 32}, []int{32, 7, 1000, 4096, 66560}, 1e-6},
			{dqFormat{"q4_K", backend.QUANT_Q_4_K, 144, 256}, []int{256, 1000, 4096, 8448}, 1e-5},
			{dqFormat{"q5_K", backend.QUANT_Q_5_K, 176, 256}, []int{256, 1000, 4096, 8448}, 1e-5},
			{dqFormat{"q6_K", backend.QUANT_Q_6_K, 210, 256}, []int{256, 1000, 4096, 8448}, 1e-5},
			{dqFormat{"pq2_0", backend.QUANT_PQ_2_0, 34, 128}, []int{128, 1000, 4096}, 1e-6},
			// Unblocked encodings: pure conversions, bit exact up to FP8 divide.
			{dqFormat{"fp16", backend.QUANT_FP_16, 2, 1}, []int{1, 1000, 4097, 70000}, 0},
			{dqFormat{"bf16", backend.QUANT_BF_16, 2, 1}, []int{1, 1000, 4097, 70000}, 0},
			{dqFormat{"fp8", backend.QUANT_FP_8, 1, 1}, []int{1, 1000, 4097, 70000}, 1e-6},
			{dqFormat{"fp32", backend.QUANT_FP_32, 4, 1}, []int{1, 1000, 4097}, 0},
		}
		for _, f := range formats {
			for _, n := range f.sizes {
				t.Run(fmt.Sprintf("%s/n%d", f.name, n), func(t *testing.T) {
					dqRun(t, h, env, f.dqFormat, n, func(in, out backend.DevicePtr) error {
						return h.MathEng.Dequantize(h.Ctx, in, out, n, f.qt)
					}, f.relTol)
				})
			}
		}

		t.Run("turbo_not_decoded", func(t *testing.T) {
			// TURBO_3/4 have no decode branch (raw fp32 copy) and no reference; only pin that the call does not fail.
			dIn := h.AllocAndUploadFloats(t, make([]float32, 64))
			dOut := h.AllocDevice(t, 64*4)
			defer func() {
				_ = h.Driver.Free(dIn)
				_ = h.Driver.Free(dOut)
			}()
			assert.NoError(t, h.MathEng.Dequantize(h.Ctx, dIn, dOut, 64, backend.QUANT_TURBO_4_BIT))
			h.Synchronize(t)
		})
	})
}

func TestEmbeddingLookupHostIndexKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("FloatTablesMatchHost", func(t *testing.T) {
		const vocab, embDim = 40, 300
		for _, c := range []struct {
			name    string
			qt      backend.QuantType
			tokenID int
			scale   float32
		}{
			{"FP32", backend.QUANT_FP_32, 7, 1.5},
			{"FP16", backend.QUANT_FP_16, 39, 0.25},
			{"BF16", backend.QUANT_BF_16, 0, 2},
		} {
			t.Run(c.name, func(t *testing.T) {
				table, decoded := q8SourceBytes(c.qt, harness.GenerateRandomFloats(8200, vocab*embDim, -2, 2))
				dT := h.AllocAndUploadBytes(t, table)
				dO := h.AllocDevice(t, int64(embDim*4))
				defer func() {
					_ = h.Driver.Free(dT)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.EmbeddingLookup(h.Ctx, dT, dO, c.tokenID, embDim, c.qt, c.scale))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dO, embDim)
				for i := range got {
					assert.InDelta(t, decoded[c.tokenID*embDim+i]*c.scale, got[i], 1e-6, "index %d", i)
				}
			})
		}
	})

	t.Run("EmbeddingLookup_FP32", func(t *testing.T) {
		vocabSize := 32
		embDim := 64
		tokenID := 7
		scale := float32(1.5)

		table := harness.GenerateRandomFloats(601, vocabSize*embDim, -2.0, 2.0)

		dTable := h.AllocAndUploadFloats(t, table)
		dOut := h.AllocDevice(t, int64(embDim*4))
		defer func() {
			_ = h.Driver.Free(dTable)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
T = table_val.view(%d, %d)
emb = T[%d] * %f
result = emb.numpy()
`, vocabSize, embDim, tokenID, scale)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"table_val": table})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.EmbeddingLookup(h.Ctx, dTable, dOut, tokenID, embDim, backend.QUANT_FP_32, scale)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, embDim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < embDim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("EmbeddingLookup_Gemma4_Scale_SqrtDim", func(t *testing.T) {
		vocabSize := 16
		embDim := 2560
		tokenID := 5
		scale := float32(math.Sqrt(float64(embDim)))

		table := harness.GenerateRandomFloats(701, vocabSize*embDim, -0.05, 0.05)

		dTable := h.AllocAndUploadFloats(t, table)
		dOut := h.AllocDevice(t, int64(embDim*4))
		defer func() {
			_ = h.Driver.Free(dTable)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
T = table_val.view(%d, %d)
emb = T[%d] * %f
result = emb.numpy()
`, vocabSize, embDim, tokenID, scale)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"table_val": table})

		err := h.MathEng.EmbeddingLookup(h.Ctx, dTable, dOut, tokenID, embDim, backend.QUANT_FP_32, scale)
		require.NoError(t, err)
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, embDim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)

		var l2Norm float64
		for _, v := range actualOut {
			l2Norm += float64(v) * float64(v)
		}
		l2Norm = math.Sqrt(l2Norm)
		assert.Greater(t, l2Norm, 10.0, "scaled embedding norm must be well above unit magnitude")
	})

	t.Run("TorchEmbeddingLookup", func(t *testing.T) {
		tokens := []int32{0, 1, 17, 39}
		cases := embedCases(tokens)
		ref := embedReference(t, cases)
		h := harness.New(t)
		defer h.Close()

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				want := ref[c.name]
				require.Equal(t, []int{len(tokens), c.dim}, want.Shape)
				dT := h.AllocAndUploadBytes(t, c.table)
				dO := h.AllocDevice(t, int64(c.dim*4))
				defer func() {
					_ = h.Driver.Free(dT)
					_ = h.Driver.Free(dO)
				}()
				for i, tok := range tokens {
					require.NoError(t, h.MathEng.EmbeddingLookup(h.Ctx, dT, dO, int(tok), c.dim, c.qt, c.scale))
					h.Synchronize(t)
					assertClose(t, h.DownloadFloats(t, dO, c.dim), want.Data[i*c.dim:(i+1)*c.dim], c.tol,
						fmt.Sprintf("%s EmbeddingLookup token %d", c.name, tok))
				}
			})
		}
	})

	t.Run("Q4_1TableMatchesHost", func(t *testing.T) {
		const vocab, embDim, scale = 6, 320, 2.5
		table := q4_1Blocks(embDim, vocab, 8300)
		ids := []int32{5, 0, 3}
		dT, dIDs, dO := h.AllocAndUploadBytes(t, table), h.AllocAndUploadBytes(t, int32SliceToBytes(ids)), h.AllocDevice(t, int64(len(ids)*embDim*4))
		defer func() {
			for _, p := range []backend.DevicePtr{dT, dIDs, dO} {
				_ = h.Driver.Free(p)
			}
		}()
		check := func(t *testing.T, got []float32, id int32) {
			row := table[int(id)*embDim/32*20:]
			for i := range got {
				assert.InDelta(t, q4_1Weight(row, i)*scale, got[i], 1e-5, "row %d, value %d", id, i)
			}
		}
		t.Run("one row", func(t *testing.T) {
			require.NoError(t, h.MathEng.EmbeddingLookup(h.Ctx, dT, dO, 5, embDim, backend.QUANT_Q_4_1, scale))
			h.Synchronize(t)
			check(t, h.DownloadFloats(t, dO, embDim), 5)
		})
		t.Run("a batch of rows", func(t *testing.T) {
			require.NoError(t, h.MathEng.BatchEmbeddingLookup(h.Ctx, dT, dO, dIDs, len(ids), embDim, backend.QUANT_Q_4_1, scale))
			h.Synchronize(t)
			got := h.DownloadFloats(t, dO, len(ids)*embDim)
			for i, id := range ids {
				check(t, got[i*embDim:(i+1)*embDim], id)
			}
		})
	})
}

func TestFP16GEMVBatched(t *testing.T) {
	t.Run("TorchFP16GEMVBatched", func(t *testing.T) {
		runDenseGEMVBatched(t, string(backend.KERNEL_GEMV_BATCHED_F16), "fp16")
	})
}

func TestBF16GEMVBatched(t *testing.T) {
	t.Run("TorchBF16GEMVBatched", func(t *testing.T) {
		runDenseGEMVBatched(t, string(backend.KERNEL_GEMV_BATCHED_BF16), "bf16")
	})
}

func TestDequantizeKQuants(t *testing.T) {
	t.Run("TorchDequantizeKQuants", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		formats := []struct {
			dqFormat
			api string
		}{
			{dqFormat{"q4_K", backend.QUANT_Q_4_K, 144, 256}, "q4_k"},
			{dqFormat{"q5_K", backend.QUANT_Q_5_K, 176, 256}, "q5_k"},
			{dqFormat{"q6_K", backend.QUANT_Q_6_K, 210, 256}, "q6_k"},
		}
		for _, f := range formats {
			for _, n := range []int{256, 1000, 4096, 8448} {
				t.Run(fmt.Sprintf("%s/n%d", f.api, n), func(t *testing.T) {
					dqRun(t, h, env, f.dqFormat, n, func(in, out backend.DevicePtr) error {
						return h.MathEng.Dequantize(h.Ctx, in, out, n, f.qt)
					}, 1e-5)
				})
			}
		}
	})
}

func TestAddAndScale(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("TorchAddAndScale", func(t *testing.T) {
		// Gemma-style embedding scales (sqrt(hidden)) next to small and negative factors.
		scales := []float32{0.5, 1, -2.5, 0, 0.0625, 22.627417, 50.596443, 0.7071}
		require.Len(t, scales, len(eltSizes))
		a := eltConcat(30000, eltSizes, -3, 3)
		b := eltConcat(30100, eltSizes, -3, 3)
		want := harness.RunPyTorchReference(t, pyEltAddAndScale, map[string]any{
			"a": a, "b": b, "sizes": eltInt32(eltSizes), "params": scales,
		})
		require.Len(t, want, eltSum(eltSizes))

		off := 0
		for i, n := range eltSizes {
			start, s := off, scales[i]
			off += n
			t.Run(fmt.Sprintf("n=%d/scale=%g", n, s), func(t *testing.T) {
				dA, dB, dOut := eltUpload(t, h, eltSegment(a, start, n)), eltUpload(t, h, eltSegment(b, start, n)), eltAlloc(t, h, n)
				require.NoError(t, h.MathEng.AddAndScale(h.Ctx, dA, dB, dOut, s, n))
				h.Synchronize(t)
				// A fused multiply-add contraction of (a+b)*s differs from torch by <= 1 ulp.
				eltAssertClose(t, h.DownloadFloats(t, dOut, n), eltSegment(want, start, n), 2e-6, 1e-6)
			})
		}
	})

	t.Run("MatchesPyTorch", func(t *testing.T) {
		dim := 1024
		scale := float32(0.5)
		a := harness.GenerateRandomFloats(9301, dim, -3.0, 3.0)
		b := harness.GenerateRandomFloats(9302, dim, -3.0, 3.0)

		dA := h.AllocAndUploadFloats(t, a)
		dB := h.AllocAndUploadFloats(t, b)
		dOut := h.AllocDevice(t, int64(dim*4))
		defer func() {
			_ = h.Driver.Free(dA)
			_ = h.Driver.Free(dB)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = a_val.clone()
y = b_val.clone()
for _ in range(%d):
    x = (x + y) * %f
result = x.numpy()
`, numIters, scale)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"a_val": a, "b_val": b})

		curA := dA
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.AddAndScale(h.Ctx, curA, dB, curOut, scale, dim)
			require.NoError(t, err)
			curA, curOut = curOut, curA
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curA, dim)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < dim; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})
}

func TestBatchEmbeddingLookup(t *testing.T) {
	t.Run("TorchBatchEmbeddingLookup", func(t *testing.T) {
		// Repeats, first and last row, out-of-order ids; 33 rows crosses a 32-row boundary, 1 is the single-row launch.
		long := make([]int32, 33)
		for i := range long {
			long[i] = int32((i * 7) % 40)
		}
		long[0], long[32] = 39, 0
		tokenSets := []struct {
			name   string
			tokens []int32
		}{
			{"seq1", []int32{23}},
			{"seq5_repeats", []int32{3, 3, 39, 0, 3}},
			{"seq33", long},
		}

		h := harness.New(t)
		defer h.Close()

		for _, ts := range tokenSets {
			cases := embedCases(ts.tokens)
			ref := embedReference(t, cases)
			for _, c := range cases {
				t.Run(ts.name+"/"+c.name, func(t *testing.T) {
					want := ref[c.name]
					n := len(ts.tokens)
					require.Equal(t, []int{n, c.dim}, want.Shape)
					dT := h.AllocAndUploadBytes(t, c.table)
					dIDs := h.AllocAndUploadBytes(t, int32Bytes(ts.tokens))
					dO := h.AllocDevice(t, int64(n*c.dim*4))
					defer func() {
						_ = h.Driver.Free(dT)
						_ = h.Driver.Free(dIDs)
						_ = h.Driver.Free(dO)
					}()
					require.NoError(t, h.MathEng.BatchEmbeddingLookup(h.Ctx, dT, dO, dIDs, n, c.dim, c.qt, c.scale))
					h.Synchronize(t)
					assertClose(t, h.DownloadFloats(t, dO, n*c.dim), want.Data, c.tol,
						fmt.Sprintf("%s/%s BatchEmbeddingLookup", ts.name, c.name))
				})
			}
		}

		// scale == 0 means no scaling (same as 1) and a negative token id is clamped to row 0.
		for _, name := range []string{"fp32", "q8_0"} {
			qt := map[string]backend.QuantType{"fp32": backend.QUANT_FP_32, "q8_0": backend.QUANT_Q_8_0}[name]
			tokens := []int32{-1, 5, 0}
			// Reference: row 0 stands in for the clamped negative id.
			refTokens := []int32{0, 5, 0}
			cs := embedCases(refTokens)
			var c embedCase
			for _, x := range cs {
				if x.fmt == name && x.dim == 64 {
					c = x
				}
			}
			require.Equal(t, 64, c.dim)
			ref := embedReference(t, []embedCase{c})[c.name]
			n := len(tokens)
			t.Run(name+"/negative_id_and_zero_scale", func(t *testing.T) {
				dT := h.AllocAndUploadBytes(t, c.table)
				dIDs := h.AllocAndUploadBytes(t, int32Bytes(tokens))
				dO := h.AllocDevice(t, int64(n*c.dim*4))
				defer func() {
					_ = h.Driver.Free(dT)
					_ = h.Driver.Free(dIDs)
					_ = h.Driver.Free(dO)
				}()
				// c.scale is 1 for dim 64, so scale 0 must match the scale-1 torch result.
				require.Equal(t, float32(1), c.scale)
				require.NoError(t, h.MathEng.BatchEmbeddingLookup(h.Ctx, dT, dO, dIDs, n, c.dim, qt, 0))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, n*c.dim), ref.Data, c.tol, name+" contract")
			})
		}
	})
}

func TestTransposePLE(t *testing.T) {
	t.Run("TorchTransposePLE", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name                      string
			seqLen, numLayers, pleDim int
		}{
			{"single_token", 1, 42, 256},
			{"single_layer", 9, 1, 64},
			{"gemma_e4b_like", 5, 42, 256},
			{"just_above_16", 17, 3, 33},
			{"just_below_16", 15, 5, 31},
			{"prime_dims", 7, 11, 13},
		}

		inputs := map[string]torchref.Tensor{}
		ins := map[string][]float32{}
		params := make([]map[string]any, 0, len(cases))
		for ci, c := range cases {
			v := harness.GenerateRandomFloats(int64(13000+ci), c.seqLen*c.numLayers*c.pleDim, -3, 3)
			ins[c.name] = v
			inputs[c.name] = torchref.T(v, c.seqLen, c.numLayers, c.pleDim)
			params = append(params, map[string]any{"name": c.name})
		}

		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
res = {}
for c in p["cases"]:
    x = torch.from_numpy(ins[c["name"]].copy())
    res[c["name"]] = x.permute(1, 0, 2).contiguous()
protocol.save(**res)
`, map[string]any{"cases": params}, inputs)

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				want := ref[c.name]
				require.Equal(t, []int{c.numLayers, c.seqLen, c.pleDim}, want.Shape)
				dIn := h.AllocAndUploadFloats(t, ins[c.name])
				dOut := h.AllocDevice(t, int64(len(want.Data)*4))
				defer func() {
					_ = h.Driver.Free(dIn)
					_ = h.Driver.Free(dOut)
				}()

				require.NoError(t, h.MathEng.TransposePLE(h.Ctx, dIn, dOut, c.seqLen, c.numLayers, c.pleDim))
				h.Synchronize(t)
				assertExactF32(t, h.DownloadFloats(t, dOut, len(want.Data)), want.Data, "TransposePLE "+c.name)
			})
		}
	})
}

func TestQuantizeQ8_0Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name      string
		srcType   backend.QuantType
		numBlocks int
	}{
		{"FP32", backend.QUANT_FP_32, 300},
		{"FP16", backend.QUANT_FP_16, 300},
		{"BF16", backend.QUANT_BF_16, 300},
		{"SingleBlock", backend.QUANT_FP_32, 1},
	}
	for i, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := tc.numBlocks * 32
			vals := harness.GenerateRandomFloats(int64(8100+i), n, -3, 3)
			for j := 32; j < 64 && j < n; j++ {
				vals[j] = 0
			}
			src, decoded := q8SourceBytes(tc.srcType, vals)
			dIn := h.AllocAndUploadBytes(t, src)
			dOut := h.AllocDevice(t, int64(tc.numBlocks*34))
			defer func() {
				_ = h.Driver.Free(dIn)
				_ = h.Driver.Free(dOut)
			}()

			fn, err := h.Driver.GetFunction(h.MathEng.Module(), "quantize_q8_0_kernel")
			require.NoError(t, err)
			require.NoError(t, h.Driver.LaunchKernel(fn, (tc.numBlocks+255)/256, 1, 1, 256, 1, 1, 0, h.Ctx.Stream,
				dIn, dOut, int32(tc.numBlocks), int32(tc.srcType)))
			h.Synchronize(t)

			got := make([]byte, tc.numBlocks*34)
			require.NoError(t, h.Driver.MemcpyD2H(got, dOut))
			want := ggufQuantizeQ8_0(decoded)
			for b := 0; b < tc.numBlocks; b++ {
				assert.Equal(t, want[b*34:(b+1)*34], got[b*34:(b+1)*34], "block %d", b)
			}
		})
	}
}

func testPinnedSplitGEMVShape(t *testing.T, inDim, outDim, pinnedRows int) {
	bh := harness.NewRaw(t)
	defer bh.Close()
	d := bh.D

	x := sinFloats(inDim, 0.013)
	w := pq2_0Blocks(inDim, outDim, 29)
	rb := (inDim + 127) / 128 * 34

	hotBlob := append([]byte(nil), w[:pinnedRows*rb]...)

	outOff := uint64(inDim)
	act := make([]float32, int(outOff)+outDim+64)
	copy(act, x)
	dA := bh.AllocFloats(t, act)
	defer d.Free(dA)
	dW, err := d.Alloc(int64(len(w)))
	require.NoError(t, err)
	defer d.Free(dW)
	require.NoError(t, d.MemcpyH2D(dW, w))
	dHot, err := d.Alloc(int64(len(hotBlob)))
	require.NoError(t, err)
	defer d.Free(dHot)
	require.NoError(t, d.MemcpyH2D(dHot, hotBlob))

	pb := gprogram.NewProgramBuilder()
	pb.QuantizedGEMVPinnedSplit(0, 0, outOff, 0, inDim, outDim, pinnedRows, gprogram.QUANT_PQ_2_0)
	prog, err := pb.Build()
	require.NoError(t, err)
	compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, gcompile.PlannedBuffers{ActPool: dA, Weights: dW, PinnedRows: dHot})
	require.NoError(t, err)
	require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
	require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, d.SynchronizeDevice())

	out := make([]float32, outDim)
	require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), outDim*4), dA.Offset(int64(outOff)*4, int64(outDim)*4)))

	bad := 0
	for r := 0; r < outDim; r++ {
		want := oraclePQ2_0(w[r*rb:(r+1)*rb], x, inDim)
		got := float64(out[r])
		tol := 1e-4*3 + 1e-5
		if abs64(got-want) > tol {
			if bad < 5 {
				assert.Failf(t, "failed", "row %d (hot=%v): got %v want %v", r, r < pinnedRows, got, want)
			}
			bad++
		}
	}
	if bad > 0 {
		require.Failf(t, "failed", "%d of %d rows wrong (inDim=%d outDim=%d pinnedRows=%d)", bad, outDim, inDim, outDim, pinnedRows)
	}
}

// mslPQ2Frag mirrors mg_gemv_pq2_0::frag for one block and lane slice il.
func mslPQ2Frag(blk []byte, il int) (d float32, q uint32) {
	d = half2float(binary.LittleEndian.Uint16(blk[0:2]))
	q = uint32(binary.LittleEndian.Uint16(blk[2+2*il : 4+2*il]))
	return
}

// mslPQ2Stage mirrors mg_gemv_pq2_0::stage.
func mslPQ2Stage(xb []float32, il int) (yl [8]float32, sumy float32) {
	for i := 0; i < 8; i++ {
		yl[i] = xb[8*il+i]
	}
	sumy = (yl[0] + yl[1]) + (yl[2] + yl[3]) + ((yl[4] + yl[5]) + (yl[6] + yl[7]))
	return
}

// mslPQ2Apply mirrors mg_gemv_pq2_0::apply.
func mslPQ2Apply(d float32, q uint32, yl [8]float32, sumy float32) float32 {
	var a0, a1 float32
	for j := 0; j < 8; j += 2 {
		a0 += float32((q>>(2*uint(j)))&3) * yl[j]
		a1 += float32((q>>(2*uint(j)+2))&3) * yl[j+1]
	}
	return d * (a0 + a1 - sumy)
}

func mslGemvPQ2(x []float32, w []byte, out []float32, batchM, mrows, inDim, outDim, firstRow, nr int) {
	const elems, bytes, lanes = 128, 34, 16
	nb := (inDim + elems - 1) / elems
	rowStride := nb * bytes
	step := 32 / lanes
	wr := make([][]byte, nr)
	acc := make([][]float32, nr)
	for r := 0; r < nr; r++ {
		row := firstRow + r
		if row > outDim-1 {
			row = outDim - 1
		}
		wr[r] = w[row*rowStride:]
		acc[r] = make([]float32, mrows)
	}
	lane32 := make([][][]float32, nr) // per-lane partials: [r][m][lane]
	for r := range lane32 {
		lane32[r] = make([][]float32, mrows)
		for m := range lane32[r] {
			lane32[r][m] = make([]float32, 32)
		}
	}
	for lane := 0; lane < 32; lane++ {
		ix, il := lane/lanes, lane%lanes
		for r := 0; r < nr; r++ {
			for m := 0; m < mrows; m++ {
				acc[r][m] = 0
			}
		}
		for ib := ix; ib < nb; ib += step {
			for m := 0; m < mrows; m++ {
				mc := m
				if mc > batchM-1 {
					mc = batchM - 1
				}
				yl, sumy := mslPQ2Stage(x[mc*inDim+ib*elems:], il)
				for r := 0; r < nr; r++ {
					d, q := mslPQ2Frag(wr[r][ib*bytes:], il)
					acc[r][m] += mslPQ2Apply(d, q, yl, sumy)
				}
			}
		}
		for r := 0; r < nr; r++ {
			for m := 0; m < mrows; m++ {
				lane32[r][m][lane] = acc[r][m]
			}
		}
	}
	for r := 0; r < nr; r++ {
		row := firstRow + r
		for m := 0; m < mrows; m++ {
			var tot float32 // simd_sum
			for _, v := range lane32[r][m] {
				tot += v
			}
			if row < outDim && m < batchM {
				out[m*outDim+row] = tot
			}
		}
	}
}

func pq2_0Blocks(inDim, outDim int, seed uint32) []byte {
	nb := (inDim + 127) / 128
	out := make([]byte, outDim*nb*34)
	st := seed | 1
	next := func() uint32 { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st }
	for i := 0; i < outDim*nb; i++ {
		b := out[i*34:]
		d := 0.002 + float32(next()%1000)/1000.0*0.03
		binary.LittleEndian.PutUint16(b[0:2], halfBits(d))
		for j := 0; j < 32; j++ {
			b[2+j] = byte(next())
		}
	}
	return out
}

func oraclePQ2_0(row []byte, x []float32, inDim int) float64 {
	var acc float64
	for b := 0; b*128 < inDim; b++ {
		blk := row[b*34 : b*34+34]
		d := float64(half2float(binary.LittleEndian.Uint16(blk[0:2])))
		for j := 0; j < 128 && b*128+j < inDim; j++ {
			code := int(blk[2+j/4]>>(uint(j%4)*2)) & 3
			acc += d * float64(code-1) * float64(x[b*128+j])
		}
	}
	return acc
}

func cpuQ4_0Gemv(w []byte, x []float32, inDim, outDim int) []float32 {
	nb := (inDim + 31) / 32
	out := make([]float32, outDim)
	for row := 0; row < outDim; row++ {
		var acc float64
		base := row * nb * 18
		for blk := 0; blk < nb; blk++ {
			b := w[base+blk*18:]
			d := float64(half2float(binary.LittleEndian.Uint16(b[0:2])))
			for j := 0; j < 16; j++ {
				lo := int(b[2+j] & 0x0F)
				hi := int(b[2+j] >> 4)
				k0, k1 := blk*32+j, blk*32+16+j
				if k0 < inDim {
					acc += float64(lo-8) * d * float64(x[k0])
				}
				if k1 < inDim {
					acc += float64(hi-8) * d * float64(x[k1])
				}
			}
		}
		out[row] = float32(acc)
	}
	return out
}

func cpuQ8_0Gemv(w []byte, x []float32, inDim, outDim int) []float32 {
	nb := (inDim + 31) / 32
	out := make([]float32, outDim)
	for row := 0; row < outDim; row++ {
		var acc float64
		base := row * nb * 34
		for blk := 0; blk < nb; blk++ {
			b := w[base+blk*34:]
			d := float64(half2float(binary.LittleEndian.Uint16(b[0:2])))
			for j := 0; j < 32; j++ {
				k := blk*32 + j
				if k < inDim {
					acc += float64(int8(b[2+j])) * d * float64(x[k])
				}
			}
		}
		out[row] = float32(acc)
	}
	return out
}

func oracleQ4_1(row []byte, x []float32, inDim int) float64 {
	var acc float64
	for k := 0; k < inDim; k++ {
		acc += q4_1Weight(row, k) * float64(x[k])
	}
	return acc
}

func cpuQ4KGemv(w []byte, x []float32, inDim, outDim int) []float32 {
	numSB := (inDim + 255) / 256
	rowBytes := numSB * 144
	out := make([]float32, outDim)
	scaleMin := func(j int, sc []byte) (byte, byte) {
		if j < 4 {
			return sc[j] & 63, sc[j+4] & 63
		}
		return (sc[j+4] & 0x0F) | ((sc[j-4] >> 6) << 4), (sc[j+4] >> 4) | ((sc[j] >> 6) << 4)
	}
	for r := 0; r < outDim; r++ {
		row := w[r*rowBytes : (r+1)*rowBytes]
		var acc float64
		for ib := 0; ib < numSB; ib++ {
			sb := row[ib*144 : ib*144+144]
			d := float64(half2float(binary.LittleEndian.Uint16(sb[0:2])))
			dmin := float64(half2float(binary.LittleEndian.Uint16(sb[2:4])))
			scales, qs := sb[4:16], sb[16:144]
			for j := 0; j < 256; j++ {
				idx := ib*256 + j
				if idx >= inDim {
					break
				}
				s, l := j/32, j%32
				sc, mn := scaleMin(s, scales)
				nib := qs[(s/2)*32+l]
				q := int(nib & 0x0F)
				if s%2 == 1 {
					q = int(nib >> 4)
				}
				acc += (float64(q)*d*float64(sc) - dmin*float64(mn)) * float64(x[idx])
			}
		}
		out[r] = float32(acc)
	}
	return out
}

func relL2(got, ref []float32) float64 {
	var num, den float64
	for i := range ref {
		d := float64(got[i]) - float64(ref[i])
		num += d * d
		den += float64(ref[i]) * float64(ref[i])
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num / den)
}

func maxAbsRel(got, ref []float32) (maxAbs, maxRel float64) {
	for i := range ref {
		a := math.Abs(float64(got[i]) - float64(ref[i]))
		if a > maxAbs {
			maxAbs = a
		}
		den := math.Abs(float64(ref[i]))
		if den > 1e-6 {
			if r := a / den; r > maxRel {
				maxRel = r
			}
		}
	}
	return
}

func halfToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 1
	exp := int32(h>>10) & 0x1F
	mant := uint32(h) & 0x3FF
	if exp == 0 && mant == 0 {
		return math.Float32frombits(sign << 31)
	}
	if exp == 0x1F {
		return math.Float32frombits((sign << 31) | 0x7F800000 | (mant << 13))
	}
	exp += 127 - 15
	return math.Float32frombits((sign << 31) | (uint32(exp) << 23) | (mant << 13))
}

func packQ8_0(floats []float32) ([]byte, []float32) {
	numBlocks := (len(floats) + 31) / 32
	buf := make([]byte, numBlocks*34)
	ref := make([]float32, numBlocks*32)

	rawScale := float32(0.05)
	scale := halfToFloat32(halfBits(rawScale))
	for b := 0; b < numBlocks; b++ {
		binary.LittleEndian.PutUint16(buf[b*34:b*34+2], halfBits(rawScale))
		for i := 0; i < 32; i++ {
			idx := b*32 + i
			var val int8
			if idx < len(floats) {
				val = int8(floats[idx])
			}
			buf[b*34+2+i] = byte(val)
			ref[idx] = float32(val) * scale
		}
	}
	return buf, ref
}

func packQ4_0(floats []float32) ([]byte, []float32) {
	numBlocks := (len(floats) + 31) / 32
	buf := make([]byte, numBlocks*18)
	ref := make([]float32, numBlocks*32)

	rawScale := float32(0.1)
	scale := halfToFloat32(halfBits(rawScale))
	for b := 0; b < numBlocks; b++ {
		binary.LittleEndian.PutUint16(buf[b*18:b*18+2], halfBits(rawScale))
		// ggml block_q4_0 layout: element j<16 = low nibble of byte j, j+16 = high nibble.
		for i := 0; i < 16; i++ {
			idx0 := b*32 + i
			idx1 := b*32 + i + 16
			nib0 := byte(uint8(floats[idx0]) & 0x0F)
			nib1 := byte(uint8(floats[idx1]) & 0x0F)
			buf[b*18+2+i] = nib0 | (nib1 << 4)

			ref[idx0] = (float32(nib0) - 8.0) * scale
			ref[idx1] = (float32(nib1) - 8.0) * scale
		}
	}
	return buf, ref
}

func packBF16(floats []float32) ([]byte, []float32) {
	buf := make([]byte, len(floats)*2)
	ref := make([]float32, len(floats))
	for i, f := range floats {
		bits := math.Float32bits(f)
		u16 := uint16(bits >> 16)
		binary.LittleEndian.PutUint16(buf[i*2:i*2+2], u16)
		ref[i] = math.Float32frombits(uint32(u16) << 16)
	}
	return buf, ref
}

// runDenseGEMV tests a block-per-row M=1 GEMV kernel (gemv_f16_kernel / gemv_bf16_kernel).
func runDenseGEMV(t *testing.T, kernel, fmtName string) {
	h := harness.New(t)
	defer h.Close()

	shapes := []struct {
		inDim, outDim int
		wide          bool
	}{
		{37, 5, false},      // odd inDim, shorter than one block
		{1000, 17, false},   // not a multiple of any vector width
		{4097, 9, false},    // odd, just past a power of two
		{2560, 31, false},   // real hidden size, ragged rows
		{5120, 48, false},   // real hidden size
		{5120, 1, false},    // single output row
		{1024, 33, true},    // wide dynamic range (fp16 subnormals)
		{5120, 3000, false}, // LM-head-like row count
	}
	pads := []int{0, 2, 4, 16}

	ws := make([]denseWeight, len(shapes))
	cases := make([]denseCase, len(shapes))
	for i, sh := range shapes {
		ws[i] = makeDenseWeight(fmtName, int64(11000+i), sh.inDim, sh.outDim, sh.wide)
		cases[i] = denseCase{w: i, m: 1, x: harness.GenerateRandomFloats(int64(12000+i), sh.inDim, -1.5, 1.5)}
	}
	want := torchDenseReference(t, ws, cases)

	for i, sh := range shapes {
		for _, pad := range pads {
			t.Run(fmt.Sprintf("%dx%d/pad%d", sh.inDim, sh.outDim, pad), func(t *testing.T) {
				w := ws[i]
				dW := uploadPadded(t, h, w.raw, pad)
				dX := h.AllocAndUploadFloats(t, cases[i].x)
				dO := h.AllocDevice(t, int64(sh.outDim*4))
				defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dX); _ = h.Driver.Free(dO) }()
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, kernel,
					[3]uint32{uint32(sh.outDim), 1, 1}, [3]uint32{1024, 1, 1},
					[]backend.DevicePtr{dX, dW.Offset(int64(pad), int64(len(w.raw))), dO},
					[]any{uint32(sh.inDim), uint32(sh.outDim)}))
				h.Synchronize(t)
				assertCloseRMS(t, h.DownloadFloats(t, dO, sh.outDim), want[i], 1e-4,
					fmt.Sprintf("%s %dx%d pad%d", kernel, sh.inDim, sh.outDim, pad))
			})
		}
	}
}

// runDenseGEMVBatched tests a weight-streaming small-batch GEMV kernel (M in 1..16).
func runDenseGEMVBatched(t *testing.T, kernel, fmtName string) {
	h := harness.New(t)
	defer h.Close()

	shapes := []struct {
		inDim, outDim int
		wide          bool
	}{
		{37, 5, false},
		{301, 65, false},
		{512, 70, false},
		{2560, 33, false},
		{4097, 9, false},
		{768, 40, true},
	}
	batches := []int{1, 2, 3, 5, 8, 15, 16}
	// grid is the thread-group count: far below outDim exercises the row loop, above it the idle-group path.
	grids := []uint32{3, 16, 200}
	if cc := h.Driver.CoreCount(); cc > 0 {
		grids = append(grids, uint32(cc))
	}

	var ws []denseWeight
	var cases []denseCase
	type key struct{ s, b int }
	caseOf := map[key]int{}
	for i, sh := range shapes {
		ws = append(ws, makeDenseWeight(fmtName, int64(13000+i), sh.inDim, sh.outDim, sh.wide))
		for _, m := range batches {
			caseOf[key{i, m}] = len(cases)
			cases = append(cases, denseCase{w: i, m: m,
				x: harness.GenerateRandomFloats(int64(14000+100*i+m), m*sh.inDim, -1.5, 1.5)})
		}
	}
	want := torchDenseReference(t, ws, cases)

	for i, sh := range shapes {
		for _, m := range batches {
			for _, grid := range grids {
				t.Run(fmt.Sprintf("%dx%d/M%d/grid%d", sh.inDim, sh.outDim, m, grid), func(t *testing.T) {
					j := caseOf[key{i, m}]
					dW := uploadPadded(t, h, ws[i].raw, 0)
					dX := uploadPadded(t, h, floatsToBytes(cases[j].x), 0)
					dO := h.AllocDevice(t, int64(m*sh.outDim*4))
					defer func() { _ = h.Driver.Free(dW); _ = h.Driver.Free(dX); _ = h.Driver.Free(dO) }()
					require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, kernel,
						[3]uint32{grid, 1, 1}, [3]uint32{256, 1, 1},
						[]backend.DevicePtr{dX, dW, dO},
						[]any{uint32(m), uint32(sh.inDim), uint32(sh.outDim)}))
					h.Synchronize(t)
					assertCloseRMS(t, h.DownloadFloats(t, dO, m*sh.outDim), want[j], 1e-4,
						fmt.Sprintf("%s %dx%d M=%d grid=%d", kernel, sh.inDim, sh.outDim, m, grid))
				})
			}
		}
	}
}

type dqFormat struct {
	name     string
	qt       backend.QuantType
	blkBytes int
	blkElems int
}

const dqScript = `
import numpy as np, protocol, dequant
ins, p, blobs = protocol.load()
fmt, n, raw = p["fmt"], int(p["n"]), blobs["w"]
if fmt in ("q4_0", "q8_0", "q4_K", "q5_K", "q6_K"):
    y = dequant.dequant_row(fmt, raw, n)
elif fmt == "pq2_0":
    # Prism ternary g128: per 128 weights one fp16 scale then 32 bytes of 2-bit
    # codes (LSB first); w = (code - 1) * d.
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        blk = raw[(i // 128) * 34:(i // 128 + 1) * 34]
        d = float(np.frombuffer(blk[:2].tobytes(), dtype="<f2")[0])
        e = i % 128
        code = (int(blk[2 + e // 4]) >> (2 * (e % 4))) & 3
        y[i] = (code - 1) * d
else:
    import torch
    if fmt == "fp16":
        y = torch.from_numpy(raw[:2 * n].copy().view(np.float16)).float().numpy()
    elif fmt == "bf16":
        y = torch.from_numpy(raw[:2 * n].copy().view(np.int16)).view(torch.bfloat16).float().numpy()
    elif fmt == "fp8":
        # FP8 here is a plain int8 / 127 scheme, not an IEEE fp8 encoding.
        y = torch.from_numpy(raw[:n].copy().view(np.int8)).float().numpy() / np.float32(127.0)
    elif fmt == "fp32":
        y = torch.from_numpy(raw[:4 * n].copy().view(np.float32)).numpy()
    else:
        raise ValueError(fmt)
protocol.save(y=np.asarray(y, dtype=np.float32))
`

func dqInput(f dqFormat, n int) []byte {
	nb := (n + f.blkElems - 1) / f.blkElems
	switch f.name {
	case "fp16":
		raw := make([]byte, 2*n)
		vals := harness.GenerateRandomFloats(7001, n, -100, 100)
		// Boundary encodings: +-0, smallest/largest subnormal, smallest normal, +-max finite.
		special := []uint16{0x0000, 0x8000, 0x0001, 0x03FF, 0x8001, 0x0400, 0x7BFF, 0xFBFF}
		for i := 0; i < n; i++ {
			h := halfBits(vals[i])
			if i < len(special) {
				h = special[i]
			}
			raw[2*i], raw[2*i+1] = byte(h), byte(h>>8)
		}
		return raw
	case "bf16":
		raw, _ := packBF16(harness.GenerateRandomFloats(7002, n, -50, 50))
		return raw
	case "fp8":
		raw := make([]byte, n)
		for i, v := range harness.GenerateRandomFloats(7003, n, 0, 256) {
			raw[i] = byte(int(v) & 0xFF) // whole int8 range incl. -128
		}
		return raw
	case "fp32":
		raw := make([]byte, 4*n)
		for i, v := range harness.GenerateRandomFloats(7004, n, -1000, 1000) {
			b := math.Float32bits(v)
			raw[4*i], raw[4*i+1], raw[4*i+2], raw[4*i+3] = byte(b), byte(b>>8), byte(b>>16), byte(b>>24)
		}
		return raw
	default:
		// Every byte of every block is pseudo-random (FillPseudoRandom left most PQ2_0 codes at 0); fp16 scales are set small and finite.
		raw := make([]byte, nb*f.blkBytes)
		fixtures.FillWellFormedKBlocks(raw, f.blkBytes)
		return raw
	}
}

func dqRun(t *testing.T, h *harness.Harness, env *torchref.Env, f dqFormat, n int,
	decode func(in, out backend.DevicePtr) error, relTol float64) {
	t.Helper()
	raw := dqInput(f, n)
	ref := env.RunWithBlobs(t, dqScript, map[string]any{"fmt": f.name, "n": n}, nil,
		map[string][]byte{"w": raw})["y"]
	require.Len(t, ref.Data, n, "reference length")

	nan := make([]float32, n)
	for i := range nan {
		nan[i] = float32(math.NaN())
	}
	dIn := h.AllocAndUploadBytes(t, raw)
	dOut := h.AllocAndUploadFloats(t, nan)
	defer func() {
		_ = h.Driver.Free(dIn)
		_ = h.Driver.Free(dOut)
	}()
	require.NoError(t, decode(dIn, dOut))
	h.Synchronize(t)

	got := h.DownloadFloats(t, dOut, n)
	for i, v := range got {
		if math.IsNaN(float64(v)) != math.IsNaN(float64(ref.Data[i])) {
			require.Failf(t, "NaN mismatch", "%s n=%d: index %d got %v want %v (NaN = element not written)",
				f.name, n, i, v, ref.Data[i])
		}
	}
	if relTol == 0 {
		// Pure conversions must be bit exact (assertClose would hide fp16 subnormals below its 1e-6 floor).
		for i := range got {
			if got[i] != ref.Data[i] {
				require.Failf(t, "not bit exact", "%s n=%d: index %d got %v want %v", f.name, n, i, got[i], ref.Data[i])
			}
		}
		return
	}
	assertClose(t, got, ref.Data, relTol, fmt.Sprintf("%s dequant n=%d", f.name, n))
}

const embedTableScript = `
import numpy as np, torch, torch.nn.functional as F, protocol, dequant
ins, p, blobs = protocol.load()

def pq2_0_matrix(raw, vocab, dim):
    nb = (dim + 127) // 128
    b = raw.reshape(vocab, nb, 34)
    d = np.ascontiguousarray(b[:, :, 0:2]).view("<f2").reshape(vocab, nb).astype(np.float64)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    codes = (b[:, :, 2:, None] >> shifts) & 3
    codes = codes.reshape(vocab, nb, 128).astype(np.float64)
    w = (codes - 1.0) * d[:, :, None]
    return w.reshape(vocab, nb * 128)[:, :dim]

def table(fmt, raw, vocab, dim):
    if fmt in ("q4_0", "q8_0", "q4_K", "q5_K", "q6_K"):
        return dequant.dequant_matrix(fmt, raw, vocab, dim)
    if fmt == "fp16":
        return raw.view("<f2").reshape(vocab, dim).astype(np.float64)
    if fmt == "fp32":
        return raw.view("<f4").reshape(vocab, dim).astype(np.float64)
    if fmt == "bf16":
        u = raw.view("<u2").astype(np.uint32) << 16
        return u.view("<f4").reshape(vocab, dim).astype(np.float64)
    if fmt == "pq2_0":
        return pq2_0_matrix(raw, vocab, dim)
    raise ValueError(fmt)

res = {}
for c in p["cases"]:
    T = torch.from_numpy(table(c["fmt"], blobs[c["name"]], c["vocab"], c["dim"])) * c["scale"]
    tok = torch.tensor(c["tokens"], dtype=torch.long)
    res[c["name"]] = F.embedding(tok, T).numpy()
protocol.save(**res)
`

type embedCase struct {
	name   string
	fmt    string
	qt     backend.QuantType
	dim    int
	vocab  int
	scale  float32
	tokens []int32
	table  []byte
	tol    float64
}

func embedTable(fmtName string, vocab, dim int, seed int64) []byte {
	switch fmtName {
	case "q4_0", "q8_0":
		bb := map[string]int{"q4_0": 18, "q8_0": 34}[fmtName]
		buf := make([]byte, vocab*((dim+31)/32)*bb)
		fixtures.FillWellFormedKBlocks(buf, bb)
		return buf
	case "q4_K", "q5_K", "q6_K":
		bb := map[string]int{"q4_K": 144, "q5_K": 176, "q6_K": 210}[fmtName]
		buf := make([]byte, vocab*((dim+255)/256)*bb)
		fixtures.FillWellFormedKBlocks(buf, bb)
		return buf
	case "pq2_0":
		return pq2_0Blocks(dim, vocab, uint32(seed))
	}
	vals := harness.GenerateRandomFloats(seed, vocab*dim, -3, 3)
	switch fmtName {
	case "fp16":
		buf := make([]byte, 2*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint16(buf[2*i:], halfBits(v))
		}
		return buf
	case "bf16":
		buf := make([]byte, 2*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint16(buf[2*i:], uint16(math.Float32bits(v)>>16))
		}
		return buf
	default:
		buf := make([]byte, 4*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		return buf
	}
}

// embedCases enumerates the format x dim matrix for the given id list.
func embedCases(tokens []int32) []embedCase {
	formats := []struct {
		name string
		qt   backend.QuantType
		dims []int
		tol  float64
	}{
		{"q4_0", backend.QUANT_Q_4_0, []int{64, 80, 600}, 1e-5},
		{"q8_0", backend.QUANT_Q_8_0, []int{64, 80, 600}, 1e-5},
		{"q4_K", backend.QUANT_Q_4_K, []int{256, 300}, 5e-5},
		{"q5_K", backend.QUANT_Q_5_K, []int{256, 300}, 5e-5},
		{"q6_K", backend.QUANT_Q_6_K, []int{256, 300}, 5e-5},
		{"fp16", backend.QUANT_FP_16, []int{64, 77, 600}, 2e-6},
		{"bf16", backend.QUANT_BF_16, []int{64, 77, 600}, 2e-6},
		{"fp32", backend.QUANT_FP_32, []int{64, 77, 600}, 2e-6},
		{"pq2_0", backend.QUANT_PQ_2_0, []int{256, 200, 600}, 1e-5},
	}
	const vocab = 40
	var cases []embedCase
	for fi, f := range formats {
		for di, dim := range f.dims {
			scale := float32(1)
			if di >= 1 {
				scale = float32(math.Sqrt(float64(dim)))
			}
			cases = append(cases, embedCase{
				name: fmt.Sprintf("%s_d%d", f.name, dim), fmt: f.name, qt: f.qt,
				dim: dim, vocab: vocab, scale: scale, tokens: tokens, tol: f.tol,
				table: embedTable(f.name, vocab, dim, int64(7000+10*fi+di)),
			})
		}
	}
	return cases
}

func embedReference(t *testing.T, cases []embedCase) map[string]torchref.Tensor {
	t.Helper()
	env := torchref.Shared(t)
	blobs := map[string][]byte{}
	params := make([]map[string]any, 0, len(cases))
	for _, c := range cases {
		blobs[c.name] = c.table
		toks := make([]int, len(c.tokens))
		for i, v := range c.tokens {
			toks[i] = int(v)
		}
		params = append(params, map[string]any{
			"name": c.name, "fmt": c.fmt, "dim": c.dim, "vocab": c.vocab,
			"scale": float64(c.scale), "tokens": toks,
		})
	}
	return env.RunWithBlobs(t, embedTableScript, map[string]any{"cases": params}, nil, blobs)
}

// torchGemvBatchedScript: Y[M,N] = X[M,K] @ dequant(W)[N,K]^T, done by torch.
const torchGemvBatchedScript = `
import numpy as np, torch, protocol, dequant
ins, p, blobs = protocol.load()
W = dequant.dequant_matrix(p["fmt"], blobs["w"], int(p["outDim"]), int(p["inDim"]))
X = torch.from_numpy(np.asarray(ins["x"], dtype=np.float64).reshape(int(p["M"]), int(p["inDim"])))
Y = torch.matmul(X, torch.from_numpy(W).t())
protocol.save(y=Y.numpy())
`

type gemvbCase struct {
	name          string
	M, K, N       int
	viaDispatcher bool // true: MathEngine.QuantizedMatMul, false: raw batched kernel
}

func gemvbCases(blkElems int) []gemvbCase {
	var cs []gemvbCase
	if blkElems == 32 {
		cs = []gemvbCase{
			{"kernel_M16_K576_N77", 16, 576, 77, false},
			{"kernel_M9_K544_N30", 9, 544, 30, false},
			{"kernel_M2_K576_N1", 2, 576, 1, false},
			{"dispatch_M16_K576_N77", 16, 576, 77, true},
			{"dispatch_M17_K576_N77", 17, 576, 77, true},
			{"dispatch_M32_K544_N33", 32, 544, 33, true},
			{"dispatch_M1_K576_N5", 1, 576, 5, true},
		}
	} else {
		cs = []gemvbCase{
			{"kernel_M16_K768_N77", 16, 768, 77, false},
			{"kernel_M9_K1280_N30", 9, 1280, 30, false},
			{"kernel_M2_K768_N1", 2, 768, 1, false},
			{"dispatch_M16_K768_N77", 16, 768, 77, true},
			{"dispatch_M17_K768_N77", 17, 768, 77, true},
			{"dispatch_M32_K1280_N33", 32, 1280, 33, true},
			{"dispatch_M1_K768_N5", 1, 768, 5, true},
		}
	}
	return cs
}

func runTorchGemvBatchedBoundary(t *testing.T, fmtName string) {
	var f struct {
		name        string
		batched     string
		batchedRows int
		blkBytes    int
		blkElems    int
		quant       backend.QuantType
	}
	switch fmtName {
	case "q4_0":
		f.batched, f.batchedRows, f.blkBytes, f.blkElems, f.quant = "gemv_batched_q4_0_kernel", 4, 18, 32, backend.QUANT_Q_4_0
	case "q8_0":
		f.batched, f.batchedRows, f.blkBytes, f.blkElems, f.quant = "gemv_batched_q8_0_kernel", 4, 34, 32, backend.QUANT_Q_8_0
	case "q4_K":
		f.batched, f.batchedRows, f.blkBytes, f.blkElems, f.quant = "gemv_batched_q4_K_kernel", 4, 144, 256, backend.QUANT_Q_4_K
	case "q5_K":
		f.batched, f.batchedRows, f.blkBytes, f.blkElems, f.quant = "gemv_batched_q5_K_kernel", 4, 176, 256, backend.QUANT_Q_5_K
	case "q6_K":
		f.batched, f.batchedRows, f.blkBytes, f.blkElems, f.quant = "gemv_batched_q6_K_kernel", 2, 210, 256, backend.QUANT_Q_6_K
	default:
		require.Failf(t, "unknown format", "%s", fmtName)
	}
	f.name = fmtName

	env := torchref.Shared(t)
	h := harness.New(t)
	defer h.Close()

	for ci, c := range gemvbCases(f.blkElems) {
		t.Run(c.name, func(t *testing.T) {
			nb := c.K / f.blkElems
			require.Equal(t, 0, c.K%f.blkElems, "K must be whole blocks")
			// Advance the fixture by ci*7+1 blocks so each case sees different weight bytes.
			skip := (ci*7 + 1) * f.blkBytes
			all := make([]byte, skip+c.N*nb*f.blkBytes)
			fixtures.FillWellFormedKBlocks(all, f.blkBytes)
			w := all[skip:]
			x := harness.GenerateRandomFloats(int64(7300+ci), c.M*c.K, -1, 1)

			ref := env.RunWithBlobs(t, torchGemvBatchedScript,
				map[string]any{"fmt": f.name, "inDim": c.K, "outDim": c.N, "M": c.M},
				map[string]torchref.Tensor{"x": torchref.T(x, c.M, c.K)},
				map[string][]byte{"w": w})
			require.Equal(t, c.M*c.N, len(ref["y"].Data))

			dW := h.AllocAndUploadBytes(t, w)
			dX := h.AllocAndUploadFloats(t, x)
			dO := h.AllocDevice(t, int64(c.M*c.N*4))
			defer func() {
				_ = h.Driver.Free(dW)
				_ = h.Driver.Free(dX)
				_ = h.Driver.Free(dO)
			}()
			if c.viaDispatcher {
				require.NoError(t, h.MathEng.QuantizedMatMul(h.Ctx, dX, dW, dO,
					c.M, c.N, c.K, false, false, f.quant))
			} else {
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, f.batched,
					[3]uint32{uint32((c.N + f.batchedRows - 1) / f.batchedRows), 1, 1}, [3]uint32{64, 1, 1},
					[]backend.DevicePtr{dX, dW, dO},
					[]any{uint32(c.M), uint32(c.K), uint32(c.N)}))
			}
			h.Synchronize(t)

			assertClose(t, h.DownloadFloats(t, dO, c.M*c.N), ref["y"].Data, 5e-5,
				fmt.Sprintf("%s %s", f.name, c.name))
		})
	}
}

const gemvTorchPrelude = `
import numpy as np, torch, protocol

def _h(b, off):
    return np.ascontiguousarray(b[..., off:off + 2]).view('<f2')[..., 0].astype(np.float64)

def _sm(s):
    s = s.astype(np.int64)
    sc = np.empty(s.shape[:-1] + (8,), np.int64)
    mn = np.empty_like(sc)
    sc[..., :4] = s[..., 0:4] & 63
    mn[..., :4] = s[..., 4:8] & 63
    for j in range(4, 8):
        sc[..., j] = (s[..., j + 4] & 15) | ((s[..., j - 4] >> 6) << 4)
        mn[..., j] = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)
    return sc, mn

def dq(fmt, blob, n, k):
    bpb = {"q4_0": 18, "q8_0": 34, "q4_K": 144, "q5_K": 176, "q6_K": 210}[fmt]
    el = 32 if fmt in ("q4_0", "q8_0") else 256
    nb = (k + el - 1) // el
    blk = np.asarray(blob, dtype=np.uint8)[: n * nb * bpb].reshape(n, nb, bpb)
    if fmt == "q4_0":
        qs = blk[..., 2:18].astype(np.int64)
        v = np.concatenate([(qs & 15) - 8, (qs >> 4) - 8], axis=-1) * _h(blk, 0)[..., None]
    elif fmt == "q8_0":
        v = blk[..., 2:34].view(np.int8).astype(np.float64) * _h(blk, 0)[..., None]
    elif fmt in ("q4_K", "q5_K"):
        d, dmin = _h(blk, 0), _h(blk, 2)
        sc, mn = _sm(blk[..., 4:16])
        off = 16 if fmt == "q4_K" else 48
        qs = blk[..., off:off + 128].astype(np.int64).reshape(n, nb, 4, 32)
        q = np.stack([qs & 15, qs >> 4], axis=3).reshape(n, nb, 8, 32)
        if fmt == "q5_K":
            qh = blk[..., 16:48].astype(np.int64)
            bits = (qh[:, :, None, :] >> np.arange(8)[None, None, :, None]) & 1
            q = q | (bits << 4)
        v = q * d[..., None, None] * sc[..., None] - dmin[..., None, None] * mn[..., None]
        v = v.reshape(n, nb, 256)
    else:
        ql = blk[..., 0:128].astype(np.int64)
        qh = blk[..., 128:192].astype(np.int64)
        sc = np.ascontiguousarray(blk[..., 192:208]).view(np.int8).astype(np.float64)
        d = _h(blk, 208)
        out = np.zeros((n, nb, 256))
        for h in range(2):
            A = ql[..., 64 * h:64 * h + 32]
            B = ql[..., 64 * h + 32:64 * h + 64]
            H = qh[..., 32 * h:32 * h + 32]
            qq = np.stack([(A & 15) | ((H & 3) << 4), (B & 15) | (((H >> 2) & 3) << 4),
                           (A >> 4) | (((H >> 4) & 3) << 4), (B >> 4) | (((H >> 6) & 3) << 4)], axis=2) - 32
            si = 8 * h + np.arange(32)[None, :] // 16 + 2 * np.arange(4)[:, None]
            s = sc[..., si]
            out[..., 128 * h:128 * h + 128] = (qq * s * d[..., None, None]).reshape(n, nb, 128)
        v = out
    return v.reshape(n, nb * el)[:, :k]
`

const gemvTorchScript = gemvTorchPrelude + `
ins, p, blobs = protocol.load()
outs = {}
for i, c in enumerate(p["cases"]):
    W = torch.from_numpy(np.ascontiguousarray(dq(p["fmt"], blobs["w%d" % i], int(c["n"]), int(c["k"]))))
    x = torch.from_numpy(ins["x%d" % i].astype(np.float64))
    y = torch.mv(W, x)
    if ("r%d" % i) in ins:
        y = y + torch.from_numpy(ins["r%d" % i].astype(np.float64))
    outs["y%d" % i] = y.numpy()
protocol.save(**outs)
`

type gemvCase struct {
	name          string
	inDim, outDim int
	w             []byte
	x, r          []float32
}

// quantFmt is the element type of quantFormats (torchQuantGEMV_test.go).
type quantFmt = struct {
	name        string
	single      string
	batched     string
	rows        int
	batchedRows int
	blkBytes    int
	blkElems    int
}

func newGemvCase(f quantFmt, name string, inDim, outDim int, seed int64, withResidual bool) gemvCase {
	nb := (inDim + f.blkElems - 1) / f.blkElems
	c := gemvCase{name: name, inDim: inDim, outDim: outDim, w: make([]byte, outDim*nb*f.blkBytes)}
	fixtures.FillWellFormedKBlocks(c.w, f.blkBytes)
	// FillWellFormedKBlocks draws f16 scales with a clear sign bit; flip it on every third block to exercise negative d/dmin.
	scaleOffs := []int{0}
	switch f.name {
	case "q4_K", "q5_K":
		scaleOffs = []int{0, 2} // d, dmin
	case "q6_K":
		scaleOffs = []int{f.blkBytes - 2} // d is the trailing f16
	}
	for b := 0; b*f.blkBytes < len(c.w); b += 3 {
		for _, so := range scaleOffs {
			c.w[b*f.blkBytes+so+1] ^= 0x80
		}
	}
	c.x = harness.GenerateRandomFloats(seed, inDim, -1, 1)
	if withResidual {
		// Comparable to |W.x| (about 1e4), so a dropped, doubled or scaled residual moves the output by far more than gemvTol.
		c.r = harness.GenerateRandomFloats(seed+1, outDim, -2e4, 2e4)
	}
	return c
}

func quantFmtByName(t *testing.T, name string) quantFmt {
	t.Helper()
	for _, f := range quantFormats {
		if f.name == name {
			return f
		}
	}
	require.Failf(t, "unknown format", "%s", name)
	return quantFmt{}
}

func gemvTorchRef(t *testing.T, env *torchref.Env, fmtName string, cases []gemvCase) [][]float32 {
	t.Helper()
	params := make([]map[string]any, len(cases))
	inputs := map[string]torchref.Tensor{}
	blobs := map[string][]byte{}
	for i, c := range cases {
		params[i] = map[string]any{"k": c.inDim, "n": c.outDim}
		inputs[fmt.Sprintf("x%d", i)] = torchref.T(c.x, c.inDim)
		if c.r != nil {
			inputs[fmt.Sprintf("r%d", i)] = torchref.T(c.r, c.outDim)
		}
		blobs[fmt.Sprintf("w%d", i)] = c.w
	}
	ref := env.RunWithBlobs(t, gemvTorchScript, map[string]any{"fmt": fmtName, "cases": params}, inputs, blobs)
	out := make([][]float32, len(cases))
	for i, c := range cases {
		y, ok := ref[fmt.Sprintf("y%d", i)]
		require.True(t, ok, "missing torch output for case %s", c.name)
		require.Len(t, y.Data, c.outDim)
		out[i] = y.Data
	}
	return out
}

func gemvTol(inDim int) float64 {
	if inDim >= 5120 {
		return 3e-5
	}
	return 1e-5
}

func compiledGEMV(t *testing.T, bh *harness.Raw, build func(pb *gprogram.ProgramBuilder),
	w, hot []byte, act []float32, outOff uint64, outDim int) []float32 {
	t.Helper()
	d := bh.D
	dA := bh.AllocFloats(t, act)
	defer func() { _ = d.Free(dA) }()
	dW, err := d.Alloc(int64(len(w)))
	require.NoError(t, err)
	defer func() { _ = d.Free(dW) }()
	require.NoError(t, d.MemcpyH2D(dW, w))
	bufs := gcompile.PlannedBuffers{ActPool: dA, Weights: dW}
	if hot != nil {
		dHot, err := d.Alloc(int64(len(hot)))
		require.NoError(t, err)
		defer func() { _ = d.Free(dHot) }()
		require.NoError(t, d.MemcpyH2D(dHot, hot))
		bufs.PinnedRows = dHot
	}

	pb := gprogram.NewProgramBuilder()
	build(pb)
	prog, err := pb.Build()
	require.NoError(t, err)
	compiled, err := gcompile.CompileProgram(d, bh.Me.Module(), prog, bufs)
	require.NoError(t, err)
	require.NoError(t, d.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, bh.Ctx.Stream, compiled.Resources))
	require.NoError(t, d.CommitDeferred(bh.Ctx.Stream))
	require.NoError(t, d.SynchronizeDevice())

	out := make([]float32, outDim)
	require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), outDim*4),
		dA.Offset(int64(outOff)*4, int64(outDim)*4)))
	return out
}

var quantTypeByName = map[string]gprogram.VMQuantType{
	"q4_0": gprogram.QUANT_Q_4_0, "q8_0": gprogram.QUANT_Q_8_0, "q4_K": gprogram.QUANT_Q_4_K,
	"q5_K": gprogram.QUANT_Q_5_K, "q6_K": gprogram.QUANT_Q_6_K,
}

var quantFormats = []struct {
	name        string
	single      string
	batched     string
	rows        int
	batchedRows int
	blkBytes    int
	blkElems    int
}{
	{"q4_0", "gemv_q4_0_kernel", "gemv_batched_q4_0_kernel", 8, 4, 18, 32},
	{"q8_0", "gemv_q8_0_kernel", "gemv_batched_q8_0_kernel", 8, 4, 34, 32},
	{"q4_K", "gemv_q4_K_kernel", "gemv_batched_q4_K_kernel", 4, 4, 144, 256},
	{"q5_K", "gemv_q5_K_kernel", "gemv_batched_q5_K_kernel", 4, 4, 176, 256},
	{"q6_K", "gemv_q6_K_kernel", "gemv_batched_q6_K_kernel", 4, 2, 210, 256},
}

// q8SourceBytes encodes vals in the element type srcType and returns the bytes with the values they decode to.
func q8SourceBytes(srcType backend.QuantType, vals []float32) ([]byte, []float32) {
	decoded := make([]float32, len(vals))
	switch srcType {
	case backend.QUANT_FP_16:
		out := make([]byte, 2*len(vals))
		for i, v := range vals {
			hb := fp16.FromFloat32(v)
			binary.LittleEndian.PutUint16(out[2*i:], hb)
			decoded[i] = fp16.ToFloat32(hb)
		}
		return out, decoded
	case backend.QUANT_BF_16:
		out := make([]byte, 2*len(vals))
		for i, v := range vals {
			hb := uint16(math.Float32bits(v) >> 16)
			binary.LittleEndian.PutUint16(out[2*i:], hb)
			decoded[i] = math.Float32frombits(uint32(hb) << 16)
		}
		return out, decoded
	}
	copy(decoded, vals)
	return append([]byte(nil), harness.FloatBytes(vals)...), decoded
}

// ggufQuantizeQ8_0 is ggml's quantize_row_q8_0_ref: 34-byte blocks of fp16 d = amax/127 and 32 int8 round(x/d).
func ggufQuantizeQ8_0(vals []float32) []byte {
	out := make([]byte, len(vals)/32*34)
	for b := 0; b < len(vals)/32; b++ {
		blk := vals[b*32 : (b+1)*32]
		var amax float32
		for _, x := range blk {
			amax = float32(math.Max(float64(amax), math.Abs(float64(x))))
		}
		d := amax / 127
		var id float32
		if d != 0 {
			id = 1 / d
		}
		binary.LittleEndian.PutUint16(out[b*34:], fp16.FromFloat32(d))
		for j, x := range blk {
			out[b*34+2+j] = byte(int8(math.Round(float64(x * id))))
		}
	}
	return out
}
