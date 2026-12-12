package shaders

import (
	"fmt"
	"math"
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

func TestVarianceNorm(t *testing.T) {
	t.Run("VarianceNorm_MatchesPyTorch", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		rows, dim := 2, 6
		in := seqTTS(rows*dim, 13)
		alpha := seqTTS(dim, 14)
		want := []float32{
			-0.487908542, 0.0618475564, 0.764313638, -1.42707515, -1.86993408, -2.16008306,
			0.773991704, 1.05614269, 1.38104391, -1.54092979, -1.53665459, 1.31264377,
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer h.Driver.Free(dIn)
		dA := h.AllocAndUploadFloats(t, alpha)
		defer h.Driver.Free(dA)
		dOut := h.AllocDevice(t, int64(len(in)*4))
		defer h.Driver.Free(dOut)

		require.NoError(t, h.MathEng.VarianceNorm(h.Ctx, dIn, dA, dOut, rows, dim, 1e-5))
		h.Synchronize(t)
		assertCloseF32(t, h.DownloadFloats(t, dOut, len(in)), want, 1e-5, "variance norm")
	})

	t.Run("VarianceNorm_IsNotRMSNorm", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		rows, dim := 1, 8
		in := make([]float32, dim)
		for i := range in {
			in[i] = float32(i+1) * 0.5
		}
		ones := make([]float32, dim)
		for i := range ones {
			ones[i] = 1
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer h.Driver.Free(dIn)
		dOnes := h.AllocAndUploadFloats(t, ones)
		defer h.Driver.Free(dOnes)
		dVar := h.AllocDevice(t, int64(dim*4))
		defer h.Driver.Free(dVar)
		dRMS := h.AllocDevice(t, int64(dim*4))
		defer h.Driver.Free(dRMS)

		require.NoError(t, h.MathEng.VarianceNorm(h.Ctx, dIn, dOnes, dVar, rows, dim, 1e-5))
		require.NoError(t, h.MathEng.RMSNorm(h.Ctx, dIn, dOnes, dRMS, rows, dim, 1e-5, backend.NORM_TYPE_STANDARD))
		h.Synchronize(t)

		gotVar := h.DownloadFloats(t, dVar, dim)
		gotRMS := h.DownloadFloats(t, dRMS, dim)

		var maxDiff float64
		for i := range gotVar {
			if d := math.Abs(float64(gotVar[i] - gotRMS[i])); d > maxDiff {
				maxDiff = d
			}
		}
		assert.Greater(t, maxDiff, 0.1,
			"VarianceNorm must not collapse into RMSNorm: they divide by different quantities (var about the mean vs mean square)")
	})

	t.Run("TorchVarianceNormSweep", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		shapes := []struct {
			name       string
			rows, dim  int
			shift, amp float32
		}{
			{"1x17", 1, 17, 2, 3}, {"4x32", 4, 32, 2, 3}, {"5x33", 5, 33, 2, 3},
			{"3x300", 3, 300, 2, 3}, {"7x1024", 7, 1024, 2, 3}, {"2x2560", 2, 2560, 2, 3},
			{"3x64_eps_dominated", 3, 64, 0.05, 1e-3},
		}
		const eps = float32(1e-6)
		xs := make([][]float32, len(shapes))
		as := make([][]float32, len(shapes))
		inputs := map[string]torchref.Tensor{}
		for i, sh := range shapes {
			xs[i] = harness.GenerateRandomFloats(int64(24000+sh.dim), sh.rows*sh.dim, sh.shift-sh.amp, sh.shift+sh.amp)
			as[i] = harness.GenerateRandomFloats(int64(24100+sh.dim), sh.dim, 0.5, 1.5)
			inputs[fmt.Sprintf("x%d", i)] = torchref.T(xs[i], sh.rows, sh.dim)
			inputs[fmt.Sprintf("a%d", i)] = torchref.T(as[i], sh.dim)
		}
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
out = {}
for i in range(int(p["n"])):
    x = torch.tensor(ins["x%d" % i], dtype=torch.float32)
    a = torch.tensor(ins["a%d" % i], dtype=torch.float32)
    var = x.var(dim=-1, correction=1, keepdim=True)
    out["y%d" % i] = x * a / torch.sqrt(float(p["eps"]) + var)
protocol.save(**out)
`, map[string]any{"eps": float64(eps), "n": len(shapes)}, inputs)

		for i, sh := range shapes {
			t.Run(sh.name, func(t *testing.T) {
				n := sh.rows * sh.dim
				dX := h.AllocAndUploadFloats(t, xs[i])
				dA := h.AllocAndUploadFloats(t, as[i])
				dO := h.AllocDevice(t, int64(n*4))
				defer func() {
					_ = h.Driver.Free(dX)
					_ = h.Driver.Free(dA)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.VarianceNorm(h.Ctx, dX, dA, dO, sh.rows, sh.dim, eps))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, n), ref[fmt.Sprintf("y%d", i)].Data, 2e-5, "VarianceNorm")
			})
		}
	})

	t.Run("VarianceNorm_MatchesTorchVar", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		const (
			batchSeq  = 5
			hiddenDim = 64
			eps       = float32(1e-6)
		)
		in := harness.GenerateRandomFloats(4501, batchSeq*hiddenDim, -3.0, 3.0)
		alpha := harness.GenerateRandomFloats(4502, hiddenDim, 0.5, 1.5)

		pyScript := fmt.Sprintf(`
batchSeq, hiddenDim, eps = %d, %d, %f
x = in_.view(batchSeq, hiddenDim)
mean = x.mean(dim=1, keepdim=True)
var = x.var(dim=1, unbiased=True, keepdim=True).clamp(min=0.0)
inv_std = 1.0 / torch.sqrt(eps + var)
out = x * alpha.view(1, hiddenDim) * inv_std
result = out.reshape(-1).numpy()
`, batchSeq, hiddenDim, eps)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_": in, "alpha": alpha})

		dIn := h.AllocAndUploadFloats(t, in)
		defer func() { _ = h.Driver.Free(dIn) }()
		dAlpha := h.AllocAndUploadFloats(t, alpha)
		defer func() { _ = h.Driver.Free(dAlpha) }()
		dOut, err := h.Driver.Alloc(int64(batchSeq * hiddenDim * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.VarianceNorm(h.Ctx, dIn, dAlpha, dOut, batchSeq, hiddenDim, eps); err != nil {
			require.Failf(t, "failed", "VarianceNorm: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, batchSeq*hiddenDim)
		harness.AssertCosineSimilarity(t, got, want, harness.DefaultCosineSimilarity)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-3 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})
}

func TestResidualRMSNorm(t *testing.T) {
	t.Run("ICBFuseAddThenNorm_MatchesOracle", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		for _, tc := range []struct {
			name      string
			rows, dim int
			normType  uint32
			addScale  float32
		}{
			{"standard_rmsnorm_1x2560", 1, 2560, 1, 1.0},
			{"standard_rmsnorm_8x512", 8, 512, 1, 1.0},
			{"gemma_rmsnorm_4x256", 4, 256, 0, 1.0},
			{"scaled_add_2x320", 2, 320, 1, 0.5},
			{"ragged_dim_3x300", 3, 300, 1, 1.0},
			{"qwen27b_decode_1x5120", 1, 5120, 1, 1.0},
			{"qwen27b_prefill_64x5120", 64, 5120, 1, 1.0},
			{"qwen27b_prefill_10x5120", 10, 5120, 1, 1.0},
		} {
			t.Run(tc.name, func(t *testing.T) {
				n := tc.rows * tc.dim
				offHidden, offDelta, offNorm, offGamma := 0, n, 2*n, 3*n
				poolFloats := 3*n + tc.dim

				hidden := make([]float32, n)
				delta := make([]float32, n)
				gamma := make([]float32, tc.dim)
				for i := range hidden {
					hidden[i] = float32(math.Sin(float64(i)*0.017)) * 1.5
					delta[i] = float32(math.Cos(float64(i)*0.011)) * 0.75
				}
				for i := range gamma {
					gamma[i] = 0.5 + 0.25*float32(math.Sin(float64(i)*0.03))
				}

				const weightInActPool = uint32(1) << 9

				pool := make([]float32, poolFloats)
				copy(pool[offHidden:], hidden)
				copy(pool[offDelta:], delta)
				copy(pool[offGamma:], gamma)
				for i := offNorm; i < offNorm+n; i++ {
					pool[i] = -999.0
				}
				dPool := h.AllocAndUploadFloats(t, pool)
				defer func() { _ = h.Driver.Free(dPool) }()
				dW, err := h.Driver.Alloc(1024)
				require.NoError(t, err)
				defer h.Driver.Free(dW)

				prog, err := gprogram.NewProgramBuilder().
					ResidualAdd(uint64(offHidden), uint64(offDelta), uint64(offHidden), n, tc.addScale).
					RMSNormBatched(uint64(offHidden), uint64(offGamma), uint64(offNorm),
						tc.dim, 1e-5, tc.normType|weightInActPool, tc.rows).
					Build()
				require.NoError(t, err)

				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
					gcompile.PlannedBuffers{ActPool: dPool, Weights: dW})
				require.NoError(t, err)
				require.Equal(t, 1, compiled.NumCommands, "add-then-norm must compile to a single fused dispatch")
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands,
					h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)

				gotHidden := h.DownloadFloats(t, dPool.Offset(int64(offHidden)*4, int64(n)*4), n)
				gotNorm := h.DownloadFloats(t, dPool.Offset(int64(offNorm)*4, int64(n)*4), n)

				wantHidden := make([]float32, n)
				for i := range wantHidden {
					wantHidden[i] = float32(float64(hidden[i]) + float64(delta[i])*float64(tc.addScale))
				}
				wantNorm := make([]float32, 0, n)
				for r := 0; r < tc.rows; r++ {
					row := wantHidden[r*tc.dim : (r+1)*tc.dim]
					wantNorm = append(wantNorm, rmsnormOracle(row, gamma, tc.dim, 1e-5, tc.normType, nil)...)
				}

				require.Truef(t, allFinite(gotNorm), "fused norm has NaN/Inf: %v", gotNorm[:8])
				for i := range wantHidden {
					require.InDeltaf(t, wantHidden[i], gotHidden[i], 1e-5,
						"hidden[%d] (residual stream) diverged", i)
				}
				for i := range wantNorm {
					require.InDeltaf(t, wantNorm[i], gotNorm[i], 1e-4,
						"norm[%d] diverged", i)
				}
			})
		}
	})

	t.Run("TorchResidualRMSNormFused", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		variants := []struct {
			name     string
			normType uint32
			gemma    bool
			scale    float32
			inPlace  bool
		}{
			{"standard_inplace", 1, false, 1.0, true},
			{"gemma_inplace", 0, true, 1.0, true},
			{"standard_scaled_separate_out", 1, false, 0.5, false},
		}
		const eps = float32(1e-5)

		type fusedCase struct {
			normCase
			v           int
			a, b, gamma []float32
		}
		var cases []fusedCase
		inputs := map[string]torchref.Tensor{}
		var meta []map[string]any
		for vi, v := range variants {
			for ci, sh := range normSweep {
				n := sh.rows * sh.dim
				id := len(cases)
				c := fusedCase{normCase: sh, v: vi}
				c.a = harness.GenerateRandomFloats(int64(11000+sh.rows+ci), n, -sh.amp, sh.amp)
				c.b = harness.GenerateRandomFloats(int64(12000+sh.dim+ci), n, -sh.amp*2/3, sh.amp*2/3)
				c.gamma = harness.GenerateRandomFloats(int64(13000+ci), sh.dim, -0.5, 0.5)
				cases = append(cases, c)
				inputs[fmt.Sprintf("a%d", id)] = torchref.T(c.a, sh.rows, sh.dim)
				inputs[fmt.Sprintf("b%d", id)] = torchref.T(c.b, sh.rows, sh.dim)
				inputs[fmt.Sprintf("g%d", id)] = torchref.T(c.gamma, sh.dim)
				meta = append(meta, map[string]any{"gemma": v.gemma, "scale": float64(v.scale)})
			}
		}
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
out = {}
for i, c in enumerate(p["cases"]):
    a = torch.tensor(ins["a%d" % i], dtype=torch.float32)
    b = torch.tensor(ins["b%d" % i], dtype=torch.float32)
    g = torch.tensor(ins["g%d" % i], dtype=torch.float32)
    hid = a + float(c["scale"]) * b
    rms = torch.rsqrt(hid.pow(2).mean(-1, keepdim=True) + float(p["eps"]))
    w = (1.0 + g) if c["gemma"] else g
    out["hidden%d" % i] = hid
    out["y%d" % i] = hid * rms * w
protocol.save(**out)
`, map[string]any{"eps": float64(eps), "cases": meta}, inputs)

		for id, c := range cases {
			v := variants[c.v]
			t.Run(fmt.Sprintf("%s/%s", v.name, c.name), func(t *testing.T) {
				rows, dim := c.rows, c.dim
				n := rows * dim
				offA, offB, offNorm, offGamma := 0, n, 2*n, 3*n
				offHidden := offA
				pool := make([]float32, 0, 5*n+dim)
				pool = append(pool, c.a...)
				pool = append(pool, c.b...)
				pool = append(pool, make([]float32, n)...)
				pool = append(pool, c.gamma...)
				if !v.inPlace {
					offHidden = 3*n + dim
					pool = append(pool, make([]float32, n)...)
				}
				require.LessOrEqual(t, offHidden+n, len(pool), "fixture sized for the kernel reads and writes")

				prog, err := gprogram.NewProgramBuilder().
					ResidualAdd(uint64(offA), uint64(offB), uint64(offHidden), n, v.scale).
					RMSNormBatched(uint64(offHidden), uint64(offGamma), uint64(offNorm), dim, eps,
						v.normType|gprogram.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT, rows).
					Build()
				require.NoError(t, err)

				// 1 dispatch: ResidualAdd + RMSNorm fused into add_rmsnorm_kernel.
				out := runNormProgram(t, h, prog, pool, nil, 1)
				assertClose(t, out[offHidden:offHidden+n], ref[fmt.Sprintf("hidden%d", id)].Data, 1e-5, "fused residual stream")
				assertClose(t, out[offNorm:offNorm+n], ref[fmt.Sprintf("y%d", id)].Data, 2e-5, "fused rmsnorm output")
			})
		}
	})
}

func TestQKNorm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("ICBCompilerQKNormBatchedGrid", func(t *testing.T) {
		const (
			batch      = 8
			realHeads  = 8
			headDim    = 32
			totalHeads = batch * realHeads
		)

		h := harness.New(t)
		defer h.Close()

		qIn := harness.GenerateRandomFloats(9601, totalHeads*headDim, -2, 2)
		kIn := harness.GenerateRandomFloats(9602, totalHeads*headDim, -2, 2)
		wQNorm := harness.GenerateRandomFloats(9603, headDim, -1, 1)
		wKNorm := harness.GenerateRandomFloats(9604, headDim, -1, 1)

		offWQNorm := int64(0)
		offWKNorm := fixtures.AlignUp256(offWQNorm + int64(headDim)*4)
		weightsBuf := make([]byte, offWKNorm+int64(headDim)*4)
		copy(weightsBuf[offWQNorm:], unsafe.Slice((*byte)(unsafe.Pointer(&wQNorm[0])), headDim*4))
		copy(weightsBuf[offWKNorm:], unsafe.Slice((*byte)(unsafe.Pointer(&wKNorm[0])), headDim*4))
		dWeights := h.AllocAndUploadBytes(t, weightsBuf)
		defer h.Driver.Free(dWeights)

		offQ := uint64(0)
		offK := offQ + uint64(totalHeads*headDim)
		actBuf, err := h.Driver.Alloc(int64(offK+uint64(totalHeads*headDim)) * 4)
		require.NoError(t, err)
		defer h.Driver.Free(actBuf)
		require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offQ)*4, int64(len(qIn))*4), unsafe.Slice((*byte)(unsafe.Pointer(&qIn[0])), len(qIn)*4)))
		require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offK)*4, int64(len(kIn))*4), unsafe.Slice((*byte)(unsafe.Pointer(&kIn[0])), len(kIn)*4)))

		kb := gprogram.NewProgramBuilder()

		kb.QKVNorm(offQ, offK, 0, uint64(offWQNorm), uint64(offWKNorm), totalHeads, totalHeads, headDim, 1e-6, 1)
		prog, err := kb.Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{
			ActPool: actBuf, Weights: dWeights,
		})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotQ := h.DownloadFloats(t, actBuf.Offset(int64(offQ)*4, int64(totalHeads*headDim)*4), totalHeads*headDim)
		gotK := h.DownloadFloats(t, actBuf.Offset(int64(offK)*4, int64(totalHeads*headDim)*4), totalHeads*headDim)
		require.True(t, allFinite(gotQ), "QKNorm batched Q NaN/Inf: %v", gotQ[:8])
		require.True(t, allFinite(gotK), "QKNorm batched K NaN/Inf: %v", gotK[:8])

		normRow := func(row, w []float32) []float32 {
			var sumSq float64
			for _, v := range row {
				sumSq += float64(v) * float64(v)
			}
			invScale := 1.0 / math.Sqrt(sumSq/float64(len(row))+1e-6)
			out := make([]float32, len(row))
			for i, v := range row {
				out[i] = float32((float64(v) * invScale) * float64(w[i]))
			}
			return out
		}
		for head := 0; head < totalHeads; head++ {
			wantQ := normRow(qIn[head*headDim:(head+1)*headDim], wQNorm)
			wantK := normRow(kIn[head*headDim:(head+1)*headDim], wKNorm)
			for i := 0; i < headDim; i++ {
				assert.InDeltaf(t, wantQ[i], gotQ[head*headDim+i], 1e-3, "Q head %d elem %d", head, i)
				assert.InDeltaf(t, wantK[i], gotK[head*headDim+i], 1e-3, "K head %d elem %d", head, i)
			}
		}
	})

	t.Run("Metal_QKVNormV", func(t *testing.T) {
		const nHeads, nKVHeads, headDim = 2, 2, 64
		eps := float32(1e-6)
		qDim, kvDim := nHeads*headDim, nKVHeads*headDim

		qn := harness.GenerateRandomFloats(1801, headDim, 0.5, 1.5)
		kn := harness.GenerateRandomFloats(1802, headDim, 0.5, 1.5)

		vIn := make([]float32, kvDim)
		for i := 0; i < headDim; i++ {
			vIn[i] = harness.GenerateRandomFloats(1803, headDim, -1, 1)[i]
			vIn[headDim+i] = harness.GenerateRandomFloats(1804, headDim, -8, 8)[i]
		}

		offQ := uint64(0)
		offK := uint64(qDim)
		offV := offK + uint64(kvDim)
		totalAct := int(offV) + kvDim
		twb := totalAct + 64

		var wpool []byte
		f32b := func(f []float32) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4) }
		offQN := uint64(len(wpool))
		wpool = append(wpool, f32b(qn)...)
		offKN := uint64(len(wpool))
		wpool = append(wpool, f32b(kn)...)
		dW := h.AllocAndUploadBytes(t, wpool)
		defer h.Driver.Free(dW)

		run := func(withV bool) []float32 {
			r := gengine.NewVMRunner(h.Driver, h.MathEng)
			defer r.Close()
			kb := gprogram.NewProgramBuilder()
			if withV {
				kb.QKVNorm(offQ, offK, offV, offQN, offKN, nHeads, nKVHeads, headDim, eps, 0x100|1)
			} else {
				kb.QKNorm(offQ, offK, offQN, offKN, nHeads, nKVHeads, headDim, eps, 0x100|1)
			}
			prog, err := kb.Build()
			require.NoError(t, err)
			require.NoError(t, r.EnsureBuffers(twb))
			uploadAct(t, h, r, offQ, harness.GenerateRandomFloats(1805, qDim, -1, 1))
			uploadAct(t, h, r, offK, harness.GenerateRandomFloats(1806, kvDim, -1, 1))
			uploadAct(t, h, r, offV, vIn)
			st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
			st.Pad[0] = uint32(totalAct)
			require.NoError(t, r.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{Weights: dW}))
			_ = h.Driver.CommitDeferred(h.Ctx.Stream)
			h.Synchronize(t)
			return downloadAct(t, h, r, offV, kvDim)
		}

		headRMS := func(v []float32, head int) float64 {
			var s float64
			for i := 0; i < headDim; i++ {
				x := float64(v[head*headDim+i])
				s += x * x
			}
			return math.Sqrt(s / float64(headDim))
		}

		noV := run(false)
		for i := range noV {
			assert.InDeltaf(t, vIn[i], noV[i], 1e-5, "plain QKNorm must not touch V[%d]", i)
		}

		withV := run(true)
		require.True(t, allFinite(withV))
		assert.InDelta(t, 1.0, headRMS(withV, 0), 1e-3, "V head 0 not unit-RMS after QKVNorm")
		assert.InDelta(t, 1.0, headRMS(withV, 1), 1e-3, "V head 1 not unit-RMS after QKVNorm")

		for head := 0; head < nKVHeads; head++ {
			a := withV[head*headDim : head*headDim+headDim]
			b := vIn[head*headDim : head*headDim+headDim]
			harness.AssertCosineSimilarity(t, a, b, 0.99999)
		}
	})

	t.Run("Metal_BatchedQKNormAllHeads", func(t *testing.T) {
		const (
			batch    = 5
			perQ     = 8
			perKV    = 2
			headDim  = 64
			nHeads   = batch * perQ
			nKVHeads = batch * perKV
		)
		eps := float32(1e-6)
		qDim, kvDim := nHeads*headDim, nKVHeads*headDim

		qn := harness.GenerateRandomFloats(4101, headDim, 0.98, 1.02)
		kn := harness.GenerateRandomFloats(4102, headDim, 0.98, 1.02)

		var wpool []byte
		f32b := func(f []float32) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4) }
		offQN := uint64(len(wpool))
		wpool = append(wpool, f32b(qn)...)
		offKN := uint64(len(wpool))
		wpool = append(wpool, f32b(kn)...)
		dW := h.AllocAndUploadBytes(t, wpool)
		defer h.Driver.Free(dW)

		offQ := uint64(0)
		offK := uint64(qDim)
		offV := offK + uint64(kvDim)
		totalAct := int(offV) + kvDim
		twb := totalAct + 64

		qIn := make([]float32, qDim)
		kIn := make([]float32, kvDim)
		vIn := make([]float32, kvDim)
		for hh := 0; hh < nHeads; hh++ {
			amp := float32(0.3 + float64(hh))
			src := harness.GenerateRandomFloats(int64(4200+hh), headDim, -1, 1)
			for i := 0; i < headDim; i++ {
				qIn[hh*headDim+i] = src[i] * amp
			}
		}
		for hh := 0; hh < nKVHeads; hh++ {
			amp := float32(0.5 + float64(hh))
			sk := harness.GenerateRandomFloats(int64(4300+hh), headDim, -1, 1)
			sv := harness.GenerateRandomFloats(int64(4400+hh), headDim, -1, 1)
			for i := 0; i < headDim; i++ {
				kIn[hh*headDim+i] = sk[i] * amp
				vIn[hh*headDim+i] = sv[i] * amp
			}
		}

		r := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer r.Close()
		kb := gprogram.NewProgramBuilder()
		kb.QKVNorm(offQ, offK, offV, offQN, offKN, nHeads, nKVHeads, headDim, eps, 0x100|1)
		prog, err := kb.Build()
		require.NoError(t, err)
		require.NoError(t, r.EnsureBuffers(twb))
		uploadAct(t, h, r, offQ, qIn)
		uploadAct(t, h, r, offK, kIn)
		uploadAct(t, h, r, offV, vIn)

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: batch}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, r.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{Weights: dW}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		gotQ := downloadAct(t, h, r, offQ, qDim)
		gotK := downloadAct(t, h, r, offK, kvDim)
		gotV := downloadAct(t, h, r, offV, kvDim)
		require.True(t, allFinite(gotQ) && allFinite(gotK) && allFinite(gotV))

		headRMS := func(v []float32, head int) float64 {
			var s float64
			for i := 0; i < headDim; i++ {
				x := float64(v[head*headDim+i])
				s += x * x
			}
			return math.Sqrt(s / float64(headDim))
		}
		for hh := 0; hh < nHeads; hh++ {
			assert.InDeltaf(t, 1.0, headRMS(gotQ, hh), 0.05, "Q head %d (batch pos %d) not RMS-normed", hh, hh/perQ)
		}
		for hh := 0; hh < nKVHeads; hh++ {
			assert.InDeltaf(t, 1.0, headRMS(gotK, hh), 0.05, "K head %d (batch pos %d) not RMS-normed", hh, hh/perKV)
			assert.InDeltaf(t, 1.0, headRMS(gotV, hh), 0.05, "V head %d (batch pos %d) not unit-RMS", hh, hh/perKV)
		}
	})

	t.Run("TorchQKNormICB", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		variants := []struct {
			name     string
			normType int
			gemma    bool
		}{{"gemma", 0, true}, {"standard", 1, false}}
		type qkCase struct {
			batch, heads, kvHeads, headDim int
			withV                          bool
			amp                            float32
		}
		shapes := []qkCase{
			{1, 8, 2, 64, true, 2},
			{1, 16, 4, 128, false, 2},
			{3, 8, 2, 256, true, 2},
			{192, 8, 2, 128, true, 2},
			{40, 32, 8, 80, false, 2},
			{2, 8, 2, 64, true, 1e-3}, // eps-dominated
		}
		const eps = float32(1e-6)

		type qkRun struct {
			qkCase
			v                int
			q, k, vv, wq, wk []float32
		}
		var runs []qkRun
		inputs := map[string]torchref.Tensor{}
		var meta []map[string]any
		for vi, v := range variants {
			for si, c := range shapes {
				id := len(runs)
				nQ, nK, hd := c.batch*c.heads, c.batch*c.kvHeads, c.headDim
				r := qkRun{qkCase: c, v: vi}
				r.q = harness.GenerateRandomFloats(int64(20000+nQ+si), nQ*hd, -c.amp, c.amp)
				r.k = harness.GenerateRandomFloats(int64(21000+nK+si), nK*hd, -c.amp, c.amp)
				r.vv = harness.GenerateRandomFloats(int64(22000+nK+si), nK*hd, -c.amp, c.amp)
				r.wq = harness.GenerateRandomFloats(int64(23001+si), hd, -0.5, 0.5)
				r.wk = harness.GenerateRandomFloats(int64(23101+si), hd, -0.5, 0.5)
				runs = append(runs, r)
				inputs[fmt.Sprintf("q%d", id)] = torchref.T(r.q, nQ, hd)
				inputs[fmt.Sprintf("k%d", id)] = torchref.T(r.k, nK, hd)
				inputs[fmt.Sprintf("v%d", id)] = torchref.T(r.vv, nK, hd)
				inputs[fmt.Sprintf("wq%d", id)] = torchref.T(r.wq, hd)
				inputs[fmt.Sprintf("wk%d", id)] = torchref.T(r.wk, hd)
				meta = append(meta, map[string]any{"gemma": v.gemma})
			}
		}
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
def inv(x): return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(p["eps"]))
def rn(x, w, gemma): return x * inv(x) * ((1.0 + w) if gemma else w)
out = {}
for i, c in enumerate(p["cases"]):
    f = lambda n: torch.tensor(ins["%s%d" % (n, i)], dtype=torch.float32)
    q, k, v, wq, wk = f("q"), f("k"), f("v"), f("wq"), f("wk")
    out["q%d" % i] = rn(q, wq, c["gemma"])
    out["k%d" % i] = rn(k, wk, c["gemma"])
    out["v%d" % i] = v * inv(v)
protocol.save(**out)
`, map[string]any{"eps": float64(eps), "cases": meta}, inputs)

		for id, r := range runs {
			v := variants[r.v]
			t.Run(fmt.Sprintf("%s/b%d_h%d_kv%d_d%d_v%v_amp%g", v.name, r.batch, r.heads, r.kvHeads, r.headDim, r.withV, r.amp), func(t *testing.T) {
				nQ, nK, hd := r.batch*r.heads, r.batch*r.kvHeads, r.headDim

				offWQ := int64(0)
				offWK := fixtures.AlignUp256(offWQ + int64(hd)*4)
				wbuf := make([]byte, offWK+int64(hd)*4)
				copy(wbuf[offWQ:], unsafe.Slice((*byte)(unsafe.Pointer(&r.wq[0])), hd*4))
				copy(wbuf[offWK:], unsafe.Slice((*byte)(unsafe.Pointer(&r.wk[0])), hd*4))
				dW := h.AllocAndUploadBytes(t, wbuf)
				defer func() { _ = h.Driver.Free(dW) }()

				offQ := 0
				offK := offQ + nQ*hd
				offV := offK + nK*hd
				pool := make([]float32, 0, nQ*hd+2*nK*hd)
				pool = append(pool, r.q...)
				pool = append(pool, r.k...)
				pool = append(pool, r.vv...)
				require.Equal(t, nQ*hd+2*nK*hd, len(pool), "fixture sized for the kernel reads and writes")

				vOff := uint64(0)
				if r.withV {
					vOff = uint64(offV)
				}
				prog, err := gprogram.NewProgramBuilder().
					QKVNorm(uint64(offQ), uint64(offK), vOff, uint64(offWQ), uint64(offWK), nQ, nK, hd, eps, v.normType).
					Build()
				require.NoError(t, err)

				out := runNormProgram(t, h, prog, pool, dW, 1)
				assertClose(t, out[offQ:offQ+nQ*hd], ref[fmt.Sprintf("q%d", id)].Data, 2e-5, "qknorm Q")
				assertClose(t, out[offK:offK+nK*hd], ref[fmt.Sprintf("k%d", id)].Data, 2e-5, "qknorm K")
				if r.withV {
					assertClose(t, out[offV:offV+nK*hd], ref[fmt.Sprintf("v%d", id)].Data, 2e-5, "qknorm V (unit scale)")
				} else {
					assertClose(t, out[offV:offV+nK*hd], r.vv, 0, "V untouched without V offset")
				}
			})
		}
	})

	t.Run("QKNorm_Standard", func(t *testing.T) {
		nHeads := 8
		nKVHeads := 2
		headDim := 256
		eps := float32(1e-6)

		totalQ := nHeads * headDim
		totalKV := nKVHeads * headDim

		q := harness.GenerateRandomFloats(6001, totalQ, -2.0, 2.0)
		k := harness.GenerateRandomFloats(6002, totalKV, -2.0, 2.0)
		wQNorm := harness.GenerateRandomFloats(6003, headDim, 0.5, 1.5)
		wKNorm := harness.GenerateRandomFloats(6004, headDim, 0.5, 1.5)

		pyScript := fmt.Sprintf(`
q = q_data.view(%d, %d).clone()
k = k_data.view(%d, %d).clone()
wq = wq_data
wk = wk_data
for h in range(%d):
    q[h] = q[h] * torch.rsqrt(q[h].pow(2).mean(-1, keepdim=True) + %e) * wq
for h in range(%d):
    k[h] = k[h] * torch.rsqrt(k[h].pow(2).mean(-1, keepdim=True) + %e) * wk
res_q = q.view(-1).numpy()
res_k = k.view(-1).numpy()
result = np.concatenate([res_q, res_k])
`, nHeads, headDim, nKVHeads, headDim, nHeads, eps, nKVHeads, eps)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"q_data": q, "k_data": k, "wq_data": wQNorm, "wk_data": wKNorm})

		offQ := uint64(0)
		offK := uint64(totalQ)
		totalAct := totalQ + totalKV
		twb := totalAct + 64

		weightsInit := append(append([]float32{}, wQNorm...), wKNorm...)
		dWeightsPool := h.AllocAndUploadFloats(t, weightsInit)
		defer h.Driver.Free(dWeightsPool)
		offQN := uint64(0)
		offKN := uint64(headDim * 4)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()
		builder := gprogram.NewProgramBuilder()
		builder.QKNorm(offQ, offK, offQN, offKN, nHeads, nKVHeads, headDim, eps, 1)
		prog, errProg := builder.Build()
		require.NoError(t, errProg)
		require.NoError(t, runner.EnsureBuffers(twb))
		uploadAct(t, h, runner, offQ, q)
		uploadAct(t, h, runner, offK, k)

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{Weights: dWeightsPool}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		actualQ := downloadAct(t, h, runner, offQ, totalQ)
		actualK := downloadAct(t, h, runner, offK, totalKV)
		actualMerged := append(actualQ, actualK...)

		harness.AssertCosineSimilarity(t, actualMerged, refOut, 0.999999)
		for i := 0; i < len(refOut); i++ {
			assert.InDelta(t, refOut[i], actualMerged[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("QKNorm_Gemma", func(t *testing.T) {
		nHeads := 8
		nKVHeads := 2
		headDim := 256
		eps := float32(1e-6)

		totalQ := nHeads * headDim
		totalKV := nKVHeads * headDim

		q := harness.GenerateRandomFloats(7001, totalQ, -2.0, 2.0)
		k := harness.GenerateRandomFloats(7002, totalKV, -2.0, 2.0)
		wQNorm := harness.GenerateRandomFloats(7003, headDim, -0.5, 0.5)
		wKNorm := harness.GenerateRandomFloats(7004, headDim, -0.5, 0.5)

		pyScript := fmt.Sprintf(`
q = q_data.view(%d, %d).clone()
k = k_data.view(%d, %d).clone()
wq = wq_data
wk = wk_data
for h in range(%d):
    q[h] = q[h] * torch.rsqrt(q[h].pow(2).mean(-1, keepdim=True) + %e) * (1.0 + wq)
for h in range(%d):
    k[h] = k[h] * torch.rsqrt(k[h].pow(2).mean(-1, keepdim=True) + %e) * (1.0 + wk)
res_q = q.view(-1).numpy()
res_k = k.view(-1).numpy()
result = np.concatenate([res_q, res_k])
`, nHeads, headDim, nKVHeads, headDim, nHeads, eps, nKVHeads, eps)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"q_data": q, "k_data": k, "wq_data": wQNorm, "wk_data": wKNorm})

		offQ := uint64(0)
		offK := uint64(totalQ)
		totalAct := totalQ + totalKV
		twb := totalAct + 64

		weightsInit := append(append([]float32{}, wQNorm...), wKNorm...)
		dWeightsPool := h.AllocAndUploadFloats(t, weightsInit)
		defer h.Driver.Free(dWeightsPool)
		offQN := uint64(0)
		offKN := uint64(headDim * 4)

		runner := gengine.NewVMRunner(h.Driver, h.MathEng)
		defer runner.Close()
		builder := gprogram.NewProgramBuilder()
		builder.QKNorm(offQ, offK, offQN, offKN, nHeads, nKVHeads, headDim, eps, 0)
		prog, errProg := builder.Build()
		require.NoError(t, errProg)
		require.NoError(t, runner.EnsureBuffers(twb))
		uploadAct(t, h, runner, offQ, q)
		uploadAct(t, h, runner, offK, k)

		st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
		st.Pad[0] = uint32(totalAct)
		require.NoError(t, runner.ExecutePlanned(h.Ctx, prog, st, twb, gengine.VMBuffers{Weights: dWeightsPool}))
		_ = h.Driver.CommitDeferred(h.Ctx.Stream)
		h.Synchronize(t)

		actualQ := downloadAct(t, h, runner, offQ, totalQ)
		actualK := downloadAct(t, h, runner, offK, totalKV)
		actualMerged := append(actualQ, actualK...)

		harness.AssertCosineSimilarity(t, actualMerged, refOut, 0.999999)
		for i := 0; i < len(refOut); i++ {
			assert.InDelta(t, refOut[i], actualMerged[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})
}

func TestRMSNormWide(t *testing.T) {
	t.Run("RMSNormWideICB_MatchesOracle", func(t *testing.T) {
		cases := []struct {
			name      string
			residual  bool
			normType  uint32
			nilWeight bool
		}{
			{"plain_gemma", false, 0, false},
			{"plain_standard", false, 1, false},
			{"plain_nilweight", false, 1, true},
			{"residual_gemma", true, 0, false},
			{"residual_standard", true, 1, false},
		}
		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				got, oracle := runRMSNormICB(t, c.residual, c.normType, c.nilWeight)
				d := maxAbsDiffF32(got, oracle)
				t.Logf("max|diff| vs float64 oracle = %.3e", d)

				if d > 1e-3 {
					assert.Failf(t, "failed", "ICB rmsnorm_kernel diverges from float64 oracle: max|diff|=%.3e", d)
				}
			})
		}
	})

	t.Run("TorchRMSNormWide_RowsDimsSweep", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		variants := []struct {
			name     string
			normType uint32
			gemma    bool
		}{{"gemma", 0, true}, {"standard", 1, false}}
		const eps = float32(1e-6)

		type sweepCase struct {
			normCase
			v        int
			x, gamma []float32
		}
		var cases []sweepCase
		inputs := map[string]torchref.Tensor{}
		var meta []map[string]any
		for vi, v := range variants {
			for ci, sh := range normSweep {
				n := sh.rows * sh.dim
				id := len(cases)
				c := sweepCase{normCase: sh, v: vi}
				c.x = harness.GenerateRandomFloats(int64(17000+sh.rows+ci), n, -sh.amp, sh.amp)
				c.gamma = harness.GenerateRandomFloats(int64(18000+sh.dim+ci), sh.dim, -0.5, 0.5)
				cases = append(cases, c)
				inputs[fmt.Sprintf("x%d", id)] = torchref.T(c.x, sh.rows, sh.dim)
				inputs[fmt.Sprintf("g%d", id)] = torchref.T(c.gamma, sh.dim)
				meta = append(meta, map[string]any{"gemma": v.gemma})
			}
		}
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
out = {}
for i, c in enumerate(p["cases"]):
    x = torch.tensor(ins["x%d" % i], dtype=torch.float32)
    g = torch.tensor(ins["g%d" % i], dtype=torch.float32)
    rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(p["eps"]))
    w = (1.0 + g) if c["gemma"] else g
    out["y%d" % i] = x * rms * w
protocol.save(**out)
`, map[string]any{"eps": float64(eps), "cases": meta}, inputs)

		for id, c := range cases {
			v := variants[c.v]
			t.Run(fmt.Sprintf("%s/%s", v.name, c.name), func(t *testing.T) {
				rows, dim := c.rows, c.dim
				n := rows * dim
				offX, offOut, offGamma := 0, n, 2*n
				pool := make([]float32, 0, 2*n+dim)
				pool = append(pool, c.x...)
				pool = append(pool, make([]float32, n)...)
				pool = append(pool, c.gamma...)
				require.Equal(t, 2*n+dim, len(pool), "fixture sized for the kernel reads and writes")

				prog, err := gprogram.NewProgramBuilder().
					RMSNormBatched(uint64(offX), uint64(offGamma), uint64(offOut), dim, eps,
						v.normType|gprogram.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT, rows).
					Build()
				require.NoError(t, err)

				out := runNormProgram(t, h, prog, pool, nil, 1)
				assertClose(t, out[offOut:offOut+n], ref[fmt.Sprintf("y%d", id)].Data, 2e-5, "rmsnorm sweep")
			})
		}
	})

	t.Run("TorchRMSNormBatched_WideKernel", func(t *testing.T) {
		env := torchref.Shared(t)

		for _, rows := range []int{1, 4, 33, 192} {
			t.Run(fmt.Sprintf("rows_%d", rows), func(t *testing.T) {
				h := harness.New(t)
				defer h.Close()

				const dim = 3584
				x := harness.GenerateRandomFloats(int64(9401+rows), rows*dim, -3, 3)
				gamma := harness.GenerateRandomFloats(9402, dim, -0.5, 0.5)

				ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
g = torch.tensor(ins["gamma"], dtype=torch.float32)
eps = float(p["eps"])
rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
protocol.save(y=(x * rms) * g)
`, map[string]any{"eps": 1e-6},
					map[string]torchref.Tensor{
						"x":     torchref.T(x, rows, dim),
						"gamma": torchref.T(gamma, dim),
					})

				offX := uint64(0)
				offG := offX + uint64(rows*dim)
				offOut := offG + uint64(dim)
				total := offOut + uint64(rows*dim)

				actBuf, err := h.Driver.Alloc(int64(total) * 4)
				require.NoError(t, err)
				defer h.Driver.Free(actBuf)
				require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offX)*4, int64(len(x))*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*4)))
				require.NoError(t, h.Driver.MemcpyH2D(actBuf.Offset(int64(offG)*4, int64(len(gamma))*4),
					unsafe.Slice((*byte)(unsafe.Pointer(&gamma[0])), len(gamma)*4)))

				kb := gprogram.NewProgramBuilder()

				kb.RMSNormBatched(offX, offG, offOut, dim, 1e-6, 1|gprogram.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT, rows)
				prog, err := kb.Build()
				require.NoError(t, err)

				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, gcompile.PlannedBuffers{ActPool: actBuf})
				require.NoError(t, err)
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)

				got := h.DownloadFloats(t, actBuf.Offset(int64(offOut)*4, int64(rows*dim)*4), rows*dim)
				assertClose(t, got, ref["y"].Data, 2e-5, fmt.Sprintf("RMSNormBatched rows=%d", rows))
			})
		}
	})
}

func TestRMSNorm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("StandardRMSNorm", func(t *testing.T) {
		batchSeq := 4
		hiddenDim := 2560
		eps := float32(1e-6)
		total := batchSeq * hiddenDim

		in := harness.GenerateRandomFloats(1001, total, -2.0, 2.0)
		gamma := harness.GenerateRandomFloats(1002, hiddenDim, 0.5, 1.5)

		dIn := h.AllocAndUploadFloats(t, in)
		dGamma := h.AllocAndUploadFloats(t, gamma)
		dOut := h.AllocDevice(t, int64(total*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dGamma)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_data.view(%d, %d).clone()
g = gamma_data
for _ in range(%d):
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + %e) * g
result = x.view(-1).numpy()
`, batchSeq, hiddenDim, numIters, eps)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_data": in, "gamma_data": gamma})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.RMSNorm(h.Ctx, curIn, dGamma, curOut, batchSeq, hiddenDim, eps)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, total)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < total; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("GemmaRMSNorm", func(t *testing.T) {
		batchSeq := 4
		hiddenDim := 2560
		eps := float32(1e-6)
		total := batchSeq * hiddenDim

		in := harness.GenerateRandomFloats(2001, total, -2.0, 2.0)
		gamma := harness.GenerateRandomFloats(2002, hiddenDim, -0.5, 0.5)

		dIn := h.AllocAndUploadFloats(t, in)
		dGamma := h.AllocAndUploadFloats(t, gamma)
		dOut := h.AllocDevice(t, int64(total*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dGamma)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_data.view(%d, %d).clone()
g = gamma_data
for _ in range(%d):
    variance = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(variance + %e) * (1.0 + g)
result = x.view(-1).numpy()
`, batchSeq, hiddenDim, numIters, eps)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_data": in, "gamma_data": gamma})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.RMSNorm(h.Ctx, curIn, dGamma, curOut, batchSeq, hiddenDim, eps, backend.NORM_TYPE_GEMMA)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, total)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < total; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchRMSNorm_LayerType", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		shapes := []struct{ rows, dim int }{{1, 576}, {3, 2560}, {2, 301}}
		const eps = float32(1e-6)
		xs := make([][]float32, len(shapes))
		gs := make([][]float32, len(shapes))
		inputs := map[string]torchref.Tensor{}
		for i, sh := range shapes {
			xs[i] = harness.GenerateRandomFloats(int64(19000+sh.dim), sh.rows*sh.dim, -1, 5)
			gs[i] = harness.GenerateRandomFloats(int64(19100+sh.dim), sh.dim, -0.5, 0.5)
			inputs[fmt.Sprintf("x%d", i)] = torchref.T(xs[i], sh.rows, sh.dim)
			inputs[fmt.Sprintf("g%d", i)] = torchref.T(gs[i], sh.dim)
		}
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
out = {}
for i in range(int(p["n"])):
    x = torch.tensor(ins["x%d" % i], dtype=torch.float32)
    g = torch.tensor(ins["g%d" % i], dtype=torch.float32)
    rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(p["eps"]))
    out["y%d" % i] = x * rms * g
protocol.save(**out)
`, map[string]any{"eps": float64(eps), "n": len(shapes)}, inputs)

		for i, sh := range shapes {
			t.Run(fmt.Sprintf("%dx%d", sh.rows, sh.dim), func(t *testing.T) {
				n := sh.rows * sh.dim
				dX := h.AllocAndUploadFloats(t, xs[i])
				dG := h.AllocAndUploadFloats(t, gs[i])
				dO := h.AllocDevice(t, int64(n*4))
				defer func() {
					_ = h.Driver.Free(dX)
					_ = h.Driver.Free(dG)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.RMSNorm(h.Ctx, dX, dG, dO, sh.rows, sh.dim, eps, backend.NORM_TYPE_LAYER))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, n), ref[fmt.Sprintf("y%d", i)].Data, 2e-5, "RMSNorm NORM_TYPE_LAYER")
			})
		}
	})

	t.Run("TorchRMSNorm", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name     string
			normType int
			gemma    bool
		}{
			{"gemma_1_plus_gamma", 0, true},
			{"standard_gamma", 1, false},
		}

		shapes := []struct {
			rows, dim int
		}{{1, 2560}, {4, 2560}, {3, 300}}

		for _, c := range cases {
			for _, sh := range shapes {
				t.Run(c.name, func(t *testing.T) {
					x := harness.GenerateRandomFloats(9001, sh.rows*sh.dim, -3, 3)
					gamma := harness.GenerateRandomFloats(9002, sh.dim, -0.5, 0.5)

					ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
g = torch.tensor(ins["gamma"], dtype=torch.float32)
eps = float(p["eps"])
rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
scale = (1.0 + g) if p["gemma"] else g
protocol.save(y=(x * rms) * scale)
`, map[string]any{"eps": 1e-6, "gemma": c.gemma},
						map[string]torchref.Tensor{
							"x":     torchref.T(x, sh.rows, sh.dim),
							"gamma": torchref.T(gamma, sh.dim),
						})

					dX := h.AllocAndUploadFloats(t, x)
					dG := h.AllocAndUploadFloats(t, gamma)
					dO := h.AllocDevice(t, int64(len(x)*4))
					defer func() {
						_ = h.Driver.Free(dX)
						_ = h.Driver.Free(dG)
						_ = h.Driver.Free(dO)
					}()

					require.NoError(t, h.MathEng.RMSNorm(h.Ctx, dX, dG, dO,
						sh.rows, sh.dim, 1e-6, backend.NormType(c.normType)))
					h.Synchronize(t)

					assertClose(t, h.DownloadFloats(t, dO, len(x)), ref["y"].Data, 2e-5,
						"RMSNorm "+c.name)
				})
			}
		}
	})
}

func TestLayerNorm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20
	env := torchref.Shared(t)

	t.Run("LayerNorm", func(t *testing.T) {
		batchSeq := 4
		hiddenDim := 2560
		eps := float32(1e-5)
		total := batchSeq * hiddenDim

		in := harness.GenerateRandomFloats(4001, total, -2.0, 2.0)
		gamma := harness.GenerateRandomFloats(4002, hiddenDim, 0.8, 1.2)
		beta := harness.GenerateRandomFloats(4003, hiddenDim, -0.2, 0.2)

		dIn := h.AllocAndUploadFloats(t, in)
		dGamma := h.AllocAndUploadFloats(t, gamma)
		dBeta := h.AllocAndUploadFloats(t, beta)
		dOut := h.AllocDevice(t, int64(total*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dGamma)
			_ = h.Driver.Free(dBeta)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_data.view(%d, %d).clone()
g = gamma_data
b = beta_data
for _ in range(%d):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    x = (x - mean) * torch.rsqrt(var + %e) * g + b
result = x.view(-1).numpy()
`, batchSeq, hiddenDim, numIters, eps)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_data": in, "gamma_data": gamma, "beta_data": beta})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.LayerNorm(h.Ctx, curIn, dGamma, dBeta, curOut, batchSeq, hiddenDim, eps)
			require.NoError(t, err)
			curIn, curOut = curOut, curIn
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curIn, total)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < total; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchLayerNorm", func(t *testing.T) {
		// fill produces the input for a case; nil means uniform(-4,4).
		cases := []struct {
			name      string
			rows, dim int
			fill      func(seed int64, rows, dim int) []float32
		}{
			{name: "rows1_dim1", rows: 1, dim: 1},
			{name: "rows1_dim17", rows: 1, dim: 17},
			{name: "rows3_dim64", rows: 3, dim: 64},
			{name: "rows1_dim300", rows: 1, dim: 300},
			{name: "rows5_dim768", rows: 5, dim: 768},
			{name: "rows2_dim1023", rows: 2, dim: 1023},
			{name: "rows1_dim1024", rows: 1, dim: 1024},
			{name: "rows4_dim2560", rows: 4, dim: 2560},
			{name: "rows2_dim4096", rows: 2, dim: 4096},
			{name: "rows17_dim384", rows: 17, dim: 384},
			{name: "lowvar_rows4_dim300", rows: 4, dim: 300, fill: func(seed int64, rows, dim int) []float32 {
				x := harness.GenerateRandomFloats(seed, rows*dim, -4, 4)
				for i := range x {
					x[i] *= 1e-2 // variance ~5e-4, eps=1e-5 is a ~2% effect
				}
				return x
			}},
			{name: "lowvar_rows3_dim17", rows: 3, dim: 17, fill: func(seed int64, rows, dim int) []float32 {
				x := harness.GenerateRandomFloats(seed, rows*dim, -4, 4)
				for i := range x {
					x[i] *= 1e-2
				}
				return x
			}},
			{name: "constant_and_near_constant_rows", rows: 3, dim: 64, fill: func(seed int64, rows, dim int) []float32 {
				// Row 0 constant 2.0 (variance 0, output equals beta), row 1 constant 0.5, row 2 is 1.0 plus a 1e-2 perturbation (eps dominates).
				x := make([]float32, rows*dim)
				noise := harness.GenerateRandomFloats(seed, dim, -1e-2, 1e-2)
				for d := 0; d < dim; d++ {
					x[d] = 2.0
					x[dim+d] = 0.5
					x[2*dim+d] = 1.0 + noise[d]
				}
				return x
			}},
			{name: "large_mean_offset_rows3_dim1024", rows: 3, dim: 1024, fill: func(seed int64, rows, dim int) []float32 {
				x := harness.GenerateRandomFloats(seed, rows*dim, -4, 4)
				for i := range x {
					x[i] += 50
				}
				return x
			}},
		}
		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				sh := c
				n := sh.rows * sh.dim
				seed := int64(9500 + 10*i)
				var x []float32
				if sh.fill != nil {
					x = sh.fill(seed, sh.rows, sh.dim)
				} else {
					x = harness.GenerateRandomFloats(seed, n, -4, 4)
				}
				require.Len(t, x, n)
				gamma := harness.GenerateRandomFloats(seed+1, sh.dim, 0.5, 1.5)
				beta := harness.GenerateRandomFloats(seed+2, sh.dim, -0.5, 0.5)
				ref := env.Run(t, `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
f = lambda k: torch.tensor(ins[k], dtype=torch.float32)
x = f("x")
protocol.save(y=F.layer_norm(x, (x.shape[-1],), f("g"), f("b"), float(p["eps"])))
`, map[string]any{"eps": 1e-5}, map[string]torchref.Tensor{
					"x": torchref.T(x, sh.rows, sh.dim), "g": torchref.T(gamma, sh.dim), "b": torchref.T(beta, sh.dim)})

				dX := h.AllocAndUploadFloats(t, x)
				dG := h.AllocAndUploadFloats(t, gamma)
				dB := h.AllocAndUploadFloats(t, beta)
				dO := h.AllocDevice(t, int64(n*4))
				defer func() {
					for _, p := range []backend.DevicePtr{dX, dG, dB, dO} {
						_ = h.Driver.Free(p)
					}
				}()
				require.NoError(t, h.MathEng.LayerNorm(h.Ctx, dX, dG, dB, dO, sh.rows, sh.dim, 1e-5))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, n), ref["y"].Data, 2e-5, "LayerNorm "+c.name)
			})
		}
	})

	t.Run("LayerNormGammaBeta", func(t *testing.T) {
		const rows, dim = 4, 1536
		x := harness.GenerateRandomFloats(7301, rows*dim, -4, 4)
		gamma := harness.GenerateRandomFloats(7302, dim, 0.5, 1.5)
		beta := harness.GenerateRandomFloats(7303, dim, -0.5, 0.5)
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
g = torch.tensor(ins["g"], dtype=torch.float32)
b = torch.tensor(ins["b"], dtype=torch.float32)
protocol.save(y=torch.nn.functional.layer_norm(x, (x.shape[-1],), g, b, float(p["eps"])))
`, map[string]any{"eps": 1e-5}, map[string]torchref.Tensor{
			"x": torchref.T(x, rows, dim), "g": torchref.T(gamma, dim), "b": torchref.T(beta, dim)})

		dX := h.AllocAndUploadFloats(t, x)
		dG := h.AllocAndUploadFloats(t, gamma)
		dB := h.AllocAndUploadFloats(t, beta)
		dO := h.AllocDevice(t, int64(len(x)*4))
		defer func() {
			_ = h.Driver.Free(dX)
			_ = h.Driver.Free(dG)
			_ = h.Driver.Free(dB)
			_ = h.Driver.Free(dO)
		}()
		require.NoError(t, h.MathEng.LayerNorm(h.Ctx, dX, dG, dB, dO, rows, dim, 1e-5))
		h.Synchronize(t)
		assertClose(t, h.DownloadFloats(t, dO, len(x)), ref["y"].Data, 2e-5, "LayerNorm")
	})
}

func TestQKNormVCacheFuse(t *testing.T) {
	t.Run("TorchQKNormVCacheFuse", func(t *testing.T) {
		const script = kvtRefPrelude + `
out = {}
for ci, c in enumerate(p["cases"]):
    nH, nKV, hd, S = c["nH"], c["nKV"], c["hd"], c["S"]
    q = torch.tensor(ins["q%d" % ci]); k = torch.tensor(ins["k%d" % ci]); v = torch.tensor(ins["v%d" % ci])
    wq = torch.tensor(ins["wq%d" % ci]); wk = torch.tensor(ins["wk%d" % ci])
    gq = (1.0 + wq) if c["gemma"] else wq
    gk = (1.0 + wk) if c["gemma"] else wk
    vc = torch.full((nKV, S, hd), SENT, dtype=torch.float32)
    if writes(c):
        vc[:, slot_of(c), :] = rms(v, None, c["eps"]).float()
    out["q%d" % ci] = rms(q, gq, c["eps"]).float().reshape(-1)
    out["k%d" % ci] = rms(k, gk, c["eps"]).float().reshape(-1)
    out["v%d" % ci] = v.reshape(-1)   # scratch V is left untouched when the cache write is fused
    out["vc%d" % ci] = vc.reshape(-1)
protocol.save(**out)
`
		cases := []kvtFuseCase{
			{name: "gemma4_swa_hd256_ring", nH: 8, nKV: 2, hd: 256, eps: 1e-6, normType: 0, tokenPos: 700, maxSeq: 2048, window: 512, circular: true},
			{name: "gemma4_global_hd512_linear", nH: 8, nKV: 1, hd: 512, eps: 1e-6, normType: 0, tokenPos: 33, maxSeq: 256},
			{name: "plain_weight_hd128_gqa", nH: 32, nKV: 8, hd: 128, eps: 1e-5, normType: 1, tokenPos: 5, maxSeq: 64},
			{name: "hd64_pos0", nH: 4, nKV: 2, hd: 64, eps: 1e-6, normType: 1, tokenPos: 0, maxSeq: 32},
			{name: "ring_exact_multiple_of_R", nH: 4, nKV: 2, hd: 64, eps: 1e-6, normType: 0, tokenPos: 48, maxSeq: 128, window: 16, circular: true},
			{name: "linear_window_without_ring", nH: 4, nKV: 2, hd: 64, eps: 1e-6, normType: 0, tokenPos: 40, maxSeq: 128, window: 16},
			{name: "beyond_capacity_not_written", nH: 4, nKV: 2, hd: 64, eps: 1e-6, normType: 1, tokenPos: 32, maxSeq: 32},
			{name: "eps_dominates_large_eps", nH: 4, nKV: 2, hd: 64, eps: 0.5, normType: 0, tokenPos: 3, maxSeq: 32},
			{name: "eps_comparable_small_inputs", nH: 8, nKV: 2, hd: 128, eps: 1e-2, normType: 1, tokenPos: 20, maxSeq: 64, scale: 0.05},
		}
		env := torchref.Shared(t)
		params := make([]map[string]any, len(cases))
		for i, c := range cases {
			params[i] = c.params()
		}
		inputs := kvtFuseInputs(cases, 9100)
		ref := env.Run(t, script, map[string]any{"cases": params, "sent": float64(kvtSentinel)}, inputs)

		bh := harness.NewRaw(t)
		defer bh.Close()
		for ci, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				f := newKvtFused(t, bh, c, func(n string) []float32 { return inputs[fmt.Sprintf("%s%d", n, ci)].Data })
				defer f.Close()
				f.qkNorm(c.eps, c.normType, c.window, c.circular)

				plane := c.nKV * c.slots() * c.hd
				r := func(n string) []float32 { return ref[fmt.Sprintf("%s%d", n, ci)].Data }
				assertClose(t, f.get(f.q, c.nH*c.hd), r("q"), 2e-5, "normed Q (in place)")
				assertClose(t, f.get(f.k, c.nKV*c.hd), r("k"), 2e-5, "normed K (in place)")
				assertClose(t, f.get(f.v, c.nKV*c.hd), r("v"), 1e-7, "scratch V untouched")
				assertClose(t, f.get(f.vc, plane), r("vc"), 2e-5, "V cache plane")
			})
		}
	})
}

func TestRMSNormAddResidualWide(t *testing.T) {
	t.Run("TorchRMSNormAddResidualWide", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		variants := []struct {
			name     string
			normType uint32
			gemma    bool
		}{{"gemma", 0, true}, {"standard", 1, false}}
		const eps = float32(1e-6)

		type wideCase struct {
			normCase
			v             int
			x, res, gamma []float32
		}
		var cases []wideCase
		inputs := map[string]torchref.Tensor{}
		var meta []map[string]any
		for vi, v := range variants {
			for ci, sh := range normSweep {
				n := sh.rows * sh.dim
				id := len(cases)
				c := wideCase{normCase: sh, v: vi}
				c.x = harness.GenerateRandomFloats(int64(14000+sh.rows+ci), n, -sh.amp, sh.amp)
				// The residual stays O(1) even for eps-dominated inputs and must be added unnormalised, so a mis-scaled residual shows.
				c.res = harness.GenerateRandomFloats(int64(15000+sh.dim+ci), n, -2, 2)
				c.gamma = harness.GenerateRandomFloats(int64(16000+ci), sh.dim, -0.5, 0.5)
				cases = append(cases, c)
				inputs[fmt.Sprintf("x%d", id)] = torchref.T(c.x, sh.rows, sh.dim)
				inputs[fmt.Sprintf("r%d", id)] = torchref.T(c.res, sh.rows, sh.dim)
				inputs[fmt.Sprintf("g%d", id)] = torchref.T(c.gamma, sh.dim)
				meta = append(meta, map[string]any{"gemma": v.gemma})
			}
		}
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
out = {}
for i, c in enumerate(p["cases"]):
    x = torch.tensor(ins["x%d" % i], dtype=torch.float32)
    r = torch.tensor(ins["r%d" % i], dtype=torch.float32)
    g = torch.tensor(ins["g%d" % i], dtype=torch.float32)
    rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + float(p["eps"]))
    w = (1.0 + g) if c["gemma"] else g
    out["y%d" % i] = r + x * rms * w
protocol.save(**out)
`, map[string]any{"eps": float64(eps), "cases": meta}, inputs)

		for id, c := range cases {
			v := variants[c.v]
			t.Run(fmt.Sprintf("%s/%s", v.name, c.name), func(t *testing.T) {
				rows, dim := c.rows, c.dim
				n := rows * dim
				offX, offRes, offOut, offGamma := 0, n, 2*n, 3*n
				pool := make([]float32, 0, 3*n+dim)
				pool = append(pool, c.x...)
				pool = append(pool, c.res...)
				pool = append(pool, make([]float32, n)...)
				pool = append(pool, c.gamma...)
				require.Equal(t, 3*n+dim, len(pool), "fixture sized for the kernel reads and writes")

				prog, err := gprogram.NewProgramBuilder().
					RMSNormBatchedWithResidualAdd(uint64(offX), uint64(offGamma), uint64(offOut), uint64(offRes), dim, eps,
						v.normType|gprogram.RMS_NORM_WEIGHT_IN_ACT_POOL_BIT, rows).
					Build()
				require.NoError(t, err)

				out := runNormProgram(t, h, prog, pool, nil, 1)
				assertClose(t, out[offOut:offOut+n], ref[fmt.Sprintf("y%d", id)].Data, 2e-5, "rmsnorm_add")
			})
		}
	})
}

func rmsnormOracle(in, weight []float32, dim int, eps float64, normType uint32, residual []float32) []float32 {
	x := make([]float64, dim)
	var sumSq float64
	for i := 0; i < dim; i++ {
		v := float64(in[i])
		x[i] = v
		sumSq += v * v
	}
	invRMS := 1.0 / math.Sqrt(sumSq/float64(dim)+eps)
	out := make([]float32, dim)
	for i := 0; i < dim; i++ {
		var scale float64
		switch {
		case weight == nil && normType == 0:
			scale = 1
		case weight == nil:
			scale = 0
		case normType == 0:
			scale = 1 + float64(weight[i])
		default:
			scale = float64(weight[i])
		}
		normed := x[i] * invRMS * scale
		if residual != nil {
			normed += float64(residual[i])
		}
		out[i] = float32(normed)
	}
	return out
}

func runRMSNormICB(t *testing.T, residual bool, normType uint32, nilWeight bool) (got, oracle []float32) {
	const rmsWideTestDim = 2560
	t.Helper()

	bh := harness.NewRaw(t)
	defer bh.Close()

	dim := rmsWideTestDim
	var weightBytes []byte
	if !nilWeight {
		wf := harness.GenerateRandomFloats(99, dim, -1.0, 1.0)
		weightBytes = unsafe.Slice((*byte)(unsafe.Pointer(&wf[0])), dim*4)
	} else {
		weightBytes = make([]byte, dim*4)
	}
	dWeights, err := bh.D.Alloc(int64(dim) * 4)
	require.NoError(t, err)
	defer bh.D.Free(dWeights)
	require.NoError(t, bh.D.MemcpyH2D(dWeights, weightBytes))

	offIn := uint64(0)
	offOut := uint64(dim)
	offRes := uint64(2 * dim)
	total := 3 * dim

	kb := gprogram.NewProgramBuilder()
	weightOff := uint64(0)
	if nilWeight {

		weightOff = 0
	}
	if residual {
		kb.RMSNormBatchedWithResidualAdd(offIn, weightOff, offOut, offRes, dim, 1e-6, normType, 1)
	} else {
		kb.RMSNormBatched(offIn, weightOff, offOut, dim, 1e-6, normType, 1)
	}
	prog, err := kb.Build()
	require.NoError(t, err)
	require.NoError(t, bh.RT.EnsureBuffers(total+64))

	seedIn := harness.GenerateRandomFloats(1234, dim, -2.0, 2.0)
	require.NoError(t, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(int64(offIn)*4, int64(dim)*4),
		unsafe.Slice((*byte)(unsafe.Pointer(&seedIn[0])), dim*4)))
	var seedRes []float32
	if residual {
		seedRes = harness.GenerateRandomFloats(5678, dim, -1.0, 1.0)
		require.NoError(t, bh.D.MemcpyH2D(bh.RT.ActivationPool().Offset(int64(offRes)*4, int64(dim)*4),
			unsafe.Slice((*byte)(unsafe.Pointer(&seedRes[0])), dim*4)))
	}

	st := gprogram.VMRuntimeState{TokenPos: 0, MaxSeqLen: 8, ActiveBatchSize: 1}
	require.NoError(t, bh.RT.ExecutePlanned(bh.Ctx, prog, st, total+64, gengine.VMBuffers{Weights: dWeights}, 1))
	require.NoError(t, bh.D.SynchronizeDevice())

	raw := make([]byte, int64(dim)*4)
	require.NoError(t, bh.D.MemcpyD2H(raw, bh.RT.ActivationPool().Offset(int64(offOut)*4, int64(dim)*4)))
	got = make([]float32, dim)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(&got[0])), dim*4), raw)

	var weightF []float32
	if !nilWeight {
		weightF = unsafe.Slice((*float32)(unsafe.Pointer(&weightBytes[0])), dim)
	}
	oracle = rmsnormOracle(seedIn, weightF, dim, 1e-6, normType, seedRes)
	return got, oracle
}

func maxAbsDiffF32(a, b []float32) float64 {
	var m float64
	for i := range a {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if d > m {
			m = d
		}
	}
	return m
}

type normCase struct {
	name      string
	rows, dim int
	amp       float32
}

var normSweep = []normCase{
	{"1x576", 1, 576, 3}, {"17x576", 17, 576, 3}, {"192x576", 192, 576, 3}, {"193x576", 193, 576, 3},
	{"1x2560", 1, 2560, 3}, {"16x2560", 16, 2560, 3}, {"193x2560", 193, 2560, 3}, {"257x2560", 257, 2560, 3},
	{"1x5120", 1, 5120, 3}, {"33x5120", 33, 5120, 3}, {"193x5120", 193, 5120, 3},
	{"5x301_ragged", 5, 301, 3},
	{"3x576_eps_dominated", 3, 576, 1e-3}, {"2x301_ragged_eps_dominated", 2, 301, 1e-3},
}

func runNormProgram(t *testing.T, h *harness.Harness, prog *gprogram.KernelProgram, pool []float32, weights backend.DevicePtr, wantCmds int) []float32 {
	t.Helper()
	dPool := h.AllocAndUploadFloats(t, pool)
	defer func() { _ = h.Driver.Free(dPool) }()
	bufs := gcompile.PlannedBuffers{ActPool: dPool}
	if weights != nil {
		bufs.Weights = weights
	} else {
		dW, err := h.Driver.Alloc(1024)
		require.NoError(t, err)
		defer func() { _ = h.Driver.Free(dW) }()
		bufs.Weights = dW
	}
	compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog, bufs)
	require.NoError(t, err)
	require.Equal(t, wantCmds, compiled.NumCommands, "compiled dispatch count (fusion expectation)")
	require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)
	return h.DownloadFloats(t, dPool, len(pool))
}
