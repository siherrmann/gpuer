package shaders

import (
	"fmt"
	"math"
	"sort"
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

func TestCFGRescale(t *testing.T) {
	t.Run("CFGRescaleKernel_MatchesHostArithmetic", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()

		for _, tc := range []struct {
			name   string
			n      int
			factor float32
			degen  bool
		}{
			{"sd15_latent_4x64x64", 4 * 64 * 64, 0.7, false},
			{"sdxl_latent_4x128x128", 4 * 128 * 128, 0.7, false},
			{"not_multiple_of_threads", 4099, 0.5, false},
			{"factor_one", 2048, 1.0, false},
			{"degenerate_zero_stddev", 4096, 0.7, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				cond := make([]float32, tc.n)
				guided := make([]float32, tc.n)
				for i := range cond {
					cond[i] = float32(math.Sin(float64(i)*0.017)) * 3.0
					if tc.degen {
						guided[i] = 2.5
					} else {
						guided[i] = float32(math.Cos(float64(i)*0.011)) * 5.0
					}
				}
				want := cpuCFGRescale(cond, guided, tc.factor)

				dCond := h.AllocAndUploadFloats(t, cond)
				dOut := h.AllocAndUploadFloats(t, guided)
				defer func() { _ = h.Driver.Free(dCond); _ = h.Driver.Free(dOut) }()

				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "cfg_rescale_kernel",
					[3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dCond, dOut},
					[]any{int32(tc.n), tc.factor}))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, tc.n)

				require.True(t, allFinite(got), "cfg rescale produced NaN/Inf")
				var maxAbs float64
				for _, v := range want {
					if a := math.Abs(float64(v)); a > maxAbs {
						maxAbs = a
					}
				}

				tol := 1e-4 + 2e-5*maxAbs
				for i := range want {
					require.InDeltaf(t, want[i], got[i], tol, "element %d", i)
				}
			})
		}
	})

	t.Run("TorchCFGRescale", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		var cases []diffRescaleCase
		add := func(name string, phi float32, cond, guided []float32) {
			cases = append(cases, diffRescaleCase{name: name, phi: phi, cond: cond, guided: guided})
		}
		c, g := diffGuided(11001, 4*64*64, 7.5)
		add("sd15_latent_4x64x64_phi0.7", 0.7, c, g)
		c, g = diffGuided(11011, 4*128*128, 7.5)
		add("sdxl_latent_4x128x128_phi0.7", 0.7, c, g)
		c, g = diffGuided(11021, 4099, 5.0)
		add("ragged_4099_phi0.5", 0.5, c, g)
		c, g = diffGuided(11031, 255, 7.5)
		add("n255_phi0.7", 0.7, c, g)
		c, g = diffGuided(11041, 256, 7.5)
		add("n256_one_block_phi0.7", 0.7, c, g)
		c, g = diffGuided(11051, 257, 3.0)
		add("n257_phi0.3", 0.3, c, g)
		c, g = diffGuided(11061, 1000, 7.5)
		add("n1000_phi_zero_identity", 0.0, c, g)
		c, g = diffGuided(11071, 2048, 7.5)
		add("n2048_phi_one_full_rescale", 1.0, c, g)
		add("n1_single_element", 0.7, []float32{1.5}, []float32{-2.25})
		add("n7_sub_wavefront", 0.7, diffAffine(11081, 7, -1, 1, 0), diffAffine(11082, 7, -4, 4, 0))
		// A large DC offset with a small spread exercises mean subtraction; a second-moment-only std would be off by orders of magnitude.
		add("dc_offset_cond10_guided-4", 0.7, diffAffine(11091, 4096, -0.2, 0.2, 10), diffAffine(11092, 4096, -3, 3, -4))
		add("guided_constant_degenerate_std", 0.7, diffAffine(11101, 4096, -3, 3, 0), diffConst(4096, 2.5))
		add("cond_constant_zero_ratio", 0.7, diffConst(4096, 1.25), diffAffine(11111, 4096, -3, 3, 0))
		add("both_constant", 0.5, diffConst(1024, 0.75), diffConst(1024, -1.5))
		add("guided_smaller_std_than_cond", 0.8, diffAffine(11121, 3001, -6, 6, 0.5), diffAffine(11122, 3001, -1, 1, 0))

		var condAll, guidedAll []float32
		var sizes []int
		var phis []float64
		for _, cs := range cases {
			require.Len(t, cs.guided, len(cs.cond), cs.name)
			condAll = append(condAll, cs.cond...)
			guidedAll = append(guidedAll, cs.guided...)
			sizes = append(sizes, len(cs.cond))
			phis = append(phis, float64(cs.phi))
		}
		ref := env.Run(t, pyDiffCFGRescale, map[string]any{"sizes": sizes, "phi": phis},
			map[string]torchref.Tensor{"cond": torchref.T(condAll, len(condAll)), "guided": torchref.T(guidedAll, len(guidedAll))})
		require.Len(t, ref["out"].Data, len(condAll))

		off := 0
		for _, cs := range cases {
			n := len(cs.cond)
			want := ref["out"].Data[off : off+n]
			off += n

			t.Run(cs.name+"/eager", func(t *testing.T) {
				dCond := h.AllocAndUploadFloats(t, cs.cond)
				dOut := h.AllocAndUploadFloats(t, cs.guided)
				defer diffFreeAll(h, dCond, dOut)
				require.NoError(t, h.MathEng.DispatchKernel(h.Ctx, "cfg_rescale_kernel",
					[3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
					[]backend.DevicePtr{dCond, dOut}, []any{int32(n), cs.phi}))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, n)
				require.True(t, allFinite(got), "cfg rescale produced NaN/Inf")
				// fp32 reductions over up to 65536 elements; std ratio error ~1e-6.
				assertClose(t, got, want, 1e-4, "cfg_rescale "+cs.name)
				// The conditional prediction is an input only and must stay untouched.
				assert.Equal(t, cs.cond, h.DownloadFloats(t, dCond, n), "cond modified")
			})

			t.Run(cs.name+"/icb", func(t *testing.T) {
				pool := append(append([]float32{}, cs.cond...), cs.guided...)
				prog, err := gprogram.NewProgramBuilder().
					CFGRescale(0, uint64(n), n, cs.phi).Build()
				require.NoError(t, err)
				got := runICBPool(t, h, pool, prog, 0, 2*n)
				require.True(t, allFinite(got), "cfg rescale (icb) produced NaN/Inf")
				assertClose(t, got[n:], want, 1e-4, "cfg_rescale_icb "+cs.name)
				assert.Equal(t, cs.cond, got[:n], "cond modified")
			})
		}
	})
}

func TestConv1D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("Conv1D_MatchesPyTorch", func(t *testing.T) {
		t.Run("dense stride2 dilation2", func(t *testing.T) {
			iC, oC, iT, K, S, D, G := 3, 2, 9, 3, 2, 2, 1
			outT := (iT-(K-1)*D-1)/S + 1
			require.Equal(t, 3, outT)
			wantConv1DDense := []float32{2.17122459, 5.45489788, 1.75897956, 0.242653012, 0.240612268, 0.626326501}
			got := runConv1D(t, h, seqTTS(iC*iT, 1), seqTTS(oC*(iC/G)*K, 2), seqTTS(oC, 3), iC, oC, iT, K, S, D, G, outT)
			assertCloseF32(t, got, wantConv1DDense, 1e-5, "conv1d dense")
		})

		t.Run("depthwise dilation2", func(t *testing.T) {
			iC, oC, iT, K, S, D, G := 4, 4, 8, 3, 1, 2, 4
			outT := (iT-(K-1)*D-1)/S + 1
			require.Equal(t, 4, outT)
			wantConv1DDepthwise := []float32{
				-2.08714294, -2.50959182, -2.93204093, -1.06673467,
				1.3332653, 1.09448981, 0.855714202, 0.61693877,
				-0.33408165, -0.3891837, -0.44428575, -0.499387771,
				-1.07897961, -0.950408161, -1.24836731, -1.11979592,
			}
			got := runConv1D(t, h, seqTTS(iC*iT, 4), seqTTS(oC*(iC/G)*K, 5), seqTTS(oC, 6), iC, oC, iT, K, S, D, G, outT)
			assertCloseF32(t, got, wantConv1DDepthwise, 1e-5, "conv1d depthwise")
		})
	})

	t.Run("Conv1D_MatchesFloat64Oracle", func(t *testing.T) {
		cases := []struct {
			name                   string
			iC, oC, iT, K, S, D, G int
			withBias               bool
		}{
			{"pointwise k1", 32, 512, 7, 1, 1, 1, 1, true},
			{"k7 seanet-like", 8, 6, 20, 7, 1, 1, 1, true},
			{"k3 dilation4", 6, 6, 24, 3, 1, 4, 1, false},
			{"stride3 ragged", 5, 4, 17, 4, 3, 1, 1, true},
			{"grouped 2 per group", 8, 6, 12, 3, 1, 2, 2, true},
		}
		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				outT := (c.iT-(c.K-1)*c.D-1)/c.S + 1
				require.Greater(t, outT, 0)
				in := harness.GenerateRandomFloats(int64(100+i), c.iC*c.iT, -2, 2)
				w := harness.GenerateRandomFloats(int64(200+i), c.oC*(c.iC/c.G)*c.K, -1, 1)
				var b []float32
				if c.withBias {
					b = harness.GenerateRandomFloats(int64(300+i), c.oC, -0.5, 0.5)
				}
				got := runConv1D(t, h, in, w, b, c.iC, c.oC, c.iT, c.K, c.S, c.D, c.G, outT)
				want := conv1dOracleF64(in, w, b, c.iC, c.oC, c.iT, c.K, c.S, c.D, c.G, outT)
				assertCloseF64(t, got, want, 2e-4, c.name)
			})
		}
	})

	t.Run("Conv1D_TorchShapeSweep", func(t *testing.T) {
		type cfg struct {
			name                                                   string
			inChan, outChan, inT, kernel, stride, dilation, groups int
		}
		cases := []cfg{
			{"pointwise k1", 8, 12, 40, 1, 1, 1, 1},
			{"dense k3 stride1", 4, 6, 33, 3, 1, 1, 1},
			{"depthwise k5", 16, 16, 64, 5, 1, 1, 16},
			{"dilated k3 d2", 6, 6, 50, 3, 1, 2, 2},
			{"dilated k3 d4 stride2", 8, 8, 70, 3, 2, 4, 4},
			{"outT=32 exactly one tile", 5, 7, 34, 3, 1, 1, 1},
			{"outT=33 crosses tile", 5, 9, 35, 3, 1, 1, 1},
			{"outChan=9 crosses channel tile", 3, 9, 20, 2, 1, 1, 3},
			{"tts-like k7 wide", 32, 64, 200, 7, 1, 1, 1},
			{"stride 3 k4", 6, 4, 61, 4, 3, 1, 2},
		}

		var tab []int32
		var xAll, wAll, bAll []float32
		var outOff, outLen []int
		total := 0
		for i, c := range cases {
			outT := (c.inT-c.dilation*(c.kernel-1)-1)/c.stride + 1
			require.Greater(t, outT, 0, c.name)
			tab = append(tab, int32(c.inChan), int32(c.outChan), int32(c.inT), int32(c.kernel), int32(c.stride), int32(c.dilation), int32(c.groups))
			xAll = append(xAll, audioRefSignal(int64(5100+i), c.inChan, c.inT)...)
			wAll = append(wAll, harness.GenerateRandomFloats(int64(5200+i), c.outChan*(c.inChan/c.groups)*c.kernel, -1, 1)...)
			bAll = append(bAll, harness.GenerateRandomFloats(int64(5300+i), c.outChan, -0.5, 0.5)...)
			outOff = append(outOff, total)
			outLen = append(outLen, c.outChan*outT)
			total += c.outChan * outT
		}
		want := harness.RunPyTorchReference(t, conv1dSweepRef, map[string]any{"cases": tab, "x_all": xAll, "w_all": wAll, "b_all": bAll})
		require.Len(t, want, total)

		xo, wo, bo := 0, 0, 0
		for i, c := range cases {
			xn, wn, bn := c.inChan*c.inT, c.outChan*(c.inChan/c.groups)*c.kernel, c.outChan
			xs, ws, bs := xAll[xo:xo+xn], wAll[wo:wo+wn], bAll[bo:bo+bn]
			xo, wo, bo = xo+xn, wo+wn, bo+bn
			outT := outLen[i] / c.outChan
			wantCase := want[outOff[i] : outOff[i]+outLen[i]]
			t.Run(c.name, func(t *testing.T) {
				dIn := h.AllocAndUploadFloats(t, xs)
				defer func() { _ = h.Driver.Free(dIn) }()
				dW := h.AllocAndUploadFloats(t, ws)
				defer func() { _ = h.Driver.Free(dW) }()
				dB := h.AllocAndUploadFloats(t, bs)
				defer func() { _ = h.Driver.Free(dB) }()
				dOut := h.AllocDevice(t, int64(outLen[i]*4))
				defer func() { _ = h.Driver.Free(dOut) }()

				require.NoError(t, h.MathEng.Conv1D(h.Ctx, dIn, dW, dB, dOut,
					c.inChan, c.outChan, c.inT, c.kernel, c.stride, c.dilation, c.groups, outT))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, outLen[i])
				// fp32 accumulation of <= 224 products of magnitude ~1.
				audioRefAssertClose(t, got, wantCase, 1e-4, 1e-4)
			})
		}
	})

	t.Run("Conv1D_MatchesTorch", func(t *testing.T) {
		const (
			inChan, outChan = 4, 6
			inT             = 20
			kernel          = 3
			stride          = 2
			dilation        = 1
			groups          = 2
			icPerGroup      = inChan / groups
			outT            = (inT-(kernel-1)*dilation-1)/stride + 1
		)

		in := harness.GenerateRandomFloats(4201, inChan*inT, -2.0, 2.0)
		weight := harness.GenerateRandomFloats(4202, outChan*icPerGroup*kernel, -1.0, 1.0)
		bias := harness.GenerateRandomFloats(4203, outChan, -0.5, 0.5)

		pyScript := fmt.Sprintf(`
import torch.nn.functional as F

inChan, outChan, inT, kernel, stride, dilation, groups = %d, %d, %d, %d, %d, %d, %d
x = in_.view(1, inChan, inT)
w = weight.view(outChan, inChan // groups, kernel)
out = F.conv1d(x, w, bias=bias, stride=stride, dilation=dilation, groups=groups)
result = out.reshape(-1).numpy()
`, inChan, outChan, inT, kernel, stride, dilation, groups)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{
			"in_": in, "weight": weight, "bias": bias,
		})
		if len(want) != outChan*outT {
			require.Failf(t, "failed", "reference output length = %d, want %d", len(want), outChan*outT)
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer func() { _ = h.Driver.Free(dIn) }()
		dWeight := h.AllocAndUploadFloats(t, weight)
		defer func() { _ = h.Driver.Free(dWeight) }()
		dBias := h.AllocAndUploadFloats(t, bias)
		defer func() { _ = h.Driver.Free(dBias) }()
		dOut, err := h.Driver.Alloc(int64(outChan * outT * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.Conv1D(h.Ctx, dIn, dWeight, dBias, dOut,
			inChan, outChan, inT, kernel, stride, dilation, groups, outT); err != nil {
			require.Failf(t, "failed", "Conv1D: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, outChan*outT)
		harness.AssertCosineSimilarity(t, got, want, harness.DefaultCosineSimilarity)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-3 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})
}

func TestConvTranspose1D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("ConvTranspose1D_MatchesPyTorch", func(t *testing.T) {
		t.Run("dense stride2", func(t *testing.T) {
			iC, oC, iT, K, S, G := 2, 3, 4, 5, 2, 1
			outT := (iT-1)*S + K
			require.Equal(t, 11, outT)
			wantConvTr1DDense := []float32{
				-0.236326575, -0.211836815, 0.104897916, 0.194693804, 1.50122452, 0.694693923,
				1.49510217, 0.419183731, -0.103265345, -0.4342857, -0.675102055,
				-0.256734669, -0.232244909, 0.411020458, 0.500816286, 0.399183691, -0.529796004,
				-0.933469415, -2.33591843, -2.8583672, -1.78122449, -2.02204061,
				-0.277142763, -0.252653003, 0.717142701, -2.33387756, -3.84367323, -5.28285694,
				-6.89061165, -1.63999987, -2.16244888, -0.0648979545, -0.305714309,
			}
			got := runConvTr1D(t, h, seqTTS(iC*iT, 7), seqTTS(iC*(oC/G)*K, 8), seqTTS(oC, 9), iC, oC, iT, K, S, G, outT)
			assertCloseF32(t, got, wantConvTr1DDense, 1e-5, "convtr1d dense")
		})

		t.Run("depthwise stride2 no bias", func(t *testing.T) {
			iC, oC, iT, K, S, G := 4, 4, 3, 4, 2, 4
			outT := (iT-1)*S + K
			require.Equal(t, 8, outT)
			wantConvTr1DDepthwise := []float32{
				-0.252857149, -0.373265296, -0.703673482, -0.924081624, -0.577142835, -0.756734669, -0.326326519, -0.40591836,
				-0.361020416, -0.420204073, -0.715918362, -0.813877583, -0.426122487, -0.483265311, -0.148775518, -0.167142853,
				-0.0181632657, -0.0161224492, -0.213877559, -0.189387769, -0.536326528, -0.471020401, -0.295714289, -0.252857149,
				-0.310000002, -0.246734694, -0.593469381, -0.44653061, -0.752653062, -0.564897954, -0.301836729, -0.197755113,
			}
			got := runConvTr1D(t, h, seqTTS(iC*iT, 10), seqTTS(iC*(oC/G)*K, 11), nil, iC, oC, iT, K, S, G, outT)
			assertCloseF32(t, got, wantConvTr1DDepthwise, 1e-5, "convtr1d depthwise")
		})
	})

	t.Run("ConvTranspose1D_MatchesFloat64Oracle", func(t *testing.T) {
		cases := []struct {
			name                string
			iC, oC, iT, K, S, G int
			withBias            bool
		}{
			{"ratio6 512->256", 16, 8, 5, 12, 6, 1, true},
			{"ratio5 256->128", 12, 6, 6, 10, 5, 1, true},
			{"ratio4 128->64", 10, 4, 7, 8, 4, 1, false},
			{"depthwise stride16", 8, 8, 3, 32, 16, 8, false},
		}
		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				outT := (c.iT-1)*c.S + c.K
				in := harness.GenerateRandomFloats(int64(400+i), c.iC*c.iT, -2, 2)
				w := harness.GenerateRandomFloats(int64(500+i), c.iC*(c.oC/c.G)*c.K, -1, 1)
				var b []float32
				if c.withBias {
					b = harness.GenerateRandomFloats(int64(600+i), c.oC, -0.5, 0.5)
				}
				got := runConvTr1D(t, h, in, w, b, c.iC, c.oC, c.iT, c.K, c.S, c.G, outT)
				want := convTr1dOracleF64(in, w, b, c.iC, c.oC, c.iT, c.K, c.S, c.G, outT)
				assertCloseF64(t, got, want, 2e-4, c.name)
			})
		}
	})

	t.Run("ConvTranspose1D_TorchShapeSweep", func(t *testing.T) {
		type cfg struct {
			name                                         string
			inChan, outChan, inT, kernel, stride, groups int
		}
		cases := []cfg{
			{"stride1 k3", 4, 6, 20, 3, 1, 1},
			{"stride2 k4", 6, 4, 17, 4, 2, 1},
			{"stride4 k8 upsample", 8, 8, 12, 8, 4, 1},
			{"stride5 k10", 6, 3, 9, 10, 5, 1},
			{"depthwise stride2 k4", 8, 8, 15, 4, 2, 8},
			{"groups 2 stride3 k3", 6, 4, 11, 3, 3, 2},
			{"outT crosses 32", 4, 9, 14, 4, 2, 1},
			{"k1 stride1", 5, 7, 40, 1, 1, 1},
			{"tts-like stride 6", 32, 16, 20, 12, 6, 1},
		}

		var tab []int32
		var xAll, wAll, bAll []float32
		var outOff, outLen []int
		total := 0
		for i, c := range cases {
			outT := (c.inT-1)*c.stride + c.kernel
			tab = append(tab, int32(c.inChan), int32(c.outChan), int32(c.inT), int32(c.kernel), int32(c.stride), int32(c.groups))
			xAll = append(xAll, audioRefSignal(int64(5400+i), c.inChan, c.inT)...)
			wAll = append(wAll, harness.GenerateRandomFloats(int64(5500+i), c.inChan*(c.outChan/c.groups)*c.kernel, -1, 1)...)
			bAll = append(bAll, harness.GenerateRandomFloats(int64(5600+i), c.outChan, -0.5, 0.5)...)
			outOff = append(outOff, total)
			outLen = append(outLen, c.outChan*outT)
			total += c.outChan * outT
		}
		want := harness.RunPyTorchReference(t, convTranspose1dSweepRef, map[string]any{"cases": tab, "x_all": xAll, "w_all": wAll, "b_all": bAll})
		require.Len(t, want, total)

		xo, wo, bo := 0, 0, 0
		for i, c := range cases {
			xn, wn, bn := c.inChan*c.inT, c.inChan*(c.outChan/c.groups)*c.kernel, c.outChan
			xs, ws, bs := xAll[xo:xo+xn], wAll[wo:wo+wn], bAll[bo:bo+bn]
			xo, wo, bo = xo+xn, wo+wn, bo+bn
			outT := outLen[i] / c.outChan
			wantCase := want[outOff[i] : outOff[i]+outLen[i]]
			t.Run(c.name, func(t *testing.T) {
				dIn := h.AllocAndUploadFloats(t, xs)
				defer func() { _ = h.Driver.Free(dIn) }()
				dW := h.AllocAndUploadFloats(t, ws)
				defer func() { _ = h.Driver.Free(dW) }()
				dB := h.AllocAndUploadFloats(t, bs)
				defer func() { _ = h.Driver.Free(dB) }()
				dOut := h.AllocDevice(t, int64(outLen[i]*4))
				defer func() { _ = h.Driver.Free(dOut) }()

				require.NoError(t, h.MathEng.ConvTranspose1D(h.Ctx, dIn, dW, dB, dOut,
					c.inChan, c.outChan, c.inT, c.kernel, c.stride, c.groups, outT))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, outLen[i])
				audioRefAssertClose(t, got, wantCase, 1e-4, 1e-4)
			})
		}
	})

	t.Run("ConvTranspose1D_MatchesTorch", func(t *testing.T) {
		const (
			inChan, outChan = 4, 6
			inT             = 10
			kernel          = 4
			stride          = 2
			groups          = 2
			ocPerGroup      = outChan / groups
			outT            = (inT-1)*stride + kernel
		)

		in := harness.GenerateRandomFloats(4301, inChan*inT, -2.0, 2.0)
		weight := harness.GenerateRandomFloats(4302, inChan*ocPerGroup*kernel, -1.0, 1.0)
		bias := harness.GenerateRandomFloats(4303, outChan, -0.5, 0.5)

		pyScript := fmt.Sprintf(`
import torch.nn.functional as F

inChan, outChan, inT, kernel, stride, groups = %d, %d, %d, %d, %d, %d
x = in_.view(1, inChan, inT)
w = weight.view(inChan, outChan // groups, kernel)
out = F.conv_transpose1d(x, w, bias=bias, stride=stride, groups=groups)
result = out.reshape(-1).numpy()
`, inChan, outChan, inT, kernel, stride, groups)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{
			"in_": in, "weight": weight, "bias": bias,
		})
		if len(want) != outChan*outT {
			require.Failf(t, "failed", "reference output length = %d, want %d", len(want), outChan*outT)
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer func() { _ = h.Driver.Free(dIn) }()
		dWeight := h.AllocAndUploadFloats(t, weight)
		defer func() { _ = h.Driver.Free(dWeight) }()
		dBias := h.AllocAndUploadFloats(t, bias)
		defer func() { _ = h.Driver.Free(dBias) }()
		dOut, err := h.Driver.Alloc(int64(outChan * outT * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.ConvTranspose1D(h.Ctx, dIn, dWeight, dBias, dOut,
			inChan, outChan, inT, kernel, stride, groups, outT); err != nil {
			require.Failf(t, "failed", "ConvTranspose1D: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, outChan*outT)
		harness.AssertCosineSimilarity(t, got, want, harness.DefaultCosineSimilarity)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-3 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})
}

func TestDepthwiseConv2D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("DepthwiseConv2D_MatchesTorchGroupedConv2d", func(t *testing.T) {
		const (
			channels = 3
			inH, inW = 7, 7
			kH, kW   = 3, 3
			sH, sW   = 2, 2
			padTop   = 1
			padLeft  = 1
			outH     = (inH+2*padTop-kH)/sH + 1
			outW     = (inW+2*padLeft-kW)/sW + 1
		)

		in := harness.GenerateRandomFloats(4101, channels*inH*inW, -2.0, 2.0)
		weight := harness.GenerateRandomFloats(4102, channels*kH*kW, -1.0, 1.0)
		bias := harness.GenerateRandomFloats(4103, channels, -0.5, 0.5)

		pyScript := fmt.Sprintf(`
import torch.nn.functional as F

channels, inH, inW, kH, kW, sH, sW, pad = %d, %d, %d, %d, %d, %d, %d, %d
x = in_.view(1, channels, inH, inW)
w = weight.view(channels, 1, kH, kW)
out = F.conv2d(x, w, bias=bias, stride=(sH, sW), padding=(pad, pad), groups=channels)
result = out.reshape(-1).numpy()
`, channels, inH, inW, kH, kW, sH, sW, padTop)

		want := harness.RunPyTorchReference(t, pyScript, map[string]any{
			"in_": in, "weight": weight, "bias": bias,
		})
		if len(want) != channels*outH*outW {
			require.Failf(t, "failed", "reference output length = %d, want %d", len(want), channels*outH*outW)
		}

		dIn := h.AllocAndUploadFloats(t, in)
		defer func() { _ = h.Driver.Free(dIn) }()
		dWeight := h.AllocAndUploadFloats(t, weight)
		defer func() { _ = h.Driver.Free(dWeight) }()
		dBias := h.AllocAndUploadFloats(t, bias)
		defer func() { _ = h.Driver.Free(dBias) }()
		dOut, err := h.Driver.Alloc(int64(channels * outH * outW * 4))
		if err != nil {
			require.Failf(t, "failed", "Alloc out: %v", err)
		}
		defer func() { _ = h.Driver.Free(dOut) }()

		if err := h.MathEng.DepthwiseConv2D(h.Ctx, dIn, dWeight, dBias, dOut,
			channels, inH, inW, kH, kW, sH, sW, padTop, padLeft, outH, outW); err != nil {
			require.Failf(t, "failed", "DepthwiseConv2D: %v", err)
		}
		h.Synchronize(t)

		got := h.DownloadFloats(t, dOut, channels*outH*outW)
		harness.AssertCosineSimilarity(t, got, want, harness.DefaultCosineSimilarity)
		for i := range got {
			if diff := abs64(float64(got[i]) - float64(want[i])); diff > 1e-3 {
				assert.Failf(t, "failed", "drift at index %d: got %v want %v (diff %v)", i, got[i], want[i], diff)
			}
		}
	})
}

func TestDiffusionOps(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("ICBDiffusionOps_MatchMathEngine", func(t *testing.T) {
		const batch, channels, height, width, groups = 2, 8, 5, 3, 4
		const n = batch * channels * height * width
		const scale = 2
		const upN = n * scale * scale

		in := make([]float32, n)
		for i := range in {
			in[i] = float32(math.Sin(float64(i)*0.031)) * 2.5
		}
		gamma := make([]float32, channels)
		beta := make([]float32, channels)
		for i := range gamma {
			gamma[i] = 0.75 + 0.1*float32(i)
			beta[i] = -0.2 + 0.05*float32(i)
		}
		condA := make([]float32, n)
		uncondA := make([]float32, n)
		for i := range condA {
			condA[i] = float32(math.Cos(float64(i) * 0.017))
			uncondA[i] = float32(math.Sin(float64(i) * 0.023))
		}

		offIn, offOut := 0, n
		offGamma, offBeta := 2*n, 2*n+channels
		offCond, offUncond := 2*n+2*channels, 3*n+2*channels
		offUp := 4*n + 2*channels
		poolFloats := offUp + upN

		newPool := func() backend.DevicePtr {
			pool := make([]float32, poolFloats)
			return h.AllocAndUploadFloats(t, pool)
		}

		refPool := newPool()
		defer func() { _ = h.Driver.Free(refPool) }()
		fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
			return p.Offset(int64(off)*4, int64(cnt)*4)
		}
		require.NoError(t, h.MathEng.GroupNorm(h.Ctx,
			fl(refPool, offIn, n), fl(refPool, offGamma, channels), fl(refPool, offBeta, channels),
			fl(refPool, offOut, n), batch, channels, height, width, groups, 1e-5))
		require.NoError(t, h.MathEng.NearestUpsample2D(h.Ctx,
			fl(refPool, offIn, n), fl(refPool, offUp, upN), batch, channels, height, width, scale))
		h.Synchronize(t)
		wantNorm := h.DownloadFloats(t, fl(refPool, offOut, n), n)
		wantUp := h.DownloadFloats(t, fl(refPool, offUp, upN), upN)

		refPool2 := newPool()
		defer func() { _ = h.Driver.Free(refPool2) }()
		require.NoError(t, h.MathEng.CFGGuidance(h.Ctx,
			fl(refPool2, offCond, n), fl(refPool2, offUncond, n), fl(refPool2, offOut, n), n, 7.5))
		h.Synchronize(t)
		wantCFG := h.DownloadFloats(t, fl(refPool2, offOut, n), n)

		icbPool := newPool()
		defer func() { _ = h.Driver.Free(icbPool) }()
		dW, err := h.Driver.Alloc(4096)
		require.NoError(t, err)
		defer h.Driver.Free(dW)

		prog, err := gprogram.NewProgramBuilder().
			GroupNorm(uint64(offIn), uint64(offGamma), uint64(offBeta), uint64(offOut),
				batch, channels, height, width, groups, 1e-5, true).
			NearestUpsample2D(uint64(offIn), uint64(offUp), batch, channels, height, width, scale).
			CFGGuidance(uint64(offCond), uint64(offUncond), uint64(offCond), n, 7.5).
			Build()
		require.NoError(t, err)

		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
			gcompile.PlannedBuffers{ActPool: icbPool, Weights: dW})
		require.NoError(t, err)
		require.Equal(t, 3, compiled.NumCommands)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands,
			h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotNorm := h.DownloadFloats(t, fl(icbPool, offOut, n), n)
		gotUp := h.DownloadFloats(t, fl(icbPool, offUp, upN), upN)
		gotCFG := h.DownloadFloats(t, fl(icbPool, offCond, n), n)

		require.Truef(t, allFinite(gotNorm), "group norm NaN/Inf: %v", gotNorm[:8])
		for i := range wantNorm {
			require.InDeltaf(t, wantNorm[i], gotNorm[i], 1e-6, "groupnorm elem %d", i)
		}
		for i := range wantUp {
			require.InDeltaf(t, wantUp[i], gotUp[i], 0, "upsample elem %d", i)
		}
		for i := range wantCFG {
			require.InDeltaf(t, wantCFG[i], gotCFG[i], 1e-6, "cfg elem %d", i)
		}
	})
}

func TestTensorOps(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("ICBTensorOps_MatchMathEngine", func(t *testing.T) {
		const batch, channels, spatial = 2, 6, 20
		const n = batch * channels * spatial
		const outerDim, innerDim, sliceStart, sliceLen = 5, 16, 3, 9

		offA, offB, offOut := 0, n, 2*n
		offBias := 3 * n
		offSliceIn := offBias + channels
		offSliceOut := offSliceIn + outerDim*innerDim
		poolFloats := offSliceOut + outerDim*sliceLen

		mk := func() backend.DevicePtr {
			pool := make([]float32, poolFloats)
			for i := 0; i < n; i++ {
				pool[offA+i] = float32(math.Sin(float64(i)*0.023)) * 3.0
				pool[offB+i] = float32(math.Cos(float64(i)*0.017)) * 2.0
			}
			for i := 0; i < channels; i++ {
				pool[offBias+i] = 0.25 * float32(i+1)
			}
			for i := 0; i < outerDim*innerDim; i++ {
				pool[offSliceIn+i] = float32(i)
			}
			return h.AllocAndUploadFloats(t, pool)
		}
		fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
			return p.Offset(int64(off)*4, int64(cnt)*4)
		}

		ref := mk()
		defer func() { _ = h.Driver.Free(ref) }()
		require.NoError(t, h.MathEng.ElementwiseAdd(h.Ctx, fl(ref, offA, n), fl(ref, offB, n), fl(ref, offOut, n), n))
		h.Synchronize(t)
		wantAdd := h.DownloadFloats(t, fl(ref, offOut, n), n)

		require.NoError(t, h.MathEng.Clamp(h.Ctx, fl(ref, offA, n), fl(ref, offOut, n), n, -1.0, 1.5))
		h.Synchronize(t)
		wantClamp := h.DownloadFloats(t, fl(ref, offOut, n), n)

		require.NoError(t, h.MathEng.BiasAddNCHW(h.Ctx, fl(ref, offA, n), fl(ref, offBias, channels),
			fl(ref, offOut, n), batch, channels, spatial))
		h.Synchronize(t)
		wantBias := h.DownloadFloats(t, fl(ref, offOut, n), n)

		require.NoError(t, h.MathEng.Slice(h.Ctx, fl(ref, offSliceIn, outerDim*innerDim),
			fl(ref, offSliceOut, outerDim*sliceLen), outerDim, innerDim, sliceStart, sliceLen))
		h.Synchronize(t)
		wantSlice := h.DownloadFloats(t, fl(ref, offSliceOut, outerDim*sliceLen), outerDim*sliceLen)

		run := func(build func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder, readOff, readN int) []float32 {
			pool := mk()
			defer func() { _ = h.Driver.Free(pool) }()
			dW, err := h.Driver.Alloc(4096)
			require.NoError(t, err)
			defer h.Driver.Free(dW)
			prog, err := build(gprogram.NewProgramBuilder()).Build()
			require.NoError(t, err)
			compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
				gcompile.PlannedBuffers{ActPool: pool, Weights: dW})
			require.NoError(t, err)
			require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
			require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
			h.Synchronize(t)
			return h.DownloadFloats(t, fl(pool, readOff, readN), readN)
		}

		gotAdd := run(func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.ElementwiseAdd(uint64(offA), uint64(offB), uint64(offOut), n)
		}, offOut, n)
		gotClamp := run(func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.Clamp(uint64(offA), uint64(offOut), n, -1.0, 1.5)
		}, offOut, n)
		gotBias := run(func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.BiasAddNCHW(uint64(offA), uint64(offBias), uint64(offOut), batch, channels, spatial, true)
		}, offOut, n)
		gotSlice := run(func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.Slice(uint64(offSliceIn), uint64(offSliceOut), outerDim, innerDim, sliceStart, sliceLen)
		}, offSliceOut, outerDim*sliceLen)

		for i := range wantAdd {
			require.InDeltaf(t, wantAdd[i], gotAdd[i], 1e-6, "elementwise_add[%d]", i)
			require.InDeltaf(t, wantClamp[i], gotClamp[i], 1e-6, "clamp[%d]", i)
			require.InDeltaf(t, wantBias[i], gotBias[i], 1e-6, "bias_add_nchw[%d]", i)
		}
		for i := range wantSlice {
			require.InDeltaf(t, wantSlice[i], gotSlice[i], 0, "slice[%d]", i)
		}
	})
}

func TestSlice(t *testing.T) {
	t.Run("ICBSlice_RejectsOutOfRange", func(t *testing.T) {
		_, err := gprogram.NewProgramBuilder().Slice(0, 4096, 5, 16, 10, 9).Build()
		require.Error(t, err)
		require.Contains(t, err.Error(), "out of range")
	})
}

func TestPool2D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
		return p.Offset(int64(off)*4, int64(cnt)*4)
	}
	fill := func(pool []float32, off, n int, f func(int) float32) {
		for i := 0; i < n; i++ {
			pool[off+i] = f(i)
		}
	}
	runICB := func(t *testing.T, pool []float32, build func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder,
		readOff, readN int) []float32 {
		t.Helper()
		d := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(d) }()
		dW, err := h.Driver.Alloc(4096)
		require.NoError(t, err)
		defer h.Driver.Free(dW)
		prog, err := build(gprogram.NewProgramBuilder()).Build()
		require.NoError(t, err)
		c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
			gcompile.PlannedBuffers{ActPool: d, Weights: dW})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)
		return h.DownloadFloats(t, fl(d, readOff, readN), readN)
	}

	t.Run("ICBMatchesMathEngine", func(t *testing.T) {
		for _, pt := range []struct {
			name  string
			isMax bool
			s     string
		}{{"max", true, "max"}, {"avg", false, "avg"}} {
			t.Run(pt.name, func(t *testing.T) {
				const batch, ch, inH, inW = 1, 3, 8, 8
				const kH, kW, sH, sW, pH, pW = 2, 2, 2, 2, 0, 0
				outH := (inH-kH+2*pH)/sH + 1
				outW := (inW-kW+2*pW)/sW + 1
				inN, outN := batch*ch*inH*inW, batch*ch*outH*outW
				pool := make([]float32, inN+outN)
				fill(pool, 0, inN, func(i int) float32 { return float32(math.Sin(float64(i) * 0.11)) })

				// A plain Go reference for the pooling window.
				ref := make([]float32, outN)
				for c := 0; c < ch; c++ {
					for oy := 0; oy < outH; oy++ {
						for ox := 0; ox < outW; ox++ {
							acc, cnt := float32(-3.4e38), 0
							if !pt.isMax {
								acc = 0
							}
							for ky := 0; ky < kH; ky++ {
								for kx := 0; kx < kW; kx++ {
									v := pool[(c*inH+oy*sH+ky)*inW+ox*sW+kx]
									if pt.isMax {
										acc = float32(math.Max(float64(acc), float64(v)))
									} else {
										acc += v
									}
									cnt++
								}
							}
							if !pt.isMax {
								acc /= float32(cnt)
							}
							ref[(c*outH+oy)*outW+ox] = acc
						}
					}
				}
				want := ref

				got := runICB(t, pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
					return b.Pool2D(0, uint64(inN), batch, ch, inH, inW, kH, kW, sH, sW, pH, pW, pt.isMax)
				}, inN, outN)
				for i := range want {
					require.InDeltaf(t, want[i], got[i], 1e-6, "pool2d %s [%d]", pt.name, i)
				}
			})
		}
	})

	t.Run("TorchPool2D", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		type poolCase struct {
			name                   string
			batch, ch, inH, inW    int
			kH, kW, sH, sW, pH, pW int
			lo, hi                 float32
		}
		cases := []poolCase{
			{"2x2_s2", 1, 3, 8, 8, 2, 2, 2, 2, 0, 0, -1, 1},
			{"3x3_s2_p1", 2, 4, 15, 15, 3, 3, 2, 2, 1, 1, -1, 1},
			{"3x3_s1_p1", 1, 5, 9, 11, 3, 3, 1, 1, 1, 1, -1, 1},
			{"2x3_s2x1_p0x1_asym", 2, 3, 10, 13, 2, 3, 2, 1, 0, 1, -1, 1},
			{"3x2_s1x2_p1x0_asym", 1, 6, 11, 9, 3, 2, 1, 2, 1, 0, -1, 1},
			{"all_negative_padded", 1, 2, 7, 7, 3, 3, 2, 2, 1, 1, -4, -1},
			{"global_8x8", 2, 7, 8, 8, 8, 8, 1, 1, 0, 0, -2, 2},
			{"ragged_5x7_k3_s3", 1, 3, 5, 7, 3, 3, 3, 3, 0, 0, -1, 1},
			{"channels_not_tile_mult", 3, 9, 6, 6, 2, 2, 2, 2, 0, 0, -1, 1},
		}
		for _, mode := range []string{"max", "avg"} {
			for _, c := range cases {
				t.Run(fmt.Sprintf("%s/%s", mode, c.name), func(t *testing.T) {
					isMax := mode == "max"
					outH := (c.inH+2*c.pH-c.kH)/c.sH + 1
					outW := (c.inW+2*c.pW-c.kW)/c.sW + 1
					inN := c.batch * c.ch * c.inH * c.inW
					outN := c.batch * c.ch * outH * outW
					in := harness.GenerateRandomFloats(7301, inN, c.lo, c.hi)

					ref := env.Run(t, torchPool2DScript, map[string]any{
						"B": c.batch, "C": c.ch, "IH": c.inH, "IW": c.inW,
						"KH": c.kH, "KW": c.kW, "SH": c.sH, "SW": c.sW, "PH": c.pH, "PW": c.pW,
						"MAX": map[bool]int{true: 1, false: 0}[isMax]},
						map[string]torchref.Tensor{"x": torchref.T(in, len(in))})
					require.Len(t, ref["y"].Data, outN)

					pool := make([]float32, inN+outN)
					copy(pool, in)
					for i := 0; i < outN; i++ {
						pool[inN+i] = -999
					}
					prog, err := gprogram.NewProgramBuilder().
						Pool2D(0, uint64(inN), c.batch, c.ch, c.inH, c.inW,
							c.kH, c.kW, c.sH, c.sW, c.pH, c.pW, isMax).
						Build()
					require.NoError(t, err)
					got := runICBPool(t, h, pool, prog, inN, outN)
					// max is exact; avg differs only by fp32 summation order and the division.
					tol := 1e-5
					if isMax {
						tol = 0
					}
					assertClose(t, got, ref["y"].Data, tol, "Pool2D "+mode+" "+c.name)
				})
			}
		}
	})
}

func TestConv2D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		batch := 1
		inChan := 2
		outChan := 4
		inH := 8
		inW := 8
		kH := 3
		kW := 3
		sH := 1
		sW := 1
		pH := 1
		pW := 1

		outH := (inH-kH+2*pH)/sH + 1
		outW := (inW-kW+2*pW)/sW + 1

		inSize := batch * inChan * inH * inW
		wSize := outChan * inChan * kH * kW
		biasSize := outChan
		outSize := batch * outChan * outH * outW

		inData := harness.GenerateRandomFloats(101, inSize, -1.0, 1.0)
		wData := harness.GenerateRandomFloats(102, wSize, -0.5, 0.5)
		biasData := harness.GenerateRandomFloats(103, biasSize, -0.2, 0.2)

		dIn := h.AllocAndUploadFloats(t, inData)
		dW := h.AllocAndUploadFloats(t, wData)
		dBias := h.AllocAndUploadFloats(t, biasData)
		dOut := h.AllocDevice(t, int64(outSize*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dW)
			_ = h.Driver.Free(dBias)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.view(%d, %d, %d, %d)
w = w_val.view(%d, %d, %d, %d)
b = bias_val.view(%d)
out = torch.nn.functional.conv2d(x, w, b, stride=(%d, %d), padding=(%d, %d))
result = out.view(-1).numpy()
`, batch, inChan, inH, inW, outChan, inChan, kH, kW, outChan, sH, sW, pH, pW)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": inData, "w_val": wData, "bias_val": biasData})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.Conv2D(h.Ctx, dIn, dW, dBias, dOut, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, outSize)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < outSize; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("ICBConv2D_LargeLayersMatchDirect", func(t *testing.T) {
		for _, tc := range []struct {
			name                             string
			batch, inChan, outChan, inH, inW int
			kH, kW, sH, sW, pH, pW           int
		}{
			{"unet_3x3s1p1_320", 1, 320, 320, 16, 16, 3, 3, 1, 1, 1, 1},
			{"downsample_3x3s2p1_ragged", 1, 64, 96, 17, 13, 3, 3, 2, 2, 1, 1},
			{"pointwise_1x1_640", 1, 640, 320, 8, 8, 1, 1, 1, 1, 0, 0},
			{"k_not_mult4_batch2", 2, 5, 48, 13, 11, 3, 3, 1, 1, 1, 1},
			{"stem_7x7s2p3", 1, 3, 64, 32, 32, 7, 7, 2, 2, 3, 3},
			{"tall_oc_300", 1, 32, 300, 9, 9, 3, 3, 1, 1, 1, 1},
		} {
			t.Run(tc.name, func(t *testing.T) {
				outH := (tc.inH+2*tc.pH-tc.kH)/tc.sH + 1
				outW := (tc.inW+2*tc.pW-tc.kW)/tc.sW + 1
				inN := tc.batch * tc.inChan * tc.inH * tc.inW
				wN := tc.outChan * tc.inChan * tc.kH * tc.kW
				outN := tc.batch * tc.outChan * outH * outW
				offIn, offW, offB, offOut := 0, inN, inN+wN, inN+wN+tc.outChan
				poolFloats := offOut + outN

				mk := func() backend.DevicePtr {
					pool := make([]float32, poolFloats)
					for i := 0; i < inN; i++ {
						pool[offIn+i] = float32(math.Sin(float64(i)*0.037)) * 1.7
					}
					for i := 0; i < wN; i++ {
						pool[offW+i] = float32(math.Cos(float64(i)*0.0211)) * 0.1
					}
					for i := 0; i < tc.outChan; i++ {
						pool[offB+i] = 0.1 * float32(i%5)
					}
					for i := 0; i < outN; i++ {
						pool[offOut+i] = -999.0
					}
					return h.AllocAndUploadFloats(t, pool)
				}
				fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
					return p.Offset(int64(off)*4, int64(cnt)*4)
				}

				refPool := mk()
				defer func() { _ = h.Driver.Free(refPool) }()
				require.NoError(t, h.MathEng.Conv2D(h.Ctx,
					fl(refPool, offIn, inN), fl(refPool, offW, wN), fl(refPool, offB, tc.outChan), fl(refPool, offOut, outN),
					tc.batch, tc.inChan, tc.outChan, tc.inH, tc.inW,
					tc.kH, tc.kW, tc.sH, tc.sW, tc.pH, tc.pW))
				h.Synchronize(t)
				want := h.DownloadFloats(t, fl(refPool, offOut, outN), outN)

				icbPool := mk()
				defer func() { _ = h.Driver.Free(icbPool) }()
				dW, err := h.Driver.Alloc(4096)
				require.NoError(t, err)
				defer h.Driver.Free(dW)
				prog, err := gprogram.NewProgramBuilder().
					Conv2D(uint64(offIn), uint64(offW), uint64(offB), uint64(offOut),
						tc.batch, tc.inChan, tc.outChan, tc.inH, tc.inW,
						tc.kH, tc.kW, tc.sH, tc.sW, tc.pH, tc.pW, true).
					Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
					gcompile.PlannedBuffers{ActPool: icbPool, Weights: dW})
				require.NoError(t, err)
				require.Equal(t, 1, compiled.NumCommands)
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)
				got := h.DownloadFloats(t, fl(icbPool, offOut, outN), outN)
				require.Truef(t, allFinite(got), "conv2d NaN/Inf")

				var ss float64
				for _, v := range want {
					ss += float64(v) * float64(v)
				}
				rms := math.Sqrt(ss / float64(len(want)))
				for i := range want {
					require.InDeltaf(t, want[i], got[i], 1.2e-2*rms+1e-4, "out[%d] (outHxW %dx%d, rms %.3g)", i, outH, outW, rms)
				}
			})
		}
	})

	t.Run("ICBConv2D_MatchesMathEngine", func(t *testing.T) {
		for _, tc := range []struct {
			name                             string
			batch, inChan, outChan, inH, inW int
			kH, kW, sH, sW, pH, pW           int
			bias                             bool
		}{
			{"3x3s1p1_bias", 1, 4, 8, 9, 7, 3, 3, 1, 1, 1, 1, true},
			{"3x3s1p1_zerobias", 2, 8, 8, 6, 6, 3, 3, 1, 1, 1, 1, false},
			{"1x1s1p0", 1, 16, 4, 5, 5, 1, 1, 1, 1, 0, 0, true},
			{"3x3s2p1_downsample", 1, 4, 12, 8, 8, 3, 3, 2, 2, 1, 1, true},
			{"asymmetric_k3x1_s1x2_p1x0", 1, 4, 8, 7, 9, 3, 1, 1, 2, 1, 0, true},
			{"7x7s2p3_stem", 1, 3, 8, 16, 16, 7, 7, 2, 2, 3, 3, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				outH := (tc.inH+2*tc.pH-tc.kH)/tc.sH + 1
				outW := (tc.inW+2*tc.pW-tc.kW)/tc.sW + 1
				inN := tc.batch * tc.inChan * tc.inH * tc.inW
				wN := tc.outChan * tc.inChan * tc.kH * tc.kW
				outN := tc.batch * tc.outChan * outH * outW

				offIn, offW, offB, offOut := 0, inN, inN+wN, inN+wN+tc.outChan
				poolFloats := offOut + outN

				mk := func() backend.DevicePtr {
					pool := make([]float32, poolFloats)
					for i := 0; i < inN; i++ {
						pool[offIn+i] = float32(math.Sin(float64(i)*0.037)) * 1.7
					}
					for i := 0; i < wN; i++ {
						pool[offW+i] = float32(math.Cos(float64(i)*0.021)) * 0.4
					}
					for i := 0; i < tc.outChan; i++ {
						if tc.bias {
							pool[offB+i] = 0.1 * float32(i%5)
						} else {
							pool[offB+i] = 0
						}
					}
					for i := 0; i < outN; i++ {
						pool[offOut+i] = -999.0
					}
					return h.AllocAndUploadFloats(t, pool)
				}
				fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
					return p.Offset(int64(off)*4, int64(cnt)*4)
				}

				refPool := mk()
				defer func() { _ = h.Driver.Free(refPool) }()
				refBias := fl(refPool, offB, tc.outChan)
				require.NoError(t, h.MathEng.Conv2D(h.Ctx,
					fl(refPool, offIn, inN), fl(refPool, offW, wN), refBias, fl(refPool, offOut, outN),
					tc.batch, tc.inChan, tc.outChan, tc.inH, tc.inW,
					tc.kH, tc.kW, tc.sH, tc.sW, tc.pH, tc.pW))
				h.Synchronize(t)
				want := h.DownloadFloats(t, fl(refPool, offOut, outN), outN)

				icbPool := mk()
				defer func() { _ = h.Driver.Free(icbPool) }()
				dW, err := h.Driver.Alloc(4096)
				require.NoError(t, err)
				defer h.Driver.Free(dW)

				prog, err := gprogram.NewProgramBuilder().
					Conv2D(uint64(offIn), uint64(offW), uint64(offB), uint64(offOut),
						tc.batch, tc.inChan, tc.outChan, tc.inH, tc.inW,
						tc.kH, tc.kW, tc.sH, tc.sW, tc.pH, tc.pW, true).
					Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
					gcompile.PlannedBuffers{ActPool: icbPool, Weights: dW})
				require.NoError(t, err)
				require.Equal(t, 1, compiled.NumCommands)
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands,
					h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)
				got := h.DownloadFloats(t, fl(icbPool, offOut, outN), outN)

				require.Truef(t, allFinite(got), "conv2d NaN/Inf: %v", got[:min(8, len(got))])
				for i := range want {
					require.InDeltaf(t, want[i], got[i], 1e-5, "out[%d] (outHxW %dx%d)", i, outH, outW)
				}
			})
		}
	})

	t.Run("ICBConv2D_SplitMatchesUnsplit", func(t *testing.T) {
		// Convolutions over the compiler's per-command budget (CONV_2_D_COMMAND_FLOPS) compile to several commands over
		// channel ranges or batch items. Each output of the fp32 kernel is the same reduction in the same order as the
		// math engine's one unsplit dispatch, so those results are bit-identical; the matrix-unit kernel a device with
		// Conv2DWMMA compiles to by default meets the same result within its fp16 operand precision.
		for _, tc := range []struct {
			name                             string
			batch, inChan, outChan, inH, inW int
			commands                         int
		}{
			{"sdxl_3x3_2560to1280_32x32_two_channel_ranges", 1, 2560, 1280, 32, 32, 2},
			{"batch2_3x3_32to32_1024x1024_one_command_per_item", 2, 32, 32, 1024, 1024, 2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				inN := tc.batch * tc.inChan * tc.inH * tc.inW
				wN := tc.outChan * tc.inChan * 9
				outN := tc.batch * tc.outChan * tc.inH * tc.inW
				offW, offB, offOut := inN, inN+wN, inN+wN+tc.outChan
				ws := float32(1 / math.Sqrt(float64(tc.inChan*9)))
				pool := make([]float32, offOut+outN)
				copy(pool, harness.GenerateRandomFloats(7301, inN, -1, 1))
				copy(pool[offW:], harness.GenerateRandomFloats(7302, wN, -ws, ws))
				copy(pool[offB:], harness.GenerateRandomFloats(7303, tc.outChan, -0.3, 0.3))

				ref := h.AllocAndUploadFloats(t, pool)
				defer func() { _ = h.Driver.Free(ref) }()
				fl := func(off, cnt int) backend.DevicePtr { return ref.Offset(int64(off)*4, int64(cnt)*4) }
				require.NoError(t, h.MathEng.Conv2D(h.Ctx, fl(0, inN), fl(offW, wN), fl(offB, tc.outChan), fl(offOut, outN),
					tc.batch, tc.inChan, tc.outChan, tc.inH, tc.inW, 3, 3, 1, 1, 1, 1))
				h.Synchronize(t)
				want := h.DownloadFloats(t, fl(offOut, outN), outN)

				run := func(t *testing.T, fullPrecision bool) []float32 {
					prog, err := gprogram.NewProgramBuilder().
						Conv2D(0, uint64(offW), uint64(offB), uint64(offOut),
							tc.batch, tc.inChan, tc.outChan, tc.inH, tc.inW, 3, 3, 1, 1, 1, 1, true).
						Build()
					require.NoError(t, err)
					d := h.AllocAndUploadFloats(t, pool)
					defer func() { _ = h.Driver.Free(d) }()
					dW, err := h.Driver.Alloc(4096)
					require.NoError(t, err)
					defer func() { _ = h.Driver.Free(dW) }()
					c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
						gcompile.PlannedBuffers{ActPool: d, Weights: dW, FullPrecisionConv: fullPrecision})
					require.NoError(t, err)
					defer c.Release()
					require.Equal(t, tc.commands, c.NumCommands)
					require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
					require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
					h.Synchronize(t)
					return h.DownloadFloats(t, d.Offset(int64(offOut)*4, int64(outN)*4), outN)
				}

				t.Run("the fp32 kernel is bit-identical", func(t *testing.T) {
					got := run(t, true)
					mismatches, first := 0, -1
					for i := range want {
						if got[i] != want[i] {
							if first < 0 {
								first = i
							}
							mismatches++
						}
					}
					assert.Zerof(t, mismatches, "%d of %d outputs differ, the first at %d", mismatches, outN, first)
				})
				t.Run("the kernel the compiler picks meets the eager result", func(t *testing.T) {
					// on a device with Conv2DWMMA that is the fp16-operand convolution, which keeps about 3 decimal digits
					assertCloseRMS(t, run(t, false), want, 1e-2, "Conv2D split "+tc.name)
				})
			})
		}
	})

	t.Run("ICBConv2D_RejectsMissingBias", func(t *testing.T) {
		_, err := gprogram.NewProgramBuilder().
			Conv2D(0, 1024, 0, 4096, 1, 4, 8, 8, 8, 3, 3, 1, 1, 1, 1, true).
			Build()
		require.Error(t, err)
		require.Contains(t, err.Error(), "biasOffset is required")
	})

	t.Run("ICBConv2D_RejectsUnpackableGeometry", func(t *testing.T) {
		_, err := gprogram.NewProgramBuilder().
			Conv2D(0, 1024, 2048, 4096, 1, 4, 8, 64, 64, 17, 3, 1, 1, 1, 1, true).
			Build()
		require.Error(t, err)
		require.Contains(t, err.Error(), "out of range")
	})

	t.Run("TorchConv2DAsymmetric", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []conv2dCase{
			{"k1x3_pad0x1", 1, 6, 10, 9, 14, 1, 3, 1, 1, 0, 1},
			{"k3x1_pad1x0_batch2", 2, 5, 9, 13, 7, 3, 1, 1, 1, 1, 0},
			{"k3x5_s1x2_p1x2", 2, 7, 13, 12, 17, 3, 5, 1, 2, 1, 2},
			{"k5x3_s2x1_p2x0", 1, 3, 17, 18, 11, 5, 3, 2, 1, 2, 0},
			{"k3x3_s3_p0_ragged", 1, 4, 8, 16, 19, 3, 3, 3, 3, 0, 0},
			{"k2x2_s2_oc_below_tile", 3, 2, 3, 7, 9, 2, 2, 2, 2, 0, 0},
		} {
			t.Run(c.name, func(t *testing.T) {
				outH, outW := c.outDims()
				in := harness.GenerateRandomFloats(7101, c.batch*c.inChan*c.inH*c.inW, -1, 1)
				w := harness.GenerateRandomFloats(7102, c.outChan*c.inChan*c.kH*c.kW, -0.5, 0.5)
				bias := harness.GenerateRandomFloats(7103, c.outChan, -0.3, 0.3)
				ref := env.Run(t, torchConv2dScript, c.params(), map[string]torchref.Tensor{
					"x": torchref.T(in, len(in)), "w": torchref.T(w, len(w)), "b": torchref.T(bias, len(bias))})

				nOut := c.batch * c.outChan * outH * outW
				require.Len(t, ref["y"].Data, nOut)
				dIn := h.AllocAndUploadFloats(t, in)
				dW := h.AllocAndUploadFloats(t, w)
				dB := h.AllocAndUploadFloats(t, bias)
				dO := h.AllocDevice(t, int64(nOut*4))
				defer func() {
					_ = h.Driver.Free(dIn)
					_ = h.Driver.Free(dW)
					_ = h.Driver.Free(dB)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.Conv2D(h.Ctx, dIn, dW, dB, dO,
					c.batch, c.inChan, c.outChan, c.inH, c.inW, c.kH, c.kW, c.sH, c.sW, c.pH, c.pW))
				h.Synchronize(t)
				// fp32 accumulation over at most 7*15 terms: summation-order noise only.
				assertClose(t, h.DownloadFloats(t, dO, nOut), ref["y"].Data, 1e-4, "Conv2D "+c.name)
			})
		}
	})

	t.Run("TorchConv2DWMMA", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		// Shapes of the implicit-GEMM WMMA convolution, which the compiler takes under the Conv2DWMMA capability;
		// without it the same program compiles to the fp32 direct kernel, and both meet the reference.

		for _, c := range []conv2dCase{
			{"unet_3x3s1p1_320", 1, 320, 320, 16, 16, 3, 3, 1, 1, 1, 1},
			{"downsample_3x3s2p1_ragged", 1, 64, 96, 17, 13, 3, 3, 2, 2, 1, 1},
			{"pointwise_1x1_640", 1, 640, 320, 8, 8, 1, 1, 1, 1, 0, 0},
			{"k_not_mult4_batch2", 2, 5, 48, 13, 11, 3, 3, 1, 1, 1, 1},
			{"stem_7x7s2p3", 1, 3, 64, 32, 32, 7, 7, 2, 2, 3, 3},
			{"tall_oc_300", 1, 32, 300, 9, 9, 3, 3, 1, 1, 1, 1},
			{"asym_3x5_s1x2_p1x2", 2, 16, 40, 12, 18, 3, 5, 1, 2, 1, 2},
			{"pixels_65_tile_edge", 1, 32, 33, 5, 13, 3, 3, 1, 1, 1, 1},
		} {
			t.Run(c.name, func(t *testing.T) {
				outH, outW := c.outDims()
				inN := c.batch * c.inChan * c.inH * c.inW
				wN := c.outChan * c.inChan * c.kH * c.kW
				outN := c.batch * c.outChan * outH * outW
				offW, offB, offOut := inN, inN+wN, inN+wN+c.outChan

				in := harness.GenerateRandomFloats(7201, inN, -1.5, 1.5)
				// Weight scale 1/sqrt(fan-in) keeps the output O(1) for every reduction length.
				ws := float32(1 / math.Sqrt(float64(c.inChan*c.kH*c.kW)))
				w := harness.GenerateRandomFloats(7202, wN, -ws, ws)
				bias := harness.GenerateRandomFloats(7203, c.outChan, -0.3, 0.3)
				ref := env.Run(t, torchConv2dScript, c.params(), map[string]torchref.Tensor{
					"x": torchref.T(in, len(in)), "w": torchref.T(w, len(w)), "b": torchref.T(bias, len(bias))})
				require.Len(t, ref["y"].Data, outN)

				pool := make([]float32, offOut+outN)
				copy(pool, in)
				copy(pool[offW:], w)
				copy(pool[offB:], bias)
				for i := 0; i < outN; i++ {
					pool[offOut+i] = -999
				}
				prog, err := gprogram.NewProgramBuilder().
					Conv2D(0, uint64(offW), uint64(offB), uint64(offOut),
						c.batch, c.inChan, c.outChan, c.inH, c.inW,
						c.kH, c.kW, c.sH, c.sW, c.pH, c.pW, true).
					Build()
				require.NoError(t, err)
				got := runICBPool(t, h, pool, prog, offOut, outN)
				assertCloseRMS(t, got, ref["y"].Data, 1e-2, "Conv2D WMMA "+c.name)
			})
		}
	})

	t.Run("TorchConv2D", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		for _, c := range []struct {
			name                                string
			batch, inC, outC, inH, inW, k, s, p int
		}{
			{"3x3_same", 1, 8, 20, 16, 16, 3, 1, 1},
			{"1x1", 2, 12, 6, 8, 8, 1, 1, 0},
			{"3x3_stride2", 1, 4, 8, 15, 15, 3, 2, 1},
		} {
			t.Run(c.name, func(t *testing.T) {
				outH := (c.inH+2*c.p-c.k)/c.s + 1
				outW := (c.inW+2*c.p-c.k)/c.s + 1
				in := harness.GenerateRandomFloats(6301, c.batch*c.inC*c.inH*c.inW, -1, 1)
				w := harness.GenerateRandomFloats(6302, c.outC*c.inC*c.k*c.k, -0.5, 0.5)
				bias := harness.GenerateRandomFloats(6303, c.outC, -0.2, 0.2)

				ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32).reshape(int(p["B"]), int(p["IC"]), int(p["IH"]), int(p["IW"]))
w = torch.tensor(ins["w"], dtype=torch.float32).reshape(int(p["OC"]), int(p["IC"]), int(p["K"]), int(p["K"]))
b = torch.tensor(ins["b"], dtype=torch.float32)
y = torch.nn.functional.conv2d(x, w, b, stride=int(p["S"]), padding=int(p["P"]))
protocol.save(y=y.reshape(-1))
`, map[string]any{"B": c.batch, "IC": c.inC, "OC": c.outC, "IH": c.inH, "IW": c.inW,
					"K": c.k, "S": c.s, "P": c.p},
					map[string]torchref.Tensor{
						"x": torchref.T(in, len(in)), "w": torchref.T(w, len(w)), "b": torchref.T(bias, len(bias))})

				dIn := h.AllocAndUploadFloats(t, in)
				dW := h.AllocAndUploadFloats(t, w)
				dB := h.AllocAndUploadFloats(t, bias)
				nOut := c.batch * c.outC * outH * outW
				dO := h.AllocDevice(t, int64(nOut*4))
				defer func() {
					_ = h.Driver.Free(dIn)
					_ = h.Driver.Free(dW)
					_ = h.Driver.Free(dB)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.Conv2D(h.Ctx, dIn, dW, dB, dO,
					c.batch, c.inC, c.outC, c.inH, c.inW, c.k, c.k, c.s, c.s, c.p, c.p))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, nOut), ref["y"].Data, 5e-5, "Conv2D "+c.name)
			})
		}
	})
}

func TestConvTranspose2D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
		return p.Offset(int64(off)*4, int64(cnt)*4)
	}
	fill := func(pool []float32, off, n int, f func(int) float32) {
		for i := 0; i < n; i++ {
			pool[off+i] = f(i)
		}
	}
	runICB := func(t *testing.T, pool []float32, build func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder,
		readOff, readN int) []float32 {
		t.Helper()
		d := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(d) }()
		dW, err := h.Driver.Alloc(4096)
		require.NoError(t, err)
		defer h.Driver.Free(dW)
		prog, err := build(gprogram.NewProgramBuilder()).Build()
		require.NoError(t, err)
		c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
			gcompile.PlannedBuffers{ActPool: d, Weights: dW})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)
		return h.DownloadFloats(t, fl(d, readOff, readN), readN)
	}
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		batch := 1
		inChan := 4
		outChan := 2
		inH := 4
		inW := 4
		kH := 3
		kW := 3
		sH := 2
		sW := 2
		pH := 1
		pW := 1

		outH := (inH-1)*sH - 2*pH + kH
		outW := (inW-1)*sW - 2*pW + kW

		inSize := batch * inChan * inH * inW
		wSize := inChan * outChan * kH * kW
		biasSize := outChan
		outSize := batch * outChan * outH * outW

		inData := harness.GenerateRandomFloats(201, inSize, -1.0, 1.0)
		wData := harness.GenerateRandomFloats(202, wSize, -0.5, 0.5)
		biasData := harness.GenerateRandomFloats(203, biasSize, -0.2, 0.2)

		dIn := h.AllocAndUploadFloats(t, inData)
		dW := h.AllocAndUploadFloats(t, wData)
		dBias := h.AllocAndUploadFloats(t, biasData)
		dOut := h.AllocDevice(t, int64(outSize*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dW)
			_ = h.Driver.Free(dBias)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.view(%d, %d, %d, %d)
w = w_val.view(%d, %d, %d, %d)
b = bias_val.view(%d)
out = torch.nn.functional.conv_transpose2d(x, w, b, stride=(%d, %d), padding=(%d, %d))
result = out.view(-1).numpy()
`, batch, inChan, inH, inW, inChan, outChan, kH, kW, outChan, sH, sW, pH, pW)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": inData, "w_val": wData, "bias_val": biasData})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.ConvTranspose2D(h.Ctx, dIn, dW, dBias, dOut, batch, inChan, outChan, inH, inW, kH, kW, sH, sW, pH, pW)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, outSize)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < outSize; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("ICBMatchesMathEngine", func(t *testing.T) {
		const batch, inC, outC, inH, inW = 1, 4, 6, 5, 5
		const kH, kW, sH, sW, pH, pW = 3, 3, 2, 2, 1, 1
		outH := (inH-1)*sH - 2*pH + kH
		outW := (inW-1)*sW - 2*pW + kW
		inN, wN, outN := batch*inC*inH*inW, inC*outC*kH*kW, batch*outC*outH*outW
		offW, offB, offOut := inN, inN+wN, inN+wN+outC
		pool := make([]float32, offOut+outN)
		fill(pool, 0, inN, func(i int) float32 { return float32(math.Sin(float64(i) * 0.03)) })
		fill(pool, offW, wN, func(i int) float32 { return float32(math.Cos(float64(i)*0.05)) * 0.3 })
		fill(pool, offB, outC, func(i int) float32 { return 0.05 * float32(i) })

		ref := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(ref) }()
		require.NoError(t, h.MathEng.ConvTranspose2D(h.Ctx, fl(ref, 0, inN), fl(ref, offW, wN),
			fl(ref, offB, outC), fl(ref, offOut, outN),
			batch, inC, outC, inH, inW, kH, kW, sH, sW, pH, pW))
		h.Synchronize(t)
		want := h.DownloadFloats(t, fl(ref, offOut, outN), outN)

		got := runICB(t, pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.ConvTranspose2D(0, uint64(offW), uint64(offB), uint64(offOut),
				batch, inC, outC, inH, inW, kH, kW, sH, sW, pH, pW, true)
		}, offOut, outN)
		require.True(t, allFinite(got))
		for i := range want {
			require.InDeltaf(t, want[i], got[i], 1e-5, "convT[%d]", i)
		}
	})
}

func TestComputeEulerSchedule(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		numTrainTimesteps := 1000
		numInferenceSteps := 20
		betaStart := float32(0.00085)
		betaEnd := float32(0.012)

		dTimesteps := h.AllocDevice(t, int64(numInferenceSteps*4))
		dSigmas := h.AllocDevice(t, int64((numInferenceSteps+1)*4))
		dDtCoeffs := h.AllocDevice(t, int64(numInferenceSteps*4))
		dSq1m := h.AllocDevice(t, int64(numInferenceSteps*4))
		dSqa := h.AllocDevice(t, int64(numInferenceSteps*4))

		defer func() {
			_ = h.Driver.Free(dTimesteps)
			_ = h.Driver.Free(dSigmas)
			_ = h.Driver.Free(dDtCoeffs)
			_ = h.Driver.Free(dSq1m)
			_ = h.Driver.Free(dSqa)
		}()

		pyScript := `
import torch
import numpy as np

betas = torch.linspace(0.00085**0.5, 0.012**0.5, 1000, dtype=torch.float32) ** 2
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
sigmas = ((1 - alphas_cumprod) / alphas_cumprod) ** 0.5

timesteps = np.linspace(0, 1000 - 1, 20, dtype=float)[::-1].copy()
sigmas_interp = np.interp(timesteps, np.arange(0, len(sigmas)), sigmas.numpy())
sigmas_interp = np.append(sigmas_interp, 0.0)

result = sigmas_interp[:-1].astype(np.float32)
`
		refSigmas := harness.RunPyTorchReference(t, pyScript, nil)

		for i := 0; i < numIters; i++ {
			err := h.MathEng.ComputeEulerSchedule(
				h.Ctx,
				dTimesteps,
				dSigmas,
				dDtCoeffs,
				dSq1m,
				dSqa,
				numTrainTimesteps,
				numInferenceSteps,
				betaStart,
				betaEnd,
			)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualSigmas := h.DownloadFloats(t, dSigmas, numInferenceSteps)
		harness.AssertCosineSimilarity(t, actualSigmas, refSigmas, 0.999999)
		for i := 0; i < numInferenceSteps; i++ {
			assert.InDelta(t, refSigmas[i], actualSigmas[i], 1e-4, fmt.Sprintf("sigma drift at step %d", i))
		}
	})

	t.Run("ICBEulerSchedule_MatchMathEngine", func(t *testing.T) {
		const steps, trainSteps = 20, 1000
		offSched := 0
		poolFloats := 5 * steps

		mk := func() backend.DevicePtr {
			pool := make([]float32, poolFloats)
			return h.AllocAndUploadFloats(t, pool)
		}
		fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
			return p.Offset(int64(off)*4, int64(cnt)*4)
		}

		refPool := mk()
		defer func() { _ = h.Driver.Free(refPool) }()
		require.NoError(t, h.MathEng.ComputeEulerSchedule(h.Ctx,
			fl(refPool, offSched, steps), fl(refPool, offSched+steps, steps),
			fl(refPool, offSched+2*steps, steps), fl(refPool, offSched+3*steps, steps),
			fl(refPool, offSched+4*steps, steps), trainSteps, steps, 0.00085, 0.012))
		h.Synchronize(t)
		wantSched := h.DownloadFloats(t, fl(refPool, offSched, 5*steps), 5*steps)

		icbPool := mk()
		defer func() { _ = h.Driver.Free(icbPool) }()
		dW, err := h.Driver.Alloc(4096)
		require.NoError(t, err)
		defer h.Driver.Free(dW)

		prog, err := gprogram.NewProgramBuilder().
			ComputeEulerSchedule(uint64(offSched), uint64(offSched+steps), uint64(offSched+2*steps),
				uint64(offSched+3*steps), uint64(offSched+4*steps), trainSteps, steps, 0.00085, 0.012).
			Build()
		require.NoError(t, err)
		compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
			gcompile.PlannedBuffers{ActPool: icbPool, Weights: dW})
		require.NoError(t, err)
		require.Equal(t, 1, compiled.NumCommands)
		require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands,
			h.Ctx.Stream, compiled.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)

		gotSched := h.DownloadFloats(t, fl(icbPool, offSched, 5*steps), 5*steps)
		for i := range wantSched {
			require.InDeltaf(t, wantSched[i], gotSched[i], 1e-6, "euler schedule elem %d", i)
		}
	})

	t.Run("TorchComputeEulerSchedule", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []diffSchedCase{
			{"sd15_1000x20", 1000, 20, 0.00085, 0.012},
			{"sd15_1000x50", 1000, 50, 0.00085, 0.012},
			{"sd15_1000x30", 1000, 30, 0.00085, 0.012},
			{"sd15_1000x100", 1000, 100, 0.00085, 0.012},
			{"sd15_1000x250", 1000, 250, 0.00085, 0.012},
			{"single_step", 1000, 1, 0.00085, 0.012},
			{"two_steps", 1000, 2, 0.00085, 0.012},
			{"four_steps", 1000, 4, 0.00085, 0.012},
			{"train500_x20_wide_beta", 500, 20, 0.0001, 0.02},
			{"train1024_x40_max_table", 1024, 40, 0.00085, 0.012},
		}
		var train, steps []int
		var bs, be []float64
		totalSteps := 0
		for _, c := range cases {
			train = append(train, c.train)
			steps = append(steps, c.steps)
			bs = append(bs, float64(c.bs))
			be = append(be, float64(c.be))
			totalSteps += c.steps
		}
		ref := env.Run(t, pyDiffEulerSchedule, map[string]any{
			"train": train, "steps": steps, "beta_start": bs, "beta_end": be}, nil)
		require.Len(t, ref["ts"].Data, totalSteps)
		require.Len(t, ref["sig"].Data, totalSteps+len(cases))
		require.Len(t, ref["dt"].Data, totalSteps)
		require.Len(t, ref["s1m"].Data, totalSteps)
		require.Len(t, ref["sa"].Data, totalSteps)

		offN, offSig := 0, 0
		for _, c := range cases {
			n := c.steps
			wantTS := ref["ts"].Data[offN : offN+n]
			wantSig := ref["sig"].Data[offSig : offSig+n+1]
			wantDT := ref["dt"].Data[offN : offN+n]
			wantS1M := ref["s1m"].Data[offN : offN+n]
			wantSA := ref["sa"].Data[offN : offN+n]
			offN += n
			offSig += n + 1

			// Pool: five regions of stride S floats [timesteps, sigmas, dt, s1m, sa] with a poisoned gap after each to catch out-of-range writes.
			S := n + 8
			newPool := func() []float32 { return diffConst(5*S, diffSentinel) }

			check := func(t *testing.T, pool []float32) {
				require.Len(t, pool, 5*S)
				region := func(k int) []float32 { return pool[k*S : (k+1)*S] }
				gap := func(what string, v []float32, valid int) {
					for i := valid; i < S; i++ {
						assert.Equalf(t, diffSentinel, v[i], "%s: write outside its %d outputs at %d", what, valid, i)
					}
				}
				// cumprod of 1000 float32 factors loses ~7e-5 relative at the smallest timesteps, so rtol is 2e-4.
				const rtol = 2e-4

				ts := region(0)
				for i := 0; i < n; i++ {
					assert.Equalf(t, int32(wantTS[i]), int32(math.Float32bits(ts[i])), "timestep %d", i)
				}
				gap("timesteps", ts, n)

				sig := region(1)
				for i := 0; i <= n; i++ {
					assert.InDeltaf(t, wantSig[i], sig[i], rtol*math.Abs(float64(wantSig[i]))+1e-6, "sigma %d", i)
				}
				gap("sigmas", sig, n+1)

				dt := region(2)
				for i := 0; i < n; i++ {
					local := math.Max(math.Abs(float64(wantSig[i])), math.Abs(float64(wantSig[i+1])))
					assert.InDeltaf(t, wantDT[i], dt[i], rtol*local+1e-6, "dt coeff %d", i)
				}
				gap("dt", dt, n)

				s1m, sa := region(3), region(4)
				for i := 0; i < n; i++ {
					assert.InDeltaf(t, wantS1M[i], s1m[i], rtol*math.Abs(float64(wantS1M[i]))+1e-6, "sqrt(1-alpha) %d", i)
					assert.InDeltaf(t, wantSA[i], sa[i], rtol*math.Abs(float64(wantSA[i]))+1e-6, "sqrt(alpha) %d", i)
				}
				gap("sqrt1m", s1m, n)
				gap("sqrta", sa, n)
			}

			t.Run(c.name+"/eager", func(t *testing.T) {
				d := h.AllocAndUploadFloats(t, newPool())
				defer diffFreeAll(h, d)
				at := func(k int) backend.DevicePtr { return d.Offset(int64(k*S)*4, int64(S)*4) }
				require.NoError(t, h.MathEng.ComputeEulerSchedule(h.Ctx, at(0), at(1), at(2), at(3), at(4),
					c.train, c.steps, c.bs, c.be))
				h.Synchronize(t)
				check(t, h.DownloadFloats(t, d, 5*S))
			})

			t.Run(c.name+"/icb", func(t *testing.T) {
				prog, err := gprogram.NewProgramBuilder().
					ComputeEulerSchedule(0, uint64(S), uint64(2*S), uint64(3*S), uint64(4*S),
						c.train, c.steps, c.bs, c.be).Build()
				require.NoError(t, err)
				check(t, runICBPool(t, h, newPool(), prog, 0, 5*S))
			})
		}
	})
}

func TestTransposePermute(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	fl := func(p backend.DevicePtr, off, cnt int) backend.DevicePtr {
		return p.Offset(int64(off)*4, int64(cnt)*4)
	}
	fill := func(pool []float32, off, n int, f func(int) float32) {
		for i := 0; i < n; i++ {
			pool[off+i] = f(i)
		}
	}
	runICB := func(t *testing.T, pool []float32, build func(*gprogram.ProgramBuilder) *gprogram.ProgramBuilder,
		readOff, readN int) []float32 {
		t.Helper()
		d := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(d) }()
		dW, err := h.Driver.Alloc(4096)
		require.NoError(t, err)
		defer h.Driver.Free(dW)
		prog, err := build(gprogram.NewProgramBuilder()).Build()
		require.NoError(t, err)
		c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
			gcompile.PlannedBuffers{ActPool: d, Weights: dW})
		require.NoError(t, err)
		require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
		require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
		h.Synchronize(t)
		return h.DownloadFloats(t, fl(d, readOff, readN), readN)
	}
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		shape := []int{2, 3, 4, 5}
		perm := []int{0, 2, 1, 3}
		totalSize := 2 * 3 * 4 * 5

		inData := harness.GenerateRandomFloats(401, totalSize, -5.0, 5.0)

		dIn := h.AllocAndUploadFloats(t, inData)
		dOut := h.AllocDevice(t, int64(totalSize*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.view(%d, %d, %d, %d)
out = x.permute(%d, %d, %d, %d).contiguous()
result = out.view(-1).numpy()
`, shape[0], shape[1], shape[2], shape[3], perm[0], perm[1], perm[2], perm[3])
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": inData})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.TransposePermute(h.Ctx, dIn, dOut, shape, perm)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, totalSize)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < totalSize; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("ICBMatchesMathEngine", func(t *testing.T) {
		shape := []int{2, 4, 5, 3}
		perm := []int{0, 2, 1, 3}
		n := 2 * 4 * 5 * 3
		pool := make([]float32, 2*n)
		fill(pool, 0, n, func(i int) float32 { return float32(i) })

		ref := h.AllocAndUploadFloats(t, pool)
		defer func() { _ = h.Driver.Free(ref) }()
		require.NoError(t, h.MathEng.TransposePermute(h.Ctx, fl(ref, 0, n), fl(ref, n, n), shape, perm))
		h.Synchronize(t)
		want := h.DownloadFloats(t, fl(ref, n, n), n)

		got := runICB(t, pool, func(b *gprogram.ProgramBuilder) *gprogram.ProgramBuilder {
			return b.TransposePermute(0, uint64(n), shape, perm)
		}, n, n)
		for i := range want {
			require.InDeltaf(t, want[i], got[i], 0, "transpose[%d]", i)
		}
	})

	t.Run("ICBTransposePermute_RejectsBadPerm", func(t *testing.T) {
		_, err := gprogram.NewProgramBuilder().TransposePermute(0, 512, []int{2, 3, 4}, []int{0, 0, 1}).Build()
		require.Error(t, err)
		require.Contains(t, err.Error(), "permutation")

		_, err = gprogram.NewProgramBuilder().TransposePermute(0, 512, []int{2, 3}, []int{0, 1, 2}).Build()
		require.Error(t, err)
		require.Contains(t, err.Error(), "equal length")
	})
}

func TestConcat(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("ConcatAndSlice", func(t *testing.T) {
		outerDim := 4
		innerDimA := 32
		innerDimB := 16
		innerTotal := innerDimA + innerDimB

		a := harness.GenerateRandomFloats(601, outerDim*innerDimA, -2.0, 2.0)
		b := harness.GenerateRandomFloats(602, outerDim*innerDimB, -2.0, 2.0)

		dA := h.AllocAndUploadFloats(t, a)
		dB := h.AllocAndUploadFloats(t, b)
		dOut := h.AllocDevice(t, int64(outerDim*innerTotal*4))
		dSliceOut := h.AllocDevice(t, int64(outerDim*innerDimA*4))
		defer func() {
			_ = h.Driver.Free(dA)
			_ = h.Driver.Free(dB)
			_ = h.Driver.Free(dOut)
			_ = h.Driver.Free(dSliceOut)
		}()

		pyScript := fmt.Sprintf(`
A = a_val.view(%d, %d)
B = b_val.view(%d, %d)
out = torch.cat([A, B], dim=1)
result = out.view(-1).numpy()
`, outerDim, innerDimA, outerDim, innerDimB)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"a_val": a, "b_val": b})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.Concat(h.Ctx, dA, dB, dOut, outerDim, innerDimA, innerDimB)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, outerDim*innerTotal)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)

		for i := 0; i < numIters; i++ {
			err := h.MathEng.Slice(h.Ctx, dOut, dSliceOut, outerDim, innerTotal, 0, innerDimA)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualSlice := h.DownloadFloats(t, dSliceOut, outerDim*innerDimA)
		harness.AssertCosineSimilarity(t, actualSlice, a, 0.999999)
	})

	t.Run("TorchTensorConcat", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name   string
			dim    int
			shapes [][]int
		}{
			{"single_input_copy", 1, [][]int{{3, 5}}},
			{"two_way_dim0", 0, [][]int{{3, 4}, {5, 4}}},
			{"two_way_dim1", 1, [][]int{{4, 32}, {4, 16}}},
			{"two_way_dim1_ragged", 1, [][]int{{17, 33}, {17, 7}}},
			{"two_way_nchw_channels", 1, [][]int{{1, 4, 8, 8}, {1, 3, 8, 8}}},
			{"three_way_dim1", 1, [][]int{{4, 3}, {4, 5}, {4, 2}}},
			{"three_way_dim0", 0, [][]int{{2, 6}, {3, 6}, {1, 6}}},
			{"three_way_last_dim", 2, [][]int{{2, 3, 5}, {2, 3, 1}, {2, 3, 8}}},
			{"four_way_unet_channels", 1, [][]int{{2, 8, 4, 4}, {2, 4, 4, 4}, {2, 16, 4, 4}, {2, 1, 4, 4}}},
			{"five_way_dim2", 2, [][]int{{3, 2, 4}, {3, 2, 1}, {3, 2, 7}, {3, 2, 2}, {3, 2, 3}}},
		}

		inputs := map[string]torchref.Tensor{}
		data := map[string][][]float32{}
		params := make([]map[string]any, 0, len(cases))
		for ci, c := range cases {
			var per [][]float32
			for i, sh := range c.shapes {
				n := 1
				for _, d := range sh {
					n *= d
				}
				v := harness.GenerateRandomFloats(int64(11000+100*ci+i), n, -3, 3)
				per = append(per, v)
				inputs[fmt.Sprintf("%s_in%d", c.name, i)] = torchref.T(v, sh...)
			}
			data[c.name] = per
			params = append(params, map[string]any{"name": c.name, "dim": c.dim, "n": len(c.shapes)})
		}

		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
res = {}
for c in p["cases"]:
    xs = [torch.from_numpy(ins["%s_in%d" % (c["name"], i)].copy()) for i in range(c["n"])]
    res[c["name"]] = torch.cat(xs, dim=c["dim"])
protocol.save(**res)
`, map[string]any{"cases": params}, inputs)

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				want := ref[c.name]
				total := len(want.Data)
				var ptrs []backend.DevicePtr
				for _, v := range data[c.name] {
					p := h.AllocAndUploadFloats(t, v)
					ptrs = append(ptrs, p)
					defer func() { _ = h.Driver.Free(p) }()
				}
				dOut := h.AllocDevice(t, int64(total*4))
				defer func() { _ = h.Driver.Free(dOut) }()

				require.NoError(t, h.MathEng.TensorConcat(h.Ctx, ptrs, dOut, c.dim, c.shapes))
				h.Synchronize(t)
				assertExactF32(t, h.DownloadFloats(t, dOut, total), want.Data, "TensorConcat "+c.name)
			})
		}
	})
}

func TestNearestUpsample2D(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		batch := 1
		channels := 2
		inH := 4
		inW := 4
		scaleFactor := 2
		outH := inH * scaleFactor
		outW := inW * scaleFactor
		totalIn := batch * channels * inH * inW
		totalOut := batch * channels * outH * outW

		inData := harness.GenerateRandomFloats(701, totalIn, -2.0, 2.0)

		dIn := h.AllocAndUploadFloats(t, inData)
		dOut := h.AllocDevice(t, int64(totalOut*4))
		defer func() {
			_ = h.Driver.Free(dIn)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`
x = in_val.view(%d, %d, %d, %d)
out = torch.nn.functional.interpolate(x, scale_factor=%d, mode="nearest")
result = out.view(-1).numpy()
`, batch, channels, inH, inW, scaleFactor)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_val": inData})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.NearestUpsample2D(h.Ctx, dIn, dOut, batch, channels, inH, inW, scaleFactor)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, totalOut)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < totalOut; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})
}

func TestEulerStep(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		numElements := 1024
		sample := harness.GenerateRandomFloats(801, numElements, -3.0, 3.0)
		modelOut := harness.GenerateRandomFloats(802, numElements, -1.0, 1.0)
		dtCoeff := float32(0.1)

		dSample := h.AllocAndUploadFloats(t, sample)
		dModelOut := h.AllocAndUploadFloats(t, modelOut)
		dPrevSample := h.AllocDevice(t, int64(numElements*4))
		defer func() {
			_ = h.Driver.Free(dSample)
			_ = h.Driver.Free(dModelOut)
			_ = h.Driver.Free(dPrevSample)
		}()

		pyScript := fmt.Sprintf(`
s = sample_val.clone()
m = model_val.clone()
for _ in range(%d):
    s = s + m * %f
result = s.numpy()
`, numIters, dtCoeff)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"sample_val": sample, "model_val": modelOut})

		curSample := dSample
		curPrev := dPrevSample
		for i := 0; i < numIters; i++ {
			err := h.MathEng.EulerStep(h.Ctx, curSample, dModelOut, curPrev, numElements, 0, 0, 0, dtCoeff)
			require.NoError(t, err)
			curSample, curPrev = curPrev, curSample
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, curSample, numElements)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < numElements; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchEulerStep", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		sizes := []int{1, 7, 255, 256, 257, 1000, 4099, 100003}
		// dt is sigma_next - sigma: negative while denoising, 0 at a no-op step, one positive.
		dts := []float32{-0.0825, -0.3, -1.7, 0.0, -0.5, 0.25, -0.0125, -2.0}
		var sampleAll, modelAll []float32
		var dtF64 []float64
		for i, n := range sizes {
			sampleAll = append(sampleAll, harness.GenerateRandomFloats(int64(13000+2*i), n, -10, 10)...)
			modelAll = append(modelAll, harness.GenerateRandomFloats(int64(13001+2*i), n, -3, 3)...)
			dtF64 = append(dtF64, float64(dts[i]))
		}
		ref := env.Run(t, pyDiffEulerStep, map[string]any{"sizes": sizes, "dt": dtF64},
			map[string]torchref.Tensor{"sample": torchref.T(sampleAll, len(sampleAll)), "model": torchref.T(modelAll, len(modelAll))})
		require.Len(t, ref["out"].Data, len(sampleAll))

		off := 0
		for i, n := range sizes {
			sample, model := sampleAll[off:off+n], modelAll[off:off+n]
			want := ref["out"].Data[off : off+n]
			off += n
			dt := dts[i]
			t.Run(fmt.Sprintf("n%d_dt%g", n, dt), func(t *testing.T) {
				dS := h.AllocAndUploadFloats(t, sample)
				dM := h.AllocAndUploadFloats(t, model)
				// Poisoned output: a skipped element would keep this value.
				dO := h.AllocAndUploadFloats(t, diffConst(n, diffSentinel))
				defer diffFreeAll(h, dS, dM, dO)
				// alpha/sigma arguments are unused by the Euler update; non-zero values check they do not leak into the result.
				require.NoError(t, h.MathEng.EulerStep(h.Ctx, dS, dM, dO, n, 0.6, 0.8, 3.0, dt))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, n), want, 1e-5, "euler_step")
				assert.Equal(t, sample, h.DownloadFloats(t, dS, n), "sample modified")
			})
		}
	})
}

func TestCFGGuidance(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("MatchesPyTorch", func(t *testing.T) {
		numElements := 1024
		guidanceScale := float32(7.5)
		cond := harness.GenerateRandomFloats(901, numElements, -2.0, 2.0)
		uncond := harness.GenerateRandomFloats(902, numElements, -2.0, 2.0)

		dCond := h.AllocAndUploadFloats(t, cond)
		dUncond := h.AllocAndUploadFloats(t, uncond)
		dOut := h.AllocDevice(t, int64(numElements*4))
		defer func() {
			_ = h.Driver.Free(dCond)
			_ = h.Driver.Free(dUncond)
			_ = h.Driver.Free(dOut)
		}()

		pyScript := fmt.Sprintf(`result = (uncond_val + %f * (cond_val - uncond_val)).numpy()`, guidanceScale)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"cond_val": cond, "uncond_val": uncond})

		for i := 0; i < numIters; i++ {
			err := h.MathEng.CFGGuidance(h.Ctx, dCond, dUncond, dOut, numElements, guidanceScale)
			require.NoError(t, err)
		}
		h.Synchronize(t)

		actualOut := h.DownloadFloats(t, dOut, numElements)
		harness.AssertCosineSimilarity(t, actualOut, refOut, 0.999999)
		for i := 0; i < numElements; i++ {
			assert.InDelta(t, refOut[i], actualOut[i], 1e-4, fmt.Sprintf("drift at index %d", i))
		}
	})

	t.Run("TorchCFGGuidance", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		sizes := []int{1, 7, 255, 256, 257, 1000, 4099, 100003}
		scales := []float32{7.5, 0, 1, -2.5, 12, 3.5, 7.5, 5}
		var condAll, uncondAll []float32
		var scalesF64 []float64
		for i, n := range sizes {
			condAll = append(condAll, harness.GenerateRandomFloats(int64(12000+2*i), n, -4, 4)...)
			uncondAll = append(uncondAll, harness.GenerateRandomFloats(int64(12001+2*i), n, -4, 4)...)
			scalesF64 = append(scalesF64, float64(scales[i]))
		}
		ref := env.Run(t, pyDiffCFGGuidance, map[string]any{"sizes": sizes, "scale": scalesF64},
			map[string]torchref.Tensor{"cond": torchref.T(condAll, len(condAll)), "uncond": torchref.T(uncondAll, len(uncondAll))})
		require.Len(t, ref["out"].Data, len(condAll))

		off := 0
		for i, n := range sizes {
			cond, uncond := condAll[off:off+n], uncondAll[off:off+n]
			want := ref["out"].Data[off : off+n]
			off += n
			scale := scales[i]
			name := fmt.Sprintf("n%d_scale%g", n, scale)

			t.Run(name+"/eager", func(t *testing.T) {
				dCond := h.AllocAndUploadFloats(t, cond)
				dUncond := h.AllocAndUploadFloats(t, uncond)
				dOut := h.AllocDevice(t, int64(n*4))
				defer diffFreeAll(h, dCond, dUncond, dOut)
				require.NoError(t, h.MathEng.CFGGuidance(h.Ctx, dCond, dUncond, dOut, n, scale))
				h.Synchronize(t)
				// One mul-add per element: fp32 rounding only.
				assertClose(t, h.DownloadFloats(t, dOut, n), want, 1e-5, "cfg_guidance "+name)
			})

			t.Run(name+"/icb", func(t *testing.T) {
				pool := make([]float32, 3*n)
				copy(pool, cond)
				copy(pool[n:], uncond)
				prog, err := gprogram.NewProgramBuilder().
					CFGGuidance(0, uint64(n), uint64(2*n), n, scale).Build()
				require.NoError(t, err)
				got := runICBPool(t, h, pool, prog, 2*n, n)
				assertClose(t, got, want, 1e-5, "cfg_guidance_icb "+name)
			})
		}
	})
}

func TestSTFT(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("STFTKernel_MatchesOracle", func(t *testing.T) {
		cases := []struct {
			name                                           string
			batch, signalLen, fftSize, hopSize, windowSize int
		}{
			{"single frame", 1, 8, 8, 4, 8},

			{"more frames than bins", 1, 256, 16, 8, 16},
			{"typical speech shape", 1, 2048, 512, 160, 400},
			{"batched", 3, 512, 64, 32, 64},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				numFrames := (tc.signalLen-tc.windowSize)/tc.hopSize + 1
				bins := tc.fftSize/2 + 1
				require.Greater(t, numFrames, 0)

				in := make([]float32, tc.batch*tc.signalLen)
				for i := range in {
					b := i / tc.signalLen
					n := i % tc.signalLen
					in[i] = float32(math.Sin(float64(n)*0.05+float64(b))) * float32(1+b)
				}

				dIn := h.AllocAndUploadFloats(t, in)
				defer h.Driver.Free(dIn)
				outLen := tc.batch * numFrames * bins * 2
				dOut := h.AllocDevice(t, int64(outLen*4))
				defer h.Driver.Free(dOut)

				require.NoError(t, h.MathEng.STFT(h.Ctx, dIn, dOut, tc.batch, tc.signalLen, tc.fftSize, tc.hopSize, tc.windowSize))
				h.Synchronize(t)

				got := h.DownloadFloats(t, dOut, outLen)
				want := stftOracle(in, tc.batch, tc.signalLen, tc.fftSize, tc.hopSize, tc.windowSize)
				require.Len(t, got, len(want))

				tol := 2e-3 * float64(tc.windowSize)
				for i := range want {
					assert.InDelta(t, want[i], got[i], tol, "element %d (batch %d)", i, i/(numFrames*bins*2))
				}
			})
		}
	})

	t.Run("STFT_MatchesTorch", func(t *testing.T) {
		var tab []int32
		var sig []float32
		total := 0
		for i, c := range stftCases {
			tab = append(tab, int32(c.batch), int32(c.signalLen), int32(c.fftSize), int32(c.hop), int32(c.win), 0)
			sig = append(sig, audioRefSignal(int64(7000+i), c.batch, c.signalLen)...)
			total += c.outLen()
		}
		want := harness.RunPyTorchReference(t, stftRef, map[string]any{"cases": tab, "sig": sig, "wins": []float32{0}})
		require.Len(t, want, total)

		so, wo := 0, 0
		for _, c := range stftCases {
			outLen := c.outLen()
			in := sig[so : so+c.batch*c.signalLen]
			wantCase := want[wo : wo+outLen]
			so += c.batch * c.signalLen
			wo += outLen
			t.Run(c.name, func(t *testing.T) {
				dIn := h.AllocAndUploadFloats(t, in)
				defer func() { _ = h.Driver.Free(dIn) }()
				dOut := h.AllocDevice(t, int64(outLen*4))
				defer func() { _ = h.Driver.Free(dOut) }()

				require.NoError(t, h.MathEng.STFT(h.Ctx, dIn, dOut, c.batch, c.signalLen, c.fftSize, c.hop, c.win))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, outLen)
				audioRefAssertClose(t, got, wantCase, stftTol(c, wantCase), 0)
			})
		}
	})
}

func TestSTFTCustomWindowKernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	t.Run("MatchesOracle", func(t *testing.T) {
		engine, ok := h.MathEng.(backend.CustomWindowSTFT)
		require.True(t, ok, "every GPU math engine implements CustomWindowSTFT, %s does not", h.Driver.Name())
		cases := []struct {
			name                                           string
			batch, signalLen, fftSize, hopSize, windowSize int
		}{
			{"single frame", 1, 8, 8, 4, 8},
			{"window shorter than fft", 1, 256, 32, 8, 20},
			{"typical speech shape", 1, 2048, 512, 160, 400},
			{"batched", 3, 512, 64, 32, 64},
		}
		for i, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				numFrames := (tc.signalLen-tc.windowSize)/tc.hopSize + 1
				bins := tc.fftSize/2 + 1
				require.Greater(t, numFrames, 0)
				in := harness.GenerateRandomFloats(int64(7300+i), tc.batch*tc.signalLen, -1, 1)
				win := harness.GenerateRandomFloats(int64(7400+i), tc.windowSize, -1, 1)
				dIn := h.AllocAndUploadFloats(t, in)
				dWin := h.AllocAndUploadFloats(t, win)
				outLen := tc.batch * numFrames * bins * 2
				dOut := h.AllocDevice(t, int64(outLen*4))
				defer func() {
					_ = h.Driver.Free(dIn)
					_ = h.Driver.Free(dWin)
					_ = h.Driver.Free(dOut)
				}()

				require.NoError(t, engine.STFTWithWindow(h.Ctx, dIn, dWin, dOut, tc.batch, tc.signalLen, tc.fftSize, tc.hopSize, tc.windowSize))
				h.Synchronize(t)

				got := h.DownloadFloats(t, dOut, outLen)
				w64 := make([]float64, len(win))
				for n, w := range win {
					w64[n] = float64(w)
				}
				want := stftWindowOracle(in, w64, tc.batch, tc.signalLen, tc.fftSize, tc.hopSize)
				require.Len(t, got, len(want))
				tol := 2e-3 * float64(tc.windowSize)
				for j := range want {
					assert.InDelta(t, want[j], got[j], tol, "element %d", j)
				}
			})
		}
	})

	t.Run("STFTWithWindow_MatchesTorch", func(t *testing.T) {
		engine, ok := h.MathEng.(backend.CustomWindowSTFT)
		require.True(t, ok, "every GPU math engine implements CustomWindowSTFT, %s does not", h.Driver.Name())

		var tab []int32
		var sig, wins []float32
		total := 0
		for i, c := range stftCases {
			tab = append(tab, int32(c.batch), int32(c.signalLen), int32(c.fftSize), int32(c.hop), int32(c.win), 1)
			sig = append(sig, audioRefSignal(int64(7100+i), c.batch, c.signalLen)...)
			// Trained-like window: perturbed Hann bump for even cases, random window with negative taps for odd cases.
			w := harness.GenerateRandomFloats(int64(7200+i), c.win, -1, 1)
			if i%2 == 0 {
				for n := range w {
					hann := 0.5 * (1 - math.Cos(2*math.Pi*float64(n)/float64(c.win)))
					w[n] = float32(hann) * (1 + 0.3*w[n])
				}
			}
			wins = append(wins, w...)
			total += c.outLen()
		}
		want := harness.RunPyTorchReference(t, stftRef, map[string]any{"cases": tab, "sig": sig, "wins": wins})
		require.Len(t, want, total)

		so, wo, wso := 0, 0, 0
		for _, c := range stftCases {
			outLen := c.outLen()
			in := sig[so : so+c.batch*c.signalLen]
			win := wins[wso : wso+c.win]
			wantCase := want[wo : wo+outLen]
			so += c.batch * c.signalLen
			wso += c.win
			wo += outLen
			t.Run(c.name, func(t *testing.T) {
				dIn := h.AllocAndUploadFloats(t, in)
				defer func() { _ = h.Driver.Free(dIn) }()
				dWin := h.AllocAndUploadFloats(t, win)
				defer func() { _ = h.Driver.Free(dWin) }()
				dOut := h.AllocDevice(t, int64(outLen*4))
				defer func() { _ = h.Driver.Free(dOut) }()

				require.NoError(t, engine.STFTWithWindow(h.Ctx, dIn, dWin, dOut, c.batch, c.signalLen, c.fftSize, c.hop, c.win))
				h.Synchronize(t)
				got := h.DownloadFloats(t, dOut, outLen)
				audioRefAssertClose(t, got, wantCase, stftTol(c, wantCase), 0)
			})
		}
	})
}

func TestGPUTopKBatchKernel(t *testing.T) {
	t.Run("PermutedLogitsMatchHostSort", func(t *testing.T) {
		h := harness.New(t)
		defer h.Close()
		const vocab, K, rows = 4096, 32, 3
		logits := topKPermutedLogits(rows, vocab, 17)
		dL := h.AllocAndUploadFloats(t, logits)
		dV := h.AllocDevice(t, int64(rows*K*4))
		dI := h.AllocDevice(t, int64(rows*K*4))
		defer func() {
			_ = h.Driver.Free(dL)
			_ = h.Driver.Free(dV)
			_ = h.Driver.Free(dI)
		}()
		require.NoError(t, h.MathEng.GPUTopKBatch(h.Ctx, dL, dV, dI, K, vocab, rows))
		h.Synchronize(t)

		gotV := h.DownloadFloats(t, dV, rows*K)
		gotI := h.DownloadInts(t, dI, rows*K)
		for r := 0; r < rows; r++ {
			row := logits[r*vocab : (r+1)*vocab]
			idx := make([]int, vocab)
			for i := range idx {
				idx[i] = i
			}
			sort.Slice(idx, func(a, b int) bool { return row[idx[a]] > row[idx[b]] })
			for k := 0; k < K; k++ {
				assert.Equal(t, int32(idx[k]), gotI[r*K+k], "row %d rank %d index", r, k)
				assert.Equal(t, row[idx[k]], gotV[r*K+k], "row %d rank %d value", r, k)
			}
		}
	})

	t.Run("TorchTopK", func(t *testing.T) {
		runTorchTopK(t, []topKCase{
			{"small_vocab", 4096, 32, 1},
		})
	})
}

func TestGPUTopKStage1Kernel(t *testing.T) {
	h := harness.New(t)
	defer h.Close()

	cases := []struct {
		name         string
		vocab, K, G  int
		rows         int
		emptyGroupsK bool
	}{
		{"EvenChunks", 4096, 8, 16, 1, false},
		{"BatchedRaggedChunks", 10000, 16, 32, 3, false},
		{"K1", 8192, 1, 64, 2, false},
		{"ChunkShorterThanK", 100, 8, 16, 2, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			logits := topKPermutedLogits(tc.rows, tc.vocab, uint64(tc.K*31+tc.G))
			nPart := tc.rows * tc.G * tc.K
			dL := h.AllocAndUploadFloats(t, logits)
			dV := h.AllocDevice(t, int64(nPart*4))
			dI := h.AllocDevice(t, int64(nPart*4))
			defer func() {
				_ = h.Driver.Free(dL)
				_ = h.Driver.Free(dV)
				_ = h.Driver.Free(dI)
			}()

			fn, err := h.Driver.GetFunction(h.MathEng.Module(), "topk_stage1_kernel")
			require.NoError(t, err)
			require.NoError(t, h.Driver.LaunchKernel(fn, tc.G, tc.rows, 1, 256, 1, 1, 0, h.Ctx.Stream,
				dL, dV, dI, uint32(tc.vocab), uint32(tc.K), uint32(tc.G)))
			h.Synchronize(t)

			gotV := h.DownloadFloats(t, dV, nPart)
			gotI := h.DownloadInts(t, dI, nPart)
			masked := h.DownloadFloats(t, dL, tc.rows*tc.vocab)
			chunk := (tc.vocab + tc.G - 1) / tc.G
			sawEmpty := false
			for r := 0; r < tc.rows; r++ {
				row := logits[r*tc.vocab : (r+1)*tc.vocab]
				for g := 0; g < tc.G; g++ {
					lo, hi := min(g*chunk, tc.vocab), min(g*chunk+chunk, tc.vocab)
					idx := make([]int, 0, hi-lo)
					for i := lo; i < hi; i++ {
						idx = append(idx, i)
					}
					sort.Slice(idx, func(a, b int) bool { return row[idx[a]] > row[idx[b]] })
					for k := 0; k < tc.K; k++ {
						o := (r*tc.G+g)*tc.K + k
						if k >= len(idx) {
							sawEmpty = true
							assert.Equal(t, int32(-1), gotI[o], "row %d group %d rank %d index", r, g, k)
							assert.True(t, math.IsInf(float64(gotV[o]), -1), "row %d group %d rank %d value", r, g, k)
							continue
						}
						assert.Equal(t, int32(idx[k]), gotI[o], "row %d group %d rank %d index", r, g, k)
						assert.Equal(t, row[idx[k]], gotV[o], "row %d group %d rank %d value", r, g, k)
						assert.True(t, math.IsInf(float64(masked[r*tc.vocab+idx[k]]), -1), "row %d winner %d not masked", r, idx[k])
					}
				}
			}
			assert.Equal(t, tc.emptyGroupsK, sawEmpty)
		})
	}
}

func TestGPUTopKStage2Kernel(t *testing.T) {
	t.Run("GPUTopKBatchLargeVocab", func(t *testing.T) {
		const vocab = 262144
		for _, k := range []int{1, 8, 256} {
			for _, rows := range []int{1, 3} {
				t.Run(fmt.Sprintf("K%d/B%d", k, rows), func(t *testing.T) {
					bh := harness.NewRaw(t)
					defer bh.Close()
					d := bh.D
					logits := make([]float32, rows*vocab)
					for r := 0; r < rows; r++ {
						state := uint64(r*7919 + k + 1)
						perm := make([]int, vocab)
						for i := range perm {
							perm[i] = i
						}
						for i := vocab - 1; i > 0; i-- {
							state = state*6364136223846793005 + 1442695040888963407
							j := int((state >> 33) % uint64(i+1))
							perm[i], perm[j] = perm[j], perm[i]
						}
						for i, p := range perm {
							logits[r*vocab+i] = float32(p)*1e-3 - 100
						}
					}
					dL := bh.AllocFloats(t, logits)
					defer d.Free(dL)
					dV, err := d.Alloc(int64(rows * k * 4))
					require.NoError(t, err)
					defer d.Free(dV)
					dI, err := d.Alloc(int64(rows * k * 4))
					require.NoError(t, err)
					defer d.Free(dI)

					require.NoError(t, bh.Me.GPUTopKBatch(bh.Ctx, dL, dV, dI, k, vocab, rows))
					require.NoError(t, d.SynchronizeDevice())
					gotV := make([]float32, rows*k)
					gotI := make([]int32, rows*k)
					require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&gotV[0])), len(gotV)*4), dV))
					require.NoError(t, d.MemcpyD2H(unsafe.Slice((*byte)(unsafe.Pointer(&gotI[0])), len(gotI)*4), dI))

					for r := 0; r < rows; r++ {
						idx := make([]int, vocab)
						for i := range idx {
							idx[i] = i
						}
						row := logits[r*vocab : (r+1)*vocab]
						sort.Slice(idx, func(a, b int) bool { return row[idx[a]] > row[idx[b]] })
						for j := 0; j < k; j++ {
							require.Equal(t, int32(idx[j]), gotI[r*k+j], "row %d rank %d index", r, j)
							require.Equal(t, row[idx[j]], gotV[r*k+j], "row %d rank %d value", r, j)
						}
					}
				})
			}
		}
	})

	t.Run("TorchTopK", func(t *testing.T) {
		runTorchTopK(t, []topKCase{
			{"gemma_vocab_k256", 262144, 256, 1},
			{"batched", 32768, 16, 3},

			{"tiny_chunks", 16384, 512, 1},

			{"gemma_vocab_k1", 262144, 1, 1},
			{"gemma_vocab_k1_batched", 262144, 1, 3},
		})
	})
}

func TestBatchNorm1D(t *testing.T) {
	t.Run("TorchBatchNorm1D", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name             string
			channels, length int
			eps              float64
			varLo, varHi     float32
		}{
			{"c1_l1", 1, 1, 1e-5, 0.1, 4},
			{"c8_l50", 8, 50, 1e-5, 0.1, 4},
			{"c64_l257_ragged", 64, 257, 1e-5, 0.1, 4},
			{"c256_l16", 256, 16, 1e-3, 0.1, 4},
			{"c513_l33_non_tile", 513, 33, 1e-5, 0.1, 4},
			// Small running variances make eps (1e-5) a ~1e-3 relative effect, so a kernel ignoring eps is detected.
			{"c8_l50_lowvar_eps", 8, 50, 1e-5, 0.01, 0.1},
		}
		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				n := c.channels * c.length
				seed := int64(9300 + 10*i)
				x := harness.GenerateRandomFloats(seed, n, -3, 3)
				gamma := harness.GenerateRandomFloats(seed+1, c.channels, 0.5, 1.5)
				beta := harness.GenerateRandomFloats(seed+2, c.channels, -1, 1)
				mean := harness.GenerateRandomFloats(seed+3, c.channels, -1, 1)
				variance := harness.GenerateRandomFloats(seed+4, c.channels, c.varLo, c.varHi)

				ref := env.Run(t, `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
f = lambda k: torch.tensor(ins[k], dtype=torch.float32)
x = f("x")  # [C, L] -> [1, C, L]
y = F.batch_norm(x.unsqueeze(0), f("mean"), f("var"),
                 weight=f("g"), bias=f("b"), training=False, eps=float(p["eps"]))
protocol.save(y=y.squeeze(0))
`, map[string]any{"eps": c.eps}, map[string]torchref.Tensor{
					"x": torchref.T(x, c.channels, c.length), "g": torchref.T(gamma, c.channels),
					"b": torchref.T(beta, c.channels), "mean": torchref.T(mean, c.channels),
					"var": torchref.T(variance, c.channels)})

				dX := h.AllocAndUploadFloats(t, x)
				dG := h.AllocAndUploadFloats(t, gamma)
				dB := h.AllocAndUploadFloats(t, beta)
				dM := h.AllocAndUploadFloats(t, mean)
				dV := h.AllocAndUploadFloats(t, variance)
				dO := h.AllocDevice(t, int64(n*4))
				defer func() {
					for _, p := range []backend.DevicePtr{dX, dG, dB, dM, dV, dO} {
						_ = h.Driver.Free(p)
					}
				}()
				require.NoError(t, h.MathEng.BatchNorm1D(h.Ctx, dX, dG, dB, dM, dV, dO, c.channels, c.length, float32(c.eps)))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, n), ref["y"].Data, 1e-5, "BatchNorm1D "+c.name)
			})
		}
	})
}

func TestGroupNorm(t *testing.T) {
	h := harness.New(t)
	defer h.Close()
	numIters := 20

	t.Run("TorchGroupNorm", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name                         string
			batch, ch, height, width, ng int
			noGamma, noBeta              bool
			scale                        float32 // multiplies the uniform(-3,3) input
			chanOff                      float32 // per-channel offset amplitude
		}{
			{"unet_b1_c320_g32_8x8", 1, 320, 8, 8, 32, false, false, 1, 0},
			{"vae_b1_c128_g32_32x32", 1, 128, 32, 32, 32, false, false, 1, 0},
			{"vae_b2_c64_g32_16x16", 2, 64, 16, 16, 32, false, false, 1, 0},
			{"odd_spatial_b3_c12_g3_7x5", 3, 12, 7, 5, 3, false, false, 1, 0},
			{"one_group_b1_c16_g1_9x9", 1, 16, 9, 9, 1, false, false, 1, 0},
			{"group_per_channel_b2_c8_g8_6x6", 2, 8, 6, 6, 8, false, false, 1, 0},
			{"spatial_1x1_b2_c32_g8", 2, 32, 1, 1, 8, false, false, 1, 0},
			{"no_gamma_no_beta", 2, 16, 8, 8, 4, true, true, 1, 0},
			{"gamma_only", 1, 16, 8, 8, 4, false, true, 1, 0},
			{"beta_only", 1, 16, 8, 8, 4, true, false, 1, 0},
			{"small_scale_eps_b1_c64_g8_16x16", 1, 64, 16, 16, 8, false, false, 1e-2, 0},
			{"chan_offsets_b2_c32_g8_8x8", 2, 32, 8, 8, 8, false, false, 1, 6},
			{"chan_offsets_small_scale_b1_c64_g4_8x8", 1, 64, 8, 8, 4, false, false, 1e-2, 0.5},
			{"large_group_b1_c512_g32_64x64", 1, 512, 64, 64, 32, false, false, 1, 3},
			{"odd_spatial_over_threadgroup_b1_c6_g2_67x53", 1, 6, 67, 53, 2, false, false, 1, 2},
			{"odd_spatial_under_threadgroup_b2_c10_g5_31x29", 2, 10, 31, 29, 5, false, false, 1, 0},
			{"prime_spatial_b1_c4_g1_1031x1", 1, 4, 1031, 1, 1, false, false, 1, 0},
		}
		for i, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				n := c.batch * c.ch * c.height * c.width
				// Guard: the kernel reads batch*ch*h*w floats; keep the problem small.
				require.LessOrEqual(t, n, 1<<21, "fixture too large for a safe GPU test")
				require.Zero(t, c.ch%c.ng, "channels must divide into groups")
				seed := int64(9400 + 10*i)
				x := harness.GenerateRandomFloats(seed, n, -3, 3)
				hw := c.height * c.width
				for j := range x {
					ch := (j / hw) % c.ch
					x[j] = x[j]*c.scale + c.chanOff*float32(math.Sin(float64(ch)*1.7+0.3))
				}
				gamma := harness.GenerateRandomFloats(seed+1, c.ch, 0.5, 1.5)
				beta := harness.GenerateRandomFloats(seed+2, c.ch, -1, 1)
				ref := env.Run(t, `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32)
g = torch.tensor(ins["g"], dtype=torch.float32) if p["gamma"] else None
b = torch.tensor(ins["b"], dtype=torch.float32) if p["beta"] else None
protocol.save(y=F.group_norm(x, int(p["groups"]), g, b, float(p["eps"])))
`, map[string]any{"eps": 1e-5, "groups": c.ng, "gamma": !c.noGamma, "beta": !c.noBeta},
					map[string]torchref.Tensor{
						"x": torchref.T(x, c.batch, c.ch, c.height, c.width),
						"g": torchref.T(gamma, c.ch), "b": torchref.T(beta, c.ch)})

				dX := h.AllocAndUploadFloats(t, x)
				dO := h.AllocDevice(t, int64(n*4))
				var dG, dB backend.DevicePtr
				if !c.noGamma {
					dG = h.AllocAndUploadFloats(t, gamma)
					defer func() { _ = h.Driver.Free(dG) }()
				}
				if !c.noBeta {
					dB = h.AllocAndUploadFloats(t, beta)
					defer func() { _ = h.Driver.Free(dB) }()
				}
				defer func() {
					_ = h.Driver.Free(dX)
					_ = h.Driver.Free(dO)
				}()
				require.NoError(t, h.MathEng.GroupNorm(h.Ctx, dX, dG, dB, dO, c.batch, c.ch, c.height, c.width, c.ng, 1e-5))
				h.Synchronize(t)
				assertClose(t, h.DownloadFloats(t, dO, n), ref["y"].Data, 3e-5, "GroupNorm "+c.name)
			})
		}
	})

	// The SDXL VAE decoder's 32-group norms at a 1024 x 1024 image, too large for the PyTorch runner: the math engine's
	// launch and the compiled program's command against a float64 reference, and against each other bit for bit.
	t.Run("VAEShapes_MatchFloat64Reference", func(t *testing.T) {
		for _, c := range []struct {
			name                 string
			channels, side, ngrp int
		}{
			{"c128_1024x1024", 128, 1024, 32},
			{"c256_512x512", 256, 512, 32},
			{"c512_256x256", 512, 256, 32},
		} {
			t.Run(c.name, func(t *testing.T) {
				n := c.channels * c.side * c.side
				x := harness.GenerateRandomFloats(9700, n, -3, 3)
				hw := c.side * c.side
				for j := range x {
					x[j] += 2 * float32(math.Sin(float64(j/hw)*1.3))
				}
				gamma := harness.GenerateRandomFloats(9701, c.channels, 0.5, 1.5)
				beta := harness.GenerateRandomFloats(9702, c.channels, -1, 1)
				want := groupNormFloat64Ref(x, gamma, beta, 1, c.channels, c.side, c.side, c.ngrp, 1e-5)

				pool := make([]float32, 2*n+2*c.channels)
				copy(pool, x)
				copy(pool[2*n:], gamma)
				copy(pool[2*n+c.channels:], beta)
				dPool := h.AllocAndUploadFloats(t, pool)
				defer func() { _ = h.Driver.Free(dPool) }()
				fl := func(off, cnt int) backend.DevicePtr { return dPool.Offset(int64(off)*4, int64(cnt)*4) }

				require.NoError(t, h.MathEng.GroupNorm(h.Ctx, fl(0, n), fl(2*n, c.channels), fl(2*n+c.channels, c.channels),
					fl(n, n), 1, c.channels, c.side, c.side, c.ngrp, 1e-5))
				h.Synchronize(t)
				eager := h.DownloadFloats(t, fl(n, n), n)
				assertClose(t, eager, want, 3e-5, "eager GroupNorm "+c.name)

				dW := h.AllocDevice(t, 4096)
				defer func() { _ = h.Driver.Free(dW) }()
				prog, err := gprogram.NewProgramBuilder().
					GroupNorm(0, uint64(2*n), uint64(2*n+c.channels), uint64(n), 1, c.channels, c.side, c.side, c.ngrp, 1e-5, true).
					Build()
				require.NoError(t, err)
				compiled, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
					gcompile.PlannedBuffers{ActPool: dPool, Weights: dW})
				require.NoError(t, err)
				require.NoError(t, h.Driver.ExecutePlannedBulk(compiled.ICB, compiled.NumCommands, h.Ctx.Stream, compiled.Resources))
				require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
				h.Synchronize(t)
				icb := h.DownloadFloats(t, fl(n, n), n)
				assert.Equal(t, eager, icb, "compiled GroupNorm differs from the eager launch")
			})
		}
	})

	t.Run("GroupNorm", func(t *testing.T) {
		batch := 2
		channels := 8
		height := 16
		width := 16
		numGroups := 4
		eps := float32(1e-5)
		total := batch * channels * height * width

		in := harness.GenerateRandomFloats(5001, total, -2.0, 2.0)
		gamma := harness.GenerateRandomFloats(5002, channels, 0.8, 1.2)
		beta := harness.GenerateRandomFloats(5003, channels, -0.2, 0.2)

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
x = in_data.view(%d, %d, %d, %d).clone()
g = gamma_data
b = beta_data
gn = torch.nn.GroupNorm(%d, %d, eps=%e)
with torch.no_grad():
    gn.weight.copy_(g)
    gn.bias.copy_(b)
    for _ in range(%d):
        x = gn(x)
result = x.view(-1).numpy()
`, batch, channels, height, width, numGroups, channels, eps, numIters)
		refOut := harness.RunPyTorchReference(t, pyScript, map[string]any{"in_data": in, "gamma_data": gamma, "beta_data": beta})

		curIn := dIn
		curOut := dOut
		for i := 0; i < numIters; i++ {
			err := h.MathEng.GroupNorm(h.Ctx, curIn, dGamma, dBeta, curOut, batch, channels, height, width, numGroups, eps)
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
}

// groupNormFloat64Ref is GroupNorm over [batch, channels, height, width] in float64: mean, then variance about it, per
// (batch, group), then (x - mean) / sqrt(var + eps) * gamma[c] + beta[c].
func groupNormFloat64Ref(x, gamma, beta []float32, batch, channels, height, width, numGroups int, eps float64) []float32 {
	hw := height * width
	cpg := channels / numGroups
	size := cpg * hw
	out := make([]float32, len(x))
	for b := range batch {
		for g := range numGroups {
			base := (b*channels + g*cpg) * hw
			var sum float64
			for _, v := range x[base : base+size] {
				sum += float64(v)
			}
			mean := sum / float64(size)
			var ss float64
			for _, v := range x[base : base+size] {
				d := float64(v) - mean
				ss += d * d
			}
			inv := 1 / math.Sqrt(ss/float64(size)+eps)
			for i := range size {
				c := g*cpg + i/hw
				out[base+i] = float32((float64(x[base+i])-mean)*inv*float64(gamma[c]) + float64(beta[c]))
			}
		}
	}
	return out
}

func TestConcatDualEmb(t *testing.T) {
	t.Run("TorchConcatDualEmb", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name               string
			ctxLen, dim1, dim2 int
		}{
			{"single_token", 1, 3, 5},
			{"clip_t5_like", 77, 768, 1280},
			{"just_above_tile", 17, 16, 33},
			{"just_below_tile", 15, 31, 1},
			{"equal_dims", 16, 64, 64},
			{"prime_dims", 7, 13, 29},
		}

		inputs := map[string]torchref.Tensor{}
		e1s := map[string][]float32{}
		e2s := map[string][]float32{}
		params := make([]map[string]any, 0, len(cases))
		for ci, c := range cases {
			e1 := harness.GenerateRandomFloats(int64(12000+10*ci), c.ctxLen*c.dim1, -3, 3)
			e2 := harness.GenerateRandomFloats(int64(12001+10*ci), c.ctxLen*c.dim2, -3, 3)
			e1s[c.name], e2s[c.name] = e1, e2
			inputs[c.name+"_e1"] = torchref.T(e1, c.ctxLen, c.dim1)
			inputs[c.name+"_e2"] = torchref.T(e2, c.ctxLen, c.dim2)
			params = append(params, map[string]any{"name": c.name})
		}

		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
res = {}
for c in p["cases"]:
    e1 = torch.from_numpy(ins[c["name"] + "_e1"].copy())
    e2 = torch.from_numpy(ins[c["name"] + "_e2"].copy())
    res[c["name"]] = torch.cat([e1, e2], dim=-1)
protocol.save(**res)
`, map[string]any{"cases": params}, inputs)

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				want := ref[c.name]
				require.Equal(t, []int{c.ctxLen, c.dim1 + c.dim2}, want.Shape)
				d1 := h.AllocAndUploadFloats(t, e1s[c.name])
				d2 := h.AllocAndUploadFloats(t, e2s[c.name])
				dOut := h.AllocDevice(t, int64(len(want.Data)*4))
				defer func() {
					_ = h.Driver.Free(d1)
					_ = h.Driver.Free(d2)
					_ = h.Driver.Free(dOut)
				}()

				require.NoError(t, h.MathEng.ConcatDualEmb(h.Ctx, d1, d2, dOut, c.ctxLen, c.dim1, c.dim2))
				h.Synchronize(t)
				assertExactF32(t, h.DownloadFloats(t, dOut, len(want.Data)), want.Data, "ConcatDualEmb "+c.name)
			})
		}
	})
}

func TestIdefics3Merge(t *testing.T) {
	t.Run("TorchIdefics3Merge", func(t *testing.T) {
		env := torchref.Shared(t)
		h := harness.New(t)
		defer h.Close()

		cases := []struct {
			name                         string
			gridH, gridW, scale, channel int
		}{
			{"smolvlm_square_sf4", 8, 8, 4, 16},
			{"square_sf2", 6, 6, 2, 32},
			{"square_sf3", 9, 9, 3, 8},
			{"nonsquare_sf2", 4, 10, 2, 5},
			{"nonsquare_sf4", 8, 12, 4, 7},
			{"scale_one_identity", 3, 5, 1, 6},
			{"single_group", 4, 4, 4, 33},
			{"vision_tower_32x32_sf4", 32, 32, 4, 24},
		}

		inputs := map[string]torchref.Tensor{}
		ins := map[string][]float32{}
		params := make([]map[string]any, 0, len(cases))
		for ci, c := range cases {
			v := harness.GenerateRandomFloats(int64(14000+ci), c.gridH*c.gridW*c.channel, -3, 3)
			ins[c.name] = v
			inputs[c.name] = torchref.T(v, c.gridH*c.gridW, c.channel)
			params = append(params, map[string]any{
				"name": c.name, "h": c.gridH, "w": c.gridW, "sf": c.scale, "c": c.channel,
			})
		}

		// Hugging Face Idefics3Connector.pixel_shuffle, with the (square) side split into h and w.
		ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()

def pixel_shuffle(x, h, w, sf):
    bsz, seq, embed = x.shape
    x = x.view(bsz, h, w, embed)
    x = x.view(bsz, h, w // sf, embed * sf)
    x = x.permute(0, 2, 1, 3)
    x = x.reshape(bsz, w // sf, h // sf, embed * sf * sf)
    x = x.permute(0, 2, 1, 3)
    return x.reshape(bsz, seq // (sf * sf), embed * (sf * sf))

res = {}
for c in p["cases"]:
    x = torch.from_numpy(ins[c["name"]].copy()).unsqueeze(0)
    res[c["name"]] = pixel_shuffle(x, c["h"], c["w"], c["sf"]).squeeze(0).contiguous()
protocol.save(**res)
`, map[string]any{"cases": params}, inputs)

		for _, c := range cases {
			t.Run(c.name, func(t *testing.T) {
				want := ref[c.name]
				tokens := c.gridH / c.scale * (c.gridW / c.scale)
				require.Equal(t, []int{tokens, c.scale * c.scale * c.channel}, want.Shape)
				dIn := h.AllocAndUploadFloats(t, ins[c.name])
				dOut := h.AllocDevice(t, int64(len(want.Data)*4))
				defer func() {
					_ = h.Driver.Free(dIn)
					_ = h.Driver.Free(dOut)
				}()

				require.NoError(t, h.MathEng.Idefics3Merge(h.Ctx, dIn, dOut, c.gridH, c.gridW, c.scale, c.channel))
				h.Synchronize(t)
				assertExactF32(t, h.DownloadFloats(t, dOut, len(want.Data)), want.Data, "Idefics3Merge "+c.name)
			})
		}
	})
}

func cpuCFGRescale(cond, guided []float32, rescaleFactor float32) []float32 {
	n := len(cond)
	var sumCond, sumCFG float64
	for i := 0; i < n; i++ {
		sumCond += float64(cond[i])
		sumCFG += float64(guided[i])
	}
	meanCond, meanCFG := sumCond/float64(n), sumCFG/float64(n)
	var sqCond, sqCFG float64
	for i := 0; i < n; i++ {
		dC := float64(cond[i]) - meanCond
		dG := float64(guided[i]) - meanCFG
		sqCond += dC * dC
		sqCFG += dG * dG
	}
	stdCond := float32(math.Sqrt(sqCond / float64(n)))
	stdCFG := float32(math.Sqrt(sqCFG / float64(n)))
	ratio := float32(1.0)
	if stdCFG > 1e-8 {
		ratio = stdCond / stdCFG
	}
	factor := rescaleFactor*ratio + (1.0 - rescaleFactor)
	out := make([]float32, n)
	for i := range out {
		out[i] = guided[i] * factor
	}
	return out
}

func conv1dOracleF64(in, weight, bias []float32, inChan, outChan, inT, kernel, stride, dilation, groups, outT int) []float64 {
	icPerGroup := inChan / groups
	ocPerGroup := outChan / groups
	out := make([]float64, outChan*outT)
	for oc := 0; oc < outChan; oc++ {
		g := oc / ocPerGroup
		for t := 0; t < outT; t++ {
			var acc float64
			if bias != nil {
				acc = float64(bias[oc])
			}
			for icl := 0; icl < icPerGroup; icl++ {
				ic := g*icPerGroup + icl
				for k := 0; k < kernel; k++ {
					ti := t*stride + k*dilation
					if ti < 0 || ti >= inT {
						continue
					}
					acc += float64(in[ic*inT+ti]) * float64(weight[(oc*icPerGroup+icl)*kernel+k])
				}
			}
			out[oc*outT+t] = acc
		}
	}
	return out
}

func convTr1dOracleF64(in, weight, bias []float32, inChan, outChan, inT, kernel, stride, groups, outT int) []float64 {
	icPerGroup := inChan / groups
	ocPerGroup := outChan / groups
	out := make([]float64, outChan*outT)
	if bias != nil {
		for oc := 0; oc < outChan; oc++ {
			for t := 0; t < outT; t++ {
				out[oc*outT+t] = float64(bias[oc])
			}
		}
	}
	for ic := 0; ic < inChan; ic++ {
		g := ic / icPerGroup
		for ti := 0; ti < inT; ti++ {
			x := float64(in[ic*inT+ti])
			for ocl := 0; ocl < ocPerGroup; ocl++ {
				oc := g*ocPerGroup + ocl
				for k := 0; k < kernel; k++ {
					t := ti*stride + k
					if t >= outT {
						continue
					}
					out[oc*outT+t] += x * float64(weight[(ic*ocPerGroup+ocl)*kernel+k])
				}
			}
		}
	}
	return out
}

func runConv1D(t *testing.T, h *harness.Harness, in, weight, bias []float32, inChan, outChan, inT, kernel, stride, dilation, groups, outT int) []float32 {
	t.Helper()
	dIn := h.AllocAndUploadFloats(t, in)
	defer h.Driver.Free(dIn)
	dW := h.AllocAndUploadFloats(t, weight)
	defer h.Driver.Free(dW)
	var dB backend.DevicePtr
	if bias != nil {
		dB = h.AllocAndUploadFloats(t, bias)
		defer h.Driver.Free(dB)
	}
	dOut := h.AllocDevice(t, int64(outChan*outT*4))
	defer h.Driver.Free(dOut)

	require.NoError(t, h.MathEng.Conv1D(h.Ctx, dIn, dW, dB, dOut, inChan, outChan, inT, kernel, stride, dilation, groups, outT))
	h.Synchronize(t)
	return h.DownloadFloats(t, dOut, outChan*outT)
}

func runConvTr1D(t *testing.T, h *harness.Harness, in, weight, bias []float32, inChan, outChan, inT, kernel, stride, groups, outT int) []float32 {
	t.Helper()
	dIn := h.AllocAndUploadFloats(t, in)
	defer h.Driver.Free(dIn)
	dW := h.AllocAndUploadFloats(t, weight)
	defer h.Driver.Free(dW)
	var dB backend.DevicePtr
	if bias != nil {
		dB = h.AllocAndUploadFloats(t, bias)
		defer h.Driver.Free(dB)
	}
	dOut := h.AllocDevice(t, int64(outChan*outT*4))
	defer h.Driver.Free(dOut)

	require.NoError(t, h.MathEng.ConvTranspose1D(h.Ctx, dIn, dW, dB, dOut, inChan, outChan, inT, kernel, stride, groups, outT))
	h.Synchronize(t)
	return h.DownloadFloats(t, dOut, outChan*outT)
}

func stftOracle(in []float32, batch, signalLen, fftSize, hopSize, windowSize int) []float32 {
	numFrames := (signalLen-windowSize)/hopSize + 1
	bins := fftSize/2 + 1
	out := make([]float32, batch*numFrames*bins*2)
	for b := 0; b < batch; b++ {
		for f := 0; f < numFrames; f++ {
			start := f * hopSize
			for k := 0; k < bins; k++ {
				var re, im float64
				for n := 0; n < windowSize; n++ {
					idx := start + n
					var x float64
					if idx < signalLen {
						x = float64(in[b*signalLen+idx])
					}
					w := 0.5 * (1.0 - math.Cos(2.0*math.Pi*float64(n)/float64(windowSize)))
					a := -2.0 * math.Pi * float64(k*n) / float64(fftSize)
					re += x * w * math.Cos(a)
					im += x * w * math.Sin(a)
				}
				o := ((b*numFrames+f)*bins + k) * 2
				out[o] = float32(re)
				out[o+1] = float32(im)
			}
		}
	}
	return out
}

const conv1dSweepRef = `
import torch.nn.functional as F
res = []
xo = wo = bo = 0
n = cases.numel() // 7
for i in range(n):
    ic, oc, it, k, s, d, g = [int(v) for v in cases[i*7:(i+1)*7]]
    x = x_all[xo:xo+ic*it].view(1, ic, it); xo += ic*it
    w = w_all[wo:wo+oc*(ic//g)*k].view(oc, ic//g, k); wo += oc*(ic//g)*k
    b = b_all[bo:bo+oc]; bo += oc
    res.append(F.conv1d(x, w, bias=b, stride=s, dilation=d, groups=g).reshape(-1))
result = torch.cat(res).numpy()
`

const convTranspose1dSweepRef = `
import torch.nn.functional as F
res = []
xo = wo = bo = 0
n = cases.numel() // 6
for i in range(n):
    ic, oc, it, k, s, g = [int(v) for v in cases[i*6:(i+1)*6]]
    x = x_all[xo:xo+ic*it].view(1, ic, it); xo += ic*it
    w = w_all[wo:wo+ic*(oc//g)*k].view(ic, oc//g, k); wo += ic*(oc//g)*k
    b = b_all[bo:bo+oc]; bo += oc
    res.append(F.conv_transpose1d(x, w, bias=b, stride=s, groups=g).reshape(-1))
result = torch.cat(res).numpy()
`

const stftRef = `
n = cases.numel() // 6
so = wo = 0
res = []
for i in range(n):
    B, L, nfft, hop, win, custom = [int(v) for v in cases[i*6:(i+1)*6]]
    x = sig[so:so+B*L].view(B, L); so += B*L
    if custom:
        w = wins[wo:wo+win]; wo += win
    else:
        w = torch.hann_window(win, periodic=True, dtype=torch.float32)
    assert win <= nfft
    xp = torch.nn.functional.pad(x, (0, nfft - win))
    wp = torch.nn.functional.pad(w, (0, nfft - win))
    S = torch.stft(xp, n_fft=nfft, hop_length=hop, win_length=nfft, window=wp,
                   center=False, normalized=False, onesided=True, return_complex=True)
    frames = (L - win) // hop + 1
    assert S.shape == (B, nfft // 2 + 1, frames), (S.shape, B, nfft, frames)
    res.append(torch.view_as_real(S.transpose(1, 2).contiguous()).reshape(-1))
result = torch.cat(res).numpy()
`

type stftCase struct {
	name                                string
	batch, signalLen, fftSize, hop, win int
}

func (c stftCase) outLen() int {
	return c.batch * ((c.signalLen-c.win)/c.hop + 1) * (c.fftSize/2 + 1) * 2
}

var stftCases = []stftCase{
	{"single frame fft=win=8", 1, 8, 8, 4, 8},
	{"bins=5 (below tile of 16)", 1, 40, 8, 4, 8},
	{"bins=17 (just above tile)", 1, 96, 32, 16, 32},
	{"bins=33 two tiles+1", 1, 200, 64, 32, 64},
	{"win<fft zero padded", 1, 300, 64, 20, 40},
	{"hop does not divide", 1, 211, 64, 17, 64},
	{"non power of two fft", 1, 500, 400, 100, 400},
	{"batched", 3, 512, 64, 32, 64},
	{"speech 25ms/10ms fft512", 1, 2048, 512, 160, 400},
	{"speech longer", 2, 4000, 512, 160, 400},
}

func stftTol(c stftCase, want []float32) float64 {
	var maxAbs float64
	for _, v := range want {
		maxAbs = math.Max(maxAbs, math.Abs(float64(v)))
	}
	return 1e-3 + 2e-4*maxAbs + 4e-7*float64(c.win)*math.Sqrt(float64(c.win))
}

func runICBPool(t *testing.T, h *harness.Harness, pool []float32, prog *gprogram.KernelProgram, readOff, readN int) []float32 {
	t.Helper()
	// Tail padding: an over-read by the kernel under test reads zeros instead of faulting.
	d := h.AllocAndUploadFloats(t, append(append([]float32(nil), pool...), make([]float32, 1024)...))
	defer func() { _ = h.Driver.Free(d) }()
	dW, err := h.Driver.Alloc(4096)
	require.NoError(t, err)
	defer func() { _ = h.Driver.Free(dW) }()
	c, err := gcompile.CompileProgram(h.Driver, h.MathEng.Module(), prog,
		gcompile.PlannedBuffers{ActPool: d, Weights: dW})
	require.NoError(t, err)
	defer c.Release()
	require.NoError(t, h.Driver.ExecutePlannedBulk(c.ICB, c.NumCommands, h.Ctx.Stream, c.Resources))
	require.NoError(t, h.Driver.CommitDeferred(h.Ctx.Stream))
	h.Synchronize(t)
	return h.DownloadFloats(t, d.Offset(int64(readOff)*4, int64(readN)*4), readN)
}

const torchConv2dScript = `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
B, IC, OC, IH, IW = (int(p[k]) for k in ("B", "IC", "OC", "IH", "IW"))
KH, KW, SH, SW, PH, PW = (int(p[k]) for k in ("KH", "KW", "SH", "SW", "PH", "PW"))
x = torch.tensor(ins["x"], dtype=torch.float32).reshape(B, IC, IH, IW)
w = torch.tensor(ins["w"], dtype=torch.float32).reshape(OC, IC, KH, KW)
b = torch.tensor(ins["b"], dtype=torch.float32)
y = F.conv2d(x, w, b, stride=(SH, SW), padding=(PH, PW))
protocol.save(y=y.reshape(-1))
`

const torchPool2DScript = `
import torch, protocol
import torch.nn.functional as F
ins, p, blobs = protocol.load()
B, C, IH, IW = (int(p[k]) for k in ("B", "C", "IH", "IW"))
x = torch.tensor(ins["x"], dtype=torch.float32).reshape(B, C, IH, IW)
k = (int(p["KH"]), int(p["KW"]))
s = (int(p["SH"]), int(p["SW"]))
pad = (int(p["PH"]), int(p["PW"]))
if int(p["MAX"]):
    y = F.max_pool2d(x, k, stride=s, padding=pad)
else:
    y = F.avg_pool2d(x, k, stride=s, padding=pad, count_include_pad=False)
protocol.save(y=y.reshape(-1))
`

// diffSentinel fills pools before a run so stray writes outside the output regions show up.
const diffSentinel = float32(-777.0)

const (
	// pyDiffCFGRescale is the diffusers rescale_noise_cfg formula for one batch element (population std over all elements).
	pyDiffCFGRescale = `
import torch, protocol
ins, p, _ = protocol.load()
cond_all = torch.tensor(ins["cond"], dtype=torch.float64)
guided_all = torch.tensor(ins["guided"], dtype=torch.float64)
outs = []
off = 0
for n, phi in zip(p["sizes"], p["phi"]):
    c = cond_all[off:off + n]
    g = guided_all[off:off + n]
    off += n
    std_c = c.std(unbiased=False)
    std_g = g.std(unbiased=False)
    rescaled = g * (std_c / std_g) if std_g > 1e-8 else g
    outs.append(phi * rescaled + (1.0 - phi) * g)
protocol.save(out=torch.cat(outs))
`
	pyDiffCFGGuidance = `
import torch, protocol
ins, p, _ = protocol.load()
cond = torch.tensor(ins["cond"], dtype=torch.float64)
uncond = torch.tensor(ins["uncond"], dtype=torch.float64)
outs = []
off = 0
for n, s in zip(p["sizes"], p["scale"]):
    c = cond[off:off + n]
    u = uncond[off:off + n]
    off += n
    outs.append(u + s * (c - u))
protocol.save(out=torch.cat(outs))
`
	pyDiffEulerStep = `
import torch, protocol
ins, p, _ = protocol.load()
sample = torch.tensor(ins["sample"], dtype=torch.float64)
model = torch.tensor(ins["model"], dtype=torch.float64)
outs = []
off = 0
for n, dt in zip(p["sizes"], p["dt"]):
    outs.append(sample[off:off + n] + dt * model[off:off + n])
    off += n
protocol.save(out=torch.cat(outs))
`
	// pyDiffEulerSchedule builds the scaled-linear (Stable Diffusion) beta schedule in float64 and derives the Euler schedule.
	pyDiffEulerSchedule = `
import math
import numpy as np, torch, protocol
ins, p, _ = protocol.load()
ts_o, sig_o, dt_o, s1m_o, sa_o = [], [], [], [], []
for T, n, bs, be in zip(p["train"], p["steps"], p["beta_start"], p["beta_end"]):
    betas = torch.linspace(math.sqrt(bs), math.sqrt(be), T, dtype=torch.float64) ** 2
    ac = torch.cumprod(1.0 - betas, dim=0)
    all_sig = torch.sqrt((1.0 - ac) / ac).numpy()
    tf = np.linspace(T - 1, 0, n, dtype=np.float64)
    frac = tf - np.floor(tf)
    assert np.all(np.abs(frac - 0.5) > 1e-3), "timestep rounding tie for T=%d n=%d" % (T, n)
    ts = np.floor(tf + 0.5).astype(np.int64)
    sig = np.append(np.interp(tf, np.arange(T), all_sig), 0.0)
    acn = ac.numpy()[ts]
    ts_o.append(ts.astype(np.float64))
    sig_o.append(sig)
    dt_o.append(sig[1:] - sig[:-1])
    s1m_o.append(np.sqrt(1.0 - acn))
    sa_o.append(np.sqrt(acn))
protocol.save(ts=np.concatenate(ts_o), sig=np.concatenate(sig_o), dt=np.concatenate(dt_o),
              s1m=np.concatenate(s1m_o), sa=np.concatenate(sa_o))
`
)

func diffFreeAll(h *harness.Harness, ptrs ...backend.DevicePtr) {
	for _, p := range ptrs {
		_ = h.Driver.Free(p)
	}
}

func diffAffine(seed int64, n int, lo, hi, mean float32) []float32 {
	v := harness.GenerateRandomFloats(seed, n, lo, hi)
	for i := range v {
		v[i] += mean
	}
	return v
}

func diffConst(n int, c float32) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = c
	}
	return v
}

func diffGuided(seed int64, n int, s float32) (cond, guided []float32) {
	cond = harness.GenerateRandomFloats(seed, n, -3, 3)
	uncond := harness.GenerateRandomFloats(seed+1, n, -3, 3)
	guided = make([]float32, n)
	for i := range guided {
		guided[i] = uncond[i] + s*(cond[i]-uncond[i])
	}
	return cond, guided
}

type diffRescaleCase struct {
	name         string
	phi          float32
	cond, guided []float32
}

type diffSchedCase struct {
	name         string
	train, steps int
	bs, be       float32
}

type topKCase struct {
	name        string
	vocab, K, B int
}

func runTorchTopK(t *testing.T, cases []topKCase) {
	env := torchref.Shared(t)
	h := harness.New(t)
	defer h.Close()

	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			logits := harness.GenerateRandomFloats(6401, c.B*c.vocab, -20, 20)
			ref := env.Run(t, `
import torch, protocol
ins, p, blobs = protocol.load()
x = torch.tensor(ins["x"], dtype=torch.float32).reshape(int(p["B"]), int(p["V"]))
vals, idx = torch.topk(x, int(p["K"]), dim=-1, largest=True, sorted=True)
protocol.save(v=vals.reshape(-1), i=idx.to(torch.float32).reshape(-1))
`, map[string]any{"B": c.B, "V": c.vocab, "K": c.K},
				map[string]torchref.Tensor{"x": torchref.T(logits, c.B, c.vocab)})

			dL := h.AllocAndUploadFloats(t, logits)
			dV := h.AllocDevice(t, int64(c.B*c.K*4))
			dI := h.AllocDevice(t, int64(c.B*c.K*4))
			defer func() {
				_ = h.Driver.Free(dL)
				_ = h.Driver.Free(dV)
				_ = h.Driver.Free(dI)
			}()
			require.NoError(t, h.MathEng.GPUTopKBatch(h.Ctx, dL, dV, dI, c.K, c.vocab, c.B))
			h.Synchronize(t)

			gotV := h.DownloadFloats(t, dV, c.B*c.K)
			gotI := h.DownloadInts(t, dI, c.B*c.K)
			assertClose(t, gotV, ref["v"].Data, 0, "TopK values "+c.name)
			for n := range gotI {
				row := n / c.K
				require.GreaterOrEqual(t, gotI[n], int32(0), "index %d out of range", n)
				require.Less(t, int(gotI[n]), c.vocab, "index %d out of range", n)
				require.Equal(t, logits[row*c.vocab+int(gotI[n])], gotV[n],
					"entry %d: returned index does not address the returned value", n)
			}
		})
	}
}

// topKPermutedLogits fills rows of distinct logits (a seeded permutation per row) so the top-K order is unique.
func topKPermutedLogits(rows, vocab int, seed uint64) []float32 {
	logits := make([]float32, rows*vocab)
	for r := 0; r < rows; r++ {
		state := seed + uint64(r)*7919
		perm := make([]int, vocab)
		for i := range perm {
			perm[i] = i
		}
		for i := vocab - 1; i > 0; i-- {
			state = state*6364136223846793005 + 1442695040888963407
			j := int((state >> 33) % uint64(i+1))
			perm[i], perm[j] = perm[j], perm[i]
		}
		for i, p := range perm {
			logits[r*vocab+i] = float32(p)*1e-3 - 5
		}
	}
	return logits
}

// stftWindowOracle is the float64 STFT definition with an explicit per-frame window (len(window) = window size).
func stftWindowOracle(in []float32, window []float64, batch, signalLen, fftSize, hopSize int) []float32 {
	windowSize := len(window)
	numFrames := (signalLen-windowSize)/hopSize + 1
	bins := fftSize/2 + 1
	out := make([]float32, batch*numFrames*bins*2)
	for b := 0; b < batch; b++ {
		for f := 0; f < numFrames; f++ {
			for k := 0; k < bins; k++ {
				var re, im float64
				for n := 0; n < windowSize; n++ {
					var x float64
					if idx := f*hopSize + n; idx < signalLen {
						x = float64(in[b*signalLen+idx])
					}
					a := -2.0 * math.Pi * float64(k*n) / float64(fftSize)
					re += x * window[n] * math.Cos(a)
					im += x * window[n] * math.Sin(a)
				}
				o := ((b*numFrames+f)*bins + k) * 2
				out[o], out[o+1] = float32(re), float32(im)
			}
		}
	}
	return out
}
