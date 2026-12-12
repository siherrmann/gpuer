package bench

// GPU-time dominated benchmarks of the packed (ragged-sequence) family of packed.metal: the GLiNER / DeBERTa encoder
// path the extraction and ranking models run through the math engine (GemmBiasAct, DisentangledAttentionPacked,
// RelBiasAttentionPacked, BiLSTMPacked, SpanHiddenPacked). One op is a chain of eager math-engine dispatches, each over
// its own memory region, encoded into the stream's one command buffer and closed by one commit and sync, with five
// warm-up ops before the timer; grids and threadgroups are the Metal math engine's (mathPacked.go). Shapes: a
// DeBERTa-v3-base encoder (hidden 768, 12 heads of 64, intermediate 3072, 256 position buckets over 512 relative
// positions) over a 512-token batch of four 128-token sequences, a T5-style relative-bias encoder of the same width,
// and GLiNER's bidirectional LSTM (hidden 384 per direction). These are what the kernel optimisation pass of
// platform/KERNEL_OPTIMIZATION.md measures with -benchtime 10x.

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"

	"github.com/stretchr/testify/require"
)

// DeBERTa-v3-base encoder geometry.
const (
	pkHidden  = 768
	pkHeads   = 12
	pkHeadDim = 64
	pkInter   = 3072
	pkBuckets = 256
	pkMaxRel  = 512
)

// pkSeqLens is the packed batch: four sequences of 128 tokens.
var pkSeqLens = []int{128, 128, 128, 128}

// runEager times reps calls of dispatch (one per memory region) closed by one commit and sync, after five warm-up ops.
func (e *ewEnv) runEager(b *testing.B, reps int, dispatch func(r int) error) {
	b.ReportAllocs()
	chain := func() {
		for r := 0; r < reps; r++ {
			require.NoError(b, dispatch(r))
		}
		require.NoError(b, e.bh.D.CommitDeferred(e.bh.Ctx.Stream))
		require.NoError(b, e.bh.D.SynchronizeDevice())
	}
	for range 5 {
		chain()
	}
	b.ResetTimer()
	for range b.N {
		chain()
	}
	b.StopTimer()
	b.ReportMetric(b.Elapsed().Seconds()/float64(b.N)/float64(reps)*1e6, "us/rep")
}

// halfRegions returns reps regions of n fp16 values each in [lo, hi], converted on the device.
func (e *ewEnv) halfRegions(b *testing.B, seed int64, n, reps int, lo, hi float32) func(r int) backend.DevicePtr {
	src := e.alloc(b, harness.GenerateRandomFloats(seed, n*reps, lo, hi))
	dst, err := e.bh.D.Alloc(int64(n*reps) * 2)
	require.NoError(b, err)
	e.bufs = append(e.bufs, dst)
	require.NoError(b, e.bh.Me.ConvertF32ToF16(e.bh.Ctx, src, dst, n*reps))
	require.NoError(b, e.bh.D.CommitDeferred(e.bh.Ctx.Stream))
	require.NoError(b, e.bh.D.SynchronizeDevice())
	return func(r int) backend.DevicePtr { return dst.Offset(int64(r*n)*2, int64(n)*2) }
}

// BenchmarkPackedFamily_Gemm measures packed_gemm_f16_kernel (GemmBiasAct, fp16 weights, fp32 activations) at the
// encoder's FFN up (GELU) and down projections and the attention output projection over a 512-token batch, and a
// 64-token batch.
func BenchmarkPackedFamily_Gemm(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, c := range []struct {
		name    string
		m, k, n int
		act     backend.ActKind
		reps    int
	}{
		{"up_M512_K768_N3072", 512, pkHidden, pkInter, backend.ACT_GELU, 8},
		{"down_M512_K3072_N768", 512, pkInter, pkHidden, backend.ACT_NONE, 8},
		{"proj_M512_K768_N768", 512, pkHidden, pkHidden, backend.ACT_NONE, 16},
		{"proj_M64_K768_N768", 64, pkHidden, pkHidden, backend.ACT_NONE, 32},
	} {
		b.Run(c.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			a := e.regions(b, 1, c.m*c.k, c.reps, -1, 1)
			w := e.halfRegions(b, 2, c.n*c.k, c.reps, -0.05, 0.05)
			bias := e.regions(b, 3, c.n, c.reps, -0.5, 0.5)
			out := e.regions(b, 4, c.m*c.n, c.reps, 0, 0)
			e.runEager(b, c.reps, func(r int) error {
				return bh.Me.GemmBiasAct(bh.Ctx, a(r), w(r), bias(r), out(r), c.m, c.k, c.n, c.act, backend.QUANT_FP_16)
			})
		})
	}
}

// BenchmarkPackedFamily_Attention measures packed_deb_attn_wave_kernel (DeBERTa disentangled attention with both
// positional terms) and packed_relbias_attn_wave_kernel (T5 relative bias, max distance 128) over the packed batch.
func BenchmarkPackedFamily_Attention(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const reps = 16
	lay, err := backend.NewPackedLayout(bh.D, pkSeqLens)
	require.NoError(b, err)
	defer lay.Free(bh.D)
	n := lay.T * pkHidden
	b.Run("deberta_T512_h12_hd64", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		q, k, v := e.regions(b, 1, n, reps, -0.5, 0.5), e.regions(b, 2, n, reps, -0.5, 0.5), e.regions(b, 3, n, reps, -1, 1)
		pk := e.regions(b, 4, 2*pkBuckets*pkHidden, reps, -0.5, 0.5)
		pq := e.regions(b, 5, 2*pkBuckets*pkHidden, reps, -0.5, 0.5)
		out := e.regions(b, 6, n, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return bh.Me.DisentangledAttentionPacked(bh.Ctx, q(r), k(r), v(r), pk(r), pq(r), out(r), lay, pkHeads, pkHeadDim,
				pkBuckets, pkBuckets, pkMaxRel, 13.86, true, true)
		})
	})
	b.Run("relbias_T512_h12_hd64", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		const maxDist = 128
		q, k, v := e.regions(b, 1, n, reps, -0.5, 0.5), e.regions(b, 2, n, reps, -0.5, 0.5), e.regions(b, 3, n, reps, -1, 1)
		bias := e.regions(b, 4, (2*maxDist+1)*pkHeads, reps, -1, 1)
		out := e.regions(b, 6, n, reps, 0, 0)
		e.runEager(b, reps, func(r int) error {
			return bh.Me.RelBiasAttentionPacked(bh.Ctx, q(r), k(r), v(r), bias(r), out(r), lay, pkHeads, pkHeadDim, maxDist, 0.125)
		})
	})
}

// BenchmarkPackedFamily_BiLSTM measures packed_bilstm_kernel: GLiNER's bidirectional word LSTM (hidden 384 per
// direction) over four sequences of 128 words, and the span representation (packed_span_hidden_kernel) over the same
// words at maximum span width 12.
func BenchmarkPackedFamily_BiLSTM(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	const H, reps = 384, 4
	words := 0
	starts, lens := []int32{}, []int32{}
	for _, l := range pkSeqLens {
		starts, lens = append(starts, int32(words)), append(lens, int32(l))
		words += l
	}
	b.Run("bilstm_S4x128_H384", func(b *testing.B) {
		e := &ewEnv{bh: bh}
		defer e.free()
		gx := e.regions(b, 1, 2*words*4*H, reps, -1, 1)
		hhT := e.regions(b, 2, 2*H*4*H, reps, -0.05, 0.05)
		out := e.regions(b, 3, words*2*H, reps, 0, 0)
		ws, wl := e.allocInts(b, starts), e.allocInts(b, lens)
		e.runEager(b, reps, func(r int) error {
			return bh.Me.BiLSTMPacked(bh.Ctx, gx(r), hhT(r), out(r), ws, wl, len(pkSeqLens), words, H, 2)
		})
	})
	b.Run("spanhidden_W512_MW12_mid768", func(b *testing.B) {
		const mw, mid, sreps = 12, pkHidden, 16
		e := &ewEnv{bh: bh}
		defer e.free()
		ends := make([]int32, 0, words)
		for i, l := range pkSeqLens {
			for range l {
				ends = append(ends, starts[i]+int32(l))
			}
		}
		a, bm := e.regions(b, 1, words*mid, sreps, -1, 1), e.regions(b, 2, words*mid, sreps, -1, 1)
		b1 := e.alloc(b, harness.GenerateRandomFloats(3, mid, -0.5, 0.5))
		out := e.regions(b, 4, words*mw*mid, sreps, 0, 0)
		we := e.allocInts(b, ends)
		e.runEager(b, sreps, func(r int) error {
			return bh.Me.SpanHiddenPacked(bh.Ctx, a(r), bm(r), b1, out(r), we, words, mw, mid)
		})
	})
}

// BenchmarkNNFamily_Conv1D measures conv1d_kernel and conv_transpose1d_kernel with the Metal math engine's launch
// (Conv1D / ConvTranspose1D: 32 x 8 threads per threadgroup over time steps x output channels) at audio-codec (Mimi /
// SEANet) shapes: a dense 512-channel kernel-3 conv over 1000 steps, a 64-channel kernel-7 conv over 24000 steps, and the
// 512 -> 256 channel, stride-4 kernel-8 upsampling transposed conv over 250 steps.
func BenchmarkNNFamily_Conv1D(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, c := range []struct {
		name                                   string
		inC, outC, inT, k, stride, dil, groups int
		transposed                             bool
		reps                                   int
	}{
		{"conv_C512_K3_T1000", 512, 512, 1002, 3, 1, 1, 1, false, 8},
		{"conv_C64_K7_T24000", 64, 64, 24006, 7, 1, 1, 1, false, 8},
		{"convT_C512to256_K8_S4_T250", 512, 256, 250, 8, 4, 1, 1, true, 8},
	} {
		b.Run(c.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			outT := (c.inT-c.dil*(c.k-1)-1)/c.stride + 1
			wN := c.outC * c.inC / c.groups * c.k
			if c.transposed {
				outT = (c.inT-1)*c.stride + c.k
				wN = c.inC * c.outC / c.groups * c.k
			}
			in := e.regions(b, 1, c.inC*c.inT, c.reps, -1, 1)
			w := e.regions(b, 2, wN, c.reps, -0.1, 0.1)
			bias := e.alloc(b, harness.GenerateRandomFloats(3, c.outC, -0.5, 0.5))
			out := e.regions(b, 4, c.outC*outT, c.reps, 0, 0)
			e.runEager(b, c.reps, func(r int) error {
				if c.transposed {
					return bh.Me.ConvTranspose1D(bh.Ctx, in(r), w(r), bias, out(r), c.inC, c.outC, c.inT, c.k, c.stride, c.groups, outT)
				}
				return bh.Me.Conv1D(bh.Ctx, in(r), w(r), bias, out(r), c.inC, c.outC, c.inT, c.k, c.stride, c.dil, c.groups, outT)
			})
		})
	}
}

// BenchmarkNNFamily_TransposePermute measures transpose_permute_kernel with the compiler's launch
// (compileTransposePermute: 4 dims, 256 threads per threadgroup, one thread per element) on a diffusion UNet feature
// map [2, 320, 64, 64] permuted to channels-last (0, 2, 3, 1) and an attention split [1, 4096, 8, 40] to (0, 2, 1, 3).
func BenchmarkNNFamily_TransposePermute(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, c := range []struct {
		name  string
		shape [4]int32
		perm  [4]int32
		reps  int
	}{
		{"nchw_to_nhwc_2x320x64x64", [4]int32{2, 320, 64, 64}, [4]int32{0, 2, 3, 1}, 16},
		{"heads_1x4096x8x40", [4]int32{1, 4096, 8, 40}, [4]int32{0, 2, 1, 3}, 16},
	} {
		b.Run(c.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			sh := c.shape
			total := int(sh[0] * sh[1] * sh[2] * sh[3])
			inS := []int32{sh[1] * sh[2] * sh[3], sh[2] * sh[3], sh[3], 1}
			o := [4]int32{sh[c.perm[0]], sh[c.perm[1]], sh[c.perm[2]], sh[c.perm[3]]}
			outS := []int32{o[1] * o[2] * o[3], o[2] * o[3], o[3], 1}
			in := e.regions(b, 1, total, c.reps, -1, 1)
			out := e.regions(b, 2, total, c.reps, 0, 0)
			consts := []backend.DevicePtr{e.u(b, 4), e.u(b, uint32(total)), e.allocInts(b, inS), e.allocInts(b, outS), e.allocInts(b, c.perm[:])}
			e.run(b, c.reps, ewStep{kernel: backend.KERNEL_TRANSPOSE_PERMUTE,
				grid: [3]uint32{uint32((total + 255) / 256), 1, 1}, tg: [3]uint32{256, 1, 1},
				args: func(r int) []backend.DevicePtr { return append([]backend.DevicePtr{in(r), out(r)}, consts...) }})
		})
	}
}

// BenchmarkNNFamily_Conv2D measures conv2d_kernel with the Metal math engine's launch (Conv2D: an 8 x 8 output tile by
// 32 output channels per threadgroup) at the SDXL UNet and VAE shapes that dominate an image's GPU time: the 3x3
// convolutions of the 1280-channel 32x32 level (2560 -> 1280 after a skip concat), the 320-channel levels at 64x64 and
// 128x128, the stride-2 downsample, a 1x1 skip projection, and a 128-channel VAE decoder conv at 256x256. It reports
// the arithmetic rate (2 * outC * inC * kH * kW * outH * outW flops per convolution) as GFLOPS.
func BenchmarkNNFamily_Conv2D(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, c := range []struct {
		name                         string
		inC, outC, inH, inW, k, s, p int
		reps                         int
	}{
		{"unet_3x3_2560to1280_32x32", 2560, 1280, 32, 32, 3, 1, 1, 1},
		{"unet_3x3_320_64x64", 320, 320, 64, 64, 3, 1, 1, 2},
		{"unet_3x3_320_128x128", 320, 320, 128, 128, 3, 1, 1, 1},
		{"unet_3x3s2_320_128to64", 320, 320, 128, 128, 3, 2, 1, 2},
		{"unet_1x1_2560to1280_32x32", 2560, 1280, 32, 32, 1, 1, 0, 2},
		{"vae_3x3_128_256x256", 128, 128, 256, 256, 3, 1, 1, 1},
	} {
		b.Run(c.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			outH := (c.inH+2*c.p-c.k)/c.s + 1
			outW := (c.inW+2*c.p-c.k)/c.s + 1
			in := e.regions(b, 1, c.inC*c.inH*c.inW, c.reps, -1, 1)
			w := e.regions(b, 2, c.outC*c.inC*c.k*c.k, c.reps, -0.05, 0.05)
			bias := e.alloc(b, harness.GenerateRandomFloats(3, c.outC, -0.5, 0.5))
			out := e.regions(b, 4, c.outC*outH*outW, c.reps, 0, 0)
			e.runEager(b, c.reps, func(r int) error {
				return bh.Me.Conv2D(bh.Ctx, in(r), w(r), bias, out(r), 1, c.inC, c.outC, c.inH, c.inW, c.k, c.k, c.s, c.s, c.p, c.p)
			})
			flops := 2 * float64(c.outC) * float64(c.inC) * float64(c.k*c.k) * float64(outH*outW)
			b.ReportMetric(flops*float64(b.N*c.reps)/b.Elapsed().Seconds()/1e9, "GFLOPS")
		})
	}
}

// BenchmarkNNFamily_GroupNorm measures groupnorm_kernel with the Metal math engine's launch (GroupNorm: one
// threadgroup per (group, batch) pair) at the SDXL VAE decoder's 32-group norms, the largest single dispatches of an
// image: 128 channels at 1024x1024, 256 at 512x512, 512 at 256x256, and the UNet's 320 channels at 128x128. us/rep
// is the time of one dispatch, which macOS must not see run long (see compileConv2D); GB/s counts one read and one
// write of the tensor.
func BenchmarkNNFamily_GroupNorm(b *testing.B) {
	bh := harness.NewRaw(b)
	defer bh.Close()
	for _, c := range []struct {
		name         string
		ch, h, w, ng int
		reps         int
	}{
		{"vae_128_1024x1024", 128, 1024, 1024, 32, 1},
		{"vae_256_512x512", 256, 512, 512, 32, 1},
		{"vae_512_256x256", 512, 256, 256, 32, 2},
		{"unet_320_128x128", 320, 128, 128, 32, 4},
	} {
		b.Run(c.name, func(b *testing.B) {
			e := &ewEnv{bh: bh}
			defer e.free()
			n := c.ch * c.h * c.w
			in := e.regions(b, 1, n, c.reps, -1, 1)
			gamma := e.alloc(b, harness.GenerateRandomFloats(2, c.ch, 0.5, 1.5))
			beta := e.alloc(b, harness.GenerateRandomFloats(3, c.ch, -0.5, 0.5))
			out := e.regions(b, 4, n, c.reps, 0, 0)
			e.runEager(b, c.reps, func(r int) error {
				return bh.Me.GroupNorm(bh.Ctx, in(r), gamma, beta, out(r), 1, c.ch, c.h, c.w, c.ng, 1e-5)
			})
			b.ReportMetric(8*float64(n)*float64(b.N*c.reps)/b.Elapsed().Seconds()/1e9, "GB/s")
		})
	}
}
