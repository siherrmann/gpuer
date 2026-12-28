package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDequantInto(t *testing.T) {
	t.Run("dequantize kernel for every format", func(t *testing.T) {
		rng := rand.New(rand.NewSource(7))
		for _, n := range []int{1, 31, 32, 33, 100, 1000, 40000} {
			out := make([]float32, n+1)
			clr := func() {
				for i := range out {
					out[i] = 555
				}
			}
			run := func(in []byte, code int) {
				clr()
				keRun(t, "dequantize_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, keBytes(in), f32Ptr(out), int32(n), int32(code))
				require.Equal(t, float32(555), out[n], "wrote past numElements (code %d n %d)", code, n)
			}
			buf, want := keBlocks(rng, n, true)
			run(buf, 0)
			keClose(t, fmt.Sprintf("q4_0 n=%d", n), out[:n], want, 0, 1e-6)
			buf, want = keBlocks(rng, n, false)
			run(buf, 1)
			keClose(t, fmt.Sprintf("q8_0 n=%d", n), out[:n], want, 0, 1e-6)

			raw := make([]byte, 4*n)
			rng.Read(raw)
			run(raw[:n], 2)
			for i := 0; i < n; i++ {
				require.Equal(t, float32(int8(raw[i]))/127, out[i])
			}
			run(raw[:2*n], 3)
			for i := 0; i < n; i++ {
				require.Equal(t, uint32(raw[2*i])<<16|uint32(raw[2*i+1])<<24, math.Float32bits(out[i]), "bf16 %d", i)
			}
			run(raw[:2*n], 30)
			for i := 0; i < n; i++ {
				require.Equal(t, uint32(raw[2*i])<<16|uint32(raw[2*i+1])<<24, math.Float32bits(out[i]), "bf16(30) %d", i)
			}
			hb := make([]byte, 2*n)
			for i := 0; i < n; i++ {
				h := keHalf((rng.Float32()*2 - 1) * 100)
				hb[2*i], hb[2*i+1] = byte(h), byte(h>>8)
			}
			run(hb, 4)
			for i := 0; i < n; i++ {
				require.Equal(t, keHalfVal(uint16(hb[2*i])|uint16(hb[2*i+1])<<8), float64(out[i]), "fp16 %d", i)
			}
			fl := keRand(9, n, 5)
			run(keBytes(unsafeBytes(fl)).Bytes(), 5)
			require.Equal(t, fl, out[:n])
			run(keBytes(unsafeBytes(fl)).Bytes(), 99)
			require.Equal(t, fl, out[:n])
		}
	})
	t.Run("dequantize kernel decodes the K-quants", func(t *testing.T) {
		rng := rand.New(rand.NewSource(11))
		for _, c := range []struct {
			code, size int
			dec        func([]byte, []float32, int)
		}{{12, 144, dequantizeQ4_K}, {13, Q_5_K_BLOCK_BYTES, dequantizeQ5_K}, {14, 210, dequantizeQ6_K}} {
			for _, n := range []int{1, 255, 256, 257, 1000, 5000} {
				buf := keSuperBlocks(rng, n, c.size)
				want := make([]float32, n)
				c.dec(buf, want, n)
				for _, name := range []string{"dequantize_kernel"} {
					out := make([]float32, n+1)
					out[n] = 555
					keRun(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, keBytes(buf), f32Ptr(out), int32(n), int32(c.code))
					require.Equal(t, float32(555), out[n])
					require.Equal(t, want, out[:n], "%s code %d n %d", name, c.code, n)
				}
			}
		}
	})
	r := rand.New(rand.NewSource(141))
	t.Run("fp32 copies the floats", func(t *testing.T) {
		out := make([]float32, 3)
		dequantInto(float32Bytes([]float32{1, -2, 3.5}), out, 3, DQ_F_32)
		assert.Equal(t, []float32{1, -2, 3.5}, out)
	})
	t.Run("bf16 widens by a 16 bit shift", func(t *testing.T) {
		bits := math.Float32bits(-1.5) >> 16
		out := make([]float32, 1)
		dequantInto([]byte{byte(bits), byte(bits >> 8)}, out, 1, DQ_BF_16)
		assert.Equal(t, float32(-1.5), out[0])
	})
	t.Run("fp16 decodes half precision", func(t *testing.T) {
		out := make([]float32, 2)
		dequantInto([]byte{0x00, 0x3c, 0x00, 0xc0}, out, 2, DQ_FP_16)
		assert.Equal(t, []float32{1, -2}, out)
	})
	t.Run("fp8 divides by 127", func(t *testing.T) {
		out := make([]float32, 2)
		dequantInto([]byte{127, 0x81}, out, 2, DQ_FP_8)
		assert.InDelta(t, 1.0, float64(out[0]), 1e-6)
		assert.InDelta(t, -1.0, float64(out[1]), 1e-6)
	})
	t.Run("q8_0 matches the GGUF reference and stops at n", func(t *testing.T) {
		buf, ref := packQ8_0GGUF(randFloats(r, 64, 1))
		out := make([]float32, 70)
		for i := range out {
			out[i] = 555
		}
		dequantInto(buf, out, 40, DQ_Q_8_0)
		assertClose(t, "q8_0", out[:40], ref[:40], 1e-6, 1e-6)
		assert.Equal(t, float32(555), out[40])
	})
	t.Run("q4_0 uses the GGUF nibble layout", func(t *testing.T) {
		buf, ref := packQ4_0GGUF(randFloats(r, 64, 1))
		out := make([]float32, 64)
		dequantInto(buf, out, 64, DQ_Q_4_0)
		assertClose(t, "q4_0", out, ref, 1e-6, 1e-6)
	})
	t.Run("k quants dispatch to their block decoders with a partial last block", func(t *testing.T) {
		const n = 300
		for _, c := range []struct {
			name  string
			f     dqFmt
			block int
			dec   func([]byte, []float32, int)
			fix   func(b []byte)
		}{
			{"q4_k", DQ_Q_4_K, 144, dequantizeQ4_K, func(b []byte) { b[0], b[1], b[2], b[3] = 0, 0x3c, 0, 0x3c }},
			{"q5_k", DQ_Q_5_K, Q_5_K_BLOCK_BYTES, dequantizeQ5_K, func(b []byte) { b[0], b[1], b[2], b[3] = 0, 0x3c, 0, 0x3c }},
			{"q6_k", DQ_Q_6_K, 210, dequantizeQ6_K, func(b []byte) { b[208], b[209] = 0, 0x3c }},
		} {
			in := make([]byte, 2*c.block)
			r.Read(in)
			c.fix(in[:c.block])
			c.fix(in[c.block:])
			want := make([]float32, 512)
			c.dec(in[:c.block], want, 256)
			c.dec(in[c.block:], want[256:], n-256)
			out := make([]float32, 512)
			dequantInto(in, out, n, c.f)
			assert.Equal(t, want[:n], out[:n], c.name)
			assert.Equal(t, float32(0), out[n], c.name)
		}
	})

}

func TestSoftmaxAV(t *testing.T) {
	t.Run("cross attention kernel", func(t *testing.T) {
		for _, c := range []struct {
			b, sq, skv, h, hd int
			causal            bool
		}{{1, 4, 6, 2, 8, false}, {2, 5, 5, 3, 16, true}, {1, 7, 3, 1, 4, true}, {2, 1, 9, 2, 12, false}} {
			q := keRand(91, c.b*c.h*c.sq*c.hd, 1)
			k := keRand(92, c.b*c.h*c.skv*c.hd, 1)
			v := keRand(93, c.b*c.h*c.skv*c.hd, 1)
			out := make([]float32, len(q))
			scale := float32(1 / math.Sqrt(float64(c.hd)))
			keRun(t, "cross_attention_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(q), f32Ptr(k), f32Ptr(v), f32Ptr(out),
				int32(c.b), int32(c.sq), int32(c.skv), int32(c.h), int32(c.hd), scale, b2i(c.causal))
			for bh := 0; bh < c.b*c.h; bh++ {
				for s := 0; s < c.sq; s++ {
					lim := c.skv
					if c.causal {
						lim = min(s+1, c.skv)
					}
					keys := make([]int, lim)
					for j := range keys {
						keys[j] = j
					}
					row := (bh*c.sq + s) * c.hd
					want := keAttnRef(q[row:row+c.hd],
						func(j int) []float32 { return k[(bh*c.skv+j)*c.hd : (bh*c.skv+j+1)*c.hd] },
						func(j int) []float32 { return v[(bh*c.skv+j)*c.hd : (bh*c.skv+j+1)*c.hd] }, keys, float64(scale), nil)
					keClose(t, fmt.Sprintf("cross %+v", c), out[row:row+c.hd], want, 2e-5, 2e-5)
				}
			}
		}
	})
	t.Run("windowed attention kernel", func(t *testing.T) {
		for _, c := range []struct {
			tokens, heads, hd int
			segs              []int32
			qStart, qCount    int
		}{
			{10, 2, 8, []int32{0, 10}, 0, 10},
			{20, 3, 16, []int32{0, 5, 12, 20}, 0, 20},
			{20, 2, 8, []int32{0, 5, 12, 20}, 7, 9},
			{15, 1, 4, []int32{2, 6, 11}, 0, 15},
			{9, 2, 8, []int32{0, 4, 4, 9}, 0, 9},
		} {
			rs := c.heads * c.hd
			q := keRand(101, c.tokens*rs, 1)
			k := keRand(102, c.tokens*rs, 1)
			v := keRand(103, c.tokens*rs, 1)
			out := make([]float32, c.tokens*rs)
			for i := range out {
				out[i] = 555
			}
			scale := float32(1 / math.Sqrt(float64(c.hd)))
			nSeg := len(c.segs) - 1
			keRun(t, "windowed_attention_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(q), f32Ptr(k), f32Ptr(v), i32Ptr(c.segs), f32Ptr(out),
				int32(nSeg), int32(c.tokens), int32(c.heads), int32(c.hd), scale, int32(c.qStart), int32(c.qCount))
			for i := 0; i < c.tokens; i++ {
				for h := 0; h < c.heads; h++ {
					got := out[i*rs+h*c.hd : i*rs+(h+1)*c.hd]
					if i < c.qStart || i >= c.qStart+c.qCount {
						for _, x := range got {
							require.Equal(t, float32(555), x, "row %d outside the query range was written", i)
						}
						continue
					}
					s0, s1 := 0, c.tokens
					for w := 0; w < nSeg; w++ {
						if i >= int(c.segs[w]) && i < int(c.segs[w+1]) {
							s0, s1 = int(c.segs[w]), int(c.segs[w+1])
							break
						}
					}
					var keys []int
					for j := s0; j < s1; j++ {
						keys = append(keys, j)
					}
					want := keAttnRef(q[i*rs+h*c.hd:i*rs+(h+1)*c.hd],
						func(j int) []float32 { return k[j*rs+h*c.hd : j*rs+(h+1)*c.hd] },
						func(j int) []float32 { return v[j*rs+h*c.hd : j*rs+(h+1)*c.hd] }, keys, float64(scale), nil)
					keClose(t, fmt.Sprintf("windowed %+v i=%d h=%d", c, i, h), got, want, 2e-5, 2e-5)
				}
			}
		}
	})
	t.Run("stft kernel", func(t *testing.T) {
		for _, c := range []struct{ batch, sig, fft, hop, win int }{
			{1, 8, 8, 4, 8}, {1, 256, 16, 8, 16}, {1, 2048, 512, 160, 400}, {3, 512, 64, 32, 64}, {2, 300, 32, 7, 20}, {1, 100, 16, 5, 24}, {1, 10, 8, 4, 16},
		} {
			frames := (c.sig-c.win)/c.hop + 1
			if frames <= 0 {
				continue
			}
			bins := c.fft/2 + 1
			in := make([]float32, c.batch*c.sig)
			for i := range in {
				in[i] = float32(math.Sin(float64(i%c.sig)*0.05+float64(i/c.sig))) * float32(1+i/c.sig)
			}
			out := make([]float32, c.batch*frames*bins*2+1)
			keRun(t, "stft_kernel", [3]uint32{uint32(frames), uint32(bins), uint32(c.batch)}, [3]uint32{1, 1, 1},
				f32Ptr(in), f32Ptr(out), int32(c.sig), int32(c.fft), int32(c.hop), int32(c.win), int32(c.batch))
			want := make([]float64, c.batch*frames*bins*2)
			for b := 0; b < c.batch; b++ {
				for f := 0; f < frames; f++ {
					for k := 0; k < bins; k++ {
						var re, im float64
						for n := 0; n < c.win; n++ {
							var x float64
							if idx := f*c.hop + n; idx < c.sig {
								x = float64(in[b*c.sig+idx])
							}
							w := 0.5 * (1 - math.Cos(2*math.Pi*float64(n)/float64(c.win)))
							a := -2 * math.Pi * float64(k*n) / float64(c.fft)
							re += x * w * math.Cos(a)
							im += x * w * math.Sin(a)
						}
						o := ((b*frames+f)*bins + k) * 2
						want[o], want[o+1] = re, im
					}
				}
			}
			keClose(t, fmt.Sprintf("stft %+v", c), out[:len(want)], want, 1e-3, 1e-4)
		}
	})
	keys := [][]float32{{0, 0}, {1, 0}, {2, 0}}
	vals := [][]float32{{0, 1}, {10, 1}, {20, 1}}
	kj := func(j int) []float32 { return keys[j] }
	vj := func(j int) []float32 { return vals[j] }
	want := func(mul float64, bias func(int) float64) []float64 {
		var sc [3]float64
		mx := math.Inf(-1)
		for j := range sc {
			sc[j] = float64(keys[j][0]) * mul
			if bias != nil {
				sc[j] += bias(j)
			}
			mx = math.Max(mx, sc[j])
		}
		var sum float64
		out := make([]float64, 2)
		for j := range sc {
			e := math.Exp(sc[j] - mx)
			sum += e
			out[0] += e * float64(vals[j][0])
			out[1] += e * float64(vals[j][1])
		}
		out[0] /= sum
		out[1] /= sum
		return out
	}
	t.Run("weights follow the softmax of the scaled scores", func(t *testing.T) {
		dst := make([]float32, 2)
		softmaxAV(dst, make([]float32, 3), kj, vj, []float32{1, 0}, 1, nil)
		w := want(1, nil)
		assert.InDelta(t, w[0], float64(dst[0]), 1e-4)
		assert.InDelta(t, w[1], float64(dst[1]), 1e-4)
	})
	t.Run("multiplier scales the scores", func(t *testing.T) {
		dst := make([]float32, 2)
		softmaxAV(dst, make([]float32, 3), kj, vj, []float32{1, 0}, 0.25, nil)
		w := want(0.25, nil)
		assert.InDelta(t, w[0], float64(dst[0]), 1e-4)
	})
	t.Run("bias function adjusts each score", func(t *testing.T) {
		dst := make([]float32, 2)
		bias := func(j int, s float32) float32 { return s + float32(5*(2-j)) }
		softmaxAV(dst, make([]float32, 3), kj, vj, []float32{1, 0}, 1, bias)
		w := want(1, func(j int) float64 { return float64(5 * (2 - j)) })
		assert.InDelta(t, w[0], float64(dst[0]), 1e-3)
	})
	t.Run("previous dst contents are cleared", func(t *testing.T) {
		dst := []float32{100, 100}
		softmaxAV(dst, make([]float32, 3), kj, vj, []float32{0, 0}, 1, nil)
		assert.InDelta(t, 10.0, float64(dst[0]), 1e-4)
		assert.InDelta(t, 1.0, float64(dst[1]), 1e-4)
	})
	t.Run("no keys produce zeros", func(t *testing.T) {
		dst := []float32{9, 9}
		softmaxAV(dst, nil, kj, vj, []float32{1, 0}, 1, nil)
		assert.Equal(t, []float32{0, 0}, dst)
	})
	t.Run("large scores do not overflow", func(t *testing.T) {
		dst := make([]float32, 2)
		softmaxAV(dst, make([]float32, 3), kj, vj, []float32{1000, 0}, 1, nil)
		assert.InDelta(t, 20.0, float64(dst[0]), 1e-3)
	})

}

func TestMatmulKernel(t *testing.T) {
	t.Run("every eager kernel is registered and extents are bounds checked", func(t *testing.T) {
		for _, n := range []string{
			"batchnorm1d_kernel", "concat_kernel", "cross_attention_kernel", "dequantize_kernel",
			"euler_step_kernel",
			"idefics3_merge_kernel", "gemm_f32_kernel",
			"gemm_f32_kernel", "rope2d3d_kernel", "softcap_kernel",
			"sqrt_kernel", "stft_kernel", "transpose_ple_kernel", "vision_rope2d_kernel", "rope_axial_kernel", "windowed_attention_kernel",
		} {
			_, ok := cpu.LookupKernel(n)
			require.Truef(t, ok, "%s not registered", n)
		}
		small := make([]float32, 4)
		require.Error(t, callKernel(t, "sqrt_kernel", [3]uint32{}, [3]uint32{}, f32Ptr(small), f32Ptr(small), int32(100)))
		require.Error(t, callKernel(t, "gemm_f32_kernel", [3]uint32{}, [3]uint32{}, f32Ptr(small), f32Ptr(small), f32Ptr(small),
			int32(4), int32(4), int32(4), int32(0), int32(0), int32(4), int32(4), int32(4)))
		require.Error(t, callKernel(t, "stft_kernel", [3]uint32{}, [3]uint32{}, f32Ptr(small), f32Ptr(small),
			int32(100), int32(16), int32(4), int32(16), int32(1)))
		require.Error(t, callKernel(t, "dequantize_kernel", [3]uint32{}, [3]uint32{}, keBytes(make([]byte, 10)), f32Ptr(make([]float32, 64)), int32(64), int32(0)))
	})
	t.Run("matmul kernels match the reference", func(t *testing.T) {
		for _, name := range []string{"gemm_f32_kernel", "gemm_f32_kernel"} {
			for _, c := range []struct {
				m, n, k        int
				ta, tb         bool
				padA, padB, pC int
			}{
				{1, 1, 1, false, false, 0, 0, 0}, {5, 7, 3, false, false, 0, 0, 0}, {17, 33, 20, true, false, 0, 0, 0},
				{9, 12, 40, false, true, 3, 5, 2}, {16, 16, 16, true, true, 1, 2, 3}, {40, 9, 70, false, false, 4, 0, 6},
				{3, 4, 0, false, false, 0, 0, 0},
			} {
				t.Run(fmt.Sprintf("%s/%+v", name, c), func(t *testing.T) {
					lda, ldb := c.k+c.padA, c.n+c.padB
					aRows := c.m
					if c.ta {
						lda, aRows = c.m+c.padA, c.k
					}
					bRows := c.k
					if c.tb {
						ldb, bRows = c.k+c.padB, c.n
					}
					ldc := c.n + c.pC
					A := keRand(51, aRows*lda+1, 1)
					B := keRand(52, bRows*ldb+1, 1)
					C := make([]float32, c.m*ldc+1)
					for i := range C {
						C[i] = float32(math.NaN())
					}
					keRun(t, name, [3]uint32{uint32(c.m), uint32(c.n), 1}, [3]uint32{16, 16, 1}, f32Ptr(A), f32Ptr(B), f32Ptr(C),
						int32(c.m), int32(c.n), int32(c.k), b2i(c.ta), b2i(c.tb), int32(lda), int32(ldb), int32(ldc))
					for r := 0; r < c.m; r++ {
						for col := 0; col < c.n; col++ {
							var want float64
							for p := 0; p < c.k; p++ {
								var av, bv float32
								if c.ta {
									av = A[p*lda+r]
								} else {
									av = A[r*lda+p]
								}
								if c.tb {
									bv = B[col*ldb+p]
								} else {
									bv = B[p*ldb+col]
								}
								want += float64(av) * float64(bv)
							}
							require.InDelta(t, want, float64(C[r*ldc+col]), 1e-4, "r=%d c=%d", r, col)
						}
					}
				})
			}
		}
	})
	t.Run("scalar arguments passed as buffers", func(t *testing.T) {
		m, n, k := 6, 5, 8
		A, B := keRand(61, m*k, 1), keRand(62, k*n, 1)
		C1, C2 := make([]float32, m*n), make([]float32, m*n)
		keRun(t, "gemm_f32_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(A), f32Ptr(B), f32Ptr(C1),
			int32(m), int32(n), int32(k), int32(0), int32(0), int32(k), int32(n), int32(n))
		keRun(t, "gemm_f32_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(A), f32Ptr(B), f32Ptr(C2),
			keI32Buf(int32(m)), keI32Buf(int32(n)), keI32Buf(int32(k)), keI32Buf(0), keI32Buf(0), keI32Buf(int32(k)), keI32Buf(int32(n)), keI32Buf(int32(n)))
		require.Equal(t, C1, C2)
	})
	call := func(t *testing.T, a, b, c []float32, args ...int32) error {
		t.Helper()
		all := []any{f32Ptr(a), f32Ptr(b), f32Ptr(c)}
		for _, v := range args {
			all = append(all, v)
		}
		return callKernel(t, "gemm_f32_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, all...)
	}
	t.Run("known product with default leading dimensions", func(t *testing.T) {
		c := make([]float32, 4)
		require.NoError(t, call(t, []float32{1, 2, 3, 4}, []float32{5, 6, 7, 8}, c, 2, 2, 2, 0, 0, 0, 0, 0))
		assert.Equal(t, []float32{19, 22, 43, 50}, c)
	})
	t.Run("empty output dimensions are a no-op", func(t *testing.T) {
		c := []float32{7}
		require.NoError(t, call(t, []float32{1}, []float32{1}, c, 0, 1, 1, 0, 0, 1, 1, 1))
		require.NoError(t, call(t, []float32{1}, []float32{1}, c, 1, 0, 1, 0, 0, 1, 1, 1))
		assert.Equal(t, []float32{7}, c)
	})
	t.Run("k zero clears C", func(t *testing.T) {
		c := []float32{5, 5, 5, 5}
		require.NoError(t, call(t, []float32{0}, []float32{0}, c, 2, 2, 0, 0, 0, 0, 0, 2))
		assert.Equal(t, []float32{0, 0, 0, 0}, c)
	})
	t.Run("short operand buffers error", func(t *testing.T) {
		err := call(t, make([]float32, 1), make([]float32, 4), make([]float32, 4), 2, 2, 2, 0, 0, 2, 2, 2)
		assert.ErrorContains(t, err, "buffer 0 holds")
		err = call(t, make([]float32, 4), make([]float32, 1), make([]float32, 4), 2, 2, 2, 0, 0, 2, 2, 2)
		assert.ErrorContains(t, err, "buffer 1 holds")
	})
	t.Run("short output buffer errors", func(t *testing.T) {
		err := call(t, make([]float32, 4), make([]float32, 4), make([]float32, 1), 2, 2, 2, 0, 0, 2, 2, 2)
		assert.ErrorContains(t, err, "buffer 2 holds")
	})
	t.Run("missing scalar arguments fail", func(t *testing.T) {
		err := callKernel(t, "gemm_f32_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 1)))
		assert.Error(t, err)
	})

}

func TestDqFormat(t *testing.T) {
	cases := []struct {
		code   int
		matmul bool
		want   dqFmt
	}{
		{0, false, DQ_Q_4_0}, {1, false, DQ_Q_8_0}, {2, false, DQ_FP_8},
		{3, false, DQ_BF_16}, {3, true, DQ_F_32},
		{4, false, DQ_FP_16}, {12, false, DQ_Q_4_K}, {13, false, DQ_Q_5_K}, {14, false, DQ_Q_6_K},
		{30, false, DQ_BF_16}, {30, true, DQ_BF_16},
		{5, false, DQ_F_32}, {99, false, DQ_F_32}, {-1, false, DQ_F_32},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("code %d matmul %v", c.code, c.matmul), func(t *testing.T) {
			assert.Equal(t, c.want, dqFormat(c.code, c.matmul))
		})
	}

}

func TestDqFmt_unit(t *testing.T) {
	cases := []struct {
		f                 dqFmt
		elems, blockBytes int
	}{
		{DQ_Q_4_0, 32, 18}, {DQ_Q_8_0, 32, 34}, {DQ_FP_8, 1, 1}, {DQ_BF_16, 1, 2}, {DQ_FP_16, 1, 2},
		{DQ_Q_4_K, 256, 144}, {DQ_Q_5_K, 256, Q_5_K_BLOCK_BYTES}, {DQ_Q_6_K, 256, 210}, {DQ_F_32, 1, 4},
	}
	for _, c := range cases {
		t.Run(fmt.Sprint(int(c.f)), func(t *testing.T) {
			e, b := c.f.unit()
			assert.Equal(t, c.elems, e)
			assert.Equal(t, c.blockBytes, b)
		})
	}

}

func TestDqFmt_bytesFor(t *testing.T) {
	t.Run("rounds up to whole blocks", func(t *testing.T) {
		assert.Equal(t, 18, DQ_Q_4_0.bytesFor(1))
		assert.Equal(t, 36, DQ_Q_4_0.bytesFor(33))
		assert.Equal(t, 34, DQ_Q_8_0.bytesFor(32))
		assert.Equal(t, 144, DQ_Q_4_K.bytesFor(200))
		assert.Equal(t, 210*2, DQ_Q_6_K.bytesFor(257))
	})
	t.Run("element formats scale linearly", func(t *testing.T) {
		assert.Equal(t, 12, DQ_F_32.bytesFor(3))
		assert.Equal(t, 6, DQ_FP_16.bytesFor(3))
		assert.Equal(t, 3, DQ_FP_8.bytesFor(3))
	})
	t.Run("zero elements need no bytes", func(t *testing.T) {
		assert.Equal(t, 0, DQ_Q_4_0.bytesFor(0))
		assert.Equal(t, 0, DQ_F_32.bytesFor(0))
	})

}
