package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPleUpdateBatched(t *testing.T) {
	t.Run("matches the float64 reference for each quantization and batch size", func(t *testing.T) {
		for _, tc := range []struct {
			name  string
			q     program.VMQuantType
			batch int
		}{
			{"q4k_decode", program.QUANT_Q_4_K, 1},
			{"q4k_prefill", program.QUANT_Q_4_K, 5},
			{"bf16_prefill", program.QUANT_BF_16, 3},
			{"fp32_prefill", program.QUANT_FP_32, 4},
			{"q6k_decode", program.QUANT_Q_6_K, 1},
			{"q8_0_decode", program.QUANT_Q_8_0, 1},
			{"q8_0_prefill", program.QUANT_Q_8_0, 5},
		} {
			t.Run(tc.name, func(t *testing.T) {
				r := rand.New(rand.NewSource(40))
				const (
					layers = 2
					pleDim = 128
					hidden = 128
					vocab  = 9
				)
				N := tc.batch
				total := layers * pleDim
				projScale := float32(1.0 / hidden)
				toks := []int32{2, 8, 0, 7, 3}[:N]

				inAll := randFloats(r, N*hidden, 1)
				modelProj := randFloats(r, total*hidden, 0.1)
				norm := randFloats(r, pleDim, 1)
				for i := range norm {
					norm[i] += 1.5
				}
				embBytes, embRef := ksPack(t, r, tc.q, vocab, total, 0.2)

				offHidden := uint64(0)
				offPLE := uint64(N * hidden)
				offTok := offPLE + uint64(layers*N*pleDim)
				e := newKEnv(t, int(offTok)+N+8, 0, 0)
				copy(e.Act[offHidden:], inAll)
				for i, tk := range toks {
					e.Act[int(offTok)+i] = math.Float32frombits(uint32(tk))
				}
				e.StateU[3] = uint32(N)
				e.Bufs.PLETokenEmbd = cpu.WrapBytes(embBytes)
				e.Bufs.PLEModelProj = f32Ptr(modelProj)
				e.Bufs.PLEProjNorm = f32Ptr(norm)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.PLEUpdateWithScale(offHidden, offPLE, offTok, layers, pleDim, hidden, projScale, tc.q)
				})

				tokScale := math.Sqrt(pleDim)
				for p := 0; p < N; p++ {
					for l := 0; l < layers; l++ {
						pv := make([]float64, pleDim)
						var sumSq float64
						for j := 0; j < pleDim; j++ {
							var dot float64
							for k := 0; k < hidden; k++ {
								dot += float64(inAll[p*hidden+k]) * float64(modelProj[(l*pleDim+j)*hidden+k])
							}
							pv[j] = dot * float64(projScale)
							sumSq += pv[j] * pv[j]
						}
						inv := 1 / math.Sqrt(sumSq/pleDim+1e-6)
						for j := 0; j < pleDim; j++ {
							tv := float64(embRef[int(toks[p])*total+l*pleDim+j])
							want := (pv[j]*inv*float64(norm[j]) + tv*tokScale) * 0.7071067811865475
							got := e.Act[int(offPLE)+(l*N+p)*pleDim+j]
							require.InDeltaf(t, want, float64(got), 1e-4+1e-4*math.Abs(want), "pos %d layer %d elem %d", p, l, j)
						}
					}
				}
			})
		}
	})
	t.Run("without PLE tensors the output is untouched", func(t *testing.T) {
		e := newKEnv(t, 256, 0, 0)
		for i := range e.Act {
			e.Act[i] = 7
		}
		e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.PLEUpdateWithScale(0, 64, 200, 2, 16, 8, 0.1, program.QUANT_FP_32)
		})
		require.Equal(t, float32(7), e.Act[64])
	})
	const name = "ple_update_batched_kernel"
	mk := func(batch, dimM, dimN, dimK int) []any {
		total := dimM * dimN
		return []any{
			i32Ptr(make([]int32, max(batch, 1))), f32Ptr(make([]float32, max(batch*dimK, 1))), nil, nil, nil,
			f32Ptr(make([]float32, max(batch*total, 1))), u32Ptr([]uint32{0, 0, 0, uint32(batch)}),
			int32(dimM), int32(dimN), int32(dimK), float32(1), uint32(0),
		}
	}
	t.Run("non-positive layer or width is a no-op", func(t *testing.T) {
		args := mk(1, 0, 4, 4)
		assert.NoError(t, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...))
		args = mk(1, 2, 0, 4)
		assert.NoError(t, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...))
	})
	t.Run("short input activations error", func(t *testing.T) {
		args := mk(2, 1, 4, 4)
		args[1] = f32Ptr(make([]float32, 3))
		err := callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "inA")
	})
	t.Run("short output errors", func(t *testing.T) {
		args := mk(2, 1, 4, 4)
		args[5] = f32Ptr(make([]float32, 3))
		err := callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "out")
	})
	t.Run("short projection errors", func(t *testing.T) {
		args := mk(1, 1, 4, 4)
		args[3] = f32Ptr(make([]float32, 2))
		err := callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...)
		assert.ErrorContains(t, err, "modelProj")
	})
	t.Run("without projection or embeddings the output is zero", func(t *testing.T) {
		args := mk(1, 2, 4, 4)
		require.NoError(t, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...))
		assert.Equal(t, make([]float32, 8), toFloat32Slice(args[5].(*cpu.DevicePtr)))
	})
	t.Run("missing arguments fail", func(t *testing.T) {
		assert.Error(t, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 1))))
	})

}

func TestEmbedRowKernel(t *testing.T) {
	t.Run("gather_logits_kernel pads out of range tokens with negative infinity", func(t *testing.T) {
		const B, vocab, n = 3, 10, 4
		logits := make([]float32, B*vocab)
		for i := range logits {
			logits[i] = float32(i) * 0.5
		}
		idx := []int32{0, 9, -1, 10, 3, 3, 1, 100, -5, 2, 4, 6}
		out := make([]float32, B*n)
		require.NoError(t, callKernel(t, "gather_logits_kernel", [3]uint32{B * n, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr(logits), i32Ptr(idx), f32Ptr(out), int32(n), int32(vocab), int32(B)))
		for i := range out {
			tok, b := int(idx[i]), i/n
			if tok < 0 || tok >= vocab {
				require.Truef(t, math.IsInf(float64(out[i]), -1), "slot %d", i)
			} else {
				require.Equal(t, logits[b*vocab+tok], out[i])
			}
		}
	})
	t.Run("embedding lookup kernels decode every format", func(t *testing.T) {
		r := rand.New(rand.NewSource(32))
		const dim, vocab = 512, 40
		for _, tc := range []struct {
			name string
			code int32
			q    program.VMQuantType
		}{
			{"q4_0", 0, program.QUANT_Q_4_0}, {"q8_0", 1, program.QUANT_Q_8_0}, {"fp32", 3, program.QUANT_FP_32},
			{"fp16", 4, program.QUANT_FP_16}, {"q4_k", 12, program.QUANT_Q_4_K}, {"q6_k", 14, program.QUANT_Q_6_K},
			{"bf16", 30, program.QUANT_BF_16},
		} {
			t.Run(tc.name, func(t *testing.T) {
				bytes, ref := ksPack(t, r, tc.q, vocab, dim, 1)
				const scale = float32(1.75)
				check := func(got []float32, tok int) {
					if tok < 0 {
						tok = 0
					}
					for j := 0; j < dim; j++ {
						require.InDeltaf(t, ref[tok*dim+j]*scale, got[j], 1e-5+1e-5*math.Abs(float64(ref[tok*dim+j]*scale)), "tok %d [%d]", tok, j)
					}
				}
				out := make([]float32, dim)
				for _, tok := range []int{0, 17, vocab - 1, -3} {
					require.NoError(t, callKernel(t, "embedding_lookup_kernel", [3]uint32{1, 1, 1}, [3]uint32{256, 1, 1},
						cpu.WrapBytes(bytes), f32Ptr(out), int32(tok), int32(dim), tc.code, scale))
					check(out, tok)
				}
				seq := []int32{3, 39, 0, 21, 21}
				mat := make([]float32, len(seq)*dim)
				require.NoError(t, callKernel(t, "embedding_lookup_batched_kernel", [3]uint32{uint32(len(seq)), 1, 1}, [3]uint32{256, 1, 1},
					cpu.WrapBytes(bytes), f32Ptr(mat), i32Ptr(seq), uint32(len(seq)), uint32(dim), uint32(tc.code), scale))
				for s, tok := range seq {
					check(mat[s*dim:(s+1)*dim], int(tok))
				}
			})
		}
	})
	table := float32Bytes([]float32{1, 2, 3, 4, 5, 6})
	t.Run("fp32 row with scale", func(t *testing.T) {
		dst := make([]float32, 3)
		require.True(t, embedRowKernel(table, 1, 3, backend.QUANT_FP_32, dst, 2))
		assert.Equal(t, []float32{8, 10, 12}, dst)
	})
	t.Run("unit scale leaves values unchanged", func(t *testing.T) {
		dst := make([]float32, 3)
		require.True(t, embedRowKernel(table, 0, 3, backend.QUANT_FP_32, dst, 1))
		assert.Equal(t, []float32{1, 2, 3}, dst)
	})
	t.Run("negative token is clamped to zero", func(t *testing.T) {
		dst := make([]float32, 3)
		require.True(t, embedRowKernel(table, -5, 3, backend.QUANT_FP_32, dst, 1))
		assert.Equal(t, []float32{1, 2, 3}, dst)
	})
	t.Run("token past the table returns false", func(t *testing.T) {
		dst := []float32{9, 9, 9}
		assert.False(t, embedRowKernel(table, 2, 3, backend.QUANT_FP_32, dst, 1))
		assert.Equal(t, []float32{9, 9, 9}, dst)
	})
	t.Run("invalid dimension or short destination returns false", func(t *testing.T) {
		assert.False(t, embedRowKernel(table, 0, 0, backend.QUANT_FP_32, make([]float32, 3), 1))
		assert.False(t, embedRowKernel(table, 0, -1, backend.QUANT_FP_32, make([]float32, 3), 1))
		assert.False(t, embedRowKernel(table, 0, 3, backend.QUANT_FP_32, make([]float32, 2), 1))
	})
	t.Run("fp8 divides by 127", func(t *testing.T) {
		dst := make([]float32, 2)
		require.True(t, embedRowKernel([]byte{127, 0x81}, 0, 2, backend.QUANT_FP_8, dst, 1))
		assert.InDelta(t, 1.0, float64(dst[0]), 1e-6)
		assert.InDelta(t, -1.0, float64(dst[1]), 1e-6)
	})
	t.Run("block quantized rows use the row decoder", func(t *testing.T) {
		buf, ref := packQ8_0GGUF(randFloats(rand.New(rand.NewSource(151)), 128, 1))
		dst := make([]float32, 64)
		require.True(t, embedRowKernel(buf, 1, 64, backend.QUANT_Q_8_0, dst, 1))
		assertClose(t, "q8_0 row 1", dst, ref[64:128], 1e-6, 1e-6)
	})
	t.Run("dimension not a multiple of the block is padded then truncated", func(t *testing.T) {
		buf, ref := packQ8_0GGUF(randFloats(rand.New(rand.NewSource(152)), 128, 1))
		dst := make([]float32, 40)
		require.True(t, embedRowKernel(buf, 1, 40, backend.QUANT_Q_8_0, dst, 2))
		want := make([]float32, 40)
		for i := range want {
			want[i] = ref[64+i] * 2
		}
		assertClose(t, "padded", dst, want, 1e-6, 1e-6)
	})
	t.Run("bf16 and fp16 rows", func(t *testing.T) {
		bits := math.Float32bits(1.5) >> 16
		dst := make([]float32, 1)
		require.True(t, embedRowKernel([]byte{byte(bits), byte(bits >> 8)}, 0, 1, backend.QUANT_BF_16, dst, 1))
		assert.Equal(t, float32(1.5), dst[0])
		require.True(t, embedRowKernel([]byte{0x00, 0x3c}, 0, 1, backend.QUANT_FP_16, dst, 1))
		assert.Equal(t, float32(1), dst[0])
	})
	t.Run("destination longer than dim is not touched past dim", func(t *testing.T) {
		dst := []float32{0, 0, 0, 77}
		require.True(t, embedRowKernel(table, 0, 3, backend.QUANT_FP_32, dst, 1))
		assert.Equal(t, float32(77), dst[3])
	})

}

func TestVmQuantToBackend(t *testing.T) {
	cases := []struct {
		code uint32
		want backend.QuantType
	}{
		{0, backend.QUANT_FP_32}, {1, backend.QUANT_FP_16}, {2, backend.QUANT_Q_4_K}, {12, backend.QUANT_Q_4_K},
		{3, backend.QUANT_Q_8_0}, {8, backend.QUANT_Q_8_0}, {4, backend.QUANT_Q_6_K}, {14, backend.QUANT_Q_6_K},
		{5, backend.QUANT_BF_16}, {30, backend.QUANT_BF_16}, {6, backend.QUANT_Q_5_K}, {13, backend.QUANT_Q_5_K},
		{7, backend.QUANT_Q_4_0}, {99, backend.QUANT_FP_32},
	}
	for _, c := range cases {
		t.Run(fmt.Sprint(c.code), func(t *testing.T) {
			assert.Equal(t, c.want, vmQuantToBackend(c.code))
		})
	}
	t.Run("only the low byte is the format", func(t *testing.T) {
		assert.Equal(t, backend.QUANT_FP_16, vmQuantToBackend(0x100|1))
		assert.Equal(t, backend.QUANT_Q_4_0, vmQuantToBackend(0xABCD0007))
	})

}

func TestEagerQuantToBackend(t *testing.T) {
	cases := []struct {
		code int
		want backend.QuantType
	}{
		{0, backend.QUANT_Q_4_0}, {1, backend.QUANT_Q_8_0}, {2, backend.QUANT_FP_8}, {3, backend.QUANT_FP_32},
		{4, backend.QUANT_FP_16}, {12, backend.QUANT_Q_4_K}, {13, backend.QUANT_Q_5_K}, {14, backend.QUANT_Q_6_K},
		{30, backend.QUANT_BF_16}, {int(backend.QUANT_Q_4_1), backend.QUANT_Q_4_1}, {int(backend.QUANT_PQ_2_0), backend.QUANT_PQ_2_0}, {99, backend.QUANT_FP_32}, {-1, backend.QUANT_FP_32},
	}
	for _, c := range cases {
		t.Run(fmt.Sprint(c.code), func(t *testing.T) {
			assert.Equal(t, c.want, eagerQuantToBackend(c.code))
		})
	}

}

func TestEmbedBlock(t *testing.T) {
	cases := []struct {
		qt          backend.QuantType
		elems, size int
	}{
		{backend.QUANT_Q_4_0, 32, 18}, {backend.QUANT_Q_4_1, 32, 20}, {backend.QUANT_Q_8_0, 32, 34}, {backend.QUANT_Q_4_K, 256, 144},
		{backend.QUANT_Q_5_K, 256, 176}, {backend.QUANT_Q_6_K, 256, 210}, {backend.QUANT_PQ_2_0, 128, 34},
		{backend.QUANT_FP_32, 0, 0}, {backend.QUANT_FP_16, 0, 0}, {backend.QUANT_BF_16, 0, 0}, {backend.QUANT_FP_8, 0, 0},
	}
	for _, c := range cases {
		t.Run(fmt.Sprint(c.qt), func(t *testing.T) {
			e, b := embedBlock(c.qt)
			assert.Equal(t, c.elems, e)
			assert.Equal(t, c.size, b)
		})
	}

}

func TestEmbedRowKernelBytes(t *testing.T) {
	t.Run("block formats round up to whole blocks", func(t *testing.T) {
		assert.Equal(t, 36, embedRowKernelBytes(backend.QUANT_Q_4_0, 64))
		assert.Equal(t, 36, embedRowKernelBytes(backend.QUANT_Q_4_0, 33))
		assert.Equal(t, 40, embedRowKernelBytes(backend.QUANT_Q_4_1, 33))
		assert.Equal(t, 34, embedRowKernelBytes(backend.QUANT_Q_8_0, 1))
		assert.Equal(t, 144, embedRowKernelBytes(backend.QUANT_Q_4_K, 256))
		assert.Equal(t, 2*210, embedRowKernelBytes(backend.QUANT_Q_6_K, 257))
	})
	t.Run("element formats scale with the dimension", func(t *testing.T) {
		assert.Equal(t, 20, embedRowKernelBytes(backend.QUANT_BF_16, 10))
		assert.Equal(t, 20, embedRowKernelBytes(backend.QUANT_FP_16, 10))
		assert.Equal(t, 10, embedRowKernelBytes(backend.QUANT_FP_8, 10))
		assert.Equal(t, 40, embedRowKernelBytes(backend.QUANT_FP_32, 10))
	})
	t.Run("zero dimension is empty", func(t *testing.T) {
		assert.Equal(t, 0, embedRowKernelBytes(backend.QUANT_Q_8_0, 0))
		assert.Equal(t, 0, embedRowKernelBytes(backend.QUANT_FP_32, 0))
	})

}

func TestKRawBytes(t *testing.T) {
	t.Run("returns the buffer bytes", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes([]byte{1, 2, 3}))
		assert.Equal(t, []byte{1, 2, 3}, kRawBytes(a, 0))
		assert.NoError(t, a.err)
	})
	t.Run("nil and empty buffers yield nil", func(t *testing.T) {
		a := newArgs(nil, cpu.WrapBytes(nil))
		assert.Nil(t, kRawBytes(a, 0))
		assert.Nil(t, kRawBytes(a, 1))
		assert.NoError(t, a.err)
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, kRawBytes(a, 0))
		assert.Error(t, a.err)
	})
	t.Run("scalar where a buffer is expected records an error", func(t *testing.T) {
		a := newArgs(float32(1))
		assert.Nil(t, kRawBytes(a, 0))
		assert.Error(t, a.err)
	})

}

func TestKRawF32(t *testing.T) {
	t.Run("views the buffer as floats", func(t *testing.T) {
		a := newArgs(devF([]float32{1.5, 2.5}))
		assert.Equal(t, []float32{1.5, 2.5}, kRawF32(a, 0))
	})
	t.Run("buffers under four bytes yield nil", func(t *testing.T) {
		assert.Nil(t, kRawF32(newArgs(cpu.WrapBytes([]byte{1, 2})), 0))
	})
	t.Run("nil argument yields nil", func(t *testing.T) {
		assert.Nil(t, kRawF32(newArgs(nil), 0))
	})

}

func TestKRawI32(t *testing.T) {
	t.Run("views the buffer as int32", func(t *testing.T) {
		a := newArgs(devI([]int32{-4, 9}))
		assert.Equal(t, []int32{-4, 9}, kRawI32(a, 0))
	})
	t.Run("shares memory with the buffer", func(t *testing.T) {
		src := []int32{1, 2}
		a := newArgs(devI(src))
		kRawI32(a, 0)[0] = 7
		assert.Equal(t, int32(7), src[0])
	})
	t.Run("missing buffer yields nil", func(t *testing.T) {
		assert.Nil(t, kRawI32(newArgs(nil), 0))
	})

}
