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

func TestGemmQuantCode(t *testing.T) {
	t.Run("gemv and gemm kernels for all formats via a compiled program", func(t *testing.T) {
		const inDim, outDim = 512, 70
		type wfmt struct {
			name string
			qt   program.VMQuantType
			bqt  backend.QuantType
			make func(r *rand.Rand) ([]byte, []float32)
			tol  float64
		}
		rowsOf := func(pack func([]float32) ([]byte, []float32)) func(r *rand.Rand) ([]byte, []float32) {
			return func(r *rand.Rand) ([]byte, []float32) {
				return packRows(pack, randFloats(r, outDim*inDim, 1), outDim, inDim)
			}
		}
		randKQuant := func(bytesPer256 int, fix func(b []byte), qt backend.QuantType) func(r *rand.Rand) ([]byte, []float32) {
			return func(r *rand.Rand) ([]byte, []float32) {
				buf := make([]byte, outDim*inDim/256*bytesPer256)
				r.Read(buf)
				for o := 0; o < len(buf); o += bytesPer256 {
					fix(buf[o : o+bytesPer256])
				}
				rb, _ := quantRowBytes(qt, inDim)
				ref := make([]float32, outDim*inDim)
				for j := 0; j < outDim; j++ {
					dequantRow(qt, buf[j*rb:(j+1)*rb], ref[j*inDim:(j+1)*inDim], inDim)
				}
				return buf, ref
			}
		}
		half := func(v float32) (byte, byte) { h := floatToHalfBits(v); return byte(h), byte(h >> 8) }
		fmts := []wfmt{
			{"q4_0", program.QUANT_Q_4_0, backend.QUANT_Q_4_0, rowsOf(packQ4_0GGUF), 0.03},
			{"q8_0", program.QUANT_Q_8_0, backend.QUANT_Q_8_0, rowsOf(packQ8_0GGUF), 0.03},
			{"q4_k", program.QUANT_Q_4_K, backend.QUANT_Q_4_K, randKQuant(144, func(b []byte) {
				b[0], b[1] = half(0.02)
				b[2], b[3] = half(0.01)
			}, backend.QUANT_Q_4_K), 0.05},
			{"q5_k", program.QUANT_Q_5_K, backend.QUANT_Q_5_K, randKQuant(176, func(b []byte) {
				b[0], b[1] = half(0.02)
				b[2], b[3] = half(0.01)
			}, backend.QUANT_Q_5_K), 0.05},
			{"q6_k", program.QUANT_Q_6_K, backend.QUANT_Q_6_K, randKQuant(210, func(b []byte) {
				b[208], b[209] = half(0.015)
			}, backend.QUANT_Q_6_K), 0.05},
			{"bf16", program.QUANT_BF_16, backend.QUANT_BF_16, func(r *rand.Rand) ([]byte, []float32) {
				src := randFloats(r, outDim*inDim, 1)
				buf := make([]byte, len(src)*2)
				ref := make([]float32, len(src))
				for i, v := range src {
					bits := math.Float32bits(v) >> 16
					buf[2*i], buf[2*i+1] = byte(bits), byte(bits>>8)
					ref[i] = math.Float32frombits(bits << 16)
				}
				return buf, ref
			}, 1e-4},
			{"fp16", program.QUANT_FP_16, backend.QUANT_FP_16, func(r *rand.Rand) ([]byte, []float32) {
				src := randFloats(r, outDim*inDim, 1)
				buf := make([]byte, len(src)*2)
				ref := make([]float32, len(src))
				for i, v := range src {
					bits := floatToHalfBits(v)
					buf[2*i], buf[2*i+1] = byte(bits), byte(bits>>8)
					ref[i] = float32(halfBitsToFloat64(bits))
				}
				return buf, ref
			}, 1e-4},
			{"fp32", program.QUANT_FP_32, backend.QUANT_FP_32, func(r *rand.Rand) ([]byte, []float32) {
				src := randFloats(r, outDim*inDim, 1)
				return append([]byte(nil), float32Bytes(src)...), src
			}, 1e-4},
		}
		r := rand.New(rand.NewSource(5))
		for _, f := range fmts {
			wbytes, ref := f.make(r)
			for _, batch := range []int{1, 4, 40} {
				e := newKEnv(t, batch*(inDim+outDim)+64, len(wbytes)+64, 0)
				copy(e.W, wbytes)
				a := randFloats(r, batch*inDim, 1)
				copy(e.Act, a)
				outOff := uint64(batch * inDim)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.QuantizedGEMM(0, 0, outOff, batch, inDim, outDim, f.qt)
				})
				want := denseRef(a, ref, batch, outDim, inDim, false)
				var scale float64
				for _, v := range want {
					scale = math.Max(scale, math.Abs(v))
				}
				for i, w := range want {
					got := float64(e.Act[int(outOff)+i])
					require.LessOrEqualf(t, math.Abs(got-w), f.tol*scale+1e-4, "%s batch=%d idx=%d got %v want %v", f.name, batch, i, got, w)
				}
			}
		}
	})
	t.Run("fp16 gemv and gemm at non-tile shapes via a compiled program", func(t *testing.T) {
		r := rand.New(rand.NewSource(11))
		shapes := []struct{ inDim, outDim int }{{37, 19}, {1, 5}, {300, 7}, {64, 130}, {511, 65}}
		for _, sh := range shapes {
			src := randFloats(r, sh.outDim*sh.inDim, 1)
			wbytes := make([]byte, len(src)*2)
			ref := make([]float32, len(src))
			for i, v := range src {
				bits := floatToHalfBits(v)
				wbytes[2*i], wbytes[2*i+1] = byte(bits), byte(bits>>8)
				ref[i] = float32(halfBitsToFloat64(bits))
			}
			for _, batch := range []int{1, 4, 8, 17, 33} {
				e := newKEnv(t, batch*(sh.inDim+sh.outDim)+64, len(wbytes)+64, 0)
				copy(e.W, wbytes)
				a := randFloats(r, batch*sh.inDim, 1)
				copy(e.Act, a)
				outOff := uint64(batch * sh.inDim)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.QuantizedGEMM(0, 0, outOff, batch, sh.inDim, sh.outDim, program.QUANT_FP_16)
				})
				want := denseRef(a, ref, batch, sh.outDim, sh.inDim, false)
				for i, w := range want {
					got := float64(e.Act[int(outOff)+i])
					require.InDeltaf(t, w, got, 1e-4*math.Max(1, math.Abs(w)), "in=%d out=%d batch=%d idx=%d", sh.inDim, sh.outDim, batch, i)
				}
			}
		}
	})
	t.Run("q4_k gemv with fused residual add via a compiled program", func(t *testing.T) {
		const inDim, outDim = 512, 33
		r := rand.New(rand.NewSource(8))
		wbytes := make([]byte, outDim*inDim/256*144)
		r.Read(wbytes)
		for o := 0; o < len(wbytes); o += 144 {
			h := floatToHalfBits(0.02)
			wbytes[o], wbytes[o+1], wbytes[o+2], wbytes[o+3] = byte(h), byte(h>>8), byte(h), byte(h>>8)
		}
		rb, _ := quantRowBytes(backend.QUANT_Q_4_K, inDim)
		ref := make([]float32, outDim*inDim)
		for j := 0; j < outDim; j++ {
			dequantRow(backend.QUANT_Q_4_K, wbytes[j*rb:(j+1)*rb], ref[j*inDim:(j+1)*inDim], inDim)
		}
		e := newKEnv(t, inDim+2*outDim+64, len(wbytes)+64, 0)
		copy(e.W, wbytes)
		a, res := randFloats(r, inDim, 1), randFloats(r, outDim, 1)
		copy(e.Act, a)
		resOff := uint64(inDim + outDim)
		copy(e.Act[resOff:], res)
		e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.Q4KGEMVWithResidualAdd(0, 0, uint64(inDim), resOff, inDim, outDim)
		})
		want := denseRef(a, ref, 1, outDim, inDim, false)
		var scale float64
		for _, v := range want {
			scale = math.Max(scale, math.Abs(v))
		}
		for i := range want {
			require.InDelta(t, want[i]+float64(res[i]), float64(e.Act[inDim+i]), 0.05*scale+1e-3)
		}
	})
	cases := []struct {
		code uint32
		want backend.QuantType
	}{
		{0, backend.QUANT_FP_32},
		{2, backend.QUANT_Q_4_K},
		{3, backend.QUANT_Q_8_0},
		{1, backend.QUANT_FP_16},
		{5, backend.QUANT_BF_16},
		{7, backend.QUANT_Q_4_0},
		{8, backend.QUANT_PQ_2_0},
		{9, backend.QUANT_Q_4_1},
		{13, backend.QUANT_Q_5_K},
		{14, backend.QUANT_Q_6_K},
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("code %d", c.code), func(t *testing.T) {
			got, err := gemmQuantCode(c.code)
			require.NoError(t, err)
			assert.Equal(t, c.want, got)
		})
	}
	t.Run("unsupported codes error", func(t *testing.T) {
		for _, code := range []uint32{4, 6, 10, 15, 1000} {
			_, err := gemmQuantCode(code)
			assert.ErrorContains(t, err, fmt.Sprintf("unsupported quantType code %d", code))
		}
	})
	t.Run("gemm kernel rejects an unsupported format code", func(t *testing.T) {
		e := newKEnv(t, 256, 256, 0)
		err := callKernel(t, backend.KERNEL_GEMM_MMA, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			cpu.WrapBytes(float32Bytes(e.Act[:32])), cpu.WrapBytes(e.W[:128]), cpu.WrapBytes(float32Bytes(e.Act[32:64])),
			int32(1), int32(32), int32(1), uint32(99))
		assert.ErrorContains(t, err, "unsupported quantType code 99")
	})
	t.Run("gemv kernel reports missing arguments", func(t *testing.T) {
		err := callKernel(t, backend.KERNEL_GEMV_Q8_0, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, cpu.WrapBytes(make([]byte, 128)))
		assert.Error(t, err)
	})

}
