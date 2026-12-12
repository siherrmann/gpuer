package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestQuantMatMul(t *testing.T) {
	t.Run("q4_0 and q8_0 match the dense reference for all shapes", func(t *testing.T) {
		r := rand.New(rand.NewSource(7))
		for _, tc := range []struct {
			name string
			qt   backend.QuantType
			pack func([]float32) ([]byte, []float32)
		}{
			{"q4_0", backend.QUANT_Q_4_0, packQ4_0GGUF},
			{"q8_0", backend.QUANT_Q_8_0, packQ8_0GGUF},
		} {
			for _, shape := range [][3]int{{1, 1, 32}, {1, 7, 64}, {1, 129, 256}, {3, 33, 96}, {17, 70, 128}, {64, 200, 512}} {
				m, n, k := shape[0], shape[1], shape[2]
				for _, transA := range []bool{false, true} {
					a := randFloats(r, m*k, 2)
					w := randFloats(r, n*k, 1)
					buf, deq := packRows(tc.pack, w, n, k)
					want := denseRef(a, deq, m, n, k, transA)
					c := make([]float32, m*n)
					require.NoError(t, quantMatMul(a, buf, c, m, n, k, transA, tc.qt))
					const tolRel = 1e-4
					var scale float64
					for _, v := range want {
						scale = math.Max(scale, math.Abs(v))
					}
					for idx := range want {
						require.LessOrEqualf(t, math.Abs(float64(c[idx])-want[idx]), tolRel*scale+1e-4, "%s m=%d n=%d k=%d transA=%v idx=%d got %v want %v", tc.name, m, n, k, transA, idx, c[idx], want[idx])
					}
				}
			}
		}
	})
	t.Run("q4_k and q6_k match the dequantized reference", func(t *testing.T) {
		r := rand.New(rand.NewSource(11))
		for _, tc := range []struct {
			name     string
			qt       backend.QuantType
			rowBytes int
			fixHalf  func(b []byte)
		}{
			{"q4_k", backend.QUANT_Q_4_K, 144, func(b []byte) {
				h := floatToHalfBits(0.02)
				b[0], b[1] = byte(h), byte(h>>8)
				h = floatToHalfBits(0.01)
				b[2], b[3] = byte(h), byte(h>>8)
			}},
			{"q6_k", backend.QUANT_Q_6_K, 210, func(b []byte) {
				h := floatToHalfBits(0.015)
				b[208], b[209] = byte(h), byte(h>>8)
			}},
		} {
			m, n, k := 3, 9, 512
			rowBytes := k / 256 * tc.rowBytes
			w := make([]byte, n*rowBytes)
			r.Read(w)
			for s := 0; s < n*k/256; s++ {
				tc.fixHalf(w[s*tc.rowBytes : (s+1)*tc.rowBytes])
			}
			a := randFloats(r, m*k, 1)
			flat := dequantizeBytesToFloats(w, n*k, tc.qt)
			want := denseRef(a, flat, m, n, k, false)
			var scale float64
			for _, v := range want {
				scale = math.Max(scale, math.Abs(v))
			}
			c := make([]float32, m*n)
			require.NoError(t, quantMatMul(a, w, c, m, n, k, false, tc.qt))
			const tol = 1e-4
			for i := range want {
				require.Falsef(t, math.Abs(float64(c[i])-want[i]) > tol*scale+1e-3, "%s idx %d got %v want %v", tc.name, i, c[i], want[i])
			}
		}
	})
	t.Run("unaligned k keeps flat semantics", func(t *testing.T) {
		r := rand.New(rand.NewSource(13))
		m, n, k := 2, 5, 40
		buf, _ := packQ8_0GGUF(randFloats(r, n*k/32*32+32, 1))
		a := randFloats(r, m*k, 1)
		flat := dequantizeBytesToFloats(buf, n*k, backend.QUANT_Q_8_0)
		want := denseRef(a, flat, m, n, k, false)
		c := make([]float32, m*n)
		require.NoError(t, quantMatMul(a, buf, c, m, n, k, false, backend.QUANT_Q_8_0))
		for i := range want {
			require.Truef(t, relClose(c[i], float32(want[i]), 1e-4, 1e-3), "idx %d got %v want %v", i, c[i], want[i])
		}
	})
	t.Run("rejects short buffers", func(t *testing.T) {
		a := make([]float32, 64)
		c := make([]float32, 4)
		require.Error(t, quantMatMul(a, make([]byte, 10), c, 1, 4, 64, false, backend.QUANT_Q_8_0), "expected error for short weight buffer")
		require.Error(t, quantMatMul(a[:10], make([]byte, 4*2*34), c, 1, 4, 64, false, backend.QUANT_Q_8_0), "expected error for short activation buffer")
	})
	t.Run("fp32 weights go through the float gemm", func(t *testing.T) {
		r := rand.New(rand.NewSource(131))
		const m, n, k = 3, 5, 16
		a := randFloats(r, m*k, 1)
		w := randFloats(r, n*k, 1)
		c := make([]float32, m*n)
		require.NoError(t, quantMatMul(a, append([]byte(nil), float32Bytes(w)...), c, m, n, k, false, backend.QUANT_FP_32))
		want := denseRef(a, w, m, n, k, false)
		for i := range want {
			assert.InDelta(t, want[i], float64(c[i]), 1e-4, "index %d", i)
		}
	})
	t.Run("bf16 and fp16 weights are decoded per row", func(t *testing.T) {
		r := rand.New(rand.NewSource(132))
		const m, n, k = 2, 3, 32
		src := randFloats(r, n*k, 1)
		bf := make([]byte, n*k*2)
		f16 := make([]byte, n*k*2)
		bfRef := make([]float32, n*k)
		f16Ref := make([]float32, n*k)
		for i, v := range src {
			bits := math.Float32bits(v) >> 16
			bf[2*i], bf[2*i+1] = byte(bits), byte(bits>>8)
			bfRef[i] = math.Float32frombits(bits << 16)
			h := floatToHalfBits(v)
			f16[2*i], f16[2*i+1] = byte(h), byte(h>>8)
			f16Ref[i] = fp16ToFloat32(h)
		}
		a := randFloats(r, m*k, 1)
		for _, c := range []struct {
			name string
			qt   backend.QuantType
			buf  []byte
			ref  []float32
		}{{"bf16", backend.QUANT_BF_16, bf, bfRef}, {"fp16", backend.QUANT_FP_16, f16, f16Ref}} {
			out := make([]float32, m*n)
			require.NoError(t, quantMatMul(a, c.buf, out, m, n, k, false, c.qt), c.name)
			want := denseRef(a, c.ref, m, n, k, false)
			for i := range want {
				assert.InDelta(t, want[i], float64(out[i]), 1e-4, "%s index %d", c.name, i)
			}
		}
	})
	t.Run("empty dimensions are a no-op", func(t *testing.T) {
		c := []float32{7}
		assert.NoError(t, quantMatMul(nil, nil, c, 0, 1, 32, false, backend.QUANT_Q_8_0))
		assert.NoError(t, quantMatMul(nil, nil, c, 1, 0, 32, false, backend.QUANT_Q_8_0))
		assert.NoError(t, quantMatMul(nil, nil, c, 1, 1, 0, false, backend.QUANT_Q_8_0))
		assert.Equal(t, []float32{7}, c)
	})
	t.Run("short output buffer errors", func(t *testing.T) {
		buf, _ := packQ8_0GGUF(make([]float32, 64))
		err := quantMatMul(make([]float32, 32), buf, make([]float32, 1), 1, 2, 32, false, backend.QUANT_Q_8_0)
		assert.ErrorContains(t, err, "output has")
	})
	t.Run("many activation rows use the paired weight row path", func(t *testing.T) {
		r := rand.New(rand.NewSource(133))
		const m, n, k = 9, 5, 64
		a := randFloats(r, m*k, 1)
		buf, deq := packRows(packQ8_0GGUF, randFloats(r, n*k, 1), n, k)
		c := make([]float32, m*n)
		require.NoError(t, quantMatMul(a, buf, c, m, n, k, false, backend.QUANT_Q_8_0))
		want := denseRef(a, deq, m, n, k, false)
		for i := range want {
			assert.InDelta(t, want[i], float64(c[i]), 1e-3, "index %d", i)
		}
	})
	t.Run("a row alone is bit-identical to the same row in a batch", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		const n, k = 70, 512
		for _, qt := range []backend.QuantType{backend.QUANT_Q_4_0, backend.QUANT_Q_8_0, backend.QUANT_Q_4_K, backend.QUANT_Q_5_K,
			backend.QUANT_Q_6_K, backend.QUANT_PQ_2_0, backend.QUANT_BF_16, backend.QUANT_FP_32} {
			rowBytes, _ := quantRowBytes(qt, k)
			w := make([]byte, n*rowBytes)
			switch qt {
			case backend.QUANT_FP_32:
				copy(w, unsafeBytes(randFloats(r, n*k, 1)))
			case backend.QUANT_BF_16:
				for i, v := range randFloats(r, n*k, 1) {
					bits := math.Float32bits(v) >> 16
					w[2*i], w[2*i+1] = byte(bits), byte(bits>>8)
				}
			default:
				r.Read(w)
				fillWellFormedForBench(qt, w, rowBytes)
			}
			for _, m := range []int{2, 3, 5, 8, 16} {
				a := randFloats(r, m*k, 2)
				c := make([]float32, m*n)
				require.NoError(t, quantMatMul(a, w, c, m, n, k, false, qt))
				for i := 0; i < m; i++ {
					alone := make([]float32, n)
					require.NoError(t, quantMatMul(a[i*k:(i+1)*k], w, alone, 1, n, k, false, qt))
					require.Equalf(t, alone, c[i*n:(i+1)*n], "quant %d m=%d row %d", qt, m, i)
				}
			}
		}
	})
	t.Run("q5_k rows match the dequantized reference", func(t *testing.T) {
		r := rand.New(rand.NewSource(134))
		const m, n, k = 2, 3, 256
		w := make([]byte, n*Q_5_K_BLOCK_BYTES)
		r.Read(w)
		for s := 0; s < n; s++ {
			h := floatToHalfBits(0.02)
			w[s*Q_5_K_BLOCK_BYTES], w[s*Q_5_K_BLOCK_BYTES+1] = byte(h), byte(h>>8)
			w[s*Q_5_K_BLOCK_BYTES+2], w[s*Q_5_K_BLOCK_BYTES+3] = byte(h), byte(h>>8)
		}
		a := randFloats(r, m*k, 1)
		c := make([]float32, m*n)
		require.NoError(t, quantMatMul(a, w, c, m, n, k, false, backend.QUANT_Q_5_K))
		want := denseRef(a, q5KRef(w, n*k), m, n, k, false)
		var scale float64
		for _, v := range want {
			scale = math.Max(scale, math.Abs(v))
		}
		for i := range want {
			assert.InDelta(t, want[i], float64(c[i]), 1e-4*scale+1e-3, "index %d", i)
		}
	})

}

func TestDequantizeQ5_K(t *testing.T) {
	t.Run("matches the format definition", func(t *testing.T) {
		r := rand.New(rand.NewSource(3))
		const k = 512
		row := make([]byte, k/256*176)
		r.Read(row)
		for sb := 0; sb < k/256; sb++ {
			h := floatToHalfBits(0.02)
			row[sb*176], row[sb*176+1] = byte(h), byte(h>>8)
			row[sb*176+2], row[sb*176+3] = byte(h), byte(h>>8)
		}
		got := make([]float32, k)
		dequantizeQ5_K(row, got, k)
		assertClose(t, "q5_k", got, q5KRef(row, k), 1e-6, 1e-6)
	})
	t.Run("known sub-block scales and high bits", func(t *testing.T) {
		blk := make([]byte, Q_5_K_BLOCK_BYTES)
		blk[1] = 0x3c // d = 1
		blk[4], blk[5] = 1, 2
		for i := 48; i < 48+32; i++ {
			blk[i] = 0x32 // low nibble 2, high nibble 3
		}
		out := make([]float32, 256)
		dequantizeQ5_K(blk, out, 256)
		for l := 0; l < 32; l++ {
			assert.Equal(t, float32(2), out[l], "low nibble of sub-block 0")
			assert.Equal(t, float32(6), out[32+l], "high nibble of sub-block 1")
		}
		assert.Equal(t, float32(0), out[64])
	})
	t.Run("high bit adds sixteen", func(t *testing.T) {
		blk := make([]byte, Q_5_K_BLOCK_BYTES)
		blk[1] = 0x3c
		blk[4] = 1
		blk[16] = 0x01 // first high bit of element 0
		out := make([]float32, 256)
		dequantizeQ5_K(blk, out, 256)
		assert.Equal(t, float32(16), out[0])
		assert.Equal(t, float32(0), out[1])
	})
	t.Run("numElements limits the writes", func(t *testing.T) {
		blk := make([]byte, Q_5_K_BLOCK_BYTES)
		blk[1] = 0x3c
		blk[4] = 1
		for i := 48; i < 48+32; i++ {
			blk[i] = 0x0F
		}
		out := make([]float32, 256)
		dequantizeQ5_K(blk, out, 5)
		assert.Equal(t, float32(15), out[4])
		assert.Equal(t, float32(0), out[5])
	})
	t.Run("truncated super block is skipped", func(t *testing.T) {
		out := make([]float32, 256)
		dequantizeQ5_K(make([]byte, 100), out, 256)
		assert.Equal(t, make([]float32, 256), out)
	})

}

func TestQuantRowBytes(t *testing.T) {
	cases := []struct {
		name    string
		qt      backend.QuantType
		k       int
		bytes   int
		aligned bool
	}{
		{"q4_0", backend.QUANT_Q_4_0, 64, 36, true},
		{"q4_0 unaligned", backend.QUANT_Q_4_0, 33, 18, false},
		{"q8_0", backend.QUANT_Q_8_0, 64, 68, true},
		{"q8_0 unaligned", backend.QUANT_Q_8_0, 40, 34, false},
		{"q4_k", backend.QUANT_Q_4_K, 512, 288, true},
		{"q4_k unaligned", backend.QUANT_Q_4_K, 300, 144, false},
		{"q6_k", backend.QUANT_Q_6_K, 256, 210, true},
		{"q5_k", backend.QUANT_Q_5_K, 256, 176, true},
		{"pq2_0", backend.QUANT_PQ_2_0, 256, 68, true},
		{"pq2_0 unaligned", backend.QUANT_PQ_2_0, 100, 0, false},
		{"bf16", backend.QUANT_BF_16, 10, 20, true},
		{"fp16", backend.QUANT_FP_16, 10, 20, true},
		{"fp32", backend.QUANT_FP_32, 10, 40, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			b, aligned := quantRowBytes(c.qt, c.k)
			assert.Equal(t, c.bytes, b)
			assert.Equal(t, c.aligned, aligned)
		})
	}

}

func TestDequantRow(t *testing.T) {
	r := rand.New(rand.NewSource(136))
	t.Run("q4_0 matches the GGUF reference", func(t *testing.T) {
		buf, ref := packQ4_0GGUF(randFloats(r, 64, 1))
		out := make([]float32, 64)
		dequantRow(backend.QUANT_Q_4_0, buf, out, 64)
		assertClose(t, "q4_0", out, ref, 1e-6, 1e-6)
	})
	t.Run("q8_0 matches the GGUF reference", func(t *testing.T) {
		buf, ref := packQ8_0GGUF(randFloats(r, 64, 1))
		out := make([]float32, 64)
		dequantRow(backend.QUANT_Q_8_0, buf, out, 64)
		assertClose(t, "q8_0", out, ref, 1e-6, 1e-6)
	})
	t.Run("q6_k matches the packed reference", func(t *testing.T) {
		buf, ref := packQ6_KGGUF(randFloats(r, 256, 1), r)
		out := make([]float32, 256)
		dequantRow(backend.QUANT_Q_6_K, buf, out, 256)
		assertClose(t, "q6_k", out, ref, 1e-5, 1e-6)
	})
	t.Run("k quants delegate to their decoders", func(t *testing.T) {
		q4 := make([]byte, 144)
		q4[1] = 0x3c
		q4[4] = 2
		for i := 16; i < 144; i++ {
			q4[i] = 0x21
		}
		want4 := make([]float32, 256)
		dequantizeQ4_K(q4, want4, 256)
		got4 := make([]float32, 256)
		dequantRow(backend.QUANT_Q_4_K, q4, got4, 256)
		assert.Equal(t, want4, got4)

		q5 := make([]byte, Q_5_K_BLOCK_BYTES)
		r.Read(q5)
		q5[0], q5[1] = 0x00, 0x3c
		want5 := make([]float32, 256)
		dequantizeQ5_K(q5, want5, 256)
		got5 := make([]float32, 256)
		dequantRow(backend.QUANT_Q_5_K, q5, got5, 256)
		assert.Equal(t, want5, got5)
	})
	t.Run("pq2_0 delegates to the PQ decoder", func(t *testing.T) {
		blk := make([]byte, PQ_2_0_BLOCK_BYTES)
		blk[1] = 0x3c
		r.Read(blk[2:])
		want := make([]float32, 128)
		dequantPQ2_0(blk, want, 128)
		got := make([]float32, 128)
		dequantRow(backend.QUANT_PQ_2_0, blk, got, 128)
		assert.Equal(t, want, got)
	})
	t.Run("bf16 and fp16", func(t *testing.T) {
		bits := math.Float32bits(1.5) >> 16
		out := make([]float32, 1)
		dequantRow(backend.QUANT_BF_16, []byte{byte(bits), byte(bits >> 8)}, out, 1)
		assert.Equal(t, float32(1.5), out[0])
		dequantRow(backend.QUANT_FP_16, []byte{0x00, 0x3c}, out, 1)
		assert.Equal(t, float32(1), out[0])
	})
	t.Run("fp32 default ignores a truncated tail", func(t *testing.T) {
		out := make([]float32, 3)
		dequantRow(backend.QUANT_FP_32, float32Bytes([]float32{1, 2, 3})[:10], out, 3)
		assert.Equal(t, []float32{1, 2, 0}, out)
	})

}

func TestGetF32(t *testing.T) {
	t.Run("returns a slice of the requested length", func(t *testing.T) {
		p := getF32(100)
		defer f32Pool.Put(p)
		assert.Len(t, *p, 100)
	})
	t.Run("grows beyond the pooled capacity", func(t *testing.T) {
		p := getF32(100000)
		defer f32Pool.Put(p)
		assert.Len(t, *p, 100000)
		assert.GreaterOrEqual(t, cap(*p), 100000)
	})
	t.Run("zero length", func(t *testing.T) {
		p := getF32(0)
		defer f32Pool.Put(p)
		assert.Empty(t, *p)
	})
	t.Run("returned buffers are reused with the right length", func(t *testing.T) {
		p := getF32(64)
		f32Pool.Put(p)
		q := getF32(10)
		defer f32Pool.Put(q)
		assert.Len(t, *q, 10)
	})

}

func TestIsFP32Weights(t *testing.T) {
	for _, qt := range []backend.QuantType{backend.QUANT_Q_4_0, backend.QUANT_Q_8_0, backend.QUANT_Q_4_K, backend.QUANT_Q_5_K, backend.QUANT_Q_6_K, backend.QUANT_PQ_2_0, backend.QUANT_BF_16, backend.QUANT_FP_16} {
		t.Run(fmt.Sprintf("%v is not fp32", qt), func(t *testing.T) {
			assert.False(t, isFP32Weights(qt))
		})
	}
	t.Run("fp32 is", func(t *testing.T) {
		assert.True(t, isFP32Weights(backend.QUANT_FP_32))
	})

}

func TestDequantQ4_1(t *testing.T) {
	block := func(d, m uint16) []byte {
		b := make([]byte, 20)
		b[0], b[1], b[2], b[3] = byte(d), byte(d>>8), byte(m), byte(m>>8)
		for i := 0; i < 16; i++ {
			b[4+i] = byte(i) | byte(15-i)<<4
		}
		return b
	}
	t.Run("low nibbles first then high nibbles", func(t *testing.T) {
		out := make([]float32, 32)
		dequantQ4_1(block(0x3C00, 0xC000), out, 32) // d = 1, m = -2
		for i := 0; i < 16; i++ {
			assert.Equal(t, float32(i)-2, out[i], "low nibble %d", i)
			assert.Equal(t, float32(15-i)-2, out[i+16], "high nibble %d", i)
		}
	})
	t.Run("blocks use their own scale and offset", func(t *testing.T) {
		in := append(block(0x3C00, 0), block(0x4000, 0x3C00)...) // second block: d = 2, m = 1
		out := make([]float32, 64)
		dequantQ4_1(in, out, 64)
		assert.Equal(t, float32(3), out[3])
		assert.Equal(t, float32(2*3+1), out[32+3])
		assert.Equal(t, float32(2*12+1), out[32+16+3])
	})
	t.Run("uniform block", func(t *testing.T) {
		out := make([]float32, 32)
		dequantQ4_1(q4_1Rows(1, 32, 0x3C00, 0x3C00, 5), out, 32)
		for _, v := range out {
			assert.Equal(t, float32(6), v)
		}
	})
	t.Run("only whole blocks are decoded", func(t *testing.T) {
		out := make([]float32, 40)
		dequantQ4_1(q4_1Rows(2, 32, 0x3C00, 0, 1), out, 40)
		assert.Equal(t, float32(1), out[31])
		assert.Equal(t, float32(0), out[32])
	})
}

func TestQuantSmallMTile(t *testing.T) {
	const n, k = 7, 64
	r := rand.New(rand.NewSource(11))
	w := randFloats(r, n*k, 1)
	wq, wdeq := packRows(packQ8_0GGUF, w, n, k)
	rowBytes, _ := quantRowBytes(backend.QUANT_Q_8_0, k)
	for _, m := range []int{2, 3, 4, 5, 8, 9} {
		t.Run(fmt.Sprintf("m=%d matches the dense reference", m), func(t *testing.T) {
			a := randFloats(r, m*k, 2)
			c := make([]float32, m*n)
			quantSmallMTile(backend.QUANT_Q_8_0, a, wq, c, m, n, k, rowBytes, 0, n)
			want := denseRef(a, wdeq, m, n, k, false)
			for i := range want {
				assert.InDelta(t, want[i], float64(c[i]), 2e-3*(1+math.Abs(want[i])), "element %d", i)
			}
		})
	}
	t.Run("only columns in the range are written", func(t *testing.T) {
		const m = 3
		a := randFloats(r, m*k, 1)
		c := make([]float32, m*n)
		for i := range c {
			c[i] = -777
		}
		quantSmallMTile(backend.QUANT_Q_8_0, a, wq, c, m, n, k, rowBytes, 2, 5)
		want := denseRef(a, wdeq, m, n, k, false)
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				if j >= 2 && j < 5 {
					assert.InDelta(t, want[i*n+j], float64(c[i*n+j]), 2e-3*(1+math.Abs(want[i*n+j])), "row %d col %d", i, j)
				} else {
					assert.Equal(t, float32(-777), c[i*n+j], "row %d col %d", i, j)
				}
			}
		}
	})
	t.Run("a column does not depend on M or on its position in the range", func(t *testing.T) {
		a := randFloats(r, 5*k, 1)
		small, big := make([]float32, 2*n), make([]float32, 5*n)
		quantSmallMTile(backend.QUANT_Q_8_0, a, wq, small, 2, n, k, rowBytes, 0, n)
		quantSmallMTile(backend.QUANT_Q_8_0, a, wq, big, 5, n, k, rowBytes, 0, n)
		assert.Equal(t, small, big[:2*n])
		shifted := make([]float32, 2*n)
		quantSmallMTile(backend.QUANT_Q_8_0, a, wq, shifted, 2, n, k, rowBytes, 3, n)
		assert.Equal(t, small[3:n], shifted[3:n])
	})
}

// BenchmarkQuantSmallM compares M single-row products with one small-M product (speculative verification shape).
// BenchmarkQuantMatMul measures quantMatMul at M = 1 for every weight format,
// over more than a gibibyte of weights so they stream from memory rather than
// from cache.
func BenchmarkQuantMatMul(b *testing.B) {
	for _, tc := range []struct {
		name string
		qt   backend.QuantType
		n, k int
	}{
		{"q4_K_20480x2560", backend.QUANT_Q_4_K, 20480, 2560},
		{"q6_K_20480x2560", backend.QUANT_Q_6_K, 20480, 2560},
		{"q8_0_20480x2560", backend.QUANT_Q_8_0, 20480, 2560},
		{"q4_0_20480x2560", backend.QUANT_Q_4_0, 20480, 2560},
		{"pq2_0_20480x2560", backend.QUANT_PQ_2_0, 20480, 2560},
	} {
		rowBytes, _ := quantRowBytes(tc.qt, tc.k)
		rng := rand.New(rand.NewSource(1))
		w0 := make([]byte, tc.n*rowBytes)
		rng.Read(w0)
		fillWellFormedForBench(tc.qt, w0, rowBytes)
		// Rotate over more than 1 GiB of copies so the weights stream from DRAM, not L3.
		mats := 1
		for int64(mats)*int64(len(w0)) < 1<<30 {
			mats++
		}
		ws := make([][]byte, mats)
		for i := range ws {
			ws[i] = append([]byte(nil), w0...)
		}
		for _, m := range []int{1, 2, 4, 5, 8, 12, 16} {
			a := randFloats(rng, m*tc.k, 1)
			c := make([]float32, m*tc.n)
			b.Run(fmt.Sprintf("%s/M%d/perRow", tc.name, m), func(b *testing.B) {
				b.SetBytes(int64(tc.n * rowBytes))
				for i := 0; i < b.N; i++ {
					for r := 0; r < m; r++ {
						_ = quantMatMul(a[r*tc.k:(r+1)*tc.k], ws[i%mats], c[r*tc.n:(r+1)*tc.n], 1, tc.n, tc.k, false, tc.qt)
					}
				}
			})
			b.Run(fmt.Sprintf("%s/M%d/batched", tc.name, m), func(b *testing.B) {
				b.SetBytes(int64(tc.n * rowBytes))
				for i := 0; i < b.N; i++ {
					_ = quantMatMul(a, ws[i%mats], c, m, tc.n, tc.k, false, tc.qt)
				}
			})
		}
	}
}

// BenchmarkQuantRowBytes measures the GEMV of every weight format at the
// projection shapes of a decode step, through benchQuantGEMV.
func BenchmarkQuantRowBytes(b *testing.B) {
	for _, tc := range []struct {
		name string
		qt   backend.QuantType
		n, k int
	}{
		{"q4_0_17408x5120", backend.QUANT_Q_4_0, 17408, 5120},
		{"q8_0_17408x5120", backend.QUANT_Q_8_0, 17408, 5120},
		{"q4_K_17408x5120", backend.QUANT_Q_4_K, 17408, 5120},
		{"q6_K_17408x5120", backend.QUANT_Q_6_K, 17408, 5120},
	} {
		b.Run(tc.name, func(b *testing.B) { benchQuantGEMV(b, tc.qt, tc.n, tc.k, 1) })
	}
}
