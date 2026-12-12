package math

import (
	binenc "encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDotF32(t *testing.T) {
	t.Run("partial sums that cancel keep the small remainder", func(t *testing.T) {
		// Lanes 0,1 carry +1e4 and lanes 2,3 -1e4 on top of 0.1: interleaved float32 partial sums reach 2.5e6, where
		// one ulp is 0.25, and lose the 0.1s that are the whole result.
		for _, n := range []int{1024, 1024 + 8, 1024 + 3} {
			a, b := make([]float32, n), make([]float32, n)
			var want float64
			for i := range a {
				a[i] = 0.1
				if i < n&^3 {
					a[i] += float32(1e4 * float64(1-2*(i%4/2)))
				}
				b[i] = 1
				want += float64(a[i])
			}
			assert.InDeltaf(t, want, float64(dotF32(a, b)), 1e-4*math.Abs(want), "n=%d dispatch", n)
			assert.InDeltaf(t, want, float64(dotF32Go(a, b)), 1e-4*math.Abs(want), "n=%d Go", n)
		}
	})
	t.Run("matches the float64 reference for dispatch and Go", func(t *testing.T) {
		t.Logf("hasAVX2=%v", hasAVX2)
		r := rand.New(rand.NewSource(1))
		for _, n := range []int{0, 1, 7, 8, 9, 31, 32, 33, 100, 128, 129, 1000, 4096, 5120 + 5} {
			a := randFloats(r, n, 1)
			b := randFloats(r, n, 1)
			var want float64
			for i := range a {
				want += float64(a[i]) * float64(b[i])
			}
			got := dotF32(a, b)
			assert.Truef(t, relClose(got, float32(want), 1e-4, 1e-4), "n=%d dot=%v want %v", n, got, want)
			if n > 0 {
				{
					g := dotF32Go(a, b)
					assert.Truef(t, relClose(g, float32(want), 1e-4, 1e-4), "n=%d dotF32Go=%v want %v", n, g, want)
				}
			}
		}
	})
	t.Run("known values", func(t *testing.T) {
		assert.Equal(t, float32(15), dotF32([]float32{1, 2, 3, 4, 5}, []float32{1, 1, 1, 1, 1}))
		assert.Equal(t, float32(32), dotF32([]float32{1, 2, 3}, []float32{4, 5, 6}))
	})
	t.Run("empty input is zero", func(t *testing.T) {
		assert.Equal(t, float32(0), dotF32(nil, nil))
	})
	t.Run("uses the shorter operand", func(t *testing.T) {
		a := []float32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
		b := []float32{2, 2, 2}
		assert.Equal(t, float32(6), dotF32(a, b))
		assert.Equal(t, float32(6), dotF32(b, a))
	})
	t.Run("orthogonal vectors", func(t *testing.T) {
		a := make([]float32, 16)
		b := make([]float32, 16)
		a[3], b[4] = 1, 1
		assert.Equal(t, float32(0), dotF32(a, b))
	})

}

func TestAxpyF32To64(t *testing.T) {
	t.Run("matches the float64 reference", func(t *testing.T) {
		r := rand.New(rand.NewSource(4))
		for _, n := range []int{0, 1, 3, 4, 5, 64, 257} {
			x := randFloats(r, n, 1)
			y := make([]float64, n)
			for i := range y {
				y[i] = float64(i) * 0.25
			}
			want := append([]float64(nil), y...)
			for i := range want {
				want[i] += float64(float32(0.37)) * float64(x[i])
			}
			axpyF32To64(0.37, x, y)
			for i := range y {
				require.InDeltaf(t, want[i], y[i], 1e-12, "n=%d i=%d", n, i)
			}
		}
	})
	t.Run("a longer y keeps its tail", func(t *testing.T) {
		y := []float64{1, 1, 1, 1, 1, 7}
		axpyF32To64(2, []float32{1, 1, 1, 1, 1}, y)
		assert.Equal(t, []float64{3, 3, 3, 3, 3, 7}, y)
	})
}

func TestAxpyF32(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		r := rand.New(rand.NewSource(2))
		for _, n := range []int{0, 1, 7, 8, 9, 31, 32, 33, 100, 257, 4096} {
			x := randFloats(r, n, 1)
			y := randFloats(r, n, 1)
			want := make([]float32, n)
			for i := range want {
				want[i] = y[i] + 0.37*x[i]
			}
			axpyF32(0.37, x, y)
			for i := range y {
				require.Truef(t, relClose(y[i], want[i], 1e-5, 1e-6), "n=%d i=%d got %v want %v", n, i, y[i], want[i])
			}
		}
	})
	t.Run("known values", func(t *testing.T) {
		y := []float32{1, 2, 3}
		axpyF32(2, []float32{10, 20, 30}, y)
		assert.Equal(t, []float32{21, 42, 63}, y)
	})
	t.Run("zero alpha leaves y", func(t *testing.T) {
		y := []float32{1, 2, 3}
		axpyF32(0, []float32{9, 9, 9}, y)
		assert.Equal(t, []float32{1, 2, 3}, y)
	})
	t.Run("only the shorter length is updated", func(t *testing.T) {
		y := make([]float32, 12)
		axpyF32(1, []float32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}[:9], y[:11])
		assert.Equal(t, float32(1), y[8])
		assert.Equal(t, float32(0), y[9])
		y2 := make([]float32, 3)
		axpyF32(1, []float32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, y2)
		assert.Equal(t, []float32{1, 1, 1}, y2)
	})
	t.Run("empty slices are a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { axpyF32(3, nil, nil) })
	})

}

func TestDequantRowFast(t *testing.T) {
	t.Run("bit identical to the Go decoder", func(t *testing.T) {
		r := rand.New(rand.NewSource(23))
		for _, k := range []int{256, 512, 6144} {
			nsb := k / 256
			kq := func(per int, fix func(b []byte)) []byte {
				buf := make([]byte, nsb*per)
				r.Read(buf)
				for o := 0; o < len(buf); o += per {
					fix(buf[o : o+per])
				}
				return buf
			}
			half := func(v float32) (byte, byte) { h := floatToHalfBits(v); return byte(h), byte(h >> 8) }
			q40, _ := packQ4_0GGUF(randFloats(r, k, 1))
			q80, _ := packQ8_0GGUF(randFloats(r, k, 1))
			for name, c := range map[string]struct {
				qt  backend.QuantType
				row []byte
			}{
				"q4_0": {backend.QUANT_Q_4_0, q40},
				"q8_0": {backend.QUANT_Q_8_0, q80},
				"q4_k": {backend.QUANT_Q_4_K, kq(144, func(b []byte) { b[0], b[1] = half(0.02); b[2], b[3] = half(0.01) })},
				"q5_k": {backend.QUANT_Q_5_K, kq(176, func(b []byte) { b[0], b[1] = half(0.02); b[2], b[3] = half(0.01) })},
				"q6_k": {backend.QUANT_Q_6_K, kq(210, func(b []byte) { b[208], b[209] = half(0.015) })},
				"pq2_0": {backend.QUANT_PQ_2_0, func() []byte {
					buf := make([]byte, k/128*PQ_2_0_BLOCK_BYTES)
					r.Read(buf)
					for o := 0; o < len(buf); o += PQ_2_0_BLOCK_BYTES {
						buf[o], buf[o+1] = half(0.01 + 0.02*r.Float32())
					}
					return buf
				}()},
			} {
				want := make([]float32, k)
				got := make([]float32, k)
				dequantRow(c.qt, c.row, want, k)
				dequantRowFast(c.qt, c.row, got, k)
				for i := range want {
					require.Equalf(t, math.Float32bits(want[i]), math.Float32bits(got[i]), "%s k=%d element %d: fast %v != go %v", name, k, i, got[i], want[i])
				}
			}
		}
	})
	t.Run("k zero is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { dequantRowFast(backend.QUANT_Q_8_0, nil, nil, 0) })
	})
	t.Run("q8_0 matches the portable decode", func(t *testing.T) {
		r := rand.New(rand.NewSource(97))
		buf, ref := packQ8_0GGUF(randFloats(r, 64, 1))
		out := make([]float32, 64)
		dequantRowFast(backend.QUANT_Q_8_0, buf, out, 64)
		assertClose(t, "q8_0", out, ref, 0, 0)
	})
	t.Run("float formats use the portable path", func(t *testing.T) {
		row := float32Bytes([]float32{1, 2, 3})
		out := make([]float32, 3)
		dequantRowFast(backend.QUANT_FP_32, row, out, 3)
		assert.Equal(t, []float32{1, 2, 3}, out)
	})

}

func TestDotF32x2x4(t *testing.T) {
	t.Run("matches the reference", func(t *testing.T) {
		r := rand.New(rand.NewSource(25))
		for _, n := range []int{1, 8, 9, 16, 31, 100, 5120, 5123} {
			lda := n + 5
			w0, w1 := randFloats(r, n, 1), randFloats(r, n, 1)
			a := randFloats(r, 4*lda, 1)
			var out [8]float32
			dotF32x2x4(w0, w1, a, lda, 4, &out)
			for row := 0; row < 4; row++ {
				var e0, e1 float64
				for i := 0; i < n; i++ {
					e0 += float64(w0[i]) * float64(a[row*lda+i])
					e1 += float64(w1[i]) * float64(a[row*lda+i])
				}
				require.Falsef(t, !relClose(out[row], float32(e0), 1e-4, 1e-4) || !relClose(out[4+row], float32(e1), 1e-4, 1e-4), "n=%d row %d got %v/%v want %v/%v", n, row, out[row], out[4+row], e0, e1)
			}
		}
	})
	t.Run("fewer rows give the same bits as four", func(t *testing.T) {
		r := rand.New(rand.NewSource(26))
		for _, n := range []int{8, 21, 2560} {
			w0, w1 := randFloats(r, n, 1), randFloats(r, n, 1)
			a := randFloats(r, 4*n, 1)
			var all [8]float32
			dotF32x2x4(w0, w1, a, n, 4, &all)
			for rows := 1; rows < 4; rows++ {
				var some [8]float32
				dotF32x2x4(w0, w1, a, n, rows, &some)
				assert.Equal(t, all[:rows], some[:rows], "n=%d rows=%d w0", n, rows)
				assert.Equal(t, all[4:4+rows], some[4:4+rows], "n=%d rows=%d w1", n, rows)
			}
		}
	})
	t.Run("partial sums that cancel keep the small remainder", func(t *testing.T) {
		for _, n := range []int{1024, 1024 + 3} {
			w := make([]float32, n)
			a := make([]float32, 4*n)
			var want float64
			for i := range w {
				w[i] = 0.1
				if i < n&^3 {
					w[i] += float32(1e4 * float64(1-2*(i%4/2)))
				}
				want += float64(w[i])
			}
			for i := range a {
				a[i] = 1
			}
			var out [8]float32
			dotF32x2x4(w, w, a, n, 4, &out)
			for i, v := range out {
				assert.InDeltaf(t, want, float64(v), 1e-4*math.Abs(want), "n=%d result %d", n, i)
			}
		}
	})
	t.Run("known rows", func(t *testing.T) {
		w0 := []float32{1, 0, 0}
		w1 := []float32{0, 1, 0}
		a := []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
		var out [8]float32
		dotF32x2x4(w0, w1, a, 3, 4, &out)
		assert.Equal(t, [8]float32{1, 4, 7, 10, 2, 5, 8, 11}, out)
	})
	t.Run("long vectors cover the vector and tail loops", func(t *testing.T) {
		r := rand.New(rand.NewSource(98))
		n := 21
		w0, w1 := randFloats(r, n, 1), randFloats(r, n, 1)
		a := randFloats(r, 4*n, 1)
		var out [8]float32
		dotF32x2x4(w0, w1, a, n, 4, &out)
		for row := 0; row < 4; row++ {
			assert.InDelta(t, float64(dotF32Go(w0, a[row*n:(row+1)*n])), float64(out[row]), 1e-4)
			assert.InDelta(t, float64(dotF32Go(w1, a[row*n:(row+1)*n])), float64(out[4+row]), 1e-4)
		}
	})

}

func TestDotF32Go(t *testing.T) {
	t.Run("known values", func(t *testing.T) {
		assert.Equal(t, float32(15), dotF32Go([]float32{1, 2, 3, 4, 5}, []float32{1, 1, 1, 1, 1}))
		assert.Equal(t, float32(32), dotF32Go([]float32{1, 2, 3}, []float32{4, 5, 6}))
	})
	t.Run("empty input is zero", func(t *testing.T) {
		assert.Equal(t, float32(0), dotF32Go(nil, nil))
	})
	t.Run("b longer than a is truncated", func(t *testing.T) {
		assert.Equal(t, float32(3), dotF32Go([]float32{1, 1, 1}, []float32{1, 1, 1, 100}))
	})
	t.Run("b shorter than a panics", func(t *testing.T) {
		assert.Panics(t, func() { dotF32Go([]float32{1, 1, 1}, []float32{1}) })
	})

}

func TestFloat32Bytes(t *testing.T) {
	t.Run("empty slice yields nil", func(t *testing.T) {
		assert.Nil(t, float32Bytes(nil))
		assert.Nil(t, float32Bytes([]float32{}))
	})
	t.Run("little endian encoding of each float", func(t *testing.T) {
		b := float32Bytes([]float32{1, -2})
		require.Len(t, b, 8)
		assert.Equal(t, math.Float32bits(1), binenc.LittleEndian.Uint32(b[0:4]))
		assert.Equal(t, math.Float32bits(-2), binenc.LittleEndian.Uint32(b[4:8]))
	})
	t.Run("shares memory with the slice", func(t *testing.T) {
		s := []float32{1, 2}
		b := float32Bytes(s)
		s[0] = 5
		assert.Equal(t, math.Float32bits(5), binenc.LittleEndian.Uint32(b[0:4]))
	})

}

func TestPtrAt(t *testing.T) {
	t.Run("points at the byte offset", func(t *testing.T) {
		b := []byte{1, 2, 3, 4}
		assert.Equal(t, byte(3), *(*byte)(ptrAt(b, 2)))
		assert.Equal(t, unsafe.Pointer(&b[0]), ptrAt(b, 0))
	})
	t.Run("reads a float at an offset", func(t *testing.T) {
		b := float32Bytes([]float32{1, 7.5})
		assert.Equal(t, float32(7.5), *(*float32)(ptrAt(b, 4)))
	})
	t.Run("out of range offset panics", func(t *testing.T) {
		assert.Panics(t, func() { ptrAt([]byte{1}, 1) })
	})

}

func TestUnsafeBytesI32(t *testing.T) {
	t.Run("empty slice yields nil", func(t *testing.T) {
		assert.Nil(t, unsafeBytesI32(nil))
	})
	t.Run("little endian encoding of each value", func(t *testing.T) {
		b := unsafeBytesI32([]int32{1, -1})
		require.Len(t, b, 8)
		assert.Equal(t, uint32(1), binenc.LittleEndian.Uint32(b[0:4]))
		assert.Equal(t, uint32(0xFFFFFFFF), binenc.LittleEndian.Uint32(b[4:8]))
	})
	t.Run("shares memory with the slice", func(t *testing.T) {
		s := []int32{1}
		b := unsafeBytesI32(s)
		s[0] = 3
		assert.Equal(t, uint32(3), binenc.LittleEndian.Uint32(b))
	})

}

func TestQ4KScaleMin(t *testing.T) {
	s := []byte{0xC5, 0x12, 0x23, 0x34, 0x47, 0x15, 0x26, 0x37, 0xAB, 0xCD, 0xEF, 0x01}
	t.Run("low sub-blocks use the six bit fields", func(t *testing.T) {
		sc, m := q4KScaleMin(s, 0)
		assert.Equal(t, uint8(5), sc) // 0xC5 & 63
		assert.Equal(t, uint8(7), m)  // 0x47 & 63
		sc, m = q4KScaleMin(s, 3)
		assert.Equal(t, uint8(0x34&63), sc)
		assert.Equal(t, uint8(0x37&63), m)
	})
	t.Run("high sub-blocks combine nibbles with the top bits", func(t *testing.T) {
		sc, m := q4KScaleMin(s, 4)
		assert.Equal(t, uint8(0xB|(3<<4)), sc) // low nibble of s[8], top bits of s[0]
		assert.Equal(t, uint8(0xA|(1<<4)), m)  // high nibble of s[8], top bits of s[4]
	})
	t.Run("all eight sub-blocks stay within six bits", func(t *testing.T) {
		for j := 0; j < 8; j++ {
			sc, m := q4KScaleMin(s, j)
			assert.LessOrEqual(t, sc, uint8(63), "scale %d", j)
			assert.LessOrEqual(t, m, uint8(63), "min %d", j)
		}
	})
	t.Run("short slice panics", func(t *testing.T) {
		assert.Panics(t, func() { q4KScaleMin([]byte{1, 2}, 5) })
	})

}

func BenchmarkDotF32(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	for _, n := range []int{320, 4096} {
		x, y := randFloats(r, n, 1), randFloats(r, n, 1)
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(8 * n))
			var s float32
			for i := 0; i < b.N; i++ {
				s += dotF32(x, y)
			}
			_ = s
		})
	}
}

func TestSumF32(t *testing.T) {
	t.Run("an empty slice sums to zero", func(t *testing.T) {
		assert.Equal(t, float32(0), sumF32(nil))
	})
	t.Run("large terms that cancel keep the small ones", func(t *testing.T) {
		x := make([]float32, 1024)
		var want float64
		for i := range x {
			x[i] = 0.1 + float32(1e4*float64(1-2*(i%2)))
			want += float64(x[i])
		}
		assert.InDelta(t, want, float64(sumF32(x)), 1e-4*math.Abs(want))
	})
}

func TestMeanVarF32(t *testing.T) {
	t.Run("an empty slice has zero mean and variance", func(t *testing.T) {
		m, v := meanVarF32(nil)
		assert.Equal(t, float32(0), m)
		assert.Equal(t, float32(0), v)
	})
	t.Run("known values", func(t *testing.T) {
		m, v := meanVarF32([]float32{1, 2, 3, 4})
		assert.Equal(t, float32(2.5), m)
		assert.Equal(t, float32(1.25), v)
	})
	t.Run("a row far from zero keeps its small spread", func(t *testing.T) {
		x := make([]float32, 4096)
		for i := range x {
			x[i] = 1000 + float32(i%2) // mean 1000.5, variance 0.25
		}
		m, v := meanVarF32(x)
		assert.Equal(t, float32(1000.5), m)
		assert.InDelta(t, 0.25, float64(v), 1e-6)
	})
}
