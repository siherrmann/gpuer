//go:build amd64 && !purego

package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func requireAVX2(t *testing.T) {
	t.Helper()
	if !hasAVX2 {
		t.Skip("CPU lacks AVX2+FMA+F16C")
	}
}

// randKQuant builds random super blocks and lets fix set the scale fields
func randKQuant(r *rand.Rand, blockBytes, nsb int, fix func(b []byte)) []byte {
	buf := make([]byte, nsb*blockBytes)
	r.Read(buf)
	for o := 0; o < len(buf); o += blockBytes {
		fix(buf[o : o+blockBytes])
	}
	return buf
}

func halfPair(v float32) (byte, byte) {
	h := floatToHalfBits(v)
	return byte(h), byte(h >> 8)
}

func TestCpuid(t *testing.T) {
	t.Run("leaf zero reports the highest leaf and a vendor", func(t *testing.T) {
		maxLeaf, ebx, ecx, edx := cpuid(0, 0)
		assert.GreaterOrEqual(t, maxLeaf, uint32(1))
		vendor := []byte{byte(ebx), byte(ebx >> 8), byte(ebx >> 16), byte(ebx >> 24),
			byte(edx), byte(edx >> 8), byte(edx >> 16), byte(edx >> 24),
			byte(ecx), byte(ecx >> 8), byte(ecx >> 16), byte(ecx >> 24)}
		for _, c := range vendor {
			assert.GreaterOrEqual(t, c, byte(0x20), "vendor string must be printable ASCII")
			assert.Less(t, c, byte(0x7f), "vendor string must be printable ASCII")
		}
	})
	t.Run("is deterministic", func(t *testing.T) {
		a1, b1, c1, d1 := cpuid(1, 0)
		a2, b2, c2, d2 := cpuid(1, 0)
		// the APIC id in ebx[31:24] depends on the executing core
		assert.Equal(t, a1, a2)
		assert.Equal(t, c1, c2)
		assert.Equal(t, d1, d2)
		assert.Equal(t, b1&0x00FFFFFF, b2&0x00FFFFFF)
	})

}

func TestXgetbv(t *testing.T) {
	t.Run("x87 state is always enabled when OSXSAVE is set", func(t *testing.T) {
		_, _, ecx, _ := cpuid(1, 0)
		if ecx&(1<<27) == 0 {
			t.Skip("OSXSAVE not supported")
		}
		eax, _ := xgetbv()
		assert.Equal(t, uint32(1), eax&1)
	})

}

func TestDetectAVX2(t *testing.T) {
	t.Run("agrees with the cached flag", func(t *testing.T) {
		assert.Equal(t, hasAVX2, detectAVX2())
	})
	t.Run("is stable", func(t *testing.T) {
		assert.Equal(t, detectAVX2(), detectAVX2())
	})

}

func TestDotF32AVX2(t *testing.T) {
	requireAVX2(t)
	for _, n := range []int{8, 16, 24, 1000} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			r := rand.New(rand.NewSource(int64(n)))
			a, b := randFloats(r, n, 1), randFloats(r, n, 1)
			got := dotF32AVX2(&a[0], &b[0], n)
			assert.InDelta(t, float64(dotF32Go(a, b)), float64(got), 1e-3)
		})
	}

}

func TestAxpyF32To64AVX2(t *testing.T) {
	t.Run("matches the float64 reference", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(9))
		const n = 1000
		x := randFloats(r, n, 1)
		y := make([]float64, n)
		want := make([]float64, n)
		for i := range y {
			y[i] = float64(i)
			want[i] = y[i] + float64(float32(0.3))*float64(x[i])
		}
		axpyF32To64AVX2(0.3, &x[0], &y[0], n)
		for i := range y {
			require.InDeltaf(t, want[i], y[i], 1e-12, "i=%d", i)
		}
	})
}

func TestAxpyF32AVX2(t *testing.T) {
	requireAVX2(t)
	for _, n := range []int{8, 16, 1000} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			r := rand.New(rand.NewSource(int64(n)))
			x, y := randFloats(r, n, 1), randFloats(r, n, 1)
			want := make([]float32, n)
			for i := range want {
				want[i] = y[i] + 0.5*x[i]
			}
			axpyF32AVX2(0.5, &x[0], &y[0], n)
			assertClose(t, "axpy", y, want, 1e-5, 1e-6)
		})
	}

}

func TestSmtWidth(t *testing.T) {
	t.Run("is at least one", func(t *testing.T) {
		assert.GreaterOrEqual(t, smtWidth(), 1)
	})
	t.Run("is a plausible thread count per core", func(t *testing.T) {
		assert.LessOrEqual(t, smtWidth(), 16)
	})
	t.Run("is stable", func(t *testing.T) {
		assert.Equal(t, smtWidth(), smtWidth())
	})

}

func TestDequantQ8_0AVX2(t *testing.T) {
	t.Run("matches the scalar decoder", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(108))
		buf, ref := packQ8_0GGUF(randFloats(r, 128, 1))
		out := make([]float32, 128)
		dequantQ8_0AVX2(&buf[0], &out[0], 4)
		assert.Equal(t, ref, out)
	})
}

func TestDequantQ4_0AVX2(t *testing.T) {
	t.Run("matches the scalar decoder", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(109))
		buf, ref := packQ4_0GGUF(randFloats(r, 128, 1))
		out := make([]float32, 128)
		dequantQ4_0AVX2(&buf[0], &out[0], 4)
		assert.Equal(t, ref, out)
	})
}

func TestDequantPQ2_0AVX2(t *testing.T) {
	t.Run("matches the scalar decoder", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(110))
		buf := randKQuant(r, PQ_2_0_BLOCK_BYTES, 2, func(b []byte) { b[0], b[1] = halfPair(0.02) })
		want := make([]float32, 256)
		dequantPQ2_0(buf, want, 256)
		out := make([]float32, 256)
		dequantPQ2_0AVX2(&buf[0], &out[0], 2)
		assert.Equal(t, want, out)
	})
}

func TestDequantQ4_KAVX2(t *testing.T) {
	t.Run("matches the scalar decoder", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(111))
		buf := randKQuant(r, Q_4_K_BLOCK_BYTES, 2, func(b []byte) {
			b[0], b[1] = halfPair(0.02)
			b[2], b[3] = halfPair(0.01)
		})
		want := make([]float32, 512)
		dequantizeQ4_K(buf, want, 512)
		out := make([]float32, 512)
		dequantQ4_KAVX2(&buf[0], &out[0], 2)
		assert.Equal(t, want, out)
	})
}

func TestDequantQ5_KAVX2(t *testing.T) {
	t.Run("matches the scalar decoder", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(112))
		buf := randKQuant(r, Q_5_K_BLOCK_BYTES, 2, func(b []byte) {
			b[0], b[1] = halfPair(0.02)
			b[2], b[3] = halfPair(0.01)
		})
		want := make([]float32, 512)
		dequantizeQ5_K(buf, want, 512)
		out := make([]float32, 512)
		dequantQ5_KAVX2(&buf[0], &out[0], 2)
		assert.Equal(t, want, out)
	})
}

func TestDequantQ6_KAVX2(t *testing.T) {
	t.Run("matches the scalar decoder", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(113))
		buf := randKQuant(r, Q_6_K_BLOCK_BYTES, 2, func(b []byte) { b[208], b[209] = halfPair(0.015) })
		want := make([]float32, 512)
		dequantizeQ6_K(buf, want, 512)
		out := make([]float32, 512)
		dequantQ6_KAVX2(&buf[0], &out[0], 2)
		assert.Equal(t, want, out)
	})
}

func TestDotF32x2x4AVX2(t *testing.T) {
	t.Run("matches the scalar dot product per row and weight", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(115))
		const n, lda = 64, 70
		w0, w1 := randFloats(r, n, 1), randFloats(r, n, 1)
		a := randFloats(r, 4*lda, 1)
		var out [8]float64
		dotF32x2x4AVX2(&w0[0], &w1[0], &a[0], lda, n, &out)
		for row := 0; row < 4; row++ {
			assert.InDelta(t, float64(dotF32Go(w0, a[row*lda:row*lda+n])), out[row], 1e-6, "row %d w0", row)
			assert.InDelta(t, float64(dotF32Go(w1, a[row*lda:row*lda+n])), out[4+row], 1e-6, "row %d w1", row)
		}
	})
	t.Run("partial sums that cancel keep the small remainder", func(t *testing.T) {
		requireAVX2(t)
		const n = 1024
		w := make([]float32, n)
		a := make([]float32, 4*n)
		var want float64
		for i := range w {
			w[i] = 0.1 + float32(1e4*float64(1-2*(i%4/2)))
			want += float64(w[i])
		}
		for i := range a {
			a[i] = 1
		}
		var out [8]float64
		dotF32x2x4AVX2(&w[0], &w[0], &a[0], n, n, &out)
		for i, v := range out {
			assert.InDelta(t, want, v, 1e-9*math.Abs(want), "result %d", i)
		}
	})
}

func TestDequantQ4_1AVX2(t *testing.T) {
	t.Run("matches the scalar decoder", func(t *testing.T) {
		requireAVX2(t)
		r := rand.New(rand.NewSource(111))
		buf := randKQuant(r, 20, 5, func(b []byte) {
			b[0], b[1] = halfPair(0.02)
			b[2], b[3] = halfPair(-0.15)
		})
		want := make([]float32, 5*32)
		dequantQ4_1(buf, want, 5*32)
		out := make([]float32, 5*32)
		dequantQ4_1AVX2(&buf[0], &out[0], 5)
		assert.Equal(t, want, out)
	})
}
