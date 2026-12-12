package math

import (
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestKInklingDepthMix(t *testing.T) {
	cases := []struct {
		name          string
		rows, h, bank int
		queries       int
	}{
		{"one query over cur only", 2, 16, 0, 1},
		{"three queries over three bank states", 3, 32, 3, 3},
		{"four messages over two bank states", 1, 8, 2, 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := rand.New(rand.NewSource(3))
			rh := tc.rows * tc.h
			stride := rh + 5
			e := newKEnv(t, 4096, 4096, 16)
			bank, cur, out := uint64(0), uint64(1024), uint64(2048)
			bankV := ktRand(r, tc.bank*stride+1, 2)
			copy(e.Act[bank:], bankV)
			curV := ktRand(r, rh, 3)
			copy(e.Act[cur:], curV)
			qw := ktRand(r, tc.queries*tc.h, 1)
			ktPutW(e, 0, qw)
			e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingDepthMix(bank, cur, 0, out, tc.rows, tc.h, tc.bank, tc.queries, uint64(stride), uint64(rh), 1e-6)
			})
			for q := 0; q < tc.queries; q++ {
				want := make([]float64, rh)
				for row := 0; row < tc.rows; row++ {
					var states [][]float64
					for s := 0; s <= tc.bank; s++ {
						src := curV[row*tc.h : (row+1)*tc.h]
						if s < tc.bank {
							src = bankV[s*stride+row*tc.h : s*stride+(row+1)*tc.h]
						}
						var ss float64
						for _, v := range src {
							ss += float64(v) * float64(v)
						}
						inv := 1 / math.Sqrt(ss/float64(tc.h)+1e-6)
						n := make([]float64, tc.h)
						for c, v := range src {
							n[c] = float64(v) * inv
						}
						states = append(states, n)
					}
					sc := make([]float64, len(states))
					var mx = math.Inf(-1)
					for s, n := range states {
						for c := range n {
							sc[s] += float64(qw[q*tc.h+c]) * n[c]
						}
						sc[s] /= math.Sqrt(float64(tc.h))
						mx = math.Max(mx, sc[s])
					}
					var sum float64
					for s := range sc {
						sc[s] = math.Exp(sc[s] - mx)
						sum += sc[s]
					}
					for c := 0; c < tc.h; c++ {
						for s, n := range states {
							want[row*tc.h+c] += sc[s] / sum * n[c]
						}
					}
				}
				ktClose(t, want, e.Act[out+uint64(q*rh):out+uint64((q+1)*rh)], 1e-5, 1e-5, "mix")
			}
		})
	}
}

func TestInklingTau(t *testing.T) {
	t.Run("is one inside the trained window and grows logarithmically past it", func(t *testing.T) {
		assert.InDelta(t, 1.0, float64(inklingTau(0, 0.1, 8192)), 1e-7)
		assert.InDelta(t, 1.0, float64(inklingTau(8190, 0.1, 8192)), 1e-7)
		assert.InDelta(t, 1+0.1*math.Log(16384.0/8192), float64(inklingTau(16383, 0.1, 8192)), 1e-6)
	})
}

func TestKInklingRowClip(t *testing.T) {
	cases := []struct {
		name  string
		flags uint32
		t     float32
	}{
		{"plain clip", 0, 2},
		{"scaled clip with tau", program.INKLING_CLIP_SCALE | program.INKLING_CLIP_TAU, 3},
		{"rms norm", program.INKLING_CLIP_RMS, 1e-6},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const tokens, heads, width = 3, 2, 16
			r := rand.New(rand.NewSource(5))
			e := newKEnv(t, 1024, 1024, 16)
			x := ktRand(r, tokens*heads*width, 2)
			copy(e.Act, x)
			sc := ktRand(r, heads*width, 1)
			ktPutW(e, 0, sc)
			pos := []int32{4, 20000, 90000}
			copy(e.SeqPos, pos)
			e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
				return b.InklingRowClip(0, 512, 0, tokens*heads, width, heads, tc.flags, tc.t, 0.1, 8192)
			})
			want := make([]float64, len(x))
			for row := 0; row < tokens*heads; row++ {
				v := make([]float64, width)
				var ss float64
				for c := range v {
					v[c] = float64(x[row*width+c])
					if tc.flags&program.INKLING_CLIP_SCALE != 0 {
						v[c] *= float64(sc[(row%heads)*width+c])
					}
					ss += v[c] * v[c]
				}
				k := float64(tc.t) / math.Max(math.Sqrt(ss), float64(tc.t))
				if tc.flags&program.INKLING_CLIP_RMS != 0 {
					k = 1 / math.Sqrt(ss/width+float64(tc.t))
				}
				if tc.flags&program.INKLING_CLIP_TAU != 0 {
					k *= 1 + 0.1*math.Log(math.Max(1, float64(pos[row/heads]+1)/8192))
				}
				for c := range v {
					want[row*width+c] = v[c] * k
				}
			}
			ktClose(t, want, e.Act[512:512+len(x)], 1e-6, 1e-5, "clip")
		})
	}
}

func TestKInklingShortConv(t *testing.T) {
	cases := []struct {
		name  string
		heads int
	}{
		{"static taps", 0},
		{"dynamic taps", 2},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			const n, c, k = 7, 8, 4
			r := rand.New(rand.NewSource(9))
			x := ktRand(r, n*c, 1)
			w := ktRand(r, c*k, 1)
			taps := ktRand(r, n*max(tc.heads, 1)*k, 1)
			scale := float32(1 / math.Sqrt(float64(k+1)))
			want := make([]float64, n*c)
			at := func(p, ch int) float64 {
				if p < 0 {
					return 0
				}
				return float64(x[p*c+ch])
			}
			for p := 0; p < n; p++ {
				for ch := 0; ch < c; ch++ {
					acc := at(p, ch)
					for j := 0; j < k; j++ {
						acc += float64(w[ch*k+j]) * at(p-(k-1)+j, ch)
					}
					if tc.heads > 0 {
						hh := ch / (c / tc.heads)
						for l := 0; l < k; l++ {
							acc += float64(taps[(p*tc.heads+hh)*k+l]) * at(p-l, ch)
						}
					}
					want[p*c+ch] = acc * float64(scale)
				}
			}
			e := newKEnv(t, 2048, 1024, 16)
			ktPutW(e, 0, w)
			got := make([]float32, 0, n*c)
			for _, tile := range [][2]int{{0, 3}, {3, 7}} {
				rows := tile[1] - tile[0]
				copy(e.Act, x[tile[0]*c:tile[1]*c])
				if tc.heads > 0 {
					copy(e.Act[1024:], taps[tile[0]*tc.heads*k:tile[1]*tc.heads*k])
				}
				for i := 0; i < rows; i++ {
					e.SeqPos[i] = int32(tile[0] + i)
				}
				e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
					return b.InklingShortConv(0, 0, 0, 512, 1024, rows, c, k, rows, tc.heads, scale)
				})
				got = append(got, e.Act[512:512+rows*c]...)
			}
			ktClose(t, want, got, 1e-5, 1e-5, "conv")
		})
	}
	t.Run("rejects aliasing", func(t *testing.T) {
		_, err := program.NewProgramBuilder().InklingShortConv(0, 0, 0, 0, 0, 1, 4, 4, 1, 0, 1).Build()
		require.Error(t, err)
	})
}

func TestKInklingLoopPrep(t *testing.T) {
	t.Run("normalizes both halves", func(t *testing.T) {
		const rows, h = 2, 16
		r := rand.New(rand.NewSource(11))
		e := newKEnv(t, 1024, 64, 16)
		x, m := ktRand(r, rows*h, 2), ktRand(r, rows*h, 5)
		copy(e.Act, x)
		copy(e.Act[256:], m)
		e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingLoopPrep(0, 256, 512, rows, h, 1e-6)
		})
		want := make([]float64, 2*rows*h)
		for row := 0; row < rows; row++ {
			for half, src := range [][]float32{x, m} {
				var ss float64
				for _, v := range src[row*h : (row+1)*h] {
					ss += float64(v) * float64(v)
				}
				inv := 1 / math.Sqrt(ss/h+1e-6)
				for c := 0; c < h; c++ {
					want[2*row*h+half*h+c] = float64(src[row*h+c]) * inv
				}
			}
		}
		ktClose(t, want, e.Act[512:512+2*rows*h], 1e-6, 1e-5, "prep")
	})
}

func TestKInklingLoopMix(t *testing.T) {
	t.Run("gain and forget", func(t *testing.T) {
		const n = 37
		r := rand.New(rand.NewSource(13))
		e := newKEnv(t, 1024, 64, 16)
		vals := [][]float32{ktRand(r, n, 2), ktRand(r, n, 2), ktRand(r, n, 2), ktRand(r, n, 2)}
		for i, v := range vals {
			copy(e.Act[i*64:], v)
		}
		e.run(func(b *program.ProgramBuilder) *program.ProgramBuilder {
			return b.InklingLoopMix(0, 64, 128, 192, 0, n)
		})
		want := make([]float64, n)
		for i := range want {
			x, m, g, f := float64(vals[0][i]), float64(vals[1][i]), float64(vals[2][i]), float64(vals[3][i])
			want[i] = x - math.Tanh(f)*x + math.Tanh(g)*m
		}
		ktClose(t, want, e.Act[:n], 1e-6, 1e-5, "mix")
	})
}

func TestKInklingConvHistory(t *testing.T) {
	const name = "inkling_conv_history_kernel"

	t.Run("shifts the history and appends the row positions say is last", func(t *testing.T) {
		hist := f32Ptr([]float32{1, 2})
		require.NoError(t, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr([]float32{7, 8}), hist, i32Ptr([]int32{4, 5}), int32(1), int32(3), int32(2), int32(1)))
		assert.Equal(t, []float32{7, 8}, toFloat32Slice(hist))
	})

	t.Run("refuses to run without row positions", func(t *testing.T) {
		err := callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr([]float32{7, 8}), f32Ptr([]float32{1, 2}), nil, int32(1), int32(3), int32(2), int32(1))
		assert.ErrorContains(t, err, "no row positions bound")
	})

	t.Run("an all padding tile leaves the history", func(t *testing.T) {
		hist := f32Ptr([]float32{1, 2})
		require.NoError(t, callKernel(t, name, [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr([]float32{7, 8}), hist, i32Ptr([]int32{-1, -1}), int32(1), int32(3), int32(2), int32(1)))
		assert.Equal(t, []float32{1, 2}, toFloat32Slice(hist))
	})
}
