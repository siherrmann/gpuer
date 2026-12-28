package math

import (
	"fmt"
	"math"
	"testing"

	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAllocF32(t *testing.T) {
	t.Run("elementwise kernels: sqrt, softcap, concat, batch norm, euler step, transpose ple", func(t *testing.T) {
		n := 10007
		t.Run("sqrt", func(t *testing.T) {
			in := make([]float32, n)
			for i := range in {
				in[i] = float32(i) * 0.37
			}
			out := make([]float32, n)
			keRun(t, "sqrt_kernel", [3]uint32{uint32(n), 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(in), f32Ptr(out), int32(n))
			want := make([]float64, n)
			for i := range want {
				want[i] = math.Sqrt(float64(in[i]))
			}
			keClose(t, "sqrt", out, want, 0, 2e-7)
		})
		t.Run("softcap", func(t *testing.T) {
			in := keRand(2, n, 200)
			out := make([]float32, n)
			keRun(t, "softcap_kernel", [3]uint32{uint32(n), 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(in), f32Ptr(out), float32(30), int32(n))
			want := make([]float64, n)
			for i := range want {
				want[i] = 30 * math.Tanh(float64(in[i])/30)
			}
			keClose(t, "softcap", out, want, 2e-5, 1e-5)
		})
		t.Run("concat", func(t *testing.T) {
			for _, c := range [][3]int{{1, 5, 3}, {7, 4, 9}, {300, 33, 1}, {5, 0, 6}, {5, 6, 0}} {
				outer, ia, ib := c[0], c[1], c[2]
				A, B := keRand(3, outer*ia+1, 1), keRand(4, outer*ib+1, 1)
				out := make([]float32, outer*(ia+ib)+1)
				keRun(t, "concat_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(A), f32Ptr(B), f32Ptr(out), int32(outer), int32(ia), int32(ib))
				for o := 0; o < outer; o++ {
					for i := 0; i < ia+ib; i++ {
						want := float32(0)
						if i < ia {
							want = A[o*ia+i]
						} else {
							want = B[o*ib+i-ia]
						}
						require.Equal(t, want, out[o*(ia+ib)+i], "%v o=%d i=%d", c, o, i)
					}
				}
			}
		})
		t.Run("batchnorm1d", func(t *testing.T) {
			ch, length := 13, 257
			in := keRand(5, ch*length, 3)
			gamma, beta, mean := keRand(6, ch, 1), keRand(7, ch, 1), keRand(8, ch, 1)
			vr := keRand(9, ch, 1)
			for i := range vr {
				vr[i] = vr[i]*vr[i] + 0.1
			}
			out := make([]float32, ch*length)
			keRun(t, "batchnorm1d_kernel", [3]uint32{uint32(ch * length), 1, 1}, [3]uint32{256, 1, 1},
				f32Ptr(in), f32Ptr(gamma), f32Ptr(beta), f32Ptr(mean), f32Ptr(vr), f32Ptr(out), int32(ch), int32(length), float32(1e-5))
			want := make([]float64, ch*length)
			for c := 0; c < ch; c++ {
				for i := 0; i < length; i++ {
					want[c*length+i] = (float64(in[c*length+i])-float64(mean[c]))/math.Sqrt(float64(vr[c])+1e-5)*float64(gamma[c]) + float64(beta[c])
				}
			}
			keClose(t, "bn", out, want, 1e-5, 1e-5)
		})
		t.Run("euler", func(t *testing.T) {
			s, m := keRand(10, n, 2), keRand(11, n, 2)
			out := make([]float32, n)
			keRun(t, "euler_step_kernel", [3]uint32{uint32(n), 1, 1}, [3]uint32{256, 1, 1}, f32Ptr(s), f32Ptr(m), f32Ptr(out), int32(n),
				float32(0.3), float32(0.9), float32(1.1), float32(-0.125))
			want := make([]float64, n)
			for i := range want {
				want[i] = float64(s[i]) + float64(m[i])*-0.125
			}
			keClose(t, "euler", out, want, 1e-6, 1e-6)
		})
		t.Run("transpose_ple", func(t *testing.T) {
			seq, layers, dim := 5, 7, 9
			in := keRand(17, seq*layers*dim, 1)
			out := make([]float32, len(in))
			keRun(t, "transpose_ple_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(in), f32Ptr(out), int32(seq), int32(layers), int32(dim))
			for s := 0; s < seq; s++ {
				for l := 0; l < layers; l++ {
					for d := 0; d < dim; d++ {
						require.Equal(t, in[(s*layers+l)*dim+d], out[(l*seq+s)*dim+d])
					}
				}
			}
		})
	})
	t.Run("idefics3 merge kernel", func(t *testing.T) {
		for _, c := range [][4]int{{4, 4, 2, 2}, {6, 4, 2, 3}, {6, 9, 3, 5}, {8, 8, 1, 4}} {
			gh, gw, sf, ch := c[0], c[1], c[2], c[3]
			in := keRand(int64(gh*100+gw), gh*gw*ch, 1)
			gH, gW := gh/sf, gw/sf
			merged := sf * sf * ch
			out := make([]float32, gH*gW*merged)
			keRun(t, "idefics3_merge_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(in), f32Ptr(out), int32(gh), int32(gw), int32(sf), int32(ch))
			for ty := 0; ty < gH; ty++ {
				for tx := 0; tx < gW; tx++ {
					for ly := 0; ly < sf; ly++ {
						for lx := 0; lx < sf; lx++ {
							for k := 0; k < ch; k++ {
								want := in[((ty*sf+ly)*gw+tx*sf+lx)*ch+k]
								got := out[(ty*gW+tx)*merged+(ly*sf+lx)*ch+k]
								require.Equal(t, want, got, "%v", c)
							}
						}
					}
				}
			}
			out2 := make([]float32, len(out))
			require.NoError(t, eagerEng.Idefics3Merge(eagerCtx, f32Ptr(in), f32Ptr(out2), gh, gw, sf, ch))
			require.Equal(t, out2, out)
		}
	})
	t.Run("views the allocation as floats", func(t *testing.T) {
		a := newArgs(devF([]float32{1, 2, 3}))
		got := allocF32(a, 0, 2)
		require.GreaterOrEqual(t, len(got), 2)
		assert.Equal(t, []float32{1, 2}, got[:2])
		assert.NoError(t, a.err)
	})
	t.Run("short buffer records an error", func(t *testing.T) {
		a := newArgs(devF([]float32{1}))
		assert.Nil(t, allocF32(a, 0, 4))
		assert.ErrorContains(t, a.err, "need 16")
	})
	t.Run("allocations under four bytes yield nil", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes([]byte{1, 2}))
		assert.Nil(t, allocF32(a, 0, 0))
		assert.NoError(t, a.err)
	})
	t.Run("trailing partial words are ignored", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes(make([]byte, 10)))
		assert.Len(t, allocF32(a, 0, 2), 2)
	})

}

func TestWrapF32(t *testing.T) {
	t.Run("rope2d3d kernel", func(t *testing.T) {
		for _, c := range []struct{ batch, seq, heads, hd, dims int }{{1, 5, 2, 8, 2}, {2, 7, 3, 12, 3}, {1, 4, 1, 16, 2}, {2, 3, 2, 10, 2}} {
			total := c.batch * c.seq * c.heads * c.hd
			theta := float32(10000)
			for _, withK := range []bool{true, false} {
				q, k := keRand(21, total, 1), keRand(22, total, 1)
				q0, k0 := append([]float32(nil), q...), append([]float32(nil), k...)
				var kArg any = f32Ptr(k)
				if !withK {
					kArg = (*cpu.DevicePtr)(nil)
				}
				keRun(t, "rope2d3d_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(q), kArg,
					int32(c.batch), int32(c.seq), int32(c.heads), int32(c.hd), int32(c.dims), theta)
				per := c.hd / c.dims
				refRot := func(v []float32) []float64 {
					out := keF64(v)
					for id := 0; id < c.batch*c.seq*c.heads; id++ {
						s := (id / c.heads) % c.seq
						off := id * c.hd
						for d := 0; d < c.dims; d++ {
							for i := 0; i < per; i += 2 {
								freq := float64(s) / math.Pow(float64(theta), float64(i)/float64(per))
								cs, sn := math.Cos(freq), math.Sin(freq)
								o1, o2 := off+d*per+i, off+d*per+i+1
								if o2 >= len(out) {
									continue
								}
								a, b := out[o1], out[o2]
								out[o1], out[o2] = a*cs-b*sn, a*sn+b*cs
							}
						}
					}
					return out
				}
				keClose(t, fmt.Sprintf("q %+v", c), q, refRot(q0), 2e-5, 2e-5)
				if withK {
					keClose(t, fmt.Sprintf("k %+v", c), k, refRot(k0), 2e-5, 2e-5)
				} else {
					require.Equal(t, k0, k)
				}
			}
		}
	})
	t.Run("absent argument yields nil without an error", func(t *testing.T) {
		a := newArgs(nil)
		assert.Nil(t, wrapF32(a, 0, 4))
		assert.NoError(t, a.err)
	})
	t.Run("present argument is wrapped to exactly n floats", func(t *testing.T) {
		a := newArgs(devF([]float32{1, 2, 3, 4}))
		p := wrapF32(a, 0, 2)
		require.NotNil(t, p)
		assert.Equal(t, int64(8), p.Size())
		assert.Equal(t, []float32{1, 2}, toFloat32Slice(p))
	})
	t.Run("wrapped view aliases the allocation", func(t *testing.T) {
		src := []float32{1, 2}
		a := newArgs(devF(src))
		toFloat32Slice(wrapF32(a, 0, 2))[0] = 9
		assert.Equal(t, float32(9), src[0])
	})
	t.Run("short buffer records an error", func(t *testing.T) {
		a := newArgs(devF([]float32{1}))
		assert.Nil(t, wrapF32(a, 0, 4))
		assert.Error(t, a.err)
	})

}

func TestRopeAxial(t *testing.T) {
	t.Run("pairs of neighbours, rows on the even and columns on the odd frequencies", func(t *testing.T) {
		const rows, heads, dim, theta = 7, 3, 16, 10000.0
		hPos, wPos := []int32{0, 0, 1, 2, 5, 40, 109}, []int32{0, 1, 0, 3, 5, 109, 40}
		x := keRand(33, rows*heads*dim, 2)
		want := keF64(x)
		for i := 0; i < len(x); i += 2 {
			pair, pos := i%dim/2, hPos[i/(heads*dim)]
			exponent := 4 * pair // of theta^(-1/dim)
			if pair >= dim/4 {
				pos, exponent = wPos[i/(heads*dim)], 4*(pair-dim/4)+2
			}
			sin, cos := math.Sincos(float64(pos) * math.Pow(theta, -float64(exponent)/dim))
			want[i], want[i+1] = want[i]*cos-want[i+1]*sin, want[i]*sin+want[i+1]*cos
		}
		keRun(t, "rope_axial_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(x), i32Ptr(hPos), i32Ptr(wPos),
			int32(rows), int32(heads), int32(dim), float32(theta))
		keClose(t, "x", x, want, 2e-5, 2e-5)
	})
	t.Run("head dim that does not split into two axes of pairs", func(t *testing.T) {
		require.ErrorContains(t, callKernel(t, "rope_axial_kernel", [3]uint32{}, [3]uint32{}, f32Ptr(make([]float32, 6)), i32Ptr([]int32{0}), i32Ptr([]int32{0}),
			int32(1), int32(1), int32(6), float32(1e4)), "multiple of 4")
	})
	t.Run("short buffer", func(t *testing.T) {
		require.Error(t, callKernel(t, "rope_axial_kernel", [3]uint32{}, [3]uint32{}, f32Ptr(make([]float32, 4)), i32Ptr([]int32{0}), i32Ptr([]int32{0}),
			int32(2), int32(1), int32(4), float32(1e4)))
	})
}

func TestRotateHalf(t *testing.T) {
	t.Run("vision rope2d kernel", func(t *testing.T) {
		for _, c := range []struct{ seq, heads, hd int }{{6, 2, 16}, {37, 3, 64}, {5, 1, 8}} {
			total := c.seq * c.heads * c.hd
			theta := float32(10000)
			hPos, wPos := make([]int32, c.seq), make([]int32, c.seq)
			for i := range hPos {
				hPos[i], wPos[i] = int32(i/3), int32(i%5)
			}
			for _, withK := range []bool{true, false} {
				q, k := keRand(31, total, 1), keRand(32, total, 1)
				q0, k0 := append([]float32(nil), q...), append([]float32(nil), k...)
				var kArg any = f32Ptr(k)
				if !withK {
					kArg = (*cpu.DevicePtr)(nil)
				}
				keRun(t, "vision_rope2d_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(q), kArg, i32Ptr(hPos), i32Ptr(wPos),
					int32(c.seq), int32(c.heads), int32(c.hd), theta)
				half, quarter := c.hd/2, c.hd/4
				ref := func(v []float32) []float64 {
					out := keF64(v)
					for tok := 0; tok < c.seq; tok++ {
						for h := 0; h < c.heads; h++ {
							base := (tok*c.heads + h) * c.hd
							for i := 0; i < half; i++ {
								pos, fi := float64(hPos[tok]), i
								if i >= quarter {
									pos, fi = float64(wPos[tok]), i-quarter
								}
								freq := pos / math.Pow(float64(theta), float64(2*fi)/float64(half))
								cs, sn := math.Cos(freq), math.Sin(freq)
								a, b := out[base+i], out[base+i+half]
								out[base+i], out[base+i+half] = a*cs-b*sn, a*sn+b*cs
							}
						}
					}
					return out
				}
				keClose(t, fmt.Sprintf("q %+v", c), q, ref(q0), 2e-5, 2e-5)
				if withK {
					keClose(t, fmt.Sprintf("k %+v", c), k, ref(k0), 2e-5, 2e-5)
				} else {
					require.Equal(t, k0, k)
				}
				q2 := append([]float32(nil), q0...)
				require.NoError(t, eagerEng.VisionRoPE2D(eagerCtx, f32Ptr(q2), nil, i32Ptr(hPos), i32Ptr(wPos), c.seq, c.heads, c.hd, theta))
				keClose(t, "engine", q, keF64(q2), 2e-5, 2e-5)
			}
		}
	})
	t.Run("rotates each lo hi pair", func(t *testing.T) {
		v := []float32{1, 0, 0, 1}
		rotateHalf(v, []float32{0, 1}, []float32{1, 0}, 2)
		assert.Equal(t, []float32{0, 0, 1, 1}, v)
	})
	t.Run("identity rotation leaves the vector", func(t *testing.T) {
		v := []float32{1, 2, 3, 4}
		rotateHalf(v, []float32{1, 1}, []float32{0, 0}, 2)
		assert.Equal(t, []float32{1, 2, 3, 4}, v)
	})
	t.Run("quarter turn maps x to y", func(t *testing.T) {
		v := []float32{3, 5}
		rotateHalf(v, []float32{0}, []float32{1}, 1)
		assert.Equal(t, []float32{-5, 3}, v)
	})
	t.Run("elements past two halves are untouched", func(t *testing.T) {
		v := []float32{1, 0, 7}
		rotateHalf(v, []float32{0}, []float32{1}, 1)
		assert.Equal(t, float32(7), v[2])
	})
	t.Run("rotation preserves the pair norm", func(t *testing.T) {
		v := []float32{3, 4}
		c, s := float32(math.Cos(0.7)), float32(math.Sin(0.7))
		rotateHalf(v, []float32{c}, []float32{s}, 1)
		assert.InDelta(t, 25.0, float64(v[0]*v[0]+v[1]*v[1]), 1e-4)
	})

}

func TestAllocBytes(t *testing.T) {
	t.Run("returns the whole allocation when large enough", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes([]byte{1, 2, 3, 4}))
		assert.Equal(t, []byte{1, 2, 3, 4}, allocBytes(a, 0, 3))
		assert.NoError(t, a.err)
	})
	t.Run("exact size is accepted", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes(make([]byte, 8)))
		assert.Len(t, allocBytes(a, 0, 8), 8)
		assert.NoError(t, a.err)
	})
	t.Run("short buffer records an error with both sizes", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes(make([]byte, 2)))
		assert.Nil(t, allocBytes(a, 0, 8))
		assert.ErrorContains(t, a.err, "holds 2 bytes, need 8")
	})
	t.Run("nil argument is an error only when bytes are needed", func(t *testing.T) {
		a := newArgs(nil)
		assert.Nil(t, allocBytes(a, 0, 0))
		assert.NoError(t, a.err)
		assert.Nil(t, allocBytes(a, 0, 4))
		assert.ErrorContains(t, a.err, "is nil, need 4 bytes")
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, allocBytes(a, 3, 1))
		assert.Error(t, a.err)
	})

}
