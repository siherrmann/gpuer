package math

import (
	"fmt"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestOverlapF32(t *testing.T) {
	t.Run("slice kernel via a compiled program including in place slices", func(t *testing.T) {
		for _, tc := range []struct{ outer, inner, start, sl int }{
			{1, 10, 0, 10}, {1, 10, 3, 4}, {7, 33, 5, 11}, {300, 512, 128, 256}, {4096, 40, 39, 1},
		} {
			for _, inPlace := range []bool{false, true} {
				t.Run(fmt.Sprintf("%+v/inplace=%v", tc, inPlace), func(t *testing.T) {
					e := newKEnv(t, tc.outer*tc.inner+tc.outer*tc.sl, 0, 0)
					in := ktRand(rand.New(rand.NewSource(int64(tc.inner))), tc.outer*tc.inner, 3)
					copy(e.Act, in)
					outOff := uint64(tc.outer * tc.inner)
					if inPlace {
						outOff = 0
					}
					e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
						return p.Slice(0, outOff, tc.outer, tc.inner, tc.start, tc.sl)
					})
					got := e.Act[outOff : outOff+uint64(tc.outer*tc.sl)]
					for o := 0; o < tc.outer; o++ {
						for i := 0; i < tc.sl; i++ {
							require.Equal(t, in[o*tc.inner+tc.start+i], got[o*tc.sl+i], "row %d col %d", o, i)
						}
					}
				})
			}
		}
	})
	buf := make([]float32, 8)
	cases := []struct {
		name string
		x, y []float32
		want bool
	}{
		{"empty first", nil, buf, false},
		{"empty second", buf, nil, false},
		{"identical", buf[:4], buf[:4], true},
		{"partial overlap", buf[:4], buf[2:6], true},
		{"contained", buf, buf[3:5], true},
		{"adjacent", buf[:4], buf[4:], false},
		{"disjoint", buf[:2], buf[6:], false},
		{"separate allocations", make([]float32, 4), make([]float32, 4), false},
		{"overlap is symmetric", buf[2:6], buf[:4], true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, overlapF32(c.x, c.y))
		})
	}

}

func TestInt4Arg(t *testing.T) {
	t.Run("transpose permute kernel via a compiled program", func(t *testing.T) {
		cases := []struct{ shape, perm []int }{
			{[]int{6}, []int{0}},
			{[]int{5, 7}, []int{1, 0}},
			{[]int{4, 6, 5}, []int{2, 0, 1}},
			{[]int{4, 6, 5}, []int{0, 2, 1}},
			{[]int{3, 4, 5, 6}, []int{0, 2, 1, 3}},
			{[]int{3, 4, 5, 6}, []int{3, 2, 1, 0}},
			{[]int{2, 8, 16, 33}, []int{0, 2, 3, 1}},
			{[]int{1, 64, 32, 32}, []int{0, 2, 3, 1}},
		}
		for _, c := range cases {
			t.Run(fmt.Sprintf("%v/%v", c.shape, c.perm), func(t *testing.T) {
				total := 1
				for _, s := range c.shape {
					total *= s
				}
				e := newKEnv(t, 2*total, 0, 0)
				in := ktRand(rand.New(rand.NewSource(int64(total))), total, 5)
				copy(e.Act, in)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.TransposePermute(0, uint64(total), c.shape, c.perm)
				})
				want := refPermute(in, c.shape, c.perm)
				require.Equal(t, want, e.Act[total:2*total])
			})
		}
	})
	t.Run("transpose permute with int4 value arguments", func(t *testing.T) {
		shape, perm := []int{3, 4, 5, 6}, []int{1, 3, 0, 2}
		total := 3 * 4 * 5 * 6
		in := ktRand(rand.New(rand.NewSource(5)), total, 4)
		out := make([]float32, total)
		inS := [4]int32{120, 30, 6, 1}
		outS := [4]int32{90, 15, 5, 1}
		require.NoError(t, callKernel(t, "transpose_permute_kernel", [3]uint32{uint32((total + 255) / 256), 1, 1}, [3]uint32{256, 1, 1},
			f32Ptr(in), f32Ptr(out), int32(4), int32(total),
			inS, outS, [4]int32{int32(perm[0]), int32(perm[1]), int32(perm[2]), int32(perm[3])}))
		require.Equal(t, refPermute(in, shape, perm), out)
	})
	t.Run("array value", func(t *testing.T) {
		a := newArgs([4]int32{1, 2, 3, 4})
		assert.Equal(t, [4]int32{1, 2, 3, 4}, int4Arg(a, 0))
		assert.NoError(t, a.err)
	})
	t.Run("slice value is copied and zero padded", func(t *testing.T) {
		a := newArgs([]int32{5, 6})
		assert.Equal(t, [4]int32{5, 6, 0, 0}, int4Arg(a, 0))
	})
	t.Run("long slice is truncated to four", func(t *testing.T) {
		a := newArgs([]int32{1, 2, 3, 4, 5})
		assert.Equal(t, [4]int32{1, 2, 3, 4}, int4Arg(a, 0))
	})
	t.Run("sixteen byte buffer", func(t *testing.T) {
		a := newArgs(i32Ptr([]int32{9, 8, 7, 6}))
		assert.Equal(t, [4]int32{9, 8, 7, 6}, int4Arg(a, 0))
		assert.NoError(t, a.err)
	})
	t.Run("short buffer records an error", func(t *testing.T) {
		a := newArgs(i32Ptr([]int32{1, 2}))
		assert.Equal(t, [4]int32{}, int4Arg(a, 0))
		assert.ErrorContains(t, a.err, "8-byte buffer")
	})
	t.Run("unsupported type records an error", func(t *testing.T) {
		a := newArgs("x")
		assert.Equal(t, [4]int32{}, int4Arg(a, 0))
		assert.ErrorContains(t, a.err, "want an int4")
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Equal(t, [4]int32{}, int4Arg(a, 2))
		assert.ErrorContains(t, a.err, "missing")
	})
	t.Run("transpose permute rejects a wrong argument count", func(t *testing.T) {
		err := callKernel(t, "transpose_permute_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)), int32(2))
		assert.ErrorContains(t, err, "missing")
	})
	t.Run("transpose permute validates ndims, strides and perm", func(t *testing.T) {
		in, out := f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4))
		g := [3]uint32{1, 1, 1}
		err := callKernel(t, "transpose_permute_kernel", g, g, in, out, int32(5), int32(4), [4]int32{}, [4]int32{1, 1, 1, 1}, [4]int32{})
		assert.ErrorContains(t, err, "ndims 5")
		err = callKernel(t, "transpose_permute_kernel", g, g, in, out, int32(2), int32(4), [4]int32{2, 1, 0, 0}, [4]int32{0, 1, 0, 0}, [4]int32{1, 0, 0, 0})
		assert.ErrorContains(t, err, "non-positive out stride")
		err = callKernel(t, "transpose_permute_kernel", g, g, in, out, int32(2), int32(4), [4]int32{2, 1, 0, 0}, [4]int32{2, 1, 0, 0}, [4]int32{3, 0, 0, 0})
		assert.ErrorContains(t, err, "out of range")
	})
	t.Run("slice kernel rejects a negative start", func(t *testing.T) {
		err := callKernel(t, "slice_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 4)), int32(2), int32(2), int32(-1), int32(1))
		assert.ErrorContains(t, err, "negative sliceStart")
	})
	t.Run("slice kernel with empty extents is a no-op", func(t *testing.T) {
		out := f32Ptr([]float32{7})
		require.NoError(t, callKernel(t, "slice_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 4)), out, int32(0), int32(2), int32(0), int32(1)))
		assert.Equal(t, []float32{7}, toFloat32Slice(out))
	})
	t.Run("slice kernel copies the requested window", func(t *testing.T) {
		out := f32Ptr(make([]float32, 4))
		require.NoError(t, callKernel(t, "slice_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr([]float32{0, 1, 2, 3, 4, 5, 6, 7}), out, int32(2), int32(4), int32(1), int32(2)))
		assert.Equal(t, []float32{1, 2, 5, 6}, toFloat32Slice(out))
	})

}

func TestSoftmaxKernel(t *testing.T) {
	t.Run("softmax via a compiled program", func(t *testing.T) {
		for _, tc := range []struct{ rows, cols int }{{1, 5}, {4, 77}, {64, 300}, {1000, 129}} {
			for _, inPlace := range []bool{false, true} {
				t.Run(fmt.Sprintf("%dx%d/inplace=%v", tc.rows, tc.cols, inPlace), func(t *testing.T) {
					n := tc.rows * tc.cols
					e := newKEnv(t, 2*n, 0, 0)
					in := ktRand(rand.New(rand.NewSource(int64(n))), n, 8)
					copy(e.Act, in)
					outOff := uint64(n)
					if inPlace {
						outOff = 0
					}
					const scale = 0.37
					e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
						return p.SoftmaxRows(0, outOff, tc.rows, tc.cols, scale)
					})
					for r := 0; r < tc.rows; r++ {
						want := softmaxRefRow(in[r*tc.cols:(r+1)*tc.cols], scale, tc.cols)
						ktClose(t, want, e.Act[int(outOff)+r*tc.cols:int(outOff)+(r+1)*tc.cols], 1e-6, 1e-5, "softmax row")
					}
				})
			}
		}
	})
	t.Run("causal softmax via a compiled program", func(t *testing.T) {
		for _, tc := range []struct{ rows, cols, off int }{{16, 16, 0}, {8, 32, 8}, {12, 77, 0}, {5, 20, 30}} {
			t.Run(fmt.Sprintf("%+v", tc), func(t *testing.T) {
				n := tc.rows * tc.cols
				e := newKEnv(t, 2*n, 0, 0)
				in := ktRand(rand.New(rand.NewSource(int64(n))), n, 3)
				copy(e.Act, in)
				for i := n; i < 2*n; i++ {
					e.Act[i] = 99
				}
				const scale = 0.37
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
					return p.SoftmaxRowsCausal(0, uint64(n), tc.rows, tc.cols, tc.off, scale)
				})
				for r := 0; r < tc.rows; r++ {
					vis := min(tc.cols, tc.off+r+1)
					want := softmaxRefRow(in[r*tc.cols:(r+1)*tc.cols], scale, vis)
					ktClose(t, want, e.Act[n+r*tc.cols:n+(r+1)*tc.cols], 1e-6, 1e-5, "causal row")
				}
			})
		}
	})
	t.Run("fully masked causal rows", func(t *testing.T) {
		in := ktRand(rand.New(rand.NewSource(1)), 4*8, 3)
		out := make([]float32, len(in))
		for i := range out {
			out[i] = 7
		}
		require.NoError(t, callKernel(t, "softmax_causal_kernel", [3]uint32{4, 1, 1}, [3]uint32{32, 1, 1},
			f32Ptr(in), f32Ptr(out), int32(4), int32(8), float32(1), int32(-2)))
		for r := 0; r < 4; r++ {
			vis := max(0, -2+r+1)
			want := softmaxRefRow(in[r*8:(r+1)*8], 1, vis)
			if vis == 0 {
				want = make([]float64, 8)
			}
			ktClose(t, want, out[r*8:(r+1)*8], 1e-6, 1e-5, "masked row")
		}
	})
	g := [3]uint32{1, 1, 1}
	run := func(t *testing.T, name string, in []float32, rows, cols int, scale float32, extra ...any) []float32 {
		t.Helper()
		out := f32Ptr(make([]float32, len(in)))
		args := append([]any{f32Ptr(in), out, int32(rows), int32(cols), scale}, extra...)
		require.NoError(t, callKernel(t, name, g, g, args...))
		return toFloat32Slice(out)
	}
	t.Run("rows sum to one", func(t *testing.T) {
		got := run(t, "softmax_kernel", []float32{1, 2, 3, -1, 0, 1}, 2, 3, 1)
		assert.InDelta(t, 1.0, float64(got[0]+got[1]+got[2]), 1e-5)
		assert.InDelta(t, 1.0, float64(got[3]+got[4]+got[5]), 1e-5)
		assert.Greater(t, got[2], got[1])
	})
	t.Run("scale zero gives a uniform distribution", func(t *testing.T) {
		got := run(t, "softmax_kernel", []float32{1, 5, 9, 2}, 1, 4, 0)
		for _, v := range got {
			assert.InDelta(t, 0.25, float64(v), 1e-6)
		}
	})
	t.Run("negative scale reverses the ordering", func(t *testing.T) {
		got := run(t, "softmax_kernel", []float32{1, 2}, 1, 2, -1)
		assert.Greater(t, got[0], got[1])
	})
	t.Run("large logits do not overflow", func(t *testing.T) {
		got := run(t, "softmax_kernel", []float32{1000, 1000}, 1, 2, 1)
		assert.InDelta(t, 0.5, float64(got[0]), 1e-6)
	})
	t.Run("causal rows mask future columns", func(t *testing.T) {
		got := run(t, "softmax_causal_kernel", []float32{1, 1, 1, 1, 1, 1, 1, 1, 1}, 3, 3, 1, int32(0))
		assert.InDelta(t, 1.0, float64(got[0]), 1e-6)
		assert.Equal(t, float32(0), got[1])
		assert.InDelta(t, 0.5, float64(got[3]), 1e-6)
		assert.Equal(t, float32(0), got[5])
		assert.InDelta(t, 1.0/3.0, float64(got[8]), 1e-6)
	})
	t.Run("row offset shifts the visible window", func(t *testing.T) {
		got := run(t, "softmax_causal_kernel", []float32{1, 1, 1, 1}, 1, 4, 1, int32(2))
		assert.InDelta(t, 1.0/3.0, float64(got[0]), 1e-6)
		assert.Equal(t, float32(0), got[3])
	})
	t.Run("negative offset hides the whole row", func(t *testing.T) {
		got := run(t, "softmax_causal_kernel", []float32{1, 2}, 1, 2, 1, int32(-5))
		assert.Equal(t, []float32{0, 0}, got)
	})
	t.Run("short buffers and missing arguments fail", func(t *testing.T) {
		err := callKernel(t, "softmax_kernel", g, g, f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 4)), int32(2), int32(2), float32(1))
		assert.Error(t, err)
		assert.Error(t, callKernel(t, "softmax_kernel", g, g, f32Ptr(make([]float32, 1))))
	})
	t.Run("zero columns is a no-op", func(t *testing.T) {
		out := f32Ptr([]float32{7})
		require.NoError(t, callKernel(t, "softmax_kernel", g, g, f32Ptr([]float32{1}), out, int32(1), int32(0), float32(1)))
		assert.Equal(t, []float32{7}, toFloat32Slice(out))
	})

}
