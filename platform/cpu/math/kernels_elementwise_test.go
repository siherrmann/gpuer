package math

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func BenchmarkRegBinary(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	const hidden, ffn = 5120, 17408
	x, y, z := ktRand(r, ffn, 2), ktRand(r, ffn, 2), make([]float32, ffn)
	b.Run("swiglu/17408", func(b *testing.B) {
		benchKernel(b, "swiglu_kernel", [3]uint32{17, 1, 1}, f32Ptr(x), f32Ptr(y), f32Ptr(z), uint32(ffn))
	})
	b.Run("mul/5120", func(b *testing.B) {
		benchKernel(b, "mul_kernel", [3]uint32{5, 1, 1}, f32Ptr(x[:hidden]), f32Ptr(y[:hidden]), f32Ptr(z[:hidden]), uint32(hidden))
	})
}

func BenchmarkRegUnary(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	const hidden, ffn = 5120, 17408
	x, z := ktRand(r, ffn, 2), make([]float32, ffn)
	b.Run("silu/17408", func(b *testing.B) {
		benchKernel(b, "silu_kernel", [3]uint32{17, 1, 1}, f32Ptr(x), f32Ptr(z), uint32(ffn))
	})
	b.Run("sigmoid/5120", func(b *testing.B) {
		benchKernel(b, "sigmoid_kernel", [3]uint32{5, 1, 1}, f32Ptr(x[:hidden]), f32Ptr(z[:hidden]), uint32(hidden))
	})
}

func TestF32N(t *testing.T) {
	t.Run("residual add kernel via a compiled program", func(t *testing.T) {
		const dim = 5000
		e := newKEnv(t, 3*dim, 0, 0)
		r := rand.New(rand.NewSource(1))
		a, b := randFloats(r, dim, 1), randFloats(r, dim, 1)
		copy(e.Act[0:], a)
		copy(e.Act[dim:], b)
		e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder {
			return p.ResidualAdd(0, dim, 2*dim, dim, 0.5)
		})
		for i := 0; i < dim; i++ {
			require.InDelta(t, a[i]+0.5*b[i], e.Act[2*dim+i], 1e-6)
		}
	})
	t.Run("bias add kernel via a compiled program", func(t *testing.T) {
		for _, rows := range []int{1, 5, 300} {
			for _, cols := range []int{4, 17, 128} {
				e := newKEnv(t, 2*rows*cols, rows*4*cols+cols*4+64, 0)
				r := rand.New(rand.NewSource(int64(rows * cols)))
				in, bias := ktRand(r, rows*cols, 2), ktRand(r, cols, 2)
				copy(e.Act, in)
				ktPutW(e, 64, bias)
				outOff := uint64(rows * cols)
				e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder { return p.AddBias(0, 64, outOff, rows, cols) })
				want := make([]float64, rows*cols)
				for i := range want {
					want[i] = float64(in[i]) + float64(bias[i%cols])
				}
				ktClose(t, want, e.Act[outOff:outOff+uint64(rows*cols)], 1e-6, 1e-6, "bias_add")
			}
		}
	})
	t.Run("scale clamp and add and scale kernels called directly", func(t *testing.T) {
		const n = 9000
		r := rand.New(rand.NewSource(7))
		x, y := ktRand(r, n, 6), ktRand(r, n, 6)
		y[3], y[100] = 0, 0
		out := make([]float32, n)
		grid := [3]uint32{uint32((n + 255) / 256), 1, 1}
		blk := [3]uint32{256, 1, 1}

		check := func(name string, ref func(i int) float64, atol, rtol float64, args ...any) {
			t.Helper()
			for i := range out {
				out[i] = -12345
			}
			require.NoError(t, callKernel(t, name, grid, blk, args...))
			want := make([]float64, n)
			for i := range want {
				want[i] = ref(i)
			}
			ktClose(t, want, out, atol, rtol, name)
		}
		X, Y, O := f32Ptr(x), f32Ptr(y), f32Ptr(out)
		check("add_and_scale_kernel", func(i int) float64 { return (float64(x[i]) + float64(y[i])) * 0.5 }, 1e-6, 1e-6, X, Y, O, float32(0.5), int32(n))
		check("relu_kernel", func(i int) float64 { return math.Max(0, float64(x[i])) }, 0, 0, X, O, int32(n))
		check("exp_kernel", func(i int) float64 { return math.Exp(float64(x[i])) }, 1e-6, 2e-7, X, O, int32(n))
		check("gelu_tanh_kernel", func(i int) float64 { return geluTanhRef(float64(x[i])) }, 1e-6, 1e-5, X, O, int32(n))
		check("gelu_kernel", func(i int) float64 { return geluErfRef(float64(x[i])) }, 1e-6, 1e-5, X, O, int32(n))
		check("clamp_kernel", func(i int) float64 { return math.Max(-2, math.Min(3, float64(x[i]))) }, 0, 0, X, O, float32(-2), float32(3), int32(n))
		check("log_epsilon_kernel", func(i int) float64 { return math.Log(float64(x[i]) + 7) }, 1e-6, 2e-7, X, O, int32(n), float32(7))
		check("scale_kernel", func(i int) float64 { return float64(x[i]) * 1.5 }, 1e-6, 1e-6, X, O, int32(n), float32(1.5))

	})
	t.Run("views the first n floats", func(t *testing.T) {
		a := newArgs(devF([]float32{1, 2, 3}))
		assert.Equal(t, []float32{1, 2}, f32N(a, 0, 2))
		assert.NoError(t, a.err)
	})
	t.Run("non-positive n yields nil without an error", func(t *testing.T) {
		a := newArgs(devF([]float32{1}))
		assert.Nil(t, f32N(a, 0, 0))
		assert.Nil(t, f32N(a, 0, -3))
		assert.NoError(t, a.err)
	})
	t.Run("allocation shorter than n records an error", func(t *testing.T) {
		a := newArgs(devF([]float32{1, 2}))
		assert.Nil(t, f32N(a, 0, 5))
		assert.ErrorContains(t, a.err, "holds 2 floats, need 5")
	})
	t.Run("nil argument records an error", func(t *testing.T) {
		a := newArgs(nil)
		assert.Nil(t, f32N(a, 0, 1))
		assert.ErrorContains(t, a.err, "is nil")
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, f32N(a, 4, 1))
		assert.Error(t, a.err)
	})
	t.Run("the view size is ignored in favour of the allocation", func(t *testing.T) {
		p := cpu.WrapBytes(float32Bytes([]float32{1, 2, 3, 4})).Offset(0, 4).(*cpu.DevicePtr)
		a := newArgs(p)
		assert.Equal(t, []float32{1, 2, 3}, f32N(a, 0, 3))
	})
	t.Run("scale kernel multiplies", func(t *testing.T) {
		out := f32Ptr(make([]float32, 3))
		require.NoError(t, callKernel(t, "scale_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr([]float32{1, 2, 3}), out, int32(3), float32(-2)))
		assert.Equal(t, []float32{-2, -4, -6}, toFloat32Slice(out))
	})
	t.Run("kernels report short buffers", func(t *testing.T) {
		err := callKernel(t, "scale_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 4)), int32(4), float32(1))
		assert.ErrorContains(t, err, "scale_kernel")
	})
	t.Run("negative element counts are treated as zero", func(t *testing.T) {
		out := f32Ptr([]float32{7})
		require.NoError(t, callKernel(t, "scale_kernel", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr([]float32{1}), out, int32(-5), float32(2)))
		assert.Equal(t, []float32{7}, toFloat32Slice(out))
	})

}

func TestRegUnary(t *testing.T) {
	t.Run("unary kernels via a compiled program", func(t *testing.T) {
		type tc struct {
			name  string
			emit  func(p *program.ProgramBuilder, in, out uint64, n int) *program.ProgramBuilder
			ref   func(float64) float64
			scale float32
			atol  float64
			rtol  float64
		}
		cases := []tc{
			{"silu", func(p *program.ProgramBuilder, in, out uint64, n int) *program.ProgramBuilder {
				return p.SiLU(in, out, n)
			}, siluRef, 8, 1e-6, 1e-5},
			{"sigmoid", func(p *program.ProgramBuilder, in, out uint64, n int) *program.ProgramBuilder {
				return p.Sigmoid(in, out, n)
			}, sigmoidRef, 8, 1e-6, 1e-5},
			{"gelu_erf", func(p *program.ProgramBuilder, in, out uint64, n int) *program.ProgramBuilder {
				return p.GELU(in, out, n)
			}, geluErfRef, 6, 1e-6, 1e-5},
			{"quick_gelu", func(p *program.ProgramBuilder, in, out uint64, n int) *program.ProgramBuilder {
				return p.QuickGELUPlain(in, out, n)
			}, func(x float64) float64 { return x / (1 + math.Exp(-1.702*x)) }, 6, 1e-6, 1e-5},
			{"scale", func(p *program.ProgramBuilder, in, out uint64, n int) *program.ProgramBuilder {
				return p.Scale(in, out, n, 0.37)
			}, func(x float64) float64 { return float64(float32(x) * 0.37) }, 4, 1e-6, 1e-6},
			{"clamp", func(p *program.ProgramBuilder, in, out uint64, n int) *program.ProgramBuilder {
				return p.Clamp(in, out, n, -1.5, 2.25)
			}, func(x float64) float64 { return math.Max(-1.5, math.Min(2.25, x)) }, 6, 0, 0},
		}
		for _, c := range cases {
			for _, n := range []int{1, 7, 1000, 5001, 17408} {
				for _, inPlace := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s/n=%d/inplace=%v", c.name, n, inPlace), func(t *testing.T) {
						e := newKEnv(t, 2*n, 0, 0)
						in := ktRand(rand.New(rand.NewSource(int64(n))), n, c.scale)
						copy(e.Act, in)
						outOff := uint64(n)
						if inPlace {
							outOff = 0
						}
						e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder { return c.emit(p, 0, outOff, n) })
						want := make([]float64, n)
						for i := range want {
							want[i] = c.ref(float64(in[i]))
						}
						ktClose(t, want, e.Act[outOff:outOff+uint64(n)], c.atol, c.rtol, c.name)
					})
				}
			}
		}
	})
	t.Run("every elementwise kernel is registered", func(t *testing.T) {
		for _, name := range []string{
			"add_scaled_kernel", "add_kernel", "mul_kernel",
			"scale_kernel", "add_and_scale_kernel", "bias_add_kernel", "clamp_kernel",
			"exp_kernel", "log_epsilon_kernel", "swiglu_kernel", "geglu_kernel", "gelu_kernel", "gelu_tanh_kernel", "silu_kernel",
			"sigmoid_kernel", "quick_gelu_kernel", "relu_kernel",
			"rmsnorm_kernel", "rmsnorm_add_kernel", "add_rmsnorm_kernel",
			"layernorm_kernel", "slice_kernel", "transpose_permute_kernel", "softmax_kernel", "softmax_causal_kernel",
			"groupnorm_kernel", "conv2d_kernel", "conv_transpose2d_kernel", "pool2d_kernel",
			"nearest_upsample2d_kernel", "cfg_guidance_kernel", "cfg_rescale_kernel", "concat_dual_emb_kernel",
			"bias_add_nchw_kernel", "euler_schedule_kernel",
		} {
			_, ok := cpu.LookupKernel(name)
			require.Truef(t, ok, "%s not registered", name)
		}
	})
	t.Run("registers a kernel that applies the body in parallel chunks", func(t *testing.T) {
		regUnary("test_unary_double", 16, func(dst, src []float32) {
			for i, v := range src {
				dst[i] = 2 * v
			}
		})
		const n = 5000
		in := make([]float32, n)
		for i := range in {
			in[i] = float32(i)
		}
		out := f32Ptr(make([]float32, n))
		require.NoError(t, callKernel(t, "test_unary_double", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(in), out, int32(n)))
		got := toFloat32Slice(out)
		for i := range got {
			require.Equal(t, 2*in[i], got[i], "index %d", i)
		}
	})
	t.Run("short buffers fail the call", func(t *testing.T) {
		regUnary("test_unary_noop", 16, func(dst, src []float32) {})
		err := callKernel(t, "test_unary_noop", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 8)), int32(8))
		assert.Error(t, err)
	})
	t.Run("negative n runs nothing", func(t *testing.T) {
		called := false
		regUnary("test_unary_neg", 16, func(dst, src []float32) { called = true })
		require.NoError(t, callKernel(t, "test_unary_neg", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 1)), int32(-1)))
		assert.False(t, called)
	})
	t.Run("missing count argument fails", func(t *testing.T) {
		regUnary("test_unary_missing", 16, func(dst, src []float32) {})
		err := callKernel(t, "test_unary_missing", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, f32Ptr(make([]float32, 1)), f32Ptr(make([]float32, 1)))
		assert.Error(t, err)
	})

}

func TestRegBinary(t *testing.T) {
	t.Run("binary kernels via a compiled program", func(t *testing.T) {
		type tc struct {
			name string
			emit func(p *program.ProgramBuilder, a, b, o uint64, n int) *program.ProgramBuilder
			ref  func(g, u float64) float64
			atol float64
			rtol float64
		}
		cases := []tc{
			{"swiglu", func(p *program.ProgramBuilder, a, b, o uint64, n int) *program.ProgramBuilder {
				return p.SwiGLU(a, b, o, n)
			},
				func(g, u float64) float64 { return u * siluRef(g) }, 1e-6, 1e-5},
			{"geglu_tanh", func(p *program.ProgramBuilder, a, b, o uint64, n int) *program.ProgramBuilder {
				return p.GeGLU(a, b, o, n)
			},
				func(g, u float64) float64 { return u * geluTanhRef(g) }, 1e-6, 1e-5},
			{"mul", func(p *program.ProgramBuilder, a, b, o uint64, n int) *program.ProgramBuilder {
				return p.ElementwiseMul(a, b, o, n)
			}, func(g, u float64) float64 { return g * u }, 1e-6, 1e-6},
			{"elementwise_add", func(p *program.ProgramBuilder, a, b, o uint64, n int) *program.ProgramBuilder {
				return p.ElementwiseAdd(a, b, o, n)
			}, func(g, u float64) float64 { return g + u }, 1e-6, 1e-6},
			{"residual_add_scaled", func(p *program.ProgramBuilder, a, b, o uint64, n int) *program.ProgramBuilder {
				return p.ResidualAdd(a, b, o, n, 0.75)
			}, func(g, u float64) float64 { return g + 0.75*u }, 1e-6, 1e-6},
		}
		for _, c := range cases {
			for _, n := range []int{3, 1000, 5001, 17408} {
				for _, alias := range []string{"none", "out=a", "out=b"} {
					t.Run(fmt.Sprintf("%s/n=%d/%s", c.name, n, alias), func(t *testing.T) {
						e := newKEnv(t, 3*n, 0, 0)
						r := rand.New(rand.NewSource(int64(n) + 3))
						a, b := ktRand(r, n, 5), ktRand(r, n, 3)
						copy(e.Act, a)
						copy(e.Act[n:], b)
						outOff := uint64(2 * n)
						switch alias {
						case "out=a":
							outOff = 0
						case "out=b":
							outOff = uint64(n)
						}
						e.run(func(p *program.ProgramBuilder) *program.ProgramBuilder { return c.emit(p, 0, uint64(n), outOff, n) })
						want := make([]float64, n)
						for i := range want {
							want[i] = c.ref(float64(a[i]), float64(b[i]))
						}
						ktClose(t, want, e.Act[outOff:outOff+uint64(n)], c.atol, c.rtol, c.name)
					})
				}
			}
		}
	})
	t.Run("registers a kernel that combines two inputs", func(t *testing.T) {
		regBinary("test_binary_sub", 16, func(dst, x, y []float32) {
			for i := range dst {
				dst[i] = x[i] - y[i]
			}
		})
		out := f32Ptr(make([]float32, 3))
		require.NoError(t, callKernel(t, "test_binary_sub", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1},
			f32Ptr([]float32{5, 6, 7}), f32Ptr([]float32{1, 2, 3}), out, int32(3)))
		assert.Equal(t, []float32{4, 4, 4}, toFloat32Slice(out))
	})
	t.Run("any short operand fails the call", func(t *testing.T) {
		regBinary("test_binary_noop", 16, func(dst, x, y []float32) {})
		ok, short := f32Ptr(make([]float32, 4)), f32Ptr(make([]float32, 1))
		for _, args := range [][]any{{short, ok, ok, int32(4)}, {ok, short, ok, int32(4)}, {ok, ok, short, int32(4)}} {
			assert.Error(t, callKernel(t, "test_binary_noop", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, args...))
		}
	})
	t.Run("negative n runs nothing", func(t *testing.T) {
		called := false
		regBinary("test_binary_neg", 16, func(dst, x, y []float32) { called = true })
		b := f32Ptr(make([]float32, 1))
		require.NoError(t, callKernel(t, "test_binary_neg", [3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, b, b, b, int32(-2)))
		assert.False(t, called)
	})

}

func TestExpNegBlock(t *testing.T) {
	t.Run("gated activations saturate for large inputs", func(t *testing.T) {
		gate := []float32{-50, -10.5, -10, -3, 0, 3, 10, 10.5, 50, 100}
		up := []float32{2, 2, 2, 2, 2, 2, 2, 2, 2, 2}
		out := make([]float32, len(gate))
		blk := [3]uint32{256, 1, 1}
		require.NoError(t, callKernel(t, "geglu_kernel", [3]uint32{1, 1, 1}, blk, f32Ptr(gate), f32Ptr(up), f32Ptr(out), uint32(len(gate))))
		want := make([]float64, len(gate))
		for i, g := range gate {
			want[i] = 2 * geluTanhRef(float64(g))
		}
		ktClose(t, want, out, 1e-6, 1e-5, "geglu saturation")
		require.NoError(t, callKernel(t, "swiglu_kernel", [3]uint32{1, 1, 1}, blk, f32Ptr(gate), f32Ptr(up), f32Ptr(out), uint32(len(gate))))
		for i, g := range gate {
			want[i] = 2 * siluRef(float64(g))
		}
		ktClose(t, want, out, 1e-6, 1e-5, "swiglu saturation")
	})
	t.Run("matches exp of the negated input", func(t *testing.T) {
		xs := []float32{-20, -5, -1, -0.1, 0, 0.1, 1, 5, 20, 80}
		e := make([]float32, len(xs))
		expNegBlock(e, xs)
		for i, x := range xs {
			want := math.Exp(-float64(x))
			assert.InDelta(t, want, float64(e[i]), 3e-6*math.Max(1, want), "x=%g", x)
		}
	})
	t.Run("large positive inputs underflow to zero", func(t *testing.T) {
		e := []float32{9, 9}
		expNegBlock(e, []float32{100, 1000})
		assert.Equal(t, []float32{0, 0}, e)
	})
	t.Run("large negative inputs stay finite", func(t *testing.T) {
		e := make([]float32, 1)
		expNegBlock(e, []float32{-500})
		assert.False(t, math.IsInf(float64(e[0]), 0))
		assert.False(t, math.IsNaN(float64(e[0])))
	})
	t.Run("only len(x) outputs are written", func(t *testing.T) {
		e := []float32{7, 7, 7}
		expNegBlock(e, []float32{0})
		assert.InDelta(t, 1.0, float64(e[0]), 1e-6)
		assert.Equal(t, []float32{7, 7}, e[1:])
	})
	t.Run("output shorter than input panics", func(t *testing.T) {
		assert.Panics(t, func() { expNegBlock(make([]float32, 1), make([]float32, 2)) })
	})
	t.Run("empty block is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { expNegBlock(nil, nil) })
	})

}

func TestF32Opt(t *testing.T) {
	t.Run("absent argument yields nil without an error", func(t *testing.T) {
		a := newArgs(nil)
		assert.Nil(t, f32Opt(a, 0, 4))
		assert.NoError(t, a.err)
		b := newArgs()
		assert.Nil(t, f32Opt(b, 3, 4))
		assert.NoError(t, b.err)
	})
	t.Run("empty buffer counts as absent", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes(nil))
		assert.Nil(t, f32Opt(a, 0, 4))
		assert.NoError(t, a.err)
	})
	t.Run("present argument is viewed like f32N", func(t *testing.T) {
		a := newArgs(devF([]float32{1, 2, 3}))
		assert.Equal(t, []float32{1, 2}, f32Opt(a, 0, 2))
	})
	t.Run("present but too short records an error", func(t *testing.T) {
		a := newArgs(devF([]float32{1}))
		assert.Nil(t, f32Opt(a, 0, 3))
		assert.Error(t, a.err)
	})

}

func TestNonNeg(t *testing.T) {
	cases := map[int]int{-100: 0, -1: 0, 0: 0, 1: 1, 42: 42}
	for in, want := range cases {
		t.Run(fmt.Sprint(in), func(t *testing.T) {
			assert.Equal(t, want, nonNeg(in))
		})
	}

}

func TestGeluTanhVal(t *testing.T) {
	t.Run("zero maps to zero", func(t *testing.T) {
		assert.Equal(t, float32(0), geluTanhVal(0))
	})
	t.Run("large inputs saturate to identity and zero", func(t *testing.T) {
		assert.Equal(t, float32(12), geluTanhVal(12))
		assert.Equal(t, float32(0), geluTanhVal(-12))
	})
	t.Run("matches the float64 reference", func(t *testing.T) {
		for x := -9.5; x <= 9.5; x += 0.37 {
			assert.InDelta(t, geluTanhRef(x), float64(geluTanhVal(float32(x))), 2e-5, "x=%g", x)
		}
	})
	t.Run("is not symmetric", func(t *testing.T) {
		assert.Greater(t, geluTanhVal(1), float32(0.8))
		assert.Less(t, geluTanhVal(-1), float32(0))
	})

}
