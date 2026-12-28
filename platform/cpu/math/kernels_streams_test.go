package math

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// streamRun runs a kernel of kernels_streams.go once.
func streamRun(t *testing.T, name backend.KernelName, args ...any) {
	t.Helper()
	require.NoError(t, callKernel(t, string(name), g1x1, g1x1, args...))
}

// kvWords is the state block of a pool of slots positions per head, stride floats and perSeq rows per sequence.
func kvWords(slots, stride, perSeq int) *cpu.DevicePtr {
	st := make([]uint32, 16)
	st[1], st[12], st[13] = uint32(slots), uint32(stride), uint32(perSeq)
	return u32Ptr(st)
}

// kvPlaneOf stores src (whole blocks of 32) as a KV plane of format quant ("" = fp32) and returns it with the values a
// kernel reads back.
func kvPlaneOf(quant string, src []float32) (*cpu.DevicePtr, []float32) {
	if quant == "" {
		return f32Ptr(src), src
	}
	bb := kvBlkBytes(quant)
	plane, back := make([]byte, len(src)/32*bb), make([]float32, len(src))
	for b := 0; b < len(src)/32; b++ {
		kvQuantBlock(quant, src[b*32:(b+1)*32], plane[b*bb:])
	}
	qsaPlane{q: plane, quant: quant, hd: len(src)}.read(0, back)
	return cpu.WrapBytes(plane), back
}

func TestNeedBufs(t *testing.T) {
	call := func(args ...any) *kargs { return &kargs{kc: &cpu.KernelCall{Name: "k", Args: args}} }

	t.Run("everything there", func(t *testing.T) {
		assert.NoError(t, needBufs(call(), "k", []int{1}, bufNeed{"x", 2, 2}))
	})
	t.Run("an argument error comes first", func(t *testing.T) {
		a := call()
		a.f32(0)
		assert.Error(t, needBufs(a, "k", nil))
	})
	t.Run("a dimension of zero", func(t *testing.T) {
		assert.ErrorContains(t, needBufs(call(), "k", []int{1, 0}), "non-positive")
	})
	t.Run("a short buffer is named", func(t *testing.T) {
		assert.ErrorContains(t, needBufs(call(), "k", nil, bufNeed{"x", 1, 2}), "x holds 1")
	})
}

func TestInvRMS(t *testing.T) {
	t.Run("one over the root mean square", func(t *testing.T) {
		assert.InDelta(t, 0.5, invRMS([]float32{2, -2}, 0), 1e-6)
		assert.InDelta(t, 2, invRMS([]float32{0, 0}, 0.25), 1e-6)
	})
}

func TestSquareReLU(t *testing.T) {
	t.Run("zero below zero, bounded above", func(t *testing.T) {
		assert.Zero(t, squareReLU(-3, 16))
		assert.InDelta(t, math.Pow(16*math.Tanh(0.25), 2), squareReLU(4, 16), 1e-5)
		assert.Equal(t, float32(256), squareReLU(1e6, 16))
	})
}

func TestClampedSquareReLU(t *testing.T) {
	t.Run("in place, up to n", func(t *testing.T) {
		x := []float32{-1, 1e6, 5}
		streamRun(t, backend.KERNEL_CLAMPED_SQUARE_RELU, f32Ptr(x), 2, float32(2))
		assert.Equal(t, []float32{0, 4, 5}, x)
	})
	t.Run("refuses a short buffer", func(t *testing.T) {
		assert.Error(t, callKernel(t, backend.KERNEL_CLAMPED_SQUARE_RELU, g1x1, g1x1, f32Ptr(make([]float32, 1)), 2, float32(2)))
	})
}

func TestStreamRead(t *testing.T) {
	t.Run("norm of the weighted sum", func(t *testing.T) {
		out := make([]float32, 2)
		streamRun(t, backend.KERNEL_STREAM_READ, f32Ptr([]float32{1, 2, 3, 0}), f32Ptr([]float32{3, 1}), f32Ptr([]float32{1, 2}), f32Ptr(out), 1, 2, 2, float32(0))
		assert.InDeltaSlice(t, []float32{1, 2}, out, 1e-6, "the sum is 6, 6")
	})
	t.Run("refuses a short norm", func(t *testing.T) {
		z := func(n int) *cpu.DevicePtr { return f32Ptr(make([]float32, n)) }
		assert.ErrorContains(t, callKernel(t, backend.KERNEL_STREAM_READ, g1x1, g1x1, z(4), z(2), z(1), z(2), 1, 2, 2, float32(0)), "norm")
	})
}

func TestStreamWrite(t *testing.T) {
	t.Run("mixes the old streams", func(t *testing.T) {
		res := []float32{1, 10}
		streamRun(t, backend.KERNEL_STREAM_WRITE, f32Ptr(res), f32Ptr([]float32{1, 2, 3, 4}), f32Ptr([]float32{1, -1}), f32Ptr([]float32{100}), 1, 2, 1)
		assert.Equal(t, []float32{121, -57}, res)
	})
	t.Run("refuses a short mixing matrix", func(t *testing.T) {
		z := func(n int) *cpu.DevicePtr { return f32Ptr(make([]float32, n)) }
		assert.ErrorContains(t, callKernel(t, backend.KERNEL_STREAM_WRITE, g1x1, g1x1, z(2), z(3), z(2), z(1), 1, 2, 1), "mix")
	})
}

func TestUnitInto(t *testing.T) {
	t.Run("unit length, zero stays zero", func(t *testing.T) {
		dst := make([]float32, 2)
		unitInto(dst, []float32{30, 40})
		assert.InDeltaSlice(t, []float32{0.6, 0.8}, dst, 1e-6)
		unitInto(dst, []float32{0, 0})
		assert.Equal(t, []float32{0, 0}, dst)
	})
}

func TestDeltaProduct(t *testing.T) {
	const key, value = program.DELTA_PRODUCT_KEY, program.DELTA_PRODUCT_VALUE
	// One head, one update: query and key on the first axis, the value is 2 everywhere, the update rate and gate are open.
	mixed, ctrl, ones := make([]float32, 2*key+value), make([]float32, 1+1+value), make([]float32, value)
	mixed[0], mixed[key], ctrl[1] = 5, 7, 100
	for i := range ones {
		mixed[2*key+i], ctrl[2+i], ones[i] = 2, 1, 1
	}
	run := func(t *testing.T, state, out []float32, pos ...int32) {
		var m, c []float32
		for range pos {
			m, c = append(m, mixed...), append(c, ctrl...)
		}
		streamRun(t, backend.KERNEL_DELTA_PRODUCT, f32Ptr(state), f32Ptr(m), f32Ptr(c), f32Ptr([]float32{0}), f32Ptr([]float32{-1}), f32Ptr(ones), f32Ptr(out),
			i32Ptr(pos), len(pos), 1, 1, 1, float32(0), float32(0))
	}

	t.Run("an open update writes the value under the key", func(t *testing.T) {
		state, out := make([]float32, key*value), make([]float32, value)
		state[value] = 4 // another key only decays, by exp(-softplus(0)) = 1/2
		run(t, state, out, 0)
		assert.InDelta(t, 2, state[0], 1e-5)
		assert.InDelta(t, 2, state[value], 1e-5)
		assert.InDeltaSlice(t, ones, out, 1e-5)
	})
	t.Run("padding leaves the state alone and gives zeros", func(t *testing.T) {
		state, out := make([]float32, key*value), append([]float32{}, ones...)
		run(t, state, out, -1)
		assert.Equal(t, make([]float32, key*value), state)
		assert.Equal(t, make([]float32, value), out)
	})
	t.Run("a repeated position runs once", func(t *testing.T) {
		once, twice, out1, out2 := make([]float32, key*value), make([]float32, key*value), make([]float32, value), make([]float32, 2*value)
		once[value], twice[value] = 4, 4
		run(t, once, out1, 3)
		run(t, twice, out2, 3, 3)
		assert.Equal(t, once, twice)
		assert.Equal(t, append(out1, out1...), out2)
	})
	t.Run("refuses a short state", func(t *testing.T) {
		z := func(n int) *cpu.DevicePtr { return f32Ptr(make([]float32, n)) }
		err := callKernel(t, backend.KERNEL_DELTA_PRODUCT, g1x1, g1x1, z(1), f32Ptr(mixed), f32Ptr(ctrl), z(1), z(1), f32Ptr(ones), z(value), i32Ptr([]int32{0}),
			1, 1, 1, 1, float32(0), float32(0))
		assert.ErrorContains(t, err, "state")
	})
}

func TestKvSeqBase(t *testing.T) {
	a := &kargs{kc: &cpu.KernelCall{Args: []any{kvWords(4, 100, 1), kvWords(4, 0, 1)}}}

	t.Run("the state block says how far sequences lie apart", func(t *testing.T) {
		assert.Equal(t, 200, kvSeqBase(a, 0, 2, 7))
	})
	t.Run("without it they are as far apart as one is long", func(t *testing.T) {
		assert.Equal(t, 14, kvSeqBase(a, 1, 2, 7))
	})
}

func TestTokenSelect(t *testing.T) {
	const d, slots = 32, 8
	// Every key lies on the first axis, sequence 1 starts at position 8.
	src := make([]float32, 2*slots*d)
	for p, v := range []float32{1, 3, -5, 2, 3, 0, 9, 0, 0, 0, 0, 8} {
		src[p*d] = v
	}
	sel := func(t *testing.T, quant string, q, w float32, pos int32) uint32 {
		index, _ := kvPlaneOf(quant, src)
		query, mask := make([]float32, d), []uint32{77}
		query[0] = q
		streamRun(t, backend.TokenSelectKernel(quant), f32Ptr(query), f32Ptr([]float32{w}), index, f32Ptr(make([]float32, slots)), u32Ptr(mask), kvWords(slots, slots*d, 1),
			i32Ptr([]int32{pos}), 0, 1, 1, d, 2, slots)
		return mask[0]
	}
	for _, quant := range []string{"", "q8_0", "q4_1"} {
		t.Run("all visible tokens while there are few "+quant, func(t *testing.T) {
			assert.Equal(t, uint32(0b11), sel(t, quant, 1, 1, 1))
			assert.Zero(t, sel(t, quant, 1, 1, -1))
		})
		t.Run("the best of the visible ones, the first of equals "+quant, func(t *testing.T) {
			assert.Equal(t, uint32(0b1010), sel(t, quant, 1, 1, 3))
			assert.Equal(t, uint32(0b10010), sel(t, quant, 1, 1, 5))
		})
		t.Run("a negative head weight turns the order "+quant, func(t *testing.T) {
			assert.Equal(t, uint32(0b0100|0b100000), sel(t, quant, 1, -1, 5))
		})
	}
	t.Run("a later launch starts at its first row, in its own sequence", func(t *testing.T) {
		query, mask := make([]float32, 2*d), []uint32{9, 9}
		query[0], query[d] = 1, 1
		streamRun(t, backend.KERNEL_TOKEN_SELECT, f32Ptr(query), f32Ptr([]float32{1, 1}), f32Ptr(src), f32Ptr(make([]float32, slots)), u32Ptr(mask),
			kvWords(slots, slots*d, 1), i32Ptr([]int32{0, 3}), 1, 1, 1, d, 1, slots)
		assert.Equal(t, []uint32{9, 0b1000}, mask, "position 3 of sequence 1 holds 8")
	})
	t.Run("refuses a short index", func(t *testing.T) {
		err := callKernel(t, backend.KERNEL_TOKEN_SELECT, g1x1, g1x1, f32Ptr(make([]float32, d)), f32Ptr([]float32{1}), f32Ptr(src[:d]), f32Ptr(make([]float32, slots)),
			u32Ptr([]uint32{0}), kvWords(slots, 0, 1), i32Ptr([]int32{0}), 0, 1, 1, d, 1, slots)
		assert.ErrorContains(t, err, "index keys")
	})
}

func TestFlashAttentionMasked(t *testing.T) {
	const rows, heads, kv, d, slots = 3, 4, 2, 32, 40
	stride := kv*slots*d + 64
	q, kSrc, vSrc := kaRand(1, rows*heads*d, -1, 1), kaRand(2, rows*stride, -1, 1), kaRand(3, rows*stride, -1, 1)
	pos := []int32{37, -1, 12}
	mask := []uint32{0x80000005, 0x3F, ^uint32(0), ^uint32(0), 0x1409, 0xFF}
	const scale = 0.3
	for _, quant := range []string{"", "q8_0", "q4_1"} {
		t.Run("softmax over the marked positions "+quant, func(t *testing.T) {
			kp, k := kvPlaneOf(quant, kSrc)
			vp, v := kvPlaneOf(quant, vSrc)
			out := kaRand(4, rows*heads*d, -1, 1)
			streamRun(t, backend.FlashAttentionMaskedKernel(quant), f32Ptr(q), kp, vp, u32Ptr(mask), f32Ptr(out), kvWords(slots, stride, 1), i32Ptr(pos),
				rows, heads, kv, d, slots, float32(scale))
			want := make([]float32, len(out))
			for g := range rows * heads {
				r, h := g/heads, g%heads
				base := r*stride + h/(heads/kv)*slots*d
				var sum float64
				acc := make([]float64, d)
				for p := 0; p <= int(pos[r]); p++ {
					if mask[r*2+p/32]>>(p%32)&1 == 0 {
						continue
					}
					e := math.Exp(scale * float64(dotF32(q[g*d:(g+1)*d], k[base+p*d:][:d])))
					sum += e
					for c := range acc {
						acc[c] += e * float64(v[base+p*d+c])
					}
				}
				for c := range acc {
					if sum > 0 {
						want[g*d+c] = float32(acc[c] / sum)
					}
				}
			}
			assert.InDeltaSlice(t, want, out, 1e-5)
		})
	}
	t.Run("refuses a short cache", func(t *testing.T) {
		err := callKernel(t, backend.KERNEL_FLASH_ATTENTION_MASKED, g1x1, g1x1, f32Ptr(q), f32Ptr(kSrc[:d]), f32Ptr(vSrc), u32Ptr(mask), f32Ptr(make([]float32, len(q))),
			kvWords(slots, stride, 1), i32Ptr(pos), rows, heads, kv, d, slots, float32(scale))
		assert.ErrorContains(t, err, "K cache")
	})
}
