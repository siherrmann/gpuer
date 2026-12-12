package math

import (
	"errors"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/siherrmann/gpuer/platform/cpu"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestKargs_fail(t *testing.T) {
	t.Run("first error sticks", func(t *testing.T) {
		a := newArgs()
		first, second := errors.New("first"), errors.New("second")
		a.fail(first)
		a.fail(second)
		assert.Same(t, first, a.err)
	})
	t.Run("nil error does not poison later errors", func(t *testing.T) {
		a := newArgs()
		a.fail(nil)
		assert.NoError(t, a.err)
		boom := errors.New("boom")
		a.fail(boom)
		assert.Same(t, boom, a.err)
	})

}

func TestKargs_has(t *testing.T) {
	buf := cpu.WrapBytes(make([]byte, 8))
	cases := []struct {
		name string
		args []any
		idx  int
		want bool
	}{
		{"valid buffer", []any{buf}, 0, true},
		{"negative index", []any{buf}, -1, false},
		{"index past the end", []any{buf}, 1, false},
		{"nil argument", []any{nil}, 0, false},
		{"scalar argument", []any{int32(3)}, 0, false},
		{"empty buffer", []any{cpu.WrapBytes(nil)}, 0, false},
		{"typed nil buffer", []any{(*cpu.DevicePtr)(nil)}, 0, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			assert.Equal(t, c.want, newArgs(c.args...).has(c.idx))
		})
	}

}

func TestKargs_bytes(t *testing.T) {
	t.Run("returns the buffer contents", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes([]byte{1, 2, 3}))
		assert.Equal(t, []byte{1, 2, 3}, a.bytes(0))
		assert.NoError(t, a.err)
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, a.bytes(0))
		assert.ErrorContains(t, a.err, "argument 0 missing")
	})
	t.Run("scalar where a buffer is expected records an error", func(t *testing.T) {
		a := newArgs(float32(1))
		assert.Nil(t, a.bytes(0))
		assert.ErrorContains(t, a.err, "want a cpu buffer")
	})
	t.Run("nil argument yields nil without error", func(t *testing.T) {
		a := newArgs(nil)
		assert.Nil(t, a.bytes(0))
		assert.NoError(t, a.err)
	})
	t.Run("empty buffer yields nil", func(t *testing.T) {
		a := newArgs(cpu.WrapBytes(nil))
		assert.Nil(t, a.bytes(0))
		assert.NoError(t, a.err)
	})
	t.Run("view is clamped to the pointer size", func(t *testing.T) {
		p := cpu.WrapBytes([]byte{1, 2, 3, 4, 5, 6, 7, 8}).Offset(0, 4).(*cpu.DevicePtr)
		a := newArgs(p)
		assert.Len(t, a.bytes(0), 4)
	})

}

func TestKargs_f32(t *testing.T) {
	t.Run("views the buffer as floats", func(t *testing.T) {
		a := newArgs(devF([]float32{1.5, -2}))
		assert.Equal(t, []float32{1.5, -2}, a.f32(0))
	})
	t.Run("buffers under four bytes yield nil", func(t *testing.T) {
		assert.Nil(t, newArgs(cpu.WrapBytes([]byte{1, 2, 3})).f32(0))
	})
	t.Run("bad index records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, a.f32(2))
		assert.Error(t, a.err)
	})

}

func TestKargs_i32(t *testing.T) {
	t.Run("views the buffer as int32", func(t *testing.T) {
		a := newArgs(devI([]int32{-7, 9}))
		assert.Equal(t, []int32{-7, 9}, a.i32(0))
	})
	t.Run("buffers under four bytes yield nil", func(t *testing.T) {
		assert.Nil(t, newArgs(cpu.WrapBytes([]byte{1})).i32(0))
	})
	t.Run("bad index records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, a.i32(0))
		assert.Error(t, a.err)
	})

}

func TestKargs_u32(t *testing.T) {
	t.Run("views the buffer as uint32", func(t *testing.T) {
		words := []uint32{1, 0xFFFFFFFF}
		a := newArgs(cpu.WrapBytes(unsafe.Slice((*byte)(unsafe.Pointer(&words[0])), 8)))
		assert.Equal(t, words, a.u32(0))
	})
	t.Run("buffers under four bytes yield nil", func(t *testing.T) {
		assert.Nil(t, newArgs(cpu.WrapBytes([]byte{1, 2})).u32(0))
	})
	t.Run("bad index records an error", func(t *testing.T) {
		a := newArgs()
		assert.Nil(t, a.u32(0))
		assert.Error(t, a.err)
	})

}

func TestKargs_n(t *testing.T) {
	t.Run("reads int32 and int scalars", func(t *testing.T) {
		a := newArgs(int32(-4), 9)
		assert.Equal(t, -4, a.n(0))
		assert.Equal(t, 9, a.n(1))
		assert.NoError(t, a.err)
	})
	t.Run("reads a scalar from a four byte buffer", func(t *testing.T) {
		a := newArgs(i32Ptr([]int32{12}))
		assert.Equal(t, 12, a.n(0))
	})
	t.Run("missing argument records an error and returns zero", func(t *testing.T) {
		a := newArgs()
		assert.Equal(t, 0, a.n(3))
		assert.ErrorContains(t, a.err, "scalar argument 3 missing")
	})
	t.Run("unsupported type records an error", func(t *testing.T) {
		a := newArgs("x")
		assert.Equal(t, 0, a.n(0))
		assert.ErrorContains(t, a.err, "want a scalar")
	})

}

func TestKargs_un(t *testing.T) {
	t.Run("reads uint32 and negative int32 words", func(t *testing.T) {
		a := newArgs(uint32(7), int32(-1))
		assert.Equal(t, uint32(7), a.un(0))
		assert.Equal(t, uint32(0xFFFFFFFF), a.un(1))
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Equal(t, uint32(0), a.un(0))
		assert.Error(t, a.err)
	})

}

func TestKargs_fl(t *testing.T) {
	t.Run("reads float scalars", func(t *testing.T) {
		a := newArgs(float32(2.5))
		assert.Equal(t, float32(2.5), a.fl(0))
		assert.NoError(t, a.err)
	})
	t.Run("reads a float from a four byte buffer", func(t *testing.T) {
		a := newArgs(devF([]float32{-0.25}))
		assert.Equal(t, float32(-0.25), a.fl(0))
	})
	t.Run("missing argument records an error", func(t *testing.T) {
		a := newArgs()
		assert.Equal(t, float32(0), a.fl(0))
		assert.Error(t, a.err)
	})

}

func TestRegKernel(t *testing.T) {
	call := func(name string, args ...any) error {
		fn, ok := cpu.LookupKernel(name)
		require.True(t, ok, "kernel %s not registered", name)
		return fn(&cpu.KernelCall{Name: name, Args: args})
	}
	t.Run("registers a runnable kernel", func(t *testing.T) {
		ran := false
		regKernel("test_regkernel_ok", func(a *kargs) error { ran = true; return nil })
		require.NoError(t, call("test_regkernel_ok"))
		assert.True(t, ran)
	})
	t.Run("kernel error is returned", func(t *testing.T) {
		boom := errors.New("boom")
		regKernel("test_regkernel_err", func(a *kargs) error { return boom })
		assert.ErrorIs(t, call("test_regkernel_err"), boom)
	})
	t.Run("accumulated argument error is returned", func(t *testing.T) {
		regKernel("test_regkernel_args", func(a *kargs) error { a.n(0); return nil })
		assert.ErrorContains(t, call("test_regkernel_args"), "missing")
	})
	t.Run("panic is recovered into an error", func(t *testing.T) {
		regKernel("test_regkernel_panic", func(a *kargs) error { panic("kaboom") })
		err := call("test_regkernel_panic")
		require.Error(t, err)
		assert.ErrorContains(t, err, "test_regkernel_panic panicked")
		assert.ErrorContains(t, err, "kaboom")
	})
	t.Run("kernel sees the call arguments", func(t *testing.T) {
		var got int
		regKernel("test_regkernel_arg", func(a *kargs) error { got = a.n(0); return nil })
		require.NoError(t, call("test_regkernel_arg", int32(42)))
		assert.Equal(t, 42, got)
	})

}

// BenchmarkRegKernel measures the kernels registered through regKernel at the
// shapes a decode step uses (hidden 5120).
func BenchmarkRegKernel(b *testing.B) {
	r := rand.New(rand.NewSource(1))
	const hidden = 5120
	x, y, z := ktRand(r, hidden, 2), ktRand(r, hidden, 2), make([]float32, hidden)
	b.Run("residual_add/5120", func(b *testing.B) {
		benchKernel(b, "add_scaled_kernel", [3]uint32{5, 1, 1}, f32Ptr(x), f32Ptr(y), f32Ptr(z), uint32(hidden), float32(1))
	})
	b.Run("scale/5120", func(b *testing.B) {
		benchKernel(b, "scale_kernel", [3]uint32{5, 1, 1}, f32Ptr(x), f32Ptr(z), uint32(hidden), float32(0.5))
	})
}
