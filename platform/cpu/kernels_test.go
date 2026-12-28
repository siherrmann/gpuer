package cpu

import (
	"errors"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
)

func TestRegisterKernel(t *testing.T) {
	t.Run("registered kernel can be looked up", func(t *testing.T) {
		RegisterKernel("rk_basic", func(kc *KernelCall) error { return nil })
		fn, ok := LookupKernel("rk_basic")
		assert.True(t, ok)
		assert.NotNil(t, fn)
	})

	t.Run("re-registering replaces the implementation", func(t *testing.T) {
		RegisterKernel("rk_replace", func(kc *KernelCall) error { return errors.New("old") })
		RegisterKernel("rk_replace", func(kc *KernelCall) error { return errors.New("new") })
		fn, ok := LookupKernel("rk_replace")
		require.True(t, ok)
		assert.EqualError(t, fn(&KernelCall{}), "new")
	})

	t.Run("concurrent registration is safe", func(t *testing.T) {
		var wg sync.WaitGroup
		for i := 0; i < 16; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				RegisterKernel("rk_concurrent", func(kc *KernelCall) error { return nil })
			}()
		}
		wg.Wait()
		_, ok := LookupKernel("rk_concurrent")
		assert.True(t, ok)
	})
}

func TestLookupKernel(t *testing.T) {
	t.Run("known name", func(t *testing.T) {
		RegisterKernel("lk_known", func(kc *KernelCall) error { return errors.New("marker") })
		fn, ok := LookupKernel("lk_known")
		require.True(t, ok)
		assert.EqualError(t, fn(&KernelCall{}), "marker")
	})

	t.Run("unknown name", func(t *testing.T) {
		fn, ok := LookupKernel("lk_does_not_exist")
		assert.False(t, ok)
		assert.Nil(t, fn)
	})

	t.Run("empty name is not registered", func(t *testing.T) {
		_, ok := LookupKernel("")
		assert.False(t, ok)
	})
}

func TestKernelCall_Buf(t *testing.T) {
	p := WrapBytes(make([]byte, 4))

	t.Run("returns the buffer argument", func(t *testing.T) {
		kc := &KernelCall{Name: "k", Args: []any{p}}
		got, err := kc.Buf(0)
		require.NoError(t, err)
		assert.Same(t, p, got)
	})

	t.Run("nil argument gives nil without error", func(t *testing.T) {
		kc := &KernelCall{Name: "k", Args: []any{nil}}
		got, err := kc.Buf(0)
		assert.NoError(t, err)
		assert.Nil(t, got)
	})

	t.Run("out of range index", func(t *testing.T) {
		kc := &KernelCall{Name: "k", Args: []any{p}}
		for _, i := range []int{-1, 1} {
			_, err := kc.Buf(i)
			assert.ErrorContains(t, err, "missing")
		}
	})

	t.Run("wrong type names the kernel and type", func(t *testing.T) {
		kc := &KernelCall{Name: "mykern", Args: []any{int32(3)}}
		_, err := kc.Buf(0)
		assert.ErrorContains(t, err, "mykern")
		assert.ErrorContains(t, err, "int32")
	})
}

func TestKernelCall_scalarWord(t *testing.T) {
	t.Run("uint32", func(t *testing.T) {
		w, err := (&KernelCall{Args: []any{uint32(0xdeadbeef)}}).scalarWord(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(0xdeadbeef), w)
	})

	t.Run("int32 keeps the bit pattern", func(t *testing.T) {
		w, err := (&KernelCall{Args: []any{int32(-1)}}).scalarWord(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(0xffffffff), w)
	})

	t.Run("int is narrowed to 32 bits", func(t *testing.T) {
		w, err := (&KernelCall{Args: []any{int(-2)}}).scalarWord(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(0xfffffffe), w)
	})

	t.Run("float32 uses its IEEE bits", func(t *testing.T) {
		w, err := (&KernelCall{Args: []any{float32(1.0)}}).scalarWord(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(0x3f800000), w)
	})

	t.Run("bool", func(t *testing.T) {
		w, err := (&KernelCall{Args: []any{true, false}}).scalarWord(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(1), w)
		w, err = (&KernelCall{Args: []any{true, false}}).scalarWord(1)
		require.NoError(t, err)
		assert.Equal(t, uint32(0), w)
	})

	t.Run("buffer reads the first four bytes", func(t *testing.T) {
		buf := WrapBytes([]byte{1, 0, 0, 0, 9, 9})
		w, err := (&KernelCall{Args: []any{buf}}).scalarWord(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(1), w)
	})

	t.Run("buffer view respects its offset", func(t *testing.T) {
		view := WrapBytes([]byte{9, 9, 2, 0, 0, 0}).Offset(2, 4)
		w, err := (&KernelCall{Args: []any{view}}).scalarWord(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(2), w)
	})

	t.Run("short buffer is an error", func(t *testing.T) {
		_, err := (&KernelCall{Name: "k", Args: []any{WrapBytes([]byte{1, 2})}}).scalarWord(0)
		assert.ErrorContains(t, err, "2-byte buffer")
	})

	t.Run("missing index", func(t *testing.T) {
		kc := &KernelCall{Name: "k", Args: []any{uint32(1)}}
		for _, i := range []int{-1, 1} {
			_, err := kc.scalarWord(i)
			assert.ErrorContains(t, err, "missing")
		}
	})

	t.Run("unsupported types", func(t *testing.T) {
		for _, a := range []any{"str", int64(1), float64(1), nil} {
			_, err := (&KernelCall{Name: "k", Args: []any{a}}).scalarWord(0)
			assert.ErrorContains(t, err, "want a scalar")
		}
	})
}

func TestKernelCall_I32(t *testing.T) {
	t.Run("negative value", func(t *testing.T) {
		v, err := (&KernelCall{Args: []any{int32(-7)}}).I32(0)
		require.NoError(t, err)
		assert.Equal(t, int32(-7), v)
	})

	t.Run("from a constants buffer", func(t *testing.T) {
		buf := WrapBytes([]byte{0xfe, 0xff, 0xff, 0xff})
		v, err := (&KernelCall{Args: []any{buf}}).I32(0)
		require.NoError(t, err)
		assert.Equal(t, int32(-2), v)
	})

	t.Run("error is propagated", func(t *testing.T) {
		_, err := (&KernelCall{Args: nil}).I32(0)
		assert.Error(t, err)
	})
}

func TestKernelCall_U32(t *testing.T) {
	t.Run("value", func(t *testing.T) {
		v, err := (&KernelCall{Args: []any{uint32(42)}}).U32(0)
		require.NoError(t, err)
		assert.Equal(t, uint32(42), v)
	})

	t.Run("error is propagated", func(t *testing.T) {
		_, err := (&KernelCall{Args: []any{"x"}}).U32(0)
		assert.Error(t, err)
	})
}

func TestKernelCall_F32(t *testing.T) {
	t.Run("float value round trips", func(t *testing.T) {
		v, err := (&KernelCall{Args: []any{float32(-2.5)}}).F32(0)
		require.NoError(t, err)
		assert.Equal(t, float32(-2.5), v)
	})

	t.Run("from a constants buffer", func(t *testing.T) {
		buf := WrapBytes([]byte{0x00, 0x00, 0x80, 0x3f})
		v, err := (&KernelCall{Args: []any{buf}}).F32(0)
		require.NoError(t, err)
		assert.Equal(t, float32(1.0), v)
	})

	t.Run("error is propagated", func(t *testing.T) {
		_, err := (&KernelCall{}).F32(3)
		assert.Error(t, err)
	})
}

func TestFunction_Handle(t *testing.T) {
	t.Run("always zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), (&Function{name: "x"}).Handle())
	})
}

func TestFunction_Name(t *testing.T) {
	t.Run("returns the kernel name", func(t *testing.T) {
		assert.Equal(t, "rmsnorm", (&Function{name: "rmsnorm"}).Name())
	})

	t.Run("empty name", func(t *testing.T) {
		assert.Equal(t, "", (&Function{}).Name())
	})
}

func TestModule_Handle(t *testing.T) {
	t.Run("always zero", func(t *testing.T) {
		assert.Equal(t, uintptr(0), (&Module{}).Handle())
		assert.Equal(t, uintptr(0), (&Module{strict: true}).Handle())
	})
}

func TestKernelModule(t *testing.T) {
	t.Run("is strict", func(t *testing.T) {
		require.NotNil(t, KernelModule())
		assert.True(t, KernelModule().strict)
	})

	t.Run("is a shared singleton", func(t *testing.T) {
		assert.Same(t, KernelModule(), KernelModule())
	})
}

func TestDriver_GetFunction(t *testing.T) {
	d := NewDriver()
	RegisterKernel("gf_registered", func(kc *KernelCall) error { return nil })

	t.Run("registered kernel resolves with its implementation", func(t *testing.T) {
		fn, err := d.GetFunction(KernelModule(), "gf_registered")
		require.NoError(t, err)
		f, ok := fn.(*Function)
		require.True(t, ok)
		assert.Equal(t, "gf_registered", f.Name())
		assert.NotNil(t, f.fn)
	})

	t.Run("unknown kernel in strict module is unsupported", func(t *testing.T) {
		fn, err := d.GetFunction(KernelModule(), "gf_missing")
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
		assert.ErrorContains(t, err, "gf_missing")
		assert.Nil(t, fn)
	})

	t.Run("unknown kernel in lenient module gives a placeholder", func(t *testing.T) {
		mod, err := d.LoadModule(nil)
		require.NoError(t, err)
		fn, err := d.GetFunction(mod, "gf_missing")
		require.NoError(t, err)
		f := fn.(*Function)
		assert.Equal(t, "gf_missing", f.Name())
		assert.Nil(t, f.fn)
	})

	t.Run("nil module behaves leniently", func(t *testing.T) {
		fn, err := d.GetFunction(nil, "gf_missing")
		require.NoError(t, err)
		assert.Nil(t, fn.(*Function).fn)
	})

	t.Run("foreign module behaves leniently", func(t *testing.T) {
		fn, err := d.GetFunction(mocks.NewMockModule(t), "gf_missing")
		require.NoError(t, err)
		assert.Nil(t, fn.(*Function).fn)
	})

	t.Run("registered kernel resolves in lenient module too", func(t *testing.T) {
		mod, err := d.LoadModule(nil)
		require.NoError(t, err)
		fn, err := d.GetFunction(mod, "gf_registered")
		require.NoError(t, err)
		assert.NotNil(t, fn.(*Function).fn)
	})
}

func TestDriver_LaunchKernel(t *testing.T) {
	d := NewDriver()

	t.Run("passes name, shape and args to the kernel", func(t *testing.T) {
		var got *KernelCall
		fn := &Function{name: "lk_run", fn: func(kc *KernelCall) error { got = kc; return nil }}
		err := d.LaunchKernel(fn, 4, 3, 2, 32, 2, 1, 0, &Stream{}, int32(5), float32(1.5))
		require.NoError(t, err)
		require.NotNil(t, got)
		assert.Equal(t, "lk_run", got.Name)
		assert.Equal(t, [3]uint32{4, 3, 2}, got.Grid)
		assert.Equal(t, [3]uint32{32, 2, 1}, got.Block)
		assert.Equal(t, []any{int32(5), float32(1.5)}, got.Args)
	})

	t.Run("kernel error is returned", func(t *testing.T) {
		boom := errors.New("boom")
		fn := &Function{name: "lk_err", fn: func(kc *KernelCall) error { return boom }}
		assert.ErrorIs(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil), boom)
	})

	t.Run("placeholder function does nothing", func(t *testing.T) {
		assert.NoError(t, d.LaunchKernel(&Function{name: "stub"}, 1, 1, 1, 1, 1, 1, 0, nil))
	})

	t.Run("nil function does nothing", func(t *testing.T) {
		assert.NoError(t, d.LaunchKernel(nil, 1, 1, 1, 1, 1, 1, 0, nil))
		var f *Function
		assert.NoError(t, d.LaunchKernel(f, 1, 1, 1, 1, 1, 1, 0, nil))
	})

	t.Run("foreign function does nothing", func(t *testing.T) {
		assert.NoError(t, d.LaunchKernel(mocks.NewMockFunction(t), 1, 1, 1, 1, 1, 1, 0, nil))
	})

	t.Run("kernel can use scalar and buffer args", func(t *testing.T) {
		buf := WrapBytes(make([]byte, 4))
		fn := &Function{name: "lk_fill", fn: func(kc *KernelCall) error {
			b, err := kc.Buf(0)
			if err != nil {
				return err
			}
			n, err := kc.I32(1)
			if err != nil {
				return err
			}
			b.Bytes()[0] = byte(n)
			return nil
		}}
		require.NoError(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nil, buf, int32(7)))
		assert.Equal(t, byte(7), buf.Bytes()[0])
	})
}

func TestDriver_runPlanned(t *testing.T) {
	d := NewDriver()

	t.Run("foreign command buffer is unsupported", func(t *testing.T) {
		err := d.runPlanned(mocks.NewMockPlannedCommandBuffer(t), 1)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
		assert.ErrorContains(t, err, "not a cpu command buffer")
	})

	t.Run("foreign command inside the buffer is unsupported", func(t *testing.T) {
		cb := &CPUIndirectCommandBuffer{commands: []backend.PlannedComputeCommand{mocks.NewMockPlannedComputeCommand(t)}}
		err := d.runPlanned(cb, 1)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
		assert.ErrorContains(t, err, "command 0 is not a cpu command")
	})

	t.Run("command without bound kernel is unsupported", func(t *testing.T) {
		cb := newBoundICB(t, d, 1, &Function{name: "placeholder"})
		err := d.runPlanned(cb, 1)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
		assert.ErrorContains(t, err, "command 0")
	})

	t.Run("count above the buffer length is clamped", func(t *testing.T) {
		calls := 0
		cb := newBoundICB(t, d, 2, &Function{name: "rp_clamp", fn: func(kc *KernelCall) error { calls++; return nil }})
		require.NoError(t, d.runPlanned(cb, 50))
		assert.Equal(t, 2, calls)
	})

	t.Run("only the first n commands run", func(t *testing.T) {
		calls := 0
		cb := newBoundICB(t, d, 4, &Function{name: "rp_prefix", fn: func(kc *KernelCall) error { calls++; return nil }})
		require.NoError(t, d.runPlanned(cb, 2))
		assert.Equal(t, 2, calls)
	})

	t.Run("zero or negative count runs nothing", func(t *testing.T) {
		cb := newBoundICB(t, d, 2, &Function{name: "placeholder"})
		assert.NoError(t, d.runPlanned(cb, 0))
		assert.NoError(t, d.runPlanned(cb, -3))
	})
	t.Run("buffers are passed by index with grid and block", func(t *testing.T) {
		var got *KernelCall
		fn := &Function{name: "rp_args", fn: func(kc *KernelCall) error { got = kc; return nil }}
		cb := newBoundICB(t, d, 1, fn)
		a, b := WrapBytes(make([]byte, 8)), WrapBytes(make([]byte, 8))
		cmd := cb.CommandAtIndex(0)
		cmd.SetKernelBuffer(a, 0, 0)
		cmd.SetKernelBuffer(b, 0, 2)
		cmd.ConcurrentDispatchThreadgroups([3]uint32{3, 1, 1}, [3]uint32{64, 1, 1})
		require.NoError(t, d.runPlanned(cb, 1))
		require.NotNil(t, got)
		assert.Equal(t, "rp_args", got.Name)
		assert.Equal(t, [3]uint32{3, 1, 1}, got.Grid)
		assert.Equal(t, [3]uint32{64, 1, 1}, got.Block)
		require.Len(t, got.Args, 3)
		assert.Same(t, a, got.Args[0])
		assert.Nil(t, got.Args[1])
		assert.Same(t, b, got.Args[2])
	})

	t.Run("buffer offsets become views", func(t *testing.T) {
		var seen []byte
		fn := &Function{name: "rp_off", fn: func(kc *KernelCall) error {
			p, err := kc.Buf(0)
			if err != nil {
				return err
			}
			seen = append([]byte(nil), p.Bytes()...)
			return nil
		}}
		cb := newBoundICB(t, d, 1, fn)
		cb.CommandAtIndex(0).SetKernelBuffer(WrapBytes([]byte{1, 2, 3, 4, 5}), 2, 0)
		require.NoError(t, d.runPlanned(cb, 1))
		assert.Equal(t, []byte{3, 4, 5}, seen)
	})

	t.Run("kernel error is wrapped with name and index and stops the run", func(t *testing.T) {
		boom := errors.New("boom")
		calls := 0
		fn := &Function{name: "rp_fail", fn: func(kc *KernelCall) error {
			calls++
			if calls == 2 {
				return boom
			}
			return nil
		}}
		cb := newBoundICB(t, d, 4, fn)
		err := d.runPlanned(cb, 4)
		assert.ErrorIs(t, err, boom)
		assert.ErrorContains(t, err, "rp_fail")
		assert.ErrorContains(t, err, "command 1")
		assert.Equal(t, 2, calls)
	})

}

func TestDriver_NeedsPointerArgICBKernels(t *testing.T) {
	t.Run("cpu kernels take pointer args", func(t *testing.T) {
		assert.True(t, NewDriver().NeedsPointerArgICBKernels())
	})
}

func TestDriver_PadRowSkip(t *testing.T) {
	t.Run("cpu kernels skip padded rows", func(t *testing.T) {
		assert.True(t, NewDriver().PadRowSkip())
	})
}

func TestDriver_TreeAttention(t *testing.T) {
	t.Run("cpu verifies draft trees", func(t *testing.T) {
		assert.True(t, NewDriver().TreeAttention())
	})
}

func TestDriver_MoECaps(t *testing.T) {
	t.Run("has every expert kernel", func(t *testing.T) {
		assert.Equal(t, backend.MoEAllCaps(), backend.MoECapsOf(NewDriver()))
	})
}
