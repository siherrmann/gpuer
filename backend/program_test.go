package backend_test

import (
	"reflect"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"
)

// f32Bytes is the byte view of a float32 slice, for the host side of a copy.
func f32Bytes(s []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*4)
}

// nop is a closure op that does nothing.
func nop(*backend.Env) error { return nil }

// cpuRec is a recording on an initialised CPU driver and its math engine, plus
// an arena of `arena` bytes. Everything is released with the test.
func cpuRec(t *testing.T, arena int64) (*backend.Rec, *backend.Arena, backend.GPUDriver) {
	t.Helper()
	drv := cpu.NewDriver()
	require.NoError(t, drv.Init())
	t.Cleanup(func() { _ = drv.Close() })
	eng := cpumath.NewMathEngine(drv)
	stream, err := drv.CreateStream()
	require.NoError(t, err)
	t.Cleanup(func() { _ = drv.DestroyStream(stream) })
	a, err := backend.NewArena(drv, arena)
	require.NoError(t, err)
	t.Cleanup(a.Free)
	return backend.NewRec(eng, backend.DriverContext{Driver: drv, Stream: stream}), a, drv
}

func TestNewRec(t *testing.T) {
	t.Run("starts empty and without an error", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		assert.Zero(t, r.Len())
		assert.NoError(t, r.Err())
	})
}

func TestRec_newSlot(t *testing.T) {
	t.Run("hands out slots from one, so the zero slot stays invalid", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		assert.Equal(t, backend.Slot(1), r.Scratch(16))
		assert.Equal(t, backend.Slot(2), r.Buf(16))
		assert.Equal(t, backend.Slot(3), r.Scratch(16))
	})
}

func TestRec_Ext(t *testing.T) {
	t.Run("registers caller-owned memory", func(t *testing.T) {
		r, _, drv := cpuRec(t, 0)
		p, err := drv.Alloc(64)
		require.NoError(t, err)
		defer drv.Free(p)
		s := r.Ext(p)
		assert.NotZero(t, s)
		assert.NoError(t, r.Err())
	})

	t.Run("refuses a nil pointer", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		assert.Zero(t, r.Ext(nil))
		assert.ErrorContains(t, r.Err(), "nil device pointer")
	})
}

func TestRec_Scratch(t *testing.T) {
	t.Run("registers an intermediate", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		assert.NotZero(t, r.Scratch(1024))
		assert.NoError(t, r.Err())
	})

	t.Run("a scratch slot nothing touches needs no arena", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Scratch(1 << 20)
		need, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Zero(t, need)
	})
}

func TestRec_Buf(t *testing.T) {
	t.Run("registers program-owned memory", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		assert.NotZero(t, r.Buf(64))
		assert.NoError(t, r.Err())
	})

	t.Run("it is not scratch, so it does not enter the arena", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		b := r.Buf(1 << 20)
		r.Do("use", []backend.Slot{b}, nop)
		need, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Zero(t, need)
	})
}

func TestRec_View(t *testing.T) {
	t.Run("is a byte range of a slot", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Buf(256)
		v := r.View(s, 64, 128)
		assert.NotZero(t, v)
		assert.NoError(t, r.Err())
	})

	t.Run("a view of a view is allowed", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Buf(256)
		assert.NotZero(t, r.View(r.View(s, 64, 128), 0, 64))
		assert.NoError(t, r.Err())
	})

	t.Run("refuses a range outside the slot", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Buf(256)
		assert.Zero(t, r.View(s, 200, 100))
		assert.ErrorContains(t, r.Err(), "outside slot")
	})

	t.Run("refuses a negative offset or size", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Buf(256)
		r.View(s, -1, 10)
		assert.Error(t, r.Err())
	})

	t.Run("refuses a view of a slot that does not exist", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		assert.Zero(t, r.View(7, 0, 4))
		assert.ErrorContains(t, r.Err(), "invalid slot")
	})
}

func TestRec_valid(t *testing.T) {
	t.Run("a slot of the recording is valid", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Scratch(16)
		r.Do("use", []backend.Slot{s}, nop)
		assert.NoError(t, r.Err())
	})

	t.Run("the zero slot and one past the end are not", func(t *testing.T) {
		for _, s := range []backend.Slot{0, -1, 2} {
			r := backend.NewRec(nil, backend.DriverContext{})
			r.Scratch(16)
			r.Do("use", []backend.Slot{s}, nop)
			require.ErrorContainsf(t, r.Err(), "invalid slot", "slot %d", s)
		}
	})
}

func TestRec_fail(t *testing.T) {
	t.Run("keeps the first error", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Ext(nil)
		first := r.Err()
		r.View(99, 0, 4)
		assert.Equal(t, first, r.Err())
	})

	t.Run("a failed recording records nothing more", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Ext(nil)
		r.Do("after", nil, nop)
		assert.Zero(t, r.Len())
	})
}

func TestRec_Err(t *testing.T) {
	t.Run("is nil for a clean recording", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Scratch(16)
		assert.NoError(t, r.Err())
	})

	t.Run("is what the recording failed with", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Ext(nil)
		assert.Error(t, r.Err())
	})
}

func TestRec_Len(t *testing.T) {
	t.Run("counts the recorded ops", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		assert.Zero(t, r.Len())
		r.Do("a", nil, nop)
		r.Do("b", nil, nop)
		assert.Equal(t, 2, r.Len())
	})
}

func TestRec_Call(t *testing.T) {
	t.Run("records a method of the engine", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		r := backend.NewRec(eng, backend.DriverContext{})
		x := r.Scratch(64)
		r.Call("GeGLUAct", x, x, x, 16)
		require.NoError(t, r.Err())
		assert.Equal(t, 1, r.Len())
	})

	t.Run("converts numeric constants to the parameter type", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		r := backend.NewRec(eng, backend.DriverContext{})
		x := r.Scratch(64)
		r.Call("RMSNorm", x, x, x, 4, 4, 1e-6, backend.NORM_TYPE_STANDARD)
		assert.NoError(t, r.Err(), "a variadic method with int and float constants")
	})

	t.Run("refuses a method the engine does not have", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		r := backend.NewRec(eng, backend.DriverContext{})
		r.Call("NoSuchMethod", r.Scratch(64))
		assert.ErrorContains(t, r.Err(), "no method")
	})

	t.Run("refuses the wrong number of arguments", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		r := backend.NewRec(eng, backend.DriverContext{})
		x := r.Scratch(64)
		r.Call("GeGLUAct", x, x, x) // the element count is missing
		assert.ErrorContains(t, r.Err(), "arguments")
	})

	t.Run("refuses an argument of the wrong type", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		r := backend.NewRec(eng, backend.DriverContext{})
		x := r.Scratch(64)
		r.Call("GeGLUAct", x, x, x, "ten")
		assert.ErrorContains(t, r.Err(), "not usable")
	})

	t.Run("refuses a slot the recording does not hold", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		r := backend.NewRec(eng, backend.DriverContext{})
		r.Call("GeGLUAct", backend.Slot(9), backend.Slot(9), backend.Slot(9), 16)
		assert.ErrorContains(t, r.Err(), "invalid slot")
	})

	t.Run("refuses a recording without an engine", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Call("GeGLUAct")
		assert.ErrorContains(t, r.Err(), "no engine")
	})

	t.Run("records nothing once the recording failed", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		r := backend.NewRec(eng, backend.DriverContext{})
		r.Ext(nil)
		r.Call("GeGLUAct", r.Scratch(64), backend.Slot(1), backend.Slot(1), 16)
		assert.Zero(t, r.Len())
	})
}

func TestConvertArg(t *testing.T) {
	// convertArg is reached through Rec.Call, which is where its errors surface.
	eng := mocks.NewMockMathEngine(t)
	rec := func() (*backend.Rec, backend.Slot) {
		r := backend.NewRec(eng, backend.DriverContext{})
		return r, r.Scratch(64)
	}

	t.Run("a Slot stands for a DevicePtr parameter", func(t *testing.T) {
		r, x := rec()
		r.Call("GeGLUAct", x, x, x, 8)
		assert.NoError(t, r.Err())
	})

	t.Run("a Slot passed for a scalar is refused", func(t *testing.T) {
		r, x := rec()
		r.Call("GeGLUAct", x, x, x, x)
		assert.ErrorContains(t, r.Err(), "a Slot passed for")
	})

	t.Run("an explicit nil is an optional buffer", func(t *testing.T) {
		r, x := rec()
		r.Call("RMSNormAddToAct", x, x, x, nil, 4, 4, float32(1e-6), float32(1))
		assert.NoError(t, r.Err())
	})

	t.Run("a raw DevicePtr has to be registered first", func(t *testing.T) {
		r, x := rec()
		drvPtr := backend.DevicePtr(nil)
		_ = drvPtr
		p, err := cpu.NewDriver().Alloc(16)
		if err == nil {
			r.Call("GeGLUAct", p, x, x, 8)
			assert.ErrorContains(t, r.Err(), "must be registered with Ext")
		}
	})

	t.Run("a slice is converted element by element", func(t *testing.T) {
		r, _ := rec()
		r.Call("GPUTopKBatch", []backend.Slot{}, 0, 0, 0)
		assert.Error(t, r.Err(), "a []Slot for a scalar parameter is refused")
	})
}

func TestIsNumeric(t *testing.T) {
	// isNumeric decides which arguments Call may convert, which is visible in
	// what Call accepts.
	eng := mocks.NewMockMathEngine(t)

	t.Run("integer and float constants convert", func(t *testing.T) {
		for _, n := range []any{8, int32(8), int64(8), uint(8), 8.0, float32(8)} {
			r := backend.NewRec(eng, backend.DriverContext{})
			x := r.Scratch(64)
			r.Call("GeGLUAct", x, x, x, n)
			require.NoErrorf(t, r.Err(), "%T", n)
		}
	})

	t.Run("a string or a bool does not", func(t *testing.T) {
		for _, n := range []any{"8", true} {
			r := backend.NewRec(eng, backend.DriverContext{})
			x := r.Scratch(64)
			r.Call("GeGLUAct", x, x, x, n)
			require.Errorf(t, r.Err(), "%T", n)
		}
	})
}

func TestRec_Do(t *testing.T) {
	t.Run("records a closure op", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Scratch(16)
		r.Do("work", []backend.Slot{s}, nop)
		assert.Equal(t, 1, r.Len())
		assert.NoError(t, r.Err())
	})

	t.Run("refuses a slot the recording does not hold", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Do("work", []backend.Slot{5}, nop)
		assert.ErrorContains(t, r.Err(), "invalid slot")
		assert.Zero(t, r.Len())
	})

	t.Run("an op may use no slot at all", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Do("work", nil, nop)
		assert.Equal(t, 1, r.Len())
	})
}

func TestRec_root(t *testing.T) {
	t.Run("a view's lifetime is its base slot's", func(t *testing.T) {
		// root is what makes that true: a view of a scratch slot keeps the
		// scratch alive, so two views of one slot never alias each other.
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Scratch(1000)
		a, b := r.View(s, 0, 500), r.View(s, 500, 500)
		r.Do("a", []backend.Slot{a}, nop)
		r.Do("b", []backend.Slot{b}, nop)
		need, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Equal(t, int64(1024), need, "one slot of 1000 bytes, rounded to a granule")
	})

	t.Run("a view of a view reaches the same base", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		s := r.Scratch(1000)
		r.Do("deep", []backend.Slot{r.View(r.View(s, 0, 500), 0, 100)}, nop)
		need, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Equal(t, int64(1024), need)
	})
}

func TestRec_ScratchBytes(t *testing.T) {
	t.Run("slots with disjoint lifetimes share arena memory", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		a, b, c := r.Scratch(1000), r.Scratch(1000), r.Scratch(1000)
		r.Do("w a", []backend.Slot{a}, nop)     // 0: a born
		r.Do("a->b", []backend.Slot{a, b}, nop) // 1: a dies, b born
		r.Do("b->c", []backend.Slot{b, c}, nop) // 2: b dies, c born
		need, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Equal(t, int64(2*1024), need, "a and c share memory, b lives next to them (256 B granules)")
	})

	t.Run("slots that are alive together do not", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		a, b := r.Scratch(1000), r.Scratch(1000)
		r.Do("both", []backend.Slot{a, b}, nop)
		need, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Equal(t, int64(2*1024), need)
	})

	t.Run("a recording without scratch needs nothing", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Do("nothing", nil, nop)
		need, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Zero(t, need)
	})

	t.Run("it can be asked twice", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		a := r.Scratch(1000)
		r.Do("a", []backend.Slot{a}, nop)
		first, err := r.ScratchBytes()
		require.NoError(t, err)
		second, err := r.ScratchBytes()
		require.NoError(t, err)
		assert.Equal(t, first, second)
	})

	t.Run("reports the recording's error", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Ext(nil)
		_, err := r.ScratchBytes()
		assert.Error(t, err)
	})
}

func TestNewArena(t *testing.T) {
	t.Run("allocates the bytes it was asked for", func(t *testing.T) {
		_, a, _ := cpuRec(t, 4096)
		assert.Equal(t, int64(4096), a.Size())
	})

	t.Run("an arena of nothing allocates nothing", func(t *testing.T) {
		drv := cpu.NewDriver()
		require.NoError(t, drv.Init())
		defer drv.Close()
		a, err := backend.NewArena(drv, 0)
		require.NoError(t, err)
		assert.Zero(t, a.Size())
		assert.NotPanics(t, a.Free)
	})
}

func TestArena_Size(t *testing.T) {
	t.Run("is the capacity", func(t *testing.T) {
		_, a, _ := cpuRec(t, 2048)
		assert.Equal(t, int64(2048), a.Size())
	})
}

func TestArena_Free(t *testing.T) {
	t.Run("releases the arena", func(t *testing.T) {
		drv := cpu.NewDriver()
		require.NoError(t, drv.Init())
		defer drv.Close()
		a, err := backend.NewArena(drv, 1024)
		require.NoError(t, err)
		a.Free()
		assert.Equal(t, int64(1024), a.Size(), "the capacity is still reported")
	})

	t.Run("freeing twice is harmless", func(t *testing.T) {
		drv := cpu.NewDriver()
		require.NoError(t, drv.Init())
		defer drv.Close()
		a, err := backend.NewArena(drv, 1024)
		require.NoError(t, err)
		a.Free()
		assert.NotPanics(t, a.Free)
	})

	t.Run("a nil arena is nothing to free", func(t *testing.T) {
		var a *backend.Arena
		assert.NotPanics(t, a.Free)
	})
}

func TestRec_Build(t *testing.T) {
	t.Run("compiles a recording into a replayable program", func(t *testing.T) {
		r, a, _ := cpuRec(t, 4096)
		s := r.Scratch(256)
		r.Do("touch", []backend.Slot{s}, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		assert.Equal(t, 1, p.Ops())
		assert.NotNil(t, p.Ptr(s))
	})

	t.Run("allocates the program-owned buffers", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		b := r.Buf(128)
		r.Do("touch", []backend.Slot{b}, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		require.NotNil(t, p.Ptr(b))
		assert.Equal(t, int64(128), p.Ptr(b).Size())
	})

	t.Run("binds a view inside its base slot", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		b := r.Buf(256)
		v := r.View(b, 64, 128)
		r.Do("touch", []backend.Slot{v}, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		require.NotNil(t, p.Ptr(v))
		assert.Equal(t, int64(128), p.Ptr(v).Size())
	})

	t.Run("refuses an arena too small for the scratch", func(t *testing.T) {
		r, _, drv := cpuRec(t, 0)
		s := r.Scratch(4096)
		r.Do("touch", []backend.Slot{s}, nop)
		small, err := backend.NewArena(drv, 256)
		require.NoError(t, err)
		defer small.Free()
		_, err = r.Build(small)
		assert.ErrorContains(t, err, "scratch arena")
	})

	t.Run("refuses a recording without a driver", func(t *testing.T) {
		r := backend.NewRec(nil, backend.DriverContext{})
		r.Do("touch", nil, nop)
		_, err := r.Build(nil)
		assert.ErrorContains(t, err, "ctx.Driver is nil")
	})

	t.Run("reports the recording's error", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Ext(nil)
		_, err := r.Build(a)
		assert.Error(t, err)
	})
}

func TestProgram_Ptr(t *testing.T) {
	t.Run("is the buffer a slot was bound to", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		b := r.Buf(64)
		r.Do("touch", []backend.Slot{b}, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		assert.NotNil(t, p.Ptr(b))
	})

	t.Run("is nil outside the slot range", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("nothing", nil, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		assert.Nil(t, p.Ptr(0))
		assert.Nil(t, p.Ptr(99))
	})
}

func TestProgram_RunEager(t *testing.T) {
	t.Run("runs the ops in order", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		var order []string
		r.Do("first", nil, func(*backend.Env) error { order = append(order, "first"); return nil })
		r.Do("second", nil, func(*backend.Env) error { order = append(order, "second"); return nil })
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		order = nil // whatever the capture did, RunEager is what is measured here
		require.NoError(t, p.RunEager())
		assert.Equal(t, []string{"first", "second"}, order)
	})

	t.Run("the closure resolves its slots", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		b := r.Buf(64)
		var got backend.DevicePtr
		r.Do("look", []backend.Slot{b}, func(e *backend.Env) error { got = e.Ptr(b); return nil })
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		require.NoError(t, p.RunEager())
		assert.Equal(t, p.Ptr(b), got)
	})

	t.Run("names the op that failed", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("ok", nil, nop)
		r.Do("bad", nil, func(*backend.Env) error { return assert.AnError })
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		err = p.RunEager()
		require.ErrorIs(t, err, assert.AnError)
		assert.ErrorContains(t, err, "op 1 (bad)")
	})
}

// icbGraphStub is the compiled form fakeICBDriver returns; a program built on it
// is never launched, so replaying it is not part of what these tests check.
type icbGraphStub struct{}

func (icbGraphStub) Launch(backend.Stream) error { return nil }
func (icbGraphStub) Release()                    {}

// fakeICBDriver is a driver whose compiled path is an indirect command buffer, as
// Metal's is: embedding the interface rather than the CPU driver itself hides that
// driver's CaptureStream, so Build takes the ICB branch. Ops count their own
// dispatches through dispatch, which is how a test says whether an op reaches the
// device through a kernel launch or some other way.
type fakeICBDriver struct {
	backend.GPUDriver
	n         int
	resources []backend.DevicePtr // what the capture was told the program touches
}

func (d *fakeICBDriver) CaptureICB(_ backend.Stream, resources []backend.DevicePtr, record func() error) (backend.CapturedGraph, error) {
	d.resources = resources
	if err := record(); err != nil {
		return nil, err
	}
	return icbGraphStub{}, nil
}

func (d *fakeICBDriver) CapturedDispatches() int { return d.n }

func (d *fakeICBDriver) dispatch(*backend.Env) error { d.n++; return nil }

// uncountedICBDriver is a platform whose capture cannot be counted op by op. It
// gets there by declaring CapturedDispatches with the wrong signature, which is
// what hides the embedded driver's: a method set cannot be made smaller, so a
// type that must NOT satisfy an optional interface has to override it.
type uncountedICBDriver struct{ *fakeICBDriver }

func (uncountedICBDriver) CapturedDispatches() {}

func TestProgram_runOp(t *testing.T) {
	t.Run("a closure op receives the program's environment", func(t *testing.T) {
		r, a, drv := cpuRec(t, 0)
		b := r.Buf(32)
		var env *backend.Env
		r.Do("look", []backend.Slot{b}, func(e *backend.Env) error { env = e; return nil })
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		require.NoError(t, p.RunEager())
		require.NotNil(t, env)
		assert.Equal(t, drv, env.Ctx.Driver)
		assert.Equal(t, p.Ptr(b), env.Ptr(b))
	})

	t.Run("a method op is called with its slots resolved to device memory", func(t *testing.T) {
		r, a, drv := cpuRec(t, 0)
		x, y := r.Buf(16), r.Buf(16)
		r.Call("ResidualAdd", x, y, 4)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		require.NoError(t, drv.MemcpyH2D(p.Ptr(x), f32Bytes([]float32{1, 2, 3, 4})))
		require.NoError(t, drv.MemcpyH2D(p.Ptr(y), f32Bytes([]float32{10, 20, 30, 40})))
		require.NoError(t, p.RunEager())
		got := make([]float32, 4)
		require.NoError(t, drv.MemcpyD2H(f32Bytes(got), p.Ptr(x)))
		assert.Equal(t, []float32{11, 22, 33, 44}, got)
	})

	t.Run("an op's error names the op", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("bad", nil, func(*backend.Env) error { return assert.AnError })
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		assert.ErrorContains(t, p.RunEager(), "op 0 (bad)")
	})
}

func TestProgram_captureOps(t *testing.T) {
	newRec := func(t *testing.T, d backend.GPUDriver) *backend.Rec {
		t.Helper()
		return backend.NewRec(mocks.NewMockMathEngine(t), backend.DriverContext{Driver: d})
	}

	t.Run("a program whose every op dispatches is captured", func(t *testing.T) {
		_, _, cpuDrv := cpuRec(t, 0)
		d := &fakeICBDriver{GPUDriver: cpuDrv}
		r := newRec(t, d)
		r.Do("first", nil, d.dispatch)
		r.Do("second", nil, d.dispatch)
		p, err := r.Build(nil)
		require.NoError(t, err)
		defer p.Release()
		assert.Equal(t, 2, d.n)
	})

	t.Run("an op that recorded no dispatch fails the build and is named", func(t *testing.T) {
		_, _, cpuDrv := cpuRec(t, 0)
		d := &fakeICBDriver{GPUDriver: cpuDrv}
		r := newRec(t, d)
		r.Do("loud", nil, d.dispatch)
		r.Do("quiet", nil, nop)
		r.Do("never reached", nil, d.dispatch)
		_, err := r.Build(nil)
		require.Error(t, err)
		assert.ErrorContains(t, err, "op 1 (quiet) recorded no dispatch")
		assert.Equal(t, 1, d.n, "the capture stops at the op it cannot record")
	})

	t.Run("an op's own error is passed through", func(t *testing.T) {
		_, _, cpuDrv := cpuRec(t, 0)
		d := &fakeICBDriver{GPUDriver: cpuDrv}
		r := newRec(t, d)
		r.Do("bad", nil, func(*backend.Env) error { return assert.AnError })
		_, err := r.Build(nil)
		assert.ErrorIs(t, err, assert.AnError)
	})

	t.Run("a driver that cannot count dispatches is taken at its word", func(t *testing.T) {
		_, _, cpuDrv := cpuRec(t, 0)
		d := uncountedICBDriver{&fakeICBDriver{GPUDriver: cpuDrv}}
		r := newRec(t, d)
		r.Do("quiet", nil, nop)
		p, err := r.Build(nil)
		require.NoError(t, err)
		p.Release()
	})
}

func TestRec_Use(t *testing.T) {
	t.Run("a declared pointer reaches the capture", func(t *testing.T) {
		_, _, cpuDrv := cpuRec(t, 0)
		d := &fakeICBDriver{GPUDriver: cpuDrv}
		extra, err := cpuDrv.Alloc(64)
		require.NoError(t, err)
		defer cpuDrv.Free(extra)
		r := backend.NewRec(mocks.NewMockMathEngine(t), backend.DriverContext{Driver: d})
		r.Use(extra)
		r.Do("op", nil, d.dispatch)
		p, err := r.Build(nil)
		require.NoError(t, err)
		defer p.Release()
		assert.Contains(t, ptrSet(d.resources), extra.Uintptr())
	})

	t.Run("a nil pointer is not declared", func(t *testing.T) {
		_, _, cpuDrv := cpuRec(t, 0)
		d := &fakeICBDriver{GPUDriver: cpuDrv}
		r := backend.NewRec(mocks.NewMockMathEngine(t), backend.DriverContext{Driver: d})
		r.Use(nil)
		r.Do("op", nil, d.dispatch)
		p, err := r.Build(nil)
		require.NoError(t, err)
		defer p.Release()
		assert.Empty(t, d.resources)
	})
}

// ptrSet is the address set of a resource list.
func ptrSet(ps []backend.DevicePtr) map[uintptr]bool {
	out := map[uintptr]bool{}
	for _, p := range ps {
		if p != nil {
			out[p.Uintptr()] = true
		}
	}
	return out
}

func TestBoolInt(t *testing.T) {
	// boolInt shifts the parameter index of a method whose first parameter is the
	// DriverContext, which is what lets Call inject it.
	t.Run("an injected context shifts the parameter index", func(t *testing.T) {
		eng := mocks.NewMockMathEngine(t)
		m := reflect.ValueOf(eng).MethodByName("GeGLUAct")
		require.True(t, m.IsValid())
		assert.Equal(t, reflect.TypeOf(backend.DriverContext{}), m.Type().In(0),
			"the first parameter is the context Call injects")
	})
}

func TestProgram_Launch(t *testing.T) {
	t.Run("replays the compiled program", func(t *testing.T) {
		r, a, drv := cpuRec(t, 0)
		n := 0
		r.Do("count", nil, func(*backend.Env) error { n++; return nil })
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		before := n
		require.NoError(t, p.Launch())
		require.NoError(t, drv.SynchronizeDevice())
		assert.Greater(t, n, before)
	})

	t.Run("a released program cannot be launched", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("nothing", nil, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		p.Release()
		assert.ErrorContains(t, p.Launch(), "released")
	})
}

func TestProgram_Ops(t *testing.T) {
	t.Run("is the number of recorded ops", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("a", nil, nop)
		r.Do("b", nil, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		assert.Equal(t, 2, p.Ops())
	})
}

func TestProgram_Release(t *testing.T) {
	t.Run("frees the graph and the program's buffers", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		b := r.Buf(64)
		r.Do("touch", []backend.Slot{b}, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		p.Release()
		assert.Error(t, p.Launch())
	})

	t.Run("releasing twice is harmless", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("nothing", nil, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		p.Release()
		assert.NotPanics(t, p.Release)
	})

	t.Run("a nil program is nothing to release", func(t *testing.T) {
		var p *backend.Program
		assert.NotPanics(t, p.Release)
	})
}

func TestProgram_residents(t *testing.T) {
	// residents is what a driver whose compiled form is an indirect command
	// buffer needs; it is reached through Build, so a program that builds at all
	// has had every buffer it touches made resident.
	t.Run("a program with external, owned and scratch buffers builds", func(t *testing.T) {
		r, a, drv := cpuRec(t, 4096)
		ext, err := drv.Alloc(64)
		require.NoError(t, err)
		defer drv.Free(ext)
		e, b, s := r.Ext(ext), r.Buf(64), r.Scratch(256)
		r.Do("touch", []backend.Slot{e, b, s}, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		assert.NotNil(t, p.Ptr(e))
		assert.NotNil(t, p.Ptr(b))
		assert.NotNil(t, p.Ptr(s))
	})
}

func TestEnv_Ptr(t *testing.T) {
	t.Run("resolves a slot to its buffer", func(t *testing.T) {
		r, a, _ := cpuRec(t, 1024)
		b, s := r.Buf(64), r.Scratch(256)
		var gotB, gotS backend.DevicePtr
		r.Do("look", []backend.Slot{b, s}, func(e *backend.Env) error {
			gotB, gotS = e.Ptr(b), e.Ptr(s)
			return nil
		})
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		require.NoError(t, p.RunEager())
		assert.Equal(t, p.Ptr(b), gotB)
		assert.Equal(t, p.Ptr(s), gotS)
	})

	t.Run("carries the engine and the context of the program", func(t *testing.T) {
		r, a, drv := cpuRec(t, 0)
		var env *backend.Env
		r.Do("look", nil, func(e *backend.Env) error { env = e; return nil })
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()
		require.NoError(t, p.RunEager())
		require.NotNil(t, env)
		assert.NotNil(t, env.Eng)
		assert.Equal(t, drv, env.Ctx.Driver)
	})
}

func TestNewProgramCache(t *testing.T) {
	t.Run("starts empty", func(t *testing.T) {
		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return nil, nil })
		assert.Zero(t, c.Len())
		assert.Zero(t, c.Builds)
	})
}

func TestProgramCache_Get(t *testing.T) {
	t.Run("builds a shape once and replays it after", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("nothing", nil, nop)
		p, err := r.Build(a)
		require.NoError(t, err)
		defer p.Release()

		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return p, nil })
		first, err := c.Get(7)
		require.NoError(t, err)
		second, err := c.Get(7)
		require.NoError(t, err)
		assert.Same(t, first, second)
		assert.Equal(t, 1, c.Builds)
		assert.Equal(t, 1, c.Len())
	})

	t.Run("another shape is another program", func(t *testing.T) {
		n := 0
		c := backend.NewProgramCache(func(int) (*backend.Program, error) { n++; return nil, nil })
		_, err := c.Get(1)
		require.NoError(t, err)
		_, err = c.Get(2)
		require.NoError(t, err)
		assert.Equal(t, 2, n)
		assert.Equal(t, 2, c.Len())
	})

	t.Run("a build that fails is not cached", func(t *testing.T) {
		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return nil, assert.AnError })
		_, err := c.Get(1)
		assert.ErrorIs(t, err, assert.AnError)
		assert.Zero(t, c.Len())
		assert.Zero(t, c.Builds)
	})
}

func TestProgramCache_GetOr(t *testing.T) {
	t.Run("builds with the caller's closure once", func(t *testing.T) {
		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return nil, assert.AnError })
		n := 0
		build := func() (*backend.Program, error) { n++; return nil, nil }
		_, err := c.GetOr(3, build)
		require.NoError(t, err)
		_, err = c.GetOr(3, build)
		require.NoError(t, err)
		assert.Equal(t, 1, n, "the cache-wide build function is never used")
		assert.Equal(t, 1, c.Builds)
	})

	t.Run("a build that fails is not cached", func(t *testing.T) {
		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return nil, nil })
		_, err := c.GetOr(3, func() (*backend.Program, error) { return nil, assert.AnError })
		assert.ErrorIs(t, err, assert.AnError)
		assert.Zero(t, c.Len())
	})
}

func TestProgramCache_Len(t *testing.T) {
	t.Run("counts the cached programs", func(t *testing.T) {
		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return nil, nil })
		assert.Zero(t, c.Len())
		_, err := c.Get(1)
		require.NoError(t, err)
		assert.Equal(t, 1, c.Len())
	})
}

func TestProgramCache_Release(t *testing.T) {
	t.Run("releases and forgets every program", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("nothing", nil, nop)
		p, err := r.Build(a)
		require.NoError(t, err)

		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return p, nil })
		_, err = c.Get(1)
		require.NoError(t, err)
		c.Release()
		assert.Zero(t, c.Len())
		assert.Error(t, p.Launch(), "the cached program was released")
	})

	t.Run("an empty cache is nothing to release", func(t *testing.T) {
		c := backend.NewProgramCache(func(int) (*backend.Program, error) { return nil, nil })
		assert.NotPanics(t, c.Release)
	})
}

func TestRec_RunOnce(t *testing.T) {
	t.Run("compiles, replays, waits and frees", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		n := 0
		r.Do("once", nil, func(*backend.Env) error { n++; return nil })
		require.NoError(t, r.RunOnce(a))
		assert.Positive(t, n)
	})

	t.Run("reports a recording that does not compile", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Ext(nil)
		assert.Error(t, r.RunOnce(a))
	})

	t.Run("reports an op that fails", func(t *testing.T) {
		r, a, _ := cpuRec(t, 0)
		r.Do("bad", nil, func(*backend.Env) error { return assert.AnError })
		assert.Error(t, r.RunOnce(a))
	})
}
