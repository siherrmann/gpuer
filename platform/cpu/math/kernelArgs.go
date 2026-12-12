package math

import (
	"fmt"
	"runtime/debug"
	"unsafe"

	"github.com/siherrmann/gpuer/platform/cpu"
)

// CPU implementations of the named kernels the compile layer emits
// (core/engine/compile). Each kernels_*.go file registers a family in init(). A
// kernel implements the whole dispatch, not one GPU thread; it may fan out
// over the worker pool (parallelFor and friends) but must not nest pool calls.
//
// Argument order is the GPU convention the Metal source declares with
// [[buffer(N)]]: buffers first, then scalars, in the order compile.go binds
// them (bufArgs, constOffsets, trailingBufArgs). The compile layer's lowering
// (core/engine/compile/compile*.go) is the authority on what each argument means.

// kargs gives kernels typed, error-accumulating access to their arguments.
// The first bad argument sticks in err and every later accessor returns a zero
// value, so a kernel can read all its arguments up front and check err once.
type kargs struct {
	kc  *cpu.KernelCall
	err error
}

func (a *kargs) fail(err error) {
	if a.err == nil {
		a.err = err
	}
}

// has reports whether argument i is a non-nil, non-empty device buffer.
func (a *kargs) has(i int) bool {
	if i < 0 || i >= len(a.kc.Args) || a.kc.Args[i] == nil {
		return false
	}
	p, ok := a.kc.Args[i].(*cpu.DevicePtr)
	return ok && p != nil && p.Size() > 0
}

// bytes returns argument i's buffer contents, clamped to its declared size,
// recording any error in a.err and returning nil for a missing or empty
// buffer.
func (a *kargs) bytes(i int) []byte {
	p, err := a.kc.Buf(i)
	if err != nil {
		a.fail(err)
		return nil
	}
	if p == nil || p.Size() == 0 {
		return nil
	}
	b := p.Bytes()
	if int64(len(b)) > p.Size() {
		b = b[:p.Size()]
	}
	return b
}

// f32 reinterprets argument i's buffer as a []float32.
func (a *kargs) f32(i int) []float32 {
	b := a.bytes(i)
	if len(b) < 4 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

// i32 reinterprets argument i's buffer as a []int32.
func (a *kargs) i32(i int) []int32 {
	b := a.bytes(i)
	if len(b) < 4 {
		return nil
	}
	return unsafe.Slice((*int32)(unsafe.Pointer(&b[0])), len(b)/4)
}

// u32 reinterprets argument i's buffer as a []uint32.
func (a *kargs) u32(i int) []uint32 {
	b := a.bytes(i)
	if len(b) < 4 {
		return nil
	}
	return unsafe.Slice((*uint32)(unsafe.Pointer(&b[0])), len(b)/4)
}

// n reads argument i as a scalar int32 constant, returned as an int.
func (a *kargs) n(i int) int {
	v, err := a.kc.I32(i)
	a.fail(err)
	return int(v)
}

// un reads argument i as a scalar uint32 constant.
func (a *kargs) un(i int) uint32 {
	v, err := a.kc.U32(i)
	a.fail(err)
	return v
}

// fl reads argument i as a scalar float32 constant.
func (a *kargs) fl(i int) float32 {
	v, err := a.kc.F32(i)
	a.fail(err)
	return v
}

// regKernel registers fn as the CPU implementation of the named kernel,
// wrapping it in a kargs and recovering any panic into an error.
func regKernel(name string, fn func(a *kargs) error) {
	cpu.RegisterKernel(name, func(kc *cpu.KernelCall) (err error) {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("kernel %s panicked: %v\n%s", name, r, debug.Stack())
			}
		}()
		a := &kargs{kc: kc}
		if err := fn(a); err != nil {
			return err
		}
		return a.err
	})
}
