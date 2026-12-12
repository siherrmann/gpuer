package harness

import (
	"strings"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer"
	"github.com/siherrmann/gpuer/backend"
	gengine "github.com/siherrmann/gpuer/core/engine"
)

// Groups returns the threadgroup/grid-group count benchmarks and chained
// kernel tests should launch: the driver's core count, or 8 when the driver
// does not report one.
func Groups(d backend.GPUDriver) uint32 {
	cores := d.CoreCount()
	if cores <= 0 {
		cores = 8
	}
	return uint32(cores)
}

// Raw is the low-level harness for ICB/VMRunner tests and benchmarks: the
// driver, math engine, a VMRunner and a stream, with no per-test buffer
// helpers (use Harness for those). It is backend-agnostic in the same way
// as Harness. The fields are exported so callers can also build a Raw by
// hand around an existing Harness (see NewRaw for the normal path).
type Raw struct {
	D   backend.GPUDriver
	Me  backend.MathEngine
	RT  *gengine.VMRunner
	Ctx backend.DriverContext
	gp  *gpuer.Gpuer
}

// NewRaw creates a Raw on the backend gpuer.DetectPlatform resolves to. It
// skips tb when the machine has no GPU and fails it when the detected backend
// does not start. Callers must defer Close.
func NewRaw(tb testing.TB) *Raw {
	tb.Helper()
	platform := gpuer.DetectPlatform()
	if platform == gpuer.PLATFORM_CPU {
		tb.Skip("no GPU backend (Metal/CUDA/ROCm) available in this environment")
	}

	// The platform was detected, so a failing New (a shader that does not
	// compile, a missing kernel) is a defect, not a missing capability.
	gp, err := gpuer.New(platform)
	require.NoError(tb, err, "%s backend failed to start", platform)

	stream, err := gp.Driver.CreateStream()
	require.NoError(tb, err)

	rt := gengine.NewVMRunner(gp.Driver, gp.Engine)
	return &Raw{
		D:   gp.Driver,
		Me:  gp.Engine,
		RT:  rt,
		Ctx: backend.DriverContext{Driver: gp.Driver, Stream: stream},
		gp:  gp,
	}
}

// ICBKernel resolves kernel by name from the math engine's module, see
// ResolveICBKernel.
func (r *Raw) ICBKernel(kernel backend.KernelName) (backend.Function, error) {
	return ResolveICBKernel(r.D, r.Me, kernel)
}

// ResolveICBKernel looks up kernel in me's module the way core/engine/compile
// does: backends whose indirect command buffers need pointer-argument kernels
// (NeedsPointerArgICBKernels) get the kernel's _icb twin when one exists.
func ResolveICBKernel(d backend.GPUDriver, me backend.MathEngine, kernel backend.KernelName) (backend.Function, error) {
	if t, ok := d.(interface{ NeedsPointerArgICBKernels() bool }); ok && t.NeedsPointerArgICBKernels() {
		if fn, err := d.GetFunction(me.Module(), strings.TrimSuffix(kernel, "_kernel")+"_icb_kernel"); err == nil {
			return fn, nil
		}
	}
	return d.GetFunction(me.Module(), kernel)
}

// AllocFloats allocates a device buffer for v and uploads it.
func (r *Raw) AllocFloats(t testing.TB, v []float32) backend.DevicePtr {
	p, err := r.D.Alloc(int64(len(v)) * 4)
	require.NoError(t, err)
	require.NoError(t, r.D.MemcpyH2D(p, FloatBytes(v)))
	return p
}

// FloatBytes reinterprets v as its raw little-endian bytes without copying.
// IntsBytes is the byte view of an int32 slice, for the host side of a copy.
func IntsBytes(v []int32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

func FloatBytes(v []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

// Close releases the stream, runner and GPU handle. Safe to defer.
func (r *Raw) Close() {
	if r.Ctx.Stream != nil {
		_ = r.D.DestroyStream(r.Ctx.Stream)
	}
	if r.RT != nil {
		r.RT.Close()
	}
	if r.gp != nil {
		_ = r.gp.Close()
		r.gp = nil
	}
}
