package engine

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/platform/cpu"
	cpumath "github.com/siherrmann/gpuer/platform/cpu/math"
)

// newEagerTestCtx returns a CPU driver context, the CPU math engine and an
// allocator for 1 MiB scratch buffers.
func newEagerTestCtx(t testing.TB) (backend.DriverContext, backend.MathEngine, func() backend.DevicePtr) {
	t.Helper()
	d := cpu.NewDriver()
	require.NoError(t, d.Init())
	t.Cleanup(func() { _ = d.Close() })
	eng := cpumath.NewMathEngine(d)
	t.Cleanup(func() { _ = eng.Close() })
	ctx := backend.DriverContext{Driver: d}
	alloc := func() backend.DevicePtr {
		p, err := d.Alloc(1 << 20)
		require.NoError(t, err)
		return p
	}
	return ctx, eng, alloc
}

// newICBTestDriver builds a mockery GPUDriver whose memory calls are backed by
// the CPU driver and whose planned-command-buffer calls are accepted no-ops.
func newICBTestDriver(t *testing.T) (backend.GPUDriver, backend.Module) {
	t.Helper()

	real := cpu.NewDriver()
	require.NoError(t, real.Init())
	t.Cleanup(func() { _ = real.Close() })

	driver := mocks.NewMockGPUDriver(t)
	driver.EXPECT().Alloc(mock.Anything).RunAndReturn(real.Alloc)
	driver.EXPECT().Free(mock.Anything).RunAndReturn(real.Free)
	driver.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(real.MemcpyH2D).Maybe()
	driver.EXPECT().MemcpyD2H(mock.Anything, mock.Anything).RunAndReturn(real.MemcpyD2H).Maybe()
	driver.EXPECT().SynchronizeDevice().Return(nil).Maybe()
	driver.EXPECT().CoreCount().Return(8).Maybe()
	driver.EXPECT().CommitDeferred(mock.Anything).Return(nil).Maybe()

	module := mocks.NewMockModule(t)

	fn := mocks.NewMockFunction(t)
	driver.EXPECT().GetFunction(mock.Anything, mock.Anything).Return(fn, nil).Maybe()

	cmd := mocks.NewMockPlannedComputeCommand(t)
	cmd.EXPECT().SetComputePipelineState(mock.Anything).Maybe()
	cmd.EXPECT().SetKernelBuffer(mock.Anything, mock.Anything, mock.Anything).Maybe()
	cmd.EXPECT().ConcurrentDispatchThreadgroups(mock.Anything, mock.Anything).Maybe()
	cmd.EXPECT().SetBarrier().Maybe()

	pcb := mocks.NewMockPlannedCommandBuffer(t)
	pcb.EXPECT().CommandAtIndex(mock.Anything).Return(cmd).Maybe()

	driver.EXPECT().NewPlannedCommandBuffer(mock.Anything).Return(pcb, nil).Maybe()
	driver.EXPECT().ExecutePlanned(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(nil).Maybe()
	driver.EXPECT().ExecutePlannedBulk(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(nil).Maybe()

	return driver, module
}

// newICBTestMathEngine is a mockery MathEngine that only exposes its module.
func newICBTestMathEngine(t *testing.T, module backend.Module) backend.MathEngine {
	t.Helper()
	eng := mocks.NewMockMathEngine(t)
	eng.EXPECT().Module().Return(module).Maybe()
	return eng
}

// isPtr matches a device pointer by address identity, so a swapped argument is
// caught even when two buffers have identical contents.
func isPtr(p backend.DevicePtr) any {
	return mock.MatchedBy(func(x backend.DevicePtr) bool { return x != nil && x.Uintptr() == p.Uintptr() })
}

// allocVec uploads v to a fresh device buffer on the context driver.
func allocVec(t *testing.T, ctx backend.DriverContext, v []float32) backend.DevicePtr {
	t.Helper()
	p, err := backend.AllocSlice(ctx.Driver, v)
	require.NoError(t, err)
	return p
}

// readVec downloads n float32 values from p.
func readVec(t *testing.T, ctx backend.DriverContext, p backend.DevicePtr, n int) []float32 {
	t.Helper()
	got := make([]float32, n)
	require.NoError(t, backend.ReadSlice(ctx.Driver, p, got))
	return got
}

// newPlanFailDriver is a mockery GPUDriver whose planned command buffer
// creation fails, so graph compilation errors.
func newPlanFailDriver(t *testing.T) backend.GPUDriver {
	t.Helper()
	real := cpu.NewDriver()
	require.NoError(t, real.Init())
	t.Cleanup(func() { _ = real.Close() })
	d := mocks.NewMockGPUDriver(t)
	d.EXPECT().Alloc(mock.Anything).RunAndReturn(real.Alloc).Maybe()
	d.EXPECT().Free(mock.Anything).RunAndReturn(real.Free).Maybe()
	d.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(real.MemcpyH2D).Maybe()
	d.EXPECT().NewPlannedCommandBuffer(mock.Anything).Return(nil, assert.AnError).Once()
	return d
}

// newH2DFailDriver is a mockery GPUDriver whose host-to-device copy fails.
func newH2DFailDriver(t *testing.T) backend.GPUDriver {
	t.Helper()
	d := mocks.NewMockGPUDriver(t)
	d.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).Return(assert.AnError).Once()
	return d
}
