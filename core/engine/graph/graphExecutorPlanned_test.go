package graph

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/backend/mocks"
	"github.com/siherrmann/gpuer/core/engine/compile"
	"github.com/siherrmann/gpuer/core/engine/program"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// graphTestBufs is an activation pool and a weight pool large enough for the
// one-op programs these tests compile.
func graphTestBufs(t testing.TB, d backend.GPUDriver) compile.PlannedBuffers {
	t.Helper()
	actPool, err := d.Alloc(1 << 20)
	require.NoError(t, err)
	weights, err := d.Alloc(1 << 20)
	require.NoError(t, err)
	return compile.PlannedBuffers{ActPool: actPool, Weights: weights}
}

// newMockPlannedDriver is a mock driver that forwards every call the planned
// executor makes to a real CPU driver, so the test can both observe the calls
// and get real device memory back.
func newMockPlannedDriver(t *testing.T) (*mocks.MockGPUDriver, backend.GPUDriver) {
	t.Helper()
	real := cpu.NewDriver()
	require.NoError(t, real.Init())
	t.Cleanup(func() { _ = real.Close() })

	d := mocks.NewMockGPUDriver(t)
	d.EXPECT().Alloc(mock.Anything).RunAndReturn(real.Alloc).Maybe()
	d.EXPECT().Free(mock.Anything).RunAndReturn(real.Free).Maybe()
	d.EXPECT().MemcpyH2D(mock.Anything, mock.Anything).RunAndReturn(real.MemcpyH2D).Maybe()
	d.EXPECT().LoadModule(mock.Anything).RunAndReturn(real.LoadModule).Maybe()
	d.EXPECT().GetFunction(mock.Anything, mock.Anything).RunAndReturn(real.GetFunction).Maybe()
	d.EXPECT().NewPlannedCommandBuffer(mock.Anything).RunAndReturn(real.NewPlannedCommandBuffer).Maybe()
	d.EXPECT().SynchronizeDevice().RunAndReturn(real.SynchronizeDevice).Maybe()
	d.EXPECT().CommitDeferred(mock.Anything).Return(nil).Maybe()
	d.EXPECT().ExecutePlannedBulk(mock.Anything, mock.Anything, mock.Anything, mock.Anything).Return(nil).Maybe()
	return d, real
}

// newPlannedExecutorTest is a planned executor with one compiled RMSNorm
// program, the smallest thing that can be launched.
func newPlannedExecutorTest(t *testing.T) (*PlannedExecutor, *compiledPlannedExecutable) {
	t.Helper()
	driver, real := newMockPlannedDriver(t)
	bufs := graphTestBufs(t, real)
	module, err := driver.LoadModule(nil)
	require.NoError(t, err)
	x := &PlannedExecutor{Driver: driver, Module: module}

	prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
	require.NoError(t, err)
	exe, err := x.Compile(prog, bufs)
	require.NoError(t, err)
	return x, exe.(*compiledPlannedExecutable)
}

func TestCompiledPlannedExecutable_Release(t *testing.T) {
	t.Run("already-released is a no-op", func(t *testing.T) {
		assert.NotPanics(t, func() { (&compiledPlannedExecutable{}).Release() })
	})
	t.Run("releases the compiled program", func(t *testing.T) {
		_, e := newPlannedExecutorTest(t)
		e.Release()
		assert.Nil(t, e.c)
	})
}

func TestPlannedExecutor_Compile(t *testing.T) {
	driver, real := newMockPlannedDriver(t)
	bufs := graphTestBufs(t, real)
	module, err := driver.LoadModule(nil)
	require.NoError(t, err)
	prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
	require.NoError(t, err)

	t.Run("no driver or module errors", func(t *testing.T) {
		_, err := (&PlannedExecutor{}).Compile(prog, bufs)
		assert.Error(t, err)
	})
	t.Run("compiles successfully", func(t *testing.T) {
		exe, err := (&PlannedExecutor{Driver: driver, Module: module}).Compile(prog, bufs)
		require.NoError(t, err)
		assert.NotNil(t, exe)
	})
}

func TestPlannedExecutor_Replay(t *testing.T) {
	t.Run("not an ICB executable errors", func(t *testing.T) {
		x, _ := newPlannedExecutorTest(t)
		err := x.Replay(fakeExecutable{}, nil, 1, nil, FinishedPolicy)
		assert.Error(t, err)
	})

	t.Run("runs `times` iterations and calls the before hook", func(t *testing.T) {
		x, e := newPlannedExecutorTest(t)
		var calls []int
		err := x.Replay(e, nil, 3, func(i int, _ Executable) error {
			calls = append(calls, i)
			return nil
		}, FinishedPolicy)
		require.NoError(t, err)
		assert.Equal(t, []int{0, 1, 2}, calls)
	})

	t.Run("before hook error aborts the replay", func(t *testing.T) {
		x, e := newPlannedExecutorTest(t)
		wantErr := assert.AnError
		err := x.Replay(e, nil, 3, func(int, Executable) error { return wantErr }, FinishedPolicy)
		assert.ErrorIs(t, err, wantErr)
	})

	t.Run("CommitEvery flushes mid-run without a full sync", func(t *testing.T) {
		x, e := newPlannedExecutorTest(t)
		err := x.Replay(e, nil, 4, nil, ChainedPolicy(2))
		assert.NoError(t, err)
	})
}

func TestPlannedExecutor_RunProgram(t *testing.T) {
	t.Run("runs the program through the planned command buffer", func(t *testing.T) {
		driver, real := newMockPlannedDriver(t)
		bufs := graphTestBufs(t, real)
		module, err := driver.LoadModule(nil)
		require.NoError(t, err)
		prog, err := program.NewProgramBuilder().RMSNorm(0, 0, 1024, 256, 1e-5, 0).Build()
		require.NoError(t, err)

		x := &PlannedExecutor{Driver: driver, Module: module}
		assert.NoError(t, x.RunProgram(prog, bufs, nil))
	})
}

func TestPlannedExecutor_dispatch(t *testing.T) {
	t.Run("plain ExecutePlannedBulk", func(t *testing.T) {
		x, e := newPlannedExecutorTest(t)
		assert.NoError(t, x.dispatch(e.c, nil))
	})

	t.Run("splits read-only resources when the driver supports it", func(t *testing.T) {
		x, e := newPlannedExecutorTest(t)
		x.Driver = bulkUsageDriver{x.Driver.(*mocks.MockGPUDriver)}
		assert.NoError(t, x.dispatch(e.c, nil))
	})
}

// fakeExecutable is a real, non-*compiledPlannedExecutable Executable --
// exercises PlannedExecutor.Replay's own type-assertion guard.
type fakeExecutable struct{}

func (fakeExecutable) Release() {}

// bulkUsageDriver adds the optional ExecutePlannedBulkUsage capability
// PlannedExecutor.dispatch probes for -- backend.GPUDriver's mockery mock has
// no such method (it isn't part of the GPUDriver interface mockery generated
// it from), so this bridges it onto the mock exactly like gpuer_test.go's
// closerDriver bridges io.Closer's Close() onto MockGPUDriver: every other
// call still goes through the real embedded mockery mock, this just adds the
// one extra method mockery structurally cannot generate.
type bulkUsageDriver struct{ *mocks.MockGPUDriver }

func (b bulkUsageDriver) ExecutePlannedBulkUsage(pcb backend.PlannedCommandBuffer, commandCount int, stream backend.Stream, readWrite, readOnly []backend.DevicePtr) error {
	return b.MockGPUDriver.ExecutePlannedBulk(pcb, commandCount, stream, append(readWrite, readOnly...))
}
