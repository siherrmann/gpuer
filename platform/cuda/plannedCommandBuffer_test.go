package cuda

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestDriver_NewPlannedCommandBuffer(t *testing.T) {
	t.Run("allocates the requested number of command slots", func(t *testing.T) {
		icb, err := NewDriver().NewPlannedCommandBuffer(3)
		require.NoError(t, err)
		pcb, ok := icb.(*CudaPlannedCommandBuffer)
		require.True(t, ok)
		assert.Len(t, pcb.cmds, 3)
		assert.Equal(t, uintptr(0), pcb.graphExec)
	})
	t.Run("non-positive sizes are rejected", func(t *testing.T) {
		for _, n := range []int{0, -1} {
			icb, err := NewDriver().NewPlannedCommandBuffer(n)
			assert.Nil(t, icb)
			assert.ErrorContains(t, err, "must be positive")
		}
	})
}

func TestCudaPlannedCommandBuffer_Handle(t *testing.T) {
	t.Run("has no device handle of its own", func(t *testing.T) {
		icb, err := NewDriver().NewPlannedCommandBuffer(1)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0), icb.Handle())
	})
}

func TestCudaPlannedCommandBuffer_CommandAtIndex(t *testing.T) {
	t.Run("binds the command to its slot", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 3)
		c, ok := pcb.CommandAtIndex(1).(*cudaPlannedComputeCommand)
		require.True(t, ok)
		assert.Same(t, pcb, c.pcb)
		assert.Equal(t, 1, c.idx)
	})
}

func TestCudaPlannedCommandBuffer_Release(t *testing.T) {
	t.Run("destroys the cached graph once", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		pcb := newPCB(t, NewDriver(), 1)
		pcb.graphExec, pcb.builtFor = 0x7100, 1
		pcb.Release()
		pcb.Release()
		assert.Equal(t, 1, g.execDestroys)
		assert.Equal(t, uintptr(0), pcb.graphExec)
		assert.Equal(t, 0, pcb.builtFor)
	})
	t.Run("nothing cached", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		newPCB(t, NewDriver(), 1).Release()
		assert.Equal(t, 0, g.execDestroys)
	})
}

func TestCudaPlannedComputeCommand_SetComputePipelineState(t *testing.T) {
	t.Run("stores a CUDA function", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 2)
		pcb.CommandAtIndex(1).SetComputePipelineState(CudaFunction{handle: 0x55})
		assert.Equal(t, uintptr(0x55), pcb.cmds[1].fn.handle)
		assert.Equal(t, uintptr(0), pcb.cmds[0].fn.handle)
	})
	t.Run("ignores a function that is not a CUDA function", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 1)
		pcb.CommandAtIndex(0).SetComputePipelineState(nil)
		assert.Equal(t, uintptr(0), pcb.cmds[0].fn.handle)
	})
}

func TestCudaPlannedComputeCommand_SetKernelBuffer(t *testing.T) {
	t.Run("stores address plus offset at the argument index", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 1)
		pcb.CommandAtIndex(0).SetKernelBuffer(CudaDevicePtr{addr: 0x1000, size: 64}, 16, 2)
		assert.Equal(t, []uintptr{0, 0, 0x1010}, pcb.cmds[0].bufArgs)
	})
	t.Run("nil buffer binds a null argument", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 1)
		pcb.CommandAtIndex(0).SetKernelBuffer(nil, 0, 0)
		assert.Equal(t, []uintptr{0}, pcb.cmds[0].bufArgs)
	})
}

func TestCudaPlannedComputeCommand_ConcurrentDispatchThreadgroups(t *testing.T) {
	t.Run("records the grid and the threadgroup size", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 1)
		pcb.CommandAtIndex(0).ConcurrentDispatchThreadgroups([3]uint32{4, 5, 6}, [3]uint32{32, 1, 1})
		assert.Equal(t, [3]uint32{4, 5, 6}, pcb.cmds[0].grid)
		assert.Equal(t, [3]uint32{32, 1, 1}, pcb.cmds[0].tg)
	})
}

func TestCudaPlannedComputeCommand_SetBarrier(t *testing.T) {
	t.Run("marks only the command it is called on", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 2)
		pcb.CommandAtIndex(1).SetBarrier()
		assert.True(t, pcb.cmds[1].barrier)
		assert.False(t, pcb.cmds[0].barrier)
	})
}

func TestCudaPlannedCommandBuffer_buildOrGetGraphExec(t *testing.T) {
	t.Run("captures once and reuses the exec for the same count and stream", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		pcb := newPCB(t, NewDriver(), 2)
		for i := 0; i < 2; i++ {
			recordLaunch(pcb, i, 0x50+uintptr(i))
		}
		exec, err := pcb.buildOrGetGraphExec(2, 0x3100)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0x7100), exec)
		_, err = pcb.buildOrGetGraphExec(2, 0x3100)
		require.NoError(t, err)
		assert.Equal(t, 1, g.begins)
		assert.Equal(t, 1, g.inst)
		assert.Equal(t, 1, g.graphDestroys)
	})
	t.Run("a different command count or stream rebuilds the graph", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		pcb := newPCB(t, NewDriver(), 2)
		for i := 0; i < 2; i++ {
			recordLaunch(pcb, i, 0x50+uintptr(i))
		}
		_, err := pcb.buildOrGetGraphExec(2, 0x3100)
		require.NoError(t, err)
		_, err = pcb.buildOrGetGraphExec(1, 0x3100)
		require.NoError(t, err)
		_, err = pcb.buildOrGetGraphExec(1, 0x3200)
		require.NoError(t, err)
		assert.Equal(t, 3, g.begins)
		assert.Equal(t, 2, g.execDestroys)
	})
	t.Run("command count out of range", func(t *testing.T) {
		installFakeCuda(t)
		installFakeGraph(t)
		pcb := newPCB(t, NewDriver(), 1)
		_, err := pcb.buildOrGetGraphExec(2, 0x3100)
		assert.ErrorContains(t, err, "out of range")
		_, err = pcb.buildOrGetGraphExec(-1, 0x3100)
		assert.ErrorContains(t, err, "out of range")
	})
	t.Run("a command without a pipeline fails the capture", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		_, err := newPCB(t, NewDriver(), 1).buildOrGetGraphExec(1, 0x3100)
		assert.ErrorContains(t, err, "no pipeline set")
		assert.Equal(t, 1, g.graphDestroys)
	})
	t.Run("begin capture failure is reported", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.beginRes = 3
		_, err := newPCB(t, NewDriver(), 1).buildOrGetGraphExec(1, 0x3100)
		assert.ErrorContains(t, err, "cuStreamBeginCapture failed")
	})
	t.Run("end capture failure is reported", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.endRes = 4
		pcb := newPCB(t, NewDriver(), 1)
		recordLaunch(pcb, 0, 0x50)
		_, err := pcb.buildOrGetGraphExec(1, 0x3100)
		assert.ErrorContains(t, err, "cuStreamEndCapture failed: code 4")
	})
	t.Run("instantiate failure is reported", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.instRes = 5
		pcb := newPCB(t, NewDriver(), 1)
		recordLaunch(pcb, 0, 0x50)
		_, err := pcb.buildOrGetGraphExec(1, 0x3100)
		assert.ErrorContains(t, err, "cuGraphInstantiateWithFlags failed: code 5")
		assert.Equal(t, uintptr(0), pcb.graphExec)
	})
	t.Run("missing graph symbols mean no batched replay", func(t *testing.T) {
		installFakeCuda(t)
		installFakeGraph(t)
		capErr = errors.New("graph API missing")
		_, err := newPCB(t, NewDriver(), 1).buildOrGetGraphExec(1, 0x3100)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
	})
}

func TestCaptureCommands(t *testing.T) {
	t.Run("launches every command with its padded argument block", func(t *testing.T) {
		f := installFakeCuda(t)
		f.lastLaunchNArgs = 3
		cmds := []cudaPlannedCmd{{
			fn:      CudaFunction{handle: 0x51},
			bufArgs: []uintptr{0x2000, 0, 0x9008},
			grid:    [3]uint32{2, 1, 1},
			tg:      [3]uint32{64, 1, 1},
		}}
		require.NoError(t, captureCommands(cmds, 0x3100))
		assert.Equal(t, uintptr(0x51), f.lastLaunchFn)
		assert.Equal(t, [3]uint32{2, 1, 1}, f.lastLaunchGrid)
		assert.Equal(t, [3]uint32{64, 1, 1}, f.lastLaunchBlock)
		assert.Equal(t, uintptr(0x3100), f.lastLaunchStream)
		assert.Equal(t, []uint64{0x2000, 0, 0x9008}, f.lastLaunchArgs)
	})
	t.Run("a command without a pipeline", func(t *testing.T) {
		installFakeCuda(t)
		err := captureCommands(make([]cudaPlannedCmd, 1), 0x3100)
		assert.ErrorContains(t, err, "command 0 has no pipeline set")
	})
	t.Run("launch failure names the command", func(t *testing.T) {
		f := installFakeCuda(t)
		f.launchRes = 5
		err := captureCommands([]cudaPlannedCmd{{fn: CudaFunction{handle: 0x50}}}, 0x3100)
		assert.ErrorContains(t, err, "cuLaunchKernel (capture) failed for command 0: code 5")
	})
}

func TestDriver_executePlannedCommon(t *testing.T) {
	t.Run("a foreign command buffer is batch-unsupported", func(t *testing.T) {
		installFakeCuda(t)
		assert.ErrorIs(t, NewDriver().executePlannedCommon(nil, 0, nil), backend.ErrBatchUnsupported)
	})
	t.Run("a nil CUDA command buffer is batch-unsupported", func(t *testing.T) {
		installFakeCuda(t)
		var pcb *CudaPlannedCommandBuffer
		assert.ErrorIs(t, NewDriver().executePlannedCommon(pcb, 0, nil), backend.ErrBatchUnsupported)
	})
	t.Run("graph launch failure", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.launchRes = 6
		d := NewDriver()
		pcb := newPCB(t, d, 1)
		recordLaunch(pcb, 0, 0x50)
		err := d.executePlannedCommon(pcb, 1, CudaStream{handle: 0x3100})
		assert.ErrorContains(t, err, "cuGraphLaunch failed: code 6")
	})
	t.Run("capture errors are returned", func(t *testing.T) {
		installFakeCuda(t)
		installFakeGraph(t)
		d := NewDriver()
		err := d.executePlannedCommon(newPCB(t, d, 1), 1, CudaStream{handle: 0x3100})
		assert.ErrorContains(t, err, "no pipeline set")
	})
}

func TestDriver_ExecutePlanned(t *testing.T) {
	t.Run("invalid buffer is the batch-unsupported error", func(t *testing.T) {
		installFakeCuda(t)
		err := NewDriver().ExecutePlanned(nil, 0, nil, nil)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
	})

	t.Run("captures once and replays", func(t *testing.T) {
		f := installFakeCuda(t)
		g := installFakeGraph(t)
		f.lastLaunchNArgs = 3
		d := NewDriver()
		icb, err := d.NewPlannedCommandBuffer(2)
		require.NoError(t, err)
		for i := 0; i < 2; i++ {
			c := icb.CommandAtIndex(i)
			c.SetComputePipelineState(CudaFunction{handle: uintptr(0x50 + i)})
			c.SetKernelBuffer(CudaDevicePtr{addr: uintptr(0x1000 * (i + 1))}, 0, 0)
			c.SetKernelBuffer(CudaDevicePtr{addr: 0x9000}, 8, 2)
			c.ConcurrentDispatchThreadgroups([3]uint32{uint32(i + 1), 1, 1}, [3]uint32{64, 1, 1})
		}
		stream := CudaStream{handle: 0x3100}

		require.NoError(t, d.ExecutePlanned(icb, 2, stream, nil))
		assert.Equal(t, 1, g.begins)
		assert.Equal(t, 1, g.ends)
		assert.Equal(t, 1, g.inst)
		assert.Equal(t, 1, g.graphDestroys)
		assert.Equal(t, 1, g.launches)
		assert.Equal(t, uintptr(0x3100), g.lastLaunchStream)
		// the last captured launch: command 1, args (0x2000, 0, 0x9008)
		assert.Equal(t, uintptr(0x51), f.lastLaunchFn)
		assert.Equal(t, [3]uint32{2, 1, 1}, f.lastLaunchGrid)
		assert.Equal(t, []uint64{0x2000, 0, 0x9008}, f.lastLaunchArgs)

		require.NoError(t, d.ExecutePlanned(icb, 2, stream, nil))
		assert.Equal(t, 1, g.begins, "same command count and stream: replay only")
		assert.Equal(t, 2, g.launches)

		require.NoError(t, d.ExecutePlanned(icb, 1, stream, nil))
		assert.Equal(t, 2, g.begins, "a different command count rebuilds the graph")
		assert.Equal(t, 1, g.execDestroys)

		icb.(*CudaPlannedCommandBuffer).Release()
		assert.Equal(t, 2, g.execDestroys)
	})

	t.Run("begin capture failure is reported", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		g.beginRes = 3
		d := NewDriver()
		icb, _ := d.NewPlannedCommandBuffer(1)
		err := d.ExecutePlanned(icb, 1, CudaStream{handle: 0x3100}, nil)
		assert.ErrorContains(t, err, "cuStreamBeginCapture failed")
	})

	t.Run("missing graph symbols mean no batched replay", func(t *testing.T) {
		installFakeCuda(t)
		installFakeGraph(t)
		capErr = errors.New("graph API missing")
		d := NewDriver()
		icb, _ := d.NewPlannedCommandBuffer(1)
		err := d.ExecutePlanned(icb, 1, CudaStream{handle: 0x3100}, nil)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
	})

	t.Run("a command without a pipeline fails the capture", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		d := NewDriver()
		icb, _ := d.NewPlannedCommandBuffer(1)
		err := d.ExecutePlanned(icb, 1, CudaStream{handle: 0x3100}, nil)
		assert.ErrorContains(t, err, "no pipeline set")
		assert.Equal(t, 0, g.launches)
		assert.Equal(t, 1, g.graphDestroys)
	})
}

func TestDriver_ExecutePlannedBulk(t *testing.T) {
	t.Run("invalid buffer is the batch-unsupported error", func(t *testing.T) {
		installFakeCuda(t)
		err := NewDriver().ExecutePlannedBulk(nil, 0, nil, nil)
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
	})
	t.Run("replays the cached graph", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		d := NewDriver()
		pcb := newPCB(t, d, 1)
		recordLaunch(pcb, 0, 0x50)
		stream := CudaStream{handle: 0x3100}
		require.NoError(t, d.ExecutePlannedBulk(pcb, 1, stream, nil))
		require.NoError(t, d.ExecutePlannedBulk(pcb, 1, stream, nil))
		assert.Equal(t, 1, g.begins)
		assert.Equal(t, 2, g.launches)
	})
}

func TestDriver_planStream(t *testing.T) {
	t.Run("a real stream is returned unchanged", func(t *testing.T) {
		installFakeCuda(t)
		s := CudaStream{handle: 0x3100}
		assert.Equal(t, s, NewDriver().planStream(s))
	})
	t.Run("the null stream gets a driver-owned stream that is reused", func(t *testing.T) {
		f := installFakeCuda(t)
		d := NewDriver()
		first := d.planStream(nil)
		assert.Equal(t, uintptr(0x3000), first.Handle())
		assert.Equal(t, first, d.planStream(CudaStream{}))
		assert.Equal(t, 1, f.plainCreateCalls)
	})
	t.Run("stream creation failure falls back to the null stream", func(t *testing.T) {
		f := installFakeCuda(t)
		f.streamCreateRes = 1
		d := NewDriver()
		assert.Equal(t, uintptr(0), d.planStream(nil).Handle())
		assert.Nil(t, d.execStream)
	})
	t.Run("executing on the null stream launches on the driver-owned stream", func(t *testing.T) {
		installFakeCuda(t)
		g := installFakeGraph(t)
		d := NewDriver()
		pcb := newPCB(t, d, 1)
		recordLaunch(pcb, 0, 0x50)
		require.NoError(t, d.ExecutePlanned(pcb, 1, nil, nil))
		assert.Equal(t, uintptr(0x3000), g.lastLaunchStream)
	})
}

func TestDriver_releasePlanStream(t *testing.T) {
	t.Run("forgets the driver-owned stream", func(t *testing.T) {
		installFakeCuda(t)
		d := NewDriver()
		d.planStream(nil)
		require.NotNil(t, d.execStream)
		d.releasePlanStream()
		assert.Nil(t, d.execStream)
	})
	t.Run("nothing to release", func(t *testing.T) {
		installFakeCuda(t)
		d := NewDriver()
		assert.NotPanics(t, d.releasePlanStream)
	})
}
