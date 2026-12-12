package rocm

import (
	"testing"
	"unsafe"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestDriver_NewPlannedCommandBuffer(t *testing.T) {
	d := NewDriver()
	t.Run("allocates the requested number of command slots", func(t *testing.T) {
		pcb := newPCB(t, d, 3)
		assert.Len(t, pcb.cmds, 3)
		assert.Equal(t, uintptr(0), pcb.graphExec)
	})
	t.Run("non-positive sizes are rejected", func(t *testing.T) {
		for _, n := range []int{0, -1} {
			icb, err := d.NewPlannedCommandBuffer(n)
			assert.ErrorContains(t, err, "must be positive")
			assert.Nil(t, icb)
		}
	})
	t.Run("buffers are independent", func(t *testing.T) {
		a, b := newPCB(t, d, 1), newPCB(t, d, 1)
		a.CommandAtIndex(0).SetBarrier()
		assert.True(t, a.cmds[0].barrier)
		assert.False(t, b.cmds[0].barrier)
	})
}

func TestRocmPlannedCommandBuffer_Handle(t *testing.T) {
	t.Run("has no device handle of its own", func(t *testing.T) {
		assert.Equal(t, uintptr(0), newPCB(t, NewDriver(), 1).Handle())
	})
}

func TestRocmPlannedCommandBuffer_CommandAtIndex(t *testing.T) {
	t.Run("hands back the command at the index", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 2)
		cmd := pcb.CommandAtIndex(1)
		c, ok := cmd.(*rocmPlannedComputeCommand)
		require.True(t, ok)
		assert.Same(t, pcb, c.pcb)
		assert.Equal(t, 1, c.idx)
		assert.NotSame(t, cmd, pcb.CommandAtIndex(1), "each call returns a fresh view")
	})
}

func TestRocmPlannedCommandBuffer_Release(t *testing.T) {
	t.Run("destroys the cached graph exec and resets state", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		require.NoError(t, d.ExecutePlanned(pcb, 1, RocmStream{handle: 5}, nil))
		pcb.Release()
		assert.Equal(t, []uintptr{0xB0}, f.execs)
		assert.Equal(t, uintptr(0), pcb.graphExec)
		assert.Equal(t, 0, pcb.builtFor)
	})
	t.Run("releasing twice or before any execution destroys nothing", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		pcb.Release()
		pcb.Release()
		assert.Empty(t, f.execs)
	})
	t.Run("without HipGraphExecDestroy the state is still reset", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		pcb.graphExec, pcb.builtFor = 0x99, 1
		HipGraphExecDestroy = nil
		assert.NotPanics(t, pcb.Release)
		assert.Equal(t, uintptr(0), pcb.graphExec)
	})
	t.Run("a released buffer is rebuilt on next use", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		s := RocmStream{handle: 5}
		require.NoError(t, d.ExecutePlanned(pcb, 1, s, nil))
		pcb.Release()
		require.NoError(t, d.ExecutePlanned(pcb, 1, s, nil))
		assert.Equal(t, 2, f.count("HipStreamBeginCapture"))
	})
}

func TestRocmPlannedComputeCommand_SetComputePipelineState(t *testing.T) {
	pcb := newPCB(t, NewDriver(), 2)
	t.Run("stores a ROCm function", func(t *testing.T) {
		pcb.CommandAtIndex(1).SetComputePipelineState(RocmFunction{name: "k", handle: 7})
		assert.Equal(t, RocmFunction{name: "k", handle: 7}, pcb.cmds[1].fn)
		assert.Equal(t, RocmFunction{}, pcb.cmds[0].fn)
	})
	t.Run("a foreign function type is ignored", func(t *testing.T) {
		pcb.CommandAtIndex(1).SetComputePipelineState(otherFunction{})
		assert.Equal(t, uintptr(7), pcb.cmds[1].fn.handle)
	})
	t.Run("nil pipeline is ignored", func(t *testing.T) {
		pcb.CommandAtIndex(1).SetComputePipelineState(nil)
		assert.Equal(t, uintptr(7), pcb.cmds[1].fn.handle)
	})
}

func TestRocmPlannedComputeCommand_SetKernelBuffer(t *testing.T) {
	t.Run("positions arguments by index and applies the offset", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 1)
		cmd := pcb.CommandAtIndex(0)
		cmd.SetKernelBuffer(RocmDevicePtr{addr: 0x1000, size: 64}, 16, 2)
		cmd.SetKernelBuffer(RocmDevicePtr{addr: 0x2000, size: 64}, 0, 0)
		assert.Equal(t, []uintptr{0x2000, 0, 0x1010}, pcb.cmds[0].bufArgs)
	})
	t.Run("rebinding an index replaces it", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 1)
		cmd := pcb.CommandAtIndex(0)
		cmd.SetKernelBuffer(RocmDevicePtr{addr: 0x1000}, 0, 0)
		cmd.SetKernelBuffer(RocmDevicePtr{addr: 0x3000}, 8, 0)
		assert.Equal(t, []uintptr{0x3008}, pcb.cmds[0].bufArgs)
	})
	t.Run("nil buffer binds a null pointer", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 1)
		pcb.CommandAtIndex(0).SetKernelBuffer(nil, 64, 1)
		assert.Equal(t, []uintptr{0, 0}, pcb.cmds[0].bufArgs)
	})
}

func TestRocmPlannedComputeCommand_ConcurrentDispatchThreadgroups(t *testing.T) {
	t.Run("records the grid and the threadgroup size", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 2)
		pcb.CommandAtIndex(1).ConcurrentDispatchThreadgroups([3]uint32{4, 5, 6}, [3]uint32{32, 2, 1})
		assert.Equal(t, [3]uint32{4, 5, 6}, pcb.cmds[1].grid)
		assert.Equal(t, [3]uint32{32, 2, 1}, pcb.cmds[1].tg)
		assert.Equal(t, [3]uint32{}, pcb.cmds[0].grid, "other slots are untouched")
	})
}

func TestRocmPlannedComputeCommand_SetBarrier(t *testing.T) {
	t.Run("marks only the command it is called on", func(t *testing.T) {
		pcb := newPCB(t, NewDriver(), 2)
		pcb.CommandAtIndex(0).SetBarrier()
		assert.True(t, pcb.cmds[0].barrier)
		assert.False(t, pcb.cmds[1].barrier)
	})
}

func TestBuildOrGetGraphExec(t *testing.T) {
	s := uintptr(0x9000)

	t.Run("captures commands in recorded order and instantiates once", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 2)
		recordSimpleCommand(t, pcb, 0, 0x1111, []uintptr{0x100, 0x200})
		recordSimpleCommand(t, pcb, 1, 0x2222, []uintptr{0x300})
		ge, err := buildOrGetGraphExec(pcb, 2, s)
		require.NoError(t, err)
		assert.Equal(t, uintptr(0xB0), ge)
		assert.Equal(t, 1, f.count("HipStreamBeginCapture"))
		assert.Equal(t, 1, f.count("HipStreamEndCapture"))
		assert.Equal(t, 1, f.count("HipGraphInstantiate"))
		require.Len(t, f.launches, 2)
		assert.Equal(t, uintptr(0x1111), f.launches[0].fn)
		assert.Equal(t, uintptr(0x2222), f.launches[1].fn)
		assert.Equal(t, []uintptr{0xA0}, f.graphs, "the source graph is destroyed after instantiation")
		assert.Equal(t, uintptr(0xB0), pcb.graphExec)
		assert.Equal(t, 2, pcb.builtFor)
		assert.Equal(t, s, pcb.capturedOn)
	})
	t.Run("cache hit does not capture again", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		_, err := buildOrGetGraphExec(pcb, 1, s)
		require.NoError(t, err)
		_, err = buildOrGetGraphExec(pcb, 1, s)
		require.NoError(t, err)
		assert.Equal(t, 1, f.count("HipStreamBeginCapture"))
		assert.Empty(t, f.execs)
	})
	t.Run("a different command count or stream rebuilds and frees the old exec", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 2)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		recordSimpleCommand(t, pcb, 1, 0x12, nil)
		_, err := buildOrGetGraphExec(pcb, 2, s)
		require.NoError(t, err)
		_, err = buildOrGetGraphExec(pcb, 1, s)
		require.NoError(t, err)
		assert.Equal(t, 2, f.count("HipStreamBeginCapture"))
		assert.Equal(t, []uintptr{0xB0}, f.execs)
		assert.Equal(t, 1, pcb.builtFor)
		_, err = buildOrGetGraphExec(pcb, 1, s+1)
		require.NoError(t, err)
		assert.Equal(t, 3, f.count("HipStreamBeginCapture"))
		assert.Equal(t, s+1, pcb.capturedOn)
	})
	t.Run("zero commands capture an empty graph", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		_, err := buildOrGetGraphExec(pcb, 0, s)
		require.NoError(t, err)
		assert.Empty(t, f.launches)
	})
	t.Run("graph symbols unavailable is reported as unsupported", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		for _, clear := range []func(){
			func() { HipStreamBeginCapture = nil },
			func() { HipStreamEndCapture = nil },
			func() { HipGraphInstantiate = nil },
			func() { HipGraphLaunch = nil },
		} {
			newFakeHip().install(t)
			clear()
			_, err := buildOrGetGraphExec(newPCB(t, d, 1), 1, s)
			assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
		}
	})
	t.Run("command count out of range", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 2)
		for _, n := range []int{-1, 3} {
			_, err := buildOrGetGraphExec(pcb, n, s)
			assert.ErrorContains(t, err, "out of range [0,2]")
		}
		assert.Equal(t, 0, f.count("HipStreamBeginCapture"))
	})
	t.Run("begin capture failure releases the capture lock", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		f.fail["HipStreamBeginCapture"] = 3
		_, err := buildOrGetGraphExec(pcb, 1, s)
		assert.ErrorContains(t, err, "hipStreamBeginCapture failed: code 3")
		require.True(t, captureMu.TryLock())
		captureMu.Unlock()
	})
	t.Run("capture failure ends capture, drops the graph and releases the lock", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		f.fail["HipModuleLaunchKernel"] = 5
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		_, err := buildOrGetGraphExec(pcb, 1, s)
		assert.ErrorContains(t, err, "capture")
		assert.Equal(t, 1, f.count("HipStreamEndCapture"))
		assert.Equal(t, []uintptr{0xA0}, f.graphs)
		assert.Equal(t, uintptr(0), pcb.graphExec)
		require.True(t, captureMu.TryLock())
		captureMu.Unlock()
	})
	t.Run("end capture failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		f.fail["HipStreamEndCapture"] = 4
		_, err := buildOrGetGraphExec(pcb, 1, s)
		assert.ErrorContains(t, err, "hipStreamEndCapture failed: code 4")
		assert.Equal(t, uintptr(0), pcb.graphExec)
	})
	t.Run("instantiate failure still destroys the graph", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		f.fail["HipGraphInstantiate"] = 6
		_, err := buildOrGetGraphExec(pcb, 1, s)
		assert.ErrorContains(t, err, "hipGraphInstantiate failed: code 6")
		assert.Equal(t, []uintptr{0xA0}, f.graphs)
		assert.Equal(t, uintptr(0), pcb.graphExec)
	})
}

func TestCaptureCommands(t *testing.T) {
	t.Run("launches every command with padded argument storage", func(t *testing.T) {
		_, f := newInstalledDriver(t)
		f.argCount = MAX_PLANNED_KERNEL_ARGS
		cmds := []rocmPlannedCmd{
			{fn: RocmFunction{handle: 0x11}, bufArgs: []uintptr{0xAA, 0xBB}, grid: [3]uint32{2, 3, 4}, tg: [3]uint32{64, 1, 1}},
			{fn: RocmFunction{handle: 0x22}},
		}
		require.NoError(t, captureCommands(cmds, 0x77))
		require.Len(t, f.launches, 2)
		l := f.launches[0]
		assert.Equal(t, uintptr(0x11), l.fn)
		assert.Equal(t, [3]int{2, 3, 4}, l.grid)
		assert.Equal(t, [3]int{64, 1, 1}, l.block)
		assert.Equal(t, 0, l.shared)
		assert.Equal(t, uintptr(0x77), l.stream)
		require.Len(t, l.args, MAX_PLANNED_KERNEL_ARGS)
		assert.Equal(t, uintptr(0xAA), *(*uintptr)(l.args[0]))
		assert.Equal(t, uintptr(0xBB), *(*uintptr)(l.args[1]))
		assert.Equal(t, uintptr(0), *(*uintptr)(unsafe.Pointer(l.args[2])), "unset arguments are null")
		assert.Equal(t, uintptr(0), *(*uintptr)(f.launches[1].args[0]))
	})
	t.Run("no commands launches nothing", func(t *testing.T) {
		_, f := newInstalledDriver(t)
		assert.NoError(t, captureCommands(nil, 1))
		assert.Empty(t, f.launches)
	})
	t.Run("command without pipeline names its index", func(t *testing.T) {
		_, f := newInstalledDriver(t)
		cmds := []rocmPlannedCmd{{fn: RocmFunction{handle: 1}}, {}}
		err := captureCommands(cmds, 1)
		assert.ErrorContains(t, err, "command 1 has no pipeline set")
		assert.Len(t, f.launches, 1, "earlier commands were already launched")
	})
	t.Run("launch failure names its index", func(t *testing.T) {
		_, f := newInstalledDriver(t)
		f.fail["HipModuleLaunchKernel"] = 9
		err := captureCommands([]rocmPlannedCmd{{fn: RocmFunction{handle: 1}}}, 1)
		assert.ErrorContains(t, err, "command 0: code 9")
	})
}

func TestExecutePlannedCommon(t *testing.T) {
	t.Run("builds, caches and replays the graph", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 2)
		recordSimpleCommand(t, pcb, 0, 0x1111, []uintptr{0x100, 0x200})
		recordSimpleCommand(t, pcb, 1, 0x2222, []uintptr{0x300})
		s := RocmStream{handle: 0x9000}

		require.NoError(t, executePlannedCommon(pcb, 2, s))
		assert.Equal(t, 1, f.count("HipStreamBeginCapture"))
		assert.Equal(t, []uintptr{0xB0}, f.launched)
		require.NoError(t, executePlannedCommon(pcb, 2, s))
		assert.Equal(t, 1, f.count("HipStreamBeginCapture"), "cache hit")
		assert.Equal(t, []uintptr{0xB0, 0xB0}, f.launched)
		require.NoError(t, executePlannedCommon(pcb, 1, s))
		assert.Equal(t, 2, f.count("HipStreamBeginCapture"), "new shape recaptures")
		assert.Len(t, f.launches, 2+1, "rebuild for one command only captures command 0")
	})
	t.Run("nil stream replays on the default stream", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		require.NoError(t, executePlannedCommon(pcb, 1, nil))
		require.Len(t, f.launches, 1)
		assert.Equal(t, uintptr(0), f.launches[0].stream)
	})
	t.Run("invalid command buffers are unsupported", func(t *testing.T) {
		newInstalledDriver(t)
		var typedNil *RocmPlannedCommandBuffer
		assert.ErrorIs(t, executePlannedCommon(nil, 0, nil), backend.ErrBatchUnsupported)
		assert.ErrorIs(t, executePlannedCommon(typedNil, 0, nil), backend.ErrBatchUnsupported)
	})
	t.Run("missing pipeline fails", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		assert.Error(t, executePlannedCommon(pcb, 1, RocmStream{handle: 0x9000}))
		assert.Empty(t, f.launched)
	})
	t.Run("graph symbols unavailable", func(t *testing.T) {
		d, _ := newInstalledDriver(t)
		HipStreamBeginCapture = nil
		err := executePlannedCommon(newPCB(t, d, 1), 1, RocmStream{handle: 0x9000})
		assert.ErrorIs(t, err, backend.ErrBatchUnsupported)
	})
	t.Run("graph launch failure", func(t *testing.T) {
		d, f := newInstalledDriver(t)
		pcb := newPCB(t, d, 1)
		recordSimpleCommand(t, pcb, 0, 0x11, nil)
		f.fail["HipGraphLaunch"] = 2
		assert.ErrorContains(t, executePlannedCommon(pcb, 1, nil), "hipGraphLaunch failed: code 2")
	})
}
