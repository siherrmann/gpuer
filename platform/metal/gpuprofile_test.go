//go:build metal || darwin

package metal

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMetalStream_SetGPUProfiling(t *testing.T) {
	t.Run("nil receiver is safe", func(t *testing.T) {
		var s *MetalStream
		assert.NotPanics(t, func() { s.SetGPUProfiling(true) })
	})

	t.Run("enable then disable clears label and timings", func(t *testing.T) {
		s := &MetalStream{}
		s.profile.nextLabel = "stale"
		s.SetGPUProfiling(true)
		assert.True(t, s.profile.enabled)
		assert.Empty(t, s.profile.nextLabel)

		s.profile.timings = []GPUTiming{{Label: "x"}}
		s.SetGPUProfiling(true)
		assert.NotEmpty(t, s.profile.timings, "enabling again must keep recorded timings")

		s.SetGPUProfiling(false)
		assert.False(t, s.profile.enabled)
		assert.Nil(t, s.profile.timings)
	})

	t.Run("flushes the open command buffer on a real stream", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)

		src, err := d.Alloc(16)
		require.NoError(t, err)
		defer d.Free(src)
		dst, err := d.Alloc(16)
		require.NoError(t, err)
		defer d.Free(dst)
		require.NoError(t, d.MemcpyD2DAsync(dst, 0, src, 0, 16, s))

		ms.SetGPUProfiling(true)
		ms.mu.Lock()
		assert.Zero(t, ms.activeCmdBuf, "the open command buffer must be committed")
		assert.Zero(t, ms.activeEncoder)
		ms.mu.Unlock()
		assert.NoError(t, d.SynchronizeDevice())
		ms.SetGPUProfiling(false)
	})
}

func TestMetalStream_GPUProfilingEnabled(t *testing.T) {
	t.Run("nil receiver reports false", func(t *testing.T) {
		var s *MetalStream
		assert.False(t, s.GPUProfilingEnabled())
	})

	t.Run("off until asked for", func(t *testing.T) {
		s := &MetalStream{}
		assert.False(t, s.GPUProfilingEnabled(), "profiling must be off until asked for")
		s.SetGPUProfiling(true)
		assert.True(t, s.GPUProfilingEnabled())
		s.SetGPUProfiling(false)
		assert.False(t, s.GPUProfilingEnabled())
	})
}

func TestMetalStream_SetProfileLabel(t *testing.T) {
	t.Run("nil receiver is safe", func(t *testing.T) {
		var s *MetalStream
		assert.NotPanics(t, func() { s.SetProfileLabel("x") })
	})

	t.Run("label is stored for the next dispatch", func(t *testing.T) {
		s := &MetalStream{}
		s.SetProfileLabel("test_dispatch")
		assert.Equal(t, "test_dispatch", s.profile.nextLabel)
		s.SetProfileLabel("")
		assert.Empty(t, s.profile.nextLabel)
	})
}

func TestMetalStream_DrainGPUTimings(t *testing.T) {
	t.Run("nil receiver returns nil", func(t *testing.T) {
		var s *MetalStream
		var out []GPUTiming
		assert.NotPanics(t, func() { out = s.DrainGPUTimings() })
		assert.Nil(t, out)
	})

	t.Run("drain returns recorded timings and clears the buffer", func(t *testing.T) {
		s := &MetalStream{}
		s.profile.timings = []GPUTiming{{Label: "a", Start: 1, End: 3, GPUSecs: 2}}
		out := s.DrainGPUTimings()
		require.Len(t, out, 1)
		assert.Equal(t, "a", out[0].Label)
		assert.Empty(t, s.DrainGPUTimings(), "drain must clear the buffer")
	})

	t.Run("state machine on a real stream", func(t *testing.T) {
		d := newTestDriver(t)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)

		assert.False(t, ms.GPUProfilingEnabled(), "profiling must be off until asked for")
		ms.SetGPUProfiling(true)
		assert.True(t, ms.GPUProfilingEnabled())
		ms.SetProfileLabel("test_dispatch")

		mod, err := d.LoadModule([]byte("dummy"))
		require.NoError(t, err)
		fn, err := d.GetFunction(mod, "dummyKernel")
		require.NoError(t, err)
		buf, err := d.Alloc(16)
		require.NoError(t, err)
		defer d.Free(buf)

		require.NoError(t, d.LaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, s, buf))
		require.NoError(t, d.CommitDeferred(s))
		require.NoError(t, d.SynchronizeDevice())

		_ = ms.DrainGPUTimings()
		assert.Empty(t, ms.DrainGPUTimings(), "drain must clear the buffer")

		ms.SetGPUProfiling(false)
		assert.False(t, ms.GPUProfilingEnabled())
	})
}

func TestMetalStream_recordCmdBufTiming(t *testing.T) {
	t.Run("zero command buffer records nothing", func(t *testing.T) {
		s := &MetalStream{}
		s.recordCmdBufTiming(0)
		assert.Empty(t, s.profile.timings)
	})

	t.Run("unresolved selectors record nothing", func(t *testing.T) {
		swapForTest(t, &selGPUStartTime, 0)
		swapForTest(t, &selGPUEndTime, 0)
		s := &MetalStream{}
		s.recordCmdBufTiming(0x1234)
		assert.Empty(t, s.profile.timings)
	})

	t.Run("completed command buffer records a labelled window", func(t *testing.T) {
		d := newTestDriver(t)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		send0(buf, selCommit)
		send0(buf, selWaitUntilCompleted)

		s := &MetalStream{}
		s.profile.nextLabel = "window"
		s.recordCmdBufTiming(buf)
		send0(buf, SelRelease)

		require.Len(t, s.profile.timings, 1)
		got := s.profile.timings[0]
		assert.Equal(t, "window", got.Label)
		assert.GreaterOrEqual(t, got.End, got.Start)
		assert.InDelta(t, got.End-got.Start, got.GPUSecs, 1e-12)
		assert.Empty(t, s.profile.nextLabel, "the label is consumed by the recording")
	})
}
