//go:build metal || darwin

package metal

import (
	"testing"
	"time"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSubmitBound_commandsPerSubmit(t *testing.T) {
	t.Run("a program's first replay is cut at the initial bound", func(t *testing.T) {
		b := &submitBound{}
		assert.Equal(t, ICB_SUBMIT_INITIAL_COMMANDS, b.commandsPerSubmit(10_000))
	})

	t.Run("a program shorter than the bound is replayed whole", func(t *testing.T) {
		b := &submitBound{}
		assert.Zero(t, b.commandsPerSubmit(ICB_SUBMIT_INITIAL_COMMANDS))
		assert.Zero(t, b.commandsPerSubmit(3))
	})
}

func TestSubmitBound_observe(t *testing.T) {
	t.Run("only the longest submission since the last resize counts", func(t *testing.T) {
		b := &submitBound{max: 64}
		b.observe(64, ICB_SUBMIT_TARGET/100)
		b.observe(64, 20*ICB_SUBMIT_TARGET)
		b.observe(64, ICB_SUBMIT_TARGET/100)
		b.resize()
		assert.Equal(t, 3, b.commandsPerSubmit(10_000), "the bound has to suit the worst submission of a replay, not its average")
	})

	t.Run("a zero or negative window is not evidence", func(t *testing.T) {
		b := &submitBound{max: 64}
		b.observe(64, 0)
		b.observe(0, time.Second)
		b.resize()
		assert.Equal(t, 64, b.commandsPerSubmit(10_000))
	})
}

func TestSubmitBound_resize(t *testing.T) {
	t.Run("a submission that ran long shrinks the bound in proportion", func(t *testing.T) {
		b := &submitBound{max: 64}
		// 64 commands took 20x the target, so about a 20th of them fit in it.
		b.observe(64, 20*ICB_SUBMIT_TARGET)
		b.resize()
		assert.Equal(t, 3, b.commandsPerSubmit(10_000))
	})

	t.Run("the bound grows no faster than the growth cap", func(t *testing.T) {
		b := &submitBound{max: 64}
		// Cheap enough to justify thousands of commands, but one observation may
		// only double it: the next tile of a prefill costs more than this one.
		b.observe(64, ICB_SUBMIT_TARGET/1000)
		b.resize()
		assert.Equal(t, 64*ICB_SUBMIT_MAX_GROWTH, b.commandsPerSubmit(10_000))
	})

	t.Run("the bound stays near the submission it was measured from", func(t *testing.T) {
		// A bound well past the program's own length (a replay covered whole by
		// one buffer keeps earning growth it cannot spend) must not keep running
		// away from the 200 commands actually measured.
		b := &submitBound{max: 10_000}
		b.observe(200, ICB_SUBMIT_TARGET/1000)
		b.resize()
		assert.Equal(t, 200*ICB_SUBMIT_MAX_GROWTH, b.max)
	})

	t.Run("the floor is one command", func(t *testing.T) {
		b := &submitBound{max: 8}
		b.observe(8, 10*time.Minute)
		b.resize()
		assert.Equal(t, 1, b.commandsPerSubmit(10_000))
	})

	t.Run("the first observation sizes a bound that has none yet", func(t *testing.T) {
		b := &submitBound{}
		b.observe(100, ICB_SUBMIT_TARGET)
		b.resize()
		assert.Equal(t, 100, b.max)
	})

	t.Run("without an observation the bound is left alone", func(t *testing.T) {
		b := &submitBound{max: 64}
		b.resize()
		assert.Equal(t, 64, b.commandsPerSubmit(10_000))
	})

	t.Run("clears the observation, so the next resize has nothing to go on", func(t *testing.T) {
		b := &submitBound{max: 64}
		b.observe(64, 20*ICB_SUBMIT_TARGET)
		b.resize()
		b.resize()
		assert.Equal(t, 3, b.max)
	})
}

func TestBoundFor(t *testing.T) {
	t.Run("creates the bound of a program on first use", func(t *testing.T) {
		forgetBound(0xB0A2)
		b := boundFor(0xB0A2)
		require.NotNil(t, b)
		assert.Zero(t, b.max, "a fresh bound is unsized until the first submission")
		t.Cleanup(func() { forgetBound(0xB0A2) })
	})

	t.Run("gives the same bound back for the same program", func(t *testing.T) {
		forgetBound(0xB0A3)
		assert.Same(t, boundFor(0xB0A3), boundFor(0xB0A3))
		t.Cleanup(func() { forgetBound(0xB0A3) })
	})

	t.Run("programs do not share a bound", func(t *testing.T) {
		forgetBound(0xB0A4)
		forgetBound(0xB0A5)
		assert.NotSame(t, boundFor(0xB0A4), boundFor(0xB0A5))
		t.Cleanup(func() { forgetBound(0xB0A4); forgetBound(0xB0A5) })
	})
}

func TestCmdBufGPUWindow(t *testing.T) {
	t.Run("is nothing without a command buffer", func(t *testing.T) {
		assert.Zero(t, cmdBufGPUWindow(0))
	})

	t.Run("is nothing for a buffer that never ran", func(t *testing.T) {
		requireSymbols(t)
		d := newTestDriver(t)
		buf := newRetainedCommandBuffer(d.defaultQueue)
		require.NotZero(t, buf)
		defer send0(buf, SelRelease)
		assert.Zero(t, cmdBufGPUWindow(buf))
	})

	t.Run("is the window a buffer that ran held the GPU", func(t *testing.T) {
		d := newTestDriver(t)
		f := newICBFixture(t, d)
		s := newTestStream(t, d)
		ms := LookupMetalStream(s)
		require.NotNil(t, ms)
		require.NoError(t, d.ExecutePlannedBulk(f.ICB, 1, s, []backend.DevicePtr{f.Out}))
		require.NoError(t, d.CommitDeferred(s))
		buf := ms.lastCmdBuf
		require.NotZero(t, buf)
		send0(buf, selWaitUntilCompleted) // the pending list still holds the buffer
		assert.Positive(t, cmdBufGPUWindow(buf))
		require.NoError(t, d.SynchronizeDevice())
	})
}

func TestForgetBound(t *testing.T) {
	t.Run("a released program's bound does not outlive it", func(t *testing.T) {
		b := boundFor(0xB0A1)
		require.Same(t, b, boundFor(0xB0A1))
		forgetBound(0xB0A1)
		assert.NotSame(t, b, boundFor(0xB0A1))
		forgetBound(0xB0A1)
	})
}
