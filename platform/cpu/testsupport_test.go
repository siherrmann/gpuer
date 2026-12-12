package cpu

import (
	"testing"

	"github.com/siherrmann/gpuer/backend"
	"github.com/stretchr/testify/require"
)

// newTestCommand returns a command as NewPlannedCommandBuffer would create it.
func newTestCommand() *CPUIndirectComputeCommand {
	return &CPUIndirectComputeCommand{
		buffers: make(map[int]backend.DevicePtr),
		offsets: make(map[int]int64),
	}
}

// newBoundICB builds a command buffer of n commands that all run fn.
func newBoundICB(t *testing.T, d *Driver, n int, fn *Function) *CPUIndirectCommandBuffer {
	t.Helper()
	icb, err := d.NewPlannedCommandBuffer(n)
	require.NoError(t, err)
	cb := icb.(*CPUIndirectCommandBuffer)
	for i := 0; i < n; i++ {
		cb.CommandAtIndex(i).SetComputePipelineState(fn)
	}
	return cb
}

// newMgr returns a manager on a fresh driver that is closed with the test.
func newMgr(t *testing.T) (backend.MemoryManager, *Driver) {
	t.Helper()
	drv := NewDriver()
	require.NoError(t, drv.Init())
	mgr := NewMemoryManager(drv)
	require.NotNil(t, mgr)
	t.Cleanup(func() { _ = mgr.Close() })
	return mgr, drv
}
