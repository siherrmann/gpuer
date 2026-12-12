package bench

// Leak check across driver create/close cycles: creating and closing the
// driver repeatedly must not leave device memory behind.

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/tests/harness"
)

// driverCycles is how often the driver is created and closed. Enough that a
// per-cycle leak adds up, few enough that the test stays quick.
const driverCycles = 8

func TestDriverCycleLeak(t *testing.T) {
	t.Run("device memory is back after every close", func(t *testing.T) {
		// The observer stays open across the cycles, so the device is still
		// there to be asked after a cycled driver is closed; its own
		// allocations are part of the baseline.
		observer := harness.NewRaw(t)
		defer observer.Close()
		info, ok := observer.D.(backend.AllocatedMemoryReporter)
		require.True(t, ok, "driver %s cannot report the device memory in use", observer.D.Name())
		baseline := info.AllocatedMemory()
		require.Positive(t, baseline, "driver %s reports no device memory in use", observer.D.Name())

		for i := 0; i < driverCycles; i++ {
			harness.NewRaw(t).Close()
			assert.LessOrEqualf(t, info.AllocatedMemory(), baseline, "cycle %d left device memory behind", i)
		}
	})
}
