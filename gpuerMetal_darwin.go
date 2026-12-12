//go:build darwin

package gpuer

import (
	"fmt"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/metal"
	metalmath "github.com/siherrmann/gpuer/platform/metal/math"
)

// newMetalEngine initialises the Metal backend at a quality-of-service class.
func newMetalEngine(qos backend.GPUQoS) (backend.GPUDriver, backend.MathEngine, backend.MemoryManager, error) {
	drv := metal.NewDriver()
	drv.SetQoS(qos)
	if err := drv.Init(); err != nil {
		return nil, nil, nil, fmt.Errorf("failed to initialize Metal driver: %w", err)
	}
	me, err := metalmath.NewMathEngine(drv)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("failed to initialize Metal math engine: %w", err)
	}
	return drv, me, metal.NewMemoryManager(drv), nil
}
