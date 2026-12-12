//go:build !darwin

package gpuer

import (
	"errors"

	"github.com/siherrmann/gpuer/backend"
)

// newMetalEngine refuses: Metal exists only on darwin. The stub keeps the
// facade compiling on every system.
func newMetalEngine(qos backend.GPUQoS) (backend.GPUDriver, backend.MathEngine, backend.MemoryManager, error) {
	return nil, nil, nil, errors.New("metal platform is only supported on darwin")
}
