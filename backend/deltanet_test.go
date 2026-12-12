package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDeltaNetGate(t *testing.T) {
	t.Run("the zero value is the silu gate every existing caller had", func(t *testing.T) {
		assert.Equal(t, DeltaNetGate(0), DELTANET_GATE_SILU)
	})
	t.Run("the kernels read sigmoid as 1", func(t *testing.T) {
		assert.Equal(t, DeltaNetGate(1), DELTANET_GATE_SIGMOID)
	})
}
