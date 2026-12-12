//go:build metal || darwin

package metal

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDetectGPUCoreCountIOKit(t *testing.T) {
	t.Run("non-darwin hosts report zero", func(t *testing.T) {
		requireNonDarwin(t)
		assert.Equal(t, 0, detectGPUCoreCountIOKit())
	})

	t.Run("darwin reports a plausible stable core count", func(t *testing.T) {
		requireDarwin(t)
		n := detectGPUCoreCountIOKit()
		if n == 0 {
			t.Skip("needs an Apple-silicon GPU: IOKit exposes no AGX gpu-core-count on this machine")
		}
		assert.GreaterOrEqual(t, n, 7, "no shipping Apple GPU has fewer than 7 cores")
		assert.LessOrEqual(t, n, 128, "a count this high means the probe misparsed")
		assert.Equal(t, n, detectGPUCoreCountIOKit(), "the probe must be stable across calls")
	})
}

func TestQueryAGXCoreCount(t *testing.T) {
	t.Run("unregistered IOKit functions yield zero", func(t *testing.T) {
		swapForTest(t, &ioServiceMatching, nil)
		assert.Equal(t, 0, queryAGXCoreCount())
	})

	t.Run("registered functions agree with the cached count", func(t *testing.T) {
		requireDarwin(t)
		cached := detectGPUCoreCountIOKit()
		assert.Equal(t, cached, queryAGXCoreCount())
	})
}
