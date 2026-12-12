//go:build windows

package draftindex

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNow(t *testing.T) {
	t.Run("is monotonic", func(t *testing.T) {
		last := now()
		for i := 0; i < 1000; i++ {
			v := now()
			require.GreaterOrEqualf(t, v, last, "tick %d", i)
			last = v
		}
	})

	t.Run("moves on", func(t *testing.T) {
		a := now()
		for now() == a {
		}
		assert.Greater(t, now(), a)
	})
}

func TestSince(t *testing.T) {
	t.Run("measures an elapsed interval", func(t *testing.T) {
		t0 := now()
		time.Sleep(5 * time.Millisecond)
		d := since(t0)
		assert.GreaterOrEqual(t, d, 3*time.Millisecond)
		assert.Less(t, d, time.Second)
	})

	t.Run("resolves far below the system timer, which is why it exists", func(t *testing.T) {
		// Go's monotonic clock on Windows ticks with the 0.5 to 15 ms system
		// timer; QueryPerformanceCounter must do better than that.
		t0 := now()
		for since(t0) == 0 {
		}
		assert.Less(t, since(t0), 500*time.Microsecond)
	})
}
