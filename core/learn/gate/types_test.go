package gate

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGround_Rate(t *testing.T) {
	t.Run("is the share of supported claims", func(t *testing.T) {
		assert.Equal(t, 0.75, Ground{N: 4, Supported: 3}.Rate())
	})

	t.Run("is one when the answer made no checkable claim", func(t *testing.T) {
		assert.Equal(t, 1.0, Ground{}.Rate(), "inventing nothing is not a failure")
	})

	t.Run("is zero when no claim is supported", func(t *testing.T) {
		assert.Zero(t, Ground{N: 3}.Rate())
	})
}
