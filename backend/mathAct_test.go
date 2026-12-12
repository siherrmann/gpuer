package backend

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestDType_Size(t *testing.T) {
	t.Run("float32 is four bytes", func(t *testing.T) {
		assert.Equal(t, 4, DTYPE_F32.Size())
	})

	t.Run("the half-precision types are two", func(t *testing.T) {
		assert.Equal(t, 2, DTYPE_F16.Size())
		assert.Equal(t, 2, DTYPE_BF16.Size())
	})
}
