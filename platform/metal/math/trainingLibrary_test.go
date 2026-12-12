//go:build metal || darwin

package math

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestMathEngine_libraryFor(t *testing.T) {
	t.Run("inference kernel uses the inference library", func(t *testing.T) {
		_, eng, _ := newTestEngine(t)
		lib, err := eng.libraryFor(backend.KERNEL_ADD)
		require.NoError(t, err)
		assert.Equal(t, eng.library, lib)
	})

	t.Run("trainer kernel compiles its own library once", func(t *testing.T) {
		_, eng, _ := newOwnedTestEngine(t)
		name := backend.TrainingKernelNames()[0]
		lib, err := eng.libraryFor(name)
		require.NoError(t, err)
		assert.NotZero(t, lib)
		assert.NotEqual(t, eng.library, lib)
		again, err := eng.libraryFor(name)
		require.NoError(t, err)
		assert.Equal(t, lib, again)
	})
}
