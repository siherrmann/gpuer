//go:build darwin

package gpuer

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestNewMetalEngine(t *testing.T) {
	t.Run("initializes metal driver, engine and memory manager", func(t *testing.T) {
		d, e, m, err := newMetalEngine(backend.QO_S_DEFAULT)
		require.NoError(t, err)
		assert.NotNil(t, d)
		assert.NotNil(t, e)
		require.NotNil(t, m)
		assert.NoError(t, m.Close())
	})
}
