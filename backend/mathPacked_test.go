package backend_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
	"github.com/siherrmann/gpuer/platform/cpu"
)

// packedDriver is an initialised CPU driver that closes with the test.
func packedDriver(t *testing.T) backend.GPUDriver {
	t.Helper()
	drv := cpu.NewDriver()
	require.NoError(t, drv.Init())
	t.Cleanup(func() { _ = drv.Close() })
	return drv
}

// readInt32s reads n int32 values back from a device buffer.
func readInt32s(t *testing.T, drv backend.GPUDriver, p backend.DevicePtr, n int) []int32 {
	t.Helper()
	out := make([]int32, n)
	require.NoError(t, backend.ReadSlice(drv, p, out))
	return out
}

func TestNewPackedLayout(t *testing.T) {
	drv := packedDriver(t)

	t.Run("every token carries the start and length of its sequence", func(t *testing.T) {
		l, err := backend.NewPackedLayout(drv, []int{2, 3})
		require.NoError(t, err)
		defer l.Free(drv)
		assert.Equal(t, 5, l.T)
		assert.Equal(t, 3, l.MaxLen)
		assert.Equal(t, []int32{0, 0, 2, 2, 2}, readInt32s(t, drv, l.TokStart, l.T))
		assert.Equal(t, []int32{2, 2, 3, 3, 3}, readInt32s(t, drv, l.TokLen, l.T))
	})

	t.Run("a tile per 16 queries, never crossing a sequence", func(t *testing.T) {
		l, err := backend.NewPackedLayout(drv, []int{20, 5})
		require.NoError(t, err)
		defer l.Free(drv)
		assert.Equal(t, 3, l.NTiles)
		assert.Equal(t, []int32{0, 16, 20}, readInt32s(t, drv, l.Tiles, l.NTiles))
	})

	t.Run("a sequence shorter than a tile still gets one", func(t *testing.T) {
		l, err := backend.NewPackedLayout(drv, []int{1})
		require.NoError(t, err)
		defer l.Free(drv)
		assert.Equal(t, 1, l.NTiles)
		assert.Equal(t, 1, l.T)
	})

	t.Run("refuses a sequence of no tokens", func(t *testing.T) {
		_, err := backend.NewPackedLayout(drv, []int{2, 0})
		assert.ErrorContains(t, err, "sequence length 0")
		_, err = backend.NewPackedLayout(drv, []int{-1})
		assert.ErrorContains(t, err, "sequence length -1")
	})

	t.Run("refuses a batch with nothing in it", func(t *testing.T) {
		_, err := backend.NewPackedLayout(drv, nil)
		assert.ErrorContains(t, err, "no tokens")
	})

	t.Run("a tile is 16 queries wide", func(t *testing.T) {
		assert.Equal(t, 16, backend.PackedTileQueries)
	})

	t.Run("the epilogue activations are distinct codes", func(t *testing.T) {
		seen := map[backend.ActKind]bool{}
		for _, a := range []backend.ActKind{backend.ACT_NONE, backend.ACT_GELU, backend.ACT_RELU} {
			require.Falsef(t, seen[a], "duplicate code %d", a)
			seen[a] = true
		}
		assert.Equal(t, backend.ActKind(0), backend.ACT_NONE, "the zero value is no activation")
	})
}

func TestPackedLayout_Free(t *testing.T) {
	drv := packedDriver(t)

	t.Run("releases the buffers and clears them", func(t *testing.T) {
		l, err := backend.NewPackedLayout(drv, []int{4})
		require.NoError(t, err)
		l.Free(drv)
		assert.Nil(t, l.TokStart)
		assert.Nil(t, l.TokLen)
		assert.Nil(t, l.Tiles)
	})

	t.Run("freeing twice is harmless", func(t *testing.T) {
		l, err := backend.NewPackedLayout(drv, []int{4})
		require.NoError(t, err)
		l.Free(drv)
		assert.NotPanics(t, func() { l.Free(drv) })
	})
}
