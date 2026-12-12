package backend_test

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/siherrmann/gpuer/backend"
)

func TestNewStateBlock(t *testing.T) {
	drv := packedDriver(t)

	t.Run("allocates a zeroed block the Dev ops can read", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		defer s.Free()
		require.NotNil(t, s.Ptr())
		assert.Equal(t, int64(backend.StateWords*4), s.Ptr().Size())
	})

	t.Run("the block is the 64 bytes the ICB kernels read", func(t *testing.T) {
		assert.Equal(t, 16, backend.StateWords)
		assert.Equal(t, 64, backend.StateWords*4)
	})

	t.Run("the words the Dev ops read are inside the block", func(t *testing.T) {
		for _, w := range []int{backend.StateTokenPos, backend.StateMaxSeqLen, backend.StateActiveBatch} {
			require.Lessf(t, w, backend.StateWords, "word %d", w)
			require.GreaterOrEqualf(t, w, 0, "word %d", w)
		}
	})
}

func TestStateBlock_Ptr(t *testing.T) {
	drv := packedDriver(t)

	t.Run("is the device buffer of the block", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		defer s.Free()
		assert.Equal(t, s.Ptr(), s.Ptr(), "the same buffer across calls")
	})

	t.Run("is nil once the block is freed", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		s.Free()
		assert.Nil(t, s.Ptr())
	})
}

func TestStateBlock_Set(t *testing.T) {
	drv := packedDriver(t)

	t.Run("the word reaches the device on the next upload", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		defer s.Free()
		stream, err := drv.CreateStream()
		require.NoError(t, err)
		defer drv.DestroyStream(stream)

		s.Set(backend.StateTokenPos, 42)
		s.Set(backend.StateActiveBatch, 7)
		require.NoError(t, s.Upload(stream))
		require.NoError(t, drv.SynchronizeDevice())

		got := readInt32s(t, drv, s.Ptr(), backend.StateWords)
		assert.Equal(t, int32(42), got[backend.StateTokenPos])
		assert.Equal(t, int32(7), got[backend.StateActiveBatch])
		assert.Zero(t, got[backend.StateMaxSeqLen], "a word nothing set stays zero")
	})

	t.Run("the device only sees the value after an upload", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		defer s.Free()
		s.Set(backend.StateTokenPos, 9)
		got := readInt32s(t, drv, s.Ptr(), backend.StateWords)
		assert.Zero(t, got[backend.StateTokenPos])
	})
}

func TestStateBlock_Upload(t *testing.T) {
	drv := packedDriver(t)

	t.Run("copies the whole block", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		defer s.Free()
		stream, err := drv.CreateStream()
		require.NoError(t, err)
		defer drv.DestroyStream(stream)
		for w := 0; w < backend.StateWords; w++ {
			s.Set(w, int32(w+1))
		}
		require.NoError(t, s.Upload(stream))
		require.NoError(t, drv.SynchronizeDevice())
		got := readInt32s(t, drv, s.Ptr(), backend.StateWords)
		for w := 0; w < backend.StateWords; w++ {
			require.Equalf(t, int32(w+1), got[w], "word %d", w)
		}
	})

	t.Run("a second upload replaces the first", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		defer s.Free()
		stream, err := drv.CreateStream()
		require.NoError(t, err)
		defer drv.DestroyStream(stream)
		s.Set(backend.StateTokenPos, 1)
		require.NoError(t, s.Upload(stream))
		s.Set(backend.StateTokenPos, 2)
		require.NoError(t, s.Upload(stream))
		require.NoError(t, drv.SynchronizeDevice())
		got := readInt32s(t, drv, s.Ptr(), backend.StateWords)
		assert.Equal(t, int32(2), got[backend.StateTokenPos])
	})
}

func TestStateBlock_Free(t *testing.T) {
	drv := packedDriver(t)

	t.Run("releases the buffer", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		s.Free()
		assert.Nil(t, s.Ptr())
	})

	t.Run("freeing twice is harmless", func(t *testing.T) {
		s, err := backend.NewStateBlock(drv)
		require.NoError(t, err)
		s.Free()
		assert.NotPanics(t, s.Free)
	})

	t.Run("a nil block is nothing to free", func(t *testing.T) {
		var s *backend.StateBlock
		assert.NotPanics(t, s.Free)
	})
}
