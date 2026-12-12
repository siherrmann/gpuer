package vec

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNewHashEmbedder(t *testing.T) {
	t.Run("keeps the dimension it was built with", func(t *testing.T) {
		h := NewHashEmbedder(16)
		require.NotNil(t, h)
		assert.Equal(t, 16, h.D)
	})

	t.Run("starts with an empty cache ready for use", func(t *testing.T) {
		h := NewHashEmbedder(4)
		require.NotNil(t, h.cache)
		assert.Empty(t, h.cache)
	})
}

func TestHashEmbedder_Dim(t *testing.T) {
	t.Run("reports the embedding width", func(t *testing.T) {
		assert.Equal(t, 32, NewHashEmbedder(32).Dim())
	})

	t.Run("reports zero for a zero width embedder", func(t *testing.T) {
		assert.Zero(t, NewHashEmbedder(0).Dim())
	})
}

func TestHashEmbedder_Token(t *testing.T) {
	t.Run("returns a unit vector of the embedder width", func(t *testing.T) {
		h := NewHashEmbedder(64)
		v := h.Token("hello")
		require.Len(t, v, 64)
		assert.InDelta(t, 1.0, Norm(v), 1e-5)
	})

	t.Run("is deterministic across embedders", func(t *testing.T) {
		assert.Equal(t, NewHashEmbedder(16).Token("tok"), NewHashEmbedder(16).Token("tok"))
	})

	t.Run("caches the vector it returns", func(t *testing.T) {
		h := NewHashEmbedder(8)
		first := h.Token("tok")
		require.Len(t, h.cache, 1)
		assert.Equal(t, &first[0], &h.Token("tok")[0], "second call must return the cached slice")
	})

	t.Run("gives different tokens different directions", func(t *testing.T) {
		h := NewHashEmbedder(128)
		assert.Less(t, math.Abs(float64(Cosine(h.Token("alpha"), h.Token("beta")))), 0.5)
	})

	t.Run("returns an empty vector for a zero width embedder", func(t *testing.T) {
		assert.Empty(t, NewHashEmbedder(0).Token("tok"))
	})
}
