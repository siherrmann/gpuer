package kvcache

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestNewEncoderWeightsLayout(t *testing.T) {
	t.Run("keeps the dimensions and the documented epsilon", func(t *testing.T) {
		layout := NewEncoderWeightsLayout(768, 3072, 12, 64)

		assert.Equal(t, 768, layout.HiddenDim)
		assert.Equal(t, 3072, layout.IntermediateDim)
		assert.Equal(t, 12, layout.NumHeads)
		assert.Equal(t, 64, layout.HeadDim)
		assert.Equal(t, float32(1e-12), layout.LayerNormEPS, "BertConfig/DebertaV2Config default")
	})
}

func TestNewEmbeddingWeightsLayout(t *testing.T) {
	layout := NewEmbeddingWeightsLayout(768, 30522, 512, 2)

	t.Run("keeps the dimensions and the documented epsilon", func(t *testing.T) {
		assert.Equal(t, 768, layout.HiddenDim)
		assert.Equal(t, 30522, layout.VocabSize)
		assert.Equal(t, 512, layout.MaxPositionEmbeddings)
		assert.Equal(t, 2, layout.TypeVocabSize)
		assert.Equal(t, float32(1e-12), layout.LayerNormEPS)
	})

	t.Run("pooler and relative-attention fields default to absent (-1)", func(t *testing.T) {
		assert.Equal(t, int64(-1), layout.PoolerDenseWeightOffset)
		assert.Equal(t, int64(-1), layout.PoolerDenseBiasOffset)
		assert.Equal(t, int64(-1), layout.RelEmbeddingsOffset)
		assert.Equal(t, int64(-1), layout.RelEmbdNormWeightOffset)
		assert.Equal(t, int64(-1), layout.RelEmbdNormBiasOffset)
	})
}
